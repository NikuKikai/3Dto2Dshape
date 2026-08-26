import * as THREE from 'three';
import type { ProjectionPartSource, ProjectionSharedChain } from './types';

const getOrderedEdgeKey = (left: string, right: string) =>
    left < right ? `${left}|${right}` : `${right}|${left}`;

const buildProjectionSharedChains = (parts: ProjectionPartSource[]) => {
    const edgeMap = new Map<
        string,
        Array<{
            leafId: string;
            mesh: THREE.Mesh | THREE.SkinnedMesh;
            startKey: string;
            endKey: string;
            startVertexIndex: number;
            endVertexIndex: number;
        }>
    >();

    parts.forEach((part) => {
        part.triangles.forEach((triangle) => {
            const edges = [
                {
                    startKey: triangle.vertexPositionKeys[0],
                    endKey: triangle.vertexPositionKeys[1],
                    startVertexIndex: triangle.vertexIndices[0],
                    endVertexIndex: triangle.vertexIndices[1],
                },
                {
                    startKey: triangle.vertexPositionKeys[1],
                    endKey: triangle.vertexPositionKeys[2],
                    startVertexIndex: triangle.vertexIndices[1],
                    endVertexIndex: triangle.vertexIndices[2],
                },
                {
                    startKey: triangle.vertexPositionKeys[2],
                    endKey: triangle.vertexPositionKeys[0],
                    startVertexIndex: triangle.vertexIndices[2],
                    endVertexIndex: triangle.vertexIndices[0],
                },
            ];

            edges.forEach((edge) => {
                const edgeKey = getOrderedEdgeKey(edge.startKey, edge.endKey);
                const bucket = edgeMap.get(edgeKey) ?? [];
                bucket.push({
                    leafId: part.leafId,
                    mesh: part.mesh,
                    ...edge,
                });
                edgeMap.set(edgeKey, bucket);
            });
        });
    });

    const pairGraphs = new Map<
        string,
        {
            mesh: THREE.Mesh | THREE.SkinnedMesh;
            leafIds: [string, string];
            adjacency: Map<string, Set<string>>;
            vertexIndexByKey: Map<string, number>;
        }
    >();

    edgeMap.forEach((entries) => {
        const uniqueEntries = entries.filter(
            (entry, index, array) =>
                array.findIndex((candidate) => candidate.leafId === entry.leafId) === index,
        );
        if (uniqueEntries.length !== 2) {
            return;
        }

        const [left, right] = uniqueEntries;
        if (left.leafId === right.leafId || left.mesh !== right.mesh) {
            return;
        }

        const leafIds =
            left.leafId < right.leafId
                ? ([left.leafId, right.leafId] as [string, string])
                : ([right.leafId, left.leafId] as [string, string]);
        const pairKey = `${leafIds[0]}__${leafIds[1]}`;
        const graph =
            pairGraphs.get(pairKey) ??
            {
                mesh: left.mesh,
                leafIds,
                adjacency: new Map<string, Set<string>>(),
                vertexIndexByKey: new Map<string, number>(),
            };

        const addNeighbor = (fromKey: string, toKey: string, vertexIndex: number) => {
            const neighbors = graph.adjacency.get(fromKey) ?? new Set<string>();
            neighbors.add(toKey);
            graph.adjacency.set(fromKey, neighbors);
            if (!graph.vertexIndexByKey.has(fromKey)) {
                graph.vertexIndexByKey.set(fromKey, vertexIndex);
            }
        };

        addNeighbor(left.startKey, left.endKey, left.startVertexIndex);
        addNeighbor(left.endKey, left.startKey, left.endVertexIndex);
        pairGraphs.set(pairKey, graph);
    });

    const chains: ProjectionSharedChain[] = [];
    pairGraphs.forEach((graph, pairKey) => {
        const visitedEdges = new Set<string>();
        const degrees = new Map(
            [...graph.adjacency.entries()].map(([key, neighbors]) => [key, neighbors.size]),
        );
        const startKeys = [
            ...graph.adjacency.keys(),
        ].sort((left, right) => (degrees.get(left) !== 2 && degrees.get(right) === 2 ? -1 : 1));

        const edgeVisitKey = (left: string, right: string) => getOrderedEdgeKey(left, right);

        const traceChain = (startKey: string, nextKey: string) => {
            const vertexKeys = [startKey];
            let previousKey: string | null = null;
            let currentKey = startKey;
            let candidateKey = nextKey;
            let guard = 0;

            while (guard < graph.adjacency.size * 2) {
                guard += 1;
                visitedEdges.add(edgeVisitKey(currentKey, candidateKey));
                previousKey = currentKey;
                currentKey = candidateKey;
                vertexKeys.push(currentKey);

                const neighbors = [...(graph.adjacency.get(currentKey) ?? [])];
                const unvisited = neighbors.filter(
                    (neighborKey) =>
                        neighborKey !== previousKey &&
                        !visitedEdges.has(edgeVisitKey(currentKey, neighborKey)),
                );

                if (unvisited.length === 0) {
                    break;
                }

                candidateKey = unvisited[0];
            }

            if (vertexKeys.length < 2) {
                return;
            }

            chains.push({
                id: `${pairKey}-${chains.length}`,
                mesh: graph.mesh,
                leafIds: graph.leafIds,
                vertexIndices: vertexKeys.map((key) => graph.vertexIndexByKey.get(key) ?? 0),
                vertexPositionKeys: vertexKeys,
            });
        };

        startKeys.forEach((startKey) => {
            const neighbors = [...(graph.adjacency.get(startKey) ?? [])];
            neighbors.forEach((neighborKey) => {
                const visitKey = edgeVisitKey(startKey, neighborKey);
                if (visitedEdges.has(visitKey)) {
                    return;
                }
                traceChain(startKey, neighborKey);
            });
        });
    });

    return chains.filter((chain) => chain.vertexIndices.length >= 2);
};


export { buildProjectionSharedChains };
