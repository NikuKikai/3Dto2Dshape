import type { TriangleAdjacencyEdge, TriangleCluster, TriangleRecord } from './types';

const COLOR_EDGE_BUCKET_SIZE = 4;
const COLOR_LOCAL_THRESHOLD = 64;
const SMALL_REGION_TRIANGLE_LIMIT = 2;
const SMALL_REGION_MERGE_THRESHOLD = 72;

const colorDistance = (left: [number, number, number], right: [number, number, number]) => {
    const dr = left[0] - right[0];
    const dg = left[1] - right[1];
    const db = left[2] - right[2];
    return Math.sqrt(dr * dr + dg * dg + db * db);
};

const averageRgb = (samples: Array<[number, number, number]>): [number, number, number] => {
    if (samples.length === 0) {
        return [255, 255, 255];
    }

    const totals = samples.reduce(
        (accumulator, sample) => [
            accumulator[0] + sample[0],
            accumulator[1] + sample[1],
            accumulator[2] + sample[2],
        ],
        [0, 0, 0] as [number, number, number],
    );

    return [
        Math.round(totals[0] / samples.length),
        Math.round(totals[1] / samples.length),
        Math.round(totals[2] / samples.length),
    ];
};


const buildAdjacencyEdges = (triangles: TriangleRecord[]) => {
    const edgeMap = new Map<string, string[]>();
    const triangleIndexById = new Map(triangles.map((triangle, index) => [triangle.id, index]));

    triangles.forEach((triangle) => {
        const [a, b, c] = triangle.vertexPositionKeys;
        const edges: Array<[string, string]> = [
            [a, b],
            [b, c],
            [c, a],
        ];
        edges.forEach(([left, right]) => {
            const edgeKey = left < right ? `${left}|${right}` : `${right}|${left}`;
            const bucket = edgeMap.get(edgeKey) ?? [];
            bucket.push(triangle.id);
            edgeMap.set(edgeKey, bucket);
        });
    });

    const uniquePairs = new Set<string>();
    const edges: TriangleAdjacencyEdge[] = [];

    edgeMap.forEach((triangleIds) => {
        if (triangleIds.length < 2) {
            return;
        }

        for (let left = 0; left < triangleIds.length; left += 1) {
            for (let right = left + 1; right < triangleIds.length; right += 1) {
                const leftIndex = triangleIndexById.get(triangleIds[left]);
                const rightIndex = triangleIndexById.get(triangleIds[right]);
                if (leftIndex === undefined || rightIndex === undefined) {
                    continue;
                }

                const pairKey =
                    leftIndex < rightIndex ? `${leftIndex}-${rightIndex}` : `${rightIndex}-${leftIndex}`;
                if (uniquePairs.has(pairKey)) {
                    continue;
                }
                uniquePairs.add(pairKey);

                const diff = colorDistance(triangles[leftIndex].colorRgb, triangles[rightIndex].colorRgb);
                edges.push({
                    leftIndex,
                    rightIndex,
                    diff,
                    bucket: Math.floor(diff / COLOR_EDGE_BUCKET_SIZE),
                });
            }
        }
    });

    return edges;
};

const buildColorRegions = (triangles: TriangleRecord[]) => {
    const parent = triangles.map((_, index) => index);
    const rank = triangles.map(() => 0);
    const sumRgb = triangles.map((triangle) => [...triangle.colorRgb] as [number, number, number]);
    const counts = triangles.map(() => 1);
    const adjacencyEdges = buildAdjacencyEdges(triangles);

    const find = (index: number): number => {
        if (parent[index] !== index) {
            parent[index] = find(parent[index]);
        }
        return parent[index];
    };

    const union = (leftIndex: number, rightIndex: number) => {
        let leftRoot = find(leftIndex);
        let rightRoot = find(rightIndex);
        if (leftRoot === rightRoot) {
            return;
        }

        if (rank[leftRoot] < rank[rightRoot]) {
            [leftRoot, rightRoot] = [rightRoot, leftRoot];
        }

        parent[rightRoot] = leftRoot;
        if (rank[leftRoot] === rank[rightRoot]) {
            rank[leftRoot] += 1;
        }

        sumRgb[leftRoot] = [
            sumRgb[leftRoot][0] + sumRgb[rightRoot][0],
            sumRgb[leftRoot][1] + sumRgb[rightRoot][1],
            sumRgb[leftRoot][2] + sumRgb[rightRoot][2],
        ];
        counts[leftRoot] += counts[rightRoot];
    };

    const bucketedEdges = new Map<number, TriangleAdjacencyEdge[]>();
    adjacencyEdges.forEach((edge) => {
        const bucket = bucketedEdges.get(edge.bucket) ?? [];
        bucket.push(edge);
        bucketedEdges.set(edge.bucket, bucket);
    });

    [...bucketedEdges.keys()]
        .sort((left, right) => left - right)
        .forEach((bucketKey) => {
            bucketedEdges.get(bucketKey)?.forEach((edge) => {
                if (edge.diff > COLOR_LOCAL_THRESHOLD) {
                    return;
                }
                union(edge.leftIndex, edge.rightIndex);
            });
        });

    const clusters = new Map<number, TriangleCluster>();

    triangles.forEach((triangle, triangleIndex) => {
        const root = find(triangleIndex);
        const existing = clusters.get(root);
        if (existing) {
            existing.triangles.push(triangle);
            return;
        }

        clusters.set(root, {
            id: root,
            triangles: [triangle],
            centroid: [
                sumRgb[root][0] / counts[root],
                sumRgb[root][1] / counts[root],
                sumRgb[root][2] / counts[root],
            ],
        });
    });

    const activeClusters = new Map(clusters);
    const clusterByTriangleId = new Map<string, number>();
    activeClusters.forEach((cluster) => {
        cluster.triangles.forEach((triangle) => {
            clusterByTriangleId.set(triangle.id, cluster.id);
        });
    });

    const clusterAdjacency = new Map<number, Map<number, { sharedEdgeCount: number; minDiff: number }>>();
    const linkClusters = (fromId: number, toId: number, diff: number) => {
        const neighbors = clusterAdjacency.get(fromId) ?? new Map<number, { sharedEdgeCount: number; minDiff: number }>();
        const current = neighbors.get(toId);
        if (current) {
            current.sharedEdgeCount += 1;
            current.minDiff = Math.min(current.minDiff, diff);
        } else {
            neighbors.set(toId, {
                sharedEdgeCount: 1,
                minDiff: diff,
            });
        }
        clusterAdjacency.set(fromId, neighbors);
    };

    adjacencyEdges.forEach((edge) => {
        const leftClusterId = clusterByTriangleId.get(triangles[edge.leftIndex].id);
        const rightClusterId = clusterByTriangleId.get(triangles[edge.rightIndex].id);
        if (
            leftClusterId === undefined ||
            rightClusterId === undefined ||
            leftClusterId === rightClusterId
        ) {
            return;
        }

        linkClusters(leftClusterId, rightClusterId, edge.diff);
        linkClusters(rightClusterId, leftClusterId, edge.diff);
    });

    const recomputeCentroid = (cluster: TriangleCluster): [number, number, number] =>
        averageRgb(cluster.triangles.map((triangle) => triangle.colorRgb));

    const mergeClusters = (sourceId: number, targetId: number) => {
        const source = activeClusters.get(sourceId);
        const target = activeClusters.get(targetId);
        if (!source || !target) {
            return;
        }

        target.triangles.push(...source.triangles);
        target.centroid = recomputeCentroid(target);
        source.triangles.forEach((triangle) => {
            clusterByTriangleId.set(triangle.id, targetId);
        });

        const sourceNeighbors = clusterAdjacency.get(sourceId) ?? new Map();
        sourceNeighbors.forEach((sourceLink, neighborId) => {
            if (neighborId === targetId || !activeClusters.has(neighborId)) {
                return;
            }

            const targetNeighbors = clusterAdjacency.get(targetId) ?? new Map<number, { sharedEdgeCount: number; minDiff: number }>();
            const targetLink = targetNeighbors.get(neighborId);
            if (targetLink) {
                targetLink.sharedEdgeCount += sourceLink.sharedEdgeCount;
                targetLink.minDiff = Math.min(targetLink.minDiff, sourceLink.minDiff);
            } else {
                targetNeighbors.set(neighborId, { ...sourceLink });
            }
            clusterAdjacency.set(targetId, targetNeighbors);

            const neighborLinks = clusterAdjacency.get(neighborId) ?? new Map<number, { sharedEdgeCount: number; minDiff: number }>();
            neighborLinks.delete(sourceId);
            const reverseLink = neighborLinks.get(targetId);
            if (reverseLink) {
                reverseLink.sharedEdgeCount += sourceLink.sharedEdgeCount;
                reverseLink.minDiff = Math.min(reverseLink.minDiff, sourceLink.minDiff);
            } else {
                neighborLinks.set(targetId, { ...sourceLink });
            }
            clusterAdjacency.set(neighborId, neighborLinks);
        });

        clusterAdjacency.get(targetId)?.delete(sourceId);
        clusterAdjacency.delete(sourceId);
        activeClusters.delete(sourceId);
    };

    let mergedAny = true;
    while (mergedAny) {
        mergedAny = false;

        const smallClusters = [...activeClusters.values()]
            .filter((cluster) => cluster.triangles.length <= SMALL_REGION_TRIANGLE_LIMIT)
            .sort((left, right) => left.triangles.length - right.triangles.length);

        for (const cluster of smallClusters) {
            if (!activeClusters.has(cluster.id)) {
                continue;
            }

            const targetId = [...(clusterAdjacency.get(cluster.id)?.entries() ?? [])]
                .filter(
                    ([neighborId, link]) =>
                        activeClusters.has(neighborId) && link.minDiff <= SMALL_REGION_MERGE_THRESHOLD,
                )
                .sort((left, right) => {
                    if (right[1].sharedEdgeCount !== left[1].sharedEdgeCount) {
                        return right[1].sharedEdgeCount - left[1].sharedEdgeCount;
                    }
                    if (left[1].minDiff !== right[1].minDiff) {
                        return left[1].minDiff - right[1].minDiff;
                    }
                    const leftSize = activeClusters.get(left[0])?.triangles.length ?? 0;
                    const rightSize = activeClusters.get(right[0])?.triangles.length ?? 0;
                    return rightSize - leftSize;
                })[0]?.[0];

            if (targetId === undefined) {
                continue;
            }

            mergeClusters(cluster.id, targetId);
            mergedAny = true;
        }
    }

    return [...activeClusters.values()];
};


export const REGION_CLUSTERING_DEBUG = {
    colorEdgeBucketSize: COLOR_EDGE_BUCKET_SIZE,
    colorLocalThreshold: COLOR_LOCAL_THRESHOLD,
    smallRegionTriangleLimit: SMALL_REGION_TRIANGLE_LIMIT,
    smallRegionMergeThreshold: SMALL_REGION_MERGE_THRESHOLD,
} as const;
export { buildColorRegions };
