import * as THREE from 'three';
import type { PartNode, ProjectionPartSource, ProjectionSharedChain } from '../../lib/preprocess';

export type PartSelectionMode = 'isolate' | 'wireframe';

export type PartWireframeEntry = {
    mesh: THREE.Mesh | THREE.SkinnedMesh;
    vertexIndices: number[];
    positions: Float32Array;
};

export const collectLeafIds = (parts: PartNode[], partId: string | null) => {
    if (partId === null) {
        return null;
    }

    const stack = [...parts];
    while (stack.length > 0) {
        const current = stack.pop();
        if (!current) {
            continue;
        }
        if (current.id === partId) {
            return new Set(current.leafIds);
        }
        stack.push(...current.children);
    }

    return new Set<string>();
};

export const buildWireframeEntries = (
    targetParts: ProjectionPartSource[],
): { entries: PartWireframeEntry[]; positionCount: number } => {
    const groupedIndices = new Map<THREE.Mesh | THREE.SkinnedMesh, number[]>();
    targetParts.forEach((part) => {
        const indices = groupedIndices.get(part.mesh) ?? [];
        part.triangles.forEach((triangle) => {
            const [a, b, c] = triangle.vertexIndices;
            indices.push(a, b, b, c, c, a);
        });
        groupedIndices.set(part.mesh, indices);
    });

    let positionCount = 0;
    const entries = [...groupedIndices.entries()].map(([mesh, vertexIndices]) => {
        positionCount += vertexIndices.length;
        return {
            mesh,
            vertexIndices,
            positions: new Float32Array(vertexIndices.length * 3),
        };
    });

    return { entries, positionCount };
};

export const buildSharedChainWireframeEntries = (
    sharedChains: ProjectionSharedChain[],
): { entries: PartWireframeEntry[]; positionCount: number } => {
    const groupedIndices = new Map<THREE.Mesh | THREE.SkinnedMesh, number[]>();
    sharedChains.forEach((chain) => {
        const indices = groupedIndices.get(chain.mesh) ?? [];
        for (let index = 0; index < chain.vertexIndices.length - 1; index += 1) {
            indices.push(chain.vertexIndices[index], chain.vertexIndices[index + 1]);
        }
        groupedIndices.set(chain.mesh, indices);
    });

    let positionCount = 0;
    const entries = [...groupedIndices.entries()].map(([mesh, vertexIndices]) => {
        positionCount += vertexIndices.length;
        return {
            mesh,
            vertexIndices,
            positions: new Float32Array(vertexIndices.length * 3),
        };
    });

    return { entries, positionCount };
};

export const updateWireframeEntries = (entries: PartWireframeEntry[]) => {
    const position = new THREE.Vector3();
    entries.forEach((entry) => {
        const positionAttribute = entry.mesh.geometry.getAttribute('position');
        entry.mesh.updateWorldMatrix(true, true);
        if (entry.mesh instanceof THREE.SkinnedMesh) {
            entry.mesh.skeleton.update();
        }

        entry.vertexIndices.forEach((vertexIndex, index) => {
            position.fromBufferAttribute(positionAttribute, vertexIndex);
            if (entry.mesh instanceof THREE.SkinnedMesh) {
                entry.mesh.applyBoneTransform(vertexIndex, position);
            }
            entry.mesh.localToWorld(position);
            const offset = index * 3;
            entry.positions[offset] = position.x;
            entry.positions[offset + 1] = position.y;
            entry.positions[offset + 2] = position.z;
        });
    });
};

export const createPartWireframe = (
    entries: PartWireframeEntry[],
    positionCount: number,
    color: number,
    options: {
        opacity?: number;
        lineWidth?: number;
    } = {},
) => {
    const mergedPositions = new Float32Array(positionCount * 3);
    writeWireframePositions(mergedPositions, entries);

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(mergedPositions, 3));
    return new THREE.LineSegments(
        geometry,
        new THREE.LineBasicMaterial({
            color,
            depthTest: false,
            depthWrite: false,
            transparent: true,
            opacity: options.opacity ?? 0.75,
            linewidth: options.lineWidth ?? 0.75,
            toneMapped: false,
        }),
    );
};

export const writeWireframeGeometry = (
    line: THREE.LineSegments,
    entries: PartWireframeEntry[],
) => {
    const attribute = line.geometry.getAttribute('position') as THREE.BufferAttribute;
    writeWireframePositions(attribute.array as Float32Array, entries);
    attribute.needsUpdate = true;
};

const writeWireframePositions = (
    target: Float32Array,
    entries: PartWireframeEntry[],
) => {
    let offset = 0;
    entries.forEach((entry) => {
        target.set(entry.positions, offset);
        offset += entry.positions.length;
    });
};

