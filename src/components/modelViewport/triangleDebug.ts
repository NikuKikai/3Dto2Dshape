import * as THREE from 'three';
import { getTriangleSampleDebugInfo } from '../../lib/preprocess';

const POSITION_KEY_EPSILON = 1e-4;

const getPositionKey = (
    positionAttribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
    vertexIndex: number,
) => {
    const x = Math.round(positionAttribute.getX(vertexIndex) / POSITION_KEY_EPSILON);
    const y = Math.round(positionAttribute.getY(vertexIndex) / POSITION_KEY_EPSILON);
    const z = Math.round(positionAttribute.getZ(vertexIndex) / POSITION_KEY_EPSILON);
    return `${x},${y},${z}`;
};

export const getIntersectionMaterialIndex = (
    geometry: THREE.BufferGeometry,
    intersection: THREE.Intersection<THREE.Object3D>,
) => {
    const faceMaterialIndex = intersection.face?.materialIndex;
    if (typeof faceMaterialIndex === 'number') {
        return faceMaterialIndex;
    }

    if (intersection.faceIndex === undefined || intersection.faceIndex === null) {
        return null;
    }

    const triangleOffset = intersection.faceIndex * 3;
    const group = geometry.groups.find(
        (candidate) => triangleOffset >= candidate.start && triangleOffset < candidate.start + candidate.count,
    );
    return group?.materialIndex ?? null;
};

const getTriangleVertexIndices = (geometry: THREE.BufferGeometry, faceIndex: number) => {
    const index = geometry.getIndex();
    if (!index) {
        return null;
    }

    const base = faceIndex * 3;
    if (base + 2 >= index.count) {
        return null;
    }

    return [
        Number(index.getX(base)),
        Number(index.getX(base + 1)),
        Number(index.getX(base + 2)),
    ] as [number, number, number];
};

export const getAdjacentFaceIndices = (geometry: THREE.BufferGeometry, faceIndex: number) => {
    const index = geometry.getIndex();
    const position = geometry.getAttribute('position');
    if (!index) {
        return [];
    }

    const target = getTriangleVertexIndices(geometry, faceIndex);
    if (!target) {
        return [];
    }

    const targetEdges = new Set([
        [getPositionKey(position, target[0]), getPositionKey(position, target[1])].sort().join('|'),
        [getPositionKey(position, target[1]), getPositionKey(position, target[2])].sort().join('|'),
        [getPositionKey(position, target[2]), getPositionKey(position, target[0])].sort().join('|'),
    ]);
    const adjacent: number[] = [];

    for (let candidateFaceIndex = 0; candidateFaceIndex < index.count / 3; candidateFaceIndex += 1) {
        if (candidateFaceIndex === faceIndex) {
            continue;
        }

        const candidate = getTriangleVertexIndices(geometry, candidateFaceIndex);
        if (!candidate) {
            continue;
        }

        const candidateEdges = [
            [getPositionKey(position, candidate[0]), getPositionKey(position, candidate[1])].sort().join('|'),
            [getPositionKey(position, candidate[1]), getPositionKey(position, candidate[2])].sort().join('|'),
            [getPositionKey(position, candidate[2]), getPositionKey(position, candidate[0])].sort().join('|'),
        ];
        if (candidateEdges.some((edge) => targetEdges.has(edge))) {
            adjacent.push(candidateFaceIndex);
        }
    }

    return adjacent;
};

const getVertexWorldPosition = (
    mesh: THREE.Mesh | THREE.SkinnedMesh,
    vertexIndex: number,
    target: THREE.Vector3,
) => {
    const position = mesh.geometry.getAttribute('position');
    target.fromBufferAttribute(position, vertexIndex);

    if (mesh instanceof THREE.SkinnedMesh) {
        mesh.applyBoneTransform(vertexIndex, target);
    }

    return mesh.localToWorld(target);
};

export const buildTriangleDebugLines = (
    mesh: THREE.Mesh | THREE.SkinnedMesh,
    faceIndices: number[],
) => {
    const geometry = mesh.geometry;
    const uniqueEdges = new Set<string>();
    const positions: number[] = [];
    const start = new THREE.Vector3();
    const end = new THREE.Vector3();

    faceIndices.forEach((faceIndex) => {
        const triangle = getTriangleVertexIndices(geometry, faceIndex);
        if (!triangle) {
            return;
        }

        const edges: Array<[number, number]> = [
            [triangle[0], triangle[1]],
            [triangle[1], triangle[2]],
            [triangle[2], triangle[0]],
        ];

        edges.forEach(([left, right]) => {
            const edgeKey = `${Math.min(left, right)}-${Math.max(left, right)}`;
            if (uniqueEdges.has(edgeKey)) {
                return;
            }
            uniqueEdges.add(edgeKey);

            getVertexWorldPosition(mesh, left, start);
            getVertexWorldPosition(mesh, right, end);
            positions.push(start.x, start.y, start.z, end.x, end.y, end.z);
        });
    });

    const lineGeometry = new THREE.BufferGeometry();
    lineGeometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    return new THREE.LineSegments(
        lineGeometry,
        new THREE.LineBasicMaterial({
            color: 0x00ff66,
            depthTest: false,
            toneMapped: false,
        }),
    );
};

export const logTriangleDebugInfo = (intersection: THREE.Intersection<THREE.Object3D>) => {
    const object = intersection.object;
    if (!(object instanceof THREE.Mesh || object instanceof THREE.SkinnedMesh)) {
        return;
    }

    if (intersection.faceIndex === undefined || intersection.faceIndex === null) {
        return;
    }

    const materialIndex = getIntersectionMaterialIndex(object.geometry, intersection);
    if (materialIndex === null) {
        return;
    }

    const material = Array.isArray(object.material) ? object.material[materialIndex] : object.material;
    if (!material) {
        return;
    }

    const vertexIndices = getTriangleVertexIndices(object.geometry, intersection.faceIndex);
    if (!vertexIndices) {
        return;
    }

    const sample = getTriangleSampleDebugInfo(object.geometry, material, vertexIndices);
    const materialWithExtras = material as THREE.Material & {
        color?: THREE.Color;
        emissive?: THREE.Color;
        specular?: THREE.Color;
        map?: THREE.Texture | null;
        alphaMap?: THREE.Texture | null;
    };

    console.groupCollapsed(`Triangle debug | face ${intersection.faceIndex}`);
    console.log('mesh', {
        name: object.name,
        uuid: object.uuid,
        type: object.type,
    });
    console.log('material', {
        index: materialIndex,
        name: material.name,
        type: material.type,
        color: materialWithExtras.color?.getHexString()?.toUpperCase() ?? null,
        emissive: materialWithExtras.emissive?.getHexString()?.toUpperCase() ?? null,
        specular: materialWithExtras.specular?.getHexString()?.toUpperCase() ?? null,
        opacity: material.opacity,
        transparent: material.transparent,
    });
    console.log('textures', {
        mapColorSpace: materialWithExtras.map?.colorSpace ?? null,
        mapFileName:
            (
                materialWithExtras.map as THREE.Texture & {
                    userData?: { MMD?: { mapFileName?: string } };
                }
            )?.userData?.MMD?.mapFileName ?? null,
        alphaMapPresent: Boolean(materialWithExtras.alphaMap),
    });
    console.log('triangle', {
        faceIndex: intersection.faceIndex,
        vertexIndices,
        uv: sample.uv,
        materialColor: sample.materialColor,
        textureColor: sample.textureColor,
        finalColor: sample.finalColor,
        visibleColorOnBlack: sample.visibleColorOnBlack,
    });
    console.groupEnd();
};

