import * as THREE from 'three';
import type { GeometryGroup, MaterialDebugInfo, PartNode, ProjectionPartSource, SegmentationResult, TriangleRecord } from './types';
import { buildColorRegions, REGION_CLUSTERING_DEBUG } from './regionClustering';
import { buildProjectionSharedChains } from './sharedChains';
import {
    TRIANGLE_COLOR_SAMPLE_MODE,
    TRIANGLE_INTERIOR_SAMPLE_BARYCENTRICS,
    colorLabelFromColor,
    getTextureDebugInfo,
    getTriangleColor,
    rgbToHex,
} from './textureSampling';

const MODEL_MATERIAL_EXCLUSION_KEYWORDS: Record<string, string[]> = {
    Corin: ['髪+'],
};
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


const getGeometryGroups = (geometry: THREE.BufferGeometry, materialCount: number): GeometryGroup[] => {
    if (geometry.groups.length > 0) {
        return geometry.groups
            .filter((group) => group.materialIndex !== undefined && group.materialIndex >= 0)
            .map((group) => ({
                start: group.start,
                count: group.count,
                materialIndex: group.materialIndex as number,
            }));
    }

    const fallbackCount = geometry.index ? geometry.index.count : geometry.getAttribute('position').count;
    return materialCount > 0
        ? [
            {
                start: 0,
                count: fallbackCount,
                materialIndex: 0,
            },
        ]
        : [];
};

const ensureIndexedGeometry = (geometry: THREE.BufferGeometry) => {
    if (geometry.index) {
        return geometry;
    }

    const indexedGeometry = geometry.clone();
    const position = geometry.getAttribute('position');
    const indices = Array.from({ length: position.count }, (_, index) => index);
    indexedGeometry.setIndex(indices);
    return indexedGeometry;
};


const cloneLeafMaterial = (material: THREE.Material) => {
    const sourceMaterial = material as THREE.Material & {
        map?: THREE.Texture | null;
        alphaMap?: THREE.Texture | null;
        color?: THREE.Color;
        side?: THREE.Side;
        alphaTest?: number;
    };

    return new THREE.MeshBasicMaterial({
        map: sourceMaterial.map ?? null,
        alphaMap: sourceMaterial.alphaMap ?? null,
        color: sourceMaterial.color?.clone() ?? new THREE.Color(0xffffff),
        side: sourceMaterial.side ?? THREE.FrontSide,
        transparent: material.transparent,
        opacity: material.opacity,
        alphaTest: sourceMaterial.alphaTest ?? 0,
    });
};

const shouldExcludeMaterialForModel = (modelName: string | null | undefined, materialName: string) => {
    if (!modelName) {
        return false;
    }

    const keywords = MODEL_MATERIAL_EXCLUSION_KEYWORDS[modelName];
    if (!keywords || keywords.length === 0) {
        return false;
    }

    return keywords.some((keyword) => materialName.includes(keyword));
};

const buildMeshSegmentation = (
    mesh: THREE.Mesh | THREE.SkinnedMesh,
    leafMaterialMap: Map<string, THREE.Material>,
    debugMaterials: MaterialDebugInfo[],
    projectionParts: ProjectionPartSource[],
    modelName: string | null | undefined,
) => {
    const indexedGeometry = ensureIndexedGeometry(mesh.geometry);
    const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const groups = getGeometryGroups(indexedGeometry, materials.length);
    const indexArray = indexedGeometry.index!.array;
    const uvAttribute = indexedGeometry.getAttribute('uv');
    const positionAttribute = indexedGeometry.getAttribute('position');
    const nextIndexValues: number[] = [];
    const nextGroups: Array<{ start: number; count: number; materialIndex: number }> = [];
    const nextMaterials: THREE.Material[] = [];
    const meshPartNodes: PartNode[] = [];
    const leafIdByMaterialIndex: string[] = [];

    groups.forEach((group, groupIndex) => {
        const material = materials[group.materialIndex];
        if (!material) {
            return;
        }

        const materialName = material.name?.trim() || `material-${group.materialIndex}`;
        if (shouldExcludeMaterialForModel(modelName, materialName)) {
            return;
        }
        const materialNodeChildren: PartNode[] = [];
        const materialLeafIds: string[] = [];
        const materialTriangleCount = Math.floor(group.count / 3);
        const materialTriangles: TriangleRecord[] = [];
        const sampledColors = new Set<string>();

        for (let offset = group.start; offset < group.start + group.count; offset += 3) {
            const vertexIndices: [number, number, number] = [
                Number(indexArray[offset]),
                Number(indexArray[offset + 1]),
                Number(indexArray[offset + 2]),
            ];
            const color = getTriangleColor(uvAttribute, material, vertexIndices);
            const triangleId = `${mesh.uuid}-g${groupIndex}-t${offset}`;
            const triangle: TriangleRecord = {
                id: triangleId,
                vertexIndices,
                vertexPositionKeys: [
                    getPositionKey(positionAttribute, vertexIndices[0]),
                    getPositionKey(positionAttribute, vertexIndices[1]),
                    getPositionKey(positionAttribute, vertexIndices[2]),
                ],
                colorRgb: color.rgb,
                colorLabel: color.label,
            };
            if (sampledColors.size < 5) {
                sampledColors.add(color.label);
            }
            materialTriangles.push(triangle);
        }

        const texturedMaterial = material as THREE.Material & {
            map?: THREE.Texture | null;
            color?: THREE.Color;
            userData?: { MMD?: { mapFileName?: string } };
        };
        const textureDebug = getTextureDebugInfo(texturedMaterial.map);
        debugMaterials.push({
            materialName,
            ...textureDebug,
            mapFileName: textureDebug.mapFileName ?? texturedMaterial.userData?.MMD?.mapFileName ?? null,
            materialColor: colorLabelFromColor(texturedMaterial.color?.clone() ?? new THREE.Color(1, 1, 1)),
            sampleColors: [...sampledColors],
        });

        buildColorRegions(materialTriangles)
            .sort((left, right) => right.triangles.length - left.triangles.length)
            .forEach((cluster, clusterIndex) => {
                const centroid = cluster.centroid;
                const colorLabel = rgbToHex([
                    Math.round(centroid[0]),
                    Math.round(centroid[1]),
                    Math.round(centroid[2]),
                ]);
                const colorChildren: PartNode[] = [];
                const colorLeafIds: string[] = [];

                const leafId = `${mesh.uuid}-g${groupIndex}-m${group.materialIndex}-cg${clusterIndex}`;
                const leafMaterial = cloneLeafMaterial(material);
                leafMaterialMap.set(leafId, leafMaterial);
                nextMaterials.push(leafMaterial);
                leafIdByMaterialIndex.push(leafId);

                const start = nextIndexValues.length;
                cluster.triangles.forEach((triangle) => {
                    nextIndexValues.push(...triangle.vertexIndices);
                });
                const count = cluster.triangles.length * 3;
                nextGroups.push({
                    start,
                    count,
                    materialIndex: nextMaterials.length - 1,
                });
                if (cluster.triangles.length >= 4) {
                    projectionParts.push({
                        leafId,
                        mesh,
                        triangleCount: cluster.triangles.length,
                        color: colorLabel,
                        triangles: cluster.triangles.map((triangle) => ({
                            vertexIndices: triangle.vertexIndices,
                            vertexPositionKeys: triangle.vertexPositionKeys,
                        })),
                    });
                }

                const componentNode: PartNode = {
                    id: leafId,
                    label: 'Region',
                    depth: 2,
                    triangleCount: cluster.triangles.length,
                    leafIds: [leafId],
                    swatchColor: colorLabel,
                    children: [],
                };
                colorChildren.push(componentNode);
                colorLeafIds.push(leafId);
                materialLeafIds.push(leafId);

                colorChildren.sort((left, right) => right.triangleCount - left.triangleCount);
                materialNodeChildren.push({
                    id: `${mesh.uuid}-g${groupIndex}-m${group.materialIndex}-cg${clusterIndex}`,
                    label: colorLabel,
                    depth: 1,
                    triangleCount: cluster.triangles.length,
                    leafIds: colorLeafIds,
                    swatchColor: colorLabel,
                    children: colorChildren,
                });
            });

        materialNodeChildren.sort((left, right) => right.triangleCount - left.triangleCount);
        meshPartNodes.push({
            id: `${mesh.uuid}-g${groupIndex}-m${group.materialIndex}`,
            label: materialName,
            depth: 0,
            triangleCount: materialTriangleCount,
            leafIds: materialLeafIds,
            swatchColor: undefined,
            children: materialNodeChildren,
        });
    });

    const segmentedGeometry = indexedGeometry.clone();
    segmentedGeometry.clearGroups();
    segmentedGeometry.setIndex(nextIndexValues);
    nextGroups.forEach((group) => {
        segmentedGeometry.addGroup(group.start, group.count, group.materialIndex);
    });

    mesh.geometry = segmentedGeometry;
    mesh.material = nextMaterials;
    mesh.userData.partLeafIdByMaterialIndex = leafIdByMaterialIndex;

    return meshPartNodes;
};

export const splitModelParts = (
    root: THREE.Object3D,
    modelName: string | null | undefined = root.name,
): SegmentationResult => {
    const leafMaterialMap = new Map<string, THREE.Material>();
    const parts: PartNode[] = [];
    const debugMaterials: MaterialDebugInfo[] = [];
    const projectionParts: ProjectionPartSource[] = [];

    root.traverse((node) => {
        if (!(node instanceof THREE.Mesh || node instanceof THREE.SkinnedMesh)) {
            return;
        }

        parts.push(
            ...buildMeshSegmentation(
                node,
                leafMaterialMap,
                debugMaterials,
                projectionParts,
                modelName,
            ),
        );
    });

    const projectionSharedChains = buildProjectionSharedChains(projectionParts);

    return {
        parts: parts.sort((left, right) => right.triangleCount - left.triangleCount),
        leafMaterialMap,
        debugMaterials,
        projectionParts,
        projectionSharedChains,
    };
};

export const MODEL_PARTS_DEBUG = {
    colorEdgeBucketSize: REGION_CLUSTERING_DEBUG.colorEdgeBucketSize,
    colorLocalThreshold: REGION_CLUSTERING_DEBUG.colorLocalThreshold,
    smallRegionTriangleLimit: REGION_CLUSTERING_DEBUG.smallRegionTriangleLimit,
    smallRegionMergeThreshold: REGION_CLUSTERING_DEBUG.smallRegionMergeThreshold,
    triangleColorSampleMode: TRIANGLE_COLOR_SAMPLE_MODE,
    triangleInteriorSampleBarycentrics: TRIANGLE_INTERIOR_SAMPLE_BARYCENTRICS,
    connectivityMode: 'shared-position-edge',
    positionKeyEpsilon: POSITION_KEY_EPSILON,
} as const;
