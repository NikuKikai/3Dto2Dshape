import * as THREE from 'three';

export type PartNode = {
    id: string;
    label: string;
    depth: number;
    triangleCount: number;
    leafIds: string[];
    swatchColor?: string;
    children: PartNode[];
};

export type GeometryGroup = {
    start: number;
    count: number;
    materialIndex: number;
};

export type TriangleRecord = {
    id: string;
    vertexIndices: [number, number, number];
    vertexPositionKeys: [string, string, string];
    colorRgb: [number, number, number];
    colorLabel: string;
};

export type TriangleAdjacencyEdge = {
    leftIndex: number;
    rightIndex: number;
    diff: number;
    bucket: number;
};

export type TriangleCluster = {
    id: number;
    triangles: TriangleRecord[];
    centroid: [number, number, number];
};

export type SegmentationResult = {
    parts: PartNode[];
    leafMaterialMap: Map<string, THREE.Material>;
    debugMaterials: MaterialDebugInfo[];
    projectionParts: ProjectionPartSource[];
    projectionSharedChains: ProjectionSharedChain[];
};

export type MeshPartLookup = {
    meshUuid: string;
    leafIdByMaterialIndex: string[];
};

export type MaterialDebugInfo = {
    materialName: string;
    mapPresent: boolean;
    mapKind: string;
    mapFileName: string | null;
    materialColor: string;
    imageWidth: number | null;
    imageHeight: number | null;
    sampleColors: string[];
};

export type ProjectionTriangleSource = {
    vertexIndices: [number, number, number];
    vertexPositionKeys: [string, string, string];
};

export type ProjectionPartSource = {
    leafId: string;
    mesh: THREE.Mesh | THREE.SkinnedMesh;
    triangleCount: number;
    color: string;
    triangles: ProjectionTriangleSource[];
};

export type ProjectionSharedChain = {
    id: string;
    mesh: THREE.Mesh | THREE.SkinnedMesh;
    leafIds: [string, string];
    vertexIndices: number[];
    vertexPositionKeys: string[];
};

export type TriangleSampleDebugInfo = {
    uv: [number, number] | null;
    materialColor: {
        rgb: [number, number, number];
        hex: string;
    };
    textureColor: {
        rgb: [number, number, number];
        hex: string;
        alpha: number;
    } | null;
    finalColor: {
        rgb: [number, number, number];
        hex: string;
    };
    visibleColorOnBlack: {
        rgb: [number, number, number];
        hex: string;
        alpha: number;
    };
};

