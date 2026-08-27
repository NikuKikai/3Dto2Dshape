import type { ProjectionSharedChain } from '../preprocess';

export type ProjectionOverlaySettings = {
    enabled: boolean;
    meshProjectionMode: 'cpu' | 'gpu';
    simplifyEpsilon: number;
    strokeWidth: number;
    showContours: boolean;
    showSharedChains: boolean;
    motionFieldMode: 'off' | 'velocity' | 'acceleration';
    opacity: number;
    minTriangleCount: number;
    motionVelocityDragStrength: number;
    motionVelocityNormalThreshold: number;
    motionVelocityNormalInfluence: number;
    motionAccelerationStrength: number;
    motionDecelerationStrength: number;
    motionAccelerationNormalThreshold: number;
    motionAccelerationNormalInfluence: number;
    motionDragMaxPixels: number;
    showPerformanceLog: boolean;
};

export type ProjectedPartShape = {
    leafId: string;
    color: string;
    depth: number;
    loops: Array<Array<{ x: number; y: number }>>;
    loopSharedRanges: number[][];
    motionField: {
        width: number;
        height: number;
        offsetX: number;
        offsetY: number;
        vectors: Float32Array;
    };
    rasterBounds: {
        width: number;
        height: number;
        offsetX: number;
        offsetY: number;
    };
    atlasRegion: {
        atlasX: number;
        atlasY: number;
        atlasWidth: number;
        atlasHeight: number;
    };
};

export type ProjectionMaskState = {
    sharedChains: ProjectionSharedChain[];
};

export type Point2D = { x: number; y: number };

export type MaskBounds = {
    width: number;
    height: number;
    offsetX: number;
    offsetY: number;
};

export type ProjectedSharedChain = {
    id: string;
    originalPoints: Point2D[];
    simplifiedPoints: Point2D[];
};

export type MeshProjectionCache = {
    width: number;
    height: number;
    screenX: Float32Array;
    screenY: Float32Array;
    depth: Float32Array;
};

