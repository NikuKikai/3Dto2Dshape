import type { GpuRasterizedPartData } from '../partRasterization/rasterizer';
import type { ProjectionPartSource } from '../../preprocess';
import { polygonArea } from '../../2DRenderShared/geometry';
import type {
    ProjectedPartShape,
    ProjectionMaskState,
    ProjectionOverlaySettings,
} from '../../2DRenderShared/types';
import { simplifyLoopWithSharedRanges } from './contourSimplification';
import { extractLoopsFromMask } from './contourExtraction';
import { applyMotionDragToLoops } from './motionDrag';

export const buildProjectedPartShapeFromRasterData = (
    part: ProjectionPartSource,
    state: ProjectionMaskState,
    settings: ProjectionOverlaySettings,
    visibleLeafIds: Set<string> | null,
    rasterData: GpuRasterizedPartData,
) => {
    const sharedChainsStart = performance.now();
    void part;
    void state;
    void visibleLeafIds;
    const buildSharedChainsMs = performance.now() - sharedChainsStart;

    const extractLoopsStart = performance.now();
    const extractedLoops = extractLoopsFromMask(
        rasterData.occupied,
        rasterData.width,
        rasterData.height,
        rasterData.offsetX,
        rasterData.offsetY,
    );
    const extractLoopsMs = performance.now() - extractLoopsStart;

    const simplifyLoopsStart = performance.now();
    const simplifiedLoopResults = extractedLoops
        .map((loop) =>
            simplifyLoopWithSharedRanges(
                loop,
                settings.simplifyEpsilon,
                rasterData.sharedChainMask,
                rasterData.width,
                rasterData.height,
                rasterData.offsetX,
                rasterData.offsetY,
            ),
        )
        .filter((result) => result.loop.length >= 3 && Math.abs(polygonArea(result.loop)) > 6);
    const simplifiedLoops = simplifiedLoopResults.map((result) => result.loop);
    const loopSharedRanges = simplifiedLoopResults.map((result) => result.sharedRanges);
    const simplifyLoopsMs = performance.now() - simplifyLoopsStart;

    const motionDragStart = performance.now();
    const loops = applyMotionDragToLoops(
        simplifiedLoops,
        rasterData.motion,
        rasterData.sharedChainMask,
        rasterData.width,
        rasterData.height,
        rasterData.offsetX,
        rasterData.offsetY,
        settings,
    );
    const motionDragMs = performance.now() - motionDragStart;

    if (loops.length === 0) {
        return {
            shape: null,
            timings: {
                buildSharedChains: buildSharedChainsMs,
                extractLoops: extractLoopsMs,
                simplifyLoops: simplifyLoopsMs,
                motionDrag: motionDragMs,
                finalizeShape: 0,
            },
        };
    }

    const finalizeShapeStart = performance.now();
    const shape = {
        leafId: part.leafId,
        color: part.color,
        depth: rasterData.nearestDepth,
        loops,
        loopSharedRanges,
        motionField: {
            width: rasterData.width,
            height: rasterData.height,
            offsetX: rasterData.offsetX,
            offsetY: rasterData.offsetY,
            vectors: rasterData.motion,
        },
        rasterBounds: {
            width: rasterData.width,
            height: rasterData.height,
            offsetX: rasterData.offsetX,
            offsetY: rasterData.offsetY,
        },
        atlasRegion: {
            atlasX: rasterData.atlasX,
            atlasY: rasterData.atlasY,
            atlasWidth: rasterData.atlasWidth,
            atlasHeight: rasterData.atlasHeight,
        },
    } satisfies ProjectedPartShape;
    const finalizeShapeMs = performance.now() - finalizeShapeStart;

    return {
        shape,
        timings: {
            buildSharedChains: buildSharedChainsMs,
            extractLoops: extractLoopsMs,
            simplifyLoops: simplifyLoopsMs,
            motionDrag: motionDragMs,
            finalizeShape: finalizeShapeMs,
        },
    };
};

