import type { GpuDepthAtlasState } from '../partRasterization/rasterizer';
import type { ProjectionPartSource } from '../../preprocess';
import { recordPerfSample } from '../../perfLogger';
import type { ProjectionFrameResult } from '../meshProjection';
import type { ProjectionMaskState, ProjectionOverlaySettings } from '../../2DRenderShared/types';
import { getGpuPartRasterizer } from '../partRasterization/rasterizer';
import { buildProjectedPartShapeFromRasterData } from './partAssembler';

export const shapeProjectedParts = async (
    parts: ProjectionPartSource[],
    state: ProjectionMaskState | null,
    settings: ProjectionOverlaySettings,
    visibleLeafIds: Set<string> | null,
    frame: ProjectionFrameResult,
) => {
    if (!state) {
        return null;
    }

    const filteredParts = parts.filter(
        (part) =>
            part.triangleCount >= settings.minTriangleCount &&
            (visibleLeafIds ? visibleLeafIds.has(part.leafId) : true),
    );
    if (filteredParts.length === 0) {
        return {
            shapes: [],
            depthAtlas: null as GpuDepthAtlasState | null,
        };
    }

    const rasterizer = getGpuPartRasterizer();
    const prepareStart = performance.now();
    const preparedParts = filteredParts
        .map((part) => {
            const gpuProjection = frame.getGpuProjection(part.mesh);
            const partBounds = frame.getPartBounds(part.leafId);
            if (!gpuProjection || !gpuProjection.velocityOutputBuffer || !partBounds) {
                return null;
            }

            return {
                part,
                gpuProjection,
                partBounds,
                sharedChains: state.sharedChains,
            };
        })
        .filter(
            (
                preparedPart,
            ): preparedPart is {
                part: ProjectionPartSource;
                gpuProjection: NonNullable<ReturnType<typeof frame.getGpuProjection>>;
                partBounds: NonNullable<ReturnType<typeof frame.getPartBounds>>;
                sharedChains: ProjectionMaskState['sharedChains'];
            } => preparedPart !== null,
        );
    const prepareMs = performance.now() - prepareStart;

    const rasterStart = performance.now();
    const rasterResults = await rasterizer.rasterizeBatch(preparedParts);
    const rasterMs = performance.now() - rasterStart;
    const depthAtlas = rasterizer.getDepthAtlasState();

    let buildSharedChainsMs = 0;
    let extractLoopsMs = 0;
    let simplifyLoopsMs = 0;
    let motionDragMs = 0;
    let finalizeShapeMs = 0;
    const buildStart = performance.now();
    const shapes = preparedParts
        .map((preparedPart, index) => {
            const rasterData = rasterResults[index] ?? null;
            if (!rasterData) {
                return null;
            }

            const result = buildProjectedPartShapeFromRasterData(
                preparedPart.part,
                state,
                settings,
                visibleLeafIds,
                rasterData,
            );
            buildSharedChainsMs += result.timings.buildSharedChains;
            extractLoopsMs += result.timings.extractLoops;
            simplifyLoopsMs += result.timings.simplifyLoops;
            motionDragMs += result.timings.motionDrag;
            finalizeShapeMs += result.timings.finalizeShape;
            return result.shape;
        })
        .filter((part): part is NonNullable<typeof part> => part !== null)
        .sort((left, right) => right.depth - left.depth);
    const buildTotalMs = performance.now() - buildStart;

    recordPerfSample({
        label: 'part-shaping',
        values: {
            'Step 5.1 CPU: prepare rasterized part data': prepareMs,
            'Step 5.2 CPU/GPU: rasterize part masks and depth atlas': rasterMs,
            'Step 5.3 CPU: prepare shared-chain constraints': buildSharedChainsMs,
            'Step 5.4 CPU: extract contour loops': extractLoopsMs,
            'Step 5.5 CPU: simplify constrained loops': simplifyLoopsMs,
            'Step 5.6 CPU: apply motion drag': motionDragMs,
            'Step 5.7 CPU: assemble renderable part shapes': finalizeShapeMs,
            'Total: part shaping': buildTotalMs + rasterMs + prepareMs,
        },
    });

    return {
        shapes,
        depthAtlas,
    };
};

