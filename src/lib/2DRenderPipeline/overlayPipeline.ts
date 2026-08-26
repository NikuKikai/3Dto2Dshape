import * as THREE from 'three';
import type { ProjectionPartSource } from '../preprocess';
import { recordPerfSample } from '../perfLogger';
import type { ProjectionMaskState, ProjectionOverlaySettings } from '../2DRenderShared/types';
import { clear2DRenderComposition, compose2DRenderOverlay } from '../2DRenderStages/composition';
import { getCpuScreenProjector, getWebGpuScreenProjector } from '../2DRenderStages/meshProjection';
import { filterSmallProjectedPartShapes } from '../2DRenderStages/partFiltering';
import { shapeProjectedParts } from '../2DRenderStages/partShaping';

type RenderJob = {
    root: THREE.Object3D | null;
    viewportWidth: number;
    viewportHeight: number;
    parts: ProjectionPartSource[];
    maskState: ProjectionMaskState | null;
    settings: ProjectionOverlaySettings;
    visibleLeafIds: Set<string> | null;
    frameId: number;
    enqueuedAt: number;
};

export class OverlayRenderPipeline {
    private queuedJob: RenderJob | null = null;
    private processing = false;
    private droppedQueuedFrames = 0;

    isBusy() {
        return this.processing || this.queuedJob !== null;
    }

    async enqueue(
        canvas: HTMLCanvasElement | null,
        root: THREE.Object3D | null,
        viewportWidth: number,
        viewportHeight: number,
        parts: ProjectionPartSource[],
        maskState: ProjectionMaskState | null,
        settings: ProjectionOverlaySettings,
        visibleLeafIds: Set<string> | null,
        frameId: number,
    ) {
        if (!canvas || root === null || !maskState) {
            return;
        }

        if (this.isBusy()) {
            this.droppedQueuedFrames += 1;
            return;
        }

        this.queuedJob = {
            root,
            viewportWidth,
            viewportHeight,
            parts,
            maskState,
            settings,
            visibleLeafIds,
            frameId,
            enqueuedAt: performance.now(),
        };

        await this.processQueue(canvas);
    }

    private async processQueue(canvas: HTMLCanvasElement) {
        if (this.processing) {
            return;
        }

        this.processing = true;
        try {
            while (this.queuedJob) {
                const job = this.queuedJob;
                this.queuedJob = null;

                const overlayStart = performance.now();
                const queueDelayMs = overlayStart - job.enqueuedAt;

                if (
                    job.root === null ||
                    !job.maskState ||
                    job.viewportWidth <= 0 ||
                    job.viewportHeight <= 0 ||
                    !job.settings.enabled
                ) {
                    await clear2DRenderComposition(canvas, job.viewportWidth, job.viewportHeight);
                    continue;
                }

                const meshProjectionStage = job.settings.meshProjectionMode === 'cpu'
                    ? getCpuScreenProjector()
                    : getWebGpuScreenProjector();
                if (!meshProjectionStage.isSupported()) {
                    await clear2DRenderComposition(canvas, job.viewportWidth, job.viewportHeight);
                    continue;
                }

                const waitStart = performance.now();
                const ready = await meshProjectionStage.waitForFrame(job.frameId);
                const waitMs = performance.now() - waitStart;
                if (!ready) {
                    continue;
                }

                const frameLookupStart = performance.now();
                const frame = meshProjectionStage.getFrame(job.frameId);
                const frameLookupMs = performance.now() - frameLookupStart;
                if (!frame) {
                    continue;
                }

                const shapingStart = performance.now();
                const projectionResult = await shapeProjectedParts(
                    job.parts,
                    job.maskState,
                    job.settings,
                    job.visibleLeafIds,
                    frame,
                );
                const shapingMs = performance.now() - shapingStart;
                if (!projectionResult) {
                    continue;
                }

                const filterStart = performance.now();
                const filteredShapes = filterSmallProjectedPartShapes(projectionResult.shapes);
                const filterMs = performance.now() - filterStart;

                const composeStart = performance.now();
                await compose2DRenderOverlay(
                    canvas,
                    filteredShapes,
                    job.viewportWidth,
                    job.viewportHeight,
                    job.settings,
                    projectionResult.depthAtlas,
                );
                const composeMs = performance.now() - composeStart;
                const overlayMs = performance.now() - overlayStart;

                recordPerfSample({
                    label: 'overlay-frame',
                    values: {
                        'Meta: queued frame delay': queueDelayMs,
                        'Step 1 CPU/GPU: wait for mesh projection': waitMs,
                        'Step 2 CPU: fetch projected mesh frame': frameLookupMs,
                        'Step 3-5 CPU/GPU: rasterize and shape 2D parts': shapingMs,
                        'Step 6 CPU: filter small screen loops': filterMs,
                        'Step 7 GPU: compose final 2D render': composeMs,
                        'Meta: dropped queued frames': this.droppedQueuedFrames,
                        'Total: right viewport frame': overlayMs,
                    },
                });
                this.droppedQueuedFrames = 0;
            }
        } finally {
            this.processing = false;
            if (this.queuedJob) {
                await this.processQueue(canvas);
            }
        }
    }
}

