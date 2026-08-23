import type { Point2D } from '../../2DRenderShared/types';

type ContourExtractionModule = {
    HEAPU8: Uint8Array;
    HEAPU32: Uint32Array;
    HEAP32: Int32Array;
    _malloc: (size: number) => number;
    _free: (pointer: number) => void;
    _extract_loops_from_mask: (
        occupiedPointer: number,
        width: number,
        height: number,
        offsetX: number,
        offsetY: number,
        loopOffsetsPointer: number,
        maxLoops: number,
        pointsPointer: number,
        maxPoints: number,
        countsPointer: number,
    ) => number;
};

type ContourExtractionModuleFactory = (options?: {
    locateFile?: (path: string) => string;
}) => Promise<ContourExtractionModule>;

declare global {
    interface Window {
        ContourExtractionModule?: ContourExtractionModuleFactory;
    }
}

let wasmModule: ContourExtractionModule | null = null;
let loadPromise: Promise<ContourExtractionModule | null> | null = null;
let loadFailed = false;

const scriptUrl = '/wasm/contour-extraction.js';
const wasmUrl = '/wasm/contour-extraction.wasm';

const loadScript = () =>
    new Promise<void>((resolve, reject) => {
        const existing = document.querySelector<HTMLScriptElement>(`script[data-contour-wasm="true"]`);
        if (existing) {
            existing.addEventListener('load', () => resolve(), { once: true });
            existing.addEventListener('error', () => reject(new Error('Failed to load contour WASM script.')), {
                once: true,
            });
            return;
        }

        const script = document.createElement('script');
        script.src = scriptUrl;
        script.async = true;
        script.dataset.contourWasm = 'true';
        script.onload = () => resolve();
        script.onerror = () => reject(new Error('Failed to load contour WASM script.'));
        document.head.appendChild(script);
    });

export const preloadContourExtractionWasm = () => {
    if (wasmModule || loadFailed || typeof window === 'undefined') {
        return;
    }

    loadPromise ??= (async () => {
        try {
            await loadScript();
            const factory = window.ContourExtractionModule;
            if (!factory) {
                throw new Error('ContourExtractionModule factory was not registered.');
            }
            wasmModule = await factory({
                locateFile: (path) => (path.endsWith('.wasm') ? wasmUrl : path),
            });
            return wasmModule;
        } catch (error) {
            loadFailed = true;
            console.warn('Contour extraction WASM unavailable. Using TypeScript fallback.', error);
            return null;
        }
    })();
};

export const extractLoopsFromMaskWasm = (
    occupied: Uint8Array,
    width: number,
    height: number,
    offsetX: number,
    offsetY: number,
) => {
    preloadContourExtractionWasm();
    const module = wasmModule;
    if (!module) {
        return null;
    }

    const occupiedByteLength = occupied.byteLength;
    const maxPoints = Math.max(1, width * height * 4);
    const maxLoops = maxPoints;
    const loopOffsetsByteLength = maxLoops * Uint32Array.BYTES_PER_ELEMENT;
    const pointsByteLength = maxPoints * 2 * Int32Array.BYTES_PER_ELEMENT;
    const countsByteLength = 3 * Uint32Array.BYTES_PER_ELEMENT;

    const occupiedPointer = module._malloc(occupiedByteLength);
    const loopOffsetsPointer = module._malloc(loopOffsetsByteLength);
    const pointsPointer = module._malloc(pointsByteLength);
    const countsPointer = module._malloc(countsByteLength);

    try {
        module.HEAPU8.set(occupied, occupiedPointer);
        const ok = module._extract_loops_from_mask(
            occupiedPointer,
            width,
            height,
            offsetX,
            offsetY,
            loopOffsetsPointer,
            maxLoops,
            pointsPointer,
            maxPoints,
            countsPointer,
        );
        if (ok !== 1) {
            return null;
        }

        const counts = module.HEAPU32.subarray(
            countsPointer / Uint32Array.BYTES_PER_ELEMENT,
            countsPointer / Uint32Array.BYTES_PER_ELEMENT + 3,
        );
        const loopCount = counts[0];
        const pointCount = counts[1];
        const overflow = counts[2] === 1;
        if (overflow) {
            return null;
        }

        const loopOffsets = module.HEAPU32.subarray(
            loopOffsetsPointer / Uint32Array.BYTES_PER_ELEMENT,
            loopOffsetsPointer / Uint32Array.BYTES_PER_ELEMENT + loopCount,
        );
        const points = module.HEAP32.subarray(
            pointsPointer / Int32Array.BYTES_PER_ELEMENT,
            pointsPointer / Int32Array.BYTES_PER_ELEMENT + pointCount * 2,
        );

        const loops: Point2D[][] = [];
        for (let loopIndex = 0; loopIndex < loopCount; loopIndex += 1) {
            const start = loopOffsets[loopIndex];
            const end = loopIndex + 1 < loopCount ? loopOffsets[loopIndex + 1] : pointCount;
            const loop: Point2D[] = [];
            for (let pointIndex = start; pointIndex < end; pointIndex += 1) {
                const pointOffset = pointIndex * 2;
                loop.push({
                    x: points[pointOffset],
                    y: points[pointOffset + 1],
                });
            }
            loops.push(loop);
        }

        return loops;
    } finally {
        module._free(occupiedPointer);
        module._free(loopOffsetsPointer);
        module._free(pointsPointer);
        module._free(countsPointer);
    }
};
