import type { Point2D, ProjectionOverlaySettings } from '../../2DRenderShared/types';

const lengthOf = (x: number, y: number) => Math.hypot(x, y);

const clamp = (value: number, lower: number, upper: number) => Math.max(lower, Math.min(upper, value));

const getLoopCenter = (loop: Point2D[]) => {
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;

    loop.forEach((point) => {
        minX = Math.min(minX, point.x);
        minY = Math.min(minY, point.y);
        maxX = Math.max(maxX, point.x);
        maxY = Math.max(maxY, point.y);
    });

    return {
        x: (minX + maxX) * 0.5,
        y: (minY + maxY) * 0.5,
    };
};

const isConstraintPoint = (
    point: Point2D,
    constraintMask: Uint8Array,
    width: number,
    height: number,
    offsetX: number,
    offsetY: number,
) => {
    const localX = Math.floor(point.x - offsetX);
    const localY = Math.floor(point.y - offsetY);
    for (let y = localY - 1; y <= localY + 1; y += 1) {
        for (let x = localX - 1; x <= localX + 1; x += 1) {
            if (x < 0 || y < 0 || x >= width || y >= height) {
                continue;
            }
            if (constraintMask[y * width + x] === 1) {
                return true;
            }
        }
    }
    return false;
};

const sampleMotion = (
    point: Point2D,
    motion: Float32Array,
    width: number,
    height: number,
    offsetX: number,
    offsetY: number,
) => {
    const sampleX = clamp(point.x, offsetX, offsetX + width - 1);
    const sampleY = clamp(point.y, offsetY, offsetY + height - 1);
    const localX = Math.floor(sampleX - offsetX);
    const localY = Math.floor(sampleY - offsetY);
    const offset = (localY * width + localX) * 2;
    return {
        x: motion[offset],
        y: motion[offset + 1],
    };
};

export const applyMotionDragToLoops = (
    loops: Point2D[][],
    motion: Float32Array,
    constraintMask: Uint8Array,
    width: number,
    height: number,
    offsetX: number,
    offsetY: number,
    settings: ProjectionOverlaySettings,
) => {
    if (settings.motionDragStrength <= 0 || settings.motionDragMaxPixels <= 0) {
        return loops;
    }

    return loops.map((loop) => {
        const center = getLoopCenter(loop);
        return loop.map((point) => {
            const constrained = isConstraintPoint(point, constraintMask, width, height, offsetX, offsetY);
            if (constrained) {
                return point;
            }

            const motionSample = sampleMotion(point, motion, width, height, offsetX, offsetY);
            const dragX = -motionSample.x;
            const dragY = -motionSample.y;
            const dragLength = lengthOf(dragX, dragY);
            if (dragLength <= 0.001) {
                return point;
            }

            const shapeX = point.x - center.x;
            const shapeY = point.y - center.y;
            const shapeLength = lengthOf(shapeX, shapeY);
            if (shapeLength <= 0.001) {
                return point;
            }

            const dragUnit = { x: dragX / dragLength, y: dragY / dragLength };
            const sideUnit = { x: shapeX / shapeLength, y: shapeY / shapeLength };
            const dot =
                dragUnit.x * sideUnit.x +
                dragUnit.y * sideUnit.y;
            if (dot <= settings.motionDragDotThreshold) {
                return point;
            }

            const factor = (dot - settings.motionDragDotThreshold) / (1 - settings.motionDragDotThreshold);
            const dragScale = Math.min(
                settings.motionDragMaxPixels,
                dragLength * settings.motionDragStrength * clamp(factor, 0, 1),
            );
            return {
                x: point.x + (dragX / dragLength) * dragScale,
                y: point.y + (dragY / dragLength) * dragScale,
            };
        });
    });
};
