import type { Point2D, ProjectionOverlaySettings } from '../../2DRenderShared/types';

const lengthOf = (x: number, y: number) => Math.hypot(x, y);

const clamp = (value: number, lower: number, upper: number) => Math.max(lower, Math.min(upper, value));

const normalize = (x: number, y: number) => {
    const length = lengthOf(x, y);
    if (length <= 0.001) {
        return null;
    }
    return { x: x / length, y: y / length };
};

const getSignedArea = (loop: Point2D[]) => {
    let area = 0;
    loop.forEach((point, index) => {
        const next = loop[(index + 1) % loop.length];
        area += point.x * next.y - next.x * point.y;
    });
    return area * 0.5;
};

const getOutwardNormal = (from: Point2D, to: Point2D, signedArea: number) => {
    const edgeX = to.x - from.x;
    const edgeY = to.y - from.y;
    if (signedArea >= 0) {
        return normalize(edgeY, -edgeX);
    }
    return normalize(-edgeY, edgeX);
};

const getLoopOutwardNormals = (loop: Point2D[]) => {
    const signedArea = getSignedArea(loop);
    return loop.map((point, index) => {
        const previous = loop[(index - 1 + loop.length) % loop.length];
        const next = loop[(index + 1) % loop.length];
        const incomingNormal = getOutwardNormal(previous, point, signedArea);
        const outgoingNormal = getOutwardNormal(point, next, signedArea);
        const normalX = (incomingNormal?.x ?? 0) + (outgoingNormal?.x ?? 0);
        const normalY = (incomingNormal?.y ?? 0) + (outgoingNormal?.y ?? 0);
        const averagedNormal = normalize(normalX, normalY);
        if (averagedNormal) {
            return averagedNormal;
        }
        return getOutwardNormal(previous, next, signedArea);
    });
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
    const offset = (localY * width + localX) * 4;
    return {
        velocityX: motion[offset],
        velocityY: motion[offset + 1],
        accelerationX: motion[offset + 2],
        accelerationY: motion[offset + 3],
    };
};

const computeDirectionalFactor = (
    directionX: number,
    directionY: number,
    sideUnit: Point2D,
    threshold: number,
    influence: number,
) => {
    const dot = directionX * sideUnit.x + directionY * sideUnit.y;
    if (dot <= threshold) {
        return 0;
    }

    const directionFactor = clamp((dot - threshold) / (1 - threshold), 0, 1);
    return 1 * (1 - influence) + directionFactor * influence;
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
    if (
        settings.motionDragMaxPixels <= 0 ||
        (
            settings.motionVelocityDragStrength <= 0 &&
            settings.motionAccelerationStrength <= 0 &&
            settings.motionDecelerationStrength <= 0
        )
    ) {
        return loops;
    }

    return loops.map((loop) => {
        const outwardNormals = getLoopOutwardNormals(loop);
        return loop.map((point, pointIndex) => {
            const constrained = isConstraintPoint(point, constraintMask, width, height, offsetX, offsetY);
            if (constrained) {
                return point;
            }

            const motionSample = sampleMotion(point, motion, width, height, offsetX, offsetY);
            const dragX = -motionSample.velocityX;
            const dragY = -motionSample.velocityY;
            const dragLength = lengthOf(dragX, dragY);
            const sideUnit = outwardNormals[pointIndex];
            if (!sideUnit) {
                return point;
            }

            let dragOffsetX = 0;
            let dragOffsetY = 0;
            if (dragLength > 0.001 && settings.motionVelocityDragStrength > 0) {
                const velocityFactor = computeDirectionalFactor(
                    dragX / dragLength,
                    dragY / dragLength,
                    sideUnit,
                    settings.motionVelocityNormalThreshold,
                    settings.motionVelocityNormalInfluence,
                );
                const velocityDragScale = Math.min(
                    settings.motionDragMaxPixels,
                    dragLength * settings.motionVelocityDragStrength * velocityFactor,
                );
                dragOffsetX += (dragX / dragLength) * velocityDragScale;
                dragOffsetY += (dragY / dragLength) * velocityDragScale;
            }

            const accelerationDragX = -motionSample.accelerationX;
            const accelerationDragY = -motionSample.accelerationY;
            const accelerationLength = lengthOf(accelerationDragX, accelerationDragY);
            if (accelerationLength > 0.001) {
                const accelerationFactor = computeDirectionalFactor(
                    motionSample.accelerationX / accelerationLength,
                    motionSample.accelerationY / accelerationLength,
                    sideUnit,
                    settings.motionAccelerationNormalThreshold,
                    settings.motionAccelerationNormalInfluence,
                );
                const velocityAccelerationDot =
                    motionSample.accelerationX * motionSample.velocityX +
                    motionSample.accelerationY * motionSample.velocityY;
                const accelerationStrength = velocityAccelerationDot >= 0
                    ? settings.motionAccelerationStrength
                    : settings.motionDecelerationStrength;
                const accelerationDragScale = Math.min(
                    settings.motionDragMaxPixels,
                    accelerationLength * accelerationStrength * accelerationFactor,
                );
                dragOffsetX += (accelerationDragX / accelerationLength) * accelerationDragScale;
                dragOffsetY += (accelerationDragY / accelerationLength) * accelerationDragScale;
            }

            return {
                x: point.x + dragOffsetX,
                y: point.y + dragOffsetY,
            };
        });
    });
};
