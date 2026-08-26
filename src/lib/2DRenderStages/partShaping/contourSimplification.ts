import { simplifyOpenPolyline } from '../../2DRenderShared/geometry';
import type { Point2D } from '../../2DRenderShared/types';

type SharedRun = {
    start: number;
    end: number;
};

const MIN_SHARED_POINT_COUNT = 3;

const simplifyClosedPolyline = (points: Point2D[], epsilon: number) => {
    if (points.length <= 3 || epsilon <= 0) {
        return points;
    }

    const open = [...points, points[0]];
    const simplified = simplifyOpenPolyline(open, epsilon).slice(0, -1);
    return simplified.length >= 3 ? simplified : points;
};

const getLoopSegment = (loop: Point2D[], startIndex: number, endIndex: number) => {
    if (startIndex <= endIndex) {
        return loop.slice(startIndex, endIndex + 1);
    }
    return [...loop.slice(startIndex), ...loop.slice(0, endIndex + 1)];
};

const touchesConstraintMask = (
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

const closeSinglePointGaps = (hits: boolean[]) => {
    if (hits.length < 3) {
        return hits;
    }

    const closed = [...hits];
    hits.forEach((hit, index) => {
        if (hit) {
            return;
        }
        const previous = hits[(index - 1 + hits.length) % hits.length];
        const next = hits[(index + 1) % hits.length];
        if (previous && next) {
            closed[index] = true;
        }
    });

    return closed;
};

const collectSharedRuns = (hits: boolean[]) => {
    const firstFalse = hits.findIndex((hit) => !hit);
    if (firstFalse === -1) {
        return hits.length >= MIN_SHARED_POINT_COUNT ? [{ start: 0, end: hits.length - 1 }] : [];
    }

    const runs: SharedRun[] = [];
    let currentStart: number | null = null;
    for (let step = 1; step <= hits.length; step += 1) {
        const index = (firstFalse + step) % hits.length;
        if (hits[index]) {
            currentStart ??= index;
            continue;
        }
        if (currentStart !== null) {
            const end = (index - 1 + hits.length) % hits.length;
            const count = currentStart <= end
                ? end - currentStart + 1
                : hits.length - currentStart + end + 1;
            if (count >= MIN_SHARED_POINT_COUNT) {
                runs.push({ start: currentStart, end });
            }
            currentStart = null;
        }
    }

    return runs;
};

const isSharedSegment = (sharedRuns: SharedRun[], startIndex: number, endIndex: number) =>
    sharedRuns.some((run) => run.start === startIndex && run.end === endIndex);

const pushRange = (ranges: number[], start: number, end: number) => {
    if (end - start >= MIN_SHARED_POINT_COUNT - 1) {
        ranges.push(start, end);
    }
};

export const simplifyLoopWithSharedRanges = (
    loop: Point2D[],
    epsilon: number,
    constraintMask: Uint8Array,
    width: number,
    height: number,
    offsetX: number,
    offsetY: number,
) => {
    if (loop.length < 3) {
        return {
            loop,
            sharedRanges: [],
        };
    }

    const hits = closeSinglePointGaps(
        loop.map((point) => touchesConstraintMask(point, constraintMask, width, height, offsetX, offsetY)),
    );
    const sharedRuns = collectSharedRuns(hits);
    if (sharedRuns.length === 0) {
        return {
            loop: simplifyClosedPolyline(loop, epsilon),
            sharedRanges: [],
        };
    }

    const anchors = [...new Set(sharedRuns.flatMap((run) => [run.start, run.end]))]
        .sort((left, right) => left - right);
    if (anchors.length < 2) {
        return {
            loop: simplifyClosedPolyline(loop, epsilon),
            sharedRanges: [],
        };
    }

    const result: Point2D[] = [];
    const sharedRanges: number[] = [];
    anchors.forEach((startIndex, anchorIndex) => {
        const endIndex = anchors[(anchorIndex + 1) % anchors.length];
        const segment = getLoopSegment(loop, startIndex, endIndex);
        const shared = isSharedSegment(sharedRuns, startIndex, endIndex);
        const outputSegment = shared ? segment : simplifyOpenPolyline(segment, epsilon);
        const appendPoints = anchorIndex === 0 ? outputSegment : outputSegment.slice(1);
        const appendStart = result.length;
        result.push(...appendPoints);
        if (shared) {
            pushRange(sharedRanges, appendStart, result.length - 1);
        }
    });

    if (result.length < 3) {
        return {
            loop: simplifyClosedPolyline(loop, epsilon),
            sharedRanges: [],
        };
    }

    return {
        loop: result,
        sharedRanges,
    };
};
