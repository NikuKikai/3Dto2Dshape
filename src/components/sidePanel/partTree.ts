import type { PartNode } from '../../lib/preprocess';
import type { VisiblePartRow } from './types';

export const ROW_HEIGHT = 24;
export const ROW_GAP = 1;
export const ROW_STRIDE = ROW_HEIGHT + ROW_GAP;
export const OVERSCAN_ROWS = 8;

export const flattenVisibleParts = (parts: PartNode[], collapsedPaths: Set<string>) => {
    const rows: VisiblePartRow[] = [];
    const stack = [...parts]
        .reverse()
        .map((part, reverseIndex, array) => ({
            part,
            path: `${array.length - 1 - reverseIndex}`,
        }));

    while (stack.length > 0) {
        const current = stack.pop();
        if (!current) {
            continue;
        }

        rows.push({
            path: current.path,
            id: current.part.id,
            label: current.part.label,
            depth: current.part.depth,
            triangleCount: current.part.triangleCount,
            hasChildren: current.part.children.length > 0,
            childCount: current.part.children.length,
            swatchColor: current.part.swatchColor,
        });

        if (collapsedPaths.has(current.path)) {
            continue;
        }

        for (let index = current.part.children.length - 1; index >= 0; index -= 1) {
            stack.push({
                part: current.part.children[index],
                path: `${current.path}.${index}`,
            });
        }
    }

    return rows;
};

export const collectParentPaths = (parts: PartNode[]) => {
    const paths = new Set<string>();
    const stack = parts.map((part, index) => ({ part, path: `${index}` }));

    while (stack.length > 0) {
        const current = stack.pop();
        if (!current) {
            continue;
        }

        if (current.part.children.length > 0) {
            paths.add(current.path);
            current.part.children.forEach((child, index) => {
                stack.push({
                    part: child,
                    path: `${current.path}.${index}`,
                });
            });
        }
    }

    return paths;
};

