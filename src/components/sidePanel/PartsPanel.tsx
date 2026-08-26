import { useEffect, useMemo, useRef, useState } from 'react';
import type { PartNode } from '../../lib/preprocess';
import type { PartSelectionMode } from '../modelViewport/partWireframe';
import {
    collectParentPaths,
    flattenVisibleParts,
    OVERSCAN_ROWS,
    ROW_GAP,
    ROW_STRIDE,
} from './partTree';

type PartsPanelProps = {
    parts: PartNode[];
    selectedPartId: string | null;
    partSelectionMode: PartSelectionMode;
    onSelect: (partId: string | null) => void;
    onPartSelectionModeChange: (mode: PartSelectionMode) => void;
};

function PartsPanel({
    parts,
    selectedPartId,
    partSelectionMode,
    onSelect,
    onPartSelectionModeChange,
}: PartsPanelProps) {
    const [collapsedPaths, setCollapsedPaths] = useState<Set<string>>(() => collectParentPaths(parts));
    const [scrollTop, setScrollTop] = useState(0);
    const [viewportHeight, setViewportHeight] = useState(320);
    const listRef = useRef<HTMLDivElement | null>(null);

    const visibleRows = useMemo(() => flattenVisibleParts(parts, collapsedPaths), [parts, collapsedPaths]);
    const totalHeight = Math.max(0, visibleRows.length * ROW_STRIDE - ROW_GAP);
    const startIndex = Math.max(0, Math.floor(scrollTop / ROW_STRIDE) - OVERSCAN_ROWS);
    const endIndex = Math.min(
        visibleRows.length,
        Math.ceil((scrollTop + viewportHeight) / ROW_STRIDE) + OVERSCAN_ROWS,
    );
    const renderedRows = visibleRows.slice(startIndex, endIndex);

    useEffect(() => {
        const element = listRef.current;
        if (!element) {
            return;
        }

        const updateHeight = () => {
            setViewportHeight(element.clientHeight);
        };

        updateHeight();
        const observer = new ResizeObserver(updateHeight);
        observer.observe(element);

        return () => {
            observer.disconnect();
        };
    }, []);

    useEffect(() => {
        setCollapsedPaths(collectParentPaths(parts));
        setScrollTop(0);
        if (listRef.current) {
            listRef.current.scrollTop = 0;
        }
    }, [parts]);

    const handleToggleCollapse = (path: string) => {
        setCollapsedPaths((current) => {
            const next = new Set(current);
            if (next.has(path)) {
                next.delete(path);
            } else {
                next.add(path);
            }
            return next;
        });
    };

    return (
        <div className="parts-page">
            <div className="option-button-row">
                <button
                    type="button"
                    className={partSelectionMode === 'isolate' ? 'option-button active' : 'option-button'}
                    onClick={() => onPartSelectionModeChange('isolate')}
                >
                    Isolate
                </button>
                <button
                    type="button"
                    className={partSelectionMode === 'wireframe' ? 'option-button active' : 'option-button'}
                    onClick={() => onPartSelectionModeChange('wireframe')}
                >
                    Wire
                </button>
            </div>
            <div className="part-browser">
                <button
                    type="button"
                    className={selectedPartId === null ? 'part-chip all-part-chip active' : 'part-chip all-part-chip'}
                    onClick={() => onSelect(null)}
                >
                    All
                </button>
                <div ref={listRef} className="part-list" onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}>
                    <div className="part-list-spacer" style={{ height: `${totalHeight}px` }}>
                        <div className="part-list-window" style={{ transform: `translateY(${startIndex * ROW_STRIDE}px)` }}>
                            {renderedRows.map((row) => {
                                const isCollapsed = collapsedPaths.has(row.path);
                                return (
                                    <div key={row.path} className="part-row" style={{ paddingLeft: `${row.depth * 10}px` }}>
                                        <button
                                            type="button"
                                            className={selectedPartId === row.id ? 'part-chip part-row-chip active' : 'part-chip part-row-chip'}
                                            onClick={() => onSelect(row.id)}
                                        >
                                            <span className="part-chip-label">
                                                <span
                                                    className={row.hasChildren ? 'part-toggle-inline' : 'part-toggle-inline ghost'}
                                                    onClick={(event) => {
                                                        if (!row.hasChildren) {
                                                            return;
                                                        }
                                                        event.stopPropagation();
                                                        handleToggleCollapse(row.path);
                                                    }}
                                                    aria-label={row.hasChildren ? `Toggle ${row.label}` : undefined}
                                                    role={row.hasChildren ? 'button' : undefined}
                                                    tabIndex={row.hasChildren ? 0 : -1}
                                                >
                                                    {row.hasChildren ? (isCollapsed ? '+' : '-') : ''}
                                                </span>
                                                {row.swatchColor ? (
                                                    <span
                                                        className="part-swatch"
                                                        style={{ backgroundColor: row.swatchColor }}
                                                        aria-hidden="true"
                                                    />
                                                ) : null}
                                                <span>
                                                    {row.label}
                                                    {row.hasChildren ? ` (${row.childCount})` : ''}
                                                </span>
                                            </span>
                                            <span>{row.triangleCount}</span>
                                        </button>
                                    </div>
                                );
                            })}
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}

export default PartsPanel;

