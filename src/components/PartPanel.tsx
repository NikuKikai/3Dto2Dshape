import { useEffect, useMemo, useRef, useState } from 'react';
import type { PartNode } from '../lib/preprocess';
import type { ProjectionOverlaySettings } from '../lib/2DRenderShared/types';

type PartPanelProps = {
    parts: PartNode[];
    selectedPartId: string | null;
    partSelectionMode: 'isolate' | 'wireframe';
    projectionSettings: ProjectionOverlaySettings;
    modelOptions: Array<{ label: string; value: string }>;
    selectedModel: string;
    animationOptions: Array<{ label: string; value: string }>;
    selectedAnimation: string;
    isPlaybackPaused: boolean;
    frameStride: number;
    onModelChange: (value: string) => void;
    onAddModelDirectory: () => void;
    onAddAnimationFile: (file: File) => void;
    onAnimationChange: (value: string) => void;
    onTogglePlaybackPaused: () => void;
    onStepBackwardStrideFrames: () => void;
    onStepBackwardSingleFrame: () => void;
    onStepForwardSingleFrame: () => void;
    onStepForwardStrideFrames: () => void;
    onFrameStrideChange: (value: number) => void;
    onSelect: (partId: string | null) => void;
    onPartSelectionModeChange: (mode: 'isolate' | 'wireframe') => void;
    onProjectionSettingsChange: (settings: ProjectionOverlaySettings) => void;
};

type VisiblePartRow = {
    path: string;
    id: string;
    label: string;
    depth: number;
    triangleCount: number;
    hasChildren: boolean;
    childCount: number;
    swatchColor?: string;
};

const ROW_HEIGHT = 24;
const ROW_GAP = 1;
const ROW_STRIDE = ROW_HEIGHT + ROW_GAP;
const OVERSCAN_ROWS = 8;

const flattenVisibleParts = (parts: PartNode[], collapsedPaths: Set<string>) => {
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

const collectParentPaths = (parts: PartNode[]) => {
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

function PartPanel({
    parts,
    selectedPartId,
    partSelectionMode,
    projectionSettings,
    modelOptions,
    selectedModel,
    animationOptions,
    selectedAnimation,
    isPlaybackPaused,
    frameStride,
    onModelChange,
    onAddModelDirectory,
    onAddAnimationFile,
    onAnimationChange,
    onTogglePlaybackPaused,
    onStepBackwardStrideFrames,
    onStepBackwardSingleFrame,
    onStepForwardSingleFrame,
    onStepForwardStrideFrames,
    onFrameStrideChange,
    onSelect,
    onPartSelectionModeChange,
    onProjectionSettingsChange,
}: PartPanelProps) {
    const [collapsedPaths, setCollapsedPaths] = useState<Set<string>>(() => collectParentPaths(parts));
    const [activeTab, setActiveTab] = useState<'parameters' | 'parts'>('parameters');
    const [scrollTop, setScrollTop] = useState(0);
    const [viewportHeight, setViewportHeight] = useState(320);
    const listRef = useRef<HTMLDivElement | null>(null);
    const animationInputRef = useRef<HTMLInputElement | null>(null);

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

        const observer = new ResizeObserver(() => {
            updateHeight();
        });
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
        <aside className="part-panel">
            <section className="panel-card playback-card">
                <div className="asset-select-row">
                    <label className="projection-select">
                        <span>Model</span>
                        <select
                            value={selectedModel}
                            onChange={(event) => onModelChange(event.currentTarget.value)}
                        >
                            {modelOptions.map((option) => (
                                <option key={option.value} value={option.value}>
                                    {option.label}
                                </option>
                            ))}
                        </select>
                    </label>
                    <button type="button" className="asset-add-button" onClick={onAddModelDirectory}>
                        +
                    </button>
                </div>
                <div className="asset-select-row">
                    <label className="projection-select">
                        <span>Motion</span>
                        <select
                            value={selectedAnimation}
                            onChange={(event) => onAnimationChange(event.currentTarget.value)}
                        >
                            {animationOptions.map((option) => (
                                <option key={option.value} value={option.value}>
                                    {option.label}
                                </option>
                            ))}
                        </select>
                    </label>
                    <button type="button" className="asset-add-button" onClick={() => animationInputRef.current?.click()}>
                        +
                    </button>
                    <input
                        ref={animationInputRef}
                        className="file-input"
                        type="file"
                        accept=".vmd"
                        onChange={(event) => {
                            const file = event.currentTarget.files?.[0];
                            event.currentTarget.value = '';
                            if (file) {
                                onAddAnimationFile(file);
                            }
                        }}
                    />
                </div>
                <div className="projection-button-row">
                    <button type="button" className="part-chip icon-chip" onClick={onStepBackwardStrideFrames} aria-label="Back by frame step">|&lt;</button>
                    <button type="button" className="part-chip icon-chip" onClick={onStepBackwardSingleFrame} aria-label="Back one frame">&lt;</button>
                    <button
                        type="button"
                        className={isPlaybackPaused ? 'part-chip icon-chip' : 'part-chip icon-chip active'}
                        onClick={onTogglePlaybackPaused}
                        aria-label={isPlaybackPaused ? 'Play' : 'Pause'}
                    >
                        {isPlaybackPaused ? '▶' : 'Ⅱ'}
                    </button>
                    <button type="button" className="part-chip icon-chip" onClick={onStepForwardSingleFrame} aria-label="Forward one frame">&gt;</button>
                    <button type="button" className="part-chip icon-chip" onClick={onStepForwardStrideFrames} aria-label="Forward by frame step">&gt;|</button>
                </div>
                <label className="projection-slider">
                    <span>Frame Step {frameStride}</span>
                    <input
                        type="range"
                        min="1"
                        max="8"
                        step="1"
                        value={frameStride}
                        onChange={(event) => onFrameStrideChange(Number(event.currentTarget.value))}
                    />
                </label>
            </section>

            <section className="panel-workspace">
                <div className="panel-tabs">
                    <button
                        type="button"
                        className={activeTab === 'parameters' ? 'panel-tab active' : 'panel-tab'}
                        onClick={() => setActiveTab('parameters')}
                    >
                        Parameters
                    </button>
                    <button
                        type="button"
                        className={activeTab === 'parts' ? 'panel-tab active' : 'panel-tab'}
                        onClick={() => setActiveTab('parts')}
                    >
                        Parts
                    </button>
                </div>

                {activeTab === 'parameters' ? (
                    <div className="parameter-page">
                        <div className="control-section">
                            <div className="control-section-title">Mesh Projection</div>
                            <div className="option-button-row">
                                <button
                                    type="button"
                                    className={projectionSettings.meshProjectionMode === 'cpu' ? 'option-button active' : 'option-button'}
                                    onClick={() =>
                                        onProjectionSettingsChange({
                                            ...projectionSettings,
                                            meshProjectionMode: 'cpu',
                                        })
                                    }
                                >
                                    CPU
                                </button>
                                <button
                                    type="button"
                                    className={projectionSettings.meshProjectionMode === 'gpu' ? 'option-button active' : 'option-button'}
                                    onClick={() =>
                                        onProjectionSettingsChange({
                                            ...projectionSettings,
                                            meshProjectionMode: 'gpu',
                                        })
                                    }
                                >
                                    GPU
                                </button>
                            </div>
                        </div>

                        <div className="control-section">
                            <div className="control-section-title">Rasterization</div>
                            <label className="projection-slider">
                                <span>Min Triangles {projectionSettings.minTriangleCount}</span>
                                <input
                                    type="range"
                                    min="4"
                                    max="240"
                                    step="4"
                                    value={projectionSettings.minTriangleCount}
                                    onChange={(event) =>
                                        onProjectionSettingsChange({
                                            ...projectionSettings,
                                            minTriangleCount: Number(event.currentTarget.value),
                                        })
                                    }
                                />
                            </label>
                        </div>

                        <div className="control-section">
                            <div className="control-section-title">Part Shaping</div>
                            <label className="projection-slider">
                                <span>Simplify Epsilon {projectionSettings.simplifyEpsilon.toFixed(1)}</span>
                                <input
                                    type="range"
                                    min="0"
                                    max="24"
                                    step="0.5"
                                    value={projectionSettings.simplifyEpsilon}
                                    onChange={(event) =>
                                        onProjectionSettingsChange({
                                            ...projectionSettings,
                                            simplifyEpsilon: Number(event.currentTarget.value),
                                        })
                                    }
                                />
                            </label>
                            <label className="projection-slider">
                                <span>Motion Trail Strength {projectionSettings.motionDragStrength.toFixed(2)}</span>
                                <input
                                    type="range"
                                    min="0"
                                    max="2"
                                    step="0.05"
                                    value={projectionSettings.motionDragStrength}
                                    onChange={(event) =>
                                        onProjectionSettingsChange({
                                            ...projectionSettings,
                                            motionDragStrength: Number(event.currentTarget.value),
                                        })
                                    }
                                />
                            </label>
                            <label className="projection-slider">
                                <span>Motion Trail Limit {projectionSettings.motionDragMaxPixels}</span>
                                <input
                                    type="range"
                                    min="0"
                                    max="200"
                                    step="1"
                                    value={projectionSettings.motionDragMaxPixels}
                                    onChange={(event) =>
                                        onProjectionSettingsChange({
                                            ...projectionSettings,
                                            motionDragMaxPixels: Number(event.currentTarget.value),
                                        })
                                    }
                                />
                            </label>
                            <label className="projection-slider">
                                <span>Motion Normal Threshold {projectionSettings.motionDragNormalThreshold.toFixed(2)}</span>
                                <input
                                    type="range"
                                    min="-1"
                                    max="1"
                                    step="0.05"
                                    value={projectionSettings.motionDragNormalThreshold}
                                    onChange={(event) =>
                                        onProjectionSettingsChange({
                                            ...projectionSettings,
                                            motionDragNormalThreshold: Number(event.currentTarget.value),
                                        })
                                    }
                                />
                            </label>
                            <label className="projection-slider">
                                <span>Motion Normal Influence {projectionSettings.motionDragNormalInfluence.toFixed(2)}</span>
                                <input
                                    type="range"
                                    min="0"
                                    max="1"
                                    step="0.05"
                                    value={projectionSettings.motionDragNormalInfluence}
                                    onChange={(event) =>
                                        onProjectionSettingsChange({
                                            ...projectionSettings,
                                            motionDragNormalInfluence: Number(event.currentTarget.value),
                                        })
                                    }
                                />
                            </label>
                        </div>

                        <div className="control-section">
                            <div className="control-section-title">Composition</div>
                            <button
                                type="button"
                                className={projectionSettings.showContours ? 'part-chip active' : 'part-chip'}
                                onClick={() =>
                                    onProjectionSettingsChange({
                                        ...projectionSettings,
                                        showContours: !projectionSettings.showContours,
                                    })
                                }
                            >
                                Draw Contours
                            </button>
                            <button
                                type="button"
                                className={projectionSettings.showSharedChains ? 'part-chip active' : 'part-chip'}
                                onClick={() =>
                                    onProjectionSettingsChange({
                                        ...projectionSettings,
                                        showSharedChains: !projectionSettings.showSharedChains,
                                    })
                                }
                            >
                                Shared Loop
                            </button>
                            <button
                                type="button"
                                className={projectionSettings.motionFieldMode === 'color' ? 'part-chip active' : 'part-chip'}
                                onClick={() =>
                                    onProjectionSettingsChange({
                                        ...projectionSettings,
                                        motionFieldMode: projectionSettings.motionFieldMode === 'color' ? 'off' : 'color',
                                    })
                                }
                            >
                                Motion Color
                            </button>
                        </div>
                    </div>
                ) : (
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
                            <div
                                ref={listRef}
                                className="part-list"
                                onScroll={(event) => setScrollTop(event.currentTarget.scrollTop)}
                            >
                                <div className="part-list-spacer" style={{ height: `${totalHeight}px` }}>
                                    <div
                                        className="part-list-window"
                                        style={{ transform: `translateY(${startIndex * ROW_STRIDE}px)` }}
                                    >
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
                )}
            </section>
        </aside>
    );
}

export default PartPanel;

