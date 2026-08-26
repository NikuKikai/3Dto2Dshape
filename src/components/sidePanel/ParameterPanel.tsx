import type { ProjectionOverlaySettings } from '../../lib/2DRenderShared/types';

type ParameterPanelProps = {
    projectionSettings: ProjectionOverlaySettings;
    onProjectionSettingsChange: (settings: ProjectionOverlaySettings) => void;
};

function MeshProjectionSection({ projectionSettings, onProjectionSettingsChange }: ParameterPanelProps) {
    return (
        <div className="control-section">
            <div className="control-section-title">Mesh Projection</div>
            <div className="option-button-row">
                <button
                    type="button"
                    className={projectionSettings.meshProjectionMode === 'cpu' ? 'option-button active' : 'option-button'}
                    onClick={() => onProjectionSettingsChange({ ...projectionSettings, meshProjectionMode: 'cpu' })}
                >
                    CPU
                </button>
                <button
                    type="button"
                    className={projectionSettings.meshProjectionMode === 'gpu' ? 'option-button active' : 'option-button'}
                    onClick={() => onProjectionSettingsChange({ ...projectionSettings, meshProjectionMode: 'gpu' })}
                >
                    GPU
                </button>
            </div>
        </div>
    );
}

function RasterizationSection({ projectionSettings, onProjectionSettingsChange }: ParameterPanelProps) {
    return (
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
    );
}

function PartShapingSection({ projectionSettings, onProjectionSettingsChange }: ParameterPanelProps) {
    return (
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
    );
}

function CompositionSection({ projectionSettings, onProjectionSettingsChange }: ParameterPanelProps) {
    return (
        <div className="control-section">
            <div className="control-section-title">Composition</div>
            <button
                type="button"
                className={projectionSettings.showContours ? 'part-chip active' : 'part-chip'}
                onClick={() => onProjectionSettingsChange({ ...projectionSettings, showContours: !projectionSettings.showContours })}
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
    );
}

function ParameterPanel(props: ParameterPanelProps) {
    const { projectionSettings, onProjectionSettingsChange } = props;

    return (
        <div className="parameter-page">
            <MeshProjectionSection {...props} />
            <RasterizationSection {...props} />
            <PartShapingSection {...props} />
            <CompositionSection {...props} />
            <button
                type="button"
                className={projectionSettings.showPerformanceLog ? 'part-chip active' : 'part-chip'}
                onClick={() =>
                    onProjectionSettingsChange({
                        ...projectionSettings,
                        showPerformanceLog: !projectionSettings.showPerformanceLog,
                    })
                }
            >
                Performance Log
            </button>
        </div>
    );
}

export default ParameterPanel;
