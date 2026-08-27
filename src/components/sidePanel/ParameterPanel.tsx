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
                <span>Velocity Trail Strength {projectionSettings.motionVelocityDragStrength.toFixed(2)}</span>
                <input
                    type="range"
                    min="0"
                    max="2"
                    step="0.05"
                    value={projectionSettings.motionVelocityDragStrength}
                    onChange={(event) =>
                        onProjectionSettingsChange({
                            ...projectionSettings,
                            motionVelocityDragStrength: Number(event.currentTarget.value),
                        })
                    }
                />
            </label>
            <label className="projection-slider">
                <span>Velocity Normal Threshold {projectionSettings.motionVelocityNormalThreshold.toFixed(2)}</span>
                <input
                    type="range"
                    min="-1"
                    max="1"
                    step="0.05"
                    value={projectionSettings.motionVelocityNormalThreshold}
                    onChange={(event) =>
                        onProjectionSettingsChange({
                            ...projectionSettings,
                            motionVelocityNormalThreshold: Number(event.currentTarget.value),
                        })
                    }
                />
            </label>
            <label className="projection-slider">
                <span>Velocity Normal Influence {projectionSettings.motionVelocityNormalInfluence.toFixed(2)}</span>
                <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={projectionSettings.motionVelocityNormalInfluence}
                    onChange={(event) =>
                        onProjectionSettingsChange({
                            ...projectionSettings,
                            motionVelocityNormalInfluence: Number(event.currentTarget.value),
                        })
                    }
                />
            </label>
            <label className="projection-slider">
                <span>Acceleration Trail Strength {projectionSettings.motionAccelerationStrength.toFixed(2)}</span>
                <input
                    type="range"
                    min="0"
                    max="2"
                    step="0.05"
                    value={projectionSettings.motionAccelerationStrength}
                    onChange={(event) =>
                        onProjectionSettingsChange({
                            ...projectionSettings,
                            motionAccelerationStrength: Number(event.currentTarget.value),
                        })
                    }
                />
            </label>
            <label className="projection-slider">
                <span>Deceleration Trail Strength {projectionSettings.motionDecelerationStrength.toFixed(2)}</span>
                <input
                    type="range"
                    min="0"
                    max="2"
                    step="0.05"
                    value={projectionSettings.motionDecelerationStrength}
                    onChange={(event) =>
                        onProjectionSettingsChange({
                            ...projectionSettings,
                            motionDecelerationStrength: Number(event.currentTarget.value),
                        })
                    }
                />
            </label>
            <label className="projection-slider">
                <span>Acceleration Normal Threshold {projectionSettings.motionAccelerationNormalThreshold.toFixed(2)}</span>
                <input
                    type="range"
                    min="-1"
                    max="1"
                    step="0.05"
                    value={projectionSettings.motionAccelerationNormalThreshold}
                    onChange={(event) =>
                        onProjectionSettingsChange({
                            ...projectionSettings,
                            motionAccelerationNormalThreshold: Number(event.currentTarget.value),
                        })
                    }
                />
            </label>
            <label className="projection-slider">
                <span>Acceleration Normal Influence {projectionSettings.motionAccelerationNormalInfluence.toFixed(2)}</span>
                <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={projectionSettings.motionAccelerationNormalInfluence}
                    onChange={(event) =>
                        onProjectionSettingsChange({
                            ...projectionSettings,
                            motionAccelerationNormalInfluence: Number(event.currentTarget.value),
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
            <div className="labeled-option-row">
                <span>Motion Color</span>
                <div className="option-button-row">
                    <button
                        type="button"
                        className={projectionSettings.motionFieldMode === 'off' ? 'option-button active' : 'option-button'}
                        onClick={() => onProjectionSettingsChange({ ...projectionSettings, motionFieldMode: 'off' })}
                    >
                        OFF
                    </button>
                    <button
                        type="button"
                        className={projectionSettings.motionFieldMode === 'velocity' ? 'option-button active' : 'option-button'}
                        onClick={() => onProjectionSettingsChange({ ...projectionSettings, motionFieldMode: 'velocity' })}
                    >
                        Velocity
                    </button>
                    <button
                        type="button"
                        className={projectionSettings.motionFieldMode === 'acceleration' ? 'option-button active' : 'option-button'}
                        onClick={() => onProjectionSettingsChange({ ...projectionSettings, motionFieldMode: 'acceleration' })}
                    >
                        Acceleration
                    </button>
                </div>
            </div>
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
