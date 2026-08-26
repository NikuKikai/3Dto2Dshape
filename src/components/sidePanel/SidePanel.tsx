import { useState } from 'react';
import ParameterPanel from './ParameterPanel';
import PartsPanel from './PartsPanel';
import PlaybackControls from './PlaybackControls';
import type { SidePanelProps } from './types';

function SidePanel({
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
}: SidePanelProps) {
    const [activeTab, setActiveTab] = useState<'parameters' | 'parts'>('parameters');

    return (
        <aside className="part-panel">
            <PlaybackControls
                modelOptions={modelOptions}
                selectedModel={selectedModel}
                animationOptions={animationOptions}
                selectedAnimation={selectedAnimation}
                isPlaybackPaused={isPlaybackPaused}
                frameStride={frameStride}
                onModelChange={onModelChange}
                onAddModelDirectory={onAddModelDirectory}
                onAddAnimationFile={onAddAnimationFile}
                onAnimationChange={onAnimationChange}
                onTogglePlaybackPaused={onTogglePlaybackPaused}
                onStepBackwardStrideFrames={onStepBackwardStrideFrames}
                onStepBackwardSingleFrame={onStepBackwardSingleFrame}
                onStepForwardSingleFrame={onStepForwardSingleFrame}
                onStepForwardStrideFrames={onStepForwardStrideFrames}
                onFrameStrideChange={onFrameStrideChange}
            />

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
                    <ParameterPanel
                        projectionSettings={projectionSettings}
                        onProjectionSettingsChange={onProjectionSettingsChange}
                    />
                ) : (
                    <PartsPanel
                        parts={parts}
                        selectedPartId={selectedPartId}
                        partSelectionMode={partSelectionMode}
                        onSelect={onSelect}
                        onPartSelectionModeChange={onPartSelectionModeChange}
                    />
                )}
            </section>
        </aside>
    );
}

export default SidePanel;

