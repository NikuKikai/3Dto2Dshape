import { useRef } from 'react';

type PlaybackControlsProps = {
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
};

function PlaybackControls({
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
}: PlaybackControlsProps) {
    const animationInputRef = useRef<HTMLInputElement | null>(null);

    return (
        <section className="panel-card playback-card">
            <div className="asset-select-row">
                <label className="projection-select">
                    <span>Model</span>
                    <select value={selectedModel} onChange={(event) => onModelChange(event.currentTarget.value)}>
                        <option value="" disabled>
                            No model
                        </option>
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
                    <select value={selectedAnimation} onChange={(event) => onAnimationChange(event.currentTarget.value)}>
                        <option value="" disabled>
                            No motion
                        </option>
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
    );
}

export default PlaybackControls;
