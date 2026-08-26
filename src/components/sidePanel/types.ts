import type { ProjectionOverlaySettings } from '../../lib/2DRenderShared/types';
import type { PartNode } from '../../lib/preprocess';
import type { PartSelectionMode } from '../modelViewport/partWireframe';

export type SidePanelProps = {
    parts: PartNode[];
    selectedPartId: string | null;
    partSelectionMode: PartSelectionMode;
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
    onPartSelectionModeChange: (mode: PartSelectionMode) => void;
    onProjectionSettingsChange: (settings: ProjectionOverlaySettings) => void;
};

export type VisiblePartRow = {
    path: string;
    id: string;
    label: string;
    depth: number;
    triangleCount: number;
    hasChildren: boolean;
    childCount: number;
    swatchColor?: string;
};

