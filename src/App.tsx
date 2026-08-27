import { useEffect, useRef, useState } from 'react';
import ModelViewport, { type ModelViewportHandle } from './components/modelViewport/ModelViewport';
import SidePanel from './components/sidePanel/SidePanel';
import ProjectionOverlay, { type ProjectionOverlayHandle } from './components/ProjectionOverlay';
import type { PartNode } from './lib/preprocess';
import type { ProjectionOverlaySettings } from './lib/2DRenderShared/types';
import {
    collectDirectoryFiles,
    createDirectoryResourceUrls,
    normalizeAssetPath,
    parseLocalAssetOptions,
    type AssetOption,
    type WindowWithDirectoryPicker,
} from './components/modelViewport/assetOptions';
import { INITIAL_POSE_ANIMATION_VALUE } from './components/modelViewport/mmdConstants';
import type { PartSelectionMode } from './components/modelViewport/partWireframe';
import { setPerformanceLogEnabled } from './lib/perfLogger';

const LOCAL_MODEL_OPTIONS = import.meta.env.DEV
    ? parseLocalAssetOptions(import.meta.env.VITE_LOCAL_PMX_MODELS, 'model')
    : [];
const LOCAL_ANIMATION_OPTIONS = import.meta.env.DEV
    ? parseLocalAssetOptions(import.meta.env.VITE_LOCAL_VMD_MOTIONS, 'motion')
    : [];

function App() {
    const resultPaneRef = useRef<HTMLDivElement | null>(null);
    const projectionOverlayRef = useRef<ProjectionOverlayHandle | null>(null);
    const modelViewportRef = useRef<ModelViewportHandle | null>(null);
    const modelOptionsRef = useRef<AssetOption[]>(LOCAL_MODEL_OPTIONS);
    const animationOptionsRef = useRef<AssetOption[]>(LOCAL_ANIMATION_OPTIONS);
    const selectedAnimationInitialValue =
        LOCAL_ANIMATION_OPTIONS[0]?.value ?? (LOCAL_MODEL_OPTIONS[0] ? INITIAL_POSE_ANIMATION_VALUE : '');
    const [parts, setParts] = useState<PartNode[]>([]);
    const [selectedPartId, setSelectedPartId] = useState<string | null>(null);
    const [partSelectionMode, setPartSelectionMode] = useState<PartSelectionMode>('isolate');
    const [modelOptions, setModelOptions] = useState<AssetOption[]>(LOCAL_MODEL_OPTIONS);
    const [animationOptions, setAnimationOptions] = useState<AssetOption[]>(LOCAL_ANIMATION_OPTIONS);
    const [projectionSettings, setProjectionSettings] = useState<ProjectionOverlaySettings>({
        enabled: true,
        meshProjectionMode: 'cpu',
        simplifyEpsilon: 4,
        strokeWidth: 1.25,
        showContours: true,
        showSharedChains: false,
        motionFieldMode: 'off',
        opacity: 1,
        minTriangleCount: 80,
        motionVelocityDragStrength: 0.5,
        motionVelocityNormalThreshold: 0.2,
        motionVelocityNormalInfluence: 1.0,
        motionAccelerationStrength: 0.0,
        motionDecelerationStrength: 0.2,
        motionAccelerationNormalThreshold: 0.2,
        motionAccelerationNormalInfluence: 1.0,
        motionDragMaxPixels: 100,
        showPerformanceLog: false,
    });
    const [selectedModel, setSelectedModel] = useState<string>(LOCAL_MODEL_OPTIONS[0]?.value ?? '');
    const [selectedAnimation, setSelectedAnimation] = useState<string>(selectedAnimationInitialValue);
    const [frameStride, setFrameStride] = useState(2);
    const [isPlaybackPaused, setIsPlaybackPaused] = useState(false);

    useEffect(() => {
        return () => {
            modelOptionsRef.current.forEach((option) => {
                if (option.objectUrl) {
                    URL.revokeObjectURL(option.objectUrl);
                }
                option.resourceUrls?.forEach((url) => URL.revokeObjectURL(url));
            });
            animationOptionsRef.current.forEach((option) => {
                if (option.objectUrl) {
                    URL.revokeObjectURL(option.objectUrl);
                }
            });
        };
    }, []);

    useEffect(() => {
        modelOptionsRef.current = modelOptions;
    }, [modelOptions]);

    useEffect(() => {
        animationOptionsRef.current = animationOptions;
    }, [animationOptions]);

    useEffect(() => {
        setPerformanceLogEnabled(projectionSettings.showPerformanceLog);
    }, [projectionSettings.showPerformanceLog]);

    const handleAddModelDirectory = async () => {
        const directoryPicker = (window as WindowWithDirectoryPicker).showDirectoryPicker;
        if (!directoryPicker) {
            console.warn('Directory import is not supported by this browser.');
            return;
        }

        const directory = await directoryPicker();
        const files = await collectDirectoryFiles(directory);
        const modelFile = files.find(({ path }) => path.toLowerCase().endsWith('.pmx'));
        if (!modelFile) {
            console.warn('Selected directory does not contain a PMX file.');
            return;
        }

        const resourceUrls = createDirectoryResourceUrls(files);
        const modelUrl = resourceUrls.get(normalizeAssetPath(modelFile.path));
        if (!modelUrl) {
            return;
        }

        const option: AssetOption = {
            label: modelFile.file.name.replace(/\.pmx$/i, ''),
            value: `model:file:${crypto.randomUUID()}`,
            url: modelUrl,
            objectUrl: modelUrl,
            resourceUrls,
        };
        setModelOptions((current) => [...current, option]);
        setSelectedModel(option.value);
        if (!selectedAnimation) {
            setSelectedAnimation(INITIAL_POSE_ANIMATION_VALUE);
        }
    };

    const handleAddAnimationFile = (file: File) => {
        if (!file.name.toLowerCase().endsWith('.vmd')) {
            return;
        }

        const objectUrl = URL.createObjectURL(file);
        const option: AssetOption = {
            label: file.name.replace(/\.vmd$/i, ''),
            value: `motion:file:${crypto.randomUUID()}`,
            url: objectUrl,
            objectUrl,
        };
        setAnimationOptions((current) => [...current, option]);
        setSelectedAnimation(option.value);
    };

    const selectedModelExists = modelOptions.some((option) => option.value === selectedModel);
    const displayedSelectedModel = selectedModelExists ? selectedModel : '';
    const displayedAnimationOptions = [
        ...(selectedModelExists ? [{ label: 'Initial Pose', value: INITIAL_POSE_ANIMATION_VALUE }] : []),
        ...animationOptions.map(({ label, value }) => ({ label, value })),
    ];
    const selectedAnimationExistsInDisplay = displayedAnimationOptions.some((option) => option.value === selectedAnimation);
    const displayedSelectedAnimation = selectedAnimationExistsInDisplay ? selectedAnimation : '';

    return (
        <div className="app-shell">
            <SidePanel
                parts={parts}
                selectedPartId={selectedPartId}
                partSelectionMode={partSelectionMode}
                projectionSettings={projectionSettings}
                modelOptions={modelOptions.map(({ label, value }) => ({ label, value }))}
                selectedModel={displayedSelectedModel}
                animationOptions={displayedAnimationOptions}
                selectedAnimation={displayedSelectedAnimation}
                isPlaybackPaused={isPlaybackPaused}
                frameStride={frameStride}
                onModelChange={setSelectedModel}
                onAddModelDirectory={handleAddModelDirectory}
                onAddAnimationFile={handleAddAnimationFile}
                onAnimationChange={setSelectedAnimation}
                onTogglePlaybackPaused={() => setIsPlaybackPaused((current) => !current)}
                onStepBackwardStrideFrames={() => modelViewportRef.current?.stepBackwardStrideFrames()}
                onStepBackwardSingleFrame={() => modelViewportRef.current?.stepBackwardSingleFrame()}
                onStepForwardSingleFrame={() => modelViewportRef.current?.stepForwardSingleFrame()}
                onStepForwardStrideFrames={() => modelViewportRef.current?.stepForwardStrideFrames()}
                onFrameStrideChange={setFrameStride}
                onSelect={setSelectedPartId}
                onPartSelectionModeChange={setPartSelectionMode}
                onProjectionSettingsChange={setProjectionSettings}
            />
            <div className="viewport-pane">
                <ModelViewport
                    ref={modelViewportRef}
                    resultPaneRef={resultPaneRef}
                    projectionOverlayRef={projectionOverlayRef}
                    parts={parts}
                    selectedPartId={selectedPartId}
                    partSelectionMode={partSelectionMode}
                    modelOptions={modelOptions}
                    selectedModel={displayedSelectedModel}
                    animationOptions={animationOptions}
                    selectedAnimation={displayedSelectedAnimation}
                    projectionSettings={projectionSettings}
                    frameStride={frameStride}
                    isPlaybackPaused={isPlaybackPaused}
                    onPartsChange={setParts}
                    onSelectedPartChange={setSelectedPartId}
                    onPlaybackPausedChange={setIsPlaybackPaused}
                />
            </div>
            <div ref={resultPaneRef} className="result-pane">
                <ProjectionOverlay ref={projectionOverlayRef} />
            </div>
        </div>
    );
}

export default App;
