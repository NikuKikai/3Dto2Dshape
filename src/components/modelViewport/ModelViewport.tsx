import { forwardRef, useEffect, useImperativeHandle, useRef } from 'react';
import * as THREE from 'three';
import { MMDAnimationHelper } from 'three/examples/jsm/animation/MMDAnimationHelper.js';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { MMDLoader } from 'three/examples/jsm/loaders/MMDLoader.js';
import type { ProjectionOverlayHandle } from '../ProjectionOverlay';
import {
    areModelTexturesReady,
    splitModelParts,
    type PartNode,
    type ProjectionPartSource,
} from '../../lib/preprocess';
import type { ProjectionMaskState, ProjectionOverlaySettings } from '../../lib/2DRenderShared/types';
import { createProjectionMaskState } from '../../lib/2DRenderShared/maskState';
import { getCpuScreenProjector, getWebGpuScreenProjector } from '../../lib/2DRenderStages/meshProjection';
import { resolveModelResourceUrl, type AssetOption } from './assetOptions';
import { ensureAmmo } from './ammo';
import { ANIMATION_FRAME_SECONDS, INITIAL_POSE_ANIMATION_VALUE } from './mmdConstants';
import {
    buildTriangleDebugLines,
    getAdjacentFaceIndices,
    getIntersectionMaterialIndex,
    logTriangleDebugInfo,
} from './triangleDebug';
import {
    buildWireframeEntries,
    buildSharedChainWireframeEntries,
    collectLeafIds,
    createPartWireframe,
    updateWireframeEntries,
    writeWireframeGeometry,
    type PartSelectionMode,
    type PartWireframeEntry,
} from './partWireframe';
import { applyPartVisibility, type MaterialVisibilityState } from './partVisibility';
import type { ProjectionSharedChain } from '../../lib/preprocess';


export type ModelViewportHandle = {
    stepBackwardStrideFrames: () => void;
    stepBackwardSingleFrame: () => void;
    stepForwardSingleFrame: () => void;
    stepForwardStrideFrames: () => void;
};

type ModelViewportProps = {
    resultPaneRef: React.RefObject<HTMLDivElement | null>;
    projectionOverlayRef: React.RefObject<ProjectionOverlayHandle | null>;
    parts: PartNode[];
    selectedPartId: string | null;
    partSelectionMode: PartSelectionMode;
    modelOptions: AssetOption[];
    selectedModel: string;
    animationOptions: AssetOption[];
    selectedAnimation: string;
    projectionSettings: ProjectionOverlaySettings;
    frameStride: number;
    isPlaybackPaused: boolean;
    onPartsChange: (parts: PartNode[]) => void;
    onSelectedPartChange: (partId: string | null) => void;
    onPlaybackPausedChange: (value: boolean | ((current: boolean) => boolean)) => void;
};

function ModelViewport(
    {
        resultPaneRef,
        projectionOverlayRef,
        parts,
        selectedPartId,
        partSelectionMode,
        modelOptions,
        selectedModel,
        animationOptions,
        selectedAnimation,
        projectionSettings,
        frameStride,
        isPlaybackPaused,
        onPartsChange,
        onSelectedPartChange,
        onPlaybackPausedChange,
    }: ModelViewportProps,
    ref: React.ForwardedRef<ModelViewportHandle>,
) {
    const mountRef = useRef<HTMLDivElement | null>(null);
    const modelRef = useRef<THREE.Object3D | null>(null);
    const materialStateRef = useRef(new WeakMap<THREE.Material, MaterialVisibilityState>());
    const leafMaterialMapRef = useRef(new Map<string, THREE.Material>());
    const projectionPartsRef = useRef<ProjectionPartSource[]>([]);
    const projectionSharedChainsRef = useRef<ProjectionSharedChain[]>([]);
    const projectionMaskStateRef = useRef<ProjectionMaskState | null>(null);
    const partSelectionModeRef = useRef<PartSelectionMode>(partSelectionMode);
    const partsRef = useRef<PartNode[]>(parts);
    const selectedPartIdRef = useRef<string | null>(selectedPartId);
    const refreshPartWireframesRef = useRef<(() => void) | null>(null);
    const projectionSettingsRef = useRef<ProjectionOverlaySettings>(projectionSettings);
    const visibleLeafIdsRef = useRef<Set<string> | null>(null);
    const selectedModelRef = useRef<string>(selectedModel);
    const selectedAnimationRef = useRef<string>(selectedAnimation);
    const modelOptionsRef = useRef<AssetOption[]>(modelOptions);
    const animationOptionsRef = useRef<AssetOption[]>(animationOptions);
    const reloadModelRef = useRef<(() => void) | null>(null);
    const reloadAnimationRef = useRef<(() => void) | null>(null);
    const playbackControlsRef = useRef<ModelViewportHandle>({
        stepBackwardStrideFrames: () => {},
        stepBackwardSingleFrame: () => {},
        stepForwardSingleFrame: () => {},
        stepForwardStrideFrames: () => {},
    });
    const frameStrideRef = useRef(frameStride);
    const playbackPausedRef = useRef(isPlaybackPaused);
    const currentAnimationTimeRef = useRef(0);
    const currentAnimationDurationRef = useRef(0);
    const renderTickRef = useRef(1);

    const requestRender = () => {
        renderTickRef.current += 1;
    };

    useImperativeHandle(ref, () => playbackControlsRef.current, []);

    useEffect(() => {
        projectionSettingsRef.current = projectionSettings;
        requestRender();
    }, [projectionSettings]);

    useEffect(() => {
        frameStrideRef.current = frameStride;
    }, [frameStride]);

    useEffect(() => {
        playbackPausedRef.current = isPlaybackPaused;
    }, [isPlaybackPaused]);

    useEffect(() => {
        partSelectionModeRef.current = partSelectionMode;
        requestRender();
        refreshPartWireframesRef.current?.();
    }, [partSelectionMode]);

    useEffect(() => {
        partsRef.current = parts;
        refreshPartWireframesRef.current?.();
    }, [parts]);

    useEffect(() => {
        selectedPartIdRef.current = selectedPartId;
        requestRender();
        refreshPartWireframesRef.current?.();
    }, [selectedPartId]);

    useEffect(() => {
        modelOptionsRef.current = modelOptions;
    }, [modelOptions]);

    useEffect(() => {
        animationOptionsRef.current = animationOptions;
    }, [animationOptions]);

    useEffect(() => {
        selectedModelRef.current = selectedModel;
        requestRender();
        reloadModelRef.current?.();
    }, [selectedModel]);

    useEffect(() => {
        selectedAnimationRef.current = selectedAnimation;
        requestRender();
        reloadAnimationRef.current?.();
    }, [selectedAnimation]);

    useEffect(() => {
        visibleLeafIdsRef.current = applyPartVisibility({
            parts,
            selectedPartId,
            partSelectionMode,
            leafMaterialMap: leafMaterialMapRef.current,
            materialStateMap: materialStateRef.current,
        });
    }, [parts, selectedPartId, partSelectionMode]);

    useEffect(() => {
        const mount = mountRef.current;
        if (!mount) {
            return;
        }

        const scene = new THREE.Scene();
        scene.background = new THREE.Color(0x87ceeb);

        const camera = new THREE.PerspectiveCamera(
            35,
            mount.clientWidth / mount.clientHeight,
            0.1,
            200,
        );
        camera.position.set(0, 10, 28);

        const renderer = new THREE.WebGLRenderer({
            antialias: true,
            alpha: false,
        });
        renderer.setPixelRatio(window.devicePixelRatio);
        renderer.setSize(mount.clientWidth, mount.clientHeight);
        renderer.outputColorSpace = THREE.SRGBColorSpace;
        mount.appendChild(renderer.domElement);

        const controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.5;
        controls.target.set(0, 10, 0);
        controls.minDistance = 8;
        controls.maxDistance = 60;
        controls.enablePan = true;
        controls.mouseButtons = {
            LEFT: THREE.MOUSE.ROTATE,
            MIDDLE: THREE.MOUSE.DOLLY,
            RIGHT: THREE.MOUSE.PAN,
        };
        const onCameraChange = () => {
            requestRender();
        };
        controls.addEventListener('change', onCameraChange);

        const loader = new MMDLoader();
        const mmdHelper = new MMDAnimationHelper({
            afterglow: 0,
            resetPhysicsOnLoop: true,
        });
        const raycaster = new THREE.Raycaster();
        const pointer = new THREE.Vector2();
        let disposed = false;
        let model: THREE.Object3D | null = null;
        let segmentationTimer: number | null = null;
        let pointerDown: { x: number; y: number; button: number } | null = null;
        let debugLineOverlay: THREE.Object3D | null = null;
        let targetMeshForAnimation: THREE.SkinnedMesh | null = null;
        let pendingVmdAnimation: THREE.AnimationClip | null = null;
        let segmentationReady = false;
        let helperAttached = false;
        let animationLoadToken = 0;
        let modelLoadToken = 0;
        let groundGrid: THREE.GridHelper | null = null;
        let selectedWireframe: THREE.LineSegments | null = null;
        let otherWireframe: THREE.LineSegments | null = null;
        let selectedSharedChainWireframe: THREE.LineSegments | null = null;
        let otherSharedChainWireframe: THREE.LineSegments | null = null;
        let selectedWireframeEntries: PartWireframeEntry[] = [];
        let otherWireframeEntries: PartWireframeEntry[] = [];
        let selectedSharedChainWireframeEntries: PartWireframeEntry[] = [];
        let otherSharedChainWireframeEntries: PartWireframeEntry[] = [];

        const getSelectedModelOption = () =>
            modelOptionsRef.current.find((option) => option.value === selectedModelRef.current) ?? null;

        const getSelectedAnimationOption = () =>
            animationOptionsRef.current.find((option) => option.value === selectedAnimationRef.current) ?? null;

        const disposeObject = (object: THREE.Object3D) => {
            object.traverse((child) => {
                const meshChild = child as THREE.Mesh;
                meshChild.geometry?.dispose?.();
                const material = meshChild.material;
                if (Array.isArray(material)) {
                    material.forEach((entry) => entry.dispose());
                } else {
                    material?.dispose?.();
                }
            });
        };

        const clearDebugOverlay = () => {
            if (!debugLineOverlay) {
                return;
            }
            scene.remove(debugLineOverlay);
            debugLineOverlay.traverse((child) => {
                if (child instanceof THREE.LineSegments) {
                    child.geometry.dispose();
                    const materials = Array.isArray(child.material) ? child.material : [child.material];
                    materials.forEach((material) => material.dispose());
                }
            });
            debugLineOverlay = null;
        };

        const clearPartWireframes = () => {
            [
                selectedWireframe,
                otherWireframe,
                selectedSharedChainWireframe,
                otherSharedChainWireframe,
            ].forEach((line) => {
                if (!line) {
                    return;
                }
                scene.remove(line);
                line.geometry.dispose();
                const materials = Array.isArray(line.material) ? line.material : [line.material];
                materials.forEach((material) => material.dispose());
            });
            selectedWireframe = null;
            otherWireframe = null;
            selectedSharedChainWireframe = null;
            otherSharedChainWireframe = null;
            selectedWireframeEntries = [];
            otherWireframeEntries = [];
            selectedSharedChainWireframeEntries = [];
            otherSharedChainWireframeEntries = [];
        };

        const clearGroundGrid = () => {
            if (!groundGrid) {
                return;
            }
            scene.remove(groundGrid);
            groundGrid.geometry.dispose();
            groundGrid.material.dispose();
            groundGrid = null;
        };

        const updateGroundGrid = (modelSize: THREE.Vector3) => {
            clearGroundGrid();
            const diameter = Math.max(modelSize.x, modelSize.z, modelSize.y * 0.6, 10);
            const gridSize = Math.ceil(diameter * 4);
            const divisions = Math.max(8, Math.min(48, Math.ceil(gridSize / 2.5)));
            groundGrid = new THREE.GridHelper(gridSize, divisions, 0x3b82a0, 0x6fb6d1);
            groundGrid.position.y = 0;
            scene.add(groundGrid);
        };

        const refreshPartWireframes = () => {
            clearPartWireframes();
            if (partSelectionModeRef.current !== 'wireframe' || !modelRef.current) {
                return;
            }

            const selectedLeafIds = collectLeafIds(partsRef.current, selectedPartIdRef.current);
            const selectedParts = selectedLeafIds
                ? projectionPartsRef.current.filter((part) => selectedLeafIds.has(part.leafId))
                : [];
            const otherParts = selectedLeafIds
                ? projectionPartsRef.current.filter((part) => !selectedLeafIds.has(part.leafId))
                : projectionPartsRef.current;
            const selectedSharedChains = selectedLeafIds
                ? projectionSharedChainsRef.current.filter((chain) =>
                    chain.leafIds.some((leafId) => selectedLeafIds.has(leafId)),
                )
                : [];
            const otherSharedChains = selectedLeafIds
                ? projectionSharedChainsRef.current.filter((chain) =>
                    !chain.leafIds.some((leafId) => selectedLeafIds.has(leafId)),
                )
                : projectionSharedChainsRef.current;

            const selected = buildWireframeEntries(selectedParts);
            const other = buildWireframeEntries(otherParts);
            const selectedShared = buildSharedChainWireframeEntries(selectedSharedChains);
            const otherShared = buildSharedChainWireframeEntries(otherSharedChains);
            selectedWireframeEntries = selected.entries;
            otherWireframeEntries = other.entries;
            selectedSharedChainWireframeEntries = selectedShared.entries;
            otherSharedChainWireframeEntries = otherShared.entries;
            updateWireframeEntries(selectedWireframeEntries);
            updateWireframeEntries(otherWireframeEntries);
            updateWireframeEntries(selectedSharedChainWireframeEntries);
            updateWireframeEntries(otherSharedChainWireframeEntries);

            if (other.positionCount > 0) {
                otherWireframe = createPartWireframe(otherWireframeEntries, other.positionCount, 0x00d06f, {
                    opacity: 0.45,
                    lineWidth: 0.5,
                });
                scene.add(otherWireframe);
            }
            if (selected.positionCount > 0) {
                selectedWireframe = createPartWireframe(selectedWireframeEntries, selected.positionCount, 0xff9f1a, {
                    opacity: 0.85,
                    lineWidth: 0.75,
                });
                scene.add(selectedWireframe);
            }
            if (otherShared.positionCount > 0) {
                otherSharedChainWireframe = createPartWireframe(
                    otherSharedChainWireframeEntries,
                    otherShared.positionCount,
                    0xffd400,
                    {
                        opacity: 0.95,
                        lineWidth: 2,
                    },
                );
                scene.add(otherSharedChainWireframe);
            }
            if (selectedShared.positionCount > 0) {
                selectedSharedChainWireframe = createPartWireframe(
                    selectedSharedChainWireframeEntries,
                    selectedShared.positionCount,
                    0xff2222,
                    {
                        opacity: 1,
                        lineWidth: 2,
                    },
                );
                scene.add(selectedSharedChainWireframe);
            }
        };
        refreshPartWireframesRef.current = refreshPartWireframes;

        const updatePartWireframeGeometry = () => {
            if (partSelectionModeRef.current !== 'wireframe') {
                return;
            }

            updateWireframeEntries(otherWireframeEntries);
            updateWireframeEntries(selectedWireframeEntries);
            updateWireframeEntries(otherSharedChainWireframeEntries);
            updateWireframeEntries(selectedSharedChainWireframeEntries);
            [
                { line: otherWireframe, entries: otherWireframeEntries },
                { line: selectedWireframe, entries: selectedWireframeEntries },
                { line: otherSharedChainWireframe, entries: otherSharedChainWireframeEntries },
                { line: selectedSharedChainWireframe, entries: selectedSharedChainWireframeEntries },
            ].forEach(({ line, entries }) => {
                if (!line) {
                    return;
                }
                writeWireframeGeometry(line, entries);
            });
        };

        const resetMeshPose = (targetMesh: THREE.SkinnedMesh) => {
            targetMesh.pose();
            targetMesh.skeleton.pose();
            if (targetMesh.morphTargetInfluences) {
                targetMesh.morphTargetInfluences.fill(0);
            }
            targetMesh.updateMatrixWorld(true);
            modelRef.current?.updateMatrixWorld(true);
        };

        const detachCurrentAnimation = (targetMesh: THREE.SkinnedMesh) => {
            const helperObjects = mmdHelper.objects as Map<
                THREE.Object3D,
                {
                    mixer?: THREE.AnimationMixer;
                    physics?: { reset?: () => void };
                }
            >;
            const helperObject = helperObjects.get(targetMesh);
            helperObject?.mixer?.stopAllAction();
            helperObject?.mixer?.uncacheRoot(targetMesh);
            helperObject?.physics?.reset?.();

            try {
                mmdHelper.remove(targetMesh);
            } catch {
                // ignore missing helper entries during animation replacement
            }

            resetMeshPose(targetMesh);
        };

        const resetLoadedModelState = () => {
            if (segmentationTimer !== null) {
                window.clearTimeout(segmentationTimer);
                segmentationTimer = null;
            }
            clearDebugOverlay();
            clearPartWireframes();
            if (targetMeshForAnimation) {
                detachCurrentAnimation(targetMeshForAnimation);
            }
            if (model) {
                scene.remove(model);
                disposeObject(model);
            }
            clearGroundGrid();
            model = null;
            modelRef.current = null;
            targetMeshForAnimation = null;
            pendingVmdAnimation = null;
            segmentationReady = false;
            helperAttached = false;
            leafMaterialMapRef.current.clear();
            projectionPartsRef.current = [];
            projectionSharedChainsRef.current = [];
            projectionMaskStateRef.current = null;
            visibleLeafIdsRef.current = null;
            onSelectedPartChange(null);
            onPartsChange([]);
            requestRender();
        };

        const tryAttachMmdAnimation = async () => {
            if (
                disposed ||
                helperAttached ||
                !segmentationReady ||
                !targetMeshForAnimation ||
                !pendingVmdAnimation
            ) {
                return;
            }

            const targetMesh = targetMeshForAnimation;
            const animation = pendingVmdAnimation;
            helperAttached = true;
            currentAnimationTimeRef.current = 0;
            currentAnimationDurationRef.current = animation.duration;

            const mmdMeta = (
                targetMesh.geometry.userData as {
                    MMD?: {
                        rigidBodies?: unknown[];
                        constraints?: unknown[];
                        bones?: unknown[];
                    };
                }
            ).MMD;

            console.log('MMD playback setup.', {
                trackCount: animation.tracks.length,
                rigidBodyCount: mmdMeta?.rigidBodies?.length ?? 0,
                constraintCount: mmdMeta?.constraints?.length ?? 0,
                boneCount: mmdMeta?.bones?.length ?? targetMesh.skeleton.bones.length,
            });

            try {
                detachCurrentAnimation(targetMesh);
                await ensureAmmo();
                if (disposed) {
                    return;
                }
                mmdHelper.add(targetMesh, {
                    animation,
                    physics: true,
                });
                requestRender();
                console.log('Applied VMD animation with physics.', {
                    clip: animation.name,
                    trackCount: animation.tracks.length,
                });
            } catch (error) {
                console.warn('Physics setup failed, falling back to animation only.', error);
                try {
                    mmdHelper.add(targetMesh, {
                        animation,
                        physics: false,
                    });
                    requestRender();
                    console.log('Applied VMD animation without physics.', {
                        clip: animation.name,
                        trackCount: animation.tracks.length,
                    });
                } catch (fallbackError) {
                    helperAttached = false;
                    console.warn('Failed to apply VMD animation.', fallbackError);
                }
            }
        };

        const loadSelectedAnimation = () => {
            const targetMesh = targetMeshForAnimation;
            if (!targetMesh || disposed) {
                return;
            }

            animationLoadToken += 1;
            const currentToken = animationLoadToken;
            helperAttached = false;
            pendingVmdAnimation = null;
            currentAnimationTimeRef.current = 0;
            currentAnimationDurationRef.current = 0;
            requestRender();

                detachCurrentAnimation(targetMesh);

            const selectedAnimationOption = getSelectedAnimationOption();
            if (!selectedAnimationOption) {
                resetMeshPose(targetMesh);
                return;
            }

            if (selectedAnimationRef.current === INITIAL_POSE_ANIMATION_VALUE) {
                resetMeshPose(targetMesh);
                return;
            }

            loader.loadAnimation(
                selectedAnimationOption.url,
                targetMesh,
                (animation: THREE.AnimationClip) => {
                    if (disposed || currentToken !== animationLoadToken) {
                        return;
                    }

                    pendingVmdAnimation = animation;
                    void tryAttachMmdAnimation();
                },
                undefined,
                (error: unknown) => {
                    if (currentToken !== animationLoadToken) {
                        return;
                    }
                    console.warn('Failed to load VMD animation.', error);
                },
            );
        };
        reloadAnimationRef.current = loadSelectedAnimation;

        const getAnimationMixer = () => {
            const targetMesh = targetMeshForAnimation;
            if (!targetMesh) {
                return null;
            }

            const helperObject = (mmdHelper.objects as Map<THREE.Object3D, { mixer?: THREE.AnimationMixer }>).get(
                targetMesh,
            );
            return helperObject?.mixer ?? null;
        };

        const setAnimationTime = (timeSeconds: number) => {
            const targetMesh = targetMeshForAnimation;
            const mixer = getAnimationMixer();
            if (!targetMesh || !mixer) {
                return;
            }

            mixer.setTime(timeSeconds);
            currentAnimationTimeRef.current = timeSeconds;
            targetMesh.updateMatrixWorld(true);
            modelRef.current?.updateMatrixWorld(true);
            requestRender();
        };

        const stepAnimationByFrames = (frameCount: number) => {
            if (selectedAnimationRef.current === INITIAL_POSE_ANIMATION_VALUE) {
                return;
            }

            const duration = currentAnimationDurationRef.current;
            if (duration <= 0) {
                return;
            }

            playbackPausedRef.current = true;
            onPlaybackPausedChange(true);
            const deltaSeconds = frameCount * ANIMATION_FRAME_SECONDS;
            const nextTime =
                ((currentAnimationTimeRef.current + deltaSeconds) % duration + duration) % duration;
            setAnimationTime(nextTime);
        };
        playbackControlsRef.current.stepBackwardStrideFrames = () => stepAnimationByFrames(-frameStrideRef.current);
        playbackControlsRef.current.stepBackwardSingleFrame = () => stepAnimationByFrames(-1);
        playbackControlsRef.current.stepForwardSingleFrame = () => stepAnimationByFrames(1);
        playbackControlsRef.current.stepForwardStrideFrames = () => stepAnimationByFrames(frameStrideRef.current);

        const applySegmentation = (targetModel: THREE.Object3D, modelName: string) => {
            const segmentation = splitModelParts(targetModel, modelName);
            leafMaterialMapRef.current = segmentation.leafMaterialMap;
            projectionPartsRef.current = segmentation.projectionParts;
            projectionSharedChainsRef.current = segmentation.projectionSharedChains;
            projectionMaskStateRef.current = createProjectionMaskState(
                targetModel,
                segmentation.leafMaterialMap,
                segmentation.projectionParts,
                segmentation.projectionSharedChains,
            );
            segmentation.leafMaterialMap.forEach((material) => {
                materialStateRef.current.set(material, {
                    visible: material.visible,
                });
            });
            onPartsChange(segmentation.parts);
            segmentationReady = true;
            window.setTimeout(() => refreshPartWireframes(), 0);
            void tryAttachMmdAnimation();
        };

        const scheduleSegmentation = (targetModel: THREE.Object3D, modelName: string) => {
            const attempt = () => {
                if (disposed) {
                    return;
                }

                if (areModelTexturesReady(targetModel)) {
                    applySegmentation(targetModel, modelName);
                    return;
                }

                segmentationTimer = window.setTimeout(attempt, 120);
            };

            attempt();
        };

        const loadSelectedModel = () => {
            const selectedModelOption = getSelectedModelOption();
            modelLoadToken += 1;
            const currentToken = modelLoadToken;
            resetLoadedModelState();

            if (!selectedModelOption) {
                return;
            }

            const modelManager = new THREE.LoadingManager();
            modelManager.setURLModifier((url) => resolveModelResourceUrl(url, selectedModelOption.resourceUrls));
            const modelLoader = new MMDLoader(modelManager);

            modelLoader.load(
                selectedModelOption.url,
                (loadedModel: THREE.Object3D) => {
                if (disposed) {
                    return;
                }
                if (currentToken !== modelLoadToken) {
                    disposeObject(loadedModel);
                    return;
                }

                model = loadedModel;
                modelRef.current = loadedModel;
                const currentModel = loadedModel;
                const box = new THREE.Box3().setFromObject(currentModel);
                const center = box.getCenter(new THREE.Vector3());
                const size = box.getSize(new THREE.Vector3());

                currentModel.position.sub(center);
                currentModel.position.y += size.y * 0.5;

                scene.add(currentModel);
                updateGroundGrid(size);
                scheduleSegmentation(currentModel, selectedModelOption.label);
                controls.target.set(0, size.y * 0.45, 0);
                camera.position.set(size.x * 0.7, size.y * 0.75, size.z * 2.6 + 8);
                controls.update();

                const targetMesh = currentModel.getObjectByProperty('isSkinnedMesh', true) as THREE.SkinnedMesh | undefined;
                if (!targetMesh) {
                    console.warn('No skinned mesh found on PMX model for VMD playback.');
                    return;
                }
                targetMeshForAnimation = targetMesh;
                loadSelectedAnimation();
            },
            undefined,
            (error: unknown) => {
                if (currentToken !== modelLoadToken) {
                    return;
                }
                console.error('Failed to load PMX model.', error);
            },
            );
        };
        reloadModelRef.current = loadSelectedModel;
        loadSelectedModel();

        const onResize = () => {
            const { clientWidth, clientHeight } = mount;
            camera.aspect = clientWidth / clientHeight;
            camera.updateProjectionMatrix();
            renderer.setSize(clientWidth, clientHeight);
        };

        const getLeafIdFromIntersection = (intersection: THREE.Intersection<THREE.Object3D>) => {
            const object = intersection.object as THREE.Mesh & {
                userData: {
                    partLeafIdByMaterialIndex?: string[];
                };
            };
            const leafIds = object.userData.partLeafIdByMaterialIndex;
            if (!leafIds || leafIds.length === 0) {
                return null;
            }

            const materialIndex = getIntersectionMaterialIndex(object.geometry, intersection);
            if (materialIndex === null) {
                return null;
            }

            return leafIds[materialIndex] ?? null;
        };

        const onPointerDown = (event: PointerEvent) => {
            pointerDown = {
                x: event.clientX,
                y: event.clientY,
                button: event.button,
            };
        };

        const onPointerUp = (event: PointerEvent) => {
            if (!pointerDown || !modelRef.current) {
                pointerDown = null;
                return;
            }

            const downState = pointerDown;
            pointerDown = null;
            const moved = Math.hypot(event.clientX - downState.x, event.clientY - downState.y);
            if (moved > 4 || event.button !== downState.button) {
                return;
            }

            const rect = renderer.domElement.getBoundingClientRect();
            pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
            pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
            raycaster.setFromCamera(pointer, camera);
            const intersections = raycaster.intersectObject(modelRef.current, true);
            const hit = intersections.find(
                (intersection) => intersection.object instanceof THREE.Mesh || intersection.object instanceof THREE.SkinnedMesh,
            );
            if (!hit) {
                if (event.button === 2) {
                    clearDebugOverlay();
                }
                return;
            }

            if (event.button === 0) {
                const leafId = getLeafIdFromIntersection(hit);
                if (leafId) {
                    onSelectedPartChange(leafId);
                }
                return;
            }

            if (event.button !== 2 || hit.faceIndex === undefined || hit.faceIndex === null) {
                return;
            }

            const object = hit.object;
            if (!(object instanceof THREE.Mesh || object instanceof THREE.SkinnedMesh)) {
                return;
            }

            clearDebugOverlay();
            const adjacentFaceIndices = getAdjacentFaceIndices(object.geometry, hit.faceIndex);
            const debugGroup = new THREE.Group();
            debugGroup.add(buildTriangleDebugLines(object, [hit.faceIndex, ...adjacentFaceIndices]));

            const hitLeafId = getLeafIdFromIntersection(hit);
            const selectedLeafIds = hitLeafId ? new Set([hitLeafId]) : collectLeafIds(partsRef.current, selectedPartIdRef.current);
            const selectedSharedChains = selectedLeafIds
                ? projectionSharedChainsRef.current.filter((chain) =>
                    chain.leafIds.some((leafId) => selectedLeafIds.has(leafId)),
                )
                : [];
            const otherSharedChains = selectedLeafIds
                ? projectionSharedChainsRef.current.filter((chain) =>
                    !chain.leafIds.some((leafId) => selectedLeafIds.has(leafId)),
                )
                : projectionSharedChainsRef.current;
            const selectedShared = buildSharedChainWireframeEntries(selectedSharedChains);
            const otherShared = buildSharedChainWireframeEntries(otherSharedChains);
            updateWireframeEntries(selectedShared.entries);
            updateWireframeEntries(otherShared.entries);
            if (otherShared.positionCount > 0) {
                debugGroup.add(createPartWireframe(otherShared.entries, otherShared.positionCount, 0xffd400, {
                    opacity: 0.95,
                    lineWidth: 2,
                }));
            }
            if (selectedShared.positionCount > 0) {
                debugGroup.add(createPartWireframe(selectedShared.entries, selectedShared.positionCount, 0xff2222, {
                    opacity: 1,
                    lineWidth: 2,
                }));
            }

            debugLineOverlay = debugGroup;
            scene.add(debugLineOverlay);
            logTriangleDebugInfo(hit);
        };

        const onContextMenu = (event: MouseEvent) => {
            event.preventDefault();
        };

        const clock = new THREE.Clock();
        const cpuProjector = getCpuScreenProjector();
        const webGpuProjector = getWebGpuScreenProjector();
        let projectionFrameId = 0;
        let submittedFrameStepTick = -1;
        let submittedRenderTick = -1;
        const animate = () => {
            if (disposed) {
                return;
            }

            requestAnimationFrame(animate);
            const delta = clock.getDelta();
            if (!playbackPausedRef.current) {
                mmdHelper.update(delta);
                if (currentAnimationDurationRef.current > 0) {
                    currentAnimationTimeRef.current =
                        ((currentAnimationTimeRef.current + delta) % currentAnimationDurationRef.current +
                            currentAnimationDurationRef.current) %
                        currentAnimationDurationRef.current;
                }
            }
            if (!playbackPausedRef.current && model && 'update' in model && typeof model.update === 'function') {
                model.update(delta);
            }
            if (!playbackPausedRef.current) {
                modelRef.current?.updateMatrixWorld(true);
            }
            controls.update();
            updatePartWireframeGeometry();
            renderer.render(scene, camera);
            const resultPane = resultPaneRef.current;
            const resultWidth = resultPane?.clientWidth ?? 0;
            const resultHeight = resultPane?.clientHeight ?? 0;
            projectionFrameId += 1;
            const currentStride = Math.max(1, Math.floor(frameStrideRef.current));
            const frameStepTick = Math.floor((projectionFrameId - 1) / currentStride);
            const currentRenderTick = renderTickRef.current;
            const shouldSubmitProjection =
                currentRenderTick !== submittedRenderTick ||
                (!playbackPausedRef.current && frameStepTick !== submittedFrameStepTick);

            if (shouldSubmitProjection && projectionMaskStateRef.current) {
                const projectionSettings = projectionSettingsRef.current;
                const meshProjector = projectionSettings.meshProjectionMode === 'cpu'
                    ? cpuProjector
                    : webGpuProjector;

                if (meshProjector.isBusy() || projectionOverlayRef.current?.isBusy()) {
                    return;
                }

                submittedFrameStepTick = frameStepTick;
                submittedRenderTick = currentRenderTick;
                meshProjector.requestFrame(
                    projectionPartsRef.current,
                    camera,
                    resultWidth,
                    resultHeight,
                    projectionFrameId,
                );
                projectionOverlayRef.current?.renderFrame(
                    renderer,
                    scene,
                    camera,
                    modelRef.current,
                    resultWidth,
                    resultHeight,
                    projectionPartsRef.current,
                    projectionMaskStateRef.current,
                    projectionSettings,
                    visibleLeafIdsRef.current,
                    projectionFrameId,
                );
            }
        };

        window.addEventListener('resize', onResize);
        renderer.domElement.addEventListener('pointerdown', onPointerDown);
        renderer.domElement.addEventListener('pointerup', onPointerUp);
        renderer.domElement.addEventListener('contextmenu', onContextMenu);
        animate();

        return () => {
            disposed = true;
            if (segmentationTimer !== null) {
                window.clearTimeout(segmentationTimer);
            }
            clearDebugOverlay();
            clearPartWireframes();
            clearGroundGrid();
            modelRef.current = null;
            refreshPartWireframesRef.current = null;
            leafMaterialMapRef.current.clear();
            projectionPartsRef.current = [];
            projectionMaskStateRef.current = null;
            controls.removeEventListener('change', onCameraChange);
            window.removeEventListener('resize', onResize);
            renderer.domElement.removeEventListener('pointerdown', onPointerDown);
            renderer.domElement.removeEventListener('pointerup', onPointerUp);
            renderer.domElement.removeEventListener('contextmenu', onContextMenu);
            controls.dispose();
            renderer.dispose();
            mount.removeChild(renderer.domElement);
        };
    }, []);

    return <div ref={mountRef} className="viewport" />;
}

export default forwardRef(ModelViewport);

