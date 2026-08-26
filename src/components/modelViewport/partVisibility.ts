import * as THREE from 'three';
import type { PartNode } from '../../lib/preprocess';
import { collectLeafIds, type PartSelectionMode } from './partWireframe';

export type MaterialVisibilityState = {
    visible: boolean;
};

export const applyPartVisibility = ({
    parts,
    selectedPartId,
    partSelectionMode,
    leafMaterialMap,
    materialStateMap,
}: {
    parts: PartNode[];
    selectedPartId: string | null;
    partSelectionMode: PartSelectionMode;
    leafMaterialMap: Map<string, THREE.Material>;
    materialStateMap: WeakMap<THREE.Material, MaterialVisibilityState>;
}) => {
    const selectedLeafIds = collectLeafIds(parts, selectedPartId);

    leafMaterialMap.forEach((material, leafId) => {
        const baseState = materialStateMap.get(material);
        if (!baseState) {
            return;
        }

        if (selectedPartId === null || partSelectionMode === 'wireframe') {
            material.visible = baseState.visible;
        } else {
            material.visible = selectedLeafIds?.has(leafId) ?? false;
        }
        material.needsUpdate = true;
    });

    return selectedPartId === null ? null : selectedLeafIds;
};

