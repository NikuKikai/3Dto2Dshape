# ADR 0002: Render Shared-Chain Constraint Masks in the Raster Stage

## Status

Experimental

## Context

Part shaping needs a constraint mask to know which contour points are close to mesh-level shared chains between parts.

The previous path was:

- GPU projects mesh vertices
- CPU reads back `screenX`, `screenY`, and `depth`
- CPU indexes `ProjectionSharedChain.vertexIndices`
- CPU rasterizes shared-chain polylines into a per-part `constraintMask`
- CPU uses that mask to mark contour anchors during simplification

This makes shared-chain constraint generation part of the CPU shaping cost.

## Decision

Add an experimental binary shared-chain mask atlas in the part rasterization stage.

The current implementation keeps the existing CPU-readable `projectionCache`, then:

- CPU still packs each part into the raster atlas
- CPU builds shared-chain line vertex buffers from `ProjectionSharedChain.vertexIndices`
- GPU renders those line segments into a binary `r8unorm` shared-chain mask atlas
- CPU reads back the shared-chain mask atlas with the coverage atlas
- part shaping uses `rasterData.sharedChainMask` directly as the constraint mask

For this experiment:

- no `chainId` is written
- no part-pair id is written
- any hit in the binary mask is treated as a shared-chain constraint hit
- CPU-side chain matching is bypassed by passing an empty chain list

## Consequences

### Positive

- moves shared-chain mask rasterization from CPU loops to a GPU render pass
- gives part shaping a direct binary constraint mask
- keeps the rest of contour extraction and simplification intact
- provides timing data for a GPU-generated constraint mask path

### Negative

- this does not yet fully merge mesh projection and rasterization
- CPU still reads back projected vertices for current raster preparation and other shaping logic
- CPU still builds shared-chain line vertex buffers
- the binary mask cannot identify which chain was hit
- overlapping shared chains are not distinguishable
- one-pixel WebGPU line rendering may not match the previous thicker CPU mask exactly
- the shared-chain mask atlas adds another readback payload

## Follow-up

- measure the shared-chain mask render pass and readback cost
- compare `Step 5.1 CPU: project shared boundary chains` before and after
- decide whether binary-only constraint hits are sufficient
- if chain identity is needed, consider a separate `chainId` mask with explicit overlap policy
- if this path is useful, move shared-chain segment construction farther onto GPU or merge it with a future mesh/raster render pipeline
