# ADR 0004: Use CPU mesh projection for current-frame part bounds

## Status

Accepted

## Context

The 2D render pipeline needs a local raster tile for each part. That means the current frame must know each part's screen-space bounds before part rasterization can allocate the atlas layout.

The previous GPU mesh projection path projected vertices and reduced part bounds on the GPU, then read the bounds back to the CPU. GPU timestamp measurements showed the actual bounds reduction was small, but the CPU/GPU synchronization and `mapAsync` readback introduced a large frame wait.

Recent measurements:

```text
GPU projection + GPU bounds readback:
Step 1.6 CPU/GPU: submit and wait for part bounds  ~14-38 ms
Step 1.7 CPU/GPU: map part bounds readback         ~13-24 ms

CPU projection + CPU bounds:
Step 1.2 CPU: project skinned mesh vertices        ~2.74 ms
Step 1.3 CPU: reduce part bounds                   ~1.76 ms
Total: mesh projection                             ~7.93 ms
```

Fixed or overly conservative tiles are not acceptable because the camera can zoom, and large dynamic motion can otherwise cause clipping or oversized atlas regions.

## Decision

Add a separate CPU mesh projection implementation and use it as the default mesh projection mode.

The CPU path:

- Computes current-frame skinned vertex screen positions on the CPU.
- Produces the same projected vertex data shape as the old CPU-era pipeline: `screenX`, `screenY`, and `depth`.
- Reduces per-part screen bounds on the CPU in the same frame.
- Uploads the packed projected vertices to a GPU storage buffer so the existing WebGPU rasterization stage can still run.
- Avoids the GPU bounds pass and bounds readback synchronization point.

The GPU mesh projection path remains available behind a GUI switch for comparison and future experiments.

## Consequences

Benefits:

- Removes the current-frame GPU bounds readback wait.
- Keeps atlas packing accurate for dynamic motion and camera zoom.
- Keeps the existing GPU rasterization pipeline mostly unchanged.
- Provides direct perf comparison between CPU and GPU projection modes.

Costs:

- CPU cost grows linearly with vertex count.
- CPU skinning/projection may become worse for very large models.
- Projected vertex data is uploaded to GPU each frame for rasterization.

## Current Pipeline Impact

```mermaid
flowchart TD
    A["CPU: collect animated mesh state"] --> B["CPU: project vertices to screenX/screenY/depth"]
    B --> C["CPU: reduce per-part bounds"]
    B --> D["CPU/GPU: upload projected vertices as storage buffer"]
    C --> E["CPU: pack part raster atlas"]
    D --> F["GPU: rasterize part masks, shared-chain mask, raw depth"]
    E --> F
    F --> G["GPU: complete per-part depth atlas"]
    F --> H["CPU/GPU: read mask atlases for contour extraction"]
    H --> I["CPU: extract and simplify part contours"]
    G --> J["GPU: compose final 2D render"]
    I --> J
```

## Code

| Processing | Files |
| --- | --- |
| CPU mesh projection | [src/lib/2DRenderStages/meshProjection/cpuProjector.ts](../../src/lib/2DRenderStages/meshProjection/cpuProjector.ts) |
| GPU mesh projection fallback/comparison | [src/lib/2DRenderStages/meshProjection/projector.ts](../../src/lib/2DRenderStages/meshProjection/projector.ts) |
| Projection mode selection | [src/lib/2DRenderPipeline/overlayPipeline.ts](../../src/lib/2DRenderPipeline/overlayPipeline.ts), [src/App.tsx](../../src/App.tsx) |
| GUI toggle | [src/components/PartPanel.tsx](../../src/components/PartPanel.tsx) |
