# ADR 0001: Switch Per-Part Rasterization to a Render Pass

## Status

Accepted

## Context

The original per-part rasterization stage used a compute shader that:

- iterated over every pixel in each part bounding box
- tested that pixel against every triangle of the part
- wrote a binary occupancy atlas and a raw depth atlas
- ran a second compute pass to complete the depth field

Profiling showed that the dominant cost was the GPU execution plus readback wait, not buffer or bind-group creation. The heaviest part of the GPU work came from the software-style raster loop inside the compute shader.

## Decision

Keep `meshProjection` unchanged for now.

Replace the raw per-part raster stage with WebGPU render passes:

- vertex input still comes from the existing `meshProjection` cache
- CPU still packs each part into an atlas region
- one render pipeline accumulates projected part triangles into a coverage-count atlas
- one render pipeline writes the nearest raw depth into a depth atlas
- the completion compute pass remains in place and still produces the completed depth atlas

The raw-depth render pass uses a depth attachment only for self-overlap inside a single part. It does not perform cross-part visibility resolution.

## Consequences

### Positive

- removes the per-pixel, per-triangle compute raster loop
- moves triangle coverage generation onto the fixed-function rasterizer path
- keeps the downstream shaping and composition pipeline intact
- limits the scope of change to one stage

### Negative

- part preparation and atlas packing are still CPU-side
- coverage-count readback is still required because contour extraction is still CPU-side

## Follow-up

- optimize `prepareRequests`
- move contour extraction to WASM or GPU-friendly processing later

## Rejected Follow-up: GPU Edge Buffer Readback

We tried replacing the full coverage atlas readback with a GPU-generated boundary-edge buffer:

- a compute pass read the coverage-count atlas
- each edge pixel segment was appended into a storage buffer with `atomicAdd`
- CPU read back the edge records and rebuilt contour loops from unordered edge segments

This was rejected for now.

Reasons:

- GPU edge extraction itself was cheap, roughly sub-millisecond to low single-digit milliseconds.
- End-to-end readback time stayed close to the full mask-atlas readback because `mapAsync` synchronization dominated the cost.
- A two-step readback (`edgeCount` first, records second) added an extra synchronization point and was slower.
- A fixed-size one-step edge readback avoided the second sync point, but still required an upper bound and overflow handling.
- The unordered edge records made CPU contour tracing slower than the previous mask-based path.
- The added buffer sizing and overflow logic made the pipeline more complex without a clear frame-time win.

Conclusion:

- Do not use GPU edge-buffer readback as the primary optimization path.
- Keep the render-pass rasterization decision.
- Future contour optimization should focus on reducing CPU blocking work, for example with WASM or Worker execution, or on a larger GPU-side redesign that avoids CPU contour reconstruction.
