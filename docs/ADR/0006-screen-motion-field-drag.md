# ADR 0006: Screen-space motion field for part drag

## Status

Accepted

## Context

The 2D render needs a screen-space drag effect based on mesh motion. The input data already exists in the mesh projection stage as projected vertex coordinates. The useful velocity is:

```text
velocity = currentProjected.xy - previousProjected.xy
```

The drag direction used for shape deformation is the opposite vector:

```text
drag = -velocity
```

The deformation should happen after contour simplification. Constraint-driven segments should not be dragged for now.

## Decision

Add a per-vertex velocity output to mesh projection and rasterize it into a per-part motion atlas.

Pipeline additions:

1. Mesh projection keeps the previous projected coordinates per mesh.
2. Mesh projection outputs a GPU velocity buffer together with the projected vertex buffer.
3. Part rasterization adds a motion render target to the raw depth pass.
4. The raw depth pass writes the frontmost pixel's interpolated velocity, using the same depth test as raw depth.
5. The completion pass fills missing motion samples using the same valid-mask search strategy as depth completion.
6. The completed motion atlas is read back with the mask atlases.
7. Part shaping samples the completed motion atlas after simplification and applies opposite-direction drag.

The current CPU mesh projection path still computes current projected coordinates on the CPU, but the velocity difference is computed by a GPU compute pass from current and previous projected buffers.

## Drag Rule

For each simplified loop point:

```text
v = sampled screen velocity
drag = -v
vn = normalize(drag)
sn = normalize(point - loopBBoxCenter)
dotValue = dot(vn, sn)
```

If `dotValue` is below the threshold, no drag is applied. Otherwise:

```text
factor = (dotValue - threshold) / (1 - threshold)
point += normalize(drag) * min(maxDragPixels, length(drag) * strength * factor)
```

Points that touch the shared-chain constraint mask are not dragged.

## Consequences

Benefits:

- Motion follows actual screen-space mesh movement.
- Dropped frames naturally produce larger velocity, which is intended for this effect.
- Frontmost motion is selected consistently with raw depth.
- Shape deformation happens after simplification, so it does not affect contour extraction cost.

Costs:

- Adds one motion render target and one completed motion texture.
- Adds motion atlas readback bandwidth.
- The current CPU projection path still uploads current projected data each processed frame.
- The previous projected buffer is persistent GPU state owned by the mesh projection stage.

## Code

| Processing | Files |
| --- | --- |
| Velocity buffer output | [src/lib/2DRenderStages/meshProjection/cpuProjector.ts](../../src/lib/2DRenderStages/meshProjection/cpuProjector.ts), [src/lib/2DRenderStages/meshProjection/projector.ts](../../src/lib/2DRenderStages/meshProjection/projector.ts) |
| Motion raster and completion | [src/lib/2DRenderStages/partRasterization/rasterizer.ts](../../src/lib/2DRenderStages/partRasterization/rasterizer.ts) |
| Motion drag deformation | [src/lib/2DRenderStages/partShaping/motionDrag.ts](../../src/lib/2DRenderStages/partShaping/motionDrag.ts), [src/lib/2DRenderStages/partShaping/partAssembler.ts](../../src/lib/2DRenderStages/partShaping/partAssembler.ts) |
| Runtime settings | [src/lib/2DRenderShared/types.ts](../../src/lib/2DRenderShared/types.ts), [src/components/PartPanel.tsx](../../src/components/PartPanel.tsx) |
