# ADR 0003: Keep Projected Vertices on GPU and Read Back Only Part Bounds

## Status

Experimental

## Context

The previous mesh projection stage read back projected data for every vertex:

- `screenX`
- `screenY`
- `depth`

That readback was expensive and was not needed for the current shared-chain constraint path, because ADR 0002 moved shared-chain constraint hit detection to a GPU-rendered binary mask atlas.

The raster stage still needs atlas regions. Atlas packing is CPU-side, so CPU needs per-part bounds, but it does not need every projected vertex.

## Decision

Keep mesh projection as a GPU compute stage, but keep projected vertices in a GPU storage buffer.

Add a GPU part-bounds reduction stage:

- input: projected vertex buffer and per-part vertex index lists
- output per part:
  - `minX`
  - `minY`
  - `maxX`
  - `maxY`
  - `nearestDepth`

CPU reads back only the per-part bounds buffer, then performs atlas packing.

The raster stage now uses:

- GPU projected vertex buffer
- per-part triangle vertex index buffers
- CPU-packed atlas regions

The triangle raster vertex shader reads projected vertices by vertex index and maps them into the assigned atlas region.

The shared-chain mask render pass also reads projected vertices by vertex index and renders binary line masks into the part-wise atlas.

## Consequences

### Positive

- removes full projected-vertex readback from the raster path
- CPU readback size becomes proportional to part count, not vertex count
- raster triangle projection data stays GPU-side
- shared-chain mask generation no longer needs CPU projected shared-chain polylines
- preserves CPU atlas packing for now

### Negative

- CPU still builds per-part vertex index buffers and shared-chain line index buffers
- CPU atlas packing still requires a synchronization point for part bounds
- part bounds reduction is currently simple and uses one workgroup per part
- oriented bounds are approximated from the axis-aligned projected part bounds

## Follow-up

- measure `mesh-projection` readback after switching to part-bounds-only readback
- measure raster buffer creation cost after switching from projected triangle data to index buffers
- cache static per-part triangle index buffers
- cache static per-part bounds vertex index buffers
- consider GPU-side atlas packing only if CPU packing becomes the dominant cost
