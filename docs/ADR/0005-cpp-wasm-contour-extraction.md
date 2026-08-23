# ADR 0005: C++ WASM contour extraction

## Status

Accepted

## Context

The part shaping stage extracts contour loops from each rasterized part mask. The current TypeScript implementation scans the mask, creates boundary edges, then connects edges into loops.

The expensive part is not only the pixel scan. The TypeScript version allocates many small objects and uses string keys in `Map`/`Set`, for example `"x,y"` and `"start>end"`. This creates avoidable allocation and hashing overhead during every processed frame.

Only contour extraction is moved to WASM in this step. Constraint-aware simplification, shape assembly, rasterization, and composition remain unchanged.

## Decision

Add a C++ implementation of contour extraction and load it as an optional WASM fast path.

The WASM contour extractor:

- Takes `occupied`, `width`, `height`, `offsetX`, and `offsetY`.
- Encodes points as integer ids instead of string keys.
- Builds boundary edges and loop adjacency in C++.
- Writes results into flat buffers:
  - `loopOffsets: Uint32Array`
  - `points: Int32Array` in `[x0, y0, x1, y1, ...]` format
- Lets TypeScript convert the flat result back to the existing `Point2D[][]` shape.

The TypeScript implementation remains as fallback. If the WASM script or module is unavailable, the app continues to run with the existing behavior.

## Consequences

Benefits:

- Keeps the public contour extraction API unchanged.
- Avoids large TypeScript object/string allocation during contour extraction after WASM is loaded.
- Limits risk by not touching rasterization, depth handling, or simplification.

Costs:

- Requires Emscripten to build the `.js/.wasm` artifacts.
- The first frames may still use the TypeScript fallback while the WASM module loads.
- The TypeScript wrapper still converts flat WASM buffers back to `Point2D[][]`, so this does not remove all JS allocation.

Expected effect:

- Good improvement when `CPU: extract contour loops` is a significant part of the frame.
- Limited improvement if the dominant cost is GPU mask readback or constraint-aware simplification.
- Larger future improvement is possible if simplification also consumes flat WASM buffers directly.

## Build

Build the WASM artifact with:

```powershell
.\scripts\build-contour-wasm.ps1
```

The script outputs:

- `public/wasm/contour-extraction.js`
- `public/wasm/contour-extraction.wasm`

These files are loaded at runtime from `/wasm/`.

## Code

| Processing | Files |
| --- | --- |
| C++ contour extraction | [src/lib/2DRenderStages/partShaping/wasm/contour_extraction.cpp](../../src/lib/2DRenderStages/partShaping/wasm/contour_extraction.cpp) |
| WASM loader and flat-buffer conversion | [src/lib/2DRenderStages/partShaping/wasmContourExtraction.ts](../../src/lib/2DRenderStages/partShaping/wasmContourExtraction.ts) |
| TypeScript fallback and public API | [src/lib/2DRenderStages/partShaping/contourExtraction.ts](../../src/lib/2DRenderStages/partShaping/contourExtraction.ts) |
| Build script | [scripts/build-contour-wasm.ps1](../../scripts/build-contour-wasm.ps1) |
