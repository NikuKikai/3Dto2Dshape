# Part Completion by Projected Convex Seed Line Search

## Purpose

The 2D render pipeline requires a depth and motion value for every pixel in a part's raster bounding box. Raw rasterization only produces values on pixels covered by the original projected triangles. After later 2D shaping, a generated polygon can query pixels outside the raw covered region, so the raw fields must be completed over the whole part-local atlas region.

## Seed Construction

For each projected part, the mesh projection stage computes a seed from the same projected vertices used for rasterization:

```text
S = average(project(Vi))
```

where `Vi` are the triangle vertex references of the part. The seed is a convex combination of projected vertices, therefore it lies in the 2D convex hull of the projected part vertices. This computation is linear in the number of referenced vertices:

```text
O(n)
```

The seed is stored with the part projection bounds and passed to the raster completion stage.

## Completion Search

For a target pixel `Q` in the part-local raster bounding box:

1. If `Q` already has a raw valid value, copy it.
2. Otherwise compute the line direction from `Q` to the projected seed `S`.
3. Search along the ray `Q -> S` until the bbox boundary.
4. If no valid value is found, search along the opposite ray.
5. Copy the first valid raw value found.

The bbox is the search domain boundary. No oriented bounding box is used.

## Geometric Rationale

Let `R` be a single connected projected region and let `S` be inside the convex hull of `R`. Any infinite line through `S` intersects the convex hull. If a target point `Q` uses the line determined by `Q` and `S`, bidirectional traversal of this line is a stronger search strategy than a single finite segment or a one-sided center ray.

The method does not require reconstructing the 2D silhouette topology during completion. It uses the projected seed as a deterministic line selector and relies on raw raster validity as the acceptance predicate. This keeps the operation local to the part atlas and avoids global distance transforms or contour triangulation.

## Notes

- Depth validity is determined by the coverage mask.
- Motion validity is stored explicitly in the third channel of the motion atlas.
- The method is designed for part-local completion, not inter-part visibility resolution.
