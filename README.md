# 2DRender Pipeline

```mermaid
flowchart TD
    A["CPU: Frame Scheduling"]
    B["GPU: Mesh Projection"]
    C["CPU: Projection Readback"]
    D["CPU: Shared-Chain Constraint Build"]
    E["GPU: Part Rasterization"]
    F["CPU: Contour And Part Shaping"]
    G["CPU: Part Filtering"]
    H["GPU: Composition"]
    I["Right Canvas"]

    A -->|"scene, camera, root, parts, maskState, settings, frameId"| B
    B -->|"projected vertex buffers: screenX, screenY, depth"| C
    C -->|"mesh projection cache"| D
    C -->|"mesh screen coords + depth"| E
    D -->|"projected shared-chain masks and simplified shared polylines"| F
    E -->|"part masks"| F
    E -->|"depthAtlas"| H
    F -->|"ProjectedPartShape[]"| G
    G -->|"filtered ProjectedPartShape[]"| H
    H -->|"final 2D render"| I
```

| Processing | Main files |
| --- | --- |
| `CPU: Frame Scheduling` | [ProjectionOverlay.tsx](src/components/ProjectionOverlay.tsx), [overlayPipeline.ts](src/lib/2DRenderPipeline/overlayPipeline.ts) |
| `GPU: Mesh Projection` | [2DRenderStages/meshProjection/](src/lib/2DRenderStages/meshProjection/) |
| `CPU: Projection Readback` | [2DRenderStages/meshProjection/](src/lib/2DRenderStages/meshProjection/) |
| `CPU: Shared-Chain Constraint Build` | [2DRenderStages/partShaping/sharedChains.ts](src/lib/2DRenderStages/partShaping/sharedChains.ts), [modelParts.ts](src/lib/modelParts.ts) |
| `GPU: Part Rasterization` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `CPU: Contour And Part Shaping` | [2DRenderStages/partShaping/](src/lib/2DRenderStages/partShaping/) |
| `CPU: Part Filtering` | [2DRenderStages/partFiltering/](src/lib/2DRenderStages/partFiltering/) |
| `GPU: Composition` | [2DRenderStages/composition/](src/lib/2DRenderStages/composition/) |
| `Shared Data And Helpers` | [2DRenderShared/](src/lib/2DRenderShared/) |
