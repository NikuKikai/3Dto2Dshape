# 2DRender Pipeline

```mermaid
flowchart TD
    A["CPU: Frame Scheduling"]
    G["CPU: Atlas Request Packing"]
    P["GPU: Composition"]
    Q["Right Canvas"]
    U("part atlas regions and raster uniforms")
    AC("filtered ProjectedPartShape[]")

    subgraph MESH["Mesh Projection"]
        B{"Mesh Projection Mode"}
        C["CPU: Mesh Projection"]
        D["GPU: Mesh Projection"]
        E["CPU: Part Bounds Reduction"]
        F["GPU: Part Bounds Reduction"]
        R("screenX / screenY / depth per mesh vertex")
        S("projected vertex buffers")
        T("per-part screen bounds and nearestDepth")
    end

    subgraph RASTER["GPU: Part Rasterization"]
        AD(" ")
        H["Coverage Count Raster"]
        I["Shared-Chain Mask Raster"]
        J["Raw Depth Raster"]
        K["Depth Completion"]
        V("coverage count atlas")
        W("shared-chain constraint mask atlas")
        X("raw per-part depth atlas")
        Y("completed per-part depth atlas")
        AD --> H
        AD --> I
        AD --> J
        H --> V
        I --> W
        J --> X
        X --> K
        K --> Y
    end

    subgraph PART["Part Shaping"]
        L["CPU: Contour Extraction"]
        M["CPU: Constraint-Aware Simplification"]
        N["CPU: Shape Assembly"]
        O["CPU: Part Filtering"]
        Z("contour loops")
        AA("simplified constrained loops")
        AB("ProjectedPartShape[]")
    end

    A -->|"scene, camera, root, parts, maskState, settings, frameId"| B
    B -->|"meshProjectionMode = cpu"| C
    B -->|"meshProjectionMode = gpu"| D
    C --> R
    C --> S
    D --> S
    R --> E
    S --> F
    E --> T
    F --> T
    T --> G
    G --> U
    S --> AD
    U --> AD
    V --> L
    W --> M
    Y --> P
    L --> Z
    Z --> M
    M --> AA
    AA --> N
    N --> AB
    AB --> O
    O --> AC
    AC --> P
    P -->|"final 2D render"| Q

    classDef data fill:#888,stroke:transparent,color:#222,padding:0px;
    class R,S,T,U,V,W,X,Y,Z,AA,AB,AC,AD data;
```

| Processing | Main files |
| --- | --- |
| `CPU: Frame Scheduling` | [ProjectionOverlay.tsx](src/components/ProjectionOverlay.tsx), [overlayPipeline.ts](src/lib/2DRenderPipeline/overlayPipeline.ts) |
| `Mesh Projection Mode` | [overlayPipeline.ts](src/lib/2DRenderPipeline/overlayPipeline.ts), [App.tsx](src/App.tsx), [PartPanel.tsx](src/components/PartPanel.tsx) |
| `CPU: Mesh Projection` | [2DRenderStages/meshProjection/cpuProjector.ts](src/lib/2DRenderStages/meshProjection/cpuProjector.ts) |
| `CPU: Part Bounds Reduction` | [2DRenderStages/meshProjection/cpuProjector.ts](src/lib/2DRenderStages/meshProjection/cpuProjector.ts) |
| `GPU: Mesh Projection` | [2DRenderStages/meshProjection/projector.ts](src/lib/2DRenderStages/meshProjection/projector.ts) |
| `GPU: Part Bounds Reduction` | [2DRenderStages/meshProjection/projector.ts](src/lib/2DRenderStages/meshProjection/projector.ts) |
| `CPU: Atlas Request Packing` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Coverage Count Raster` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Shared-Chain Mask Raster` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Raw Depth Raster` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Depth Completion` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `CPU: Contour Extraction` | [2DRenderStages/partShaping/contourExtraction.ts](src/lib/2DRenderStages/partShaping/contourExtraction.ts) |
| `CPU: Constraint-Aware Simplification` | [2DRenderStages/partShaping/partAssembler.ts](src/lib/2DRenderStages/partShaping/partAssembler.ts) |
| `CPU: Shape Assembly` | [2DRenderStages/partShaping/partAssembler.ts](src/lib/2DRenderStages/partShaping/partAssembler.ts) |
| `CPU: Part Filtering` | [2DRenderStages/partFiltering/](src/lib/2DRenderStages/partFiltering/) |
| `GPU: Composition` | [2DRenderStages/composition/](src/lib/2DRenderStages/composition/) |
| `Shared Data And Helpers` | [2DRenderShared/](src/lib/2DRenderShared/) |
