# 2DRender Pipeline

```mermaid
flowchart TD
    A["CPU: Frame Scheduling"]
    A -->|"scene, camera, root, parts, maskState, settings, frameId"| B

    subgraph MESH["Mesh Projection"]
        B{"Device"}
        B -->|"cpu"| C
        B -->|"gpu"| D

        subgraph MESH_CPU["CPU"]
            C["Mesh Projection"]
            F["Part Bounds"]
            F2(" ")
            C --> F2
            C -->|"vertex screenX/Y, depth"| F
        end
        subgraph MESH_GPU["GPU"]
            D["Mesh Projection"]
            E["Part Bounds"]
            E2(" ")
            D --> E2
            D -->|"projected\n vertex buffers"| E
        end

        E2 --> S
        F2 --> S
        E --> T
        F --> T

        S("projected\n vertex buffers")
        AE["GPU: Motion Compute"]
        T("per-part bounds,\n nearestDepth,\n seed")
        T2(" ")
        S --> AE
        T --> T2
    end

    AE -->|"velocity / acceleration\n buffers"| AG
    S --> AD
    T2 --> G

    subgraph RASTER["GPU: Part Rasterization"]
        G["CPU: Atlas Packing"]
        G -->|"part atlas regions,\n seed(for completion)"| AD

        AD(" ")
        AD --> J
        AD --> H
        AD --> I
        AD --> AG
        J["Depth Raster"]
        H["Coverage Count\n Raster"]
        I["Shared-Chain\n Mask Raster"]
        AG["Motion Raster"]
        J -->|"raw per-part\n depth atlas"| K
        AG -->|"raw per-part\n motion atlas"| AH
        H -->|"coverage count atlas"| H2

        K["Depth Completion"]
        AH["Motion Completion"]
        H2(" ")
    end

    I -->|"shared-chain\n mask atlas"| M
    H2 --> L
    K -->|"per-part\n depth atlas"| AL
    AH -->|"per-part\n motion atlas"| AK

    subgraph PART["CPU: Part Shaping"]
        L["Contour Extraction"]
        L -->|"contour loops"| M
        M["Constraint-Aware Simplify"]
        M -->|"simplified constrained loops"| AK
        AK["Motion Drag"]
        AK --> N
        N["Shape Assembly"]
        N -->|"ProjectedPartShape[]"| O
        O["Part Filtering"]
    end

    O --> IC

    subgraph COMPOSE["GPU: Composition"]
        IC(" ")
        AL["Fallback\n Depth Search"]
        IC -->|"ProjectedPartShape[]"| P
        AL -->|"depth samples"| P
        P["Fill And Contour Composition"]
    end
    P -->|"final 2D render"| Q
    Q["HTMLCanvas"]


    classDef data fill:#888,stroke:transparent,color:#222,padding:0px;
    classDef invisible fill:transparent,stroke:transparent,color:transparent,padding:0px,stroke-width:0px;
    class R,S,T,U,V,W,X,Y,Z,AA,AB,AC,AF,AI,AJ,AM,V2,V3,AD data;
    class F2,E2,T2,H2,IC invisible;
```

| Processing | Main files |
| --- | --- |
| `CPU: Frame Scheduling` | [ProjectionOverlay.tsx](src/components/ProjectionOverlay.tsx), [overlayPipeline.ts](src/lib/2DRenderPipeline/overlayPipeline.ts) |
| `Mesh Projection Mode` | [overlayPipeline.ts](src/lib/2DRenderPipeline/overlayPipeline.ts), [App.tsx](src/App.tsx), [PartPanel.tsx](src/components/PartPanel.tsx) |
| `CPU: Mesh Projection` | [2DRenderStages/meshProjection/cpuProjector.ts](src/lib/2DRenderStages/meshProjection/cpuProjector.ts) |
| `CPU: Part Bounds Reduction` | [2DRenderStages/meshProjection/cpuProjector.ts](src/lib/2DRenderStages/meshProjection/cpuProjector.ts) |
| `GPU: Mesh Projection` | [2DRenderStages/meshProjection/projector.ts](src/lib/2DRenderStages/meshProjection/projector.ts) |
| `GPU: Part Bounds Reduction` | [2DRenderStages/meshProjection/projector.ts](src/lib/2DRenderStages/meshProjection/projector.ts) |
| `GPU: Velocity Compute` | [2DRenderStages/meshProjection/index.ts](src/lib/2DRenderStages/meshProjection/index.ts) |
| `CPU: Atlas Request Packing` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Coverage Count Raster` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Shared-Chain Mask Raster` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Raw Depth Raster` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Motion Raster` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Depth Completion` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `GPU: Motion Completion` | [2DRenderStages/partRasterization/](src/lib/2DRenderStages/partRasterization/) |
| `CPU: Contour Extraction` | [2DRenderStages/partShaping/contourExtraction.ts](src/lib/2DRenderStages/partShaping/contourExtraction.ts) |
| `CPU: Constraint-Aware Simplification` | [2DRenderStages/partShaping/partAssembler.ts](src/lib/2DRenderStages/partShaping/partAssembler.ts) |
| `CPU: Motion Drag` | [2DRenderStages/partShaping/motionDrag.ts](src/lib/2DRenderStages/partShaping/motionDrag.ts) |
| `CPU: Shape Assembly` | [2DRenderStages/partShaping/partAssembler.ts](src/lib/2DRenderStages/partShaping/partAssembler.ts) |
| `CPU: Part Filtering` | [2DRenderStages/partFiltering/](src/lib/2DRenderStages/partFiltering/) |
| `GPU: Depth Fallback Search` | [2DRenderStages/composition/](src/lib/2DRenderStages/composition/) |
| `GPU: Fill And Contour Composition` | [2DRenderStages/composition/](src/lib/2DRenderStages/composition/) |
| `Shared Data And Helpers` | [2DRenderShared/](src/lib/2DRenderShared/) |
