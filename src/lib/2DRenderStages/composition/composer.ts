import type { GpuDepthAtlasState } from '../partRasterization/rasterizer';
import type { ProjectedPartShape, ProjectionOverlaySettings } from '../../2DRenderShared/types';
import { recordPerfSample } from '../../perfLogger';
import { getSharedWebGpuContext } from '../../webgpuShared';

type GPUCanvasContextLike = any;
type GPUDeviceLike = any;
type GPURenderPipelineLike = any;
type GPUBufferLike = any;
type GPUTextureLike = any;
type GPUBindGroupLike = any;

type ShapeBounds = {
    offsetX: number;
    offsetY: number;
    width: number;
    height: number;
};

type PreparedShape = {
    color: [number, number, number, number];
    bounds: ShapeBounds;
    rasterBounds: {
        offsetX: number;
        offsetY: number;
        width: number;
        height: number;
    };
    atlasRegion: {
        atlasX: number;
        atlasY: number;
        atlasWidth: number;
        atlasHeight: number;
    };
    orientedBounds: ProjectedPartShape['orientedBounds'];
    loopRanges: Uint32Array;
    loopPoints: Float32Array;
    sharedLineVertices: Float32Array;
    sharedChainColor: [number, number, number, number];
};

type ShapeGpuResource = {
    fillUniformBuffer: GPUBufferLike;
    fillBindGroup: GPUBindGroupLike;
    vertexBuffer: GPUBufferLike;
    vertexCount: number;
    sharedLineVertexBuffer: GPUBufferLike | null;
    sharedLineVertexCount: number;
    loopRangesBuffer: GPUBufferLike;
    loopPointsBuffer: GPUBufferLike;
};

const GPUBufferUsageUniform = 0x0040;
const GPUBufferUsageVertex = 0x0020;
const GPUBufferUsageCopyDst = 0x0008;
const GPUBufferUsageStorage = 0x0080;
const EDGE_COLOR: [number, number, number, number] = [16 / 255, 16 / 255, 16 / 255, 1];

const hexToRgba = (hex: string, alpha: number): [number, number, number, number] => {
    const normalized = hex.startsWith('#') ? hex.slice(1) : hex;
    return [
        Number.parseInt(normalized.slice(0, 2), 16) / 255,
        Number.parseInt(normalized.slice(2, 4), 16) / 255,
        Number.parseInt(normalized.slice(4, 6), 16) / 255,
        alpha,
    ];
};

const getShapeBounds = (
    shape: ProjectedPartShape,
    viewportWidth: number,
    viewportHeight: number,
    settings: ProjectionOverlaySettings,
): ShapeBounds | null => {
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;

    shape.loops.forEach((loop) => {
        loop.forEach((point) => {
            minX = Math.min(minX, point.x);
            minY = Math.min(minY, point.y);
            maxX = Math.max(maxX, point.x);
            maxY = Math.max(maxY, point.y);
        });
    });

    if (!Number.isFinite(minX) || !Number.isFinite(minY) || !Number.isFinite(maxX) || !Number.isFinite(maxY)) {
        return null;
    }

    const padding = Math.max(2, Math.ceil(settings.strokeWidth + 2));
    const offsetX = Math.max(0, Math.floor(minX) - padding);
    const offsetY = Math.max(0, Math.floor(minY) - padding);
    const endX = Math.min(viewportWidth, Math.ceil(maxX) + padding);
    const endY = Math.min(viewportHeight, Math.ceil(maxY) + padding);
    const width = endX - offsetX;
    const height = endY - offsetY;
    if (width <= 0 || height <= 0) {
        return null;
    }

    return { offsetX, offsetY, width, height };
};

const flattenLoops = (shape: ProjectedPartShape) => {
    const loopRanges = new Uint32Array(shape.loops.length * 4);
    const loopPoints = new Float32Array(
        shape.loops.reduce((total, loop) => total + loop.length * 2, 0),
    );
    let pointOffset = 0;

    shape.loops.forEach((loop, loopIndex) => {
        loopRanges[loopIndex * 4] = pointOffset / 2;
        loopRanges[loopIndex * 4 + 1] = loop.length;
        loopRanges[loopIndex * 4 + 2] = 0;
        loopRanges[loopIndex * 4 + 3] = 0;
        loop.forEach((point) => {
            loopPoints[pointOffset] = point.x;
            loopPoints[pointOffset + 1] = point.y;
            pointOffset += 2;
        });
    });

    return {
        loopRanges,
        loopPoints,
    };
};

const addThickSegment = (
    vertices: number[],
    start: { x: number; y: number },
    end: { x: number; y: number },
    width: number,
) => {
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const length = Math.hypot(dx, dy);
    if (length <= 0.001) {
        return;
    }

    const nx = (-dy / length) * width * 0.5;
    const ny = (dx / length) * width * 0.5;
    const ax = start.x + nx;
    const ay = start.y + ny;
    const bx = start.x - nx;
    const by = start.y - ny;
    const cx = end.x + nx;
    const cy = end.y + ny;
    const dx2 = end.x - nx;
    const dy2 = end.y - ny;

    vertices.push(ax, ay, bx, by, cx, cy, cx, cy, bx, by, dx2, dy2);
};

const buildSharedLineVertices = (shape: ProjectedPartShape, width: number) => {
    const vertices: number[] = [];
    shape.loops.forEach((loop, loopIndex) => {
        const ranges = shape.loopSharedRanges[loopIndex] ?? [];
        for (let rangeIndex = 0; rangeIndex < ranges.length - 1; rangeIndex += 2) {
            const startIndex = ranges[rangeIndex];
            const endIndex = ranges[rangeIndex + 1];
            if (loop.length < 2 || startIndex === endIndex) {
                continue;
            }
            if (startIndex < 0 || endIndex < 0 || startIndex >= loop.length || endIndex >= loop.length) {
                continue;
            }

            if (startIndex <= endIndex) {
                for (let index = startIndex; index < endIndex; index += 1) {
                    addThickSegment(vertices, loop[index], loop[index + 1], width);
                }
                continue;
            }

            for (let index = startIndex; index < loop.length - 1; index += 1) {
                addThickSegment(vertices, loop[index], loop[index + 1], width);
            }
            addThickSegment(vertices, loop[loop.length - 1], loop[0], width);
            for (let index = 0; index < endIndex; index += 1) {
                addThickSegment(vertices, loop[index], loop[index + 1], width);
            }
        }
    });

    return new Float32Array(vertices);
};

const buildPreparedShape = (
    shape: ProjectedPartShape,
    viewportWidth: number,
    viewportHeight: number,
    settings: ProjectionOverlaySettings,
): PreparedShape | null => {
    const bounds = getShapeBounds(shape, viewportWidth, viewportHeight, settings);
    if (!bounds) {
        return null;
    }

    const flattenedLoops = flattenLoops(shape);
    return {
        color: hexToRgba(shape.color, settings.opacity),
        bounds,
        rasterBounds: shape.rasterBounds,
        atlasRegion: shape.atlasRegion,
        orientedBounds: shape.orientedBounds,
        loopRanges: flattenedLoops.loopRanges,
        loopPoints: flattenedLoops.loopPoints,
        sharedLineVertices: buildSharedLineVertices(shape, Math.max(1.5, settings.strokeWidth * 1.5)),
        sharedChainColor: hexToRgba(shape.sharedChainColor, 1),
    };
};

export class GpuOverlayComposer {
    private devicePromise: Promise<GPUDeviceLike | null> | null = null;
    private context: GPUCanvasContextLike | null = null;
    private canvas: HTMLCanvasElement | null = null;
    private format: string | null = null;
    private fillPipeline: GPURenderPipelineLike | null = null;
    private sharedLinePipeline: GPURenderPipelineLike | null = null;
    private bindGroupLayout: any = null;
    private depthTexture: GPUTextureLike | null = null;
    private depthTextureWidth = 0;
    private depthTextureHeight = 0;
    private pendingDisposables = new Map<number, Array<{ destroy: () => void }>>();
    private latestRenderId = 0;

    async render(
        canvas: HTMLCanvasElement,
        shapes: ProjectedPartShape[],
        viewportWidth: number,
        viewportHeight: number,
        settings: ProjectionOverlaySettings,
        depthAtlas: GpuDepthAtlasState | null,
    ) {
        const totalStart = performance.now();
        if (viewportWidth <= 0 || viewportHeight <= 0) {
            return false;
        }

        const prepareStart = performance.now();
        const preparedShapes = shapes
            .map((shape) => buildPreparedShape(shape, viewportWidth, viewportHeight, settings))
            .filter((shape): shape is PreparedShape => shape !== null);
        const prepareMs = performance.now() - prepareStart;
        if (preparedShapes.length === 0 || !depthAtlas) {
            await this.clear(canvas, viewportWidth, viewportHeight);
            return false;
        }

        const device = await this.getDevice();
        if (!device) {
            return false;
        }

        const renderId = this.latestRenderId + 1;
        this.latestRenderId = renderId;

        this.configureCanvas(canvas, device, viewportWidth, viewportHeight);
        this.ensureDepthTexture(device, canvas.width, canvas.height);
        this.ensurePipelines(device);

        const resourceStart = performance.now();
        const resources = preparedShapes.map((shape) =>
            this.createShapeResource(
                device,
                shape,
                viewportWidth,
                viewportHeight,
                settings,
                depthAtlas,
            ),
        );
        const resourceMs = performance.now() - resourceStart;

        const encodeStart = performance.now();
        const currentTexture = this.context!.getCurrentTexture();
        const commandEncoder = device.createCommandEncoder();
        const renderPass = commandEncoder.beginRenderPass({
            colorAttachments: [
                {
                    view: currentTexture.createView(),
                    clearValue: { r: 0, g: 0, b: 0, a: 0 },
                    loadOp: 'clear',
                    storeOp: 'store',
                },
            ],
            depthStencilAttachment: {
                view: this.depthTexture!.createView(),
                depthClearValue: 1,
                depthLoadOp: 'clear',
                depthStoreOp: 'store',
            },
        });

        resources.forEach((resource) => {
            renderPass.setPipeline(this.fillPipeline);
            renderPass.setBindGroup(0, resource.fillBindGroup);
            renderPass.setVertexBuffer(0, resource.vertexBuffer);
            renderPass.draw(resource.vertexCount);
        });
        resources.forEach((resource) => {
            if (!resource.sharedLineVertexBuffer || resource.sharedLineVertexCount === 0) {
                return;
            }
            renderPass.setPipeline(this.sharedLinePipeline);
            renderPass.setBindGroup(0, resource.fillBindGroup);
            renderPass.setVertexBuffer(0, resource.sharedLineVertexBuffer);
            renderPass.draw(resource.sharedLineVertexCount);
        });

        renderPass.end();
        const encodeMs = performance.now() - encodeStart;

        const submitStart = performance.now();
        device.queue.submit([commandEncoder.finish()]);
        const submitMs = performance.now() - submitStart;

        const frameResources = resources.flatMap((resource) => [
            resource.fillUniformBuffer,
            resource.vertexBuffer,
            ...(resource.sharedLineVertexBuffer ? [resource.sharedLineVertexBuffer] : []),
            resource.loopRangesBuffer,
            resource.loopPointsBuffer,
        ]);
        this.pendingDisposables.set(renderId, frameResources);
        void device.queue.onSubmittedWorkDone().then(() => {
            const disposables = this.pendingDisposables.get(renderId);
            this.pendingDisposables.delete(renderId);
            disposables?.forEach((resource) => resource.destroy());
        });

        recordPerfSample({
            label: 'gpu-composer',
            values: {
                'Step 7.1 CPU: prepare depth-aware shape bounds': prepareMs,
                'Step 7.2 CPU: create composition resources': resourceMs,
                'Step 7.3 CPU: encode depth-aware composition pass': encodeMs,
                'Step 7.4 CPU/GPU: submit composition pass': submitMs,
                'Total: composition': performance.now() - totalStart,
            },
        });

        return true;
    }

    async clear(canvas: HTMLCanvasElement, viewportWidth: number, viewportHeight: number) {
        if (viewportWidth <= 0 || viewportHeight <= 0) {
            return;
        }

        const device = await this.getDevice();
        if (!device) {
            const context = canvas.getContext('2d');
            context?.setTransform(1, 0, 0, 1, 0, 0);
            context?.clearRect(0, 0, canvas.width, canvas.height);
            return;
        }

        this.configureCanvas(canvas, device, viewportWidth, viewportHeight);
        const currentTexture = this.context!.getCurrentTexture();
        const commandEncoder = device.createCommandEncoder();
        const renderPass = commandEncoder.beginRenderPass({
            colorAttachments: [
                {
                    view: currentTexture.createView(),
                    clearValue: { r: 0, g: 0, b: 0, a: 0 },
                    loadOp: 'clear',
                    storeOp: 'store',
                },
            ],
        });
        renderPass.end();
        device.queue.submit([commandEncoder.finish()]);
    }

    private async getDevice() {
        if (!this.devicePromise) {
            this.devicePromise = getSharedWebGpuContext().getDevice();
        }
        return this.devicePromise;
    }

    private configureCanvas(
        canvas: HTMLCanvasElement,
        device: GPUDeviceLike,
        viewportWidth: number,
        viewportHeight: number,
    ) {
        const pixelRatio = window.devicePixelRatio || 1;
        const width = Math.max(1, Math.round(viewportWidth * pixelRatio));
        const height = Math.max(1, Math.round(viewportHeight * pixelRatio));

        if (canvas.width !== width || canvas.height !== height) {
            canvas.width = width;
            canvas.height = height;
        }
        canvas.style.width = `${viewportWidth}px`;
        canvas.style.height = `${viewportHeight}px`;

        if (!this.canvas || this.canvas !== canvas) {
            this.canvas = canvas;
            this.context = canvas.getContext('webgpu') as GPUCanvasContextLike | null;
        }

        if (!this.context) {
            throw new Error('WebGPU canvas context is not available.');
        }

        const preferredFormat = getSharedWebGpuContext().getPreferredCanvasFormat();
        if (this.format !== preferredFormat) {
            this.context.configure({
                device,
                format: preferredFormat,
                alphaMode: 'premultiplied',
            });
            this.format = preferredFormat;
        }
    }

    private ensurePipelines(device: GPUDeviceLike) {
        if (this.fillPipeline && this.sharedLinePipeline) {
            return;
        }

        const shaderModule = device.createShaderModule({
            code: `
struct Uniforms {
    bounds: vec4<f32>,
    viewportStroke: vec4<f32>,
    rasterBounds: vec4<f32>,
    atlasRegion: vec4<f32>,
    obbCenterExtents: vec4<f32>,
    obbAxisXy: vec4<f32>,
    color: vec4<f32>,
    edgeColor: vec4<f32>,
    sharedColor: vec4<f32>,
}

struct VertexInput {
    @location(0) position: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clipPosition: vec4<f32>,
    @location(0) screenPosition: vec2<f32>,
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
}

@group(0) @binding(0) var<storage, read> loopRanges: array<vec4<u32>>;
@group(0) @binding(1) var<storage, read> loopPoints: array<vec2<f32>>;
@group(0) @binding(2) var depthAtlasTexture: texture_2d<f32>;
@group(0) @binding(3) var<uniform> uniforms: Uniforms;

fn clampPixel(x: i32, lower: i32, upper: i32) -> i32 {
    return max(lower, min(upper, x));
}

fn readLoopPoint(index: u32) -> vec2<f32> {
    return loopPoints[index];
}

fn screenToAtlasCoord(screenPosition: vec2<f32>) -> vec2<i32> {
    let atlasLocalX = clampPixel(
        i32(floor(screenPosition.x - uniforms.rasterBounds.x)),
        0,
        i32(uniforms.rasterBounds.z) - 1,
    );
    let atlasLocalY = clampPixel(
        i32(floor(screenPosition.y - uniforms.rasterBounds.y)),
        0,
        i32(uniforms.rasterBounds.w) - 1,
    );
    return vec2<i32>(
        i32(uniforms.atlasRegion.x) + atlasLocalX,
        i32(uniforms.atlasRegion.y) + atlasLocalY,
    );
}

fn sampleDepthAtScreen(screenPosition: vec2<f32>) -> f32 {
    return textureLoad(depthAtlasTexture, screenToAtlasCoord(screenPosition), 0).r;
}

fn isInsideShape(screenPosition: vec2<f32>) -> bool {
    var windingParity = 0u;
    let loopCount = arrayLength(&loopRanges);
    for (var loopIndex = 0u; loopIndex < loopCount; loopIndex += 1u) {
        let range = loopRanges[loopIndex];
        let start = range.x;
        let count = range.y;
        if (count < 3u) {
            continue;
        }

        for (var pointIndex = 0u; pointIndex < count; pointIndex += 1u) {
            let current = readLoopPoint(start + pointIndex);
            let previous = readLoopPoint(start + ((pointIndex + count - 1u) % count));
            let crosses = (current.y > screenPosition.y) != (previous.y > screenPosition.y);
            if (!crosses) {
                continue;
            }

            let intersectionX =
                ((previous.x - current.x) * (screenPosition.y - current.y)) / (previous.y - current.y) + current.x;
            if (intersectionX > screenPosition.x) {
                windingParity = windingParity ^ 1u;
            }
        }
    }

    return windingParity == 1u;
}

fn pointToSegmentDistance(point: vec2<f32>, start: vec2<f32>, end: vec2<f32>) -> f32 {
    let delta = end - start;
    let lengthSquared = dot(delta, delta);
    if (lengthSquared <= 0.00001) {
        return distance(point, start);
    }

    let t = clamp(dot(point - start, delta) / lengthSquared, 0.0, 1.0);
    let projected = start + delta * t;
    return distance(point, projected);
}

fn isBoundary(screenPosition: vec2<f32>) -> bool {
    let strokeRadius = max(0.5, uniforms.viewportStroke.z);
    var minimumDistance = 1e20;
    let loopCount = arrayLength(&loopRanges);
    for (var loopIndex = 0u; loopIndex < loopCount; loopIndex += 1u) {
        let range = loopRanges[loopIndex];
        let start = range.x;
        let count = range.y;
        if (count < 2u) {
            continue;
        }

        for (var pointIndex = 0u; pointIndex < count; pointIndex += 1u) {
            let current = readLoopPoint(start + pointIndex);
            let next = readLoopPoint(start + ((pointIndex + 1u) % count));
            minimumDistance = min(minimumDistance, pointToSegmentDistance(screenPosition, current, next));
        }
    }

    return minimumDistance <= strokeRadius;
}

fn sampleDepthNdc(screenPosition: vec2<f32>) -> f32 {
    let rawLocalX = screenPosition.x - uniforms.rasterBounds.x;
    let rawLocalY = screenPosition.y - uniforms.rasterBounds.y;
    var sampleScreen = screenPosition;

    if (
        rawLocalX < 0.0 ||
        rawLocalY < 0.0 ||
        rawLocalX >= uniforms.rasterBounds.z ||
        rawLocalY >= uniforms.rasterBounds.w
    ) {
        let center = uniforms.obbCenterExtents.xy;
        let extents = uniforms.obbCenterExtents.zw;
        let axisX = uniforms.obbAxisXy.xy;
        let axisY = uniforms.obbAxisXy.zw;
        let delta = screenPosition - center;
        let localObb = vec2<f32>(dot(delta, axisX), dot(delta, axisY));
        let scale = max(
            abs(localObb.x) / max(extents.x, 0.5),
            abs(localObb.y) / max(extents.y, 0.5),
        );
        if (scale > 1.0) {
            let boundaryLocal = localObb / scale;
            sampleScreen =
                center +
                axisX * boundaryLocal.x +
                axisY * boundaryLocal.y;
        }
    }

    let depth = sampleDepthAtScreen(sampleScreen);
    if (depth < 1e19) {
        return depth;
    }

    let center = uniforms.obbCenterExtents.xy;
    let extents = uniforms.obbCenterExtents.zw;
    let axisX = uniforms.obbAxisXy.xy;
    let axisY = uniforms.obbAxisXy.zw;
    let delta = screenPosition - center;
    let localObb = vec2<f32>(dot(delta, axisX), dot(delta, axisY));
    let scale = max(
        max(
            abs(localObb.x) / max(extents.x, 0.5),
            abs(localObb.y) / max(extents.y, 0.5),
        ),
        1.0,
    );
    let boundaryLocal = localObb / scale;
    let boundaryScreen =
        center +
        axisX * boundaryLocal.x +
        axisY * boundaryLocal.y;
    let searchDirection = center - boundaryScreen;
    let searchLength = length(searchDirection);
    if (searchLength <= 0.5) {
        return sampleDepthAtScreen(center);
    }

    let stepCount = max(1, i32(ceil(searchLength)));
    for (var stepIndex = 0; stepIndex <= stepCount; stepIndex += 1) {
        let t = f32(stepIndex) / f32(stepCount);
        let queryPoint = boundaryScreen + searchDirection * t;
        let queryDepth = sampleDepthAtScreen(queryPoint);
        if (queryDepth < 1e19) {
            return queryDepth;
        }
    }

    return 1.0;
}

@vertex
fn vertexMain(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    let clipX = input.position.x / uniforms.viewportStroke.x * 2.0 - 1.0;
    let clipY = 1.0 - input.position.y / uniforms.viewportStroke.y * 2.0;
    output.clipPosition = vec4<f32>(clipX, clipY, 0.0, 1.0);
    output.screenPosition = input.position;
    return output;
}

@fragment
fn fragmentMain(input: VertexOutput) -> FragmentOutput {
    if (!isInsideShape(input.screenPosition)) {
        discard;
    }

    let depthNdc = sampleDepthNdc(input.screenPosition);
    var output: FragmentOutput;
    output.color = select(
        uniforms.color,
        uniforms.edgeColor,
        uniforms.viewportStroke.w > 0.5 && isBoundary(input.screenPosition),
    );
    output.depth = clamp(depthNdc * 0.5 + 0.5, 0.0, 1.0);
    return output;
}

@fragment
fn fragmentSharedLineMain(input: VertexOutput) -> @location(0) vec4<f32> {
    return uniforms.sharedColor;
}
            `,
        });

        this.bindGroupLayout = device.createBindGroupLayout({
            entries: [
                {
                    binding: 0,
                    visibility: GPUShaderStage.FRAGMENT,
                    buffer: { type: 'read-only-storage' },
                },
                {
                    binding: 1,
                    visibility: GPUShaderStage.FRAGMENT,
                    buffer: { type: 'read-only-storage' },
                },
                {
                    binding: 2,
                    visibility: GPUShaderStage.FRAGMENT,
                    texture: { sampleType: 'unfilterable-float' },
                },
                {
                    binding: 3,
                    visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
                    buffer: { type: 'uniform' },
                },
            ],
        });

        const commonDescriptor = {
            layout: device.createPipelineLayout({
                bindGroupLayouts: [this.bindGroupLayout],
            }),
            vertex: {
                module: shaderModule,
                entryPoint: 'vertexMain',
                buffers: [
                    {
                        arrayStride: Float32Array.BYTES_PER_ELEMENT * 2,
                        attributes: [
                            {
                                shaderLocation: 0,
                                offset: 0,
                                format: 'float32x2',
                            },
                        ],
                    },
                ],
            },
            fragment: {
                module: shaderModule,
                entryPoint: 'fragmentMain',
                targets: [{ format: this.format }],
            },
            primitive: {
                topology: 'triangle-list',
                cullMode: 'none',
            },
            depthStencil: {
                format: 'depth24plus',
                depthWriteEnabled: true,
                depthCompare: 'less',
            },
        };

        this.fillPipeline = device.createRenderPipeline(commonDescriptor);
        this.sharedLinePipeline = device.createRenderPipeline({
            ...commonDescriptor,
            fragment: {
                module: shaderModule,
                entryPoint: 'fragmentSharedLineMain',
                targets: [{ format: this.format }],
            },
            depthStencil: {
                format: 'depth24plus',
                depthWriteEnabled: false,
                depthCompare: 'always',
            },
        });
    }

    private ensureDepthTexture(device: GPUDeviceLike, width: number, height: number) {
        if (this.depthTexture && this.depthTextureWidth === width && this.depthTextureHeight === height) {
            return;
        }

        this.depthTexture?.destroy();
        this.depthTexture = device.createTexture({
            size: { width, height },
            format: 'depth24plus',
            usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.depthTextureWidth = width;
        this.depthTextureHeight = height;
    }

    private createShapeResource(
        device: GPUDeviceLike,
        shape: PreparedShape,
        viewportWidth: number,
        viewportHeight: number,
        settings: ProjectionOverlaySettings,
        depthAtlas: GpuDepthAtlasState,
    ): ShapeGpuResource {
        const loopRangesBuffer = this.createBuffer(
            device,
            shape.loopRanges,
            GPUBufferUsageStorage | GPUBufferUsageCopyDst,
        );
        const loopPointsBuffer = this.createBuffer(
            device,
            shape.loopPoints,
            GPUBufferUsageStorage | GPUBufferUsageCopyDst,
        );

        const vertices = new Float32Array([
            shape.bounds.offsetX, shape.bounds.offsetY,
            shape.bounds.offsetX + shape.bounds.width, shape.bounds.offsetY,
            shape.bounds.offsetX, shape.bounds.offsetY + shape.bounds.height,
            shape.bounds.offsetX, shape.bounds.offsetY + shape.bounds.height,
            shape.bounds.offsetX + shape.bounds.width, shape.bounds.offsetY,
            shape.bounds.offsetX + shape.bounds.width, shape.bounds.offsetY + shape.bounds.height,
        ]);
        const vertexBuffer = this.createBuffer(device, vertices, GPUBufferUsageVertex | GPUBufferUsageCopyDst);
        const sharedLineVertexBuffer = shape.sharedLineVertices.length > 0
            ? this.createBuffer(device, shape.sharedLineVertices, GPUBufferUsageVertex | GPUBufferUsageCopyDst)
            : null;

        const fillUniformBuffer = this.createBuffer(
            device,
            new Float32Array([
                shape.bounds.offsetX,
                shape.bounds.offsetY,
                shape.bounds.width,
                shape.bounds.height,
                viewportWidth,
                viewportHeight,
                settings.strokeWidth,
                settings.showContours ? 1 : 0,
                shape.rasterBounds.offsetX,
                shape.rasterBounds.offsetY,
                shape.rasterBounds.width,
                shape.rasterBounds.height,
                shape.atlasRegion.atlasX,
                shape.atlasRegion.atlasY,
                depthAtlas.width,
                depthAtlas.height,
                shape.orientedBounds.center.x,
                shape.orientedBounds.center.y,
                shape.orientedBounds.extentX,
                shape.orientedBounds.extentY,
                shape.orientedBounds.axisX.x,
                shape.orientedBounds.axisX.y,
                shape.orientedBounds.axisY.x,
                shape.orientedBounds.axisY.y,
                ...shape.color,
                ...EDGE_COLOR,
                ...shape.sharedChainColor,
            ]),
            GPUBufferUsageUniform | GPUBufferUsageCopyDst,
        );
        const fillBindGroup = device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: loopRangesBuffer } },
                { binding: 1, resource: { buffer: loopPointsBuffer } },
                { binding: 2, resource: depthAtlas.texture.createView() },
                { binding: 3, resource: { buffer: fillUniformBuffer } },
            ],
        });

        return {
            fillUniformBuffer,
            fillBindGroup,
            vertexBuffer,
            vertexCount: 6,
            sharedLineVertexBuffer,
            sharedLineVertexCount: shape.sharedLineVertices.length / 2,
            loopRangesBuffer,
            loopPointsBuffer,
        };
    }

    private createBuffer(device: GPUDeviceLike, data: Float32Array | Uint32Array, usage: number) {
        const buffer = device.createBuffer({
            size: data.byteLength,
            usage,
            mappedAtCreation: true,
        });
        if (data instanceof Float32Array) {
            new Float32Array(buffer.getMappedRange()).set(data);
        } else {
            new Uint32Array(buffer.getMappedRange()).set(data);
        }
        buffer.unmap();
        return buffer;
    }
}

let composer: GpuOverlayComposer | null = null;

export const getGpuOverlayComposer = () => {
    composer ??= new GpuOverlayComposer();
    return composer;
};
