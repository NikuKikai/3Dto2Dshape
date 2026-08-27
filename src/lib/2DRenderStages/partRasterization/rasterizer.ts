import type { ProjectionPartSource, ProjectionSharedChain } from '../../preprocess';
import { recordPerfSample } from '../../perfLogger';
import { getSharedWebGpuContext } from '../../webgpuShared';
import type { GpuMeshProjection, PartProjectionBounds } from '../meshProjection';

type GPUBufferLike = any;
type GPUDeviceLike = any;
type GPURenderPipelineLike = any;
type GPUComputePipelineLike = any;
type GPUTextureLike = any;

export type GpuRasterizedPartData = {
    occupied: Uint8Array;
    coverageCount: Uint16Array;
    sharedChainMask: Uint8Array;
    motion: Float32Array;
    nearestDepth: number;
    width: number;
    height: number;
    offsetX: number;
    offsetY: number;
    atlasX: number;
    atlasY: number;
    atlasWidth: number;
    atlasHeight: number;
};

export type GpuDepthAtlasState = {
    texture: GPUTextureLike;
    motionTexture: GPUTextureLike;
    width: number;
    height: number;
};

type PartBounds = {
    width: number;
    height: number;
    offsetX: number;
    offsetY: number;
};

type RasterizeRequest = {
    part: ProjectionPartSource;
    gpuProjection: GpuMeshProjection;
    partBounds: PartProjectionBounds;
    sharedChains: ProjectionSharedChain[];
};

type PreparedRequest = RasterizeRequest & {
    sourceIndex: number;
    bounds: PartBounds;
    atlasX: number;
    atlasY: number;
    nearestDepth: number;
    triangleVertexIndices: Uint32Array;
    sharedChainLineIndices: Uint32Array;
};

type PartStaticRasterData = {
    uniqueVertexIndices: number[];
    triangleVertexIndices: number[];
};

type TimestampProfiler = {
    querySet: any;
    resolveBuffer: GPUBufferLike;
    readbackBuffer: GPUBufferLike;
};

const WORKGROUP_SIZE = 8;
const ATLAS_PADDING = 1;
const MASK_FORMAT = 'r16float';
const SHARED_CHAIN_MASK_FORMAT = 'r8unorm';
const COMPLETED_DEPTH_FORMAT = 'r32float';
const MOTION_FORMAT = 'rgba16float';
const DEPTH_ATTACHMENT_FORMAT = 'depth32float';
const MOTION_SENTINEL = 65504;

const GPUBufferUsageMapRead = 0x0001;
const GPUBufferUsageCopySrc = 0x0004;
const GPUBufferUsageCopyDst = 0x0008;
const GPUBufferUsageVertex = 0x0020;
const GPUBufferUsageUniform = 0x0040;
const GPUBufferUsageQueryResolve = 0x0200;
const GPUTextureUsageCopySrc = 0x0001;
const GPUTextureUsageTextureBinding = 0x0004;
const GPUTextureUsageStorageBinding = 0x0008;
const GPUTextureUsageRenderAttachment = 0x0010;
const TIMESTAMP_QUERY_COUNT = 8;

const readFloat16 = (bytes: Uint8Array, offset: number) => {
    const bits = bytes[offset] | (bytes[offset + 1] << 8);
    const sign = bits & 0x8000 ? -1 : 1;
    const exponent = (bits >> 10) & 0x1f;
    const fraction = bits & 0x03ff;

    if (exponent === 0) {
        return sign * 2 ** -14 * (fraction / 1024);
    }
    if (exponent === 0x1f) {
        return fraction === 0 ? sign * Number.POSITIVE_INFINITY : Number.NaN;
    }
    return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
};

let float16CoverageLookup: Uint16Array | null = null;
const partStaticRasterDataCache = new WeakMap<ProjectionPartSource, PartStaticRasterData>();

const getFloat16CoverageLookup = () => {
    if (!float16CoverageLookup) {
        float16CoverageLookup = new Uint16Array(65536);
        for (let bits = 0; bits < float16CoverageLookup.length; bits += 1) {
            const bytes = new Uint8Array([bits & 0xff, bits >> 8]);
            float16CoverageLookup[bits] = Math.max(0, Math.min(65535, Math.round(readFloat16(bytes, 0))));
        }
    }
    return float16CoverageLookup;
};

const getPartStaticRasterData = (part: ProjectionPartSource) => {
    let cached = partStaticRasterDataCache.get(part);
    if (cached) {
        return cached;
    }

    const uniqueVertexSet = new Set<number>();
    const triangleVertexIndices = new Array<number>(part.triangles.length * 3);
    let offset = 0;
    part.triangles.forEach((triangle) => {
        triangle.vertexIndices.forEach((vertexIndex) => {
            uniqueVertexSet.add(vertexIndex);
            triangleVertexIndices[offset] = vertexIndex;
            offset += 1;
        });
    });

    cached = {
        uniqueVertexIndices: [...uniqueVertexSet],
        triangleVertexIndices,
    };
    partStaticRasterDataCache.set(part, cached);
    return cached;
};

class GpuPartRasterizer {
    private devicePromise: Promise<GPUDeviceLike | null> | null = null;
    private rasterPipeline: GPURenderPipelineLike | null = null;
    private sharedChainPipeline: GPURenderPipelineLike | null = null;
    private rawDepthPipeline: GPURenderPipelineLike | null = null;
    private completionPipeline: GPUComputePipelineLike | null = null;
    private completionBindGroupLayout: any = null;
    private atlasUniformBuffer: GPUBufferLike | null = null;
    private maskTexture: GPUTextureLike | null = null;
    private sharedChainMaskTexture: GPUTextureLike | null = null;
    private rawDepthTexture: GPUTextureLike | null = null;
    private completedDepthTexture: GPUTextureLike | null = null;
    private rawMotionTexture: GPUTextureLike | null = null;
    private completedMotionTexture: GPUTextureLike | null = null;
    private atlasWidth = 1;
    private atlasHeight = 1;
    private pendingDisposables = new Map<number, Array<{ destroy: () => void }>>();
    private latestSubmissionId = 0;

    async rasterizeBatch(requests: RasterizeRequest[]) {
        const totalStart = performance.now();
        const device = await this.getDevice();
        if (!device) {
            return new Array<GpuRasterizedPartData | null>(requests.length).fill(null);
        }

        this.ensurePipelines(device);
        const prepareStart = performance.now();
        const preparedRequests = this.prepareRequests(requests);
        const prepareMs = performance.now() - prepareStart;
        if (preparedRequests.length === 0) {
            return new Array<GpuRasterizedPartData | null>(requests.length).fill(null);
        }

        const atlasWidth = preparedRequests.reduce(
            (currentMax, request) => Math.max(currentMax, request.atlasX + request.bounds.width),
            1,
        );
        const atlasHeight = preparedRequests.reduce(
            (currentMax, request) => Math.max(currentMax, request.atlasY + request.bounds.height),
            1,
        );

        this.ensureAtlasResources(device, atlasWidth, atlasHeight);
        this.updateAtlasUniformBuffer(device, atlasWidth, atlasHeight);

        const encodeStart = performance.now();
        const commandEncoder = device.createCommandEncoder();
        let rasterVertexBufferCreateMs = 0;
        let sharedChainVertexBufferCreateMs = 0;
        let rawDepthVertexBufferCreateMs = 0;
        let completionBufferCreateMs = 0;
        let completionBindGroupCreateMs = 0;
        const frameDisposables: Array<{ destroy: () => void }> = [];
        const timestampProfiler = this.createTimestampProfiler(device);

        const renderPass = commandEncoder.beginRenderPass({
            ...(timestampProfiler
                ? {
                    timestampWrites: {
                        querySet: timestampProfiler.querySet,
                        beginningOfPassWriteIndex: 0,
                        endOfPassWriteIndex: 1,
                    },
                }
                : {}),
            colorAttachments: [
                {
                    view: this.maskTexture.createView(),
                    clearValue: { r: 0, g: 0, b: 0, a: 0 },
                    loadOp: 'clear',
                    storeOp: 'store',
                },
            ],
        });
        renderPass.setPipeline(this.rasterPipeline);
        renderPass.setBindGroup(0, device.createBindGroup({
            layout: this.rasterPipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: this.atlasUniformBuffer } }],
        }));

        preparedRequests.forEach((request) => {
            const bufferCreateStart = performance.now();
            const vertexBuffer = this.createUintBuffer(
                device,
                request.triangleVertexIndices,
                GPUBufferUsageVertex | GPUBufferUsageCopyDst,
            );
            const uniformsBuffer = this.createFloatBuffer(
                device,
                this.createPartUniforms(request, atlasWidth, atlasHeight),
                GPUBufferUsageUniform | GPUBufferUsageCopyDst,
            );
            rasterVertexBufferCreateMs += performance.now() - bufferCreateStart;
            frameDisposables.push(vertexBuffer, uniformsBuffer);

            renderPass.setScissorRect(
                request.atlasX,
                request.atlasY,
                Math.max(1, request.bounds.width),
                Math.max(1, request.bounds.height),
            );
            renderPass.setBindGroup(1, device.createBindGroup({
                layout: this.rasterPipeline.getBindGroupLayout(1),
                entries: [
                    { binding: 0, resource: { buffer: request.gpuProjection.projectedOutputBuffer } },
                    { binding: 1, resource: { buffer: uniformsBuffer } },
                ],
            }));
            renderPass.setVertexBuffer(0, vertexBuffer);
            renderPass.draw(request.triangleVertexIndices.length);
        });
        renderPass.end();

        const sharedChainRenderPass = commandEncoder.beginRenderPass({
            ...(timestampProfiler
                ? {
                    timestampWrites: {
                        querySet: timestampProfiler.querySet,
                        beginningOfPassWriteIndex: 6,
                        endOfPassWriteIndex: 7,
                    },
                }
                : {}),
            colorAttachments: [
                {
                    view: this.sharedChainMaskTexture.createView(),
                    clearValue: { r: 0, g: 0, b: 0, a: 0 },
                    loadOp: 'clear',
                    storeOp: 'store',
                },
            ],
        });
        sharedChainRenderPass.setPipeline(this.sharedChainPipeline);
        sharedChainRenderPass.setBindGroup(0, device.createBindGroup({
            layout: this.sharedChainPipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: this.atlasUniformBuffer } }],
        }));
        preparedRequests.forEach((request) => {
            if (request.sharedChainLineIndices.length === 0) {
                return;
            }

            const bufferCreateStart = performance.now();
            const vertexBuffer = this.createUintBuffer(
                device,
                request.sharedChainLineIndices,
                GPUBufferUsageVertex | GPUBufferUsageCopyDst,
            );
            const uniformsBuffer = this.createFloatBuffer(
                device,
                this.createPartUniforms(request, atlasWidth, atlasHeight),
                GPUBufferUsageUniform | GPUBufferUsageCopyDst,
            );
            sharedChainVertexBufferCreateMs += performance.now() - bufferCreateStart;
            frameDisposables.push(vertexBuffer, uniformsBuffer);

            sharedChainRenderPass.setScissorRect(
                request.atlasX,
                request.atlasY,
                Math.max(1, request.bounds.width),
                Math.max(1, request.bounds.height),
            );
            sharedChainRenderPass.setBindGroup(1, device.createBindGroup({
                layout: this.sharedChainPipeline.getBindGroupLayout(1),
                entries: [
                    { binding: 0, resource: { buffer: request.gpuProjection.projectedOutputBuffer } },
                    { binding: 1, resource: { buffer: uniformsBuffer } },
                ],
            }));
            sharedChainRenderPass.setVertexBuffer(0, vertexBuffer);
            sharedChainRenderPass.draw(request.sharedChainLineIndices.length);
        });
        sharedChainRenderPass.end();

        const rawDepthRenderPass = commandEncoder.beginRenderPass({
            ...(timestampProfiler
                ? {
                    timestampWrites: {
                        querySet: timestampProfiler.querySet,
                        beginningOfPassWriteIndex: 2,
                        endOfPassWriteIndex: 3,
                    },
                }
                : {}),
            colorAttachments: [
                {
                    view: this.rawMotionTexture.createView(),
                    clearValue: {
                        r: MOTION_SENTINEL,
                        g: MOTION_SENTINEL,
                        b: MOTION_SENTINEL,
                        a: MOTION_SENTINEL,
                    },
                    loadOp: 'clear',
                    storeOp: 'store',
                },
            ],
            depthStencilAttachment: {
                view: this.rawDepthTexture.createView(),
                depthClearValue: 1,
                depthLoadOp: 'clear',
                depthStoreOp: 'store',
            },
        });
        rawDepthRenderPass.setPipeline(this.rawDepthPipeline);
        rawDepthRenderPass.setBindGroup(0, device.createBindGroup({
            layout: this.rawDepthPipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: this.atlasUniformBuffer } }],
        }));
        preparedRequests.forEach((request) => {
            const bufferCreateStart = performance.now();
            const vertexBuffer = this.createUintBuffer(
                device,
                request.triangleVertexIndices,
                GPUBufferUsageVertex | GPUBufferUsageCopyDst,
            );
            const uniformsBuffer = this.createFloatBuffer(
                device,
                this.createPartUniforms(request, atlasWidth, atlasHeight),
                GPUBufferUsageUniform | GPUBufferUsageCopyDst,
            );
            rawDepthVertexBufferCreateMs += performance.now() - bufferCreateStart;
            frameDisposables.push(vertexBuffer, uniformsBuffer);

            rawDepthRenderPass.setScissorRect(
                request.atlasX,
                request.atlasY,
                Math.max(1, request.bounds.width),
                Math.max(1, request.bounds.height),
            );
            rawDepthRenderPass.setBindGroup(1, device.createBindGroup({
                layout: this.rawDepthPipeline.getBindGroupLayout(1),
                entries: [
                    { binding: 0, resource: { buffer: request.gpuProjection.projectedOutputBuffer } },
                    { binding: 1, resource: { buffer: request.gpuProjection.motionOutputBuffer } },
                    { binding: 2, resource: { buffer: uniformsBuffer } },
                ],
            }));
            rawDepthRenderPass.setVertexBuffer(0, vertexBuffer);
            rawDepthRenderPass.draw(request.triangleVertexIndices.length);
        });
        rawDepthRenderPass.end();

        const completionPass = commandEncoder.beginComputePass(timestampProfiler
            ? {
                timestampWrites: {
                    querySet: timestampProfiler.querySet,
                    beginningOfPassWriteIndex: 4,
                    endOfPassWriteIndex: 5,
                },
            }
            : undefined);
        completionPass.setPipeline(this.completionPipeline);
        preparedRequests.forEach((request) => {
            const bufferCreateStart = performance.now();
            const completionUniformBuffer = this.createFloatBuffer(
                device,
                new Float32Array([
                    request.bounds.offsetX,
                    request.bounds.offsetY,
                    request.bounds.width,
                    request.bounds.height,
                    request.atlasX,
                    request.atlasY,
                    request.partBounds.seedX,
                    request.partBounds.seedY,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]),
                GPUBufferUsageUniform | GPUBufferUsageCopyDst,
            );
            completionBufferCreateMs += performance.now() - bufferCreateStart;
            frameDisposables.push(completionUniformBuffer);

            const bindGroupCreateStart = performance.now();
            const completionBindGroup = device.createBindGroup({
                layout: this.completionBindGroupLayout,
                entries: [
                    { binding: 0, resource: this.maskTexture.createView() },
                    { binding: 1, resource: this.rawDepthTexture.createView() },
                    { binding: 2, resource: this.completedDepthTexture.createView() },
                    { binding: 3, resource: this.rawMotionTexture.createView() },
                    { binding: 4, resource: this.completedMotionTexture.createView() },
                    { binding: 5, resource: { buffer: completionUniformBuffer } },
                ],
            });
            completionBindGroupCreateMs += performance.now() - bindGroupCreateStart;

            completionPass.setBindGroup(0, completionBindGroup);
            completionPass.dispatchWorkgroups(
                Math.ceil(request.bounds.width / WORKGROUP_SIZE),
                Math.ceil(request.bounds.height / WORKGROUP_SIZE),
            );
        });
        completionPass.end();

        const maskBytesPerPixel = 2;
        const maskBytesPerRow = Math.ceil((atlasWidth * maskBytesPerPixel) / 256) * 256;
        const maskReadbackBuffer = device.createBuffer({
            size: maskBytesPerRow * atlasHeight,
            usage: GPUBufferUsageMapRead | GPUBufferUsageCopyDst,
        });
        const sharedMaskBytesPerPixel = 1;
        const sharedMaskBytesPerRow = Math.ceil((atlasWidth * sharedMaskBytesPerPixel) / 256) * 256;
        const sharedMaskReadbackBuffer = device.createBuffer({
            size: sharedMaskBytesPerRow * atlasHeight,
            usage: GPUBufferUsageMapRead | GPUBufferUsageCopyDst,
        });
        const motionBytesPerPixel = 4 * Uint16Array.BYTES_PER_ELEMENT;
        const motionBytesPerRow = Math.ceil((atlasWidth * motionBytesPerPixel) / 256) * 256;
        const motionReadbackBuffer = device.createBuffer({
            size: motionBytesPerRow * atlasHeight,
            usage: GPUBufferUsageMapRead | GPUBufferUsageCopyDst,
        });
        commandEncoder.copyTextureToBuffer(
            { texture: this.maskTexture },
            { buffer: maskReadbackBuffer, bytesPerRow: maskBytesPerRow, rowsPerImage: atlasHeight },
            { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
        );
        commandEncoder.copyTextureToBuffer(
            { texture: this.sharedChainMaskTexture },
            { buffer: sharedMaskReadbackBuffer, bytesPerRow: sharedMaskBytesPerRow, rowsPerImage: atlasHeight },
            { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
        );
        commandEncoder.copyTextureToBuffer(
            { texture: this.completedMotionTexture },
            { buffer: motionReadbackBuffer, bytesPerRow: motionBytesPerRow, rowsPerImage: atlasHeight },
            { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
        );
        if (timestampProfiler) {
            commandEncoder.resolveQuerySet(
                timestampProfiler.querySet,
                0,
                TIMESTAMP_QUERY_COUNT,
                timestampProfiler.resolveBuffer,
                0,
            );
            commandEncoder.copyBufferToBuffer(
                timestampProfiler.resolveBuffer,
                0,
                timestampProfiler.readbackBuffer,
                0,
                TIMESTAMP_QUERY_COUNT * BigUint64Array.BYTES_PER_ELEMENT,
            );
        }
        const encodeMs = performance.now() - encodeStart;

        const submitReadbackStart = performance.now();
        const submissionId = this.latestSubmissionId + 1;
        this.latestSubmissionId = submissionId;
        this.pendingDisposables.set(submissionId, frameDisposables);
        device.queue.submit([commandEncoder.finish()]);
        await Promise.all([
            maskReadbackBuffer.mapAsync(1),
            sharedMaskReadbackBuffer.mapAsync(1),
            motionReadbackBuffer.mapAsync(1),
        ]);
        const maskPixels = new Uint8Array(maskReadbackBuffer.getMappedRange().slice(0));
        const sharedMaskPixels = new Uint8Array(sharedMaskReadbackBuffer.getMappedRange().slice(0));
        const motionPixels = new Uint8Array(motionReadbackBuffer.getMappedRange().slice(0));
        maskReadbackBuffer.unmap();
        sharedMaskReadbackBuffer.unmap();
        motionReadbackBuffer.unmap();
        maskReadbackBuffer.destroy();
        sharedMaskReadbackBuffer.destroy();
        motionReadbackBuffer.destroy();
        const gpuPassMs = this.filterPerfValues(await this.readTimestampProfiler(timestampProfiler));
        const submitReadbackMs = performance.now() - submitReadbackStart;
        void device.queue.onSubmittedWorkDone().then(() => {
            const disposables = this.pendingDisposables.get(submissionId);
            this.pendingDisposables.delete(submissionId);
            disposables?.forEach((resource) => resource.destroy());
        });

        const extractStart = performance.now();
        const results = new Array<GpuRasterizedPartData | null>(requests.length).fill(null);
        preparedRequests.forEach((request) => {
            results[request.sourceIndex] = this.extractRasterizedData(
                maskPixels,
                maskBytesPerRow,
                sharedMaskPixels,
                sharedMaskBytesPerRow,
                motionPixels,
                motionBytesPerRow,
                request,
                atlasWidth,
                atlasHeight,
            );
        });
        const extractMs = performance.now() - extractStart;

        recordPerfSample({
            label: 'gpu-rasterizer',
            values: {
                'Meta: part count': preparedRequests.length,
                'Meta: atlas width': atlasWidth,
                'Meta: atlas height': atlasHeight,
                'Step 3.1 CPU: prepare part raster requests': prepareMs,
                'Step 3.2 CPU: create coverage vertex buffers': rasterVertexBufferCreateMs,
                'Step 3.3 CPU: create shared-chain line vertex buffers': sharedChainVertexBufferCreateMs,
                'Step 3.4 CPU: create raw-depth vertex buffers': rawDepthVertexBufferCreateMs,
                'Step 3.5 CPU: create depth completion buffers': completionBufferCreateMs,
                'Step 3.6 CPU: create depth completion bind groups': completionBindGroupCreateMs,
                'Step 3.7 CPU: encode raster, depth, and motion passes': encodeMs,
                'Step 3.8 CPU/GPU: submit and read coverage, shared-chain, and motion atlases': submitReadbackMs,
                'Meta: timestamp query supported': timestampProfiler ? 1 : 0,
                ...gpuPassMs,
                'Step 3.13 CPU: extract part masks and motion fields': extractMs,
                'Total: part rasterization': performance.now() - totalStart,
            },
        });

        return results;
    }

    private async getDevice() {
        if (!this.devicePromise) {
            this.devicePromise = getSharedWebGpuContext().getDevice();
        }
        return this.devicePromise;
    }

    private ensurePipelines(device: GPUDeviceLike) {
        if (!this.rasterPipeline) {
            this.rasterPipeline = device.createRenderPipeline({
                layout: 'auto',
                vertex: {
                    module: device.createShaderModule({
                        code: `
struct AtlasUniforms {
    atlasWidth: f32,
    atlasHeight: f32,
    padding0: vec2<f32>,
}

struct PartUniforms {
    offsetX: f32,
    offsetY: f32,
    atlasX: f32,
    atlasY: f32,
    atlasWidth: f32,
    atlasHeight: f32,
    padding0: vec2<f32>,
}

struct ProjectedVertex {
    screenX: f32,
    screenY: f32,
    depth: f32,
}

struct VertexInput {
    @location(0) vertexIndex: u32,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: AtlasUniforms;
@group(1) @binding(0) var<storage, read> projected: array<ProjectedVertex>;
@group(1) @binding(1) var<uniform> partUniforms: PartUniforms;

@vertex
fn main(input: VertexInput) -> VertexOutput {
    let vertex = projected[input.vertexIndex];
    let atlasPosition = vec2<f32>(
        partUniforms.atlasX + vertex.screenX - partUniforms.offsetX,
        partUniforms.atlasY + vertex.screenY - partUniforms.offsetY,
    );
    let clipX = (atlasPosition.x / uniforms.atlasWidth) * 2.0 - 1.0;
    let clipY = 1.0 - (atlasPosition.y / uniforms.atlasHeight) * 2.0;
    var output: VertexOutput;
    output.position = vec4<f32>(clipX, clipY, 0.0, 1.0);
    return output;
}
                        `,
                    }),
                    entryPoint: 'main',
                    buffers: [
                        {
                            arrayStride: 4,
                            attributes: [
                                { shaderLocation: 0, offset: 0, format: 'uint32' },
                            ],
                        },
                    ],
                },
                fragment: {
                    module: device.createShaderModule({
                        code: `
struct FragmentOutput {
    @location(0) mask: f32,
}

@fragment
fn main() -> FragmentOutput {
    var output: FragmentOutput;
    output.mask = 1.0;
    return output;
}
                        `,
                    }),
                    entryPoint: 'main',
                    targets: [
                        {
                            format: MASK_FORMAT,
                            blend: {
                                color: {
                                    operation: 'add',
                                    srcFactor: 'one',
                                    dstFactor: 'one',
                                },
                                alpha: {
                                    operation: 'add',
                                    srcFactor: 'one',
                                    dstFactor: 'one',
                                },
                            },
                        },
                    ],
                },
                primitive: {
                    topology: 'triangle-list',
                    cullMode: 'none',
                },
            });
        }

        if (!this.sharedChainPipeline) {
            this.sharedChainPipeline = device.createRenderPipeline({
                layout: 'auto',
                vertex: {
                    module: device.createShaderModule({
                        code: `
struct AtlasUniforms {
    atlasWidth: f32,
    atlasHeight: f32,
    padding0: vec2<f32>,
}

struct PartUniforms {
    offsetX: f32,
    offsetY: f32,
    atlasX: f32,
    atlasY: f32,
    atlasWidth: f32,
    atlasHeight: f32,
    padding0: vec2<f32>,
}

struct ProjectedVertex {
    screenX: f32,
    screenY: f32,
    depth: f32,
}

struct VertexInput {
    @location(0) vertexIndex: u32,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: AtlasUniforms;
@group(1) @binding(0) var<storage, read> projected: array<ProjectedVertex>;
@group(1) @binding(1) var<uniform> partUniforms: PartUniforms;

@vertex
fn main(input: VertexInput) -> VertexOutput {
    let vertex = projected[input.vertexIndex];
    let atlasPosition = vec2<f32>(
        partUniforms.atlasX + vertex.screenX - partUniforms.offsetX,
        partUniforms.atlasY + vertex.screenY - partUniforms.offsetY,
    );
    let clipX = (atlasPosition.x / uniforms.atlasWidth) * 2.0 - 1.0;
    let clipY = 1.0 - (atlasPosition.y / uniforms.atlasHeight) * 2.0;
    var output: VertexOutput;
    output.position = vec4<f32>(clipX, clipY, 0.0, 1.0);
    return output;
}
                        `,
                    }),
                    entryPoint: 'main',
                    buffers: [
                        {
                            arrayStride: 4,
                            attributes: [
                                { shaderLocation: 0, offset: 0, format: 'uint32' },
                            ],
                        },
                    ],
                },
                fragment: {
                    module: device.createShaderModule({
                        code: `
@fragment
fn main() -> @location(0) f32 {
    return 1.0;
}
                        `,
                    }),
                    entryPoint: 'main',
                    targets: [{ format: SHARED_CHAIN_MASK_FORMAT }],
                },
                primitive: {
                    topology: 'line-list',
                    cullMode: 'none',
                },
            });
        }

        if (!this.rawDepthPipeline) {
            this.rawDepthPipeline = device.createRenderPipeline({
                layout: 'auto',
                vertex: {
                    module: device.createShaderModule({
                        code: `
struct AtlasUniforms {
    atlasWidth: f32,
    atlasHeight: f32,
    padding0: vec2<f32>,
}

struct PartUniforms {
    offsetX: f32,
    offsetY: f32,
    atlasX: f32,
    atlasY: f32,
    atlasWidth: f32,
    atlasHeight: f32,
    padding0: vec2<f32>,
}

struct ProjectedVertex {
    screenX: f32,
    screenY: f32,
    depth: f32,
}

struct VertexInput {
    @location(0) vertexIndex: u32,
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) motion: vec4<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: AtlasUniforms;
@group(1) @binding(0) var<storage, read> projected: array<ProjectedVertex>;
@group(1) @binding(1) var<storage, read> motion: array<vec4<f32>>;
@group(1) @binding(2) var<uniform> partUniforms: PartUniforms;

@vertex
fn main(input: VertexInput) -> VertexOutput {
    let vertex = projected[input.vertexIndex];
    let atlasPosition = vec2<f32>(
        partUniforms.atlasX + vertex.screenX - partUniforms.offsetX,
        partUniforms.atlasY + vertex.screenY - partUniforms.offsetY,
    );
    let clipX = (atlasPosition.x / uniforms.atlasWidth) * 2.0 - 1.0;
    let clipY = 1.0 - (atlasPosition.y / uniforms.atlasHeight) * 2.0;
    var output: VertexOutput;
    output.position = vec4<f32>(clipX, clipY, clamp(vertex.depth * 0.5 + 0.5, 0.0, 1.0), 1.0);
    output.motion = motion[input.vertexIndex];
    return output;
}
                        `,
                    }),
                    entryPoint: 'main',
                    buffers: [
                        {
                            arrayStride: 4,
                            attributes: [
                                { shaderLocation: 0, offset: 0, format: 'uint32' },
                            ],
                        },
                    ],
                },
                fragment: {
                    module: device.createShaderModule({
                        code: `
@fragment
fn main(@location(0) motion: vec4<f32>) -> @location(0) vec4<f32> {
    return motion;
}
                        `,
                    }),
                    entryPoint: 'main',
                    targets: [{ format: MOTION_FORMAT }],
                },
                primitive: {
                    topology: 'triangle-list',
                    cullMode: 'none',
                },
                depthStencil: {
                    format: DEPTH_ATTACHMENT_FORMAT,
                    depthWriteEnabled: true,
                    depthCompare: 'less',
                },
            });
        }

        if (!this.completionPipeline) {
            this.completionPipeline = device.createComputePipeline({
                layout: 'auto',
                compute: {
                    module: device.createShaderModule({
                        code: `
struct Uniforms {
    offsetX: f32,
    offsetY: f32,
    width: f32,
    height: f32,
    atlasX: f32,
    atlasY: f32,
    centerX: f32,
    centerY: f32,
    axisXx: f32,
    axisXy: f32,
    axisYx: f32,
    axisYy: f32,
    extentX: f32,
    extentY: f32,
    padding0: vec2<f32>,
}

@group(0) @binding(0) var maskAtlas: texture_2d<f32>;
@group(0) @binding(1) var rawDepthAtlas: texture_depth_2d;
@group(0) @binding(2) var completedDepthAtlas: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var rawMotionAtlas: texture_2d<f32>;
@group(0) @binding(4) var completedMotionAtlas: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var<uniform> uniforms: Uniforms;

fn clampPixel(x: i32, lower: i32, upper: i32) -> i32 {
    return max(lower, min(upper, x));
}

fn isValid(atlasCoord: vec2<i32>) -> bool {
    return textureLoad(maskAtlas, atlasCoord, 0).r > 0.5;
}

fn sampleRawDepth(atlasCoord: vec2<i32>) -> f32 {
    return textureLoad(rawDepthAtlas, atlasCoord, 0) * 2.0 - 1.0;
}

fn sampleRawMotion(atlasCoord: vec2<i32>) -> vec4<f32> {
    return textureLoad(rawMotionAtlas, atlasCoord, 0);
}

fn isRawMotionValid(atlasCoord: vec2<i32>) -> bool {
    return abs(textureLoad(rawMotionAtlas, atlasCoord, 0).x) < 60000.0;
}

fn screenToAtlasCoord(samplePoint: vec2<f32>) -> vec2<i32> {
    let localX = clampPixel(
        i32(floor(samplePoint.x - uniforms.offsetX)),
        0,
        i32(uniforms.width) - 1,
    );
    let localY = clampPixel(
        i32(floor(samplePoint.y - uniforms.offsetY)),
        0,
        i32(uniforms.height) - 1,
    );
    return vec2<i32>(i32(uniforms.atlasX) + localX, i32(uniforms.atlasY) + localY);
}

fn rayExitDistance(samplePoint: vec2<f32>, direction: vec2<f32>) -> f32 {
    var distanceLimit = 1e20;
    let left = uniforms.offsetX;
    let right = uniforms.offsetX + uniforms.width - 1.0;
    let top = uniforms.offsetY;
    let bottom = uniforms.offsetY + uniforms.height - 1.0;
    if (direction.x > 0.0001) {
        distanceLimit = min(distanceLimit, (right - samplePoint.x) / direction.x);
    }
    if (direction.x < -0.0001) {
        distanceLimit = min(distanceLimit, (left - samplePoint.x) / direction.x);
    }
    if (direction.y > 0.0001) {
        distanceLimit = min(distanceLimit, (bottom - samplePoint.y) / direction.y);
    }
    if (direction.y < -0.0001) {
        distanceLimit = min(distanceLimit, (top - samplePoint.y) / direction.y);
    }
    return max(distanceLimit, 0.0);
}

fn searchDepthAlongDirection(samplePoint: vec2<f32>, direction: vec2<f32>) -> f32 {
    let stepCount = max(1, i32(ceil(rayExitDistance(samplePoint, direction))));
    for (var stepIndex = 0; stepIndex <= stepCount; stepIndex += 1) {
        let queryPoint = samplePoint + direction * f32(stepIndex);
        let queryCoord = screenToAtlasCoord(queryPoint);
        if (isValid(queryCoord)) {
            return sampleRawDepth(queryCoord);
        }
    }

    return 1e20;
}

fn searchMotionAlongDirection(samplePoint: vec2<f32>, direction: vec2<f32>) -> vec4<f32> {
    let stepCount = max(1, i32(ceil(rayExitDistance(samplePoint, direction))));
    for (var stepIndex = 0; stepIndex <= stepCount; stepIndex += 1) {
        let queryPoint = samplePoint + direction * f32(stepIndex);
        let queryCoord = screenToAtlasCoord(queryPoint);
        if (isRawMotionValid(queryCoord)) {
            return sampleRawMotion(queryCoord);
        }
    }

    return vec4<f32>(0.0);
}

fn seedDirection(samplePoint: vec2<f32>) -> vec2<f32> {
    let seed = vec2<f32>(
        clamp(uniforms.centerX, uniforms.offsetX, uniforms.offsetX + uniforms.width - 1.0),
        clamp(uniforms.centerY, uniforms.offsetY, uniforms.offsetY + uniforms.height - 1.0),
    );
    let delta = seed - samplePoint;
    let deltaLength = length(delta);
    if (deltaLength <= 0.0001) {
        return vec2<f32>(1.0, 0.0);
    }
    return delta / deltaLength;
}

fn searchDepthBidirectional(samplePoint: vec2<f32>) -> f32 {
    let direction = seedDirection(samplePoint);
    let forward = searchDepthAlongDirection(samplePoint, direction);
    if (forward < 1e19) {
        return forward;
    }
    return searchDepthAlongDirection(samplePoint, -direction);
}

fn searchMotionBidirectional(samplePoint: vec2<f32>) -> vec4<f32> {
    let direction = seedDirection(samplePoint);
    let forward = searchMotionAlongDirection(samplePoint, direction);
    if (abs(forward.x) < 60000.0) {
        return forward;
    }
    return searchMotionAlongDirection(samplePoint, -direction);
}

@compute @workgroup_size(${WORKGROUP_SIZE}, ${WORKGROUP_SIZE}, 1)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
    if (f32(globalId.x) >= uniforms.width || f32(globalId.y) >= uniforms.height) {
        return;
    }

    let atlasCoord = vec2<i32>(i32(uniforms.atlasX) + i32(globalId.x), i32(uniforms.atlasY) + i32(globalId.y));
    if (isValid(atlasCoord)) {
        textureStore(completedDepthAtlas, atlasCoord, vec4<f32>(sampleRawDepth(atlasCoord), 0.0, 0.0, 0.0));
    }
    if (isRawMotionValid(atlasCoord)) {
        textureStore(completedMotionAtlas, atlasCoord, sampleRawMotion(atlasCoord));
        return;
    }

    let samplePoint = vec2<f32>(
        uniforms.offsetX + f32(globalId.x) + 0.5,
        uniforms.offsetY + f32(globalId.y) + 0.5
    );
    let completedMotion = searchMotionBidirectional(samplePoint);
    textureStore(
        completedDepthAtlas,
        atlasCoord,
        vec4<f32>(searchDepthBidirectional(samplePoint), 0.0, 0.0, 0.0),
    );
    textureStore(
        completedMotionAtlas,
        atlasCoord,
        completedMotion,
    );
}
                    `,
                    }),
                    entryPoint: 'main',
                },
            });
            this.completionBindGroupLayout = this.completionPipeline.getBindGroupLayout(0);
        }
    }

    private ensureAtlasResources(device: GPUDeviceLike, atlasWidth: number, atlasHeight: number) {
        if (
            this.maskTexture &&
            this.sharedChainMaskTexture &&
            this.rawDepthTexture &&
            this.completedDepthTexture &&
            this.rawMotionTexture &&
            this.completedMotionTexture &&
            this.atlasWidth === atlasWidth &&
            this.atlasHeight === atlasHeight
        ) {
            return;
        }

        this.maskTexture?.destroy();
        this.sharedChainMaskTexture?.destroy();
        this.rawDepthTexture?.destroy();
        this.completedDepthTexture?.destroy();
        this.rawMotionTexture?.destroy();
        this.completedMotionTexture?.destroy();

        this.maskTexture = device.createTexture({
            size: { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
            format: MASK_FORMAT,
            usage: GPUTextureUsageRenderAttachment | GPUTextureUsageTextureBinding | GPUTextureUsageCopySrc,
        });
        this.sharedChainMaskTexture = device.createTexture({
            size: { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
            format: SHARED_CHAIN_MASK_FORMAT,
            usage: GPUTextureUsageRenderAttachment | GPUTextureUsageCopySrc,
        });
        this.rawDepthTexture = device.createTexture({
            size: { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
            format: DEPTH_ATTACHMENT_FORMAT,
            usage: GPUTextureUsageRenderAttachment | GPUTextureUsageTextureBinding,
        });
        this.rawMotionTexture = device.createTexture({
            size: { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
            format: MOTION_FORMAT,
            usage: GPUTextureUsageRenderAttachment | GPUTextureUsageTextureBinding,
        });
        this.completedDepthTexture = device.createTexture({
            size: { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
            format: COMPLETED_DEPTH_FORMAT,
            usage: GPUTextureUsageStorageBinding | GPUTextureUsageTextureBinding,
        });
        this.completedMotionTexture = device.createTexture({
            size: { width: atlasWidth, height: atlasHeight, depthOrArrayLayers: 1 },
            format: MOTION_FORMAT,
            usage: GPUTextureUsageStorageBinding | GPUTextureUsageTextureBinding | GPUTextureUsageCopySrc,
        });
        this.atlasWidth = atlasWidth;
        this.atlasHeight = atlasHeight;
    }

    private updateAtlasUniformBuffer(device: GPUDeviceLike, atlasWidth: number, atlasHeight: number) {
        if (!this.atlasUniformBuffer) {
            this.atlasUniformBuffer = this.createFloatBuffer(
                device,
                new Float32Array([atlasWidth, atlasHeight, 0, 0]),
                GPUBufferUsageUniform | GPUBufferUsageCopyDst,
            );
            return;
        }

        device.queue.writeBuffer(
            this.atlasUniformBuffer,
            0,
            new Float32Array([atlasWidth, atlasHeight, 0, 0]),
        );
    }

    private prepareRequests(requests: RasterizeRequest[]) {
        const atlasMaxWidth = 2048;
        const preparedRequests: PreparedRequest[] = [];
        let cursorX = 0;
        let cursorY = 0;
        let rowHeight = 0;

        requests.forEach((request, sourceIndex) => {
            const staticData = getPartStaticRasterData(request.part);
            const bounds = this.computePartBounds(request.partBounds);
            if (!bounds) {
                return;
            }

            if (cursorX > 0 && cursorX + bounds.width > atlasMaxWidth) {
                cursorX = 0;
                cursorY += rowHeight + ATLAS_PADDING;
                rowHeight = 0;
            }

            preparedRequests.push({
                ...request,
                sourceIndex,
                bounds,
                atlasX: cursorX,
                atlasY: cursorY,
                nearestDepth: request.partBounds.nearestDepth,
                triangleVertexIndices: new Uint32Array(staticData.triangleVertexIndices),
                sharedChainLineIndices: this.buildSharedChainLineIndices(
                    request.part,
                    request.sharedChains,
                ),
            });

            cursorX += bounds.width + ATLAS_PADDING;
            rowHeight = Math.max(rowHeight, bounds.height);
        });

        return preparedRequests;
    }

    private buildSharedChainLineIndices(
        part: ProjectionPartSource,
        sharedChains: ProjectionSharedChain[],
    ) {
        const lineIndices: number[] = [];
        sharedChains.forEach((chain) => {
            if (chain.mesh !== part.mesh) {
                return;
            }
            if (chain.leafIds[0] !== part.leafId && chain.leafIds[1] !== part.leafId) {
                return;
            }
            for (let index = 0; index < chain.vertexIndices.length - 1; index += 1) {
                lineIndices.push(chain.vertexIndices[index], chain.vertexIndices[index + 1]);
            }
        });
        return new Uint32Array(lineIndices);
    }

    private computePartBounds(partBounds: PartProjectionBounds) {
        if (
            !Number.isFinite(partBounds.minX) ||
            !Number.isFinite(partBounds.minY) ||
            !Number.isFinite(partBounds.maxX) ||
            !Number.isFinite(partBounds.maxY)
        ) {
            return null;
        }

        const offsetX = Math.max(0, Math.floor(partBounds.minX) - 2);
        const offsetY = Math.max(0, Math.floor(partBounds.minY) - 2);
        const maxBoundX = Math.ceil(partBounds.maxX) + 2;
        const maxBoundY = Math.ceil(partBounds.maxY) + 2;
        const width = maxBoundX - offsetX;
        const height = maxBoundY - offsetY;
        if (width <= 1 || height <= 1) {
            return null;
        }

        return { width, height, offsetX, offsetY } satisfies PartBounds;
    }

    private extractRasterizedData(
        maskPixels: Uint8Array,
        maskBytesPerRow: number,
        sharedMaskPixels: Uint8Array,
        sharedMaskBytesPerRow: number,
        motionPixels: Uint8Array,
        motionBytesPerRow: number,
        request: PreparedRequest,
        atlasWidth: number,
        atlasHeight: number,
    ) {
        const occupied = new Uint8Array(request.bounds.width * request.bounds.height);
        const coverageCount = new Uint16Array(request.bounds.width * request.bounds.height);
        const sharedChainMask = new Uint8Array(request.bounds.width * request.bounds.height);
        const motion = new Float32Array(request.bounds.width * request.bounds.height * 4);
        const maskWords = new Uint16Array(
            maskPixels.buffer,
            maskPixels.byteOffset,
            Math.floor(maskPixels.byteLength / Uint16Array.BYTES_PER_ELEMENT),
        );
        const maskWordsPerRow = maskBytesPerRow / Uint16Array.BYTES_PER_ELEMENT;
        const coverageLookup = getFloat16CoverageLookup();

        for (let localY = 0; localY < request.bounds.height; localY += 1) {
            const sourceRowOffset = (request.atlasY + localY) * maskWordsPerRow + request.atlasX;
            const targetRowOffset = localY * request.bounds.width;
            for (let localX = 0; localX < request.bounds.width; localX += 1) {
                const targetIndex = targetRowOffset + localX;
                const count = coverageLookup[maskWords[sourceRowOffset + localX]];
                coverageCount[targetIndex] = count;
                if (count === 0) {
                    continue;
                }
                occupied[targetIndex] = 1;
            }
        }

        for (let localY = 0; localY < request.bounds.height; localY += 1) {
            const sourceRowOffset = (request.atlasY + localY) * sharedMaskBytesPerRow + request.atlasX;
            const targetRowOffset = localY * request.bounds.width;
            for (let localX = 0; localX < request.bounds.width; localX += 1) {
                sharedChainMask[targetRowOffset + localX] =
                    sharedMaskPixels[sourceRowOffset + localX] > 0 ? 1 : 0;
            }
        }

        const motionWordsPerRow = motionBytesPerRow / Uint16Array.BYTES_PER_ELEMENT;
        for (let localY = 0; localY < request.bounds.height; localY += 1) {
            const sourceRowOffset = (request.atlasY + localY) * motionWordsPerRow + request.atlasX * 4;
            const targetRowOffset = localY * request.bounds.width * 4;
            for (let localX = 0; localX < request.bounds.width; localX += 1) {
                const sourceOffset = sourceRowOffset + localX * 4;
                const targetOffset = targetRowOffset + localX * 4;
                motion[targetOffset] = readFloat16(motionPixels, sourceOffset * Uint16Array.BYTES_PER_ELEMENT);
                motion[targetOffset + 1] = readFloat16(
                    motionPixels,
                    (sourceOffset + 1) * Uint16Array.BYTES_PER_ELEMENT,
                );
                motion[targetOffset + 2] = readFloat16(
                    motionPixels,
                    (sourceOffset + 2) * Uint16Array.BYTES_PER_ELEMENT,
                );
                motion[targetOffset + 3] = readFloat16(
                    motionPixels,
                    (sourceOffset + 3) * Uint16Array.BYTES_PER_ELEMENT,
                );
            }
        }

        return {
            occupied,
            coverageCount,
            sharedChainMask,
            motion,
            nearestDepth: request.nearestDepth,
            width: request.bounds.width,
            height: request.bounds.height,
            offsetX: request.bounds.offsetX,
            offsetY: request.bounds.offsetY,
            atlasX: request.atlasX,
            atlasY: request.atlasY,
            atlasWidth,
            atlasHeight,
        } satisfies GpuRasterizedPartData;
    }

    private createTimestampProfiler(device: GPUDeviceLike): TimestampProfiler | null {
        if (device.features?.has?.('timestamp-query') !== true || typeof device.createQuerySet !== 'function') {
            return null;
        }

        const queryBufferSize = TIMESTAMP_QUERY_COUNT * BigUint64Array.BYTES_PER_ELEMENT;
        const querySet = device.createQuerySet({ type: 'timestamp', count: TIMESTAMP_QUERY_COUNT });
        const resolveBuffer = device.createBuffer({
            size: queryBufferSize,
            usage: GPUBufferUsageQueryResolve | GPUBufferUsageCopySrc,
        });
        const readbackBuffer = device.createBuffer({
            size: queryBufferSize,
            usage: GPUBufferUsageMapRead | GPUBufferUsageCopyDst,
        });
        return { querySet, resolveBuffer, readbackBuffer };
    }

    private async readTimestampProfiler(timestampProfiler: TimestampProfiler | null) {
        if (!timestampProfiler) {
            return {};
        }

        try {
            await timestampProfiler.readbackBuffer.mapAsync(1);
            const timestamps = new BigUint64Array(timestampProfiler.readbackBuffer.getMappedRange().slice(0));
            timestampProfiler.readbackBuffer.unmap();

            const elapsedMs = (beginIndex: number, endIndex: number) => {
                const begin = timestamps[beginIndex];
                const end = timestamps[endIndex];
                if (end <= begin) {
                    return undefined;
                }
                return Number(end - begin) / 1_000_000;
            };

            return {
                'Step 3.9 GPU: render coverage count atlas': elapsedMs(0, 1),
                'Step 3.10 GPU: render raw depth and motion atlases': elapsedMs(2, 3),
                'Step 3.11 GPU: complete part depth and motion atlases': elapsedMs(4, 5),
                'Step 3.12 GPU: render shared-chain mask atlas': elapsedMs(6, 7),
            };
        } catch {
            return {};
        } finally {
            timestampProfiler.querySet.destroy?.();
            timestampProfiler.resolveBuffer.destroy();
            timestampProfiler.readbackBuffer.destroy();
        }
    }

    private filterPerfValues(values: Record<string, number | undefined>) {
        return Object.fromEntries(
            Object.entries(values).filter(([, value]) => Number.isFinite(value)),
        ) as Record<string, number>;
    }

    private createPartUniforms(request: PreparedRequest, atlasWidth: number, atlasHeight: number) {
        return new Float32Array([
            request.bounds.offsetX,
            request.bounds.offsetY,
            request.atlasX,
            request.atlasY,
            atlasWidth,
            atlasHeight,
            0,
            0,
        ]);
    }

    private createFloatBuffer(device: GPUDeviceLike, data: Float32Array, usage: number) {
        const buffer = device.createBuffer({
            size: data.byteLength,
            usage,
            mappedAtCreation: true,
        });
        new Float32Array(buffer.getMappedRange()).set(data);
        buffer.unmap();
        return buffer;
    }

    private createUintBuffer(device: GPUDeviceLike, data: Uint32Array, usage: number) {
        const buffer = device.createBuffer({
            size: data.byteLength,
            usage,
            mappedAtCreation: true,
        });
        new Uint32Array(buffer.getMappedRange()).set(data);
        buffer.unmap();
        return buffer;
    }

    getDepthAtlasState(): GpuDepthAtlasState | null {
        if (!this.completedDepthTexture || !this.completedMotionTexture) {
            return null;
        }

        return {
            texture: this.completedDepthTexture,
            motionTexture: this.completedMotionTexture,
            width: this.atlasWidth,
            height: this.atlasHeight,
        };
    }
}

let rasterizer: GpuPartRasterizer | null = null;

export const getGpuPartRasterizer = () => {
    rasterizer ??= new GpuPartRasterizer();
    return rasterizer;
};

