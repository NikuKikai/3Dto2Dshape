import * as THREE from 'three';
import type { MeshProjectionCache } from '../../2DRenderShared/types';
import type { ProjectionPartSource } from '../../modelParts';
import { recordPerfSample } from '../../perfLogger';
import { getSharedWebGpuContext } from '../../webgpuShared';

type MeshLike = THREE.Mesh | THREE.SkinnedMesh;

type MeshSnapshot = {
    mesh: MeshLike;
    positions: Float32Array;
    matrixWorld: Float32Array;
    bindMatrix: Float32Array;
    bindMatrixInverse: Float32Array;
    boneMatrices: Float32Array;
};

type GpuRequest = {
    frameId: number;
    viewportWidth: number;
    viewportHeight: number;
    viewProjectionMatrix: Float32Array;
    meshSnapshots: MeshSnapshot[];
    snapshotMs: number;
};

type GPUBufferLike = any;
type GPUBindGroupLike = any;
type GPUComputePipelineLike = any;
type GPUDeviceLike = any;
type GPUQueueLike = any;

type TimestampProfiler = {
    querySet: any;
    resolveBuffer: GPUBufferLike;
    readbackBuffer: GPUBufferLike;
};

type MeshGpuResources = {
    version: number;
    vertexCount: number;
    positionsBuffer: GPUBufferLike;
    uniformsBuffer: GPUBufferLike;
    projectedOutputBuffer: GPUBufferLike;
    projectedReadbackBuffer: GPUBufferLike;
    computeBindGroup: GPUBindGroupLike;
};

export type ProjectionFrameResult = {
    frameId: number;
    width: number;
    height: number;
    getProjectionCache: (mesh: MeshLike) => MeshProjectionCache | null;
};

const WORKGROUP_SIZE = 64;
const FLOATS_PER_PROJECTED_VERTEX = 4;
const FLOATS_PER_UNIFORMS = 16 * 4 + 4;
const FLOATS_PER_MAT4 = 16;
const GPUBufferUsageMapRead = 0x0001;
const GPUBufferUsageCopySrc = 0x0004;
const GPUBufferUsageCopyDst = 0x0008;
const GPUBufferUsageUniform = 0x0040;
const GPUBufferUsageStorage = 0x0080;
const GPUBufferUsageQueryResolve = 0x0200;
const TIMESTAMP_QUERY_COUNT = 2;

const flattenMatrix4 = (matrix: THREE.Matrix4) => matrix.elements.slice();

const toUniqueMeshes = (parts: ProjectionPartSource[]) => {
    const unique = new Set<MeshLike>();
    parts.forEach((part) => {
        unique.add(part.mesh);
    });
    return [...unique];
};

const toVec4FloatArray = (
    attribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
    fallbackW: number,
) => {
    const data = new Float32Array(attribute.count * 4);
    for (let index = 0; index < attribute.count; index += 1) {
        const offset = index * 4;
        data[offset] = attribute.getX(index);
        data[offset + 1] = attribute.getY(index);
        data[offset + 2] = attribute.itemSize > 2 ? attribute.getZ(index) : 0;
        data[offset + 3] = attribute.itemSize > 3 ? attribute.getW(index) : fallbackW;
    }
    return data;
};

const toVec4UintArray = (
    attribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
) => {
    const data = new Uint32Array(attribute.count * 4);
    for (let index = 0; index < attribute.count; index += 1) {
        const offset = index * 4;
        data[offset] = attribute.getX(index);
        data[offset + 1] = attribute.itemSize > 1 ? attribute.getY(index) : 0;
        data[offset + 2] = attribute.itemSize > 2 ? attribute.getZ(index) : 0;
        data[offset + 3] = attribute.itemSize > 3 ? attribute.getW(index) : 0;
    }
    return data;
};

const createZeroVec4UintArray = (vertexCount: number) => new Uint32Array(vertexCount * 4);
const createZeroVec4FloatArray = (vertexCount: number) => new Float32Array(vertexCount * 4);
const toSkinnedLocalPositions = (mesh: MeshLike) => {
    const positionAttribute = mesh.geometry.getAttribute('position');
    const positions = new Float32Array(positionAttribute.count * 4);
    const vector = new THREE.Vector3();

    for (let vertexIndex = 0; vertexIndex < positionAttribute.count; vertexIndex += 1) {
        vector.fromBufferAttribute(positionAttribute, vertexIndex);
        if (mesh instanceof THREE.SkinnedMesh) {
            mesh.applyBoneTransform(vertexIndex, vector);
        }
        const offset = vertexIndex * 4;
        positions[offset] = vector.x;
        positions[offset + 1] = vector.y;
        positions[offset + 2] = vector.z;
        positions[offset + 3] = 1;
    }

    return positions;
};

class WebGpuProjectionPipeline {
    private devicePromise: Promise<GPUDeviceLike | null> | null = null;
    private device: GPUDeviceLike | null = null;
    private queue: GPUQueueLike | null = null;
    private computePipeline: GPUComputePipelineLike | null = null;
    private computeBindGroupLayout: any = null;
    private resourcesByMesh = new WeakMap<MeshLike, MeshGpuResources>();
    private completedFrames = new Map<number, ProjectionFrameResult>();
    private waitersByFrame = new Map<number, Array<(ready: boolean) => void>>();
    private pendingRequest: GpuRequest | null = null;
    private inFlight = false;

    isSupported() {
        return typeof navigator !== 'undefined' && 'gpu' in navigator;
    }

    requestFrame(
        parts: ProjectionPartSource[],
        camera: THREE.Camera,
        viewportWidth: number,
        viewportHeight: number,
        frameId: number,
    ) {
        if (!this.isSupported() || viewportWidth <= 0 || viewportHeight <= 0 || parts.length === 0) {
            return;
        }

        const meshes = toUniqueMeshes(parts);
        if (meshes.length === 0) {
            return;
        }

        camera.updateMatrixWorld(true);
        const viewProjectionMatrix = new THREE.Matrix4().multiplyMatrices(
            camera.projectionMatrix,
            camera.matrixWorldInverse,
        );

        const snapshotStart = performance.now();
        const meshSnapshots = meshes
            .map((mesh) => {
                const partLeafIds = (
                    mesh.userData as {
                        partLeafIdByMaterialIndex?: string[];
                    }
                ).partLeafIdByMaterialIndex;
                if (!partLeafIds || partLeafIds.length === 0) {
                    return null;
                }

                mesh.updateWorldMatrix(true, false);
                const bindMatrix = mesh instanceof THREE.SkinnedMesh ? mesh.bindMatrix : new THREE.Matrix4();
                const bindMatrixInverse =
                    mesh instanceof THREE.SkinnedMesh ? mesh.bindMatrixInverse : new THREE.Matrix4();

                let boneMatrices = new Float32Array(FLOATS_PER_MAT4);
                boneMatrices.set([
                    1, 0, 0, 0,
                    0, 1, 0, 0,
                    0, 0, 1, 0,
                    0, 0, 0, 1,
                ]);

                if (mesh instanceof THREE.SkinnedMesh) {
                    mesh.skeleton.update();
                    boneMatrices = new Float32Array(mesh.skeleton.boneMatrices);
                }

                if (partLeafIds.length === 0) {
                    return null;
                }

                return {
                    mesh,
                    positions: toSkinnedLocalPositions(mesh),
                    matrixWorld: new Float32Array(flattenMatrix4(mesh.matrixWorld)),
                    bindMatrix: new Float32Array(flattenMatrix4(bindMatrix)),
                    bindMatrixInverse: new Float32Array(flattenMatrix4(bindMatrixInverse)),
                    boneMatrices,
                } satisfies MeshSnapshot;
            })
            .filter((snapshot): snapshot is MeshSnapshot => snapshot !== null);
        const snapshotMs = performance.now() - snapshotStart;

        if (meshSnapshots.length === 0) {
            return;
        }

        if (this.pendingRequest) {
            this.resolveFrameWaiters(this.pendingRequest.frameId, false);
        }

        this.pendingRequest = {
            frameId,
            viewportWidth,
            viewportHeight,
            viewProjectionMatrix: new Float32Array(flattenMatrix4(viewProjectionMatrix)),
            meshSnapshots,
            snapshotMs,
        };

        if (!this.inFlight) {
            void this.processRequests();
        }
    }

    async waitForFrame(frameId: number) {
        if (this.completedFrames.has(frameId)) {
            return true;
        }

        return await new Promise<boolean>((resolve) => {
            const waiters = this.waitersByFrame.get(frameId) ?? [];
            waiters.push(resolve);
            this.waitersByFrame.set(frameId, waiters);
        });
    }

    getFrame(frameId: number) {
        return this.completedFrames.get(frameId) ?? null;
    }

    private async processRequests() {
        if (this.inFlight) {
            return;
        }

        this.inFlight = true;
        while (this.pendingRequest) {
            const request = this.pendingRequest;
            this.pendingRequest = null;
            try {
                await this.runRequest(request);
            } catch (error) {
                console.warn('WebGPU projection frame failed. Falling back to CPU projection path.', error);
                this.resolveFrameWaiters(request.frameId, false);
            }
        }
        this.inFlight = false;
    }

    private async getDevice() {
        if (this.device) {
            return this.device;
        }

        if (!this.devicePromise) {
            this.devicePromise = (async () => {
                const device = await getSharedWebGpuContext().getDevice();
                if (!device) {
                    return null;
                }
                this.device = device;
                this.queue = device.queue;
                this.computePipeline = this.createComputePipeline(device);
                this.computeBindGroupLayout = this.computePipeline.getBindGroupLayout(0);
                return device;
            })();
        }

        return this.devicePromise;
    }

    private createComputePipeline(device: GPUDeviceLike) {
        return device.createComputePipeline({
            layout: 'auto',
            compute: {
                module: device.createShaderModule({
                    code: `
struct Uniforms {
    modelMatrix: mat4x4<f32>,
    viewProjectionMatrix: mat4x4<f32>,
    bindMatrix: mat4x4<f32>,
    bindMatrixInverse: mat4x4<f32>,
    viewport: vec2<f32>,
    vertexCount: u32,
    useSkinning: u32,
}

@group(0) @binding(0) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> projected: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> uniforms: Uniforms;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
    let index = globalId.x;
    if (index >= uniforms.vertexCount) {
        return;
    }

    var localPosition = positions[index];
    let worldPosition = uniforms.modelMatrix * localPosition;
    let clipPosition = uniforms.viewProjectionMatrix * worldPosition;
    let ndc = clipPosition.xyz / clipPosition.www;
    let screenX = (ndc.x + 1.0) * 0.5 * uniforms.viewport.x;
    let screenY = (1.0 - ndc.y) * 0.5 * uniforms.viewport.y;
    projected[index] = vec4<f32>(screenX, screenY, ndc.z, clipPosition.w);
}
                    `,
                }),
                entryPoint: 'main',
            },
        });
    }

    private async runRequest(request: GpuRequest) {
        const totalStart = performance.now();
        const device = await this.getDevice();
        if (!device || !this.queue || !this.computePipeline || !this.computeBindGroupLayout) {
            this.resolveFrameWaiters(request.frameId, false);
            return;
        }

        const prepareGpuStart = performance.now();
        const commandEncoder = device.createCommandEncoder();
        const meshResources: Array<{ mesh: MeshLike; resource: MeshGpuResources; snapshot: MeshSnapshot }> = [];

        request.meshSnapshots.forEach((snapshot) => {
            const resource = this.ensureResources(device, snapshot);
            if (!resource) {
                return;
            }

            this.updateUniforms(
                device,
                resource.uniformsBuffer,
                snapshot,
                request.viewProjectionMatrix,
                request.viewportWidth,
                request.viewportHeight,
                resource.vertexCount,
            );
            device.queue.writeBuffer(resource.positionsBuffer, 0, snapshot.positions);
            meshResources.push({ mesh: snapshot.mesh, resource, snapshot });
        });
        const prepareGpuMs = performance.now() - prepareGpuStart;

        if (meshResources.length === 0) {
            this.resolveFrameWaiters(request.frameId, false);
            return;
        }

        const timestampProfiler = this.createTimestampProfiler(device);
        const encodeStart = performance.now();
        const computePass = commandEncoder.beginComputePass(timestampProfiler
            ? {
                timestampWrites: {
                    querySet: timestampProfiler.querySet,
                    beginningOfPassWriteIndex: 0,
                    endOfPassWriteIndex: 1,
                },
            }
            : undefined);
        computePass.setPipeline(this.computePipeline);
        meshResources.forEach(({ resource }) => {
            computePass.setBindGroup(0, resource.computeBindGroup);
            computePass.dispatchWorkgroups(Math.ceil(resource.vertexCount / WORKGROUP_SIZE));
        });
        computePass.end();

        meshResources.forEach(({ resource }) => {
            commandEncoder.copyBufferToBuffer(
                resource.projectedOutputBuffer,
                0,
                resource.projectedReadbackBuffer,
                0,
                resource.vertexCount * FLOATS_PER_PROJECTED_VERTEX * Float32Array.BYTES_PER_ELEMENT,
            );
        });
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
        this.queue.submit([commandEncoder.finish()]);

        const cachesByMesh = new WeakMap<MeshLike, MeshProjectionCache>();
        await Promise.all(
            meshResources.map(async ({ mesh, resource }) => {
                await resource.projectedReadbackBuffer.mapAsync(1);
                const mapped = resource.projectedReadbackBuffer.getMappedRange();
                const copied = new Float32Array(mapped.slice(0));
                resource.projectedReadbackBuffer.unmap();
                cachesByMesh.set(
                    mesh,
                    this.unpackProjectionCache(
                        copied,
                        resource.vertexCount,
                        request.viewportWidth,
                        request.viewportHeight,
                    ),
                );
            }),
        );
        const gpuPassMs = this.filterPerfValues(await this.readTimestampProfiler(timestampProfiler));
        const submitReadbackMs = performance.now() - submitReadbackStart;

        const finalizeStart = performance.now();
        const result: ProjectionFrameResult = {
            frameId: request.frameId,
            width: request.viewportWidth,
            height: request.viewportHeight,
            getProjectionCache: (mesh) => cachesByMesh.get(mesh) ?? null,
        };
        this.completedFrames.set(request.frameId, result);
        [...this.completedFrames.keys()]
            .filter((frameId) => frameId < request.frameId - 3)
            .forEach((frameId) => {
                this.completedFrames.delete(frameId);
            });

        this.resolveFrameWaiters(request.frameId, true);
        const finalizeMs = performance.now() - finalizeStart;

        const perfValues = this.filterPerfValues({
                'Step 1.1 CPU: collect skinned mesh vertices': request.snapshotMs,
                'Step 1.2 CPU: write projection GPU inputs': prepareGpuMs,
                'Step 1.3 CPU: encode projection dispatch': encodeMs,
                'Step 1.4 CPU/GPU: submit and read projected vertices': submitReadbackMs,
                'Step 1.5 GPU: project vertices': gpuPassMs['gpuProjectVertices'],
                'Step 1.6 CPU: finalize projection frame': finalizeMs,
                'Total: mesh projection': performance.now() - totalStart,
            });
        recordPerfSample({
            label: 'mesh-projection',
            values: perfValues,
        });
    }

    private ensureResources(device: GPUDeviceLike, snapshot: MeshSnapshot) {
        const geometry = snapshot.mesh.geometry;
        const positionAttribute = geometry.getAttribute('position');
        if (!positionAttribute) {
            return null;
        }

        const currentVersion = geometry.version;
        const existing = this.resourcesByMesh.get(snapshot.mesh);
        if (existing && existing.version === currentVersion) {
            return existing;
        }

        existing?.positionsBuffer.destroy();
        existing?.uniformsBuffer.destroy();
        existing?.projectedOutputBuffer.destroy();
        existing?.projectedReadbackBuffer.destroy();

        const vertexCount = positionAttribute.count;
        const positions = toVec4FloatArray(positionAttribute, 1);
        const positionsBuffer = this.createBuffer(device, positions, GPUBufferUsageStorage | GPUBufferUsageCopyDst);
        const uniformsBuffer = device.createBuffer({
            size: FLOATS_PER_UNIFORMS * Float32Array.BYTES_PER_ELEMENT,
            usage: GPUBufferUsageUniform | GPUBufferUsageCopyDst,
        });
        const projectedSize = vertexCount * FLOATS_PER_PROJECTED_VERTEX * Float32Array.BYTES_PER_ELEMENT;
        const projectedOutputBuffer = device.createBuffer({
            size: projectedSize,
            usage: GPUBufferUsageStorage | GPUBufferUsageCopySrc,
        });
        const projectedReadbackBuffer = device.createBuffer({
            size: projectedSize,
            usage: GPUBufferUsageMapRead | GPUBufferUsageCopyDst,
        });

        const computeBindGroup = device.createBindGroup({
            layout: this.computeBindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: positionsBuffer } },
                { binding: 1, resource: { buffer: projectedOutputBuffer } },
                { binding: 2, resource: { buffer: uniformsBuffer } },
            ],
        });

        const resource: MeshGpuResources = {
            version: currentVersion,
            vertexCount,
            positionsBuffer,
            uniformsBuffer,
            projectedOutputBuffer,
            projectedReadbackBuffer,
            computeBindGroup,
        };
        this.resourcesByMesh.set(snapshot.mesh, resource);
        return resource;
    }

    private createBuffer(device: GPUDeviceLike, data: Float32Array | Uint32Array, usage: number) {
        const buffer = device.createBuffer({
            size: data.byteLength,
            usage,
            mappedAtCreation: true,
        });
        const mapped = buffer.getMappedRange();
        if (data instanceof Float32Array) {
            new Float32Array(mapped).set(data);
        } else {
            new Uint32Array(mapped).set(data);
        }
        buffer.unmap();
        return buffer;
    }

    private updateUniforms(
        device: GPUDeviceLike,
        uniformsBuffer: GPUBufferLike,
        snapshot: MeshSnapshot,
        viewProjectionMatrix: Float32Array,
        viewportWidth: number,
        viewportHeight: number,
        vertexCount: number,
    ) {
        const uniforms = new Float32Array(FLOATS_PER_UNIFORMS);
        uniforms.set(snapshot.matrixWorld, 0);
        uniforms.set(viewProjectionMatrix, 16);
        uniforms.set(snapshot.bindMatrix, 32);
        uniforms.set(snapshot.bindMatrixInverse, 48);
        uniforms[64] = viewportWidth;
        uniforms[65] = viewportHeight;
        uniforms[66] = vertexCount;
        uniforms[67] = 0;
        device.queue.writeBuffer(uniformsBuffer, 0, uniforms);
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
            const begin = timestamps[0];
            const end = timestamps[1];
            if (end <= begin) {
                return {};
            }
            return {
                gpuProjectVertices: Number(end - begin) / 1_000_000,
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

    private resolveFrameWaiters(frameId: number, ready: boolean) {
        const waiters = this.waitersByFrame.get(frameId);
        if (!waiters) {
            return;
        }
        waiters.forEach((resolve) => resolve(ready));
        this.waitersByFrame.delete(frameId);
    }

    private unpackProjectionCache(
        data: Float32Array,
        vertexCount: number,
        viewportWidth: number,
        viewportHeight: number,
    ): MeshProjectionCache {
        const screenX = new Float32Array(vertexCount);
        const screenY = new Float32Array(vertexCount);
        const depth = new Float32Array(vertexCount);

        for (let vertexIndex = 0; vertexIndex < vertexCount; vertexIndex += 1) {
            const offset = vertexIndex * FLOATS_PER_PROJECTED_VERTEX;
            screenX[vertexIndex] = data[offset];
            screenY[vertexIndex] = data[offset + 1];
            depth[vertexIndex] = data[offset + 2];
        }

        return {
            width: viewportWidth,
            height: viewportHeight,
            screenX,
            screenY,
            depth,
        };
    }
}

let pipeline: WebGpuProjectionPipeline | null = null;

export const getWebGpuScreenProjector = () => {
    pipeline ??= new WebGpuProjectionPipeline();
    return pipeline;
};
