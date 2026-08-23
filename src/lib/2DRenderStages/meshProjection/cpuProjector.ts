import * as THREE from 'three';
import type { MeshProjectionCache } from '../../2DRenderShared/types';
import type { ProjectionPartSource } from '../../modelParts';
import { recordPerfSample } from '../../perfLogger';
import { getSharedWebGpuContext } from '../../webgpuShared';
import type { GpuMeshProjection, PartProjectionBounds, ProjectionFrameResult } from './projector';

type MeshLike = THREE.Mesh | THREE.SkinnedMesh;
type GPUBufferLike = any;
type GPUComputePipelineLike = any;
type GPUDeviceLike = any;

const FLOATS_PER_PROJECTED_VERTEX = 3;
const WORKGROUP_SIZE = 64;
const GPUBufferUsageCopySrc = 0x0004;
const GPUBufferUsageCopyDst = 0x0008;
const GPUBufferUsageStorage = 0x0080;

const flattenMatrix4 = (matrix: THREE.Matrix4) => new Float32Array(matrix.elements);

const toUniqueMeshes = (parts: ProjectionPartSource[]) => {
    const unique = new Set<MeshLike>();
    parts.forEach((part) => {
        unique.add(part.mesh);
    });
    return [...unique];
};

const projectMeshVertices = (
    mesh: MeshLike,
    viewProjectionMatrix: THREE.Matrix4,
    viewportWidth: number,
    viewportHeight: number,
) => {
    const positionAttribute = mesh.geometry.getAttribute('position');
    const vertexCount = positionAttribute.count;
    const screenX = new Float32Array(vertexCount);
    const screenY = new Float32Array(vertexCount);
    const depth = new Float32Array(vertexCount);
    const packed = new Float32Array(vertexCount * FLOATS_PER_PROJECTED_VERTEX);
    const localPosition = new THREE.Vector3();
    const worldPosition = new THREE.Vector3();
    const clipPosition = new THREE.Vector4();
    const worldMatrix = mesh.matrixWorld;

    mesh.updateWorldMatrix(true, false);
    if (mesh instanceof THREE.SkinnedMesh) {
        mesh.skeleton.update();
    }

    for (let vertexIndex = 0; vertexIndex < vertexCount; vertexIndex += 1) {
        localPosition.fromBufferAttribute(positionAttribute, vertexIndex);
        if (mesh instanceof THREE.SkinnedMesh) {
            mesh.applyBoneTransform(vertexIndex, localPosition);
        }
        worldPosition.copy(localPosition).applyMatrix4(worldMatrix);
        clipPosition.set(worldPosition.x, worldPosition.y, worldPosition.z, 1).applyMatrix4(viewProjectionMatrix);

        const invW = clipPosition.w === 0 ? 0 : 1 / clipPosition.w;
        const ndcX = clipPosition.x * invW;
        const ndcY = clipPosition.y * invW;
        const ndcZ = clipPosition.z * invW;
        const x = (ndcX + 1) * 0.5 * viewportWidth;
        const y = (1 - ndcY) * 0.5 * viewportHeight;
        const offset = vertexIndex * FLOATS_PER_PROJECTED_VERTEX;

        screenX[vertexIndex] = x;
        screenY[vertexIndex] = y;
        depth[vertexIndex] = ndcZ;
        packed[offset] = x;
        packed[offset + 1] = y;
        packed[offset + 2] = ndcZ;
    }

    return {
        cache: {
            width: viewportWidth,
            height: viewportHeight,
            screenX,
            screenY,
            depth,
        } satisfies MeshProjectionCache,
        packed,
        vertexCount,
    };
};

const computePartBounds = (
    part: ProjectionPartSource,
    cache: MeshProjectionCache,
): PartProjectionBounds | null => {
    let minX = Number.POSITIVE_INFINITY;
    let minY = Number.POSITIVE_INFINITY;
    let maxX = Number.NEGATIVE_INFINITY;
    let maxY = Number.NEGATIVE_INFINITY;
    let nearestDepth = Number.POSITIVE_INFINITY;

    part.triangles.forEach((triangle) => {
        triangle.vertexIndices.forEach((vertexIndex) => {
            const x = cache.screenX[vertexIndex];
            const y = cache.screenY[vertexIndex];
            const z = cache.depth[vertexIndex];
            if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
                return;
            }
            minX = Math.min(minX, x);
            minY = Math.min(minY, y);
            maxX = Math.max(maxX, x);
            maxY = Math.max(maxY, y);
            nearestDepth = Math.min(nearestDepth, z);
        });
    });

    if (
        !Number.isFinite(minX) ||
        !Number.isFinite(minY) ||
        !Number.isFinite(maxX) ||
        !Number.isFinite(maxY)
    ) {
        return null;
    }

    return { minX, minY, maxX, maxY, nearestDepth };
};

class CpuMeshProjectionPipeline {
    private devicePromise: Promise<GPUDeviceLike | null> | null = null;
    private completedFrames = new Map<number, ProjectionFrameResult>();
    private waitersByFrame = new Map<number, Array<(ready: boolean) => void>>();
    private droppedFrames = new Set<number>();
    private previousProjectedByMesh = new WeakMap<MeshLike, { vertexCount: number; buffer: GPUBufferLike }>();
    private velocityPipeline: GPUComputePipelineLike | null = null;
    private velocityBindGroupLayout: any = null;
    private inFlight = false;

    isSupported() {
        return typeof navigator !== 'undefined' && 'gpu' in navigator;
    }

    isBusy() {
        return this.inFlight;
    }

    requestFrame(
        parts: ProjectionPartSource[],
        camera: THREE.Camera,
        viewportWidth: number,
        viewportHeight: number,
        frameId: number,
    ) {
        if (this.isBusy() || !this.isSupported() || viewportWidth <= 0 || viewportHeight <= 0 || parts.length === 0) {
            this.markFrameDropped(frameId);
            return;
        }

        this.inFlight = true;
        void this.runRequest(parts, camera, viewportWidth, viewportHeight, frameId);
    }

    async waitForFrame(frameId: number) {
        if (this.completedFrames.has(frameId)) {
            return true;
        }
        if (this.droppedFrames.has(frameId)) {
            this.droppedFrames.delete(frameId);
            return false;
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

    private async runRequest(
        parts: ProjectionPartSource[],
        camera: THREE.Camera,
        viewportWidth: number,
        viewportHeight: number,
        frameId: number,
    ) {
        const totalStart = performance.now();
        try {
            const deviceStart = performance.now();
            const device = await this.getDevice();
            const deviceMs = performance.now() - deviceStart;
            if (!device) {
                this.resolveFrameWaiters(frameId, false);
                return;
            }

            camera.updateMatrixWorld(true);
            const viewProjectionMatrix = new THREE.Matrix4().multiplyMatrices(
                camera.projectionMatrix,
                camera.matrixWorldInverse,
            );

            const projectStart = performance.now();
            const meshes = toUniqueMeshes(parts);
            const cacheByMesh = new WeakMap<MeshLike, MeshProjectionCache>();
            const projectionByMesh = new WeakMap<MeshLike, GpuMeshProjection>();
            const disposables: Array<{ destroy: () => void }> = [];
            const commandEncoder = device.createCommandEncoder();
            let velocityBuildMs = 0;

            meshes.forEach((mesh) => {
                const projected = projectMeshVertices(mesh, viewProjectionMatrix, viewportWidth, viewportHeight);
                cacheByMesh.set(mesh, projected.cache);

                const buffer = device.createBuffer({
                    size: projected.packed.byteLength,
                    usage: GPUBufferUsageStorage | GPUBufferUsageCopySrc | GPUBufferUsageCopyDst,
                });
                device.queue.writeBuffer(buffer, 0, projected.packed);
                const velocityBuffer = device.createBuffer({
                    size: projected.vertexCount * 2 * Float32Array.BYTES_PER_ELEMENT,
                    usage: GPUBufferUsageStorage | GPUBufferUsageCopyDst,
                });
                const velocityStart = performance.now();
                const previous = this.ensurePreviousProjectedBuffer(
                    device,
                    mesh,
                    projected.vertexCount,
                    projected.packed.byteLength,
                );
                const hasVelocity = previous.hadPrevious;
                if (hasVelocity) {
                    this.encodeVelocityCompute(
                        device,
                        commandEncoder,
                        buffer,
                        previous.buffer,
                        velocityBuffer,
                        projected.vertexCount,
                    );
                } else {
                    device.queue.writeBuffer(velocityBuffer, 0, new Float32Array(projected.vertexCount * 2));
                }
                commandEncoder.copyBufferToBuffer(
                    buffer,
                    0,
                    previous.buffer,
                    0,
                    projected.packed.byteLength,
                );
                velocityBuildMs += performance.now() - velocityStart;
                projectionByMesh.set(mesh, {
                    projectedOutputBuffer: buffer,
                    velocityOutputBuffer: velocityBuffer,
                    hasVelocity,
                    vertexCount: projected.vertexCount,
                });
                disposables.push(buffer, velocityBuffer);
            });
            const projectMs = performance.now() - projectStart;
            device.queue.submit([commandEncoder.finish()]);

            const boundsStart = performance.now();
            const boundsByPart = new Map<string, PartProjectionBounds>();
            parts.forEach((part) => {
                const cache = cacheByMesh.get(part.mesh);
                if (!cache) {
                    return;
                }
                const bounds = computePartBounds(part, cache);
                if (bounds) {
                    boundsByPart.set(part.leafId, bounds);
                }
            });
            const boundsMs = performance.now() - boundsStart;

            const finalizeStart = performance.now();
            const result: ProjectionFrameResult = {
                frameId,
                width: viewportWidth,
                height: viewportHeight,
                viewProjectionMatrix: flattenMatrix4(viewProjectionMatrix),
                getProjectionCache: (mesh) => cacheByMesh.get(mesh) ?? null,
                getGpuProjection: (mesh) => projectionByMesh.get(mesh) ?? null,
                getPartBounds: (leafId) => boundsByPart.get(leafId) ?? null,
                dispose: () => {
                    disposables.forEach((resource) => resource.destroy());
                },
            };
            this.completedFrames.set(frameId, result);
            [...this.completedFrames.keys()]
                .filter((completedFrameId) => completedFrameId < frameId - 3)
                .forEach((completedFrameId) => {
                    this.completedFrames.get(completedFrameId)?.dispose();
                    this.completedFrames.delete(completedFrameId);
                });
            this.resolveFrameWaiters(frameId, true);
            const finalizeMs = performance.now() - finalizeStart;

            recordPerfSample({
                label: 'mesh-projection',
                values: {
                    'Step 1.1 CPU/GPU: get WebGPU device': deviceMs,
                    'Step 1.2 CPU: project skinned mesh vertices': projectMs,
                    'Step 1.3 CPU/GPU: compute screen velocity': velocityBuildMs,
                    'Step 1.4 CPU: reduce part bounds': boundsMs,
                    'Step 1.5 CPU: finalize projection frame': finalizeMs,
                    'Total: mesh projection': performance.now() - totalStart,
                },
            });
        } catch (error) {
            console.warn('CPU mesh projection frame failed.', error);
            this.resolveFrameWaiters(frameId, false);
        } finally {
            this.inFlight = false;
        }
    }

    private async getDevice() {
        this.devicePromise ??= getSharedWebGpuContext().getDevice();
        return this.devicePromise;
    }

    private ensurePreviousProjectedBuffer(
        device: GPUDeviceLike,
        mesh: MeshLike,
        vertexCount: number,
        byteLength: number,
    ) {
        const existing = this.previousProjectedByMesh.get(mesh);
        if (existing && existing.vertexCount === vertexCount) {
            return { buffer: existing.buffer, hadPrevious: true };
        }

        existing?.buffer.destroy();
        const buffer = device.createBuffer({
            size: byteLength,
            usage: GPUBufferUsageStorage | GPUBufferUsageCopyDst,
        });
        this.previousProjectedByMesh.set(mesh, { vertexCount, buffer });
        return { buffer, hadPrevious: false };
    }

    private encodeVelocityCompute(
        device: GPUDeviceLike,
        commandEncoder: any,
        currentBuffer: GPUBufferLike,
        previousBuffer: GPUBufferLike,
        velocityBuffer: GPUBufferLike,
        vertexCount: number,
    ) {
        if (!this.velocityPipeline) {
            this.velocityPipeline = this.createVelocityPipeline(device);
            this.velocityBindGroupLayout = this.velocityPipeline.getBindGroupLayout(0);
        }

        const bindGroup = device.createBindGroup({
            layout: this.velocityBindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: currentBuffer } },
                { binding: 1, resource: { buffer: previousBuffer } },
                { binding: 2, resource: { buffer: velocityBuffer } },
            ],
        });
        const pass = commandEncoder.beginComputePass();
        pass.setPipeline(this.velocityPipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(vertexCount / WORKGROUP_SIZE));
        pass.end();
    }

    private createVelocityPipeline(device: GPUDeviceLike) {
        return device.createComputePipeline({
            layout: 'auto',
            compute: {
                module: device.createShaderModule({
                    code: `
struct ProjectedVertex {
    screenX: f32,
    screenY: f32,
    depth: f32,
}

@group(0) @binding(0) var<storage, read> currentProjected: array<ProjectedVertex>;
@group(0) @binding(1) var<storage, read> previousProjected: array<ProjectedVertex>;
@group(0) @binding(2) var<storage, read_write> velocity: array<vec2<f32>>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
    let index = globalId.x;
    if (index >= arrayLength(&velocity)) {
        return;
    }

    let current = currentProjected[index];
    let previous = previousProjected[index];
    velocity[index] = vec2<f32>(
        current.screenX - previous.screenX,
        current.screenY - previous.screenY,
    );
}
                    `,
                }),
                entryPoint: 'main',
            },
        });
    }

    private resolveFrameWaiters(frameId: number, ready: boolean) {
        const waiters = this.waitersByFrame.get(frameId);
        if (!waiters) {
            return;
        }
        waiters.forEach((resolve) => resolve(ready));
        this.waitersByFrame.delete(frameId);
    }

    private markFrameDropped(frameId: number) {
        this.droppedFrames.add(frameId);
        this.resolveFrameWaiters(frameId, false);

        if (this.droppedFrames.size > 120) {
            const sortedFrameIds = [...this.droppedFrames].sort((a, b) => a - b);
            sortedFrameIds.slice(0, this.droppedFrames.size - 120).forEach((oldFrameId) => {
                this.droppedFrames.delete(oldFrameId);
            });
        }
    }
}

let pipeline: CpuMeshProjectionPipeline | null = null;

export const getCpuScreenProjector = () => {
    pipeline ??= new CpuMeshProjectionPipeline();
    return pipeline;
};
