import * as THREE from 'three';
import type { ProjectionPartSource } from '../../preprocess';
import { getSharedWebGpuContext } from '../../webgpuShared';
import { getCpuScreenProjector as getCpuMeshProjectionImpl } from './cpuProjector';
import {
    getWebGpuScreenProjector as getGpuMeshProjectionImpl,
    type GpuMeshProjection,
    type ProjectionFrameResult,
} from './gpuProjector';

export type { GpuMeshProjection, PartProjectionBounds, ProjectionFrameResult } from './gpuProjector';

type MeshLike = THREE.Mesh | THREE.SkinnedMesh;
type GPUBufferLike = any;
type GPUComputePipelineLike = any;
type GPUDeviceLike = any;

type MeshProjectionStage = {
    isSupported: () => boolean;
    isBusy: () => boolean;
    requestFrame: (
        parts: ProjectionPartSource[],
        camera: THREE.Camera,
        viewportWidth: number,
        viewportHeight: number,
        frameId: number,
    ) => void;
    waitForFrame: (frameId: number) => Promise<boolean>;
    getFrame: (frameId: number) => ProjectionFrameResult | null;
};

const WORKGROUP_SIZE = 64;
const FLOATS_PER_PROJECTED_VERTEX = 3;
const GPUBufferUsageCopyDst = 0x0008;
const GPUBufferUsageCopySrc = 0x0004;
const GPUBufferUsageStorage = 0x0080;

const toUniqueMeshes = (parts: ProjectionPartSource[]) => {
    const meshes = new Set<MeshLike>();
    parts.forEach((part) => {
        meshes.add(part.mesh);
    });
    return [...meshes];
};

class ProjectionMotionStage {
    private devicePromise: Promise<GPUDeviceLike | null> | null = null;
    private motionPipeline: GPUComputePipelineLike | null = null;
    private motionBindGroupLayout: any = null;
    private previousProjectedByMesh = new WeakMap<MeshLike, {
        vertexCount: number;
        projectedBuffer: GPUBufferLike;
        motionBuffer: GPUBufferLike;
    }>();

    async attachMotion(
        frame: ProjectionFrameResult,
        parts: ProjectionPartSource[],
    ): Promise<ProjectionFrameResult> {
        const device = await this.getDevice();
        if (!device) {
            return frame;
        }

        const projectedByMesh = new WeakMap<MeshLike, GpuMeshProjection>();
        const disposables: Array<{ destroy: () => void }> = [];
        const commandEncoder = device.createCommandEncoder();

        toUniqueMeshes(parts).forEach((mesh) => {
            const projected = frame.getGpuProjection(mesh);
            if (!projected) {
                return;
            }

            const projectedByteLength =
                projected.vertexCount * FLOATS_PER_PROJECTED_VERTEX * Float32Array.BYTES_PER_ELEMENT;
            const motionBuffer = device.createBuffer({
                size: projected.vertexCount * 4 * Float32Array.BYTES_PER_ELEMENT,
                usage: GPUBufferUsageStorage | GPUBufferUsageCopyDst | GPUBufferUsageCopySrc,
            });
            const previous = this.ensurePreviousProjectedBuffer(
                device,
                mesh,
                projected.vertexCount,
                projectedByteLength,
            );

            if (previous.hadPrevious) {
                this.encodeMotionCompute(
                    device,
                    commandEncoder,
                    projected.projectedOutputBuffer,
                    previous.projectedBuffer,
                    previous.motionBuffer,
                    motionBuffer,
                    projected.vertexCount,
                );
            } else {
                device.queue.writeBuffer(motionBuffer, 0, new Float32Array(projected.vertexCount * 4));
            }

            commandEncoder.copyBufferToBuffer(
                projected.projectedOutputBuffer,
                0,
                previous.projectedBuffer,
                0,
                projectedByteLength,
            );
            commandEncoder.copyBufferToBuffer(
                motionBuffer,
                0,
                previous.motionBuffer,
                0,
                projected.vertexCount * 4 * Float32Array.BYTES_PER_ELEMENT,
            );

            projectedByMesh.set(mesh, {
                ...projected,
                motionOutputBuffer: motionBuffer,
                hasMotion: previous.hadPrevious,
            });
            disposables.push(motionBuffer);
        });

        device.queue.submit([commandEncoder.finish()]);

        return {
            ...frame,
            getGpuProjection: (mesh) => projectedByMesh.get(mesh) ?? frame.getGpuProjection(mesh),
            dispose: () => {
                disposables.forEach((resource) => resource.destroy());
                frame.dispose();
            },
        };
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
            return {
                projectedBuffer: existing.projectedBuffer,
                motionBuffer: existing.motionBuffer,
                hadPrevious: true,
            };
        }

        existing?.projectedBuffer.destroy();
        existing?.motionBuffer.destroy();
        const projectedBuffer = device.createBuffer({
            size: byteLength,
            usage: GPUBufferUsageStorage | GPUBufferUsageCopyDst,
        });
        const motionBuffer = device.createBuffer({
            size: vertexCount * 4 * Float32Array.BYTES_PER_ELEMENT,
            usage: GPUBufferUsageStorage | GPUBufferUsageCopyDst,
        });
        device.queue.writeBuffer(motionBuffer, 0, new Float32Array(vertexCount * 4));
        this.previousProjectedByMesh.set(mesh, { vertexCount, projectedBuffer, motionBuffer });
        return { projectedBuffer, motionBuffer, hadPrevious: false };
    }

    private encodeMotionCompute(
        device: GPUDeviceLike,
        commandEncoder: any,
        currentBuffer: GPUBufferLike,
        previousBuffer: GPUBufferLike,
        previousMotionBuffer: GPUBufferLike,
        motionBuffer: GPUBufferLike,
        vertexCount: number,
    ) {
        if (!this.motionPipeline) {
            this.motionPipeline = this.createMotionPipeline(device);
            this.motionBindGroupLayout = this.motionPipeline.getBindGroupLayout(0);
        }

        const bindGroup = device.createBindGroup({
            layout: this.motionBindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: currentBuffer } },
                { binding: 1, resource: { buffer: previousBuffer } },
                { binding: 2, resource: { buffer: motionBuffer } },
                { binding: 3, resource: { buffer: previousMotionBuffer } },
            ],
        });
        const pass = commandEncoder.beginComputePass();
        pass.setPipeline(this.motionPipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(vertexCount / WORKGROUP_SIZE));
        pass.end();
    }

    private createMotionPipeline(device: GPUDeviceLike) {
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
@group(0) @binding(2) var<storage, read_write> motion: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> previousMotion: array<vec4<f32>>;

@compute @workgroup_size(${WORKGROUP_SIZE})
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
    let index = globalId.x;
    if (index >= arrayLength(&motion)) {
        return;
    }

    let current = currentProjected[index];
    let previous = previousProjected[index];
    let velocity = vec2<f32>(
        current.screenX - previous.screenX,
        current.screenY - previous.screenY,
    );
    let acceleration = velocity - previousMotion[index].xy;
    motion[index] = vec4<f32>(velocity, acceleration);
}
                    `,
                }),
                entryPoint: 'main',
            },
        });
    }
}

class MeshProjectionStageWithMotion implements MeshProjectionStage {
    private requestedPartsByFrame = new Map<number, ProjectionPartSource[]>();
    private completedFrames = new Map<number, ProjectionFrameResult>();
    private motionStage = new ProjectionMotionStage();

    constructor(private readonly baseStage: MeshProjectionStage) {}

    isSupported() {
        return this.baseStage.isSupported();
    }

    isBusy() {
        return this.baseStage.isBusy();
    }

    requestFrame(
        parts: ProjectionPartSource[],
        camera: THREE.Camera,
        viewportWidth: number,
        viewportHeight: number,
        frameId: number,
    ) {
        this.requestedPartsByFrame.set(frameId, parts);
        this.baseStage.requestFrame(parts, camera, viewportWidth, viewportHeight, frameId);
    }

    async waitForFrame(frameId: number) {
        if (this.completedFrames.has(frameId)) {
            return true;
        }

        const ready = await this.baseStage.waitForFrame(frameId);
        if (!ready) {
            this.requestedPartsByFrame.delete(frameId);
            return false;
        }

        const frame = this.baseStage.getFrame(frameId);
        const parts = this.requestedPartsByFrame.get(frameId);
        this.requestedPartsByFrame.delete(frameId);
        if (!frame || !parts) {
            return false;
        }

        const frameWithMotion = await this.motionStage.attachMotion(frame, parts);
        this.completedFrames.set(frameId, frameWithMotion);
        [...this.completedFrames.keys()]
            .filter((completedFrameId) => completedFrameId < frameId - 3)
            .forEach((completedFrameId) => {
                this.completedFrames.get(completedFrameId)?.dispose();
                this.completedFrames.delete(completedFrameId);
            });
        return true;
    }

    getFrame(frameId: number) {
        return this.completedFrames.get(frameId) ?? null;
    }
}

let cpuStage: MeshProjectionStage | null = null;
let gpuStage: MeshProjectionStage | null = null;

export const getCpuScreenProjector = () => {
    cpuStage ??= new MeshProjectionStageWithMotion(getCpuMeshProjectionImpl());
    return cpuStage;
};

export const getWebGpuScreenProjector = () => {
    gpuStage ??= new MeshProjectionStageWithMotion(getGpuMeshProjectionImpl());
    return gpuStage;
};

