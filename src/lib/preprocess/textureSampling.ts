import * as THREE from 'three';
import type { TriangleSampleDebugInfo } from './types';

const TRIANGLE_INTERIOR_SAMPLE_BARYCENTRICS: Array<[number, number, number]> = [
    [0.6, 0.2, 0.2],
    [0.2, 0.6, 0.2],
    [0.2, 0.2, 0.6],
    [0.34, 0.33, 0.33],
];
const texturePixelReaderCache = new WeakMap<
    THREE.Texture,
    ((u: number, v: number) => { r: number; g: number; b: number; a: number }) | null
>();

const colorKeyFromRgb = (r: number, g: number, b: number) =>
    [r, g, b]
        .map((channel) => Math.max(0, Math.min(255, Math.round(channel))).toString(16).padStart(2, '0'))
        .join('');

const colorLabelFromKey = (key: string) => `#${key.toUpperCase()}`;
const colorLabelFromColor = (color: THREE.Color) =>
    colorLabelFromKey(
        colorKeyFromRgb(
            Math.round(color.r * 255),
            Math.round(color.g * 255),
            Math.round(color.b * 255),
        ),
    );

const getPositionKey = (
    positionAttribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
    vertexIndex: number,
) => {
    const x = Math.round(positionAttribute.getX(vertexIndex) / POSITION_KEY_EPSILON);
    const y = Math.round(positionAttribute.getY(vertexIndex) / POSITION_KEY_EPSILON);
    const z = Math.round(positionAttribute.getZ(vertexIndex) / POSITION_KEY_EPSILON);
    return `${x},${y},${z}`;
};

const colorDistance = (left: [number, number, number], right: [number, number, number]) => {
    const dr = left[0] - right[0];
    const dg = left[1] - right[1];
    const db = left[2] - right[2];
    return Math.sqrt(dr * dr + dg * dg + db * db);
};

const averageRgb = (samples: Array<[number, number, number]>): [number, number, number] => {
    if (samples.length === 0) {
        return [255, 255, 255];
    }

    const totals = samples.reduce(
        (accumulator, sample) => [
            accumulator[0] + sample[0],
            accumulator[1] + sample[1],
            accumulator[2] + sample[2],
        ],
        [0, 0, 0] as [number, number, number],
    );

    return [
        Math.round(totals[0] / samples.length),
        Math.round(totals[1] / samples.length),
        Math.round(totals[2] / samples.length),
    ];
};

const rgbToHex = (rgb: [number, number, number]) => colorLabelFromKey(colorKeyFromRgb(...rgb));

const getOrderedEdgeKey = (left: string, right: string) =>
    left < right ? `${left}|${right}` : `${right}|${left}`;

const getTriangleSampleUvs = (
    uvAttribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute,
    vertexIndices: [number, number, number],
) => {
    const triangleUvs: [[number, number], [number, number], [number, number]] = [
        [uvAttribute.getX(vertexIndices[0]), uvAttribute.getY(vertexIndices[0])],
        [uvAttribute.getX(vertexIndices[1]), uvAttribute.getY(vertexIndices[1])],
        [uvAttribute.getX(vertexIndices[2]), uvAttribute.getY(vertexIndices[2])],
    ];

    return TRIANGLE_INTERIOR_SAMPLE_BARYCENTRICS.map(([wa, wb, wc]) => {
        const u = triangleUvs[0][0] * wa + triangleUvs[1][0] * wb + triangleUvs[2][0] * wc;
        const v = triangleUvs[0][1] * wa + triangleUvs[1][1] * wb + triangleUvs[2][1] * wc;
        return new THREE.Vector2(u, v);
    });
};


const getTextureDebugInfo = (texture: THREE.Texture | null | undefined) => {
    if (!texture) {
        return {
            mapPresent: false,
            mapKind: 'none',
            mapFileName: null,
            imageWidth: null,
            imageHeight: null,
        };
    }

    const mapFileName =
        ((texture as THREE.Texture & { userData?: { MMD?: { mapFileName?: string } } }).userData?.MMD
            ?.mapFileName as string | undefined) ?? null;

    const sourceData = texture.source?.data as
        | {
            data?: ArrayLike<number>;
            width?: number;
            height?: number;
            constructor?: { name?: string };
        }
        | undefined;
    const image = texture.image as
        | {
            data?: ArrayLike<number>;
            width?: number;
            height?: number;
            constructor?: { name?: string };
        }
        | undefined;

    if (sourceData?.data && typeof sourceData.width === 'number' && typeof sourceData.height === 'number') {
        return {
            mapPresent: true,
            mapKind: `source:${sourceData.constructor?.name ?? 'data'}`,
            mapFileName,
            imageWidth: sourceData.width,
            imageHeight: sourceData.height,
        };
    }

    if (image?.data && typeof image.width === 'number' && typeof image.height === 'number') {
        return {
            mapPresent: true,
            mapKind: `image:${image.constructor?.name ?? 'data'}`,
            mapFileName,
            imageWidth: image.width,
            imageHeight: image.height,
        };
    }

    if (image && typeof image.width === 'number' && typeof image.height === 'number') {
        return {
            mapPresent: true,
            mapKind: image.constructor?.name ?? 'image',
            mapFileName,
            imageWidth: image.width,
            imageHeight: image.height,
        };
    }

    return {
        mapPresent: true,
        mapKind: 'unknown',
        mapFileName,
        imageWidth: null,
        imageHeight: null,
    };
};

const getGeometryGroups = (geometry: THREE.BufferGeometry, materialCount: number): GeometryGroup[] => {
    if (geometry.groups.length > 0) {
        return geometry.groups
            .filter((group) => group.materialIndex !== undefined && group.materialIndex >= 0)
            .map((group) => ({
                start: group.start,
                count: group.count,
                materialIndex: group.materialIndex as number,
            }));
    }

    const fallbackCount = geometry.index ? geometry.index.count : geometry.getAttribute('position').count;
    return materialCount > 0
        ? [
            {
                start: 0,
                count: fallbackCount,
                materialIndex: 0,
            },
        ]
        : [];
};

const ensureIndexedGeometry = (geometry: THREE.BufferGeometry) => {
    if (geometry.index) {
        return geometry;
    }

    const indexedGeometry = geometry.clone();
    const position = geometry.getAttribute('position');
    const indices = Array.from({ length: position.count }, (_, index) => index);
    indexedGeometry.setIndex(indices);
    return indexedGeometry;
};

const getTexturePixelReader = (texture: THREE.Texture | null | undefined) => {
    if (!texture || !texture.image) {
        return null;
    }

    if (texturePixelReaderCache.has(texture)) {
        return texturePixelReaderCache.get(texture) ?? null;
    }

    const dataTextureLikeImage =
        (texture.source?.data as {
            data?: ArrayLike<number>;
            width?: number;
            height?: number;
        } | null | undefined) ??
        (texture.image as {
            data?: ArrayLike<number>;
            width?: number;
            height?: number;
        });

    if (
        dataTextureLikeImage?.data &&
        typeof dataTextureLikeImage.width === 'number' &&
        typeof dataTextureLikeImage.height === 'number'
    ) {
        const { data, width, height } = dataTextureLikeImage;
        const stride = Math.max(3, Math.round(data.length / (width * height)));

        const reader = (u: number, v: number) => {
            const x = Math.min(width - 1, Math.max(0, Math.round(u * (width - 1))));
            const y = Math.min(height - 1, Math.max(0, Math.round(v * (height - 1))));
            const offset = (y * width + x) * stride;
            return {
                r: Number(data[offset] ?? 255),
                g: Number(data[offset + 1] ?? data[offset] ?? 255),
                b: Number(data[offset + 2] ?? data[offset] ?? 255),
                a: Number(data[offset + 3] ?? 255),
            };
        };
        texturePixelReaderCache.set(texture, reader);
        return reader;
    }

    if (texture.image instanceof ImageData) {
        const { data, width, height } = texture.image;
        const reader = (u: number, v: number) => {
            const x = Math.min(width - 1, Math.max(0, Math.round(u * (width - 1))));
            const y = Math.min(height - 1, Math.max(0, Math.round(v * (height - 1))));
            const offset = (y * width + x) * 4;
            return {
                r: data[offset],
                g: data[offset + 1],
                b: data[offset + 2],
                a: data[offset + 3],
            };
        };
        texturePixelReaderCache.set(texture, reader);
        return reader;
    }

    if (texture.image instanceof HTMLCanvasElement) {
        const context = texture.image.getContext('2d');
        if (!context) {
            texturePixelReaderCache.set(texture, null);
            return null;
        }
        const { width, height } = texture.image;
        const imageData = context.getImageData(0, 0, width, height).data;
        const reader = (u: number, v: number) => {
            const x = Math.min(width - 1, Math.max(0, Math.round(u * (width - 1))));
            const y = Math.min(height - 1, Math.max(0, Math.round(v * (height - 1))));
            const offset = (y * width + x) * 4;
            return {
                r: imageData[offset],
                g: imageData[offset + 1],
                b: imageData[offset + 2],
                a: imageData[offset + 3],
            };
        };
        texturePixelReaderCache.set(texture, reader);
        return reader;
    }

    if (
        texture.image instanceof HTMLImageElement ||
        texture.image instanceof ImageBitmap ||
        texture.image instanceof OffscreenCanvas
    ) {
        const canvas = document.createElement('canvas');
        const width = texture.image.width;
        const height = texture.image.height;
        canvas.width = width;
        canvas.height = height;
        const context = canvas.getContext('2d');
        if (!context) {
            texturePixelReaderCache.set(texture, null);
            return null;
        }
        context.drawImage(texture.image, 0, 0, width, height);
        const imageData = context.getImageData(0, 0, width, height).data;
        const reader = (u: number, v: number) => {
            const x = Math.min(width - 1, Math.max(0, Math.round(u * (width - 1))));
            const y = Math.min(height - 1, Math.max(0, Math.round(v * (height - 1))));
            const offset = (y * width + x) * 4;
            return {
                r: imageData[offset],
                g: imageData[offset + 1],
                b: imageData[offset + 2],
                a: imageData[offset + 3],
            };
        };
        texturePixelReaderCache.set(texture, reader);
        return reader;
    }

    texturePixelReaderCache.set(texture, null);
    return null;
};

export const areModelTexturesReady = (root: THREE.Object3D) => {
    let ready = true;

    root.traverse((node) => {
        if (!(node instanceof THREE.Mesh || node instanceof THREE.SkinnedMesh)) {
            return;
        }

        const materials = Array.isArray(node.material) ? node.material : [node.material];
        materials.forEach((material) => {
            const texturedMaterial = material as THREE.Material & {
                map?: THREE.Texture | null;
            };
            const map = texturedMaterial.map;
            if (!map) {
                return;
            }

            const image = ((map.source?.data as
                | {
                    complete?: boolean;
                    width?: number;
                    height?: number;
                    data?: ArrayLike<number>;
                }
                | undefined) ??
                (map.image as
                    | {
                        complete?: boolean;
                        width?: number;
                        height?: number;
                        data?: ArrayLike<number>;
                    }
                    | undefined));

            if (!image) {
                ready = false;
                return;
            }

            if (
                image.data &&
                typeof image.width === 'number' &&
                typeof image.height === 'number' &&
                image.width > 1 &&
                image.height > 1
            ) {
                return;
            }

            if (typeof image.complete === 'boolean' && !image.complete) {
                ready = false;
                return;
            }

            if (!image.width || !image.height) {
                ready = false;
                return;
            }

            if (image.width <= 1 && image.height <= 1) {
                ready = false;
            }
        });
    });

    return ready;
};

const getTriangleColor = (
    uvAttribute: THREE.BufferAttribute | THREE.InterleavedBufferAttribute | undefined,
    material: THREE.Material,
    vertexIndices: [number, number, number],
) => {
    const texturedMaterial = material as THREE.Material & {
        map?: THREE.Texture | null;
        color?: THREE.Color;
    };
    const textureReader = getTexturePixelReader(texturedMaterial.map);
    const materialColor = texturedMaterial.color?.clone() ?? new THREE.Color(1, 1, 1);

    if (uvAttribute && textureReader) {
        const rgb = averageRgb(
            getTriangleSampleUvs(uvAttribute, vertexIndices).map((uv) => {
                texturedMaterial.map?.transformUv(uv);
                const sampled = textureReader(uv.x, uv.y);
                return [
                    Math.round((sampled.r / 255) * materialColor.r * 255),
                    Math.round((sampled.g / 255) * materialColor.g * 255),
                    Math.round((sampled.b / 255) * materialColor.b * 255),
                ] as [number, number, number];
            }),
        );
        return { rgb, label: colorLabelFromKey(colorKeyFromRgb(...rgb)) };
    }

    const rgb: [number, number, number] = [
        Math.round(materialColor.r * 255),
        Math.round(materialColor.g * 255),
        Math.round(materialColor.b * 255),
    ];
    return { rgb, label: colorLabelFromColor(materialColor) };
};

export const getTriangleSampleDebugInfo = (
    geometry: THREE.BufferGeometry,
    material: THREE.Material,
    vertexIndices: [number, number, number],
): TriangleSampleDebugInfo => {
    const uvAttribute = geometry.getAttribute('uv');
    const texturedMaterial = material as THREE.Material & {
        map?: THREE.Texture | null;
        color?: THREE.Color;
        emissive?: THREE.Color;
    };
    const textureReader = getTexturePixelReader(texturedMaterial.map);
    const materialColor = texturedMaterial.color?.clone() ?? new THREE.Color(1, 1, 1);
    const effectiveAlpha = material.opacity;
    const materialRgb: [number, number, number] = [
        Math.round(materialColor.r * 255),
        Math.round(materialColor.g * 255),
        Math.round(materialColor.b * 255),
    ];

    if (!uvAttribute || !textureReader) {
        return {
            uv: null,
            materialColor: {
                rgb: materialRgb,
                hex: colorLabelFromColor(materialColor),
            },
            textureColor: null,
            finalColor: {
                rgb: materialRgb,
                hex: colorLabelFromColor(materialColor),
            },
            visibleColorOnBlack: {
                rgb: materialRgb.map((channel) => Math.round(channel * effectiveAlpha)) as [
                    number,
                    number,
                    number,
                ],
                hex: colorLabelFromKey(
                    colorKeyFromRgb(
                        Math.round(materialRgb[0] * effectiveAlpha),
                        Math.round(materialRgb[1] * effectiveAlpha),
                        Math.round(materialRgb[2] * effectiveAlpha),
                    ),
                ),
                alpha: Math.round(effectiveAlpha * 255),
            },
        };
    }

    const sampleUvs = getTriangleSampleUvs(uvAttribute, vertexIndices);
    const sampledPixels = sampleUvs.map((uv) => {
        texturedMaterial.map?.transformUv(uv);
        return {
            uv,
            pixel: textureReader(uv.x, uv.y),
        };
    });
    const finalRgb = averageRgb(
        sampledPixels.map(({ pixel }) => [
            Math.round((pixel.r / 255) * materialColor.r * 255),
            Math.round((pixel.g / 255) * materialColor.g * 255),
            Math.round((pixel.b / 255) * materialColor.b * 255),
        ]),
    );
    const textureRgb = averageRgb(
        sampledPixels.map(({ pixel }) => [pixel.r, pixel.g, pixel.b] as [number, number, number]),
    );
    const averageAlpha = Math.round(
        sampledPixels.reduce((accumulator, { pixel }) => accumulator + pixel.a, 0) / sampledPixels.length,
    );
    const compositeAlpha = (averageAlpha / 255) * effectiveAlpha;
    const visibleRgb: [number, number, number] = [
        Math.round(finalRgb[0] * compositeAlpha),
        Math.round(finalRgb[1] * compositeAlpha),
        Math.round(finalRgb[2] * compositeAlpha),
    ];

    return {
        uv: [sampledPixels[0].uv.x, sampledPixels[0].uv.y],
        materialColor: {
            rgb: materialRgb,
            hex: colorLabelFromColor(materialColor),
        },
        textureColor: {
            rgb: textureRgb,
            hex: colorLabelFromKey(colorKeyFromRgb(...textureRgb)),
            alpha: averageAlpha,
        },
        finalColor: {
            rgb: finalRgb,
            hex: colorLabelFromKey(colorKeyFromRgb(...finalRgb)),
        },
        visibleColorOnBlack: {
            rgb: visibleRgb,
            hex: colorLabelFromKey(colorKeyFromRgb(...visibleRgb)),
            alpha: Math.round(compositeAlpha * 255),
        },
    };
};


export const TRIANGLE_COLOR_SAMPLE_MODE = 'uv-multi-sample-interior-average';
export {
    TRIANGLE_INTERIOR_SAMPLE_BARYCENTRICS,
    colorKeyFromRgb,
    colorLabelFromKey,
    colorLabelFromColor,
    getTextureDebugInfo,
    getTriangleColor,
    rgbToHex,
};
