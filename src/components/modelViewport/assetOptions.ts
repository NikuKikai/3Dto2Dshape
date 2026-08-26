export type AssetOption = {
    label: string;
    value: string;
    url: string;
    objectUrl?: string;
    resourceUrls?: Map<string, string>;
};

export type FileSystemDirectoryHandleLike = {
    values: () => AsyncIterable<FileSystemHandleLike>;
};

export type FileSystemHandleLike = {
    kind: 'file' | 'directory';
    name: string;
    getFile?: () => Promise<File>;
    values?: () => AsyncIterable<FileSystemHandleLike>;
};

export type WindowWithDirectoryPicker = Window & {
    showDirectoryPicker?: () => Promise<FileSystemDirectoryHandleLike>;
};

export const withBaseUrl = (path: string) => {
    if (/^(blob:|https?:|data:)/.test(path)) {
        return path;
    }
    return `${import.meta.env.BASE_URL}${path.replace(/^\/+/, '')}`;
};

export const parseLocalAssetOptions = (source: string | undefined, prefix: string): AssetOption[] => {
    if (!source) {
        return [];
    }

    return source
        .split(';')
        .map((entry, index) => {
            const [rawLabel, ...urlParts] = entry.split('=');
            const url = urlParts.join('=').trim();
            const label = rawLabel.trim();
            if (!label || !url) {
                return null;
            }
            return {
                label,
                value: `${prefix}:local:${index}`,
                url: withBaseUrl(url),
            } satisfies AssetOption;
        })
        .filter((option): option is AssetOption => option !== null);
};

export const normalizeAssetPath = (path: string) =>
    decodeURIComponent(path)
        .replace(/\\/g, '/')
        .replace(/^\.?\//, '')
        .toLowerCase();

export const getAssetFileName = (path: string) => normalizeAssetPath(path).split('/').pop() ?? '';

export const collectDirectoryFiles = async (
    directory: FileSystemDirectoryHandleLike,
    basePath = '',
): Promise<Array<{ path: string; file: File }>> => {
    const files: Array<{ path: string; file: File }> = [];

    for await (const handle of directory.values()) {
        const path = `${basePath}${handle.name}`;
        if (handle.kind === 'file' && handle.getFile) {
            files.push({ path, file: await handle.getFile() });
            continue;
        }
        if (handle.kind === 'directory' && handle.values) {
            files.push(...await collectDirectoryFiles(handle as FileSystemDirectoryHandleLike, `${path}/`));
        }
    }

    return files;
};

export const createDirectoryResourceUrls = (files: Array<{ path: string; file: File }>) => {
    const resourceUrls = new Map<string, string>();
    files.forEach(({ path, file }) => {
        const objectUrl = URL.createObjectURL(file);
        resourceUrls.set(normalizeAssetPath(path), objectUrl);
        resourceUrls.set(getAssetFileName(path), objectUrl);
    });
    return resourceUrls;
};

export const resolveModelResourceUrl = (url: string, resources?: Map<string, string>) => {
    if (!resources) {
        return url;
    }

    const normalized = normalizeAssetPath(url);
    return resources.get(normalized) ?? resources.get(getAssetFileName(normalized)) ?? url;
};
