type PerfSample = {
    label: string;
    values: Record<string, number>;
};

type PerfBucket = {
    count: number;
    sums: Record<string, number>;
    last: Record<string, number>;
};

const buckets = new Map<string, PerfBucket>();
const LOG_INTERVAL = 20;
let performanceLogEnabled = false;

const round = (value: number) => Math.round(value * 100) / 100;

const formatMs = (value: number) => `${value.toFixed(2).padStart(8, ' ')} ms`;
const formatMetaValue = (value: number) => Number.isInteger(value) ? `${value}` : `${value.toFixed(2)}`;

export const setPerformanceLogEnabled = (enabled: boolean) => {
    performanceLogEnabled = enabled;
};

export const recordPerfSample = ({ label, values }: PerfSample) => {
    if (!performanceLogEnabled) {
        return;
    }

    const bucket = buckets.get(label) ?? {
        count: 0,
        sums: {},
        last: {},
    };

    bucket.count += 1;
    bucket.last = values;

    Object.entries(values).forEach(([key, value]) => {
        bucket.sums[key] = (bucket.sums[key] ?? 0) + value;
    });

    buckets.set(label, bucket);

    if (bucket.count % LOG_INTERVAL !== 0) {
        return;
    }

    const average: Record<string, number> = {};
    Object.entries(bucket.sums).forEach(([key, value]) => {
        average[key] = round(value / bucket.count);
    });

    const lines = Object.keys(bucket.last).map((stage) => {
        if (stage.startsWith('Meta:')) {
            return `     N/A | ${stage} = ${formatMetaValue(average[stage])}`;
        }
        return `${formatMs(average[stage])} | ${stage}`;
    });

    console.log(`[perf:${label}] samples=${bucket.count}\n${lines.join('\n')}`);
};
