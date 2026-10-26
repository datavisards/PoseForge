// Series helpers for the per-metric trend sparklines.
export const findAbsoluteMinimumIndex = (series) => {
  if (!series || series.length === 0) return null;
  const safe = series.map((v) => (Number.isFinite(v) ? v : null));
  let minIndex = null;
  let minValue = Infinity;
  for (let i = 0; i < safe.length; i++) {
    const v = safe[i];
    if (v === null) continue;
    if (v < minValue) {
      minValue = v;
      minIndex = i;
    }
  }
  return minIndex;
};

export const findMaximumIndex = (series) => {
  if (!series || series.length === 0) return null;
  const safe = series.map((v) => (Number.isFinite(v) ? v : null));
  let maxIndex = null;
  let maxValue = -Infinity;
  for (let i = 0; i < safe.length; i++) {
    const v = safe[i];
    if (v === null) continue;
    if (v > maxValue) {
      maxValue = v;
      maxIndex = i;
    }
  }
  return maxIndex;
};

export const quantile = (values, q) => {
  if (!Array.isArray(values) || values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  if (sorted[base + 1] !== undefined) {
    return sorted[base] + rest * (sorted[base + 1] - sorted[base]);
  }
  return sorted[base];
};

export const normalizeSeriesRobust = (series) => {
  if (!Array.isArray(series) || series.length === 0) return [];
  const finite = series.filter((v) => Number.isFinite(v));
  if (finite.length === 0) return series.map(() => 0);
  if (finite.length === 1) {
    const only = finite[0];
    return series.map((v) => (Number.isFinite(v) && v === only ? 1 : 0));
  }

  const lo = quantile(finite, 0.1);
  const hi = quantile(finite, 0.9);
  if (!Number.isFinite(lo) || !Number.isFinite(hi) || hi <= lo) {
    const min = Math.min(...finite);
    const max = Math.max(...finite);
    if (max <= min) return series.map((v) => (Number.isFinite(v) ? 1 : 0));
    return series.map((v) => (
      Number.isFinite(v) ? Math.max(0, Math.min(1, (v - min) / (max - min))) : 0
    ));
  }

  return series.map((v) => (
    Number.isFinite(v) ? Math.max(0, Math.min(1, (v - lo) / (hi - lo))) : 0
  ));
};

export const buildAbsDeltaSeries = (series) => (
  (series || []).map((v, i, arr) => {
    if (i === 0 || !Number.isFinite(v) || !Number.isFinite(arr[i - 1])) return 0;
    return Math.abs(v - arr[i - 1]);
  })
);
