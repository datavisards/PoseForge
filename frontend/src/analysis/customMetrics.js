// Custom (user-defined) metric support: default range presets, the
// grade-boundary slider conversions used by the Add/Edit Metric dialog, range
// validation, and value computation/classification. All pure.
export const getDefaultCustomMetricRanges = (type = "angle") => {
  if (type === "distance") {
    return {
      direction: "asc",
      gradeOrder: ["elite", "great", "good", "average"],
      minLimit: 0,
      maxLimit: 1,
      elite: { min: 0.2, max: 0.35 },
      great: { min: 0.35, max: 0.5 },
      good: { min: 0.5, max: 0.7 },
      average: { min: 0.7, max: 0.9 }
    };
  }
  return {
    direction: "asc",
    gradeOrder: ["elite", "great", "good", "average"],
    minLimit: -180,
    maxLimit: 180,
    elite: { min: -20, max: 20 },
    great: { min: 20, max: 50 },
    good: { min: 50, max: 90 },
    average: { min: 90, max: 140 }
  };
};

export const getCustomMetricDomain = (type = "angle") => (
  type === "distance"
    ? { min: 0, max: 1, step: 0.01, decimals: 2 }
    : { min: -180, max: 180, step: 1, decimals: 0 }
);

export const getDefaultCustomMetricData = (type = "angle") => ({
  name: "",
  description: "",
  type,
  selectedPoints: [],
  ranges: getDefaultCustomMetricRanges(type),
  phases: []
});

export const normalizeCustomRangeBoundaries = (boundaries, metricType, preferredDirection = null) => {
  const domain = getCustomMetricDomain(metricType);
  const step = domain.step;
  const decimals = domain.decimals;
  const minGap = Math.max(step, 10 ** (-decimals));
  const clamp = (value) => Math.max(domain.min, Math.min(domain.max, value));

  const detectDirection = (values) => {
    for (let i = 1; i < values.length; i += 1) {
      const delta = Number(values[i]) - Number(values[i - 1]);
      if (delta > 0) return "asc";
      if (delta < 0) return "desc";
    }
    return "asc";
  };

  const direction = preferredDirection === "desc" || preferredDirection === "asc"
    ? preferredDirection
    : detectDirection(boundaries);
  const next = boundaries.map((value) => clamp(Number(value)));

  if (direction === "desc") {
    if (next[0] < domain.min + 4 * minGap) {
      next[0] = domain.min + 4 * minGap;
    }

    for (let i = 1; i < next.length; i += 1) {
      next[i] = Math.min(next[i], next[i - 1] - minGap);
    }

    if (next[4] < domain.min) {
      next[4] = domain.min;
      for (let i = 3; i >= 0; i -= 1) {
        next[i] = Math.max(next[i], next[i + 1] + minGap);
      }
    }

    if (next[0] > domain.max) {
      next[0] = domain.max;
      for (let i = 1; i < next.length; i += 1) {
        next[i] = Math.min(next[i], next[i - 1] - minGap);
      }
    }
  } else {
    if (next[0] > domain.max - 4 * minGap) {
      next[0] = domain.max - 4 * minGap;
    }

    for (let i = 1; i < next.length; i += 1) {
      next[i] = Math.max(next[i], next[i - 1] + minGap);
    }

    if (next[4] > domain.max) {
      next[4] = domain.max;
      for (let i = 3; i >= 0; i -= 1) {
        next[i] = Math.min(next[i], next[i + 1] - minGap);
      }
    }

    if (next[0] < domain.min) {
      next[0] = domain.min;
      for (let i = 1; i < next.length; i += 1) {
        next[i] = Math.max(next[i], next[i - 1] + minGap);
      }
    }
  }

  return next.map((value) => Number(value.toFixed(decimals)));
};

export const inferGradeOrderFromRanges = (ranges, fallbackOrder = ["elite", "great", "good", "average"]) => {
  const scores = fallbackOrder.map((key, idx) => {
    const min = Number(ranges?.[key]?.min);
    const max = Number(ranges?.[key]?.max);
    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      return { key, center: Number.POSITIVE_INFINITY, idx };
    }
    return { key, center: (Math.min(min, max) + Math.max(min, max)) / 2, idx };
  });

  const finiteCount = scores.filter((entry) => Number.isFinite(entry.center)).length;
  if (finiteCount < 2) return [...fallbackOrder];

  return [...scores]
    .sort((a, b) => {
      if (a.center !== b.center) return a.center - b.center;
      return a.idx - b.idx;
    })
    .map((entry) => entry.key);
};

export const rangesToBoundarySliders = (ranges, metricType) => {
  const defaults = getDefaultCustomMetricRanges(metricType);
  const defaultOrder = ["elite", "great", "good", "average"];
  const inferredOrder = inferGradeOrderFromRanges(ranges, defaultOrder);
  const gradeOrderRaw = Array.isArray(ranges?.gradeOrder) ? ranges.gradeOrder : inferredOrder;
  const gradeOrder = gradeOrderRaw
    .map((key) => (typeof key === "string" ? key.toLowerCase() : ""))
    .filter((key, idx, arr) => defaultOrder.includes(key) && arr.indexOf(key) === idx);
  defaultOrder.forEach((key) => {
    if (!gradeOrder.includes(key)) gradeOrder.push(key);
  });

  const direction = ranges?.direction === "desc" ? "desc" : "asc";
  const segment = (idx) => {
    const key = gradeOrder[idx];
    return ranges?.[key] || defaults[key];
  };

  const raw = direction === "desc"
    ? [
      Number(segment(0)?.max),
      Number(segment(0)?.min),
      Number(segment(1)?.min),
      Number(segment(2)?.min),
      Number(segment(3)?.min)
    ]
    : [
      Number(segment(0)?.min),
      Number(segment(0)?.max),
      Number(segment(1)?.max),
      Number(segment(2)?.max),
      Number(segment(3)?.max)
    ];
  const fallback = direction === "desc"
    ? [
      Number(defaults[gradeOrder[0]].max),
      Number(defaults[gradeOrder[0]].min),
      Number(defaults[gradeOrder[1]].min),
      Number(defaults[gradeOrder[2]].min),
      Number(defaults[gradeOrder[3]].min)
    ]
    : [
      Number(defaults[gradeOrder[0]].min),
      Number(defaults[gradeOrder[0]].max),
      Number(defaults[gradeOrder[1]].max),
      Number(defaults[gradeOrder[2]].max),
      Number(defaults[gradeOrder[3]].max)
    ];
  const seeded = raw.map((value, idx) => (Number.isFinite(value) ? value : fallback[idx]));
  return normalizeCustomRangeBoundaries(seeded, metricType, direction);
};

export const boundarySlidersToRanges = (boundaries, previousRanges, metricType) => {
  const domain = getCustomMetricDomain(metricType);
  const defaultOrder = ["elite", "great", "good", "average"];
  const inferredOrder = inferGradeOrderFromRanges(previousRanges, defaultOrder);
  const previousOrderRaw = Array.isArray(previousRanges?.gradeOrder) ? previousRanges.gradeOrder : inferredOrder;
  const gradeOrder = previousOrderRaw
    .map((key) => (typeof key === "string" ? key.toLowerCase() : ""))
    .filter((key, idx, arr) => defaultOrder.includes(key) && arr.indexOf(key) === idx);
  defaultOrder.forEach((key) => {
    if (!gradeOrder.includes(key)) gradeOrder.push(key);
  });

  const preferredDirection = previousRanges?.direction === "desc" ? "desc" : "asc";
  const normalized = normalizeCustomRangeBoundaries(boundaries, metricType, preferredDirection);
  const detectDirection = (values) => {
    for (let i = 1; i < values.length; i += 1) {
      const delta = Number(values[i]) - Number(values[i - 1]);
      if (delta > 0) return "asc";
      if (delta < 0) return "desc";
    }
    return preferredDirection;
  };
  const direction = detectDirection(normalized);
  const [b0, b1, b2, b3, b4] = normalized;
  const asRange = (a, b) => ({ min: Math.min(a, b), max: Math.max(a, b) });
  const segments = [asRange(b0, b1), asRange(b1, b2), asRange(b2, b3), asRange(b3, b4)];
  return {
    ...(previousRanges || {}),
    minLimit: domain.min,
    maxLimit: domain.max,
    direction,
    gradeOrder,
    elite: { ...(previousRanges?.elite || {}) },
    great: { ...(previousRanges?.great || {}) },
    good: { ...(previousRanges?.good || {}) },
    average: { ...(previousRanges?.average || {}) },
    [gradeOrder[0]]: { ...(previousRanges?.[gradeOrder[0]] || {}), ...segments[0] },
    [gradeOrder[1]]: { ...(previousRanges?.[gradeOrder[1]] || {}), ...segments[1] },
    [gradeOrder[2]]: { ...(previousRanges?.[gradeOrder[2]] || {}), ...segments[2] },
    [gradeOrder[3]]: { ...(previousRanges?.[gradeOrder[3]] || {}), ...segments[3] }
  };
};

export const validateCustomMetricRanges = (ranges, type = "angle") => {
  const metricType = type === "distance" ? "distance" : "angle";
  const domain = getCustomMetricDomain(metricType);
  const minLimit = domain.min;
  const maxLimit = domain.max;

  const boundaries = rangesToBoundarySliders(ranges, metricType);
  if (!Array.isArray(boundaries) || boundaries.length !== 5) {
    return "Please set 4 grade sliders and a right-side poor cutoff slider.";
  }

  let direction = "asc";
  for (let i = 1; i < boundaries.length; i += 1) {
    const delta = Number(boundaries[i]) - Number(boundaries[i - 1]);
    if (delta > 0) {
      direction = "asc";
      break;
    }
    if (delta < 0) {
      direction = "desc";
      break;
    }
  }

  for (let i = 0; i < boundaries.length; i += 1) {
    const value = Number(boundaries[i]);
    if (!Number.isFinite(value)) {
      return "All range boundaries must be numeric values.";
    }
    if (value < minLimit || value > maxLimit) {
      return "Range boundaries must stay within the allowed metric domain.";
    }
    if (i > 0) {
      const prev = Number(boundaries[i - 1]);
      if (direction === "asc" && value <= prev) {
        return "Each slider must keep a consistent order. Use Reverse Grade Order to flip it.";
      }
      if (direction === "desc" && value >= prev) {
        return "Each slider must keep a consistent order. Use Reverse Grade Order to flip it.";
      }
    }
  }

  return "";
};

export const computeCustomMetricValue = (metric, joints) => {
  if (!joints || !metric.selectedPoints || metric.selectedPoints.length === 0) return null;

  const points = metric.selectedPoints.map((idx) => joints[idx]);
  if (points.some((p) => !p)) return null;

  if (metric.type === "distance" && points.length >= 2) {
    const [p1, p2] = points;
    const dx = p2[0] - p1[0];
    const dy = p2[1] - p1[1];
    const dz = p2[2] - p1[2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  }

  if (metric.type === "angle" && points.length >= 3) {
    const [p1, p2, p3] = points;
    const v1 = [p1[0] - p2[0], p1[1] - p2[1], p1[2] - p2[2]];
    const v2 = [p3[0] - p2[0], p3[1] - p2[1], p3[2] - p2[2]];
    const dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
    const mag1 = Math.sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
    const mag2 = Math.sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
    if (mag1 === 0 || mag2 === 0) return null;
    const cosAngle = Math.max(-1, Math.min(1, dot / (mag1 * mag2)));
    return (Math.acos(cosAngle) * 180) / Math.PI;
  }

  return null;
};

export const classifyCustomMetric = (metric, value) => {
  if (value === null || value === undefined) return "Poor";
  const { ranges } = metric;

  const inRange = (range, val) => {
    const min = parseFloat(range.min);
    const max = parseFloat(range.max);
    if (isNaN(min) || isNaN(max)) return false;
    const low = Math.min(min, max);
    const high = Math.max(min, max);
    return val >= low && val <= high;
  };

  if (inRange(ranges.elite, value)) return "Elite";
  if (inRange(ranges.great, value)) return "Great";
  if (inRange(ranges.good, value)) return "Good";
  if (inRange(ranges.average, value)) return "Average";
  return "Poor";
};
