// Built-in metric grade bands plus the range/colour helpers that read them.
// Grade resolution that depends on user overrides or custom metrics stays in
// the component; everything here is pure.
export const METRIC_CLASSIFICATION_RANGES = {
  stanceWidth: {
    elite: [0.40, 0.55],
    great: [[0.35, 0.40], [0.55, 0.60]],
    good: [0.30, 0.35],
    average: [0.25, 0.30]
  },

  strideLength: {
    elite: [0.20, 0.45],
    great: [0.45, 0.55],
    good: [0.55, 0.65],
    average: [0.65, 0.80]
  },

  frontKneeAngle: {
    elite: [140, 155],
    great: [155, 165],
    good: [130, 140],
    average: [120, 130]
  },

  frontFootOrientation: {
    elite: [-45, -35],
    great: [-35, -25],
    good: [-25, -15],
    average: [-15, -5]
  },

  trunkInclination: {
    elite: [62, 77],
    great: [77, 85],
    good: [55, 62],
    average: [45, 55]
  },

  shoulderRotation: {
    elite: [25, 55],
    great: [55, 70],
    good: [15, 25],
    average: [0, 15]
  },

  hipRotation: {
    elite: [30, 55],
    great: [55, 65],
    good: [20, 30],
    average: [10, 20]
  },

  frontElbowAngle: {
    elite: [100, 130],
    great: [130, 145],
    good: [85, 100],
    average: [70, 85]
  },

  headPosition: {
    elite: [-0.10, 0.05],
    great: [0.05, 0.10],
    good: [0.10, 0.20],
    average: [0.20, 0.30]
  }
};

export const toIntervals = (rangeSpec) => {
  if (!rangeSpec) return [];
  if (Array.isArray(rangeSpec[0])) {
    return rangeSpec;
  }
  return [rangeSpec];
};

export const toNumericInterval = (range) => {
  const min = Number(range?.min);
  const max = Number(range?.max);
  if (!Number.isFinite(min) || !Number.isFinite(max)) return null;
  return min <= max ? [min, max] : [max, min];
};

export const gradeBaseColor = (grade) => {
  switch (grade) {
    case "Elite": return "#1aff8c";
    case "Great": return "#7CFF9E";
    case "Good": return "#FFD166";
    case "Average": return "#FFA500";
    case "Poor": return "#FF5C5C";
    default: return "#666";
  }
};

export const gradeBgColor = (grade) => {
  const base = gradeBaseColor(grade);
  return `${base}22`;
};

export const darkenHexColor = (hex, factor = 0.5) => {
  if (typeof hex !== "string" || !hex.startsWith("#")) return hex;
  const normalized = hex.length === 4
    ? `#${hex[1]}${hex[1]}${hex[2]}${hex[2]}${hex[3]}${hex[3]}`
    : hex;
  if (normalized.length !== 7) return hex;

  const clamp = (n) => Math.max(0, Math.min(255, Math.round(n)));
  const r = parseInt(normalized.slice(1, 3), 16);
  const g = parseInt(normalized.slice(3, 5), 16);
  const b = parseInt(normalized.slice(5, 7), 16);

  if ([r, g, b].some((v) => Number.isNaN(v))) return hex;

  const scaled = [r, g, b].map((channel) => clamp(channel * factor));
  return `#${scaled.map((value) => value.toString(16).padStart(2, "0")).join("")}`;
};
