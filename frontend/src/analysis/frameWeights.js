import { clampScalar, smoothstep } from "./skeletonMath";

// Frame-range grouping and temporal weighting used when an edit is spread over
// a span of frames.
export const getContiguousFrameGroups = (indices) => {
  const sorted = [...new Set(indices)]
    .filter((idx) => Number.isInteger(idx))
    .sort((a, b) => a - b);
  if (sorted.length === 0) return [];
  const groups = [];
  let group = [sorted[0]];
  for (let i = 1; i < sorted.length; i++) {
    const idx = sorted[i];
    if (idx === sorted[i - 1] + 1) {
      group.push(idx);
    } else {
      groups.push(group);
      group = [idx];
    }
  }
  groups.push(group);
  return groups;
};

export const computeBoundaryEaseWeights = (indices, totalFrames, edgeSpan = 4, minBoundaryWeight = 0.35) => {
  const weightMap = new Map();
  const groups = getContiguousFrameGroups(indices);
  groups.forEach((group) => {
    const n = group.length;
    if (n === 0) return;
    if (n === 1) {
      weightMap.set(group[0], 1);
      return;
    }

    const start = group[0];
    const end = group[n - 1];
    const leftBoundary = start > 0;
    const rightBoundary = end < totalFrames - 1;
    const localEdge = Math.max(1, Math.min(edgeSpan, Math.floor(n / 2)));

    for (let pos = 0; pos < n; pos++) {
      const frameIdx = group[pos];
      let weight = 1;

      if (leftBoundary && pos < localEdge) {
        const t = (pos + 1) / (localEdge + 1);
        weight *= minBoundaryWeight + (1 - minBoundaryWeight) * smoothstep(t);
      }

      if (rightBoundary && (n - 1 - pos) < localEdge) {
        const t = (n - pos) / (localEdge + 1);
        weight *= minBoundaryWeight + (1 - minBoundaryWeight) * smoothstep(t);
      }

      weightMap.set(frameIdx, clampScalar(weight, minBoundaryWeight, 1));
    }
  });
  return weightMap;
};

export const computeTemporalGaussianWeights = (frameIndices, centerFrameIdx, sigma = 8, minWeight = 0.06) => {
  const safeSigma = Math.max(1, sigma);
  const weightMap = new Map();
  frameIndices.forEach((frameIdx) => {
    const d = frameIdx - centerFrameIdx;
    const gaussian = Math.exp(-(d * d) / (2 * safeSigma * safeSigma));
    const weight = minWeight + (1 - minWeight) * gaussian;
    weightMap.set(frameIdx, clampScalar(weight, minWeight, 1));
  });
  return weightMap;
};
