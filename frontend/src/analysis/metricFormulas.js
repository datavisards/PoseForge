import OneEuroFilter from "../utils/oneEuroFilter";

// Pure metric formulas. Handedness, camera view and the keypoint index map are
// passed in as a context object so these stay independent of React state.
export const vec = (a, b) => [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
export const norm = (v) => Math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2);
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export const angle3D = (a, b, c) => {
  const ba = vec(b, a);
  const bc = vec(b, c);
  const cosAngle = dot(ba, bc) / (norm(ba) * norm(bc));
  const clampedCos = Math.max(-1, Math.min(1, cosAngle));
  return Math.acos(clampedCos) * 180 / Math.PI;
};

export const scaleToHeight = (joints, heightCm) => {
  const seg = (a, b) => norm(vec(joints[a], joints[b]));

  const leftLeg =
    seg(0, 1) +
    seg(1, 2) +
    seg(2, 5);

  const torso =
    seg(0, 34) +
    seg(34, 35) +
    seg(35, 36) +
    seg(36, 109);

  const head = seg(109, 125);

  const anatomicalHeight = leftLeg + torso + head;

  return heightCm / anatomicalHeight / 2;
};

export function computeLowerBodyMetrics(joints, prevJoints, heightCm, context) {
  const { majorKeypoints, isFrontView, isLeftHanded } = context;
  const s = scaleToHeight(joints, heightCm);

  const L_Ankle = joints[majorKeypoints.L_Ankle];
  const R_Ankle = joints[majorKeypoints.R_Ankle];
  // Calculate horizontal distance only (X-Z plane)
  const stanceWidth = (norm(vec(L_Ankle, R_Ankle)) * s) / 100;

  const L_Hip = joints[majorKeypoints.L_Hip];
  const R_Hip = joints[majorKeypoints.R_Hip];
  const L_Toe = joints[majorKeypoints.L_Foot];
  // Calculate horizontal distance only (X-Z plane)
  const strideLength = (norm([L_Toe[0] - L_Hip[0], 0, L_Toe[2] - L_Hip[2]]) * s) / 100;

  const L_Knee = joints[majorKeypoints.L_Knee];
  // FIXED: Match old code calculation
  const frontKneeAngle = angle3D(L_Ankle, L_Knee, L_Hip);

  const L_Foot = joints[majorKeypoints.L_Foot] || L_Ankle;
  const footVector = vec(L_Foot, L_Ankle);

  let refDir = [0, 0, -1];
  if (isFrontView) {
    refDir = [0, 0, -1];
  } else {
    refDir = isLeftHanded ? [-1, 0, 0] : [1, 0, 0];
  }

  const footXZ = [footVector[0], 0, footVector[2]];
  const refXZ = [refDir[0], 0, refDir[2]];
  const footLen = norm(footXZ);
  const refLen = norm(refXZ);
  let frontFootOrientation = 0;
  if (footLen > 0 && refLen > 0) {
    const footN = [footXZ[0] / footLen, 0, footXZ[2] / footLen];
    const refN = [refXZ[0] / refLen, 0, refXZ[2] / refLen];
    const dotVal = dot(footN, refN);
    const crossY = refN[0] * footN[2] - refN[2] * footN[0];
    const angle = Math.atan2(crossY, dotVal) * 180 / Math.PI;
    frontFootOrientation = Math.abs(angle) - 180;
  }

  const hipLine = vec(L_Hip, R_Hip);
  const hipRotationRaw = Math.abs(Math.atan2(hipLine[0], hipLine[2]) * 180 / Math.PI);
  const hipRotation = isFrontView ? 90 - hipRotationRaw : 180 - hipRotationRaw;

  return {
    stanceWidth,
    strideLength,
    frontKneeAngle,
    frontFootOrientation,
    hipRotation
  };
}
export const createUpperBodyFilters = () => ({
  frontElbowAngle: new OneEuroFilter(30, 0.5, 0.007),
  trunkInclination: new OneEuroFilter(30, 1.0, 0.01),
  shoulderRotation: new OneEuroFilter(30, 1.0, 0.01)
});

export function computeUpperBodyMetrics(joints, prevJoints, heightCm, filters = null, context) {
  const { majorKeypoints, isFrontView } = context;
  const s = scaleToHeight(joints, heightCm);

  const Pelvis = joints[majorKeypoints.Pelvis];
  const Neck = joints[majorKeypoints.Neck];
  const Head = joints[majorKeypoints.Head];
  const L_Shoulder = joints[majorKeypoints.L_Shoulder];
  const L_Elbow = joints[majorKeypoints.L_Elbow];
  const L_Wrist = joints[majorKeypoints.L_Wrist];
  const R_Shoulder = joints[majorKeypoints.R_Shoulder];

  const trunkVector = vec(Pelvis, Neck);
  const vertical = [0, 1, 0];
  const trunkInclinationRaw = angle3D([0, 0, 0], trunkVector, vertical);
  const trunkInclinationFiltered = filters ? filters.trunkInclination.filter(trunkInclinationRaw) : trunkInclinationRaw;
  const trunkInclination = 90 - trunkInclinationFiltered;

  const shoulderLine = vec(L_Shoulder, R_Shoulder);
  const shoulderRotationRaw = Math.abs(Math.atan2(shoulderLine[0], shoulderLine[2]) * 180 / Math.PI);
  const shoulderRotationFiltered = filters ? filters.shoulderRotation.filter(shoulderRotationRaw) : shoulderRotationRaw;
  const shoulderRotation = isFrontView ? 90 - shoulderRotationFiltered : 180 - shoulderRotationFiltered;

  const frontElbowAngleRaw = angle3D(L_Shoulder, L_Elbow, L_Wrist);
  const frontElbowAngle = filters ? filters.frontElbowAngle.filter(frontElbowAngleRaw) : frontElbowAngleRaw;

  let headPosition = 0;
  if (prevJoints) {
    const prevHead = prevJoints[125];
    headPosition = (norm(vec(prevHead, Head)) * s) / 100;
  }

  return {
    trunkInclination,
    shoulderRotation,
    frontElbowAngle,
    headPosition
  };
}

export const getMetricValueFromJoints = (metricKey, joints, prevJoints, heightCm, context) => {
  const { majorKeypoints, isFrontView, isLeftHanded } = context;
  if (!joints || joints.length === 0) return null;
  const s = scaleToHeight(joints, heightCm);

  const Pelvis = joints[majorKeypoints.Pelvis];
  const Neck = joints[majorKeypoints.Neck];
  const Head = joints[majorKeypoints.Head];
  const L_Shoulder = joints[majorKeypoints.L_Shoulder];
  const L_Elbow = joints[majorKeypoints.L_Elbow];
  const L_Wrist = joints[majorKeypoints.L_Wrist];
  const R_Shoulder = joints[majorKeypoints.R_Shoulder];
  const L_Hip = joints[majorKeypoints.L_Hip];
  const R_Hip = joints[majorKeypoints.R_Hip];
  const L_Knee = joints[majorKeypoints.L_Knee];
  const L_Ankle = joints[majorKeypoints.L_Ankle];
  const R_Ankle = joints[majorKeypoints.R_Ankle];
  const L_Foot = joints[majorKeypoints.L_Foot] || L_Ankle;

  switch (metricKey) {
    case "stanceWidth":
      return (norm(vec(L_Ankle, R_Ankle)) * s) / 100;
    case "strideLength":
      return (norm([L_Foot[0] - L_Hip[0], 0, L_Foot[2] - L_Hip[2]]) * s) / 100;
    case "frontKneeAngle":
      return angle3D(L_Ankle, L_Knee, L_Hip);
    case "frontFootOrientation": {
      const footVector = vec(L_Foot, L_Ankle);
      const refDir = isFrontView ? [0, 0, -1] : isLeftHanded ? [-1, 0, 0] : [1, 0, 0];
      const footXZ = [footVector[0], 0, footVector[2]];
      const refXZ = [refDir[0], 0, refDir[2]];
      const footLen = norm(footXZ);
      const refLen = norm(refXZ);
      if (footLen <= 0 || refLen <= 0) return 0;
      const footN = [footXZ[0] / footLen, 0, footXZ[2] / footLen];
      const refN = [refXZ[0] / refLen, 0, refXZ[2] / refLen];
      const dotVal = dot(footN, refN);
      const crossY = refN[0] * footN[2] - refN[2] * footN[0];
      const angle = Math.atan2(crossY, dotVal) * 180 / Math.PI;
      return Math.abs(angle) - 180;
    }
    case "trunkInclination": {
      const trunkVector = vec(Pelvis, Neck);
      const vertical = [0, 1, 0];
      const trunkInclinationRaw = angle3D([0, 0, 0], trunkVector, vertical);
      return 90 - trunkInclinationRaw;
    }
    case "shoulderRotation": {
      const shoulderLine = vec(L_Shoulder, R_Shoulder);
      const raw = Math.abs(Math.atan2(shoulderLine[0], shoulderLine[2]) * 180 / Math.PI);
      return isFrontView ? 90 - raw : 180 - raw;
    }
    case "hipRotation": {
      const hipLine = vec(L_Hip, R_Hip);
      const raw = Math.abs(Math.atan2(hipLine[0], hipLine[2]) * 180 / Math.PI);
      return isFrontView ? 90 - raw : 180 - raw;
    }
    case "frontElbowAngle":
      return angle3D(L_Shoulder, L_Elbow, L_Wrist);
    case "headPosition":
      if (!prevJoints || !prevJoints[majorKeypoints.Head]) return 0;
      return (norm(vec(prevJoints[majorKeypoints.Head], Head)) * s) / 100;
    default:
      return null;
  }
};
