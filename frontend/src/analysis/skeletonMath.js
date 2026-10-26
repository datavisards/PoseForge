// Pure 3D math and skeleton-solving helpers. Nothing here touches React state,
// so these functions are shared by the viewer, the metrics and the edit solver.
export const extractFrameJoints = (frameData) => {
  let joints = frameData?.pred_joint_coords || frameData?.mhr_joints || frameData?.joints;
  if (!joints || !Array.isArray(joints) || joints.length === 0) return null;
  if (joints.length > 1) joints = joints.slice(1);
  return joints;
};

export const centerJointsOnPelvis = (joints) => {
  if (!joints || joints.length === 0) return null;
  const pelvis = joints[0];
  if (!pelvis) return joints;
  return joints.map((j) => [j[0] - pelvis[0], j[1] - pelvis[1], j[2] - pelvis[2]]);
};

export const applyBoneConstraints = (joints, bonePairs, restLengths) => {
  if (!joints || !bonePairs || !restLengths) return;
  for (let i = 0; i < bonePairs.length; i++) {
    const [aIdx, bIdx] = bonePairs[i];
    const a = joints[aIdx];
    const b = joints[bIdx];
    if (!a || !b) continue;
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    const len = Math.sqrt(dx * dx + dy * dy + dz * dz);
    if (len < 1e-6) continue;
    const restLen = restLengths[i];
    const scale = restLen / len;
    joints[bIdx] = [a[0] + dx * scale, a[1] + dy * scale, a[2] + dz * scale];
  }
};

export const clampScalar = (value, min, max) => Math.max(min, Math.min(max, value));
export const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const scale3 = (v, s) => [v[0] * s, v[1] * s, v[2] * s];
export const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross3 = (a, b) => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0]
];
export const norm3 = (v) => Math.sqrt(dot3(v, v));
export const normalize3 = (v) => {
  const len = norm3(v);
  return len < 1e-8 ? null : scale3(v, 1 / len);
};
export const lerp3 = (a, b, t) => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t
];
export const projectOntoPlane = (v, normal) => {
  const nLenSq = dot3(normal, normal);
  if (nLenSq < 1e-8) return [...v];
  const s = dot3(v, normal) / nLenSq;
  return sub3(v, scale3(normal, s));
};
export const smoothstep = (t) => {
  const x = clampScalar(t, 0, 1);
  return x * x * (3 - 2 * x);
};

export const dist3 = (a, b) => {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const dz = b[2] - a[2];
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
};

export const solveIKChain = (joints, chain, lengths, target, iterations = 8, tolerance = 1e-4) => {
  if (!joints || !chain || chain.length < 2) return;
  if (!target || target.length < 3) return;
  if (!lengths || lengths.length !== chain.length - 1) return;
  if (lengths.some((len) => !Number.isFinite(len) || len < 0)) return;

  const positions = chain.map((idx) => joints[idx] ? [...joints[idx]] : null);
  if (positions.some((p) => !p)) return;

  const rootIdx = 0;
  const endIdx = positions.length - 1;
  const rootPos = [...positions[rootIdx]];

  const totalLen = lengths.reduce((sum, len) => sum + len, 0);
  if (totalLen < 1e-6) return;
  const rootToTarget = dist3(rootPos, target);

  if (rootToTarget >= totalLen) {
    if (rootToTarget < 1e-6) return;
    const dir = [
      (target[0] - rootPos[0]) / rootToTarget,
      (target[1] - rootPos[1]) / rootToTarget,
      (target[2] - rootPos[2]) / rootToTarget
    ];
    positions[0] = rootPos;
    for (let i = 0; i < lengths.length; i++) {
      positions[i + 1] = [
        positions[i][0] + dir[0] * lengths[i],
        positions[i][1] + dir[1] * lengths[i],
        positions[i][2] + dir[2] * lengths[i]
      ];
    }
  } else {
    for (let iter = 0; iter < iterations; iter++) {
      positions[endIdx] = [...target];
      for (let i = endIdx - 1; i >= 0; i--) {
        const r = dist3(positions[i + 1], positions[i]);
        if (r < 1e-6) continue;
        const lambda = lengths[i] / r;
        positions[i] = [
          (1 - lambda) * positions[i + 1][0] + lambda * positions[i][0],
          (1 - lambda) * positions[i + 1][1] + lambda * positions[i][1],
          (1 - lambda) * positions[i + 1][2] + lambda * positions[i][2]
        ];
      }

      positions[0] = [...rootPos];
      for (let i = 0; i < endIdx; i++) {
        const r = dist3(positions[i + 1], positions[i]);
        if (r < 1e-6) continue;
        const lambda = lengths[i] / r;
        positions[i + 1] = [
          (1 - lambda) * positions[i][0] + lambda * positions[i + 1][0],
          (1 - lambda) * positions[i][1] + lambda * positions[i + 1][1],
          (1 - lambda) * positions[i][2] + lambda * positions[i + 1][2]
        ];
      }

      if (dist3(positions[endIdx], target) <= tolerance) break;
    }
  }

  chain.forEach((idx, i) => {
    joints[idx] = positions[i];
  });
};

export const enforceHingeConstraint = (joints, restFrame, parentIdx, hingeIdx, childIdx, minDeg, maxDeg) => {
  const parent = joints[parentIdx];
  const hinge = joints[hingeIdx];
  const child = joints[childIdx];
  if (!parent || !hinge || !child) return;

  const parentVec = sub3(parent, hinge);
  const childVec = sub3(child, hinge);
  const parentLen = norm3(parentVec);
  const childLen = norm3(childVec);
  if (parentLen < 1e-6 || childLen < 1e-6) return;

  const parentDir = scale3(parentVec, 1 / parentLen);
  const childDir = scale3(childVec, 1 / childLen);
  const currentAngle = Math.acos(clampScalar(dot3(parentDir, childDir), -1, 1));
  const minRad = (minDeg * Math.PI) / 180;
  const maxRad = (maxDeg * Math.PI) / 180;
  const clampedAngle = clampScalar(currentAngle, minRad, maxRad);

  let bendDir = projectOntoPlane(childDir, parentDir);
  let bendDirNorm = normalize3(bendDir);

  let preferredBend = null;
  if (restFrame && restFrame[parentIdx] && restFrame[hingeIdx] && restFrame[childIdx]) {
    const restParent = sub3(restFrame[parentIdx], restFrame[hingeIdx]);
    const restChild = sub3(restFrame[childIdx], restFrame[hingeIdx]);
    const restNormal = normalize3(cross3(restParent, restChild));
    if (restNormal) {
      preferredBend = normalize3(projectOntoPlane(cross3(restNormal, parentDir), parentDir));
    }
    if (!preferredBend) {
      preferredBend = normalize3(projectOntoPlane(restChild, parentDir));
    }
  }

  if (!bendDirNorm && preferredBend) {
    bendDirNorm = preferredBend;
  }
  if (!bendDirNorm) {
    const fallbackAxis = Math.abs(parentDir[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    bendDir = projectOntoPlane(fallbackAxis, parentDir);
    bendDirNorm = normalize3(bendDir);
  }
  if (!bendDirNorm) return;

  if (preferredBend && dot3(bendDirNorm, preferredBend) < 0) {
    bendDirNorm = scale3(bendDirNorm, -1);
  }

  const targetDir = normalize3(add3(
    scale3(parentDir, Math.cos(clampedAngle)),
    scale3(bendDirNorm, Math.sin(clampedAngle))
  ));
  if (!targetDir) return;

  joints[childIdx] = add3(hinge, scale3(targetDir, childLen));
};
