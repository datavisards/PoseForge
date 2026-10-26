/**
 * poseDetector.js
 * 
 * Browser-based 2D pose detection using TensorFlow.js MoveNet.
 * Runs entirely client-side (WebGL-accelerated) — no server or GPU backend needed.
 * 
 * The 2D overlay uses fixed anatomical indices (person's own left/right)
 * regardless of batting handedness. This matches MoveNet's convention.
 */

import * as poseDetection from "@tensorflow-models/pose-detection";
import * as tf from "@tensorflow/tfjs";

// ─── Model State ────────────────────────────────────────────────────
let detector = null;
let isInitializing = false;
let initPromise = null;

// ─── Configuration ──────────────────────────────────────────────────
const MODEL_TYPE = poseDetection.SupportedModels.MoveNet;
const MODEL_CONFIG = {
  modelType: poseDetection.movenet.modelType.SINGLEPOSE_THUNDER,
  enableSmoothing: true,
};
const MIN_CONFIDENCE = 0.3;

async function initializeTensorFlowBackend() {
  // Explicitly initialize a registered backend before MoveNet loads its
  // weights. Otherwise TF.js can select WebGPU by priority while that backend
  // is still initializing, causing GraphModel.loadSync() to fail.
  try {
    const webglReady = await tf.setBackend("webgl");
    if (!webglReady) throw new Error("WebGL backend initialization returned false");
  } catch (err) {
    console.warn("[PoseDetector] WebGL unavailable; falling back to CPU:", err);
    const cpuReady = await tf.setBackend("cpu");
    if (!cpuReady) throw new Error("Unable to initialize a TensorFlow.js backend");
  }

  await tf.ready();
  console.log(`[PoseDetector] TensorFlow.js backend ready: ${tf.getBackend()}`);
}

// ─── Fixed Anatomical Keypoint Indices ──────────────────────────────
// These are the SAM-3D MHR joint indices for anatomical (person's) left/right.
// They do NOT change with batting handedness — the 2D overlay always shows
// positions as-detected by MoveNet.
export const ANATOMICAL_KEYPOINTS = {
  Pelvis: 0,
  Spine1: 34,
  Spine2: 35,
  Spine3: 36,
  Neck: 109,
  Head: 125,
  // Anatomical left (person's left side)
  L_Shoulder: 74,
  L_Elbow: 75,
  L_Wrist: 76,
  L_Hip: 1,
  L_Knee: 2,
  L_Ankle: 5,
  L_Foot: 7,
  // Anatomical right (person's right side)
  R_Shoulder: 38,
  R_Elbow: 39,
  R_Wrist: 40,
  R_Hip: 17,
  R_Knee: 18,
  R_Ankle: 20,
  R_Foot: 23,
};

// ─── Bone pairs for the 2D overlay ─────────────────────────────────
// Uses anatomical indices. No foot bones since MoveNet doesn't detect feet.
const AK = ANATOMICAL_KEYPOINTS;
export const OVERLAY_BONE_PAIRS = [
  [AK.Pelvis, AK.Spine1],
  [AK.Spine1, AK.Spine2],
  [AK.Spine2, AK.Spine3],
  [AK.Spine3, AK.Neck],
  [AK.Neck, AK.Head],
  [AK.Spine3, AK.L_Shoulder],
  [AK.L_Shoulder, AK.L_Elbow],
  [AK.L_Elbow, AK.L_Wrist],
  [AK.Spine3, AK.R_Shoulder],
  [AK.R_Shoulder, AK.R_Elbow],
  [AK.R_Elbow, AK.R_Wrist],
  [AK.Pelvis, AK.L_Hip],
  [AK.L_Hip, AK.L_Knee],
  [AK.L_Knee, AK.L_Ankle],
  [AK.Pelvis, AK.R_Hip],
  [AK.R_Hip, AK.R_Knee],
  [AK.R_Knee, AK.R_Ankle],
];

// ─── MoveNet Keypoint Index Map ─────────────────────────────────────
const MOVENET_KEYPOINTS = {
  nose: 0,
  left_eye: 1,
  right_eye: 2,
  left_ear: 3,
  right_ear: 4,
  left_shoulder: 5,
  right_shoulder: 6,
  left_elbow: 7,
  right_elbow: 8,
  left_wrist: 9,
  right_wrist: 10,
  left_hip: 11,
  right_hip: 12,
  left_knee: 13,
  right_knee: 14,
  left_ankle: 15,
  right_ankle: 16,
};

// ─── Fixed mapping: MoveNet → Anatomical indices ────────────────────
// MoveNet "left" = person's anatomical left, which matches our convention.
const MOVENET_TO_ANATOMICAL = [
  { moveNetIdx: MOVENET_KEYPOINTS.nose, anatIdx: AK.Head, label: "Head" },
  { moveNetIdx: MOVENET_KEYPOINTS.left_shoulder, anatIdx: AK.L_Shoulder, label: "L_Shoulder" },
  { moveNetIdx: MOVENET_KEYPOINTS.right_shoulder, anatIdx: AK.R_Shoulder, label: "R_Shoulder" },
  { moveNetIdx: MOVENET_KEYPOINTS.left_elbow, anatIdx: AK.L_Elbow, label: "L_Elbow" },
  { moveNetIdx: MOVENET_KEYPOINTS.right_elbow, anatIdx: AK.R_Elbow, label: "R_Elbow" },
  { moveNetIdx: MOVENET_KEYPOINTS.left_wrist, anatIdx: AK.L_Wrist, label: "L_Wrist" },
  { moveNetIdx: MOVENET_KEYPOINTS.right_wrist, anatIdx: AK.R_Wrist, label: "R_Wrist" },
  { moveNetIdx: MOVENET_KEYPOINTS.left_hip, anatIdx: AK.L_Hip, label: "L_Hip" },
  { moveNetIdx: MOVENET_KEYPOINTS.right_hip, anatIdx: AK.R_Hip, label: "R_Hip" },
  { moveNetIdx: MOVENET_KEYPOINTS.left_knee, anatIdx: AK.L_Knee, label: "L_Knee" },
  { moveNetIdx: MOVENET_KEYPOINTS.right_knee, anatIdx: AK.R_Knee, label: "R_Knee" },
  { moveNetIdx: MOVENET_KEYPOINTS.left_ankle, anatIdx: AK.L_Ankle, label: "L_Ankle" },
  { moveNetIdx: MOVENET_KEYPOINTS.right_ankle, anatIdx: AK.R_Ankle, label: "R_Ankle" },
];

// ─── Helpers ────────────────────────────────────────────────────────

function midpoint(kpA, kpB) {
  if (!kpA || !kpB) return null;
  if (kpA.score < MIN_CONFIDENCE || kpB.score < MIN_CONFIDENCE) return null;
  return {
    x: (kpA.x + kpB.x) / 2,
    y: (kpA.y + kpB.y) / 2,
    score: Math.min(kpA.score, kpB.score),
  };
}

function lerpPoint(a, b, t) {
  if (!a || !b) return null;
  return {
    x: a.x + (b.x - a.x) * t,
    y: a.y + (b.y - a.y) * t,
    score: Math.min(a.score, b.score),
  };
}

// ─── Public API ─────────────────────────────────────────────────────

/**
 * Initialize the pose detector. Safe to call multiple times — only loads once.
 * @returns {Promise<boolean>} true if initialization succeeded
 */
export async function initPoseDetector() {
  if (detector) return true;
  if (initPromise) return initPromise;

  isInitializing = true;
  initPromise = (async () => {
    try {
      console.log("[PoseDetector] Initializing MoveNet SinglePose.Thunder...");
      await initializeTensorFlowBackend();
      detector = await poseDetection.createDetector(MODEL_TYPE, MODEL_CONFIG);
      console.log("[PoseDetector] ✅ Model loaded successfully");

      // Warm up with a tiny canvas to force WebGL shader compilation
      const warmupCanvas = document.createElement("canvas");
      warmupCanvas.width = 64;
      warmupCanvas.height = 64;
      const ctx = warmupCanvas.getContext("2d");
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, 64, 64);
      await detector.estimatePoses(warmupCanvas);
      console.log("[PoseDetector] ✅ Warm-up complete");

      isInitializing = false;
      return true;
    } catch (err) {
      console.error("[PoseDetector] ❌ Failed to initialize:", err);
      detector = null;
      isInitializing = false;
      initPromise = null;
      return false;
    }
  })();

  return initPromise;
}

/**
 * Check if the pose detector is ready to use.
 */
export function isPoseDetectorReady() {
  return detector !== null;
}

/**
 * Check if the pose detector is currently initializing.
 */
export function isPoseDetectorInitializing() {
  return isInitializing;
}

/**
 * Detect 2D pose in an image element and return keypoints mapped to
 * fixed anatomical joint indices (no handedness swap).
 * 
 * @param {HTMLImageElement|HTMLCanvasElement} imageElement - The image to analyze
 * @param {number} [confidenceThreshold=0.3] - Minimum confidence to include a keypoint
 * @returns {Promise<Map<number, {x: number, y: number, score: number}> | null>}
 *          Map from anatomical joint index → {x, y in pixel coords of the natural image, score}
 */
export async function detectPose(imageElement, confidenceThreshold = MIN_CONFIDENCE) {
  if (!detector) {
    console.warn("[PoseDetector] Model not initialized. Initializing now...");
    const ready = await initPoseDetector();
    if (!ready || !detector) return null;
  }

  if (!imageElement) return null;

  try {
    // Force MoveNet to run on natural image dimensions to avoid CSS coordinate stretching
    let inputElement = imageElement;
    if (imageElement instanceof HTMLImageElement && imageElement.naturalWidth) {
      inputElement = document.createElement("canvas");
      inputElement.width = imageElement.naturalWidth;
      inputElement.height = imageElement.naturalHeight;
      const ctx = inputElement.getContext("2d");
      ctx.drawImage(imageElement, 0, 0);
    }

    const poses = await detector.estimatePoses(inputElement);
    if (!poses || poses.length === 0) return null;

    // Use the first (highest-confidence) detected person
    const pose = poses[0];
    const rawKeypoints = pose.keypoints;
    if (!rawKeypoints || rawKeypoints.length === 0) return null;

    const result = new Map();

    // Map direct MoveNet keypoints to anatomical indices
    MOVENET_TO_ANATOMICAL.forEach(({ moveNetIdx, anatIdx }) => {
      const kp = rawKeypoints[moveNetIdx];
      if (kp && kp.score >= confidenceThreshold) {
        result.set(anatIdx, { x: kp.x, y: kp.y, score: kp.score });
      }
    });

    // ── Synthetic joints ──
    const leftHip = rawKeypoints[MOVENET_KEYPOINTS.left_hip];
    const rightHip = rawKeypoints[MOVENET_KEYPOINTS.right_hip];
    const leftShoulder = rawKeypoints[MOVENET_KEYPOINTS.left_shoulder];
    const rightShoulder = rawKeypoints[MOVENET_KEYPOINTS.right_shoulder];

    // Pelvis = midpoint of hips
    const pelvis = midpoint(leftHip, rightHip);
    if (pelvis && pelvis.score >= confidenceThreshold) {
      result.set(AK.Pelvis, { x: pelvis.x, y: pelvis.y, score: pelvis.score });
    }

    // Neck = midpoint of shoulders
    const neck = midpoint(leftShoulder, rightShoulder);
    if (neck && neck.score >= confidenceThreshold) {
      result.set(AK.Neck, { x: neck.x, y: neck.y, score: neck.score });
    }

    // Spine points interpolated between Pelvis and Neck
    if (pelvis && neck) {
      const spine1 = lerpPoint(pelvis, neck, 0.33);
      const spine2 = lerpPoint(pelvis, neck, 0.50);
      const spine3 = lerpPoint(pelvis, neck, 0.67);

      if (spine1 && spine1.score >= confidenceThreshold) {
        result.set(AK.Spine1, { x: spine1.x, y: spine1.y, score: spine1.score });
      }
      if (spine2 && spine2.score >= confidenceThreshold) {
        result.set(AK.Spine2, { x: spine2.x, y: spine2.y, score: spine2.score });
      }
      if (spine3 && spine3.score >= confidenceThreshold) {
        result.set(AK.Spine3, { x: spine3.x, y: spine3.y, score: spine3.score });
      }
    }

    return result.size > 0 ? result : null;
  } catch (err) {
    console.error("[PoseDetector] Detection failed:", err);
    return null;
  }
}

/**
 * Create a per-frame cache for pose detection results.
 * Avoids re-running MoveNet when scrubbing back to previously-visited frames.
 */
export function createPoseCache() {
  const cache = new Map();

  return {
    get(frameIndex) {
      return cache.get(frameIndex) || null;
    },
    set(frameIndex, keypoints) {
      cache.set(frameIndex, keypoints);
    },
    has(frameIndex) {
      return cache.has(frameIndex);
    },
    clear() {
      cache.clear();
    },
    get size() {
      return cache.size;
    },
  };
}
