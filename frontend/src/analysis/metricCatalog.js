// Static catalogue data for the metric panels: labels, copy, display ranges,
// grade ordering, the built-in metric card configs and the skeleton diagram
// used by the Add/Edit Metric dialog.
export const METRIC_LABELS = {
  stanceWidth: "Stance Width",
  strideLength: "Stride Length",
  frontKneeAngle: "Front Knee Angle",
  frontFootOrientation: "Front Foot Orientation",
  trunkInclination: "Trunk Inclination",
  shoulderRotation: "Shoulder Rotation",
  hipRotation: "Hip Rotation",
  frontElbowAngle: "Front Elbow Angle",
  headPosition: "Head Position (relative)"
};

export const METRIC_DESCRIPTIONS = {
  stanceWidth: "Distance between the feet in the batting stance. A wider stance increases stability and balance, allowing the batter to delay commitment and react late to ball length.",
  strideLength: "Forward distance the front foot travels during the step. Shorter strides help maintain balance and control, while excessive stride length can overcommit the body and reduce shot accuracy.",
  frontKneeAngle: "Angle of the front knee when the ball is struck. A slightly flexed knee provides stability and shock absorption, while locking or collapsing the knee disrupts balance and control.",
  frontFootOrientation: "Angle of the front foot relative to the pitch direction. An inward-rotated front foot keeps hips from over-opening and helps maintain alignment for off-side strokes.",
  trunkInclination: "Forward lean of the torso during the peak of the backlift. This positions the head and eyes closer to the expected ball path, improving visual tracking and balance.",
  shoulderRotation: "Degree to which the shoulders are open at impact. Late shoulder opening supports shot control and direction, whereas early opening increases the risk of hitting across the line.",
  hipRotation: "Degree of hip opening at contact. Limited hip rotation indicates a control-based technique where precision is prioritised over raw power.",
  frontElbowAngle: "Angle of the leading arm elbow at contact. A moderately flexed elbow maintains a smooth bat arc and prevents excessive force that could reduce timing consistency.",
  headPosition: "Horizontal distance between the head and the bat–ball contact point. Keeping the head close to or slightly behind the ball improves visual alignment and increases the likelihood of clean contact."
};

export const METRIC_RANGES = {
  stanceWidth: {
    Elite: "0.40–0.55",
    Great: "0.35–0.40 or 0.55–0.60",
    Good: "0.30–0.35",
    Average: "0.25–0.30",
    Poor: "<0.25 or >0.60"
  },

  strideLength: {
    Elite: "0.20–0.45",
    Great: "0.45–0.55",
    Good: "0.55–0.65",
    Average: "0.65–0.80",
    Poor: "<0.20 or >0.80"
  },

  frontKneeAngle: {
    Elite: "140–155°",
    Great: "155–165°",
    Good: "130–140°",
    Average: "120–130°",
    Poor: "<120° or >165°"
  },

  frontFootOrientation: {
    Elite: "-45° to -35°",
    Great: "-35° to -25°",
    Good: "-25° to -15°",
    Average: "-15° to -5°",
    Poor: ">-5° or <-45°"
  },

  trunkInclination: {
    Elite: "62–77°",
    Great: "77–85°",
    Good: "55–62°",
    Average: "45–55°",
    Poor: "<45° or >85°"
  },

  shoulderRotation: {
    Elite: "25–55°",
    Great: "55–70°",
    Good: "15–25°",
    Average: "0–15°",
    Poor: "<0°"
  },

  hipRotation: {
    Elite: "30–55°",
    Great: "55–65°",
    Good: "20–30°",
    Average: "10–20°",
    Poor: "<10°"
  },

  frontElbowAngle: {
    Elite: "100–130°",
    Great: "130–145°",
    Good: "85–100°",
    Average: "70–85°",
    Poor: "<70° or >145°"
  },

  headPosition: {
    Elite: "-0.10 to 0.05 m",
    Great: "0.05–0.10 m",
    Good: "0.10–0.20 m",
    Average: "0.20–0.30 m",
    Poor: ">0.30 m"
  }
};

// ==================== CHAT ASSISTANT FUNCTIONS ====================

export const GRADE_PRIORITY = {
  Poor: 0,
  Average: 1,
  Good: 2,
  Great: 3,
  Elite: 4
};

export const GRADE_RANK = {
  Poor: 0,
  Average: 1,
  Good: 2,
  Great: 3,
  Elite: 4
};

export const IMPORTANT_PHASE_METRICS = {
  trunkInclination: "preBacklift",
  shoulderRotation: "backliftToContact",
  hipRotation: "backliftToContact",
  frontKneeAngle: "backliftToContact"
};

export const METRIC_UNITS = {
  stanceWidth: "m",
  strideLength: "m",
  frontKneeAngle: "deg",
  frontFootOrientation: "deg",
  trunkInclination: "deg",
  shoulderRotation: "deg",
  hipRotation: "deg",
  frontElbowAngle: "deg",
  headPosition: "m"
};

export const METRIC_REGION_MAP = {
  stanceWidth: "leg",
  strideLength: "leg",
  frontKneeAngle: "leg",
  frontFootOrientation: "leg",
  trunkInclination: "arm",
  shoulderRotation: "arm",
  hipRotation: "leg",
  frontElbowAngle: "arm",
  headPosition: "arm"
};

export const LOWER_BODY_CONFIG = [
  {
    key: "stanceWidth",
    label: "Stance Width",
    unit: "m",
    classifyKey: "stanceWidth",
    descriptionKey: "stanceWidth"
  },
  {
    key: "strideLength",
    label: "Stride Length",
    unit: "m",
    classifyKey: "strideLength",
    descriptionKey: "strideLength"
  },
  {
    key: "frontKneeAngle",
    label: "Front Knee Angle",
    unit: "°",
    classifyKey: "frontKneeAngle",
    descriptionKey: "frontKneeAngle"
  },
  {
    key: "frontFootOrientation",
    label: "Front Foot Orientation",
    unit: "°",
    classifyKey: "frontFootOrientation",
    descriptionKey: "frontFootOrientation"
  },
  {
    key: "hipRotation",
    label: "Hip Rotation",
    unit: "°",
    classifyKey: "hipRotation",
    descriptionKey: "hipRotation"
  }
];

export const UPPER_BODY_CONFIG = [
  {
    key: "trunkInclination",
    label: "Trunk Inclination",
    unit: "°",
    classifyKey: "trunkInclination",
    descriptionKey: "trunkInclination"
  },
  {
    key: "shoulderRotation",
    label: "Shoulder Rotation",
    unit: "°",
    classifyKey: "shoulderRotation",
    descriptionKey: "shoulderRotation"
  },
  {
    key: "frontElbowAngle",
    label: "Front Elbow Angle",
    unit: "°",
    classifyKey: "frontElbowAngle",
    descriptionKey: "frontElbowAngle"
  },
  {
    key: "headPosition",
    label: "Head Position (relative)",
    unit: "m",
    classifyKey: "headPosition",
    descriptionKey: "headPosition"
  }
];

// Skeleton points for the stretched display in the Add Metric dialog
export const SKELETON_DISPLAY_POINTS = {
  Head: { x: 100, y: 20, label: "Head" },
  Neck: { x: 100, y: 45, label: "Neck" },
  Spine3: { x: 100, y: 70, label: "Upper Spine" },
  Spine2: { x: 100, y: 95, label: "Mid Spine" },
  Spine1: { x: 100, y: 120, label: "Lower Spine" },
  Pelvis: { x: 100, y: 145, label: "Pelvis" },
  L_Shoulder: { x: 50, y: 60, label: "L Shoulder" },
  L_Elbow: { x: 25, y: 90, label: "L Elbow" },
  L_Wrist: { x: 10, y: 120, label: "L Wrist" },
  R_Shoulder: { x: 150, y: 60, label: "R Shoulder" },
  R_Elbow: { x: 175, y: 90, label: "R Elbow" },
  R_Wrist: { x: 190, y: 120, label: "R Wrist" },
  L_Hip: { x: 70, y: 155, label: "L Hip" },
  L_Knee: { x: 60, y: 210, label: "L Knee" },
  L_Ankle: { x: 50, y: 265, label: "L Ankle" },
  L_Foot: { x: 40, y: 285, label: "L Foot" },
  R_Hip: { x: 130, y: 155, label: "R Hip" },
  R_Knee: { x: 140, y: 210, label: "R Knee" },
  R_Ankle: { x: 150, y: 265, label: "R Ankle" },
  R_Foot: { x: 160, y: 285, label: "R Foot" }
};

export const SKELETON_DISPLAY_BONES = [
  ["Head", "Neck"],
  ["Neck", "Spine3"],
  ["Spine3", "Spine2"],
  ["Spine2", "Spine1"],
  ["Spine1", "Pelvis"],
  ["Spine3", "L_Shoulder"],
  ["L_Shoulder", "L_Elbow"],
  ["L_Elbow", "L_Wrist"],
  ["Spine3", "R_Shoulder"],
  ["R_Shoulder", "R_Elbow"],
  ["R_Elbow", "R_Wrist"],
  ["Pelvis", "L_Hip"],
  ["L_Hip", "L_Knee"],
  ["L_Knee", "L_Ankle"],
  ["L_Ankle", "L_Foot"],
  ["Pelvis", "R_Hip"],
  ["R_Hip", "R_Knee"],
  ["R_Knee", "R_Ankle"],
  ["R_Ankle", "R_Foot"]
];

export const COMMON_POINTS = ["Pelvis", "Spine1", "Spine2", "Spine3"];
export const UPPER_BODY_POINTS = ["Head", "Neck", "L_Shoulder", "L_Elbow", "L_Wrist", "R_Shoulder", "R_Elbow", "R_Wrist"];
export const LOWER_BODY_POINTS = ["L_Hip", "L_Knee", "L_Ankle", "L_Foot", "R_Hip", "R_Knee", "R_Ankle", "R_Foot"];
