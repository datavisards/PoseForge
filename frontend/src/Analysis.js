import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader";
import { Eye, EyeOff, RotateCw, Trash2, Plus, MessageCircle, Send, Mic, MicOff, X, Loader2, Undo2, Redo2, Pencil } from "lucide-react";
import { initPoseDetector, detectPose, createPoseCache, OVERLAY_BONE_PAIRS } from "./poseDetector";
import { readClientEnv } from "./utils/env";
import {
  loadExampleCatalog,
  loadExampleTimeline,
  seedExampleAssetCache,
  clearExampleAssetCache,
  exampleThumbnailUrl,
  exampleMeshUrl,
  exampleFrameImageUrl
} from "./examples/exampleClips";
import {
  extractFrameJoints,
  centerJointsOnPelvis,
  applyBoneConstraints,
  clampScalar,
  lerp3,
  dist3,
  solveIKChain,
  enforceHingeConstraint
} from "./analysis/skeletonMath";
import {
  KEYPOINT_HIGHLIGHT_COLOR,
  ANNOTATION_PRIMARY_COLOR,
  ANNOTATION_SECONDARY_COLOR,
  ANNOTATION_BONE_COLOR,
  createKeypoint,
  createConicalBone,
  createAxisGizmo
} from "./three/skeletonObjects";
import { getContiguousFrameGroups, computeBoundaryEaseWeights, computeTemporalGaussianWeights } from "./analysis/frameWeights";
import {
  METRIC_CLASSIFICATION_RANGES,
  toIntervals,
  toNumericInterval,
  gradeBaseColor,
  gradeBgColor,
  darkenHexColor
} from "./analysis/metricGrading";
import {
  METRIC_LABELS,
  METRIC_DESCRIPTIONS,
  METRIC_RANGES,
  GRADE_PRIORITY,
  GRADE_RANK,
  IMPORTANT_PHASE_METRICS,
  METRIC_UNITS,
  METRIC_REGION_MAP,
  LOWER_BODY_CONFIG,
  UPPER_BODY_CONFIG,
  SKELETON_DISPLAY_POINTS,
  SKELETON_DISPLAY_BONES,
  COMMON_POINTS,
  UPPER_BODY_POINTS,
  LOWER_BODY_POINTS
} from "./analysis/metricCatalog";
import {
  getDefaultCustomMetricRanges,
  getCustomMetricDomain,
  getDefaultCustomMetricData,
  inferGradeOrderFromRanges,
  rangesToBoundarySliders,
  boundarySlidersToRanges,
  validateCustomMetricRanges as validateCustomRangesForType,
  computeCustomMetricValue,
  classifyCustomMetric
} from "./analysis/customMetrics";
import {
  cloneFrameSequence,
  normalizeModifiedFrames,
  readSavedSequences,
  writeSavedSequences,
  formatSequenceTimestamp
} from "./analysis/savedSequences";
import {
  createUpperBodyFilters,
  computeLowerBodyMetrics as computeLowerBodyMetricsFromJoints,
  computeUpperBodyMetrics as computeUpperBodyMetricsFromJoints,
  getMetricValueFromJoints as computeMetricValueFromJoints
} from "./analysis/metricFormulas";
import { ensureTwoParagraphSuggestion, splitSuggestionSections, hasProblemAndFix } from "./analysis/suggestionText";
import {
  callAiAgent,
  API_NOT_CONFIGURED,
  getAiConfig,
  saveAiConfig,
  extractJsonObject,
  isSuggestionAgentBlocked,
  blockSuggestionAgentFor
} from "./ai/agentClient";
import {
  buildEditingAgentSystemPrompt,
  buildSuggestionAgentSystemPrompt,
  buildSuggestionAgentHumanPrompt
} from "./ai/prompts";


export default function Analysis() {
  const location = useLocation();
  const initialState = location.state || {};
  const [people, setPeople] = useState([]);
  const [selectedPerson, setSelectedPerson] = useState("");
  const [selectedShot, setSelectedShot] = useState(initialState.shot || "");
  const [selectedHandedness, setSelectedHandedness] = useState(initialState.handedness || "");
  const [selectedView, setSelectedView] = useState(initialState.view || "");
  const [heightCm, setHeightCm] = useState(initialState.heightCm || "");
  const [weightKg, setWeightKg] = useState(initialState.weightKg || "");
  // Kept for the commented-out pose-backend code paths.
  // eslint-disable-next-line no-unused-vars
  const [isUploading, setIsUploading] = useState(false);
  const [isFramesLoading, setIsFramesLoading] = useState(false);
  const [isMeshLoading, setIsMeshLoading] = useState(false);
  const [isPreloadingAssets, setIsPreloadingAssets] = useState(false);
  const [loadingProgress, setLoadingProgress] = useState(0);

  const person = selectedPerson;
  const shot = selectedShot;
  const handedness = selectedHandedness;
  const handednessNormalized = typeof handedness === "string"
    ? handedness.trim().toLowerCase()
    : "";
  const isLeftHandedBatsman = handednessNormalized === "left";
  const viewNormalized = typeof selectedView === "string"
    ? selectedView.trim().toLowerCase()
    : "";
  const isFrontView = viewNormalized === "front";

  const [frames, setFrames] = useState([]);
  const [currentFrameIndex, setCurrentFrameIndex] = useState(0);
  const [jointsData, setJointsData] = useState(null);
  const [frameImage, setFrameImage] = useState(null);
  const [frameImageRenderVersion, setFrameImageRenderVersion] = useState(0);
  const [showOverlay, setShowOverlay] = useState(true);
  const [overlay2DKeypoints, setOverlay2DKeypoints] = useState(null);
  const [isPoseDetecting, setIsPoseDetecting] = useState(false);
  const [poseDetectorReady, setPoseDetectorReady] = useState(false);
  const [upperBodyMetrics, setUpperBodyMetrics] = useState(null);
  const [lowerBodyMetrics, setLowerBodyMetrics] = useState(null);
  const [selectedMetric, setSelectedMetric] = useState(null);
  const [allFramesUpperMetrics, setAllFramesUpperMetrics] = useState([]);
  const [allFramesLowerMetrics, setAllFramesLowerMetrics] = useState([]);
  const [baselineUpperMetrics, setBaselineUpperMetrics] = useState([]);
  const [baselineLowerMetrics, setBaselineLowerMetrics] = useState([]);
  const [baselineInitialized, setBaselineInitialized] = useState(false);
  const [highlightedJoints, setHighlightedJoints] = useState([]);
  const [isPlaying, setIsPlaying] = useState(false);
  const [metricAnnotationVisible, setMetricAnnotationVisible] = useState(true);
  const [showOriginalSkeleton, setShowOriginalSkeleton] = useState(true);
  const [showingSkeletonView, setShowingSkeletonView] = useState(true);
  const [hasAnalyzed, setHasAnalyzed] = useState(false);
  // Pre-saved example clips replace the upload + SAM-3D pipeline.
  const [exampleCatalog, setExampleCatalog] = useState([]);
  const [isExampleDialogOpen, setIsExampleDialogOpen] = useState(true);
  const [isCatalogLoading, setIsCatalogLoading] = useState(true);
  const [activeExample, setActiveExample] = useState(null);
  const [exampleError, setExampleError] = useState(null);
  const [isApiDialogOpen, setIsApiDialogOpen] = useState(false);
  const [apiDraft, setApiDraft] = useState(getAiConfig);
  const [toastMessage, setToastMessage] = useState(null);
  const toastTimeoutRef = useRef(null);
  const apiPromptShownRef = useRef(false);
  const [isEditMode, setIsEditMode] = useState(false);
  const [isChangesBubbleOpen, setIsChangesBubbleOpen] = useState(false);
  const [changesSnapshot, setChangesSnapshot] = useState([]);
  const [userModifiedFrames, setUserModifiedFrames] = useState([]);
  const [editedVersion, setEditedVersion] = useState(0);

  // Undo/Redo history (max 5 entries each)
  const [undoHistory, setUndoHistory] = useState([]);
  const [redoHistory, setRedoHistory] = useState([]);
  const MAX_HISTORY = 5;
  const [movementNotice, setMovementNotice] = useState(null);
  const [hoveredKeypointPopup, setHoveredKeypointPopup] = useState(null);
  const [savedSequences, setSavedSequences] = useState([]);
  const [isSaveDialogOpen, setIsSaveDialogOpen] = useState(false);
  const [sequenceName, setSequenceName] = useState("");
  const [isSavingSequence, setIsSavingSequence] = useState(false);

  // Custom metric state
  const [customUpperMetrics, setCustomUpperMetrics] = useState([]);
  const [customLowerMetrics, setCustomLowerMetrics] = useState([]);
  const [builtInMetricOverrides, setBuiltInMetricOverrides] = useState({});
  const [isAddMetricDialogOpen, setIsAddMetricDialogOpen] = useState(false);
  const [addMetricTarget, setAddMetricTarget] = useState(null); // 'upper' or 'lower'
  const [editingMetricContext, setEditingMetricContext] = useState(null); // { key, target }
  const [customRangeError, setCustomRangeError] = useState("");
  const [activeCustomRangeHandle, setActiveCustomRangeHandle] = useState(null);
  const [selectedJointPanel, setSelectedJointPanel] = useState(null); // { jointIndex, label }
  const [newMetricData, setNewMetricData] = useState({
    name: "",
    description: "",
    type: "angle", // 'angle' or 'distance'
    selectedPoints: [],
    ranges: {
      direction: "asc",
      gradeOrder: ["elite", "great", "good", "average"],
      minLimit: 0,
      maxLimit: 180,
      elite: { min: 30, max: 60 },
      great: { min: 60, max: 90 },
      good: { min: 90, max: 120 },
      average: { min: 120, max: 150 }
    },
    phases: [] // Array of selected phases: 'preBacklift', 'backliftToContact', 'postContact'
  });

  // Chat state for skeleton editing assistant
  const [isChatOpen, setIsChatOpen] = useState(false);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [isChatLoading, setIsChatLoading] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [chatError, setChatError] = useState(null);
  const [metricSuggestionTextMap, setMetricSuggestionTextMap] = useState({});
  const [metricSuggestionLoadingMap, setMetricSuggestionLoadingMap] = useState({});
  const recognitionRef = useRef(null);
  const chatContainerRef = useRef(null);
  const metricSuggestionInFlightRef = useRef(new Set());

  const meshContainerRef = useRef(null);
  const frameViewerImageRef = useRef(null);
  const frameViewerOverlayRef = useRef(null);
  const skeletonContainerRef = useRef(null);
  const skeletonPanelRef = useRef(null);
  const meshWrapperRef = useRef(null);
  const skeletonWrapperRef = useRef(null);
  const meshRendererRef = useRef(null);
  const skeletonRendererRef = useRef(null);
  const meshCleanupRef = useRef(null);
  const sharedRotationRef = useRef({ x: 0, y: 0, z: 0 });
  const sharedRotationQuatRef = useRef(new THREE.Quaternion());
  const sharedZoomRef = useRef(1);
  const meshCameraRef = useRef(null);
  const skeletonCameraRef = useRef(null);
  const meshCameraBaseRef = useRef(new THREE.Vector3(0, 1, 1));
  const skeletonCameraBaseRef = useRef(new THREE.Vector3(0, 6.2, 12));
  const isDraggingRef = useRef(false);
  const previousMouseRef = useRef({ x: 0, y: 0 });
  const smoothedAnglesRef = useRef({});
  const skeletonGroupRef = useRef(null);
  const originalSkeletonGroupRef = useRef(null);
  const selectedMetricRef = useRef(null);
  const highlightedJointsRef = useRef([]);
  const metricAnnotationVisibleRef = useRef(true);
  const showOriginalSkeletonRef = useRef(true);
  const skeletonFramesRef = useRef([]);
  const restBoneLengthsRef = useRef([]);
  const restFramesRef = useRef([]);
  const isEditModeRef = useRef(false);
  const saveToUndoHistoryRef = useRef(null);
  const selectedJointIndexRef = useRef(null);
  const gizmoGroupRef = useRef(null);
  const axisMeshesRef = useRef([]);
  const movementTimeoutRef = useRef(null);
  // Kept for the commented-out pose-backend code paths.
  // eslint-disable-next-line no-unused-vars
  const fileInputRef = useRef(null);
  const personLoadRequestRef = useRef(0);
  const customRangeBarRef = useRef(null);
  const selectJointForPanelRef = useRef(null);
  const poseCacheRef = useRef(createPoseCache());
  const poseDetectionAbortRef = useRef(0);
  const poseDetectionRunningRef = useRef(false);
  const pendingPoseDetectionRef = useRef(null);
  const currentFrameIndexRef = useRef(currentFrameIndex);
  const frameImageLoadRequestRef = useRef(0);
  const activeExampleRef = useRef(null);
  const trendChartSizeCacheRef = useRef(new Map());
  // Kept for the commented-out pose-backend code paths.
  // eslint-disable-next-line no-unused-vars
  const API = readClientEnv("REACT_APP_NGROK_CHANNEL") || readClientEnv("REACT_APP_API_BASE");
  const savedSequenceStorageKey = `saved_sequences_${person}`;


  useEffect(() => {
    selectedMetricRef.current = selectedMetric;
  }, [selectedMetric]);

  useEffect(() => {
    activeExampleRef.current = activeExample;
  }, [activeExample]);

  // The pose backend is not called while the app runs on pre-saved examples,
  // so a missing API base URL is no longer an error.
  // useEffect(() => {
  //   if (!API) {
  //     console.error(
  //       "Missing API base URL. Set REACT_APP_NGROK_CHANNEL or REACT_APP_API_BASE in the project root .env, then restart the dev server."
  //     );
  //   }
  // }, [API]);

  useEffect(() => {
    highlightedJointsRef.current = highlightedJoints;
  }, [highlightedJoints]);

  useEffect(() => {
    metricAnnotationVisibleRef.current = metricAnnotationVisible;
  }, [metricAnnotationVisible]);

  useEffect(() => {
    showOriginalSkeletonRef.current = showOriginalSkeleton;
    if (originalSkeletonGroupRef.current) {
      originalSkeletonGroupRef.current.visible = showOriginalSkeleton;
    }
  }, [showOriginalSkeleton]);

  useEffect(() => {
    isEditModeRef.current = isEditMode;
    if (!isEditMode) setSelectedJointPanel(null);
  }, [isEditMode]);

  useEffect(() => {
    if (isEditMode) {
      setHoveredKeypointPopup(null);
    }
  }, [isEditMode]);

  useEffect(() => {
    return () => {
      if (movementTimeoutRef.current) {
        clearTimeout(movementTimeoutRef.current);
        movementTimeoutRef.current = null;
      }
      if (meshCleanupRef.current) {
        meshCleanupRef.current();
        meshCleanupRef.current = null;
      }
      if (meshRendererRef.current) {
        meshRendererRef.current.dispose();
        meshRendererRef.current = null;
      }
      if (skeletonRendererRef.current) {
        skeletonRendererRef.current.dispose();
        skeletonRendererRef.current = null;
      }
    };
  }, []);

  // Auto-play frame sequence
  useEffect(() => {
    if (!isPlaying || frames.length === 0) return;

    const interval = setInterval(() => {
      setCurrentFrameIndex((prev) => {
        if (prev < frames.length - 1) {
          return prev + 1;
        } else {
          setIsPlaying(false);
          return prev;
        }
      });
    }, 100);

    return () => clearInterval(interval);
  }, [isPlaying, frames.length]);

  useEffect(() => {
    smoothedAnglesRef.current = {};
    // Reset baseline when loading a new person/shot
    setBaselineUpperMetrics([]);
    setBaselineLowerMetrics([]);
    setBaselineInitialized(false);
    // Clear undo/redo history for new person
    setUndoHistory([]);
    setRedoHistory([]);
    setIsChangesBubbleOpen(false);
    setChangesSnapshot([]);
    setUserModifiedFrames([]);
    setBuiltInMetricOverrides({});
    // Clear pose detection cache for new person
    poseCacheRef.current.clear();
    setOverlay2DKeypoints(null);
    poseDetectionAbortRef.current += 1;
  }, [person]);

  // Initialize the pose detector (MoveNet) on mount
  useEffect(() => {
    initPoseDetector().then((ready) => {
      setPoseDetectorReady(ready);
    });
  }, []);

  // Run 2D pose detection whenever a new frame image is rendered
  if (currentFrameIndexRef.current !== currentFrameIndex) {
    // Invalidate the previous frame during render, before a cached image can
    // fire its load event. A passive effect is too late for blob URLs.
    poseDetectionAbortRef.current += 1;
  }
  currentFrameIndexRef.current = currentFrameIndex;

  const runPoseDetectionOnCurrentFrame = useCallback(async (imageElement, frameIndex) => {
    const imgEl = imageElement || frameViewerImageRef.current;
    if (!imgEl || !imgEl.naturalWidth || !imgEl.naturalHeight) return;
    if (!poseDetectorReady) return;

    const frameIdx = Number.isInteger(frameIndex) ? frameIndex : currentFrameIndexRef.current;
    const imageSrc = imgEl.currentSrc || imgEl.src;

    // Check cache first
    if (poseCacheRef.current.has(frameIdx)) {
      if (currentFrameIndexRef.current === frameIdx) {
        setOverlay2DKeypoints(poseCacheRef.current.get(frameIdx));
      }
      return;
    }

    const requestId = ++poseDetectionAbortRef.current;
    const requestedDetection = { imgEl, frameIdx, imageSrc, requestId };

    // MoveNet's detector is not safe or useful to run concurrently. During
    // playback, retain only the newest requested frame and process it as soon
    // as the current inference finishes.
    if (poseDetectionRunningRef.current) {
      pendingPoseDetectionRef.current = requestedDetection;
      return;
    }

    poseDetectionRunningRef.current = true;
    setIsPoseDetecting(true);
    try {
      let detection = requestedDetection;
      while (detection) {
        pendingPoseDetectionRef.current = null;

        const sourceStillMatches =
          (detection.imgEl.currentSrc || detection.imgEl.src) === detection.imageSrc;
        if (sourceStillMatches && !poseCacheRef.current.has(detection.frameIdx)) {
          const keypoints = await detectPose(detection.imgEl);
          poseCacheRef.current.set(detection.frameIdx, keypoints);

          if (
            currentFrameIndexRef.current === detection.frameIdx &&
            poseDetectionAbortRef.current === detection.requestId
          ) {
            setOverlay2DKeypoints(keypoints);
          }
        }

        detection = pendingPoseDetectionRef.current;
      }
    } catch (err) {
      console.error("Pose detection error:", err);
    } finally {
      poseDetectionRunningRef.current = false;
      setIsPoseDetecting(false);
    }
  }, [poseDetectorReady]);

  useEffect(() => {
    // Never display keypoints from the previous frame while the next image is
    // loading. Restore an existing cached result when scrubbing backwards.
    setOverlay2DKeypoints(
      poseCacheRef.current.has(currentFrameIndex)
        ? poseCacheRef.current.get(currentFrameIndex)
        : null
    );
  }, [currentFrameIndex]);

  const recordUserModifiedFrame = useCallback((frameIdx) => {
    if (!Number.isInteger(frameIdx) || frameIdx < 0) return;
    setUserModifiedFrames((prev) => {
      const now = Date.now();
      const existing = prev.find((entry) => entry.frameIndex === frameIdx);
      if (existing) {
        return prev
          .map((entry) => (
            entry.frameIndex === frameIdx
              ? {
                ...entry,
                editCount: (entry.editCount || 0) + 1,
                lastEditedAt: now
              }
              : entry
          ))
          .sort((a, b) => b.lastEditedAt - a.lastEditedAt);
      }
      return [{ frameIndex: frameIdx, editCount: 1, lastEditedAt: now }, ...prev];
    });
  }, []);

  useEffect(() => {
    if (!person) {
      setSavedSequences([]);
      return;
    }
    setSavedSequences(getSavedSequencesFromLocal());
  }, [person, savedSequenceStorageKey]);

  useEffect(() => {
    // Clear cached LLM suggestions when loading a new person/shot/view context.
    setMetricSuggestionTextMap({});
    setMetricSuggestionLoadingMap({});
    metricSuggestionInFlightRef.current.clear();
  }, [person, shot, handedness, selectedView]);

  useEffect(() => {
    // Require explicit Analyze click whenever core analysis inputs change.
    setHasAnalyzed(false);
  }, [person, shot, handedness, selectedView, heightCm, weightKg]);

  // Dynamic major keypoints based on handedness
  const majorKeypoints = useMemo(() => {
    // L_* means leading side and R_* means trailing side in batting stance.
    // For right-handed batsmen: leading=anatomical left, trailing=anatomical right.
    // For left-handed batsmen: leading=anatomical right, trailing=anatomical left.
    return {
      Pelvis: 0,
      Spine1: 34,
      Spine2: 35,
      Spine3: 36,
      Neck: 109,
      Head: 125,

      // Upper body
      L_Shoulder: isLeftHandedBatsman ? 38 : 74,
      L_Elbow: isLeftHandedBatsman ? 39 : 75,
      L_Wrist: isLeftHandedBatsman ? 40 : 76,

      R_Shoulder: isLeftHandedBatsman ? 74 : 38,
      R_Elbow: isLeftHandedBatsman ? 75 : 39,
      R_Wrist: isLeftHandedBatsman ? 76 : 40,

      // Lower body
      L_Hip: isLeftHandedBatsman ? 17 : 1,
      L_Knee: isLeftHandedBatsman ? 18 : 2,
      L_Ankle: isLeftHandedBatsman ? 20 : 5,
      L_Foot: isLeftHandedBatsman ? 23 : 7,

      R_Hip: isLeftHandedBatsman ? 1 : 17,
      R_Knee: isLeftHandedBatsman ? 2 : 18,
      R_Ankle: isLeftHandedBatsman ? 5 : 20,
      R_Foot: isLeftHandedBatsman ? 7 : 23
    };
  }, [isLeftHandedBatsman]);

  // Metric to joints mapping based on handedness
  const getMetricJointsMap = () => {
    return {
      // Lower Body Metrics
      stanceWidth: [majorKeypoints.L_Ankle, majorKeypoints.R_Ankle],
      strideLength: [majorKeypoints.L_Ankle, majorKeypoints.R_Ankle],
      frontKneeAngle: [majorKeypoints.L_Hip, majorKeypoints.L_Knee, majorKeypoints.L_Ankle],
      frontFootOrientation: [majorKeypoints.L_Ankle, majorKeypoints.L_Foot],

      // Upper Body Metrics
      trunkInclination: [majorKeypoints.Pelvis, majorKeypoints.Spine3, majorKeypoints.Neck],
      shoulderRotation: [majorKeypoints.L_Shoulder, majorKeypoints.L_Elbow, majorKeypoints.R_Shoulder, majorKeypoints.R_Elbow],
      hipRotation: [majorKeypoints.L_Hip, majorKeypoints.L_Knee, majorKeypoints.R_Hip, majorKeypoints.R_Knee],
      frontElbowAngle: [majorKeypoints.L_Shoulder, majorKeypoints.L_Elbow, majorKeypoints.L_Wrist],
      headPosition: [majorKeypoints.Pelvis, majorKeypoints.Head]
    };
  };

  const getCustomMetricByKey = (metricKey) => (
    [...customUpperMetrics, ...customLowerMetrics].find((metric) => metric?.key === metricKey) || null
  );

  const getMetricJointIndices = (metricKey) => {
    if (!metricKey) return [];
    const metricJointsMap = getMetricJointsMap();
    if (metricJointsMap[metricKey]) return metricJointsMap[metricKey];
    const customMetric = getCustomMetricByKey(metricKey);
    return Array.isArray(customMetric?.selectedPoints) ? customMetric.selectedPoints : [];
  };

  // Saved-sequence storage lives in ./analysis/savedSequences; these wrappers
  // bind the per-person storage key.
  function getSavedSequencesFromLocal() {
    return readSavedSequences(savedSequenceStorageKey);
  }

  function persistSavedSequencesToLocal(list) {
    writeSavedSequences(savedSequenceStorageKey, list);
  }

  const handleSaveSequence = async () => {
    const trimmedName = sequenceName.trim();
    if (!trimmedName) return;
    if (!skeletonFramesRef.current || skeletonFramesRef.current.length === 0) return;

    const framesToSave = cloneFrameSequence(skeletonFramesRef.current);
    const sequenceRecord = {
      id: `${Date.now()}_${Math.random().toString(36).slice(2, 9)}`,
      name: trimmedName,
      person,
      shot,
      handedness,
      view: viewNormalized,
      createdAt: new Date().toISOString(),
      frames: framesToSave,
      frameCount: framesToSave.length,
      userModifiedFrames: userModifiedFrames
    };

    setIsSavingSequence(true);
    try {
      const localList = getSavedSequencesFromLocal();
      const updated = [sequenceRecord, ...localList];
      persistSavedSequencesToLocal(updated);
      setSavedSequences(updated);
    } catch {
      // no-op: local persistence is primary path for this API
    } finally {
      setIsSavingSequence(false);
      setIsSaveDialogOpen(false);
      setSequenceName("");
      setMovementNotice(`Saved sequence "${trimmedName}".`);
      if (movementTimeoutRef.current) {
        clearTimeout(movementTimeoutRef.current);
      }
      movementTimeoutRef.current = setTimeout(() => {
        setMovementNotice(null);
        movementTimeoutRef.current = null;
      }, 2500);
    }
  };

  const handleLoadSequence = (sequence) => {
    if (!sequence || !Array.isArray(sequence.frames) || sequence.frames.length === 0) return;

    // Save to undo history before loading sequence
    saveToUndoHistory();

    skeletonFramesRef.current = cloneFrameSequence(sequence.frames);
    setUserModifiedFrames(normalizeModifiedFrames(sequence.userModifiedFrames || []));
    setCurrentFrameIndex(0);
    setEditedVersion((v) => v + 1);
    setMovementNotice(`Loaded "${sequence.name}" (${sequence.frameCount || sequence.frames.length} frames).`);
    if (movementTimeoutRef.current) {
      clearTimeout(movementTimeoutRef.current);
    }
    movementTimeoutRef.current = setTimeout(() => {
      setMovementNotice(null);
      movementTimeoutRef.current = null;
    }, 3000);
  };

  const handleDeleteSequence = (sequenceId) => {
    if (!sequenceId) return;
    const updated = savedSequences.filter((sequence) => sequence.id !== sequenceId);
    setSavedSequences(updated);
    persistSavedSequencesToLocal(updated);
  };

  // Pre-saved examples replace GET /people — the detected-person list is just
  // the example the user picked.
  // const loadPeople = useCallback(async () => {
  //   try {
  //     const response = await fetch(`${API}/people`, {
  //       cache: "no-store",
  //       headers: {
  //         'ngrok-skip-browser-warning': 'true'
  //       }
  //     });
  //     if (!response.ok) return [];
  //     const data = await response.json();
  //     const normalized = Array.isArray(data) ? data : [];
  //     setPeople(normalized);
  //     return normalized;
  //   } catch (err) {
  //     console.error("Error loading people:", err);
  //     return [];
  //   }
  // }, [API]);

  // Kept for the commented-out pose-backend code paths.
  // eslint-disable-next-line no-unused-vars
  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  // Kept for the commented-out pose-backend code paths.
  // eslint-disable-next-line no-unused-vars
  const clearPersonAssetCache = (pid) => {
    if (!pid) return;
    const keysToDelete = [];
    for (let i = 0; i < sessionStorage.length; i += 1) {
      const key = sessionStorage.key(i);
      if (!key) continue;
      if (key.startsWith(`glb_file_${pid}_`) || key.startsWith(`frame_image_${pid}_`)) {
        keysToDelete.push(key);
      }
    }
    keysToDelete.forEach((key) => sessionStorage.removeItem(key));
  };

  // Example assets are static files, so "preloading" is just pointing the
  // viewer's sessionStorage cache at their URLs — no blobs to download.
  const preloadAssetsForPerson = useCallback((pid, frameFiles, clip) => {
    if (!pid || !clip || !Array.isArray(frameFiles) || frameFiles.length === 0) return;

    setIsPreloadingAssets(true);
    setLoadingProgress(0);
    clearExampleAssetCache(pid);
    seedExampleAssetCache(clip, pid, frameFiles);
    setLoadingProgress(100);
    setIsPreloadingAssets(false);
  }, []);

  // Previously this downloaded every glb and frame image from the backend:
  // const preloadAssetsForPerson = useCallback(async (pid, frameFiles) => {
  //   if (!pid || !Array.isArray(frameFiles) || frameFiles.length === 0) return;
  //
  //   setIsPreloadingAssets(true);
  //   setLoadingProgress(0);
  //   clearPersonAssetCache(pid);
  //
  //   const totalTasks = frameFiles.length * 2;
  //   let completedTasks = 0;
  //   const updateProgress = () => {
  //     completedTasks += 1;
  //     setLoadingProgress(Math.min(100, Math.round((completedTasks / totalTasks) * 100)));
  //   };
  //
  //   try {
  //     for (let i = 0; i < frameFiles.length; i += 1) {
  //       const frameFile = frameFiles[i];
  //       const modelRes = await fetch(`${API}/models/${pid}/${frameFile}`, {
  //         cache: "no-store",
  //         headers: { 'ngrok-skip-browser-warning': 'true' }
  //       });
  //       if (modelRes.ok) {
  //         const modelBlob = await modelRes.blob();
  //         sessionStorage.setItem(`glb_file_${pid}_${i}`, URL.createObjectURL(modelBlob));
  //       }
  //       updateProgress();
  //     }
  //
  //     for (let i = 0; i < frameFiles.length; i += 1) {
  //       const frameImageName = frameFiles[i].replace(".glb", ".jpg");
  //       const imageRes = await fetch(`${API}/frames/${frameImageName}`, {
  //         cache: "no-store",
  //         headers: { 'ngrok-skip-browser-warning': 'true' }
  //       });
  //       if (imageRes.ok) {
  //         const imageBlob = await imageRes.blob();
  //         sessionStorage.setItem(`frame_image_${pid}_${i}`, URL.createObjectURL(imageBlob));
  //       }
  //       updateProgress();
  //     }
  //   } finally {
  //     setLoadingProgress(100);
  //     setIsPreloadingAssets(false);
  //   }
  // }, [API]);

  // useEffect(() => {
  //   loadPeople();
  // }, [loadPeople]);

  // Read the example catalogue once on mount and show the picker straight away.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      setIsCatalogLoading(true);
      const clips = await loadExampleCatalog();
      if (cancelled) return;
      setExampleCatalog(clips);
      setIsCatalogLoading(false);
      if (clips.length === 0) {
        setExampleError("No examples found in public/examples.");
      }
    })();
    return () => {
      cancelled = true;
    };
  }, []);


  // Upload is disabled while the app runs on pre-saved examples; the button now
  // reopens the example picker instead of POSTing a video to the pipeline.
  // const handleVideoUpload = async (event) => {
  //   const file = event.target.files?.[0];
  //   if (!file) return;
  //
  //   setIsUploading(true);
  //   try {
  //     const formData = new FormData();
  //     formData.append("video", file);
  //     const response = await fetch(`${API}/upload`, {
  //       method: "POST",
  //       body: formData
  //     });
  //     if (!response.ok) {
  //       throw new Error("Upload request failed");
  //     }
  //     const payload = await response.json().catch(() => ({}));
  //     const processedPeople = Array.isArray(payload?.people) ? payload.people : [];
  //     const clearAssetCaches = () => {
  //       const keysToDelete = [];
  //       for (let i = 0; i < sessionStorage.length; i += 1) {
  //         const key = sessionStorage.key(i);
  //         if (!key) continue;
  //         if (key.startsWith("glb_file_") || key.startsWith("frame_image_")) {
  //           keysToDelete.push(key);
  //         }
  //       }
  //       keysToDelete.forEach((key) => sessionStorage.removeItem(key));
  //     };
  //     clearAssetCaches();
  //
  //     if (processedPeople.length > 0) {
  //       const normalized = [...processedPeople].sort();
  //       setPeople(normalized);
  //     }
  //     await loadPeople();
  //     setSelectedPerson("");
  //     setCurrentFrameIndex(0);
  //     setShowingSkeletonView(true);
  //   } catch (err) {
  //     console.error("Upload failed:", err);
  //     alert("Upload failed. Backend not running.");
  //   } finally {
  //     setIsUploading(false);
  //     event.target.value = "";
  //   }
  // };

  const loadFrameImage = async (index) => {
    const requestId = ++frameImageLoadRequestRef.current;
    try {
      if (frames.length === 0) return;
      const frameFilename = frames[index];
      if (!frameFilename) return;

      const cachedUrl = sessionStorage.getItem(`frame_image_${person}_${index}`);
      if (cachedUrl) {
        if (
          frameImageLoadRequestRef.current === requestId &&
          currentFrameIndexRef.current === index
        ) {
          setFrameImage(cachedUrl);
        }
        return;
      }

      // Cache miss: resolve the static example URL instead of calling
      // GET /frames/{filename} on the pose backend.
      const clip = activeExampleRef.current;
      if (!clip) return;
      const url = exampleFrameImageUrl(clip, frameFilename.replace(".glb", ""));
      sessionStorage.setItem(`frame_image_${person}_${index}`, url);
      if (
        frameImageLoadRequestRef.current === requestId &&
        currentFrameIndexRef.current === index
      ) {
        setFrameImage(url);
      }

      // const frameImageName = frameFilename.replace(".glb", ".jpg");
      // const imgRes = await fetch(`${API}/frames/${frameImageName}`, {
      //   headers: { 'ngrok-skip-browser-warning': 'true' }
      // });
      //
      // if (imgRes.ok) {
      //   const blob = await imgRes.blob();
      //   const url = URL.createObjectURL(blob);
      //   sessionStorage.setItem(`frame_image_${person}_${index}`, url);
      //   if (
      //     frameImageLoadRequestRef.current === requestId &&
      //     currentFrameIndexRef.current === index
      //   ) {
      //     setFrameImage(url);
      //   }
      // }
    } catch (err) {
      console.error("Error loading frame image:", err);
    }
  };

  const applySharedObjectRotation = useCallback(() => {
    const euler = new THREE.Euler().setFromQuaternion(sharedRotationQuatRef.current, "XYZ");
    sharedRotationRef.current = { x: euler.x, y: euler.y, z: euler.z };

    if (meshWrapperRef.current) {
      meshWrapperRef.current.setRotationFromQuaternion(sharedRotationQuatRef.current);
    }
    if (skeletonWrapperRef.current) {
      skeletonWrapperRef.current.setRotationFromQuaternion(sharedRotationQuatRef.current);
    }
  }, []);

  const applySharedCameraZoom = useCallback(() => {
    const zoom = Math.max(0.45, Math.min(3, sharedZoomRef.current));
    sharedZoomRef.current = zoom;

    if (meshCameraRef.current) {
      meshCameraRef.current.position.copy(meshCameraBaseRef.current).multiplyScalar(zoom);
      meshCameraRef.current.lookAt(0, 0, 0);
      meshCameraRef.current.updateProjectionMatrix();
    }
    if (skeletonCameraRef.current) {
      skeletonCameraRef.current.position.copy(skeletonCameraBaseRef.current).multiplyScalar(zoom);
      skeletonCameraRef.current.lookAt(0, 0, 0);
      skeletonCameraRef.current.updateProjectionMatrix();
    }
  }, []);

  const setupMouseControls = useCallback((container, isMesh = false) => {
    if (!container) return () => { };

    let dragMode = null;
    let lastArcballVec = null;
    const clamp = (v, min, max) => Math.max(min, Math.min(max, v));
    const mapToArcball = (clientX, clientY) => {
      const rect = container.getBoundingClientRect();
      const size = Math.max(1, Math.min(rect.width, rect.height));
      const nx = ((clientX - rect.left) / size) * 2 - (rect.width / size);
      const ny = (rect.height / size) - ((clientY - rect.top) / size) * 2;
      const lenSq = nx * nx + ny * ny;
      const vec = new THREE.Vector3(nx, ny, 0);
      if (lenSq <= 1) {
        vec.z = Math.sqrt(1 - lenSq);
      } else {
        vec.normalize();
      }
      return vec.normalize();
    };

    const onMouseDown = (e) => {
      if (isEditModeRef.current) return;
      if (e.button === 0 && !e.altKey) {
        dragMode = "orbit";
        lastArcballVec = mapToArcball(e.clientX, e.clientY);
      } else if (e.button === 2 || (e.button === 0 && e.altKey)) {
        dragMode = "roll";
        previousMouseRef.current = { x: e.clientX, y: e.clientY };
      } else {
        return;
      }

      e.preventDefault();
      isDraggingRef.current = true;
    };

    const onMouseMove = (e) => {
      if (isEditModeRef.current) return;
      if (!isDraggingRef.current) return;
      if (dragMode === "orbit") {
        const currentVec = mapToArcball(e.clientX, e.clientY);
        if (!lastArcballVec) {
          lastArcballVec = currentVec;
          return;
        }
        const axis = new THREE.Vector3().crossVectors(lastArcballVec, currentVec);
        const axisLen = axis.length();
        if (axisLen > 1e-5) {
          axis.normalize();
          const angle = Math.acos(clamp(lastArcballVec.dot(currentVec), -1, 1)) * 1.35;
          const deltaQ = new THREE.Quaternion().setFromAxisAngle(axis, angle);
          sharedRotationQuatRef.current.premultiply(deltaQ).normalize();
          applySharedObjectRotation();
        }
        lastArcballVec = currentVec;
        return;
      }
      if (dragMode === "roll") {
        const deltaX = e.clientX - previousMouseRef.current.x;
        const roll = deltaX * 0.008;
        const deltaQ = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), roll);
        sharedRotationQuatRef.current.premultiply(deltaQ).normalize();
        applySharedObjectRotation();
        previousMouseRef.current = { x: e.clientX, y: e.clientY };
      }
    };

    const onMouseUp = () => {
      isDraggingRef.current = false;
      dragMode = null;
      lastArcballVec = null;
    };

    const onWheel = (e) => {
      if (isEditModeRef.current) return;
      e.preventDefault();
      const zoomFactor = Math.exp(e.deltaY * 0.0012);
      sharedZoomRef.current *= zoomFactor;
      applySharedCameraZoom();
    };

    const onContextMenu = (e) => {
      if (!isEditModeRef.current) {
        e.preventDefault();
      }
    };

    container.addEventListener("mousedown", onMouseDown);
    container.addEventListener("mousemove", onMouseMove);
    container.addEventListener("mouseup", onMouseUp);
    container.addEventListener("mouseleave", onMouseUp);
    container.addEventListener("wheel", onWheel, { passive: false });
    container.addEventListener("contextmenu", onContextMenu);

    return () => {
      container.removeEventListener("mousedown", onMouseDown);
      container.removeEventListener("mousemove", onMouseMove);
      container.removeEventListener("mouseup", onMouseUp);
      container.removeEventListener("mouseleave", onMouseUp);
      container.removeEventListener("wheel", onWheel);
      container.removeEventListener("contextmenu", onContextMenu);
    };
  }, [applySharedObjectRotation, applySharedCameraZoom]);

  const buildMajorBones = () => ([
    ["Pelvis", "Spine1"],
    ["Spine1", "Spine2"],
    ["Spine2", "Spine3"],
    ["Spine3", "Neck"],
    ["Neck", "Head"],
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
    ["R_Ankle", "R_Foot"],
  ]);

  const buildMajorBoneIndices = () =>
    buildMajorBones().map(([a, b]) => [majorKeypoints[a], majorKeypoints[b]]);

  const formatJointName = (name) => {
    if (typeof name !== "string") return "";
    if (name.startsWith("L_")) return `L (${"Leading"}) ${name.slice(2).replace("_", " ")}`;
    if (name.startsWith("R_")) return `R (${"Trailing"}) ${name.slice(2).replace("_", " ")}`;
    return name.replace("_", " ");
  };

  const getJointLabel = useCallback((index) => {
    const entries = Object.entries(majorKeypoints);
    for (let i = 0; i < entries.length; i++) {
      const [name, idx] = entries[i];
      if (idx === index) return formatJointName(name);
    }
    return `Joint ${index}`;
  }, [majorKeypoints]);

  // Keep ref current so Three.js handlers and callbacks can open the panel without closure staleness issues
  selectJointForPanelRef.current = (jointIndex) => {
    if (jointIndex == null) {
      setSelectedJointPanel(null);
    } else {
      setSelectedJointPanel({ jointIndex, label: getJointLabel(jointIndex) });
    }
  };

  const computeChangesAgainstOriginalPose = useCallback(() => {
    const currentFrames = skeletonFramesRef.current || [];
    const originalFrames = restFramesRef.current || [];
    const frameCount = Math.min(currentFrames.length, originalFrames.length);
    if (frameCount === 0) return [];
    if (!Array.isArray(userModifiedFrames) || userModifiedFrames.length === 0) return [];

    const uniqueMajorJoints = [...new Set(Object.values(majorKeypoints))];
    const thresholdMeters = 0.002;
    const toCm = (meters) => meters * 100;
    const frameSummaries = [];

    userModifiedFrames.forEach((logEntry) => {
      const frameIdx = logEntry.frameIndex;
      if (!Number.isInteger(frameIdx) || frameIdx < 0 || frameIdx >= frameCount) return;
      const currentFrame = currentFrames[frameIdx];
      const originalFrame = originalFrames[frameIdx];
      if (!currentFrame || !originalFrame) return;

      const changedJoints = [];
      uniqueMajorJoints.forEach((jointIdx) => {
        const current = currentFrame[jointIdx];
        const original = originalFrame[jointIdx];
        if (!current || !original) return;

        const dx = current[0] - original[0];
        const dy = current[1] - original[1];
        const dz = current[2] - original[2];
        const magnitude = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (magnitude < thresholdMeters) return;

        changedJoints.push({
          jointIdx,
          dxCm: toCm(dx),
          dyCm: toCm(dy),
          dzCm: toCm(dz),
          magnitudeCm: toCm(magnitude)
        });
      });

      if (changedJoints.length === 0) return;
      changedJoints.sort((a, b) => b.magnitudeCm - a.magnitudeCm);

      frameSummaries.push({
        frameIndex: frameIdx,
        editCount: logEntry.editCount || 1,
        changedCount: changedJoints.length,
        topChanges: changedJoints.slice(0, 3).map((entry) => ({
          jointLabel: getJointLabel(entry.jointIdx),
          dxCm: entry.dxCm,
          dyCm: entry.dyCm,
          dzCm: entry.dzCm,
          magnitudeCm: entry.magnitudeCm
        }))
      });
    });

    return frameSummaries;
  }, [majorKeypoints, getJointLabel, userModifiedFrames]);

  const toggleChangesBubble = useCallback(() => {
    if (!isChangesBubbleOpen) {
      setChangesSnapshot(computeChangesAgainstOriginalPose());
    }
    setIsChangesBubbleOpen((prev) => !prev);
  }, [isChangesBubbleOpen, computeChangesAgainstOriginalPose]);

  useEffect(() => {
    if (!isChangesBubbleOpen) return;
    setChangesSnapshot(computeChangesAgainstOriginalPose());
  }, [isChangesBubbleOpen, editedVersion, currentFrameIndex, computeChangesAgainstOriginalPose]);

  const getMetricsUsingJoint = (jointIndex) => {
    const metricJointsMap = getMetricJointsMap();
    return Object.entries(metricJointsMap)
      .filter(([, jointIndices]) => jointIndices.includes(jointIndex))
      .map(([metricKey]) => METRIC_LABELS[metricKey] || metricKey);
  };

  const createMHRSkeleton = (
    joints,
    highlightIndices = [],
    {
      baseColor = 0xd4dde4,
      jointColor = 0x8fa3b0,
      highlightColor = 0x3b82f6,
      opacity = 1,
      interactive = true
    } = {}
  ) => {
    if (!joints || joints.length === 0) return null;

    const group = new THREE.Group();
    const bones = buildMajorBones();

    const getJoint = (name) => joints[majorKeypoints[name]];

    bones.forEach(([a, b]) => {
      const jA = getJoint(a);
      const jB = getJoint(b);
      if (!jA || !jB) return;

      const idxA = majorKeypoints[a];
      const idxB = majorKeypoints[b];
      const isHighlighted = highlightIndices.includes(idxA) || highlightIndices.includes(idxB);

      const bone = createConicalBone(
        new THREE.Vector3(...jA),
        new THREE.Vector3(...jB),
        isHighlighted ? highlightColor : baseColor
      );
      if (bone && opacity < 1) {
        bone.material.transparent = true;
        bone.material.opacity = opacity;
        bone.material.depthWrite = false;
      }
      if (bone) group.add(bone);
    });

    Object.entries(majorKeypoints).forEach(([, idx]) => {
      const j = joints[idx];
      if (!j) return;

      const isHighlighted = highlightIndices.includes(idx);
      const sphere = createKeypoint(
        new THREE.Vector3(j[0], j[1], j[2]),
        isHighlighted ? highlightColor : jointColor
      );

      if (opacity < 1) {
        sphere.material.transparent = true;
        sphere.material.opacity = opacity;
        sphere.material.depthWrite = false;
      }

      if (interactive) {
        sphere.userData.index = idx;
      }
      group.add(sphere);
    });

    return group;
  };

  const applyJointLimitsAndPole = (frameIdx, joints) => {
    if (!joints) return;
    const restFrame = restFramesRef.current[frameIdx];
    const L_Shoulder = majorKeypoints.L_Shoulder;
    const L_Elbow = majorKeypoints.L_Elbow;
    const L_Wrist = majorKeypoints.L_Wrist;
    const R_Shoulder = majorKeypoints.R_Shoulder;
    const R_Elbow = majorKeypoints.R_Elbow;
    const R_Wrist = majorKeypoints.R_Wrist;
    const L_Hip = majorKeypoints.L_Hip;
    const L_Knee = majorKeypoints.L_Knee;
    const L_Ankle = majorKeypoints.L_Ankle;
    const R_Hip = majorKeypoints.R_Hip;
    const R_Knee = majorKeypoints.R_Knee;
    const R_Ankle = majorKeypoints.R_Ankle;

    enforceHingeConstraint(joints, restFrame, L_Shoulder, L_Elbow, L_Wrist, 8, 176);
    enforceHingeConstraint(joints, restFrame, R_Shoulder, R_Elbow, R_Wrist, 8, 176);
    enforceHingeConstraint(joints, restFrame, L_Hip, L_Knee, L_Ankle, 6, 178);
    enforceHingeConstraint(joints, restFrame, R_Hip, R_Knee, R_Ankle, 6, 178);
  };

  const applyIKToFrame = (frameIdx, joints, options = {}) => {
    if (!joints) return;
    const {
      chainIterations = 8,
      chainTolerance = 1e-4
    } = options;
    const restFrame = restFramesRef.current[frameIdx];
    if (!restFrame) return;

    const getLengths = (chain) => {
      const lengths = [];
      for (let i = 0; i < chain.length - 1; i++) {
        const a = restFrame[chain[i]];
        const b = restFrame[chain[i + 1]];
        lengths.push(a && b ? dist3(a, b) : 0);
      }
      return lengths;
    };

    const Pelvis = majorKeypoints.Pelvis;
    const Spine1 = majorKeypoints.Spine1;
    const Spine2 = majorKeypoints.Spine2;
    const Spine3 = majorKeypoints.Spine3;
    const Neck = majorKeypoints.Neck;
    const Head = majorKeypoints.Head;
    const L_Shoulder = majorKeypoints.L_Shoulder;
    const L_Elbow = majorKeypoints.L_Elbow;
    const L_Wrist = majorKeypoints.L_Wrist;
    const R_Shoulder = majorKeypoints.R_Shoulder;
    const R_Elbow = majorKeypoints.R_Elbow;
    const R_Wrist = majorKeypoints.R_Wrist;
    const L_Hip = majorKeypoints.L_Hip;
    const L_Knee = majorKeypoints.L_Knee;
    const L_Ankle = majorKeypoints.L_Ankle;
    const L_Foot = majorKeypoints.L_Foot;
    const R_Hip = majorKeypoints.R_Hip;
    const R_Knee = majorKeypoints.R_Knee;
    const R_Ankle = majorKeypoints.R_Ankle;
    const R_Foot = majorKeypoints.R_Foot;

    const leftArm = [Spine3, L_Shoulder, L_Elbow, L_Wrist];
    const rightArm = [Spine3, R_Shoulder, R_Elbow, R_Wrist];
    const leftLeg = [L_Hip, L_Knee, L_Ankle, L_Foot];
    const rightLeg = [R_Hip, R_Knee, R_Ankle, R_Foot];
    const spine = [Pelvis, Spine1, Spine2, Spine3, Neck, Head];

    solveIKChain(joints, leftArm, getLengths(leftArm), joints[L_Wrist], chainIterations, chainTolerance);
    solveIKChain(joints, rightArm, getLengths(rightArm), joints[R_Wrist], chainIterations, chainTolerance);
    solveIKChain(joints, leftLeg, getLengths(leftLeg), joints[L_Foot], chainIterations, chainTolerance);
    solveIKChain(joints, rightLeg, getLengths(rightLeg), joints[R_Foot], chainIterations, chainTolerance);
    solveIKChain(joints, spine, getLengths(spine), joints[Head], chainIterations, chainTolerance);
  };

  const getRestChainLengths = (frameIdx, chain) => {
    const restFrame = restFramesRef.current[frameIdx];
    if (!restFrame) return [];
    const lengths = [];
    for (let i = 0; i < chain.length - 1; i++) {
      const a = restFrame[chain[i]];
      const b = restFrame[chain[i + 1]];
      lengths.push(a && b ? dist3(a, b) : 0);
    }
    return lengths;
  };

  const blendFrameTowardPrevious = (frameJoints, previousJoints, lockedJointSet = null, blend = 0.2) => {
    if (!frameJoints || !previousJoints || blend <= 0) return;
    const t = clampScalar(blend, 0, 1);
    const count = Math.min(frameJoints.length, previousJoints.length);
    for (let i = 0; i < count; i++) {
      if (lockedJointSet && lockedJointSet.has(i)) continue;
      const curr = frameJoints[i];
      const prev = previousJoints[i];
      if (!curr || !prev) continue;
      frameJoints[i] = lerp3(curr, prev, t);
    }
  };

  const smoothJointTrajectories = (frameIndices, jointIndices, strength = 0.2) => {
    const alpha = clampScalar(strength, 0, 0.49);
    if (alpha <= 0) return;
    const groups = getContiguousFrameGroups(frameIndices);
    if (groups.length === 0 || !jointIndices || jointIndices.length === 0) return;

    const uniqueJoints = [...new Set(jointIndices)]
      .filter((idx) => Number.isInteger(idx) && idx >= 0);

    groups.forEach((group) => {
      if (group.length < 3) return;
      uniqueJoints.forEach((jointIdx) => {
        for (let i = 1; i < group.length; i++) {
          const prevFrame = skeletonFramesRef.current[group[i - 1]];
          const currFrame = skeletonFramesRef.current[group[i]];
          if (!prevFrame || !currFrame || !prevFrame[jointIdx] || !currFrame[jointIdx]) continue;
          currFrame[jointIdx] = lerp3(currFrame[jointIdx], prevFrame[jointIdx], alpha);
        }
        for (let i = group.length - 2; i >= 0; i--) {
          const nextFrame = skeletonFramesRef.current[group[i + 1]];
          const currFrame = skeletonFramesRef.current[group[i]];
          if (!nextFrame || !currFrame || !nextFrame[jointIdx] || !currFrame[jointIdx]) continue;
          currFrame[jointIdx] = lerp3(currFrame[jointIdx], nextFrame[jointIdx], alpha);
        }
      });
    });
  };

  const computeJointInfluenceWeights = (sourceJointIdx, options = {}) => {
    const {
      falloffPerHop = 0.58,
      minInfluence = 0.08,
      maxHops = 8
    } = options;
    const edges = buildMajorBoneIndices();
    const adjacency = new Map();

    const addEdge = (a, b) => {
      if (!adjacency.has(a)) adjacency.set(a, []);
      adjacency.get(a).push(b);
    };
    edges.forEach(([a, b]) => {
      addEdge(a, b);
      addEdge(b, a);
    });

    const influence = new Map();
    if (!adjacency.has(sourceJointIdx)) {
      influence.set(sourceJointIdx, 1);
      return influence;
    }

    const visited = new Set([sourceJointIdx]);
    const queue = [[sourceJointIdx, 0]];
    while (queue.length > 0) {
      const [jointIdx, hops] = queue.shift();
      const weight = Math.pow(falloffPerHop, hops);
      if (weight >= minInfluence) {
        influence.set(jointIdx, hops === 0 ? 1 : weight);
      }
      if (hops >= maxHops) continue;
      const neighbors = adjacency.get(jointIdx) || [];
      neighbors.forEach((nextIdx) => {
        if (visited.has(nextIdx)) return;
        visited.add(nextIdx);
        queue.push([nextIdx, hops + 1]);
      });
    }

    if (!influence.has(sourceJointIdx)) {
      influence.set(sourceJointIdx, 1);
    }
    return influence;
  };

  const pullFramesTowardReferenceMotion = (frameIndices, centerFrameIdx, lockedByFrame = new Map(), options = {}) => {
    const {
      sigma = 8,
      nearPull = 0.02,
      farPull = 0.24
    } = options;
    if (!frameIndices || frameIndices.length === 0) return;
    const refFrames = restFramesRef.current;
    if (!refFrames || refFrames.length === 0) return;

    const weightMap = computeTemporalGaussianWeights(frameIndices, centerFrameIdx, sigma, 0.06);
    frameIndices.forEach((frameIdx) => {
      const frame = skeletonFramesRef.current[frameIdx];
      const ref = refFrames[frameIdx];
      if (!frame || !ref) return;
      const frameWeight = weightMap.get(frameIdx) ?? 1;
      const pull = nearPull + (1 - frameWeight) * (farPull - nearPull);
      if (pull <= 0) return;
      const locked = lockedByFrame.get(frameIdx) || null;
      const count = Math.min(frame.length, ref.length);
      for (let i = 0; i < count; i++) {
        if (!frame[i] || !ref[i]) continue;
        if (locked && locked.has(i)) continue;
        frame[i] = lerp3(frame[i], ref[i], pull);
      }
    });
  };

  const applyTemporalLaplacianRegularization = (frameIndices, lockedByFrame = new Map(), options = {}) => {
    const {
      iterations = 2,
      alpha = 0.22
    } = options;
    if (!frameIndices || frameIndices.length < 3 || iterations <= 0 || alpha <= 0) return;

    const groups = getContiguousFrameGroups(frameIndices);
    const majorJointIndices = [...new Set(Object.values(majorKeypoints))];
    groups.forEach((group) => {
      if (group.length < 3) return;
      for (let pass = 0; pass < iterations; pass++) {
        const updates = new Map();
        for (let i = 1; i < group.length - 1; i++) {
          const frameIdx = group[i];
          const prevIdx = group[i - 1];
          const nextIdx = group[i + 1];
          const currFrame = skeletonFramesRef.current[frameIdx];
          const prevFrame = skeletonFramesRef.current[prevIdx];
          const nextFrame = skeletonFramesRef.current[nextIdx];
          if (!currFrame || !prevFrame || !nextFrame) continue;
          const locked = lockedByFrame.get(frameIdx) || null;

          majorJointIndices.forEach((jointIdx) => {
            if (locked && locked.has(jointIdx)) return;
            const prev = prevFrame[jointIdx];
            const curr = currFrame[jointIdx];
            const next = nextFrame[jointIdx];
            if (!prev || !curr || !next) return;
            const midpoint = [
              (prev[0] + next[0]) * 0.5,
              (prev[1] + next[1]) * 0.5,
              (prev[2] + next[2]) * 0.5
            ];
            const smoothed = lerp3(curr, midpoint, alpha);
            if (!updates.has(frameIdx)) updates.set(frameIdx, new Map());
            updates.get(frameIdx).set(jointIdx, smoothed);
          });
        }

        updates.forEach((jointMap, frameIdx) => {
          const frame = skeletonFramesRef.current[frameIdx];
          if (!frame) return;
          jointMap.forEach((pos, jointIdx) => {
            frame[jointIdx] = pos;
          });
        });
      }
    });
  };

  const estimatePlantedFootFrames = (footIdx, ankleIdx) => {
    const planted = new Set();
    const refFrames = restFramesRef.current;
    if (!refFrames || refFrames.length < 3) return planted;

    for (let i = 1; i < refFrames.length - 1; i++) {
      const prev = refFrames[i - 1];
      const curr = refFrames[i];
      const next = refFrames[i + 1];
      if (!prev || !curr || !next) continue;
      if (!prev[footIdx] || !curr[footIdx] || !next[footIdx]) continue;

      const footVel = (dist3(prev[footIdx], curr[footIdx]) + dist3(curr[footIdx], next[footIdx])) * 0.5;
      const ankleVel = (prev[ankleIdx] && curr[ankleIdx] && next[ankleIdx])
        ? (dist3(prev[ankleIdx], curr[ankleIdx]) + dist3(curr[ankleIdx], next[ankleIdx])) * 0.5
        : footVel;

      if (footVel < 0.03 && ankleVel < 0.04) {
        planted.add(i);
      }
    }
    return planted;
  };

  const stabilizeFootPlants = (frameIndices, centerFrameIdx, lockedByFrame = new Map(), options = {}) => {
    const {
      sigma = 8,
      minStrength = 0.1,
      maxStrength = 0.45
    } = options;
    if (!frameIndices || frameIndices.length === 0) return;
    const refFrames = restFramesRef.current;
    if (!refFrames || refFrames.length === 0) return;

    const weightMap = computeTemporalGaussianWeights(frameIndices, centerFrameIdx, sigma, 0.06);
    const leftPlanted = estimatePlantedFootFrames(majorKeypoints.L_Foot, majorKeypoints.L_Ankle);
    const rightPlanted = estimatePlantedFootFrames(majorKeypoints.R_Foot, majorKeypoints.R_Ankle);
    const footPairs = [
      { planted: leftPlanted, foot: majorKeypoints.L_Foot, ankle: majorKeypoints.L_Ankle },
      { planted: rightPlanted, foot: majorKeypoints.R_Foot, ankle: majorKeypoints.R_Ankle }
    ];

    frameIndices.forEach((frameIdx) => {
      const frame = skeletonFramesRef.current[frameIdx];
      const ref = refFrames[frameIdx];
      if (!frame || !ref) return;
      const frameWeight = weightMap.get(frameIdx) ?? 1;
      const strength = minStrength + (1 - frameWeight) * (maxStrength - minStrength);
      if (strength <= 0) return;
      const locked = lockedByFrame.get(frameIdx) || null;

      footPairs.forEach(({ planted, foot, ankle }) => {
        if (!planted.has(frameIdx)) return;
        if (!frame[foot] || !ref[foot] || !frame[ankle] || !ref[ankle]) return;
        if (!locked || !locked.has(foot)) {
          frame[foot] = lerp3(frame[foot], ref[foot], strength);
        }
        if (!locked || !locked.has(ankle)) {
          frame[ankle] = lerp3(frame[ankle], ref[ankle], strength * 0.8);
        }
      });
    });
  };

  const solveFramePosture = (frameIdx, joints, options = {}) => {
    if (!joints) return;
    const {
      passes = 3,
      chainIterations = 8,
      chainTolerance = 1e-4,
      bonePairs = null
    } = options;
    const pairs = bonePairs || buildMajorBoneIndices();
    const restLengths = restBoneLengthsRef.current[frameIdx];
    for (let pass = 0; pass < passes; pass++) {
      if (restLengths) {
        applyBoneConstraints(joints, pairs, restLengths);
      }
      applyIKToFrame(frameIdx, joints, { chainIterations, chainTolerance });
      applyJointLimitsAndPole(frameIdx, joints);
    }
    if (restLengths) {
      applyBoneConstraints(joints, pairs, restLengths);
    }
    applyJointLimitsAndPole(frameIdx, joints);
  };

  const refineFramesWithContinuity = (frameIndices, options = {}) => {
    const {
      lockedByFrame = new Map(),
      warmStartBlend = 0.22,
      passes = 3,
      chainIterations = 8
    } = options;
    const sorted = [...new Set(frameIndices)]
      .filter((idx) => Number.isInteger(idx))
      .sort((a, b) => a - b);
    if (sorted.length === 0) return;

    const bonePairs = buildMajorBoneIndices();
    let prevSolved = null;
    let prevIdx = null;
    sorted.forEach((frameIdx) => {
      const frameJoints = skeletonFramesRef.current[frameIdx];
      if (!frameJoints) {
        prevSolved = null;
        prevIdx = null;
        return;
      }

      if (prevSolved && prevIdx !== null && frameIdx === prevIdx + 1) {
        const locked = lockedByFrame.get(frameIdx) || null;
        blendFrameTowardPrevious(frameJoints, prevSolved, locked, warmStartBlend);
      }

      solveFramePosture(frameIdx, frameJoints, { passes, chainIterations, bonePairs });
      prevSolved = frameJoints.map((joint) => (joint ? [...joint] : joint));
      prevIdx = frameIdx;
    });
  };

  const loadGLBModel = async (filename) => {
    if (!meshContainerRef.current || !filename) {
      setIsMeshLoading(false);
      return;
    }

    try {
      meshContainerRef.current.innerHTML = "";

      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x1a1a1a);

      const width = meshContainerRef.current.clientWidth;
      const height = meshContainerRef.current.clientHeight;

      const camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000);
      const renderer = meshRendererRef.current || new THREE.WebGLRenderer({ antialias: true });
      renderer.setSize(width, height);
      renderer.setClearColor(0x1a1a1a);
      meshContainerRef.current.appendChild(renderer.domElement);
      meshRendererRef.current = renderer;

      let loadCancelled = false;
      let animationId = null;
      let cleanupMouseControls = null;
      let overlayCanvas = null;

      const cleanupMeshLoad = () => {
        if (loadCancelled) return;
        loadCancelled = true;
        if (animationId) cancelAnimationFrame(animationId);
        if (cleanupMouseControls) cleanupMouseControls();
        if (overlayCanvas) overlayCanvas.remove();
        scene.traverse((node) => {
          if (node.geometry) node.geometry.dispose();
          if (node.material) {
            const materials = Array.isArray(node.material) ? node.material : [node.material];
            materials.forEach((material) => material.dispose());
          }
        });
        if (meshCameraRef.current === camera) meshCameraRef.current = null;
        renderer.domElement.remove();
      };

      // Register cleanup before fetching/loading. Rapid frame changes can now
      // cancel this load instead of leaking a renderer and animation loop.
      meshCleanupRef.current = cleanupMeshLoad;

      scene.add(new THREE.AmbientLight(0xffffff, 1.5));
      const dir1 = new THREE.DirectionalLight(0xffffff, 1.2);
      dir1.position.set(3, 5, 2);
      scene.add(dir1);
      const dir2 = new THREE.DirectionalLight(0xffffff, 0.8);
      dir2.position.set(-3, 2, -2);
      scene.add(dir2);

      const loader = new GLTFLoader();

      let objectURL = sessionStorage.getItem(`glb_file_${person}_${currentFrameIndex}`);

      if (!objectURL) {
        // Cache miss: point the loader at the static example mesh instead of
        // calling GET /models/{pid}/{filename} on the pose backend.
        const clip = activeExampleRef.current;
        if (!clip) return;
        objectURL = exampleMeshUrl(clip, filename);
        sessionStorage.setItem(`glb_file_${person}_${currentFrameIndex}`, objectURL);

        // console.log(`📥 GLB file not cached, fetching from API...`);
        // const response = await fetch(`${API}/models/${person}/${filename}`, {
        //   headers: { 'ngrok-skip-browser-warning': 'true' }
        // });
        // const blob = await response.blob();
        // objectURL = URL.createObjectURL(blob);
        // sessionStorage.setItem(`glb_file_${person}_${currentFrameIndex}`, objectURL);
      } else {
        console.log(`💾 Using cached GLB file`);
      }

      if (loadCancelled) return;

      loader.load(
        objectURL,
        (gltf) => {
          if (loadCancelled) return;
          const model = gltf.scene;

          model.traverse((node) => {
            if (node.isMesh) {
              node.material.side = THREE.DoubleSide;
              node.material.transparent = true;
              node.material.opacity = 0.4;
              node.material.depthWrite = false;
              node.material.needsUpdate = true;
            }
          });

          const box = new THREE.Box3().setFromObject(model);
          const center = box.getCenter(new THREE.Vector3());
          const size = box.getSize(new THREE.Vector3()).length();

          const wrapper = new THREE.Group();
          model.position.set(-center.x, -center.y, -center.z);

          const modelWrapper = new THREE.Group();
          modelWrapper.add(model);

          modelWrapper.rotation.x = 135 * (Math.PI / 180);

          wrapper.add(modelWrapper);

          const MESH_SCALE = 1.3;
          wrapper.scale.set(MESH_SCALE, MESH_SCALE, MESH_SCALE);

          wrapper.setRotationFromQuaternion(sharedRotationQuatRef.current);

          scene.add(wrapper);
          meshWrapperRef.current = wrapper;

          cleanupMouseControls = setupMouseControls(renderer.domElement, true);

          camera.near = size / 100;
          camera.far = size * 100;
          camera.updateProjectionMatrix();
          meshCameraBaseRef.current.set(0, size * 0.6, size * 1.2);
          meshCameraRef.current = camera;
          applySharedCameraZoom();

          // Create overlay canvas for joint annotations
          overlayCanvas = document.createElement('canvas');
          overlayCanvas.width = width;
          overlayCanvas.height = height;
          overlayCanvas.style.position = 'absolute';
          overlayCanvas.style.top = '0';
          overlayCanvas.style.left = '0';
          overlayCanvas.style.pointerEvents = 'none';
          meshContainerRef.current.style.position = 'relative';
          meshContainerRef.current.appendChild(overlayCanvas);

          const overlayCtx = overlayCanvas.getContext('2d');

          // Get current joints data
          const frameData = jointsData[currentFrameIndex];
          let joints = frameData?.pred_joint_coords || frameData?.mhr_joints || frameData?.joints;

          // Match the skeleton viewer: strip the first element so indices align
          if (joints && joints.length > 1) joints = joints.slice(1);

          // Compute centering offset from joint positions (matches how the mesh is centered)
          let jointCenter = center; // fallback
          if (joints && joints.length > 0) {
            const pelvis = joints[0];
            jointCenter = new THREE.Vector3(pelvis[0], pelvis[1], pelvis[2]);
            jointCenter.copy(center);
          }

          const drawAnnotations = () => {
            overlayCtx.clearRect(0, 0, width, height);

            // Helper to transform and project a joint
            const transformAndProject = (jointIdx) => {
              if (!joints[jointIdx]) return null;
              const joint3D = new THREE.Vector3(
                joints[jointIdx][0],
                joints[jointIdx][1],
                joints[jointIdx][2]
              );
              joint3D.sub(jointCenter);
              joint3D.applyMatrix4(
                new THREE.Matrix4().makeRotationX(135 * Math.PI / 180)
              );
              joint3D.multiplyScalar(1.3);
              joint3D.applyMatrix4(
                new THREE.Matrix4().makeRotationFromEuler(
                  new THREE.Euler(
                    sharedRotationRef.current.x,
                    sharedRotationRef.current.y,
                    sharedRotationRef.current.z
                  )
                )
              );
              const vector = joint3D.project(camera);
              if (vector.z >= 1) return null;
              return {
                x: (vector.x * 0.5 + 0.5) * width,
                y: (-vector.y * 0.5 + 0.5) * height,
                z: vector.z
              };
            };

            // Helper: transform and project an ARBITRARY 3D point (not necessarily a joint)
            const transformAndProjectPoint = (point3D) => {
              const v = point3D.clone();
              v.sub(jointCenter);
              v.applyMatrix4(
                new THREE.Matrix4().makeRotationX(135 * Math.PI / 180)
              );
              v.multiplyScalar(1.3);
              v.applyMatrix4(
                new THREE.Matrix4().makeRotationFromEuler(
                  new THREE.Euler(
                    sharedRotationRef.current.x,
                    sharedRotationRef.current.y,
                    sharedRotationRef.current.z
                  )
                )
              );
              const projected = v.project(camera);
              if (projected.z >= 1) return null;
              return {
                x: (projected.x * 0.5 + 0.5) * width,
                y: (-projected.y * 0.5 + 0.5) * height,
                z: projected.z
              };
            };

            // Helper to draw double-headed arrow line
            const drawDoubleArrowLine = (p1, p2, label, value) => {
              const dx = p2.x - p1.x;
              const dy = p2.y - p1.y;
              const dist = Math.sqrt(dx * dx + dy * dy);
              const angle = Math.atan2(dy, dx);

              // Draw line
              overlayCtx.strokeStyle = ANNOTATION_PRIMARY_COLOR;
              overlayCtx.lineWidth = 2;
              overlayCtx.beginPath();
              overlayCtx.moveTo(p1.x, p1.y);
              overlayCtx.lineTo(p2.x, p2.y);
              overlayCtx.stroke();

              // Draw arrow heads
              const arrowSize = 10;
              for (let p of [p1, p2]) {
                const direction = p === p1 ? angle + Math.PI : angle;
                overlayCtx.fillStyle = ANNOTATION_PRIMARY_COLOR;
                overlayCtx.beginPath();
                overlayCtx.moveTo(p.x, p.y);
                overlayCtx.lineTo(
                  p.x + arrowSize * Math.cos(direction - Math.PI / 6),
                  p.y + arrowSize * Math.sin(direction - Math.PI / 6)
                );
                overlayCtx.lineTo(
                  p.x + arrowSize * Math.cos(direction + Math.PI / 6),
                  p.y + arrowSize * Math.sin(direction + Math.PI / 6)
                );
                overlayCtx.closePath();
                overlayCtx.fill();
              }

              // Draw label below line
              const midX = (p1.x + p2.x) / 2;
              const midY = (p1.y + p2.y) / 2;
              overlayCtx.fillStyle = ANNOTATION_PRIMARY_COLOR;
              overlayCtx.font = 'bold 15px monospace';
              overlayCtx.textAlign = 'center';
              overlayCtx.fillText(`${value}`, midX, midY + 20);
            };

            // Helper to draw arc for angles
            const drawAngleArc = (center, p1, p2, value) => {
              const dx1 = p1.x - center.x;
              const dy1 = p1.y - center.y;
              const dx2 = p2.x - center.x;
              const dy2 = p2.y - center.y;

              const angle1 = Math.atan2(dy1, dx1);
              const angle2 = Math.atan2(dy2, dx2);

              const rawDelta = ((angle2 - angle1 + Math.PI * 3) % (Math.PI * 2)) - Math.PI;
              const anticlockwise = rawDelta < 0;

              const radius = 30;

              overlayCtx.strokeStyle = ANNOTATION_SECONDARY_COLOR;
              overlayCtx.lineWidth = 2;
              overlayCtx.beginPath();
              overlayCtx.arc(center.x, center.y, radius, angle1, angle2, anticlockwise);
              overlayCtx.stroke();

              // Draw arrow heads
              const arrowSize = 8;
              for (let angle of [angle1, angle2]) {
                overlayCtx.fillStyle = ANNOTATION_SECONDARY_COLOR;
                overlayCtx.beginPath();
                const x = center.x + radius * Math.cos(angle);
                const y = center.y + radius * Math.sin(angle);
                const arrowAngle =
                  angle + (angle === angle1 ? Math.PI / 2 : -Math.PI / 2) * (anticlockwise ? 1 : -1);
                overlayCtx.moveTo(x, y);
                overlayCtx.lineTo(
                  x + arrowSize * Math.cos(arrowAngle - Math.PI / 6),
                  y + arrowSize * Math.sin(arrowAngle - Math.PI / 6)
                );
                overlayCtx.lineTo(
                  x + arrowSize * Math.cos(arrowAngle + Math.PI / 6),
                  y + arrowSize * Math.sin(arrowAngle + Math.PI / 6)
                );
                overlayCtx.closePath();
                overlayCtx.fill();
              }

              // Draw angle value
              let midAngle = (angle1 + angle2) / 2;
              if (Math.abs(rawDelta) > Math.PI) {
                midAngle += Math.PI;
              }
              const labelRadius = radius + 25;
              overlayCtx.fillStyle = ANNOTATION_SECONDARY_COLOR;
              overlayCtx.font = 'bold 15px monospace';
              overlayCtx.textAlign = 'center';
              overlayCtx.fillText(
                `${value.toFixed(1)}°`,
                center.x + labelRadius * Math.cos(midAngle),
                center.y + labelRadius * Math.sin(midAngle)
              );
            };

            // Helper: draw a dotted line between two screen points
            const drawDottedLine = (p1, p2, color = ANNOTATION_PRIMARY_COLOR, lineWidth = 1.5) => {
              overlayCtx.save();
              overlayCtx.strokeStyle = color;
              overlayCtx.lineWidth = lineWidth;
              overlayCtx.setLineDash([6, 4]);
              overlayCtx.beginPath();
              overlayCtx.moveTo(p1.x, p1.y);
              overlayCtx.lineTo(p2.x, p2.y);
              overlayCtx.stroke();
              overlayCtx.setLineDash([]);
              overlayCtx.restore();
            };

            // Helper: draw a solid bone line between two screen points
            const drawBoneLine = (p1, p2, color = ANNOTATION_BONE_COLOR, lineWidth = 3) => {
              overlayCtx.save();
              overlayCtx.strokeStyle = color;
              overlayCtx.lineWidth = lineWidth;
              overlayCtx.lineCap = 'round';
              overlayCtx.beginPath();
              overlayCtx.moveTo(p1.x, p1.y);
              overlayCtx.lineTo(p2.x, p2.y);
              overlayCtx.stroke();
              overlayCtx.restore();
            };

            // Helper: draw a horizontal double-arrow measurement between two points,
            // with a dashed vertical drop line from each point to the measurement line.
            // Measurement bar is drawn at a fixed Y offset below the lower of the two points.
            const drawHorizontalDistanceMeasurement = (pLeft, pRight, value, color = ANNOTATION_PRIMARY_COLOR) => {
              const barY = Math.max(pLeft.y, pRight.y) + 28;

              // Vertical drop lines (dotted)
              overlayCtx.save();
              overlayCtx.strokeStyle = color;
              overlayCtx.lineWidth = 1;
              overlayCtx.setLineDash([4, 3]);
              overlayCtx.beginPath();
              overlayCtx.moveTo(pLeft.x, pLeft.y);
              overlayCtx.lineTo(pLeft.x, barY);
              overlayCtx.stroke();
              overlayCtx.beginPath();
              overlayCtx.moveTo(pRight.x, pRight.y);
              overlayCtx.lineTo(pRight.x, barY);
              overlayCtx.stroke();
              overlayCtx.setLineDash([]);
              overlayCtx.restore();

              // Horizontal measurement bar with arrows
              overlayCtx.save();
              overlayCtx.strokeStyle = color;
              overlayCtx.lineWidth = 2;
              overlayCtx.beginPath();
              overlayCtx.moveTo(pLeft.x, barY);
              overlayCtx.lineTo(pRight.x, barY);
              overlayCtx.stroke();

              // Arrow heads at each end
              const arrowSize = 8;
              // Left arrow (pointing left)
              overlayCtx.fillStyle = color;
              overlayCtx.beginPath();
              overlayCtx.moveTo(pLeft.x, barY);
              overlayCtx.lineTo(pLeft.x + arrowSize, barY - arrowSize * 0.5);
              overlayCtx.lineTo(pLeft.x + arrowSize, barY + arrowSize * 0.5);
              overlayCtx.closePath();
              overlayCtx.fill();
              // Right arrow (pointing right)
              overlayCtx.beginPath();
              overlayCtx.moveTo(pRight.x, barY);
              overlayCtx.lineTo(pRight.x - arrowSize, barY - arrowSize * 0.5);
              overlayCtx.lineTo(pRight.x - arrowSize, barY + arrowSize * 0.5);
              overlayCtx.closePath();
              overlayCtx.fill();
              overlayCtx.restore();

              // Label centered on the bar
              overlayCtx.save();
              overlayCtx.fillStyle = color;
              overlayCtx.font = 'bold 14px monospace';
              overlayCtx.textAlign = 'center';
              overlayCtx.fillText(value, (pLeft.x + pRight.x) / 2, barY - 6);
              overlayCtx.restore();
            };

            // ============================================================
            // METRIC-SPECIFIC VISUALIZATIONS (Lower Body)
            // ============================================================
            const activeMetric = selectedMetricRef.current;

            if (activeMetric && lowerBodyMetrics && metricAnnotationVisibleRef.current
            ) {
              if (selectedMetric === 'stanceWidth') {
                const p1 = transformAndProject(majorKeypoints.L_Ankle);
                const p2 = transformAndProject(majorKeypoints.R_Ankle);
                if (p1 && p2) {
                  drawDoubleArrowLine(p1, p2, 'Stance Width', lowerBodyMetrics.stanceWidth.toFixed(2) + ' m');
                }
              } else if (selectedMetric === 'strideLength') {
                const pelvisProj = transformAndProject(majorKeypoints.Pelvis);
                const lToe = transformAndProject(majorKeypoints.L_Foot);
                if (pelvisProj && lToe) {
                  pelvisProj.y = lToe.y;
                  drawDoubleArrowLine(pelvisProj, lToe, 'Stride Length', lowerBodyMetrics.strideLength.toFixed(2) + ' m');
                }
              } else if (selectedMetric === 'frontKneeAngle') {
                const hip = transformAndProject(majorKeypoints.L_Hip);
                const knee = transformAndProject(majorKeypoints.L_Knee);
                const ankle = transformAndProject(majorKeypoints.L_Ankle);
                if (hip && knee && ankle) {
                  drawAngleArc(knee, hip, ankle, lowerBodyMetrics.frontKneeAngle);
                }

              } else if (selectedMetric === 'frontFootOrientation') {
                // --- FRONT FOOT ORIENTATION ---
                // Draw the projection of foot-ankle bone on ground plane (XZ plane),
                // a reference line parallel to ground along pitch direction (Z-axis),
                // then an angle arc between them labelled with the metric value.
                const ankleIdx = majorKeypoints.L_Ankle;
                const footIdx = majorKeypoints.L_Foot;

                const pAnkle = transformAndProject(ankleIdx);
                const pFoot = transformAndProject(footIdx);

                if (pAnkle && pFoot && joints[ankleIdx] && joints[footIdx]) {
                  // 1. Draw the ankle→foot bone
                  drawBoneLine(pAnkle, pFoot, ANNOTATION_BONE_COLOR, 3);

                  // 2. Project foot-ankle vector onto ground plane (XZ plane)
                  const anklePos = new THREE.Vector3(
                    joints[ankleIdx][0],
                    joints[ankleIdx][1],
                    joints[ankleIdx][2]
                  );
                  const footPos = new THREE.Vector3(
                    joints[footIdx][0],
                    joints[footIdx][1],
                    joints[footIdx][2]
                  );

                  // Foot vector projected on ground plane (Y = 0)
                  const footVectorProjected = new THREE.Vector3(
                    footPos.x - anklePos.x,
                    0,
                    footPos.z - anklePos.z
                  );
                  const projectedLen = footVectorProjected.length();

                  // Reference direction: axis-aligned based on camera view + handedness.
                  const handednessNormalized =
                    typeof handedness === "string" ? handedness.trim().toLowerCase() : "";
                  const isLeftHandedRef = handednessNormalized === "left";
                  let refDir = new THREE.Vector3(0, 0, -1);
                  if (!isFrontView) {
                    refDir = new THREE.Vector3(isLeftHandedRef ? -1 : 1, 0, 0);
                  }
                  const refPoint3D = anklePos.clone().add(refDir.multiplyScalar(2 * projectedLen));

                  const pRef = transformAndProjectPoint(refPoint3D);

                  if (pRef) {
                    // 3. Dotted reference line from ankle to the projected reference point
                    drawDottedLine(pAnkle, pRef, ANNOTATION_PRIMARY_COLOR, 1.5);

                    // 4. Angle arc between reference line and foot bone, centred on ankle
                    drawAngleArc(pAnkle, pFoot, pRef, lowerBodyMetrics.frontFootOrientation);
                  }
                }
              }
            }

            // ============================================================
            // METRIC-SPECIFIC VISUALIZATIONS (Custom Metrics)
            // ============================================================
            if (activeMetric && metricAnnotationVisibleRef.current) {
              const activeCustomMetric = getCustomMetricByKey(activeMetric);
              if (activeCustomMetric && joints) {
                const selectedPoints = Array.isArray(activeCustomMetric.selectedPoints)
                  ? activeCustomMetric.selectedPoints
                  : [];
                const customValue = computeCustomMetricValue(activeCustomMetric, joints);

                if (activeCustomMetric.type === "angle" && selectedPoints.length >= 3 && Number.isFinite(customValue)) {
                  const [p1Idx, p2Idx, p3Idx] = selectedPoints;
                  const p1 = transformAndProject(p1Idx);
                  const p2 = transformAndProject(p2Idx);
                  const p3 = transformAndProject(p3Idx);
                  if (p1 && p2 && p3) {
                    drawAngleArc(p2, p1, p3, customValue);
                  }
                } else if (activeCustomMetric.type === "distance" && selectedPoints.length >= 2 && Number.isFinite(customValue)) {
                  const [p1Idx, p2Idx] = selectedPoints;
                  const p1 = transformAndProject(p1Idx);
                  const p2 = transformAndProject(p2Idx);
                  if (p1 && p2) {
                    drawDoubleArrowLine(
                      p1,
                      p2,
                      activeCustomMetric.label || "Custom Metric",
                      `${customValue.toFixed(2)} m`
                    );
                  }
                }
              }
            }

            // ============================================================
            // METRIC-SPECIFIC VISUALIZATIONS (Upper Body)
            // ============================================================
            if (selectedMetric && upperBodyMetrics && metricAnnotationVisibleRef.current
            ) {
              const lShoulder = majorKeypoints.L_Shoulder;
              const lElbow = majorKeypoints.L_Elbow;
              const lWrist = majorKeypoints.L_Wrist;
              const rShoulder = majorKeypoints.R_Shoulder;
              const rElbow = majorKeypoints.R_Elbow;

              if (selectedMetric === 'frontElbowAngle') {
                const shoulder = transformAndProject(lShoulder);
                const elbow = transformAndProject(lElbow);
                const wrist = transformAndProject(lWrist);
                if (shoulder && elbow && wrist) {
                  drawAngleArc(elbow, shoulder, wrist, upperBodyMetrics.frontElbowAngle);
                }

              } else if (selectedMetric === 'trunkInclination') {
                // --- TRUNK INCLINATION ---
                // Draw pelvis→neck bone (solid), a vertical dotted reference line
                // dropping down from the pelvis, then an angle arc between the
                // vertical reference and the trunk bone.
                const pelvisIdx = majorKeypoints.Spine3;
                const neckIdx = majorKeypoints.Neck;

                const pPelvis = transformAndProject(pelvisIdx);
                const pNeck = transformAndProject(neckIdx);

                if (pPelvis && pNeck && joints[pelvisIdx]) {
                  // 1. Draw trunk bone
                  drawBoneLine(pPelvis, pNeck, ANNOTATION_BONE_COLOR, 3);

                  // 2. Build a reference point directly below the pelvis in 3D (−Y = down)
                  //    using the same segment length as pelvis→neck for visual consistency.
                  const pelvisPos = new THREE.Vector3(
                    joints[pelvisIdx][0],
                    joints[pelvisIdx][1],
                    joints[pelvisIdx][2]
                  );
                  const neckPos = new THREE.Vector3(
                    joints[neckIdx][0],
                    joints[neckIdx][1],
                    joints[neckIdx][2]
                  );
                  const trunkLen = pelvisPos.distanceTo(neckPos);
                  // −Y is downward in the joint coordinate system
                  const refPoint3D = pelvisPos.clone().add(new THREE.Vector3(0, -5 * trunkLen, 0));

                  const pRef = transformAndProjectPoint(refPoint3D);

                  if (pRef) {
                    // 3. Dotted vertical reference line
                    drawDottedLine(pPelvis, pRef, ANNOTATION_PRIMARY_COLOR, 1.5);

                    // 4. Angle arc: vertex at pelvis, arms toward neck and the vertical ref
                    drawAngleArc(pPelvis, pNeck, pRef, upperBodyMetrics.trunkInclination);
                  }
                }

              } else if (selectedMetric === 'shoulderRotation') {
                // --- SHOULDER ROTATION ---
                // Project shoulder-elbow lines onto ground plane (XZ plane)
                // Extend projected lines backward and show angle on ground plane

                // const pLSh = transformAndProject(lShoulder);
                // const pRSh = transformAndProject(rShoulder);

                // if (pLSh && pRSh &&
                //     joints[lShoulder] && joints[lElbow] &&
                //     joints[rShoulder] && joints[rElbow]) {

                //   // Project shoulder and elbow onto ground plane (Y = 0)
                //   const lShProj = new THREE.Vector3(joints[lShoulder][0], 0, joints[lShoulder][2]);
                //   const lElProj = new THREE.Vector3(joints[lElbow][0], 0, joints[lElbow][2]);
                //   const rShProj = new THREE.Vector3(joints[rShoulder][0], 0, joints[rShoulder][2]);
                //   const rElProj = new THREE.Vector3(joints[rElbow][0], 0, joints[rElbow][2]);

                //   // Extend projected lines backward past shoulder
                //   const lExtTipProj = lShProj.clone().multiplyScalar(2).sub(lElProj);
                //   const rExtTipProj = rShProj.clone().multiplyScalar(2).sub(rElProj);

                //   // Transform and project ground-plane points for visualization
                //   const pLShProj = transformAndProjectPoint(lShProj);
                //   const pRShProj = transformAndProjectPoint(rShProj);
                //   const pLExtProj = transformAndProjectPoint(lExtTipProj);
                //   const pRExtProj = transformAndProjectPoint(rExtTipProj);

                //   if (pLShProj && pLExtProj && pRShProj && pRExtProj) {
                //     // Draw vertical dotted lines from shoulders to their ground projections
                //     const pLEl = transformAndProject(lElbow);
                //     const pREl = transformAndProject(rElbow);
                //     if (pLEl) drawDottedLine(pLSh, pLShProj, '#888888', 1);
                //     if (pREl) drawDottedLine(pRSh, pRShProj, '#888888', 1);

                //     // Draw projected extension lines (dotted)
                //     drawDottedLine(pLShProj, pLExtProj, '#1aff8c', 1.5);
                //     drawDottedLine(pRShProj, pRExtProj, '#1aff8c', 1.5);

                //     // Draw closing line between extended tips (solid)
                //     drawBoneLine(pLExtProj, pRExtProj, '#1aff8c', 1.5);

                //     // Show angle arc at midpoint on ground plane
                //     const midExt = {
                //       x: (pLExtProj.x + pRExtProj.x) / 2,
                //       y: (pLExtProj.y + pRExtProj.y) / 2
                //     };
                //     drawAngleArc(midExt, pLExtProj, pRExtProj, upperBodyMetrics.shoulderRotation);
                //   }
                // }

              } else if (selectedMetric === 'hipRotation') {
                // --- HIP ROTATION ---
                // Project hip-knee lines onto ground plane (XZ plane)
                // Extend projected lines backward and show angle on ground plane

                // const lHipIdx  = 1;
                // const lKneeIdx = 2;
                // const rHipIdx  = 17;
                // const rKneeIdx = 18;

                // const pLHip  = transformAndProject(lHipIdx);
                // const pRHip  = transformAndProject(rHipIdx);

                // if (pLHip && pRHip &&
                //     joints[lHipIdx] && joints[lKneeIdx] &&
                //     joints[rHipIdx] && joints[rKneeIdx]) {

                //   // Project hip and knee onto ground plane (Y = 0)
                //   const lHipProj  = new THREE.Vector3(joints[lHipIdx][0], 0, joints[lHipIdx][2]);
                //   const lKneeProj = new THREE.Vector3(joints[lKneeIdx][0], 0, joints[lKneeIdx][2]);
                //   const rHipProj  = new THREE.Vector3(joints[rHipIdx][0], 0, joints[rHipIdx][2]);
                //   const rKneeProj = new THREE.Vector3(joints[rKneeIdx][0], 0, joints[rKneeIdx][2]);

                //   // Extend projected lines backward past hip
                //   const lExtTipProj = lHipProj.clone().multiplyScalar(2).sub(lKneeProj);
                //   const rExtTipProj = rHipProj.clone().multiplyScalar(2).sub(rKneeProj);

                //   // Transform and project ground-plane points for visualization
                //   const pLHipProj = transformAndProjectPoint(lHipProj);
                //   const pRHipProj = transformAndProjectPoint(rHipProj);
                //   const pLExtProj = transformAndProjectPoint(lExtTipProj);
                //   const pRExtProj = transformAndProjectPoint(rExtTipProj);

                //   if (pLHipProj && pLExtProj && pRHipProj && pRExtProj) {
                //     // Draw vertical dotted lines from hips to their ground projections
                //     const pLKnee = transformAndProject(lKneeIdx);
                //     const pRKnee = transformAndProject(rKneeIdx);
                //     if (pLKnee) drawDottedLine(pLHip, pLHipProj, '#888888', 1);
                //     if (pRKnee) drawDottedLine(pRHip, pRHipProj, '#888888', 1);

                //     // Draw projected extension lines (dotted)
                //     drawDottedLine(pLHipProj, pLExtProj, '#1aff8c', 1.5);
                //     drawDottedLine(pRHipProj, pRExtProj, '#1aff8c', 1.5);

                //     // Draw closing line between extended tips (solid)
                //     drawBoneLine(pLExtProj, pRExtProj, '#1aff8c', 1.5);

                //     // Show angle arc at midpoint on ground plane
                //     const midExt = {
                //       x: (pLExtProj.x + pRExtProj.x) / 2,
                //       y: (pLExtProj.y + pRExtProj.y) / 2
                //     };
                //     drawAngleArc(midExt, pLExtProj, pRExtProj, upperBodyMetrics.hipRotation);
                //   }
                // }

              } else if (selectedMetric === 'headPosition') {
                // --- HEAD POSITION ---
                // Draw a vertical dotted line from the pelvis upward (same length as
                // pelvis→head distance) to establish a vertical reference.
                // Then show the horizontal distance from that vertical line to the
                // head keypoint (J125) using a measurement bar.
                const pelvisIdx = 0;
                const headIdx = 125;

                const pPelvis = transformAndProject(pelvisIdx);
                const pHead = transformAndProject(headIdx);

                if (pPelvis && pHead && joints[pelvisIdx] && joints[headIdx]) {
                  const pelvisPos = new THREE.Vector3(
                    joints[pelvisIdx][0],
                    joints[pelvisIdx][1],
                    joints[pelvisIdx][2]
                  );
                  const headPos = new THREE.Vector3(
                    joints[headIdx][0],
                    joints[headIdx][1],
                    joints[headIdx][2]
                  );

                  // Vertical reference point: same Y as head, but X/Z same as pelvis
                  // This gives us the point directly above pelvis at head height.
                  const vertRefPoint3D = new THREE.Vector3(
                    pelvisPos.x,
                    headPos.y,   // same height as head
                    pelvisPos.z
                  );

                  const pVertRef = transformAndProjectPoint(vertRefPoint3D);

                  if (pVertRef) {
                    // 1. Draw vertical dotted line from pelvis up to the vertical reference point
                    drawDottedLine(pPelvis, pVertRef, ANNOTATION_PRIMARY_COLOR, 1.5);

                    // 2. Determine left/right for the horizontal measurement
                    const leftPt = pVertRef.x <= pHead.x ? pVertRef : pHead;
                    const rightPt = pVertRef.x <= pHead.x ? pHead : pVertRef;

                    // 3. Draw the horizontal distance measurement bar
                    drawHorizontalDistanceMeasurement(leftPt, rightPt, upperBodyMetrics.headPosition.toFixed(2) + ' m');
                  }
                }
              }
            }

            // Draw joint highlights
            if (joints && highlightedJoints.length > 0) {
              highlightedJointsRef.current.forEach((jointIdx) => {
                const pt = transformAndProject(jointIdx);
                if (pt) {
                  const radius = 8;
                  overlayCtx.strokeStyle = KEYPOINT_HIGHLIGHT_COLOR;
                  overlayCtx.lineWidth = 2;
                  overlayCtx.beginPath();
                  overlayCtx.arc(pt.x, pt.y, radius, 0, 2 * Math.PI);
                  overlayCtx.stroke();

                  overlayCtx.fillStyle = KEYPOINT_HIGHLIGHT_COLOR;
                  overlayCtx.beginPath();
                  overlayCtx.arc(pt.x, pt.y, 2.5, 0, 2 * Math.PI);
                  overlayCtx.fill();
                }
              });
            }
          };

          const animate = () => {
            if (loadCancelled) return;
            animationId = requestAnimationFrame(animate);
            renderer.render(scene, camera);
            drawAnnotations();
          };
          animate();
        },
        undefined,
        () => cleanupMeshLoad()
      );
    } catch (err) {
      console.error("Error loading mesh:", err);
    }
  };

  // Loads a pre-saved example's timeline in place of the backend's
  // GET /person/{pid} + GET /person/{pid}/joints pair.
  const loadPersonData = useCallback(async (pid, clip) => {
    const exampleClip = clip || activeExampleRef.current;
    if (!pid || !exampleClip) return;

    const requestId = personLoadRequestRef.current + 1;
    personLoadRequestRef.current = requestId;

    setCurrentFrameIndex(0);
    setFrames([]);
    setJointsData(null);
    setFrameImage(null);
    setIsFramesLoading(true);
    setIsPreloadingAssets(false);
    setLoadingProgress(0);
    setExampleError(null);

    try {
      const { frames: framesList, jointsData: jointsDataLoaded } = await loadExampleTimeline(exampleClip);
      if (personLoadRequestRef.current !== requestId) return;

      preloadAssetsForPerson(pid, framesList, exampleClip);
      if (personLoadRequestRef.current !== requestId) return;

      setFrames(framesList);
      setJointsData(jointsDataLoaded);
    } catch (err) {
      console.error("Error loading example data:", err);
      if (personLoadRequestRef.current === requestId) {
        setFrames([]);
        setJointsData(null);
        setExampleError(`Could not load "${exampleClip.label}". ${err.message}`);
      }
    } finally {
      if (personLoadRequestRef.current === requestId) {
        setIsFramesLoading(false);
      }
    }
  }, [preloadAssetsForPerson]);

  // Previously this polled the pipeline until its outputs were ready:
  // const loadPersonData = useCallback(async (pid) => {
  //   if (!pid) return;
  //
  //   const requestId = personLoadRequestRef.current + 1;
  //   personLoadRequestRef.current = requestId;
  //
  //   setCurrentFrameIndex(0);
  //   setFrames([]);
  //   setJointsData(null);
  //   setFrameImage(null);
  //   setIsFramesLoading(true);
  //   setIsPreloadingAssets(false);
  //   setLoadingProgress(0);
  //
  //   const MAX_WAIT_MS = 8 * 60 * 1000;
  //   const RETRY_MS = 2000;
  //   const startedAt = Date.now();
  //
  //   try {
  //     while (Date.now() - startedAt < MAX_WAIT_MS) {
  //       if (personLoadRequestRef.current !== requestId) return;
  //       const [framesRes, jointsRes] = await Promise.all([
  //         fetch(`${API}/person/${pid}`, {
  //           cache: "no-store",
  //           headers: { 'ngrok-skip-browser-warning': 'true' }
  //         }),
  //         fetch(`${API}/person/${pid}/joints`, {
  //           cache: "no-store",
  //           headers: { 'ngrok-skip-browser-warning': 'true' }
  //         })
  //       ]);
  //       if (!framesRes.ok || !jointsRes.ok) {
  //         await sleep(RETRY_MS);
  //         continue;
  //       }
  //
  //       const framesList = await framesRes.json();
  //       const jointsDataLoaded = await jointsRes.json();
  //
  //       const hasFrames = Array.isArray(framesList) && framesList.length > 0;
  //       const hasJoints = Array.isArray(jointsDataLoaded) && jointsDataLoaded.length > 0;
  //
  //       if (hasFrames && hasJoints) {
  //         await preloadAssetsForPerson(pid, framesList);
  //         if (personLoadRequestRef.current !== requestId) return;
  //         setFrames(framesList);
  //         setJointsData(jointsDataLoaded);
  //         return;
  //       }
  //
  //       await sleep(RETRY_MS);
  //     }
  //
  //     console.error(`Timed out waiting for ready outputs for person: ${pid}`);
  //     if (personLoadRequestRef.current === requestId) {
  //       setFrames([]);
  //       setJointsData(null);
  //     }
  //   } catch (err) {
  //     console.error("Error loading data:", err);
  //     if (personLoadRequestRef.current === requestId) {
  //       setFrames([]);
  //       setJointsData(null);
  //     }
  //   } finally {
  //     if (personLoadRequestRef.current === requestId) {
  //       setIsFramesLoading(false);
  //     }
  //   }
  // }, [API, preloadAssetsForPerson]);

  // Applies a picked example: its metadata becomes the analysis settings, and
  // its frame list + joints data are loaded from the static files.
  const applyExampleClip = useCallback((clip) => {
    if (!clip) return;

    setActiveExample(clip);
    activeExampleRef.current = clip;

    setPeople([clip.id]);
    setSelectedPerson(clip.id);
    setSelectedShot(clip.shot);
    setSelectedHandedness(clip.handedness);
    setSelectedView(clip.view);
    setHeightCm(clip.heightCm === "" ? "" : String(clip.heightCm));
    setWeightKg(clip.weightKg === "" ? "" : String(clip.weightKg));

    setHasAnalyzed(false);
    setShowingSkeletonView(true);
    setCurrentFrameIndex(0);
    setIsExampleDialogOpen(false);
    // Ask for API settings only after the first pick of this session.
    if (!apiPromptShownRef.current) {
      apiPromptShownRef.current = true;
      setApiDraft(getAiConfig());
      setIsApiDialogOpen(true);
    }

    loadPersonData(clip.id, clip);
  }, [loadPersonData]);

  useEffect(() => {
    if (!person) {
      personLoadRequestRef.current += 1;
      setFrames([]);
      setJointsData(null);
      setFrameImage(null);
      setCurrentFrameIndex(0);
      setIsFramesLoading(false);
      setIsMeshLoading(false);
      setIsPreloadingAssets(false);
      setLoadingProgress(0);
    }
  }, [person]);

  useEffect(() => {
    if (!jointsData || jointsData.length === 0) return;

    const bonePairs = buildMajorBoneIndices();
    const frames = [];
    const restLengths = [];
    const restFrames = [];

    for (let i = 0; i < jointsData.length; i++) {
      const rawJoints = extractFrameJoints(jointsData[i]);
      const centered = centerJointsOnPelvis(rawJoints);
      if (!centered) {
        frames.push(null);
        restLengths.push(null);
        restFrames.push(null);
        continue;
      }
      restFrames.push(centered.map((j) => [...j]));
      frames.push(centered);

      const lengths = bonePairs.map(([aIdx, bIdx]) => {
        const a = centered[aIdx];
        const b = centered[bIdx];
        if (!a || !b) return 0;
        const dx = b[0] - a[0];
        const dy = b[1] - a[1];
        const dz = b[2] - a[2];
        return Math.sqrt(dx * dx + dy * dy + dz * dz);
      });
      restLengths.push(lengths);
    }

    skeletonFramesRef.current = frames;
    restBoneLengthsRef.current = restLengths;
    restFramesRef.current = restFrames;
  }, [jointsData, handedness]);

  // ─── 2D Overlay: draw detected pose keypoints on frame image ───
  useEffect(() => {
    const canvas = frameViewerOverlayRef.current;
    const img = frameViewerImageRef.current;
    if (!canvas || !img) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const draw = () => {
      // Size canvas to match display
      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const cw = Math.max(1, Math.round(rect.width * dpr));
      const ch = Math.max(1, Math.round(rect.height * dpr));
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);

      // Need the image loaded and 2D keypoints available
      if (!img.naturalWidth || !img.naturalHeight) return;
      if (!overlay2DKeypoints || overlay2DKeypoints.size === 0) return;

      // Compute displayed image rect (object-fit: contain)
      const imageScale = Math.min(
        rect.width / img.naturalWidth,
        rect.height / img.naturalHeight
      );
      const dispW = img.naturalWidth * imageScale;
      const dispH = img.naturalHeight * imageScale;
      const offsetX = (rect.width - dispW) / 2;
      const offsetY = (rect.height - dispH) / 2;

      // Map pixel coordinates from natural image space → displayed canvas space
      const scaleX = dispW / img.naturalWidth;
      const scaleY = dispH / img.naturalHeight;

      const toCanvas = (px, py) => ({
        x: offsetX + px * scaleX,
        y: offsetY + py * scaleY
      });

      // Build projected map (joint index → canvas position)
      const projected = new Map();
      overlay2DKeypoints.forEach(({ x, y }, idx) => {
        projected.set(idx, toCanvas(x, y));
      });

      if (projected.size === 0) return;

      // ── Draw bones ──
      ctx.save();
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.shadowColor = "rgba(0, 0, 0, 0.85)";
      ctx.shadowBlur = 4;

      OVERLAY_BONE_PAIRS.forEach(([aIdx, bIdx]) => {
        const a = projected.get(aIdx);
        const b = projected.get(bIdx);
        if (!a || !b) return;
        const highlighted = highlightedJoints.includes(aIdx) || highlightedJoints.includes(bIdx);
        ctx.strokeStyle = highlighted ? "rgba(77, 163, 255, 0.98)" : "rgba(255, 255, 255, 0.92)";
        ctx.lineWidth = highlighted ? 4 : 3;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      });

      // ── Draw keypoints ──
      projected.forEach((point, idx) => {
        const highlighted = highlightedJoints.includes(idx);
        ctx.fillStyle = highlighted ? "#4da3ff" : "#f7fff2";
        ctx.strokeStyle = "rgba(0, 0, 0, 0.85)";
        ctx.lineWidth = 2;
        ctx.shadowColor = "rgba(0, 0, 0, 0.85)";
        ctx.shadowBlur = 4;
        ctx.beginPath();
        ctx.arc(point.x, point.y, highlighted ? 5 : 3.5, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });
      ctx.restore();
    };

    draw();
    window.addEventListener("resize", draw);
    // The frame viewer flexes with the layout, not just the window.
    const resizeObserver = typeof ResizeObserver !== "undefined" ? new ResizeObserver(draw) : null;
    if (resizeObserver) resizeObserver.observe(canvas);
    return () => {
      window.removeEventListener("resize", draw);
      if (resizeObserver) resizeObserver.disconnect();
    };
  }, [
    overlay2DKeypoints,
    frameImage,
    frameImageRenderVersion,
    highlightedJoints,
  ]);

  // Metric formulas live in ./analysis/metricFormulas. These wrappers bind the
  // handedness/view/keypoint-map context so every call site stays unchanged.
  function computeLowerBodyMetrics(joints, prevJoints, heightCm) {
    return computeLowerBodyMetricsFromJoints(joints, prevJoints, heightCm, {
      majorKeypoints,
      isFrontView,
      isLeftHanded: isLeftHandedBatsman
    });
  }

  function computeUpperBodyMetrics(joints, prevJoints, heightCm, filters = null) {
    return computeUpperBodyMetricsFromJoints(joints, prevJoints, heightCm, filters, {
      majorKeypoints,
      isFrontView,
      isLeftHanded: isLeftHandedBatsman
    });
  }

  const getMetricValueFromJoints = (metricKey, joints, prevJoints) => (
    computeMetricValueFromJoints(metricKey, joints, prevJoints, heightCm, {
      majorKeypoints,
      isFrontView,
      isLeftHanded: isLeftHandedBatsman
    })
  );

  const getMetricClassificationRanges = (metricKey) => {
    const overrideRanges = builtInMetricOverrides[metricKey]?.ranges;
    if (overrideRanges) {
      const elite = toNumericInterval(overrideRanges.elite);
      const great = toNumericInterval(overrideRanges.great);
      const good = toNumericInterval(overrideRanges.good);
      const average = toNumericInterval(overrideRanges.average);
      if (elite && great && good && average) {
        return { elite, great, good, average };
      }
    }

    const builtInRanges = METRIC_CLASSIFICATION_RANGES[metricKey];
    if (builtInRanges) return builtInRanges;

    const customMetric = getCustomMetricByKey(metricKey);
    if (!customMetric?.ranges) return null;

    const elite = toNumericInterval(customMetric.ranges.elite);
    const great = toNumericInterval(customMetric.ranges.great);
    const good = toNumericInterval(customMetric.ranges.good);
    const average = toNumericInterval(customMetric.ranges.average);
    if (!elite || !great || !good || !average) return null;

    return { elite, great, good, average };
  };

  const classifyMetric = (key, value) => {
    if (!Number.isFinite(value)) return "—";
    const r = getMetricClassificationRanges(key);
    if (!r) return "—";

    const inRange = (v, [min, max]) => v >= min && v <= max;

    if (toIntervals(r.elite).some((interval) => inRange(value, interval))) return "Elite";
    if (toIntervals(r.great).some((interval) => inRange(value, interval))) return "Great";
    if (toIntervals(r.good).some((interval) => inRange(value, interval))) return "Good";
    if (toIntervals(r.average).some((interval) => inRange(value, interval))) return "Average";

    return "Poor";
  };


  const getFrameJointsForMetrics = (frameIdx, editedFrames = null) => {
    if (!jointsData || frameIdx < 0 || frameIdx >= jointsData.length) return null;

    const edited = editedFrames && editedFrames[frameIdx];
    if (edited && Array.isArray(edited) && edited.length > 0) {
      return edited;
    }

    const raw = extractFrameJoints(jointsData[frameIdx]);
    return centerJointsOnPelvis(raw);
  };

  const computeFilteredUpperMetricsAtFrame = (frameIdx, editedFrames = null) => {
    if (!Number.isInteger(frameIdx) || frameIdx < 0 || !jointsData || jointsData.length === 0) {
      return null;
    }

    const currentJoints = getFrameJointsForMetrics(frameIdx, editedFrames);
    if (!currentJoints || currentJoints.length === 0) return null;

    const prevJoints = frameIdx > 0 ? getFrameJointsForMetrics(frameIdx - 1, editedFrames) : null;
    const prevPrevJoints = frameIdx > 1 ? getFrameJointsForMetrics(frameIdx - 2, editedFrames) : null;

    const filters = createUpperBodyFilters();
    if (prevJoints && prevJoints.length > 0) {
      // Warm the One Euro state with the immediate previous frame only.
      computeUpperBodyMetrics(prevJoints, prevPrevJoints, heightCm, filters);
    }

    return computeUpperBodyMetrics(currentJoints, prevJoints, heightCm, filters);
  };

  // Compute baseline metrics from original unedited frames
  useEffect(() => {
    if (!jointsData || jointsData.length === 0) return;

    const upperMetrics = [];
    const lowerMetrics = [];

    for (let i = 0; i < jointsData.length; i++) {
      const joints = getFrameJointsForMetrics(i, null);
      if (!joints || joints.length === 0) continue;

      const prevJoints = i > 0 ? getFrameJointsForMetrics(i - 1, null) : null;

      const frameUpperMetrics = computeFilteredUpperMetricsAtFrame(i, null);
      const frameLowerMetrics = computeLowerBodyMetrics(joints, prevJoints, heightCm);

      upperMetrics.push(frameUpperMetrics);
      lowerMetrics.push(frameLowerMetrics);
    }

    // Always keep baseline as the original unedited metrics
    setBaselineUpperMetrics(upperMetrics);
    setBaselineLowerMetrics(lowerMetrics);
    if (!baselineInitialized) {
      setBaselineInitialized(true);
    }
  }, [jointsData, heightCm, handedness]);

  // Compute current metrics (may use edited frames)
  useEffect(() => {
    if (!jointsData || jointsData.length === 0) return;

    const upperMetrics = [];
    const lowerMetrics = [];

    const editedFrames = skeletonFramesRef.current;

    for (let i = 0; i < jointsData.length; i++) {
      const joints = getFrameJointsForMetrics(i, editedFrames);
      if (!joints || joints.length === 0) continue;

      const prevJoints = i > 0 ? getFrameJointsForMetrics(i - 1, editedFrames) : null;

      const frameUpperMetrics = computeFilteredUpperMetricsAtFrame(i, editedFrames);
      const frameLowerMetrics = computeLowerBodyMetrics(joints, prevJoints, heightCm);

      upperMetrics.push(frameUpperMetrics);
      lowerMetrics.push(frameLowerMetrics);
    }

    setAllFramesUpperMetrics(upperMetrics);
    setAllFramesLowerMetrics(lowerMetrics);
  }, [jointsData, heightCm, handedness, editedVersion]);



  useEffect(() => {
    if (frames.length === 0) {
      setIsMeshLoading(false);
      return;
    }

    if (meshCleanupRef.current) {
      meshCleanupRef.current();
      meshCleanupRef.current = null;
    }

    loadGLBModel(frames[currentFrameIndex]);
    loadFrameImage(currentFrameIndex);

    return () => {
      if (meshCleanupRef.current) {
        meshCleanupRef.current();
        meshCleanupRef.current = null;
      }
    };
  }, [currentFrameIndex, frames, jointsData, highlightedJoints]);

  useEffect(() => {
    if (!skeletonContainerRef.current || !jointsData) return;

    skeletonContainerRef.current.innerHTML = "";
    const skeletonContainer = skeletonContainerRef.current;

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1a1a1a);

    // Mutable so the resize observer below can keep picking, projection and the
    // annotation overlay in sync with the panel's live size.
    let width = Math.max(1, skeletonContainer.clientWidth);
    let height = Math.max(1, skeletonContainer.clientHeight);

    // Keep at least a 60 degree view on both axes, so a tall, narrow panel
    // doesn't crop the skeleton's sides.
    const fitSkeletonFov = (aspect) => (
      aspect >= 1 ? 60 : THREE.MathUtils.radToDeg(2 * Math.atan(Math.tan(THREE.MathUtils.degToRad(30)) / aspect))
    );
    const camera = new THREE.PerspectiveCamera(fitSkeletonFov(width / height), width / height, 0.1, 1000);
    const renderer = skeletonRendererRef.current || new THREE.WebGLRenderer({ antialias: true });
    skeletonRendererRef.current = renderer;
    renderer.setSize(width, height);
    renderer.setClearColor(0x1a1a1a);
    skeletonContainerRef.current.appendChild(renderer.domElement);

    // Create overlay canvas for joint annotations
    const overlayCanvas = document.createElement('canvas');
    overlayCanvas.width = width;
    overlayCanvas.height = height;
    overlayCanvas.style.position = 'absolute';
    overlayCanvas.style.top = '0';
    overlayCanvas.style.left = '0';
    overlayCanvas.style.pointerEvents = 'none';
    skeletonContainerRef.current.style.position = 'relative';
    skeletonContainerRef.current.appendChild(overlayCanvas);

    const overlayCtx = overlayCanvas.getContext('2d');

    scene.add(new THREE.AmbientLight(0xffffff, 1.5));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.2);
    dirLight.position.set(3, 5, 2);
    scene.add(dirLight);
    const dirLight2 = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight2.position.set(-3, 2, -2);
    scene.add(dirLight2);

    const frameData = jointsData[currentFrameIndex];
    let joints = frameData?.pred_joint_coords || frameData?.mhr_joints || frameData?.joints;

    const prevJoints = currentFrameIndex > 0
      ? (skeletonFramesRef.current[currentFrameIndex - 1] || centerJointsOnPelvis(extractFrameJoints(jointsData[currentFrameIndex - 1])))
      : null;

    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();
    let jointMeshes = [];
    let onJointClick = null;
    let cleanupPointerHandlers = null;
    let cleanupMouseControls = null;

    // Store joints for annotation helper functions
    let jointsForAnnotation = null;
    let originalFrameJoints = null;
    let wrapperForAnnotation = null;
    let skeletonWrapper = null;
    let skeletonGroup = null;
    let needsSkeletonRebuild = false;
    const bonePairs = buildMajorBoneIndices();

    let upperMetrics = null;
    let lowerMetrics = null;

    if (joints && Array.isArray(joints)) {
      const editableFrames = skeletonFramesRef.current;
      const editableJoints =
        editableFrames && editableFrames[currentFrameIndex]
          ? editableFrames[currentFrameIndex]
          : centerJointsOnPelvis(extractFrameJoints(frameData));
      originalFrameJoints = centerJointsOnPelvis(extractFrameJoints(frameData));

      jointsForAnnotation = editableJoints;

      upperMetrics = computeFilteredUpperMetricsAtFrame(currentFrameIndex, editableFrames);
      lowerMetrics = computeLowerBodyMetrics(jointsForAnnotation, prevJoints, heightCm);

      setUpperBodyMetrics(upperMetrics);
      setLowerBodyMetrics(lowerMetrics);

      const skeleton = createMHRSkeleton(editableJoints, highlightedJoints);
      if (skeleton) {
        skeleton.traverse((node) => {
          if (node.userData && node.userData.index !== undefined) {
            jointMeshes.push(node);
          }
        });
        const originalSkeleton = createMHRSkeleton(
          originalFrameJoints,
          [],
          {
            baseColor: 0x94a3b8,
            jointColor: 0x94a3b8,
            highlightColor: 0x94a3b8,
            opacity: 0.28,
            interactive: false
          }
        );

        const wrapper = new THREE.Group();
        skeletonWrapper = new THREE.Group();
        if (originalSkeleton) {
          originalSkeleton.visible = showOriginalSkeletonRef.current;
          skeletonWrapper.add(originalSkeleton);
          originalSkeletonGroupRef.current = originalSkeleton;
        }
        skeletonWrapper.add(skeleton);
        skeletonWrapper.rotation.x = 135 * (Math.PI / 180);
        wrapper.add(skeletonWrapper);

        wrapper.setRotationFromQuaternion(sharedRotationQuatRef.current);

        wrapper.scale.set(6, 6, 6);

        scene.add(wrapper);
        wrapperForAnnotation = wrapper;
        skeletonWrapperRef.current = wrapper;
        skeletonGroup = skeleton;
        skeletonGroupRef.current = skeleton;

        if (!gizmoGroupRef.current) {
          const gizmo = createAxisGizmo();
          axisMeshesRef.current = gizmo.axisMeshes;
          gizmoGroupRef.current = gizmo.group;
          gizmoGroupRef.current.visible = false;
        }
        skeletonGroup.add(gizmoGroupRef.current);

        cleanupMouseControls = setupMouseControls(renderer.domElement, false);

        const spineChain = [
          majorKeypoints.Pelvis,
          majorKeypoints.Spine1,
          majorKeypoints.Spine2,
          majorKeypoints.Spine3,
          majorKeypoints.Neck,
          majorKeypoints.Head
        ];
        const spineChainSet = new Set(spineChain);

        const dragState = {
          jointIndex: null,
          startPos: null,
          spineHeadStart: null,
          spineDelta: null,
          axis: null,
          dragMode: null,
          plane: new THREE.Plane(),
          offset: new THREE.Vector3()
        };

        const rebuildSkeleton = () => {
          if (!wrapperForAnnotation || !jointsForAnnotation) return;
          if (skeletonWrapper) {
            wrapperForAnnotation.remove(skeletonWrapper);
          }

          const newSkeleton = createMHRSkeleton(jointsForAnnotation, highlightedJointsRef.current);
          if (!newSkeleton) return;

          newSkeleton.traverse((node) => {
            if (node.userData && node.userData.index !== undefined) {
              jointMeshes.push(node);
            }
          });

          skeletonWrapper = new THREE.Group();
          if (originalFrameJoints) {
            const rebuiltOriginal = createMHRSkeleton(
              originalFrameJoints,
              [],
              {
                baseColor: 0x94a3b8,
                jointColor: 0x94a3b8,
                highlightColor: 0x94a3b8,
                opacity: 0.28,
                interactive: false
              }
            );
            if (rebuiltOriginal) {
              rebuiltOriginal.visible = showOriginalSkeletonRef.current;
              skeletonWrapper.add(rebuiltOriginal);
              originalSkeletonGroupRef.current = rebuiltOriginal;
            }
          }
          skeletonWrapper.add(newSkeleton);
          skeletonWrapper.rotation.x = 135 * (Math.PI / 180);
          wrapperForAnnotation.add(skeletonWrapper);
          skeletonGroup = newSkeleton;
          skeletonGroupRef.current = newSkeleton;

          if (gizmoGroupRef.current) {
            skeletonGroup.add(gizmoGroupRef.current);
          }
        };

        const updateCursor = (isDragging) => {
          renderer.domElement.style.cursor = isDragging ? "grabbing" : "grab";
        };

        const hideKeypointPopup = () => {
          setHoveredKeypointPopup((prev) => (prev ? null : prev));
        };

        const showKeypointPopup = (event, jointIndex) => {
          const panelEl = skeletonPanelRef.current;
          if (!panelEl || jointIndex === null || jointIndex === undefined) return;

          const panelRect = panelEl.getBoundingClientRect();
          const popupWidth = 240;
          const popupHeight = 160;
          const margin = 10;
          let x = event.clientX - panelRect.left + 14;
          let y = event.clientY - panelRect.top + 14;
          x = Math.max(margin, Math.min(x, panelRect.width - popupWidth - margin));
          y = Math.max(margin, Math.min(y, panelRect.height - popupHeight - margin));

          setHoveredKeypointPopup({
            x,
            y,
            label: getJointLabel(jointIndex),
            metrics: getMetricsUsingJoint(jointIndex)
          });
        };

        onJointClick = (event) => {
          if (isEditMode) return;
          const rect = renderer.domElement.getBoundingClientRect();
          mouse.x = ((event.clientX - rect.left) / width) * 2 - 1;
          mouse.y = -((event.clientY - rect.top) / height) * 2 + 1;

          raycaster.setFromCamera(mouse, camera);
          const intersects = raycaster.intersectObjects(jointMeshes);

          if (intersects.length > 0) {
            const clickedJoint = intersects[0].object;
            const jointIndex = clickedJoint.userData.index;
            console.log(`Clicked Joint: J${jointIndex.toString().padStart(3, '0')} (Index: ${jointIndex})`);
            alert(`Joint Index: J${jointIndex.toString().padStart(3, '0')}`);
          }
        };

        const onPointerDown = (event) => {
          if (!isEditMode || !skeletonGroup || !jointsForAnnotation) return;
          const rect = renderer.domElement.getBoundingClientRect();
          mouse.x = ((event.clientX - rect.left) / width) * 2 - 1;
          mouse.y = -((event.clientY - rect.top) / height) * 2 + 1;

          raycaster.setFromCamera(mouse, camera);
          const axisMeshes = axisMeshesRef.current || [];
          const gizmoVisible = gizmoGroupRef.current && gizmoGroupRef.current.visible;
          const intersectsAxis = gizmoVisible && axisMeshes.length > 0
            ? raycaster.intersectObjects(axisMeshes)
            : [];
          const intersectsJoints = raycaster.intersectObjects(jointMeshes);
          if (intersectsAxis.length === 0 && intersectsJoints.length === 0) {
            selectedJointIndexRef.current = null;
            if (gizmoGroupRef.current) gizmoGroupRef.current.visible = false;
            if (selectJointForPanelRef.current) selectJointForPanelRef.current(null);
            return;
          }

          const hit = intersectsAxis.length > 0 ? intersectsAxis[0] : intersectsJoints[0];
          const isAxisHit = hit.object.userData && hit.object.userData.isAxis;
          const jointIndex = isAxisHit
            ? selectedJointIndexRef.current
            : hit.object.userData.index;
          if (jointIndex === null || jointIndex === undefined) return;
          if (!isAxisHit && selectJointForPanelRef.current) selectJointForPanelRef.current(jointIndex);

          // Save to undo history before starting drag
          if (saveToUndoHistoryRef.current) {
            saveToUndoHistoryRef.current();
          }

          const jointWorld = hit.object.getWorldPosition(new THREE.Vector3());

          dragState.jointIndex = jointIndex;
          dragState.axis = isAxisHit ? hit.object.userData.axis : null;
          dragState.dragMode = isAxisHit ? "axis" : "free";
          dragState.startPos = jointsForAnnotation[jointIndex]
            ? [...jointsForAnnotation[jointIndex]]
            : null;
          dragState.spineHeadStart = spineChainSet.has(jointIndex) && jointsForAnnotation[majorKeypoints.Head]
            ? [...jointsForAnnotation[majorKeypoints.Head]]
            : null;
          dragState.spineDelta = null;

          const cameraDir = new THREE.Vector3();
          camera.getWorldDirection(cameraDir);
          dragState.plane.setFromNormalAndCoplanarPoint(cameraDir, jointWorld);

          const intersection = new THREE.Vector3();
          raycaster.ray.intersectPlane(dragState.plane, intersection);
          dragState.offset.copy(jointWorld).sub(intersection);

          if (!isAxisHit) {
            selectedJointIndexRef.current = jointIndex;
          }
          if (gizmoGroupRef.current && selectedJointIndexRef.current !== null) {
            gizmoGroupRef.current.visible = true;
          }

          updateCursor(true);
        };

        const onPointerMove = (event) => {
          if (!isEditModeRef.current) {
            const rect = renderer.domElement.getBoundingClientRect();
            mouse.x = ((event.clientX - rect.left) / width) * 2 - 1;
            mouse.y = -((event.clientY - rect.top) / height) * 2 + 1;

            raycaster.setFromCamera(mouse, camera);
            const intersects = raycaster.intersectObjects(jointMeshes);
            if (intersects.length > 0) {
              const hoveredJoint = intersects[0].object;
              showKeypointPopup(event, hoveredJoint.userData.index);
            } else {
              hideKeypointPopup();
            }
            return;
          }

          if (dragState.jointIndex === null || !skeletonGroup) return;
          const rect = renderer.domElement.getBoundingClientRect();
          mouse.x = ((event.clientX - rect.left) / width) * 2 - 1;
          mouse.y = -((event.clientY - rect.top) / height) * 2 + 1;

          raycaster.setFromCamera(mouse, camera);
          const intersection = new THREE.Vector3();
          if (!raycaster.ray.intersectPlane(dragState.plane, intersection)) return;

          const worldPoint = intersection.add(dragState.offset);
          const localPoint = skeletonGroup.worldToLocal(worldPoint.clone());

          const jointIdx = dragState.jointIndex;
          let targetPoint = localPoint;

          if (dragState.dragMode === "axis" && dragState.axis && dragState.startPos) {
            const axisVec =
              dragState.axis === "x" ? [1, 0, 0] :
                dragState.axis === "y" ? [0, 1, 0] :
                  [0, 0, 1];
            const delta = [
              localPoint.x - dragState.startPos[0],
              localPoint.y - dragState.startPos[1],
              localPoint.z - dragState.startPos[2]
            ];
            const t = delta[0] * axisVec[0] + delta[1] * axisVec[1] + delta[2] * axisVec[2];
            targetPoint = new THREE.Vector3(
              dragState.startPos[0] + axisVec[0] * t,
              dragState.startPos[1] + axisVec[1] * t,
              dragState.startPos[2] + axisVec[2] * t
            );
          }

          if (spineChainSet.has(jointIdx) && dragState.spineHeadStart) {
            const delta = [
              targetPoint.x - dragState.startPos[0],
              targetPoint.y - dragState.startPos[1],
              targetPoint.z - dragState.startPos[2]
            ];
            const targetHead = [
              dragState.spineHeadStart[0] + delta[0],
              dragState.spineHeadStart[1] + delta[1],
              dragState.spineHeadStart[2] + delta[2]
            ];
            const lengths = getRestChainLengths(currentFrameIndex, spineChain);
            solveIKChain(jointsForAnnotation, spineChain, lengths, targetHead);
            dragState.spineDelta = delta;
          } else {
            jointsForAnnotation[jointIdx] = [targetPoint.x, targetPoint.y, targetPoint.z];
          }

          needsSkeletonRebuild = true;
        };

        const onPointerUp = () => {
          if (!isEditModeRef.current) {
            hideKeypointPopup();
            updateCursor(false);
            return;
          }

          if (dragState.jointIndex === null || !jointsForAnnotation) {
            updateCursor(false);
            return;
          }

          const jointIdx = dragState.jointIndex;
          const startPos = dragState.startPos;
          const endPos = jointsForAnnotation[jointIdx];
          dragState.jointIndex = null;
          dragState.axis = null;
          dragState.dragMode = null;

          if (!startPos || !endPos) {
            updateCursor(false);
            return;
          }

          const dx = endPos[0] - startPos[0];
          const dy = endPos[1] - startPos[1];
          const dz = endPos[2] - startPos[2];

          const movedDistSq = dx * dx + dy * dy + dz * dz;
          if (movedDistSq > 1e-8) {
            const fmt = (v) => `${v >= 0 ? "+" : "-"}${Math.abs(v).toFixed(1)}`;
            const text = `${getJointLabel(jointIdx)} moved by\nX ${fmt(dx * 100)}cm  Y ${fmt(dy * 100)}cm  Z ${fmt(dz * 100)}cm\n(+X=${directionalSemantics.positiveAxisMeaning.x}, +Y=${directionalSemantics.positiveAxisMeaning.y}, +Z=${directionalSemantics.positiveAxisMeaning.z})`;
            setMovementNotice(text);
            if (movementTimeoutRef.current) {
              clearTimeout(movementTimeoutRef.current);
            }
            movementTimeoutRef.current = setTimeout(() => {
              setMovementNotice(null);
              movementTimeoutRef.current = null;
            }, 3000);
          }

          if (skeletonFramesRef.current.length > 0) {
            const totalFrames = skeletonFramesRef.current.length;
            const allFrameIndices = Array.from({ length: totalFrames }, (_, idx) => idx);
            const temporalSigma = Math.max(4, Math.min(14, totalFrames * 0.12));
            const temporalWeightMap = computeTemporalGaussianWeights(
              allFrameIndices,
              currentFrameIndex,
              temporalSigma,
              0.06
            );
            const influenceMap = computeJointInfluenceWeights(jointIdx, {
              falloffPerHop: 0.58,
              minInfluence: 0.08,
              maxHops: 8
            });

            const affectedFrames = [];
            const lockedByFrame = new Map();
            const jointsToSmooth = new Set([jointIdx]);

            skeletonFramesRef.current.forEach((frameJoints, frameIdx) => {
              if (!frameJoints || !frameJoints[jointIdx]) return;
              const frameWeight = temporalWeightMap.get(frameIdx) ?? 1;
              if (frameWeight < 0.04) return;

              affectedFrames.push(frameIdx);
              const frameLocked = new Set([jointIdx]);

              if (jointIdx === majorKeypoints.Pelvis) {
                frameJoints.forEach((j) => {
                  if (!j) return;
                  j[0] += dx * frameWeight;
                  j[1] += dy * frameWeight;
                  j[2] += dz * frameWeight;
                });
                lockedByFrame.set(frameIdx, frameLocked);
                return;
              }

              influenceMap.forEach((influence, targetIdx) => {
                if (!frameJoints[targetIdx]) return;
                const scaledWeight = frameWeight * influence;
                if (scaledWeight < 1e-4) return;
                frameJoints[targetIdx][0] += dx * scaledWeight;
                frameJoints[targetIdx][1] += dy * scaledWeight;
                frameJoints[targetIdx][2] += dz * scaledWeight;
                jointsToSmooth.add(targetIdx);
              });

              if (spineChainSet.has(jointIdx) && dragState.spineDelta) {
                const headIdx = majorKeypoints.Head;
                if (frameJoints[headIdx]) {
                  frameJoints[headIdx][0] += dragState.spineDelta[0] * frameWeight * 0.5;
                  frameJoints[headIdx][1] += dragState.spineDelta[1] * frameWeight * 0.5;
                  frameJoints[headIdx][2] += dragState.spineDelta[2] * frameWeight * 0.5;
                  jointsToSmooth.add(headIdx);
                }
              }

              lockedByFrame.set(frameIdx, frameLocked);
            });

            if (affectedFrames.length > 1) {
              smoothJointTrajectories(affectedFrames, [...jointsToSmooth], 0.16);
              pullFramesTowardReferenceMotion(affectedFrames, currentFrameIndex, lockedByFrame, {
                sigma: temporalSigma,
                nearPull: 0.02,
                farPull: 0.22
              });
              stabilizeFootPlants(affectedFrames, currentFrameIndex, lockedByFrame, {
                sigma: temporalSigma,
                minStrength: 0.1,
                maxStrength: 0.45
              });
              applyTemporalLaplacianRegularization(affectedFrames, lockedByFrame, {
                iterations: 2,
                alpha: 0.2
              });
            }

            if (affectedFrames.length > 0) {
              refineFramesWithContinuity(affectedFrames, {
                lockedByFrame,
                warmStartBlend: 0.22,
                passes: 3,
                chainIterations: 10
              });
            }
          } else {
            const frameIdx = currentFrameIndex;
            const frameJoints = skeletonFramesRef.current[frameIdx];
            if (frameJoints) {
              if (spineChainSet.has(jointIdx) && dragState.spineDelta) {
                const headIdx = majorKeypoints.Head;
                if (frameJoints[headIdx]) {
                  const targetHead = [
                    frameJoints[headIdx][0] + dragState.spineDelta[0],
                    frameJoints[headIdx][1] + dragState.spineDelta[1],
                    frameJoints[headIdx][2] + dragState.spineDelta[2]
                  ];
                  const lengths = getRestChainLengths(frameIdx, spineChain);
                  solveIKChain(frameJoints, spineChain, lengths, targetHead);
                }
              }
              solveFramePosture(frameIdx, frameJoints, { passes: 3, chainIterations: 10, bonePairs });

              if (jointIdx !== majorKeypoints.Pelvis) {
                const continuityWindow = [frameIdx - 1, frameIdx, frameIdx + 1]
                  .filter((idx) => idx >= 0 && idx < skeletonFramesRef.current.length);
                if (continuityWindow.length >= 3) {
                  smoothJointTrajectories(continuityWindow, [jointIdx], 0.12);
                  refineFramesWithContinuity(continuityWindow, {
                    lockedByFrame: new Map([[frameIdx, new Set([jointIdx])]]),
                    warmStartBlend: 0.15,
                    passes: 2,
                    chainIterations: 8
                  });
                }
              }
            }
          }

          needsSkeletonRebuild = true;
          if (movedDistSq > 1e-8) {
            recordUserModifiedFrame(currentFrameIndex);
          }
          setEditedVersion((v) => v + 1);
          updateCursor(false);
        };

        renderer.domElement.addEventListener('click', onJointClick);
        renderer.domElement.addEventListener('pointerdown', onPointerDown);
        renderer.domElement.addEventListener('pointermove', onPointerMove);
        renderer.domElement.addEventListener('pointerup', onPointerUp);
        renderer.domElement.addEventListener('pointerleave', onPointerUp);

        cleanupPointerHandlers = () => {
          renderer.domElement.removeEventListener('click', onJointClick);
          renderer.domElement.removeEventListener('pointerdown', onPointerDown);
          renderer.domElement.removeEventListener('pointermove', onPointerMove);
          renderer.domElement.removeEventListener('pointerup', onPointerUp);
          renderer.domElement.removeEventListener('pointerleave', onPointerUp);
          hideKeypointPopup();
        };
      }
    }

    skeletonCameraBaseRef.current.set(0, 6.2, 12);
    skeletonCameraRef.current = camera;
    applySharedCameraZoom();

    // Helper to transform and project a joint
    const transformAndProject = (jointIdx) => {
      if (!jointsForAnnotation || !jointsForAnnotation[jointIdx]) return null;
      const joint3D = new THREE.Vector3(
        jointsForAnnotation[jointIdx][0],
        jointsForAnnotation[jointIdx][1],
        jointsForAnnotation[jointIdx][2]
      );
      joint3D.applyMatrix4(
        new THREE.Matrix4().makeRotationX(135 * Math.PI / 180)
      );
      joint3D.multiplyScalar(6);
      joint3D.applyMatrix4(
        new THREE.Matrix4().makeRotationFromEuler(
          new THREE.Euler(
            sharedRotationRef.current.x,
            sharedRotationRef.current.y,
            sharedRotationRef.current.z
          )
        )
      );
      const vector = joint3D.project(camera);
      if (vector.z >= 1) return null;
      return {
        x: (vector.x * 0.5 + 0.5) * width,
        y: (-vector.y * 0.5 + 0.5) * height,
        z: vector.z
      };
    };

    // Helper: transform and project an ARBITRARY 3D point (not necessarily a joint)
    const transformAndProjectPoint = (point3D) => {
      const v = point3D.clone();
      v.applyMatrix4(
        new THREE.Matrix4().makeRotationX(135 * Math.PI / 180)
      );
      v.multiplyScalar(6);
      v.applyMatrix4(
        new THREE.Matrix4().makeRotationFromEuler(
          new THREE.Euler(
            sharedRotationRef.current.x,
            sharedRotationRef.current.y,
            sharedRotationRef.current.z
          )
        )
      );
      const projected = v.project(camera);
      if (projected.z >= 1) return null;
      return {
        x: (projected.x * 0.5 + 0.5) * width,
        y: (-projected.y * 0.5 + 0.5) * height,
        z: projected.z
      };
    };

    // Helper to draw double-headed arrow line
    const drawDoubleArrowLine = (p1, p2, label, value) => {
      const dx = p2.x - p1.x;
      const dy = p2.y - p1.y;
      const dist = Math.sqrt(dx * dx + dy * dy);
      const angle = Math.atan2(dy, dx);

      // Draw line
      overlayCtx.strokeStyle = ANNOTATION_PRIMARY_COLOR;
      overlayCtx.lineWidth = 2;
      overlayCtx.beginPath();
      overlayCtx.moveTo(p1.x, p1.y);
      overlayCtx.lineTo(p2.x, p2.y);
      overlayCtx.stroke();

      // Draw arrow heads
      const arrowSize = 10;
      for (let p of [p1, p2]) {
        const direction = p === p1 ? angle + Math.PI : angle;
        overlayCtx.fillStyle = ANNOTATION_PRIMARY_COLOR;
        overlayCtx.beginPath();
        overlayCtx.moveTo(p.x, p.y);
        overlayCtx.lineTo(
          p.x + arrowSize * Math.cos(direction - Math.PI / 6),
          p.y + arrowSize * Math.sin(direction - Math.PI / 6)
        );
        overlayCtx.lineTo(
          p.x + arrowSize * Math.cos(direction + Math.PI / 6),
          p.y + arrowSize * Math.sin(direction + Math.PI / 6)
        );
        overlayCtx.closePath();
        overlayCtx.fill();
      }

      // Draw label below line
      const midX = (p1.x + p2.x) / 2;
      const midY = (p1.y + p2.y) / 2;
      overlayCtx.fillStyle = ANNOTATION_PRIMARY_COLOR;
      overlayCtx.font = 'bold 15px monospace';
      overlayCtx.textAlign = 'center';
      overlayCtx.fillText(`${value}`, midX, midY + 20);
    };

    // Helper to draw arc for angles
    const drawAngleArc = (center, p1, p2, value) => {
      const dx1 = p1.x - center.x;
      const dy1 = p1.y - center.y;
      const dx2 = p2.x - center.x;
      const dy2 = p2.y - center.y;

      const angle1 = Math.atan2(dy1, dx1);
      const angle2 = Math.atan2(dy2, dx2);

      const rawDelta = ((angle2 - angle1 + Math.PI * 3) % (Math.PI * 2)) - Math.PI;
      const anticlockwise = rawDelta < 0;

      const radius = 30;

      overlayCtx.strokeStyle = ANNOTATION_SECONDARY_COLOR;
      overlayCtx.lineWidth = 2;
      overlayCtx.beginPath();
      overlayCtx.arc(center.x, center.y, radius, angle1, angle2, anticlockwise);
      overlayCtx.stroke();

      // Draw arrow heads
      const arrowSize = 8;
      for (let angle of [angle1, angle2]) {
        overlayCtx.fillStyle = ANNOTATION_SECONDARY_COLOR;
        overlayCtx.beginPath();
        const x = center.x + radius * Math.cos(angle);
        const y = center.y + radius * Math.sin(angle);
        const arrowAngle =
          angle + (angle === angle1 ? Math.PI / 2 : -Math.PI / 2) * (anticlockwise ? 1 : -1);
        overlayCtx.moveTo(x, y);
        overlayCtx.lineTo(
          x + arrowSize * Math.cos(arrowAngle - Math.PI / 6),
          y + arrowSize * Math.sin(arrowAngle - Math.PI / 6)
        );
        overlayCtx.lineTo(
          x + arrowSize * Math.cos(arrowAngle + Math.PI / 6),
          y + arrowSize * Math.sin(arrowAngle + Math.PI / 6)
        );
        overlayCtx.closePath();
        overlayCtx.fill();
      }

      // Draw angle value
      let midAngle = (angle1 + angle2) / 2;
      if (Math.abs(rawDelta) > Math.PI) {
        midAngle += Math.PI;
      }
      const labelRadius = radius + 25;
      overlayCtx.fillStyle = ANNOTATION_SECONDARY_COLOR;
      overlayCtx.font = 'bold 15px monospace';
      overlayCtx.textAlign = 'center';
      overlayCtx.fillText(
        `${value.toFixed(1)}°`,
        center.x + labelRadius * Math.cos(midAngle),
        center.y + labelRadius * Math.sin(midAngle)
      );
    };

    // Helper: draw a dotted line between two screen points
    const drawDottedLine = (p1, p2, color = ANNOTATION_PRIMARY_COLOR, lineWidth = 1.5) => {
      overlayCtx.save();
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = lineWidth;
      overlayCtx.setLineDash([6, 4]);
      overlayCtx.beginPath();
      overlayCtx.moveTo(p1.x, p1.y);
      overlayCtx.lineTo(p2.x, p2.y);
      overlayCtx.stroke();
      overlayCtx.setLineDash([]);
      overlayCtx.restore();
    };

    // Helper: draw a solid bone line between two screen points
    const drawBoneLine = (p1, p2, color = ANNOTATION_BONE_COLOR, lineWidth = 3) => {
      overlayCtx.save();
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = lineWidth;
      overlayCtx.lineCap = 'round';
      overlayCtx.beginPath();
      overlayCtx.moveTo(p1.x, p1.y);
      overlayCtx.lineTo(p2.x, p2.y);
      overlayCtx.stroke();
      overlayCtx.restore();
    };

    // Helper: draw a horizontal double-arrow measurement between two points
    const drawHorizontalDistanceMeasurement = (pLeft, pRight, value, color = ANNOTATION_PRIMARY_COLOR) => {
      const barY = Math.max(pLeft.y, pRight.y) + 28;

      // Vertical drop lines (dotted)
      overlayCtx.save();
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = 1;
      overlayCtx.setLineDash([4, 3]);
      overlayCtx.beginPath();
      overlayCtx.moveTo(pLeft.x, pLeft.y);
      overlayCtx.lineTo(pLeft.x, barY);
      overlayCtx.stroke();
      overlayCtx.beginPath();
      overlayCtx.moveTo(pRight.x, pRight.y);
      overlayCtx.lineTo(pRight.x, barY);
      overlayCtx.stroke();
      overlayCtx.setLineDash([]);
      overlayCtx.restore();

      // Horizontal measurement bar with arrows
      overlayCtx.save();
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = 2;
      overlayCtx.beginPath();
      overlayCtx.moveTo(pLeft.x, barY);
      overlayCtx.lineTo(pRight.x, barY);
      overlayCtx.stroke();

      // Arrow heads at each end
      const arrowSize = 8;
      // Left arrow (pointing left)
      overlayCtx.fillStyle = color;
      overlayCtx.beginPath();
      overlayCtx.moveTo(pLeft.x, barY);
      overlayCtx.lineTo(pLeft.x + arrowSize, barY - arrowSize * 0.5);
      overlayCtx.lineTo(pLeft.x + arrowSize, barY + arrowSize * 0.5);
      overlayCtx.closePath();
      overlayCtx.fill();
      // Right arrow (pointing right)
      overlayCtx.beginPath();
      overlayCtx.moveTo(pRight.x, barY);
      overlayCtx.lineTo(pRight.x - arrowSize, barY - arrowSize * 0.5);
      overlayCtx.lineTo(pRight.x - arrowSize, barY + arrowSize * 0.5);
      overlayCtx.closePath();
      overlayCtx.fill();
      overlayCtx.restore();

      // Label centered on the bar
      overlayCtx.save();
      overlayCtx.fillStyle = color;
      overlayCtx.font = 'bold 15px monospace';
      overlayCtx.textAlign = 'center';
      overlayCtx.fillText(value, (pLeft.x + pRight.x) / 2, barY - 6);
      overlayCtx.restore();
    };

    const drawAnnotations = () => {
      overlayCtx.clearRect(0, 0, width, height);

      // ============================================================
      // METRIC-SPECIFIC VISUALIZATIONS (Lower Body)
      // ============================================================
      const activeMetric = selectedMetricRef.current;

      if (activeMetric && lowerMetrics && metricAnnotationVisibleRef.current) {
        if (selectedMetric === 'stanceWidth') {
          const p1 = transformAndProject(majorKeypoints.L_Ankle);
          const p2 = transformAndProject(majorKeypoints.R_Ankle);
          if (p1 && p2) {
            drawDoubleArrowLine(p1, p2, 'Stance Width', lowerMetrics.stanceWidth.toFixed(2) + ' m');
          }
        } else if (selectedMetric === 'strideLength') {
          const pelvisProj = transformAndProject(majorKeypoints.Pelvis);
          const lToe = transformAndProject(majorKeypoints.L_Foot);
          if (pelvisProj && lToe) {
            pelvisProj.y = lToe.y;
            drawDoubleArrowLine(pelvisProj, lToe, 'Stride Length', lowerMetrics.strideLength.toFixed(2) + ' m');
          }
        } else if (selectedMetric === 'frontKneeAngle') {
          const hip = transformAndProject(majorKeypoints.L_Hip);
          const knee = transformAndProject(majorKeypoints.L_Knee);
          const ankle = transformAndProject(majorKeypoints.L_Ankle);
          if (hip && knee && ankle) {
            drawAngleArc(knee, hip, ankle, lowerMetrics.frontKneeAngle);
          }
        } else if (selectedMetric === 'frontFootOrientation') {
          // --- FRONT FOOT ORIENTATION ---
          const ankleIdx = majorKeypoints.L_Ankle;
          const footIdx = majorKeypoints.L_Foot;

          const pAnkle = transformAndProject(ankleIdx);
          const pFoot = transformAndProject(footIdx);

          if (pAnkle && pFoot && jointsForAnnotation[ankleIdx] && jointsForAnnotation[footIdx]) {
            // 1. Draw the ankle→foot bone
            drawBoneLine(pAnkle, pFoot, ANNOTATION_BONE_COLOR, 3);

            // 2. Project foot-ankle vector onto ground plane (XZ plane)
            const anklePos = new THREE.Vector3(
              jointsForAnnotation[ankleIdx][0],
              jointsForAnnotation[ankleIdx][1],
              jointsForAnnotation[ankleIdx][2]
            );
            const footPos = new THREE.Vector3(
              jointsForAnnotation[footIdx][0],
              jointsForAnnotation[footIdx][1],
              jointsForAnnotation[footIdx][2]
            );

            // Foot vector projected on ground plane (Y = 0)
            const footVectorProjected = new THREE.Vector3(
              footPos.x - anklePos.x,
              0,
              footPos.z - anklePos.z
            );
            const projectedLen = footVectorProjected.length();

            const handednessNormalized =
              typeof handedness === "string" ? handedness.trim().toLowerCase() : "";
            const isLeftHandedRef = handednessNormalized === "left";
            let refDir = new THREE.Vector3(0, 0, -1);
            if (!isFrontView) {
              refDir = new THREE.Vector3(isLeftHandedRef ? -1 : 1, 0, 0);
            }
            const refPoint3D = anklePos.clone().add(refDir.multiplyScalar(2 * projectedLen));

            const pRef = transformAndProjectPoint(refPoint3D);

            if (pRef) {
              // 3. Dotted reference line from ankle to the projected reference point
              drawDottedLine(pAnkle, pRef, ANNOTATION_PRIMARY_COLOR, 1.5);

              // 4. Angle arc between reference line and foot bone, centred on ankle
              drawAngleArc(pAnkle, pFoot, pRef, lowerMetrics.frontFootOrientation);
            }
          }
        }
      }

      // ============================================================
      // METRIC-SPECIFIC VISUALIZATIONS (Custom Metrics)
      // ============================================================
      if (activeMetric && metricAnnotationVisibleRef.current) {
        const activeCustomMetric = getCustomMetricByKey(activeMetric);
        if (activeCustomMetric && jointsForAnnotation) {
          const selectedPoints = Array.isArray(activeCustomMetric.selectedPoints)
            ? activeCustomMetric.selectedPoints
            : [];
          const customValue = computeCustomMetricValue(activeCustomMetric, jointsForAnnotation);

          if (activeCustomMetric.type === "angle" && selectedPoints.length >= 3 && Number.isFinite(customValue)) {
            const [p1Idx, p2Idx, p3Idx] = selectedPoints;
            const p1 = transformAndProject(p1Idx);
            const p2 = transformAndProject(p2Idx);
            const p3 = transformAndProject(p3Idx);
            if (p1 && p2 && p3) {
              drawAngleArc(p2, p1, p3, customValue);
            }
          } else if (activeCustomMetric.type === "distance" && selectedPoints.length >= 2 && Number.isFinite(customValue)) {
            const [p1Idx, p2Idx] = selectedPoints;
            const p1 = transformAndProject(p1Idx);
            const p2 = transformAndProject(p2Idx);
            if (p1 && p2) {
              drawDoubleArrowLine(
                p1,
                p2,
                activeCustomMetric.label || "Custom Metric",
                `${customValue.toFixed(2)} m`
              );
            }
          }
        }
      }

      // ============================================================
      // METRIC-SPECIFIC VISUALIZATIONS (Upper Body)
      // ============================================================
      if (selectedMetric && upperMetrics && metricAnnotationVisibleRef.current) {
        const lShoulder = majorKeypoints.L_Shoulder;
        const lElbow = majorKeypoints.L_Elbow;
        const lWrist = majorKeypoints.L_Wrist;
        const rShoulder = majorKeypoints.R_Shoulder;

        if (selectedMetric === 'frontElbowAngle') {
          const shoulder = transformAndProject(lShoulder);
          const elbow = transformAndProject(lElbow);
          const wrist = transformAndProject(lWrist);
          if (shoulder && elbow && wrist) {
            drawAngleArc(elbow, shoulder, wrist, upperMetrics.frontElbowAngle);
          }
        } else if (selectedMetric === 'trunkInclination') {
          // --- TRUNK INCLINATION ---
          const pelvisIdx = majorKeypoints.Spine3;
          const neckIdx = majorKeypoints.Neck;

          const pPelvis = transformAndProject(pelvisIdx);
          const pNeck = transformAndProject(neckIdx);

          if (pPelvis && pNeck && jointsForAnnotation[pelvisIdx]) {
            // 1. Draw trunk bone
            drawBoneLine(pPelvis, pNeck, ANNOTATION_BONE_COLOR, 3);

            // 2. Build a reference point directly below the pelvis in 3D (−Y = down)
            const pelvisPos = new THREE.Vector3(
              jointsForAnnotation[pelvisIdx][0],
              jointsForAnnotation[pelvisIdx][1],
              jointsForAnnotation[pelvisIdx][2]
            );
            const neckPos = new THREE.Vector3(
              jointsForAnnotation[neckIdx][0],
              jointsForAnnotation[neckIdx][1],
              jointsForAnnotation[neckIdx][2]
            );
            const trunkLen = pelvisPos.distanceTo(neckPos);
            // −Y is downward in the joint coordinate system
            const refPoint3D = pelvisPos.clone().add(new THREE.Vector3(0, -5 * trunkLen, 0));

            const pRef = transformAndProjectPoint(refPoint3D);

            if (pRef) {
              // 3. Dotted vertical reference line
              drawDottedLine(pPelvis, pRef, ANNOTATION_PRIMARY_COLOR, 1.5);

              // 4. Angle arc: vertex at pelvis, arms toward neck and the vertical ref
              drawAngleArc(pPelvis, pNeck, pRef, upperMetrics.trunkInclination);
            }
          }
        } else if (selectedMetric === 'headPosition') {
          // --- HEAD POSITION ---
          const pelvisIdx = 0;
          const headIdx = 125;

          const pPelvis = transformAndProject(pelvisIdx);
          const pHead = transformAndProject(headIdx);

          if (pPelvis && pHead && jointsForAnnotation[pelvisIdx] && jointsForAnnotation[headIdx]) {
            const pelvisPos = new THREE.Vector3(
              jointsForAnnotation[pelvisIdx][0],
              jointsForAnnotation[pelvisIdx][1],
              jointsForAnnotation[pelvisIdx][2]
            );
            const headPos = new THREE.Vector3(
              jointsForAnnotation[headIdx][0],
              jointsForAnnotation[headIdx][1],
              jointsForAnnotation[headIdx][2]
            );

            // Vertical reference point: same Y as head, but X/Z same as pelvis
            const vertRefPoint3D = new THREE.Vector3(
              pelvisPos.x,
              headPos.y,
              pelvisPos.z
            );

            const pVertRef = transformAndProjectPoint(vertRefPoint3D);

            if (pVertRef) {
              // 1. Draw vertical dotted line from pelvis up to the vertical reference point
              drawDottedLine(pPelvis, pVertRef, ANNOTATION_PRIMARY_COLOR, 1.5);

              // 2. Determine left/right for the horizontal measurement
              const leftPt = pVertRef.x <= pHead.x ? pVertRef : pHead;
              const rightPt = pVertRef.x <= pHead.x ? pHead : pVertRef;

              // 3. Draw the horizontal distance measurement bar
              drawHorizontalDistanceMeasurement(leftPt, rightPt, upperMetrics.headPosition.toFixed(2) + ' m');
            }
          }
        }
      }

      // Draw joint highlights
      if (jointsForAnnotation && highlightedJoints.length > 0) {
        highlightedJointsRef.current.forEach((jointIdx) => {
          const pt = transformAndProject(jointIdx);
          if (pt) {
            const radius = 8;
            overlayCtx.strokeStyle = KEYPOINT_HIGHLIGHT_COLOR;
            overlayCtx.lineWidth = 2;
            overlayCtx.beginPath();
            overlayCtx.arc(pt.x, pt.y, radius, 0, 2 * Math.PI);
            overlayCtx.stroke();

            overlayCtx.fillStyle = KEYPOINT_HIGHLIGHT_COLOR;
            overlayCtx.beginPath();
            overlayCtx.arc(pt.x, pt.y, 2.5, 0, 2 * Math.PI);
            overlayCtx.fill();
          }
        });
      }
    };

    let animationId;
    const animate = () => {
      animationId = requestAnimationFrame(animate);
      if (needsSkeletonRebuild) {
        jointMeshes = [];
        needsSkeletonRebuild = false;
        if (skeletonWrapper) {
          wrapperForAnnotation.remove(skeletonWrapper);
        }
        const rebuilt = createMHRSkeleton(jointsForAnnotation, highlightedJointsRef.current);
        if (rebuilt) {
          rebuilt.traverse((node) => {
            if (node.userData && node.userData.index !== undefined) {
              jointMeshes.push(node);
            }
          });
          skeletonWrapper = new THREE.Group();
          if (originalFrameJoints) {
            const rebuiltOriginal = createMHRSkeleton(
              originalFrameJoints,
              [],
              {
                baseColor: 0x94a3b8,
                jointColor: 0x94a3b8,
                highlightColor: 0x94a3b8,
                opacity: 0.28,
                interactive: false
              }
            );
            if (rebuiltOriginal) {
              rebuiltOriginal.visible = showOriginalSkeletonRef.current;
              skeletonWrapper.add(rebuiltOriginal);
              originalSkeletonGroupRef.current = rebuiltOriginal;
            }
          }
          skeletonWrapper.add(rebuilt);
          skeletonWrapper.rotation.x = 135 * (Math.PI / 180);
          wrapperForAnnotation.add(skeletonWrapper);
          skeletonGroup = rebuilt;
          skeletonGroupRef.current = rebuilt;
          if (gizmoGroupRef.current) {
            skeletonGroup.add(gizmoGroupRef.current);
          }
        }
      }
      if (gizmoGroupRef.current && jointsForAnnotation) {
        const selectedIdx = selectedJointIndexRef.current;
        if (selectedIdx !== null && jointsForAnnotation[selectedIdx]) {
          const p = jointsForAnnotation[selectedIdx];
          gizmoGroupRef.current.position.set(p[0], p[1], p[2]);
          gizmoGroupRef.current.visible = isEditModeRef.current;
        } else {
          gizmoGroupRef.current.visible = false;
        }
      }
      renderer.render(scene, camera);
      drawAnnotations();
    };
    animate();

    // The skeleton panel flexes with the viewport, so resize the renderer,
    // camera and overlay whenever its container changes size.
    const resizeObserver = typeof ResizeObserver !== "undefined"
      ? new ResizeObserver(() => {
        const nextWidth = skeletonContainer.clientWidth;
        const nextHeight = skeletonContainer.clientHeight;
        if (!nextWidth || !nextHeight || (nextWidth === width && nextHeight === height)) return;
        width = nextWidth;
        height = nextHeight;
        renderer.setSize(width, height);
        overlayCanvas.width = width;
        overlayCanvas.height = height;
        camera.aspect = width / height;
        camera.fov = fitSkeletonFov(camera.aspect);
        camera.updateProjectionMatrix();
      })
      : null;
    if (resizeObserver) resizeObserver.observe(skeletonContainer);

    return () => {
      if (resizeObserver) resizeObserver.disconnect();
      if (animationId) cancelAnimationFrame(animationId);
      if (cleanupPointerHandlers) cleanupPointerHandlers();
      if (cleanupMouseControls) cleanupMouseControls();
      originalSkeletonGroupRef.current = null;
      if (skeletonCameraRef.current === camera) {
        skeletonCameraRef.current = null;
      }
      overlayCanvas.remove();
      scene.traverse((node) => {
        if (node.geometry) node.geometry.dispose();
        if (node.material) {
          const materials = Array.isArray(node.material) ? node.material : [node.material];
          materials.forEach((material) => material.dispose());
        }
      });
      renderer.domElement.remove();
    };
  }, [jointsData, currentFrameIndex, highlightedJoints, heightCm, handedness, isEditMode, editedVersion, applySharedCameraZoom]);

  const handleMetricClick = (metricKey) => {
    if (selectedMetric === metricKey) {
      setSelectedMetric(null);
      setHighlightedJoints([]);
    } else {
      setSelectedMetric(metricKey);
      setHighlightedJoints(getMetricJointIndices(metricKey));
    }
  };

  const toggleOriginalSkeleton = () => {
    setShowOriginalSkeleton((prev) => !prev);
  };

  // Backward-compatible alias for any stale hot-reload references.
  const toggleAnnotations = toggleOriginalSkeleton;

  const anatomicalLeadingMap = isLeftHandedBatsman
    ? { left: "R", right: "L" }
    : { left: "L", right: "R" };

  // Keypoint name to index mapping for natural language processing
  const KEYPOINT_NAME_MAP = {
    "pelvis": 0, "hips": 0, "hip center": 0,
    "spine1": 34, "lower spine": 34, "lower back": 34,
    "spine2": 35, "mid spine": 35, "middle back": 35,
    "spine3": 36, "upper spine": 36, "upper back": 36,
    "neck": 109,
    "head": 125,
    // Preferred batting-side convention: L=Leading, R=Trailing.
    "l shoulder": majorKeypoints.L_Shoulder, "leading shoulder": majorKeypoints.L_Shoulder, "lead shoulder": majorKeypoints.L_Shoulder, "front shoulder": majorKeypoints.L_Shoulder,
    "l elbow": majorKeypoints.L_Elbow, "leading elbow": majorKeypoints.L_Elbow, "lead elbow": majorKeypoints.L_Elbow, "front elbow": majorKeypoints.L_Elbow,
    "l wrist": majorKeypoints.L_Wrist, "l hand": majorKeypoints.L_Wrist, "leading wrist": majorKeypoints.L_Wrist, "lead wrist": majorKeypoints.L_Wrist, "front wrist": majorKeypoints.L_Wrist, "leading hand": majorKeypoints.L_Wrist,
    "l hip": majorKeypoints.L_Hip, "leading hip": majorKeypoints.L_Hip, "lead hip": majorKeypoints.L_Hip, "front hip": majorKeypoints.L_Hip,
    "l knee": majorKeypoints.L_Knee, "leading knee": majorKeypoints.L_Knee, "lead knee": majorKeypoints.L_Knee, "front knee": majorKeypoints.L_Knee,
    "l ankle": majorKeypoints.L_Ankle, "l foot": majorKeypoints.L_Ankle, "leading ankle": majorKeypoints.L_Ankle, "lead ankle": majorKeypoints.L_Ankle, "front ankle": majorKeypoints.L_Ankle, "leading foot": majorKeypoints.L_Ankle,

    "r shoulder": majorKeypoints.R_Shoulder, "trailing shoulder": majorKeypoints.R_Shoulder, "trail shoulder": majorKeypoints.R_Shoulder, "rear shoulder": majorKeypoints.R_Shoulder, "back shoulder": majorKeypoints.R_Shoulder,
    "r elbow": majorKeypoints.R_Elbow, "trailing elbow": majorKeypoints.R_Elbow, "trail elbow": majorKeypoints.R_Elbow, "rear elbow": majorKeypoints.R_Elbow, "back elbow": majorKeypoints.R_Elbow,
    "r wrist": majorKeypoints.R_Wrist, "r hand": majorKeypoints.R_Wrist, "trailing wrist": majorKeypoints.R_Wrist, "trail wrist": majorKeypoints.R_Wrist, "rear wrist": majorKeypoints.R_Wrist, "back wrist": majorKeypoints.R_Wrist, "trailing hand": majorKeypoints.R_Wrist,
    "r hip": majorKeypoints.R_Hip, "trailing hip": majorKeypoints.R_Hip, "trail hip": majorKeypoints.R_Hip, "rear hip": majorKeypoints.R_Hip, "back hip": majorKeypoints.R_Hip,
    "r knee": majorKeypoints.R_Knee, "trailing knee": majorKeypoints.R_Knee, "trail knee": majorKeypoints.R_Knee, "rear knee": majorKeypoints.R_Knee, "back knee": majorKeypoints.R_Knee,
    "r ankle": majorKeypoints.R_Ankle, "r foot": majorKeypoints.R_Ankle, "trailing ankle": majorKeypoints.R_Ankle, "trail ankle": majorKeypoints.R_Ankle, "rear ankle": majorKeypoints.R_Ankle, "back ankle": majorKeypoints.R_Ankle, "trailing foot": majorKeypoints.R_Ankle,

    // Backward-compatible anatomical aliases (resolved from handedness).
    "left shoulder": majorKeypoints[`${anatomicalLeadingMap.left}_Shoulder`],
    "left elbow": majorKeypoints[`${anatomicalLeadingMap.left}_Elbow`],
    "left wrist": majorKeypoints[`${anatomicalLeadingMap.left}_Wrist`],
    "left hand": majorKeypoints[`${anatomicalLeadingMap.left}_Wrist`],
    "left hip": majorKeypoints[`${anatomicalLeadingMap.left}_Hip`],
    "left knee": majorKeypoints[`${anatomicalLeadingMap.left}_Knee`],
    "left ankle": majorKeypoints[`${anatomicalLeadingMap.left}_Ankle`],
    "left foot": majorKeypoints[`${anatomicalLeadingMap.left}_Ankle`],
    "right shoulder": majorKeypoints[`${anatomicalLeadingMap.right}_Shoulder`],
    "right elbow": majorKeypoints[`${anatomicalLeadingMap.right}_Elbow`],
    "right wrist": majorKeypoints[`${anatomicalLeadingMap.right}_Wrist`],
    "right hand": majorKeypoints[`${anatomicalLeadingMap.right}_Wrist`],
    "right hip": majorKeypoints[`${anatomicalLeadingMap.right}_Hip`],
    "right knee": majorKeypoints[`${anatomicalLeadingMap.right}_Knee`],
    "right ankle": majorKeypoints[`${anatomicalLeadingMap.right}_Ankle`],
    "right foot": majorKeypoints[`${anatomicalLeadingMap.right}_Ankle`],
    // Body part groups
    "shoulders": [majorKeypoints.L_Shoulder, majorKeypoints.R_Shoulder],
    "elbows": [majorKeypoints.L_Elbow, majorKeypoints.R_Elbow],
    "wrists": [majorKeypoints.L_Wrist, majorKeypoints.R_Wrist],
    "hands": [majorKeypoints.L_Wrist, majorKeypoints.R_Wrist],
    "knees": [majorKeypoints.L_Knee, majorKeypoints.R_Knee],
    "ankles": [majorKeypoints.L_Ankle, majorKeypoints.R_Ankle],
    "feet": [majorKeypoints.L_Ankle, majorKeypoints.R_Ankle],
    "arms": [majorKeypoints.L_Shoulder, majorKeypoints.L_Elbow, majorKeypoints.L_Wrist, majorKeypoints.R_Shoulder, majorKeypoints.R_Elbow, majorKeypoints.R_Wrist],
    "legs": [majorKeypoints.L_Hip, majorKeypoints.L_Knee, majorKeypoints.L_Ankle, majorKeypoints.R_Hip, majorKeypoints.R_Knee, majorKeypoints.R_Ankle],
    "torso": [0, 34, 35, 36],
    "upper body": [36, majorKeypoints.L_Shoulder, majorKeypoints.R_Shoulder, majorKeypoints.L_Elbow, majorKeypoints.R_Elbow, majorKeypoints.L_Wrist, majorKeypoints.R_Wrist],
    "lower body": [majorKeypoints.L_Hip, majorKeypoints.R_Hip, majorKeypoints.L_Knee, majorKeypoints.R_Knee, majorKeypoints.L_Ankle, majorKeypoints.R_Ankle],
    "leading arm": [majorKeypoints.L_Shoulder, majorKeypoints.L_Elbow, majorKeypoints.L_Wrist],
    "trailing arm": [majorKeypoints.R_Shoulder, majorKeypoints.R_Elbow, majorKeypoints.R_Wrist],
    "leading leg": [majorKeypoints.L_Hip, majorKeypoints.L_Knee, majorKeypoints.L_Ankle],
    "trailing leg": [majorKeypoints.R_Hip, majorKeypoints.R_Knee, majorKeypoints.R_Ankle],
    "front leg": [majorKeypoints.L_Hip, majorKeypoints.L_Knee, majorKeypoints.L_Ankle],
    "back leg": [majorKeypoints.R_Hip, majorKeypoints.R_Knee, majorKeypoints.R_Ankle]
  };

  const directionalSemantics = useMemo(() => {
    const handednessLabel = isLeftHandedBatsman ? "Left" : "Right";
    const viewLabel = isFrontView ? "Front" : "Side";
    const forwardSign = isFrontView ? 1 : (isLeftHandedBatsman ? -1 : 1);
    const backwardSign = -forwardSign;

    // The skeleton wrapper is rendered with a fixed X tilt (see skeletonWrapper.rotation.x).
    // Use this to interpret local +Y/-Y in the currently displayed frame.
    const renderTiltXRad = (135 * Math.PI) / 180;
    const yPositiveMeansUp = Math.cos(renderTiltXRad) >= 0;
    const yPlusLabel = yPositiveMeansUp ? "up" : "down";
    const yMinusLabel = yPositiveMeansUp ? "down" : "up";
    const upSign = yPositiveMeansUp ? 1 : -1;
    const downSign = -upSign;

    const directionLine = isFrontView
      ? `left=x-, right=x+, ${yPlusLabel}=y+, ${yMinusLabel}=y-, forward=z+, backward=z-.`
      : `forward=x${forwardSign > 0 ? "+" : "-"}, backward=x${backwardSign > 0 ? "+" : "-"}, left=z-, right=z+, ${yPlusLabel}=y+, ${yMinusLabel}=y-.`;
    const positiveAxisMeaning = {
      x: isFrontView ? "right" : (forwardSign > 0 ? "forward" : "backward"),
      y: yPlusLabel,
      z: isFrontView ? "forward" : "right"
    };
    const negativeAxisMeaning = {
      x: isFrontView ? "left" : (forwardSign > 0 ? "backward" : "forward"),
      y: yMinusLabel,
      z: isFrontView ? "backward" : "left"
    };

    const axisAliases = {
      x: { index: 0 },
      y: { index: 1 },
      z: { index: 2 },
      horizontal: { index: isFrontView ? 0 : 2 },
      vertical: { index: 1 },
      depth: { index: isFrontView ? 2 : 0 },
      left: { index: isFrontView ? 0 : 2, sign: -1, directional: true },
      right: { index: isFrontView ? 0 : 2, sign: 1, directional: true },
      up: { index: 1, sign: upSign, directional: true },
      down: { index: 1, sign: downSign, directional: true },
      forward: {
        index: isFrontView ? 2 : 0,
        sign: forwardSign,
        directional: true
      },
      backward: {
        index: isFrontView ? 2 : 0,
        sign: backwardSign,
        directional: true
      },
      front: {
        index: isFrontView ? 2 : 0,
        sign: forwardSign,
        directional: true
      },
      back: {
        index: isFrontView ? 2 : 0,
        sign: backwardSign,
        directional: true
      },
      toward: {
        index: isFrontView ? 2 : 0,
        sign: forwardSign,
        directional: true
      },
      towards: {
        index: isFrontView ? 2 : 0,
        sign: forwardSign,
        directional: true
      },
      away: {
        index: isFrontView ? 2 : 0,
        sign: backwardSign,
        directional: true
      }
    };

    return {
      handednessLabel,
      viewLabel,
      directionLine,
      positiveAxisMeaning,
      negativeAxisMeaning,
      axisAliases
    };
  }, [isFrontView, isLeftHandedBatsman]);

  const hasExplicitDirectionalIntent = (message) => {
    if (typeof message !== "string") return false;
    const text = message.toLowerCase();
    const patterns = [
      /\b(up|down|left|right)\b/,
      /\b(forward|backward|toward|towards|away)\b/,
      /\b(increase|decrease|reduce|more|less)\b/,
      /\b(raise|drop|lift|push|pull|open|close)\b/,
      /\b(clockwise|counterclockwise|anticlockwise)\b/
    ];
    return patterns.some((pattern) => pattern.test(text));
  };

  const scoreMetricForDirection = (metricKey, value) => {
    if (!Number.isFinite(value)) return -1e9;
    const grade = classifyMetric(metricKey, value);
    const rank = GRADE_PRIORITY[grade] ?? 0;

    const eliteIntervals = toIntervals(METRIC_CLASSIFICATION_RANGES[metricKey]?.elite);
    if (!eliteIntervals || eliteIntervals.length === 0) {
      return rank * 10;
    }

    let bestNormalizedDistance = Number.POSITIVE_INFINITY;
    eliteIntervals.forEach(([min, max]) => {
      const intervalWidth = Math.max(1e-6, max - min);
      const distance = value < min ? (min - value) : value > max ? (value - max) : 0;
      bestNormalizedDistance = Math.min(bestNormalizedDistance, distance / intervalWidth);
    });

    return rank * 10 - bestNormalizedDistance;
  };

  // Get frame-by-frame metrics summary for LLM context
  const getFrameByFrameMetrics = useCallback(() => {
    const totalFrames = frames.length;
    if (totalFrames === 0) return "No frames available.";

    // Sample frames for context (every 5th frame or less for efficiency)
    const sampleInterval = Math.max(1, Math.floor(totalFrames / 10));
    const sampledFrames = [];

    for (let i = 0; i < totalFrames; i += sampleInterval) {
      const upperMetric = allFramesUpperMetrics[i];
      const lowerMetric = allFramesLowerMetrics[i];

      if (upperMetric || lowerMetric) {
        sampledFrames.push({
          frame: i + 1,
          upper: upperMetric ? {
            trunkInclination: upperMetric.trunkInclination?.toFixed(1),
            shoulderRotation: upperMetric.shoulderRotation?.toFixed(1),
            frontElbowAngle: upperMetric.frontElbowAngle?.toFixed(1),
            headPosition: upperMetric.headPosition?.toFixed(3)
          } : null,
          lower: lowerMetric ? {
            stanceWidth: lowerMetric.stanceWidth?.toFixed(3),
            strideLength: lowerMetric.strideLength?.toFixed(3),
            frontKneeAngle: lowerMetric.frontKneeAngle?.toFixed(1)
          } : null
        });
      }
    }

    if (sampledFrames.length === 0) return "No metrics computed yet.";

    let summary = `FRAME-BY-FRAME METRICS (sampled from ${totalFrames} frames):\n`;
    summary += "Format: Frame# | Trunk(°) | Shoulder(°) | Elbow(°) | Head(m) | Stance(m) | Stride(m) | Knee(°)\n";
    summary += "-".repeat(80) + "\n";

    for (const f of sampledFrames) {
      const trunk = f.upper?.trunkInclination || "-";
      const shoulder = f.upper?.shoulderRotation || "-";
      const elbow = f.upper?.frontElbowAngle || "-";
      const head = f.upper?.headPosition || "-";
      const stance = f.lower?.stanceWidth || "-";
      const stride = f.lower?.strideLength || "-";
      const knee = f.lower?.frontKneeAngle || "-";
      summary += `Frame ${f.frame.toString().padStart(3)} | ${trunk}° | ${shoulder}° | ${elbow}° | ${head}m | ${stance}m | ${stride}m | ${knee}°\n`;
    }

    return summary;
  }, [frames.length, allFramesUpperMetrics, allFramesLowerMetrics]);

  // Get current skeleton positions for context
  const getSkeletonContext = useCallback(() => {
    const currentJoints = skeletonFramesRef.current?.[currentFrameIndex];
    if (!currentJoints) return "No skeleton data available for current frame.";

    const relevantJoints = {
      "Pelvis": currentJoints[0],
      "Spine3 (Upper Back)": currentJoints[36],
      "Neck": currentJoints[109],
      "Head": currentJoints[125],
      "L Shoulder (Leading)": currentJoints[majorKeypoints.L_Shoulder],
      "L Elbow (Leading)": currentJoints[majorKeypoints.L_Elbow],
      "L Wrist (Leading)": currentJoints[majorKeypoints.L_Wrist],
      "R Shoulder (Trailing)": currentJoints[majorKeypoints.R_Shoulder],
      "R Elbow (Trailing)": currentJoints[majorKeypoints.R_Elbow],
      "R Wrist (Trailing)": currentJoints[majorKeypoints.R_Wrist],
      "L Hip (Leading)": currentJoints[majorKeypoints.L_Hip],
      "L Knee (Leading)": currentJoints[majorKeypoints.L_Knee],
      "L Ankle (Leading)": currentJoints[majorKeypoints.L_Ankle],
      "R Hip (Trailing)": currentJoints[majorKeypoints.R_Hip],
      "R Knee (Trailing)": currentJoints[majorKeypoints.R_Knee],
      "R Ankle (Trailing)": currentJoints[majorKeypoints.R_Ankle]
    };

    let context = "CURRENT FRAME keypoint positions (x, y, z in meters):\n";
    for (const [name, pos] of Object.entries(relevantJoints)) {
      if (pos) {
        context += `${name}: [${pos[0].toFixed(3)}, ${pos[1].toFixed(3)}, ${pos[2].toFixed(3)}]\n`;
      }
    }
    return context;
  }, [currentFrameIndex, majorKeypoints]);

  // Save current skeleton state to undo history
  const saveToUndoHistory = useCallback(() => {
    if (!skeletonFramesRef.current || skeletonFramesRef.current.length === 0) return;

    // Deep clone the current skeleton frames
    const snapshot = skeletonFramesRef.current.map((frame) =>
      frame ? frame.map((joint) => [...joint]) : null
    );

    setUndoHistory((prev) => {
      const newHistory = [...prev, snapshot];
      // Keep only last MAX_HISTORY entries
      return newHistory.slice(-MAX_HISTORY);
    });

    // Clear redo history when a new edit is made
    setRedoHistory([]);
  }, [MAX_HISTORY]);

  // Keep ref updated for use in event handlers
  useEffect(() => {
    saveToUndoHistoryRef.current = saveToUndoHistory;
  }, [saveToUndoHistory]);

  // Undo last skeleton edit
  const handleUndo = useCallback(() => {
    if (undoHistory.length === 0) return;

    // Save current state to redo history
    if (skeletonFramesRef.current && skeletonFramesRef.current.length > 0) {
      const currentSnapshot = skeletonFramesRef.current.map((frame) =>
        frame ? frame.map((joint) => [...joint]) : null
      );
      setRedoHistory((prev) => [...prev, currentSnapshot].slice(-MAX_HISTORY));
    }

    // Pop the last undo state and apply it
    const newUndoHistory = [...undoHistory];
    const previousState = newUndoHistory.pop();
    setUndoHistory(newUndoHistory);

    if (previousState) {
      skeletonFramesRef.current = previousState.map((frame) =>
        frame ? frame.map((joint) => [...joint]) : null
      );
      setEditedVersion((v) => v + 1);
    }
  }, [undoHistory, MAX_HISTORY]);

  // Redo previously undone edit
  const handleRedo = useCallback(() => {
    if (redoHistory.length === 0) return;

    // Save current state to undo history
    if (skeletonFramesRef.current && skeletonFramesRef.current.length > 0) {
      const currentSnapshot = skeletonFramesRef.current.map((frame) =>
        frame ? frame.map((joint) => [...joint]) : null
      );
      setUndoHistory((prev) => [...prev, currentSnapshot].slice(-MAX_HISTORY));
    }

    // Pop the last redo state and apply it
    const newRedoHistory = [...redoHistory];
    const nextState = newRedoHistory.pop();
    setRedoHistory(newRedoHistory);

    if (nextState) {
      skeletonFramesRef.current = nextState.map((frame) =>
        frame ? frame.map((joint) => [...joint]) : null
      );
      setEditedVersion((v) => v + 1);
    }
  }, [redoHistory, MAX_HISTORY]);

  // Apply skeleton edits from parsed AI response
  const applySkeletonEdits = useCallback((edits, options = {}) => {
    const { autoOrientToBetterGrades = true, directionalText = "" } = options;
    if (!edits || !Array.isArray(edits) || edits.length === 0) {
      return { success: false, message: "No valid edits to apply." };
    }

    if (!skeletonFramesRef.current || skeletonFramesRef.current.length === 0) {
      return { success: false, message: "No skeleton data available to edit." };
    }

    // Save to undo history before making changes
    saveToUndoHistory();

    let appliedCount = 0;
    const errors = [];
    const totalFrames = skeletonFramesRef.current.length;
    const affectedFrames = new Set();
    const touchedJointsByFrame = new Map();
    const touchedJointIndices = new Set();
    const bonePairs = buildMajorBoneIndices();
    const markTouched = (frameIdx, jointIdx) => {
      affectedFrames.add(frameIdx);
      touchedJointIndices.add(jointIdx);
      if (!touchedJointsByFrame.has(frameIdx)) {
        touchedJointsByFrame.set(frameIdx, new Set());
      }
      touchedJointsByFrame.get(frameIdx).add(jointIdx);
    };

    const metricJointsMap = getMetricJointsMap();
    const metricKeysByJointCache = new Map();
    const normalizeKeypointToken = (value) => {
      if (typeof value !== "string") return "";
      return value
        .toLowerCase()
        .replace(/\([^)]*\)/g, " ")
        .replace(/[_-]+/g, " ")
        .replace(/[^a-z0-9\s]+/g, " ")
        .replace(/\s+/g, " ")
        .trim();
    };
    const normalizedKeypointMap = new Map();
    Object.entries(KEYPOINT_NAME_MAP).forEach(([alias, mapped]) => {
      const normalizedAlias = normalizeKeypointToken(alias);
      if (!normalizedAlias || normalizedKeypointMap.has(normalizedAlias)) return;
      normalizedKeypointMap.set(normalizedAlias, mapped);
    });
    const inferRequestedSignForAxis = (axisIndex) => {
      if (typeof directionalText !== "string" || directionalText.trim().length === 0) return null;
      if (!Number.isInteger(axisIndex)) return null;

      const text = directionalText.toLowerCase();

      // Verb-first overrides for vertical motion, using current rendered axis semantics.
      if (axisIndex === 1) {
        const upAlias = directionalSemantics?.axisAliases?.up;
        const downAlias = directionalSemantics?.axisAliases?.down;
        if (/\b(drop|lower|down)\b/.test(text) && downAlias?.index === 1) {
          return downAlias.sign > 0 ? 1 : -1;
        }
        if (/\b(raise|lift|up)\b/.test(text) && upAlias?.index === 1) {
          return upAlias.sign > 0 ? 1 : -1;
        }
      }

      // Fall back to explicit directional alias mapping for current view/handedness.
      const aliases = directionalSemantics?.axisAliases || {};
      for (const [alias, aliasMeta] of Object.entries(aliases)) {
        if (!aliasMeta?.directional || aliasMeta.index !== axisIndex) continue;
        if (new RegExp(`\\b${alias}\\b`, "i").test(text)) {
          return aliasMeta.sign > 0 ? 1 : -1;
        }
      }

      return null;
    };
    const getMetricKeysForJoint = (jointIndex) => {
      if (metricKeysByJointCache.has(jointIndex)) {
        return metricKeysByJointCache.get(jointIndex);
      }
      const keys = Object.entries(metricJointsMap)
        .filter(([, jointIndices]) => jointIndices.includes(jointIndex))
        .map(([metricKey]) => metricKey);
      metricKeysByJointCache.set(jointIndex, keys);
      return keys;
    };

    for (const edit of edits) {
      try {
        const { keypoint, axis, delta, absolute, frames: targetFrames } = edit;

        // Determine which frames to edit
        let frameIndices = [];
        if (!targetFrames) {
          // Default behavior: apply across all frames.
          frameIndices = Array.from({ length: totalFrames }, (_, i) => i);
        } else if (targetFrames === "current") {
          frameIndices = [currentFrameIndex];
        } else if (targetFrames === "all") {
          frameIndices = Array.from({ length: totalFrames }, (_, i) => i);
        } else if (Array.isArray(targetFrames)) {
          // Convert 1-based frame numbers to 0-based indices
          frameIndices = targetFrames
            .map(f => (typeof f === "number" ? f - 1 : parseInt(f) - 1))
            .filter(f => f >= 0 && f < totalFrames);
        } else if (typeof targetFrames === "string") {
          // Parse range like "1-10" or "5,10,15"
          if (targetFrames.includes("-")) {
            const [start, end] = targetFrames.split("-").map(s => parseInt(s.trim()) - 1);
            for (let i = Math.max(0, start); i <= Math.min(totalFrames - 1, end); i++) {
              frameIndices.push(i);
            }
          } else if (targetFrames.includes(",")) {
            frameIndices = targetFrames.split(",")
              .map(s => parseInt(s.trim()) - 1)
              .filter(f => f >= 0 && f < totalFrames);
          }
        }

        if (frameIndices.length === 0) {
          errors.push(`No valid frames specified for edit on ${keypoint}`);
          continue;
        }
        const uniqueFrameIndices = [...new Set(frameIndices)].sort((a, b) => a - b);
        const frameWeightMap = computeBoundaryEaseWeights(uniqueFrameIndices, totalFrames);

        // Resolve keypoint name to index(es)
        let keypointIndices = [];
        const keypointRaw = typeof keypoint === "string" ? keypoint : "";
        const keypointLower = keypointRaw.toLowerCase().trim();
        const normalizedKeypoint = normalizeKeypointToken(keypointRaw);
        const mappedKeypoint = KEYPOINT_NAME_MAP[keypointLower] ?? normalizedKeypointMap.get(normalizedKeypoint);

        if (mappedKeypoint !== undefined) {
          const mapped = mappedKeypoint;
          keypointIndices = Array.isArray(mapped) ? mapped : [mapped];
        } else if (typeof keypoint === "string" && /^\d+$/.test(keypoint.trim())) {
          keypointIndices = [parseInt(keypoint.trim(), 10)];
        } else {
          errors.push(`Unknown keypoint: ${keypoint}`);
          continue;
        }

        // Resolve axis to index using handedness/view aware directional aliases.
        const axisAlias = typeof axis === "string"
          ? directionalSemantics.axisAliases[axis.toLowerCase().trim()]
          : null;
        const axisIndex = typeof axis === "number" ? axis : axisAlias?.index;

        if (axisIndex === undefined || axisIndex < 0 || axisIndex > 2) {
          errors.push(`Invalid axis: ${axis}`);
          continue;
        }

        // Apply the edit to each frame and keypoint
        for (const frameIdx of uniqueFrameIndices) {
          const frameJoints = skeletonFramesRef.current[frameIdx];
          if (!frameJoints) continue;
          const frameWeight = frameWeightMap.get(frameIdx) ?? 1;

          for (const kpIdx of keypointIndices) {
            if (kpIdx < 0 || kpIdx >= frameJoints.length || !frameJoints[kpIdx]) {
              continue;
            }

            if (absolute !== undefined) {
              const original = frameJoints[kpIdx][axisIndex];
              frameJoints[kpIdx][axisIndex] = original + (absolute - original) * frameWeight;
              markTouched(frameIdx, kpIdx);
            } else if (delta !== undefined) {
              const parsedDelta = Number(delta);
              if (!Number.isFinite(parsedDelta)) continue;
              let directionalDelta = axisAlias?.directional
                ? Math.abs(parsedDelta) * axisAlias.sign
                : parsedDelta;

              if (!axisAlias?.directional) {
                const requestedSign = inferRequestedSignForAxis(axisIndex);
                if (requestedSign !== null && Math.abs(directionalDelta) > 0) {
                  directionalDelta = Math.abs(directionalDelta) * requestedSign;
                }
              }

              const weightedMagnitude = Math.abs(directionalDelta) * frameWeight;
              if (weightedMagnitude < 1e-8) continue;

              let signedDelta = directionalDelta;
              const shouldAutoOrientDelta = autoOrientToBetterGrades
                && Math.abs(directionalDelta) > 0
                && !axisAlias?.directional
                && !edit.preserveDirection;

              if (shouldAutoOrientDelta) {
                const metricKeys = getMetricKeysForJoint(kpIdx);
                if (metricKeys.length > 0) {
                  const original = frameJoints[kpIdx][axisIndex];
                  const magnitude = weightedMagnitude;
                  const prevJointsForScore = frameIdx > 0 ? skeletonFramesRef.current[frameIdx - 1] : null;

                  frameJoints[kpIdx][axisIndex] = original + magnitude;
                  const plusScore = metricKeys.reduce((sum, metricKey) => {
                    const metricValue = getMetricValueFromJoints(metricKey, frameJoints, prevJointsForScore);
                    return sum + scoreMetricForDirection(metricKey, metricValue);
                  }, 0);

                  frameJoints[kpIdx][axisIndex] = original - magnitude;
                  const minusScore = metricKeys.reduce((sum, metricKey) => {
                    const metricValue = getMetricValueFromJoints(metricKey, frameJoints, prevJointsForScore);
                    return sum + scoreMetricForDirection(metricKey, metricValue);
                  }, 0);

                  frameJoints[kpIdx][axisIndex] = original;
                  signedDelta = plusScore >= minusScore ? magnitude : -magnitude;
                } else {
                  signedDelta = Math.sign(directionalDelta || 1) * weightedMagnitude;
                }
              } else {
                signedDelta = directionalDelta * frameWeight;
              }

              frameJoints[kpIdx][axisIndex] += signedDelta;
              markTouched(frameIdx, kpIdx);
            }
            appliedCount++;
          }
        }
      } catch (err) {
        errors.push(`Error processing edit: ${err.message}`);
      }
    }

    if (appliedCount > 0) {
      recordUserModifiedFrame(currentFrameIndex);
      const sortedAffectedFrames = [...affectedFrames].sort((a, b) => a - b);
      const touchedJointList = [...touchedJointIndices];
      const centerFrameForEdit = sortedAffectedFrames.length > 0
        ? sortedAffectedFrames[Math.floor(sortedAffectedFrames.length / 2)]
        : currentFrameIndex;
      const temporalSigma = Math.max(4, Math.min(14, (sortedAffectedFrames.length || 1) * 0.2 + 4));

      if (sortedAffectedFrames.length > 1 && touchedJointList.length > 0) {
        smoothJointTrajectories(sortedAffectedFrames, touchedJointList, 0.18);
      }

      if (sortedAffectedFrames.length > 0) {
        const continuityFrames = [...new Set(sortedAffectedFrames.flatMap((idx) => [idx - 1, idx, idx + 1]))]
          .filter((idx) => idx >= 0 && idx < totalFrames);
        pullFramesTowardReferenceMotion(continuityFrames, centerFrameForEdit, touchedJointsByFrame, {
          sigma: temporalSigma,
          nearPull: 0.02,
          farPull: 0.2
        });
        stabilizeFootPlants(continuityFrames, centerFrameForEdit, touchedJointsByFrame, {
          sigma: temporalSigma,
          minStrength: 0.08,
          maxStrength: 0.4
        });
        applyTemporalLaplacianRegularization(continuityFrames, touchedJointsByFrame, {
          iterations: 2,
          alpha: 0.18
        });
        refineFramesWithContinuity(continuityFrames, {
          lockedByFrame: touchedJointsByFrame,
          warmStartBlend: 0.22,
          passes: 3,
          chainIterations: 10
        });
      }

      [...affectedFrames].forEach((frameIdx) => {
        const frameJoints = skeletonFramesRef.current[frameIdx];
        if (!frameJoints) return;
        solveFramePosture(frameIdx, frameJoints, {
          passes: 2,
          chainIterations: 8,
          bonePairs
        });
      });
      setEditedVersion((v) => v + 1);
      // Open transform panel for the first modified joint so user can inspect/edit it
      const firstTouched = [...touchedJointIndices][0];
      if (firstTouched !== undefined && selectJointForPanelRef.current) {
        selectJointForPanelRef.current(firstTouched);
      }
    }

    return {
      success: appliedCount > 0,
      message: appliedCount > 0
        ? `Applied ${appliedCount} edit(s) successfully.${errors.length > 0 ? ` Warnings: ${errors.join("; ")}` : ""}`
        : `Failed to apply edits. Errors: ${errors.join("; ")}`
    };
  }, [currentFrameIndex, KEYPOINT_NAME_MAP, saveToUndoHistory, majorKeypoints, heightCm, handedness, isFrontView, recordUserModifiedFrame, directionalSemantics]);

  // Process chat message with the Groq-backed editing agent
  const processChatMessage = useCallback(async (userMessage) => {
    setIsChatLoading(true);
    setChatError(null);

    // Add user message to chat
    const newUserMessage = { role: "user", content: userMessage };
    setChatMessages((prev) => [...prev, newUserMessage]);

    try {
      const skeletonContext = getSkeletonContext();
      const frameMetrics = getFrameByFrameMetrics();

      const userHasDirectionalIntent = hasExplicitDirectionalIntent(userMessage);

      const systemPrompt = buildEditingAgentSystemPrompt({
        directionalSemantics,
        currentFrameIndex,
        totalFrames: frames.length,
        skeletonContext,
        frameMetrics
      });

      const responseContent = await callAiAgent("editing", {
        systemPrompt,
        humanPrompt: userMessage,
        history: chatMessages.slice(-10)
      });

      const parsedResponse = extractJsonObject(responseContent)
        || { explanation: responseContent, edits: [] };

      // Apply edits if any
      console.log("[Editing Agent JSON Output]", JSON.stringify(parsedResponse));
      let resultMessage = String(parsedResponse.explanation || "").trim();

      if (parsedResponse.edits && parsedResponse.edits.length > 0) {
        const editResult = applySkeletonEdits(parsedResponse.edits, {
          autoOrientToBetterGrades: !userHasDirectionalIntent,
          directionalText: userMessage
        });
        resultMessage = [resultMessage, editResult.message].filter(Boolean).join("\n\n");
      }

      if (!resultMessage) {
        throw new Error("The AI returned an empty response.");
      }

      // Add assistant response to chat
      setChatMessages((prev) => [...prev, { role: "assistant", content: resultMessage }]);

    } catch (err) {
      console.error("Chat error:", err);
      let errorMessage = "An error occurred while processing your request.";

      if (err.code === "api_not_configured") {
        errorMessage = API_NOT_CONFIGURED;
      } else if (err.status === 401 || err.status === 403) {
        errorMessage = "The AI provider rejected the API key. Check it in API settings.";
      } else if (err.status === 429) {
        errorMessage = "AI provider rate limit exceeded. Please wait a moment and try again.";
      } else if (err.message?.includes("Failed to fetch")) {
        errorMessage = "Could not reach the AI backend. Is `npm run server` running on port 3001?";
      } else if (err.message) {
        errorMessage = err.message;
      }

      setChatError(errorMessage);
      setChatMessages((prev) => [...prev, { role: "assistant", content: `Error: ${errorMessage}` }]);
    } finally {
      setIsChatLoading(false);
    }
  }, [chatMessages, getSkeletonContext, getFrameByFrameMetrics, applySkeletonEdits, currentFrameIndex, frames.length, directionalSemantics]);

  // Voice recognition setup
  const startVoiceInput = useCallback(() => {
    if (!("webkitSpeechRecognition" in window) && !("SpeechRecognition" in window)) {
      setChatError("Voice input is not supported in your browser. Please use Chrome or Edge.");
      return;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    const recognition = new SpeechRecognition();

    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.lang = "en-US";

    recognition.onstart = () => {
      setIsListening(true);
      setChatError(null);
    };

    recognition.onresult = (event) => {
      const transcript = Array.from(event.results)
        .map((result) => result[0].transcript)
        .join("");

      setChatInput(transcript);

      // If this is a final result, process it
      if (event.results[0].isFinal) {
        setTimeout(() => {
          if (transcript.trim()) {
            processChatMessage(transcript.trim());
            setChatInput("");
          }
        }, 500);
      }
    };

    recognition.onerror = (event) => {
      console.error("Speech recognition error:", event.error);
      setIsListening(false);

      if (event.error === "not-allowed") {
        setChatError("Microphone access denied. Please allow microphone access to use voice input.");
      } else if (event.error === "no-speech") {
        setChatError("No speech detected. Please try again.");
      } else {
        setChatError(`Voice input error: ${event.error}`);
      }
    };

    recognition.onend = () => {
      setIsListening(false);
    };

    recognitionRef.current = recognition;
    recognition.start();
  }, [processChatMessage]);

  const stopVoiceInput = useCallback(() => {
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      setIsListening(false);
    }
  }, []);

  // Auto-scroll chat to bottom
  useEffect(() => {
    if (chatContainerRef.current) {
      chatContainerRef.current.scrollTop = chatContainerRef.current.scrollHeight;
    }
  }, [chatMessages]);

  // ==================== END CHAT ASSISTANT FUNCTIONS ====================

  const Tooltip = ({ description, ranges, anchorRef }) => {
    const tooltipRef = useRef(null);
    const [position, setPosition] = useState({ top: -9999, left: -9999 });

    useEffect(() => {
      const updatePosition = () => {
        const anchor = anchorRef?.current;
        const tooltip = tooltipRef.current;
        if (!anchor || !tooltip) return;

        const anchorRect = anchor.getBoundingClientRect();
        const tooltipRect = tooltip.getBoundingClientRect();
        const gap = 8;
        const viewportPadding = 8;

        let left = anchorRect.right + gap;
        let top = anchorRect.bottom + gap;

        if (left + tooltipRect.width > window.innerWidth - viewportPadding) {
          left = anchorRect.left - tooltipRect.width - gap;
        }
        if (left < viewportPadding) {
          left = viewportPadding;
        }

        if (top + tooltipRect.height > window.innerHeight - viewportPadding) {
          top = anchorRect.top - tooltipRect.height - gap;
        }
        if (top < viewportPadding) {
          top = viewportPadding;
        }

        setPosition({ top, left });
      };

      updatePosition();
      window.addEventListener("resize", updatePosition);
      window.addEventListener("scroll", updatePosition, true);
      return () => {
        window.removeEventListener("resize", updatePosition);
        window.removeEventListener("scroll", updatePosition, true);
      };
    }, [anchorRef]);

    return (
      <div
        ref={tooltipRef}
        style={{
          position: "fixed",
          top: `${position.top}px`,
          left: `${position.left}px`,
          background: "#1a1a1a",
          border: "1px solid #ffffff",
          borderRadius: "8px",
          padding: "12px",
          minWidth: "240px",
          maxWidth: "300px",
          zIndex: 2000,
          fontSize: "14px",
          lineHeight: "1.4",
          color: "#eaeaea",
          boxShadow: "0 4px 16px rgba(0, 0, 0, 0.8)",
          pointerEvents: "none"
        }}
      >
        <p style={{ margin: "0 0 10px 0", color: "#ffffff", fontSize: "13px" }}>
          {description}
        </p>
        <table style={{
          width: "100%",
          borderCollapse: "collapse",
          fontSize: "13px",
          textAlign: "left"
        }}>
          <tbody>
            {["Elite", "Great", "Good", "Average", "Poor"].map((grade) => (
              <tr key={grade}>
                <td style={{ padding: "4px 6px", borderBottom: "1px solid #333", fontWeight: "600", color: grade === "Elite" ? "#1aff8c" : grade === "Great" ? "#7CFF9E" : grade === "Good" ? "#FFD166" : grade === "Average" ? "#FFA500" : "#FF5C5C" }}>
                  {grade}
                </td>
                <td style={{ padding: "4px 6px", borderBottom: "1px solid #333", textAlign: "left" }}>
                  {ranges[grade]}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  };

  const KeypointHoverPopup = ({ popup }) => (
    <div
      style={{
        position: "absolute",
        left: `${popup.x}px`,
        top: `${popup.y}px`,
        background: "#1a1a1a",
        border: "1px solid #ffffff",
        borderRadius: "8px",
        padding: "10px 12px",
        minWidth: "220px",
        maxWidth: "240px",
        zIndex: 20,
        color: "#eaeaea",
        fontSize: "12px",
        lineHeight: "1.4",
        boxShadow: "0 4px 16px rgba(0, 0, 0, 0.8)",
        pointerEvents: "none"
      }}
    >
      <div style={{ fontWeight: 700, color: "#ffffff", marginBottom: "8px" }}>{popup.label}</div>
      <div style={{ fontSize: "11px", color: "#bdbdbd", marginBottom: "4px" }}>Used by metrics:</div>
      {popup.metrics.length > 0 ? (
        popup.metrics.map((metric) => (
          <div key={metric} style={{ fontSize: "11px", color: "#1aff8c" }}>
            {metric}
          </div>
        ))
      ) : (
        <div style={{ fontSize: "11px", color: "#999" }}>No metrics use this keypoint.</div>
      )}
    </div>
  );

  const MetricRow = ({ label, value, grade, metricKey, isSelected, description, ranges }) => {
    const [showTooltip, setShowTooltip] = React.useState(false);
    const tooltipAnchorRef = useRef(null);
    const borderColor = gradeBaseColor(grade);
    const bgColor = gradeBgColor(grade);

    return (
      <div
        onClick={() => metricKey && handleMetricClick(metricKey)}
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          padding: "10px 12px",
          marginBottom: "15px",
          borderRadius: "8px",
          background: isSelected ? `${borderColor}44` : bgColor,
          border: `2px solid ${isSelected ? borderColor : borderColor}`,
          color: "#eaeaea",
          fontSize: "14px",
          cursor: metricKey ? "pointer" : "default",
          transition: "all 0.2s ease",
          position: "relative"
        }}
      >
        <span style={{ fontWeight: 500, display: "flex", alignItems: "center", gap: "6px" }}>
          {label}
          {description && (
            <div style={{ position: "relative" }} ref={tooltipAnchorRef}>
              <span
                onMouseEnter={() => setShowTooltip(true)}
                onMouseLeave={() => setShowTooltip(false)}
                style={{
                  display: "inline-flex",
                  alignItems: "center",
                  justifyContent: "center",
                  width: "16px",
                  height: "16px",
                  borderRadius: "50%",
                  border: "1px solid #ffffff",
                  color: "#ffffff",
                  fontSize: "12px",
                  fontWeight: "bold",
                  cursor: "help",
                  marginLeft: "4px"
                }}
              >
                ?
              </span>
              {showTooltip && <Tooltip description={description} ranges={ranges} anchorRef={tooltipAnchorRef} />}
            </div>
          )}
        </span>

        <span
          style={{
            fontWeight: 600,
            color: borderColor
          }}
        >
          {value} · {grade}
        </span>
      </div>
    );
  };

  // Fills its parent and draws at the parent's real pixel size, so axis labels
  // and markers keep their native size instead of being scaled down with the
  // card. `width`/`height` are only the fallback before the first measurement.
  const TrendMini = ({
    data,
    baselineData = null,
    width: fallbackWidth = 300,
    height: fallbackHeight = 160,
    onSelectFrame,
    currentIndex,
    classifyKey,
    markerIndex,
    contactIndex,
    customPhases = null
  }) => {
    const [hoverIndex, setHoverIndex] = React.useState(null);
    const chartBoxRef = useRef(null);
    // Cards are re-created on every render, so remember each chart's last size
    // to avoid a measure-then-redraw pass on every frame change.
    const sizeKey = classifyKey || null;
    const [measuredSize, setMeasuredSize] = React.useState(
      () => (sizeKey && trendChartSizeCacheRef.current.get(sizeKey)) || null
    );
    React.useLayoutEffect(() => {
      const box = chartBoxRef.current;
      if (!box) return undefined;
      const measure = () => {
        const nextWidth = Math.round(box.clientWidth);
        const nextHeight = Math.round(box.clientHeight);
        if (nextWidth < 20 || nextHeight < 20) return;
        const next = { width: nextWidth, height: nextHeight };
        if (sizeKey) trendChartSizeCacheRef.current.set(sizeKey, next);
        setMeasuredSize((prev) => (
          prev && prev.width === nextWidth && prev.height === nextHeight ? prev : next
        ));
      };
      measure();
      if (typeof ResizeObserver === "undefined") return undefined;
      const observer = new ResizeObserver(measure);
      observer.observe(box);
      return () => observer.disconnect();
    }, [sizeKey]);
    const width = measuredSize?.width || fallbackWidth;
    const height = measuredSize?.height || fallbackHeight;
    const chartBoxStyle = { position: "relative", flex: "1 1 auto", width: "100%", minHeight: "64px", minWidth: 0 };

    if (!data || data.length === 0) {
      return (
        <div ref={chartBoxRef} style={chartBoxStyle}>
          <div style={{ position: "absolute", inset: 0, background: "#0b0b0b", borderRadius: "6px" }} />
        </div>
      );
    }

    const toFiniteOrNull = (value) => (Number.isFinite(value) ? value : null);
    const safe = data.map(toFiniteOrNull);
    const safeBaseline = baselineData && baselineData.length > 0
      ? baselineData.map(toFiniteOrNull)
      : null;
    const combinedFinite = (safeBaseline ? [...safe, ...safeBaseline] : safe)
      .filter((v) => Number.isFinite(v));
    const combined = combinedFinite.length > 0 ? combinedFinite : [0, 1];

    const metricRanges = classifyKey ? getMetricClassificationRanges(classifyKey) : null;
    const flattenedRanges = metricRanges
      ? ["elite", "great", "good", "average"]
        .flatMap((gradeKey) => toIntervals(metricRanges[gradeKey]))
      : [];

    const rangeMins = flattenedRanges.map(([min]) => min);
    const rangeMaxes = flattenedRanges.map(([, max]) => max);
    const dataMin = Math.min(...combined);
    const dataMax = Math.max(...combined);

    let min = Math.min(dataMin, ...(rangeMins.length > 0 ? rangeMins : [dataMin]));
    let max = Math.max(dataMax, ...(rangeMaxes.length > 0 ? rangeMaxes : [dataMax]));
    if (min === max) {
      min -= 1;
      max += 1;
    }
    const pad = (max - min) * 0.06;
    min -= pad;
    max += pad;
    const range = max - min || 1;

    const margins = { top: 12, right: 10, bottom: 22, left: 46 };
    const plotWidth = Math.max(1, width - margins.left - margins.right);
    const plotHeight = Math.max(1, height - margins.top - margins.bottom);

    const toX = (i, len) => margins.left + (i / Math.max(1, len - 1)) * plotWidth;
    const toY = (v) => margins.top + (1 - (v - min) / range) * plotHeight;

    const sharedLen = Math.max(safe.length, 1);
    const points = safe.map((v, i) => (
      v === null ? null : { x: toX(i, sharedLen), y: toY(v) }
    ));
    const baselineValues = safeBaseline ? safeBaseline.slice(0, sharedLen) : null;
    const baselinePoints = safeBaseline
      ? baselineValues.map((v, i) => {
        return v === null ? null : { x: toX(i, sharedLen), y: toY(v) };
      })
      : [];

    const nearestDefinedPointIndex = (seriesPoints, targetIndex) => {
      if (!seriesPoints || seriesPoints.length === 0) return null;
      const clamped = Math.max(0, Math.min(targetIndex, seriesPoints.length - 1));
      if (seriesPoints[clamped]) return clamped;
      for (let delta = 1; delta < seriesPoints.length; delta++) {
        const left = clamped - delta;
        const right = clamped + delta;
        if (left >= 0 && seriesPoints[left]) return left;
        if (right < seriesPoints.length && seriesPoints[right]) return right;
      }
      return null;
    };

    const grades = classifyKey ? safe.map((v) => classifyMetric(classifyKey, v)) : [];
    const gradeColors = classifyKey ? grades.map((g) => gradeBaseColor(g)) : [];
    const gradeBands = metricRanges
      ? [
        { label: "Elite", key: "elite" },
        { label: "Great", key: "great" },
        { label: "Good", key: "good" },
        { label: "Average", key: "average" }
      ].flatMap(({ label, key }) =>
        toIntervals(metricRanges[key]).map(([bandMin, bandMax], idx) => ({
          id: `${label}-${idx}`,
          label,
          min: bandMin,
          max: bandMax,
          color: `${gradeBaseColor(label)}1f`
        }))
      )
      : [];
    const mergedNonPoorIntervals = (() => {
      if (flattenedRanges.length === 0) return [];
      const clipped = flattenedRanges
        .map(([bandMin, bandMax]) => [Math.max(min, bandMin), Math.min(max, bandMax)])
        .filter(([bandMin, bandMax]) => bandMax > bandMin)
        .sort((a, b) => a[0] - b[0]);

      if (clipped.length === 0) return [];

      const merged = [clipped[0]];
      for (let i = 1; i < clipped.length; i++) {
        const [start, end] = clipped[i];
        const last = merged[merged.length - 1];
        if (start <= last[1]) {
          last[1] = Math.max(last[1], end);
        } else {
          merged.push([start, end]);
        }
      }
      return merged;
    })();
    const poorBands = (() => {
      if (!metricRanges) return [];
      if (mergedNonPoorIntervals.length === 0) {
        return [{ id: "poor-all", min, max }];
      }

      const bands = [];
      let cursor = min;
      mergedNonPoorIntervals.forEach(([start, end], idx) => {
        if (start > cursor) {
          bands.push({ id: `poor-${idx}-pre`, min: cursor, max: start });
        }
        cursor = Math.max(cursor, end);
      });
      if (cursor < max) {
        bands.push({ id: "poor-tail", min: cursor, max });
      }
      return bands;
    })();

    const yTickCount = plotHeight < 70 ? 2 : plotHeight < 120 ? 3 : 5;
    const yTicks = Array.from({ length: yTickCount }, (_, i) => min + (i * range) / (yTickCount - 1));

    const idxRequested = Math.min(currentIndex, Math.max(0, safe.length - 1));
    const idx = nearestDefinedPointIndex(points, idxRequested);
    const currentPoint = idx !== null ? points[idx] : null;
    const currentX = currentPoint ? currentPoint.x : null;
    const currentY = currentPoint ? currentPoint.y : null;
    const currentColor = "#ffffff";

    const activeRequestedIndex = hoverIndex !== null ? hoverIndex : idxRequested;
    const activeIndex = nearestDefinedPointIndex(points, activeRequestedIndex);
    const activePoint = activeIndex !== null ? points[activeIndex] : null;
    const activeX = activePoint ? activePoint.x : null;
    const activeY = activePoint ? activePoint.y : null;
    const activeColor = "#ffffff";

    const markerRawIdx = markerIndex !== null && markerIndex !== undefined
      ? Math.min(Math.max(0, markerIndex), safe.length - 1)
      : null;
    const markerIdx = markerRawIdx !== null ? nearestDefinedPointIndex(points, markerRawIdx) : null;
    const markerPoint = markerIdx !== null ? points[markerIdx] : null;
    const markerX = markerPoint ? markerPoint.x : null;
    const markerY = markerPoint ? markerPoint.y : null;
    const contactRawIdx = contactIndex !== null && contactIndex !== undefined
      ? Math.min(Math.max(0, contactIndex), safe.length - 1)
      : null;
    const contactIdx = contactRawIdx !== null ? nearestDefinedPointIndex(points, contactRawIdx) : null;
    const contactPoint = contactIdx !== null ? points[contactIdx] : null;
    const contactX = contactPoint ? contactPoint.x : null;
    const contactY = contactPoint ? contactPoint.y : null;

    return (
      <div ref={chartBoxRef} style={chartBoxStyle}>
      <svg
        width={width}
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="xMidYMid meet"
        style={{ position: "absolute", inset: 0, display: "block", background: "#0b0b0b", borderRadius: "6px", cursor: "pointer" }}
        onClick={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const xInViewBox = ((e.clientX - rect.left) / rect.width) * width;
          const x = Math.max(margins.left, Math.min(xInViewBox, margins.left + plotWidth));
          const frameIndex = Math.round(((x - margins.left) / plotWidth) * (safe.length - 1));
          onSelectFrame(Math.min(frameIndex, safe.length - 1));
        }}
        onMouseMove={(e) => {
          const rect = e.currentTarget.getBoundingClientRect();
          const xInViewBox = ((e.clientX - rect.left) / rect.width) * width;
          const x = Math.max(margins.left, Math.min(xInViewBox, margins.left + plotWidth));
          const frameIndex = Math.round(((x - margins.left) / plotWidth) * (safe.length - 1));
          setHoverIndex(Math.min(frameIndex, safe.length - 1));
        }}
        onMouseLeave={() => setHoverIndex(null)}
      >
        <rect
          x={margins.left}
          y={margins.top}
          width={plotWidth}
          height={plotHeight}
          fill="#0b0b0b"
          stroke="#2c2c2c"
          strokeWidth="1"
        />
        {poorBands.map((band) => {
          const bandTop = toY(Math.max(band.min, band.max));
          const bandBottom = toY(Math.min(band.min, band.max));
          return (
            <rect
              key={band.id}
              x={margins.left}
              y={bandTop}
              width={plotWidth}
              height={Math.max(1, bandBottom - bandTop)}
              fill="rgba(255, 92, 92, 0.20)"
            />
          );
        })}
        {gradeBands.map((band) => {
          const bandTop = toY(Math.max(band.min, band.max));
          const bandBottom = toY(Math.min(band.min, band.max));
          return (
            <rect
              key={band.id}
              x={margins.left}
              y={bandTop}
              width={plotWidth}
              height={Math.max(1, bandBottom - bandTop)}
              fill={band.color}
            />
          );
        })}
        {yTicks.map((tick, i) => {
          const y = toY(tick);
          return (
            <g key={`tick-${i}`}>
              <line
                x1={margins.left}
                y1={y}
                x2={margins.left + plotWidth}
                y2={y}
                stroke="#2c2c2c"
                strokeDasharray="2 4"
                strokeWidth="1"
              />
              <text
                x={margins.left - 6}
                y={y + 3}
                textAnchor="end"
                fontSize="11"
                fill="#9ca3af"
                fontFamily="monospace"
              >
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}
        {baselinePoints.length > 1 && baselinePoints.slice(0, -1).map((p, i) => {
          const next = baselinePoints[i + 1];
          if (!p || !next) return null;
          return (
            <line
              key={`baseline-seg-${i}`}
              x1={p.x}
              y1={p.y}
              x2={next.x}
              y2={next.y}
              stroke="#e5e7eb"
              strokeOpacity="0.95"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeDasharray="6 4"
            />
          );
        })}
        {points.length > 1 && points.slice(0, -1).map((p, i) => {
          const next = points[i + 1];
          if (!p || !next) return null;
          const stroke = classifyKey ? gradeColors[i] : "#1aff8c";
          const isBeforeBacklift = markerIdx !== null && i < markerIdx;
          const isBackliftToContact =
            markerIdx !== null && contactIdx !== null && i >= markerIdx && i < contactIdx;
          const isPostContact = contactIdx !== null && i >= contactIdx;

          // Handle custom phases if provided
          let highlightSegment = false;
          let hasCustomPhasePriority = false;

          if (customPhases && customPhases.length > 0 && customPhases.length < 3) {
            // Custom metric with 1 or 2 phases selected - highlight those phases
            hasCustomPhasePriority = true;
            const inPreBacklift = customPhases.includes("preBacklift") && isBeforeBacklift;
            const inBackliftToContact = customPhases.includes("backliftToContact") && isBackliftToContact;
            const inPostContact = customPhases.includes("postContact") && isPostContact;
            highlightSegment = inPreBacklift || inBackliftToContact || inPostContact;
          } else if (!customPhases) {
            // Default behavior for built-in metrics
            const isTrunkPhaseMetric = classifyKey === "trunkInclination";
            const isBackliftToContactMetric = [
              "shoulderRotation",
              "hipRotation",
              "frontKneeAngle"
            ].includes(classifyKey);
            highlightSegment =
              (isTrunkPhaseMetric && isBeforeBacklift) ||
              (isBackliftToContactMetric && isBackliftToContact);
            hasCustomPhasePriority = isTrunkPhaseMetric || isBackliftToContactMetric;
          }

          const hasPhasePriority = hasCustomPhasePriority;
          const segmentStroke = hasPhasePriority && !highlightSegment
            ? darkenHexColor(stroke, 0.42)
            : stroke;

          return (
            <line
              key={`seg-${i}`}
              x1={p.x}
              y1={p.y}
              x2={next.x}
              y2={next.y}
              stroke={segmentStroke}
              strokeOpacity={highlightSegment ? 1 : hasPhasePriority ? 0.82 : 1}
              strokeWidth={highlightSegment ? 4.5 : 2.5}
              strokeLinecap="round"
            />
          );
        })}
        <line
          x1={margins.left}
          y1={margins.top + plotHeight}
          x2={margins.left + plotWidth}
          y2={margins.top + plotHeight}
          stroke="#4b5563"
          strokeWidth="1"
        />
        <line
          x1={margins.left}
          y1={margins.top}
          x2={margins.left}
          y2={margins.top + plotHeight}
          stroke="#4b5563"
          strokeWidth="1"
        />
        {markerX !== null && markerY !== null && (
          <circle cx={markerX} cy={markerY} r="6" fill="#a855f7" stroke="#ffffff" strokeWidth="1.1" />
        )}
        {contactX !== null && contactY !== null && (
          <circle cx={contactX} cy={contactY} r="6" fill="#ec4899" stroke="#ffffff" strokeWidth="1.1" />
        )}
        {currentX !== null && currentY !== null && (
          <circle cx={currentX} cy={currentY} r="4.2" fill={currentColor} />
        )}
        {hoverIndex !== null && activeX !== null && activeY !== null && (
          <>
            <line
              x1={activeX}
              y1={margins.top}
              x2={activeX}
              y2={margins.top + plotHeight}
              stroke="#666"
              strokeDasharray="4 4"
              strokeWidth="1"
            />
            <circle cx={activeX} cy={activeY} r="4.5" fill={activeColor} />
            <g transform={`translate(${Math.min(activeX + 8, width - 100)},${Math.max(activeY - 28, 6)})`}>
              <rect width="90" height="22" rx="4" fill="rgba(0,0,0,0.8)" />
              <text x="6" y="14" fontSize="12" fill={classifyKey ? activeColor : "#1aff8c"} fontFamily="monospace">
                {`F${(activeIndex ?? hoverIndex) + 1} • ${Number.isFinite(safe[activeIndex]) ? safe[activeIndex].toFixed(2) : "N/A"}`}
              </text>
            </g>
          </>
        )}
      </svg>
      </div>
    );
  };

  const getMetricGridStyle = (itemCount) => {
    const columns = 3;
    const safeCount = Math.max(1, Number(itemCount) || 1);
    const rowCount = Math.max(1, Math.ceil(safeCount / columns));
    return {
      display: "grid",
      gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
      gridTemplateRows: `repeat(${rowCount}, minmax(180px, 1fr))`,
      alignItems: "stretch",
      alignContent: "stretch",
      gap: "8px",
      overflowY: "auto",
      overflowX: "hidden",
      paddingRight: "4px",
      scrollbarWidth: "thin",
      scrollbarColor: "#1aff8c44 #1a1a1a",
      flex: 1
    };
  };

  const backliftFrameIndex = (() => {
    if (!allFramesUpperMetrics || allFramesUpperMetrics.length === 0) return null;
    const frameCount = allFramesUpperMetrics.length;
    // Temporary override: keep backlift frame fixed at approximately one-third of the clip.
    return Math.max(0, Math.min(frameCount - 1, Math.floor((frameCount - 1) * (1 / 3))));

    /*
    Previous dynamic backlift-frame logic (commented out for now).
    Series helpers it used live in ./analysis/seriesStats.
    const series = allFramesUpperMetrics.map((m) => (m ? m.trunkInclination : null));
    return findAbsoluteMinimumIndex(series);
    */
  })();
  const contactFrameIndex = useMemo(() => {
    if (!allFramesUpperMetrics || allFramesUpperMetrics.length === 0) return null;
    const frameCount = allFramesUpperMetrics.length;
    // Temporary override: keep contact frame fixed at approximately two-thirds of the clip.
    return Math.max(0, Math.min(frameCount - 1, Math.floor((frameCount - 1) * (2 / 3))));

    /*
    Previous dynamic contact-frame logic (commented out for now).
    Series helpers it used live in ./analysis/seriesStats.

    // Legacy fallback: elbow extension peak.
    const elbowSeries = allFramesUpperMetrics.map((m) => (m ? m.frontElbowAngle : null));
    const fallbackIndex = findMaximumIndex(elbowSeries);
    if (frameCount < 3) return fallbackIndex;

    const shoulderSeries = allFramesUpperMetrics.map((m) => (m ? m.shoulderRotation : null));
    const hipSeries = allFramesUpperMetrics.map((m) => (m ? m.hipRotation : null));
    const wristIdx = majorKeypoints.L_Wrist;
    const editedFrames = skeletonFramesRef.current;
    const wristSpeedSeries = Array.from({ length: frameCount }, (_, i) => {
      if (i === 0) return 0;
      const prevJoints = getFrameJointsForMetrics(i - 1, editedFrames);
      const currJoints = getFrameJointsForMetrics(i, editedFrames);
      const prevWrist = prevJoints?.[wristIdx];
      const currWrist = currJoints?.[wristIdx];
      if (!prevWrist || !currWrist) return 0;
      const dx = currWrist[0] - prevWrist[0];
      const dy = currWrist[1] - prevWrist[1];
      const dz = currWrist[2] - prevWrist[2];
      return Math.sqrt(dx * dx + dy * dy + dz * dz);
    });

    const elbowNorm = normalizeSeriesRobust(elbowSeries);
    const wristNorm = normalizeSeriesRobust(wristSpeedSeries);
    const shoulderVelNorm = normalizeSeriesRobust(buildAbsDeltaSeries(shoulderSeries));
    const hipVelNorm = normalizeSeriesRobust(buildAbsDeltaSeries(hipSeries));

    const start = Math.max(1, Math.min(
      Number.isInteger(backliftFrameIndex) ? backliftFrameIndex : 1,
      frameCount - 2
    ));
    const end = frameCount - 2;
    if (end < start) return fallbackIndex;

    const peakReference = fallbackIndex;
    const windowSpan = Math.max(3, end - start + 1);

    const candidates = [];
    for (let i = start; i <= end; i += 1) {
      if (!Number.isFinite(elbowSeries[i])) continue;
      const prev = elbowSeries[i - 1];
      const next = elbowSeries[i + 1];
      const isLocalPeak = Number.isFinite(prev) && Number.isFinite(next) && elbowSeries[i] >= prev && elbowSeries[i] >= next;
      const peakProximity = peakReference === null
        ? 0.5
        : 1 - Math.min(1, Math.abs(i - peakReference) / windowSpan);

      const score =
        0.46 * elbowNorm[i] +
        0.30 * wristNorm[i] +
        0.13 * shoulderVelNorm[i] +
        0.09 * hipVelNorm[i] +
        0.02 * peakProximity +
        (isLocalPeak ? 0.06 : 0);

      candidates.push({ idx: i, score, isLocalPeak, peakProximity });
    }

    if (candidates.length === 0) return fallbackIndex;
    const rankedPool = candidates.some((c) => c.isLocalPeak)
      ? candidates.filter((c) => c.isLocalPeak)
      : candidates;
    rankedPool.sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      return b.peakProximity - a.peakProximity;
    });
    return rankedPool[0]?.idx ?? fallbackIndex;
    */
  }, [allFramesUpperMetrics]);

  const buildSuggestionCacheKey = (suggestion) => {
    if (!suggestion || !suggestion.metricKey) return null;
    const safeFrame = Number.isInteger(suggestion.frameIndex) ? suggestion.frameIndex : currentFrameIndex;
    const safeTarget = Number.isFinite(suggestion.targetValue) ? suggestion.targetValue.toFixed(3) : "na";
    const safeValue = Number.isFinite(suggestion.value) ? suggestion.value.toFixed(3) : "na";
    return `${suggestion.metricKey}|${safeFrame}|${safeTarget}|${safeValue}|${suggestion.grade || "na"}`;
  };

  const getImportantPhaseIndices = (metricKey, length) => {
    const phase = IMPORTANT_PHASE_METRICS[metricKey];
    if (!phase || length <= 0) {
      return Array.from({ length }, (_, i) => i);
    }

    if (phase === "preBacklift") {
      const end = backliftFrameIndex !== null ? Math.min(backliftFrameIndex, length - 1) : length - 1;
      return Array.from({ length: Math.max(0, end + 1) }, (_, i) => i);
    }

    if (phase === "backliftToContact") {
      if (backliftFrameIndex === null || contactFrameIndex === null) {
        return Array.from({ length }, (_, i) => i);
      }
      const start = Math.max(0, Math.min(backliftFrameIndex, length - 1));
      const end = Math.max(start, Math.min(contactFrameIndex, length - 1));
      return Array.from({ length: end - start + 1 }, (_, i) => start + i);
    }

    return Array.from({ length }, (_, i) => i);
  };

  const getCustomPhaseIndices = (metric, length) => {
    if (!metric || length <= 0) return [];

    const phases = Array.isArray(metric.phases) ? metric.phases : [];
    if (phases.length === 0 || phases.length >= 3) {
      return [Math.max(0, Math.min(currentFrameIndex, length - 1))];
    }

    const indices = new Set();
    const addRange = (start, end) => {
      const safeStart = Math.max(0, Math.min(start, length - 1));
      const safeEnd = Math.max(safeStart, Math.min(end, length - 1));
      for (let i = safeStart; i <= safeEnd; i += 1) {
        indices.add(i);
      }
    };

    if (phases.includes("preBacklift")) {
      const end = backliftFrameIndex !== null ? Math.min(backliftFrameIndex, length - 1) : length - 1;
      addRange(0, end);
    }

    if (phases.includes("backliftToContact")) {
      const start = backliftFrameIndex !== null ? Math.min(backliftFrameIndex, length - 1) : 0;
      const end = contactFrameIndex !== null ? Math.min(contactFrameIndex, length - 1) : length - 1;
      addRange(start, end);
    }

    if (phases.includes("postContact")) {
      const start = contactFrameIndex !== null ? Math.min(contactFrameIndex, length - 1) : 0;
      addRange(start, length - 1);
    }

    if (indices.size === 0) {
      return [Math.max(0, Math.min(currentFrameIndex, length - 1))];
    }

    return Array.from(indices).sort((a, b) => a - b);
  };

  const buildMetricSuggestion = (metricKey, series, currentValue, currentGrade) => {
    if (!metricKey || !Array.isArray(series) || series.length === 0) return null;
    const phaseKey = IMPORTANT_PHASE_METRICS[metricKey];
    const phaseIndices = phaseKey
      ? getImportantPhaseIndices(metricKey, series.length)
      : [Math.max(0, Math.min(currentFrameIndex, series.length - 1))];
    const candidates = phaseIndices
      .map((idx) => ({ idx, value: series[idx] }))
      .filter(({ value }) => Number.isFinite(value))
      .map(({ idx, value }) => ({ idx, value, grade: classifyMetric(metricKey, value) }));

    if (candidates.length === 0) return null;

    const selected = candidates.reduce((worst, cur) => {
      if (!worst) return cur;
      if (GRADE_RANK[cur.grade] < GRADE_RANK[worst.grade]) return cur;
      return worst;
    }, null);

    const grade = selected?.grade || currentGrade;
    const value = selected?.value ?? currentValue;
    const frameIndex = selected?.idx ?? currentFrameIndex;

    if (grade !== "Average" && grade !== "Poor") return null;

    const ranges = getMetricClassificationRanges(metricKey);
    const eliteRange = ranges?.elite;
    const eliteInterval = eliteRange ? toIntervals(eliteRange)[0] : null;
    if (!eliteInterval) return null;

    const [targetMin, targetMax] = eliteInterval;
    const targetValue = value < targetMin ? targetMin : value > targetMax ? targetMax : (targetMin + targetMax) / 2;
    const phaseLabel = phaseKey === "preBacklift"
      ? "Pre-backlift phase"
      : phaseKey === "backliftToContact"
        ? "Backlift to contact phase"
        : "Current frame";
    const unit = METRIC_UNITS[metricKey] === "deg" ? "deg" : "m";
    const metricName = METRIC_LABELS[metricKey] || metricKey;


    return {
      metricKey,
      metricJoints: getMetricJointIndices(metricKey),
      metricName,
      unit,
      region: METRIC_REGION_MAP[metricKey] || "arm",
      grade,
      value,
      frameIndex,
      targetValue,
      phaseLabel,
      text: "",
      buttonLabel: `Apply Change`
    };
  };

  const buildCustomMetricSuggestion = (metric, series, currentValue, currentGrade, target = "upper") => {
    if (!metric?.key || !Array.isArray(series) || series.length === 0) return null;

    const phaseIndices = getCustomPhaseIndices(metric, series.length);
    const candidates = phaseIndices
      .map((idx) => ({ idx, value: series[idx] }))
      .filter(({ value }) => Number.isFinite(value))
      .map(({ idx, value }) => ({ idx, value, grade: classifyMetric(metric.key, value) }));

    if (candidates.length === 0) return null;

    const selected = candidates.reduce((worst, cur) => {
      if (!worst) return cur;
      if ((GRADE_RANK[cur.grade] ?? -1) < (GRADE_RANK[worst.grade] ?? -1)) return cur;
      return worst;
    }, null);

    const grade = selected?.grade || currentGrade;
    const value = selected?.value ?? currentValue;
    const frameIndex = selected?.idx ?? currentFrameIndex;
    if (grade !== "Average" && grade !== "Poor") return null;

    const ranges = getMetricClassificationRanges(metric.key);
    const eliteRange = ranges?.elite;
    const eliteInterval = eliteRange ? toIntervals(eliteRange)[0] : null;
    if (!eliteInterval) return null;

    const [targetMin, targetMax] = eliteInterval;
    const targetValue = value < targetMin ? targetMin : value > targetMax ? targetMax : (targetMin + targetMax) / 2;
    const selectedPhaseLabels = (Array.isArray(metric.phases) ? metric.phases : [])
      .map((phase) => (
        phase === "preBacklift"
          ? "Pre-backlift"
          : phase === "backliftToContact"
            ? "Backlift to contact"
            : phase === "postContact"
              ? "Post-contact"
              : ""
      ))
      .filter(Boolean);
    const phaseLabel = selectedPhaseLabels.length > 0 && selectedPhaseLabels.length < 3
      ? `${selectedPhaseLabels.join(", ")} phase`
      : "Current frame";
    const unit = metric.type === "angle" ? "deg" : "m";
    const metricName = metric.label || metric.key;


    return {
      metricKey: metric.key,
      metricJoints: Array.isArray(metric.selectedPoints) ? metric.selectedPoints : [],
      metricName,
      unit,
      region: target === "lower" ? "leg" : "arm",
      grade,
      value,
      frameIndex,
      targetValue,
      phaseLabel,
      text: "",
      buttonLabel: `Apply on F${frameIndex + 1}`
    };
  };

  // Resolves to { text } from the AI, or { error } — never locally written copy.
  const generateNaturalSuggestionText = useCallback(async (suggestion) => {
    // Back off after a rate limit so every metric card does not keep retrying.
    if (isSuggestionAgentBlocked()) {
      return { error: "AI provider rate limit exceeded. Re-save API settings to retry." };
    }

    const systemPrompt = buildSuggestionAgentSystemPrompt(directionalSemantics);
    const humanPrompt = buildSuggestionAgentHumanPrompt(suggestion);

    try {
      const content = await callAiAgent("suggestion", { systemPrompt, humanPrompt });
      if (!hasProblemAndFix(content)) {
        console.warn("Suggestion agent reply missing a fix:", content);
        return { error: "The AI reply was incomplete (no problem and fix)." };
      }
      return { text: ensureTwoParagraphSuggestion(content) };
    } catch (err) {
      if (err.status === 429) {
        blockSuggestionAgentFor(60_000);
      }
      console.error("Suggestion agent error:", err);
      return { error: err.message?.includes("Failed to fetch") ? "Could not reach the AI backend." : err.message };
    }
  }, [directionalSemantics]);

  const withNaturalSuggestionText = (suggestion) => {
    if (!suggestion) return null;
    const key = buildSuggestionCacheKey(suggestion);
    if (!key) return suggestion;
    const generated = metricSuggestionTextMap[key];
    return {
      ...suggestion,
      text: generated?.text || "",
      error: generated?.error || null,
      isLoading: !!metricSuggestionLoadingMap[key]
    };
  };

  useEffect(() => {
    const pending = [];
    const inFlightSuggestions = metricSuggestionInFlightRef.current;

    const collectSuggestion = (suggestion) => {
      if (!suggestion) return;
      const key = buildSuggestionCacheKey(suggestion);
      if (!key) return;
      if (metricSuggestionTextMap[key]) return;
      if (inFlightSuggestions.has(key)) return;
      inFlightSuggestions.add(key);
      pending.push({ key, suggestion });
    };

    if (upperBodyMetrics) {
      UPPER_BODY_CONFIG.forEach((param) => {
        const value = upperBodyMetrics[param.key];
        if (!Number.isFinite(value)) return;
        const grade = classifyMetric(param.classifyKey, value);
        const series = allFramesUpperMetrics.map((m) => m?.[param.key]);
        collectSuggestion(buildMetricSuggestion(param.key, series, value, grade));
      });
    }

    if (lowerBodyMetrics) {
      LOWER_BODY_CONFIG.forEach((param) => {
        const value = lowerBodyMetrics[param.key];
        if (!Number.isFinite(value)) return;
        const grade = classifyMetric(param.classifyKey, value);
        const series = allFramesLowerMetrics.map((m) => m?.[param.key]);
        collectSuggestion(buildMetricSuggestion(param.key, series, value, grade));
      });
    }

    const currentCustomJoints = skeletonFramesRef.current?.[currentFrameIndex]
      || (jointsData?.[currentFrameIndex] ? extractFrameJoints(jointsData[currentFrameIndex]) : null);

    if (currentCustomJoints) {
      customUpperMetrics.forEach((metric) => {
        const value = computeCustomMetricValue(metric, currentCustomJoints);
        if (!Number.isFinite(value)) return;
        const grade = classifyMetric(metric.key, value);
        const series = (skeletonFramesRef.current || []).map((frame) => computeCustomMetricValue(metric, frame));
        collectSuggestion(buildCustomMetricSuggestion(metric, series, value, grade, "upper"));
      });

      customLowerMetrics.forEach((metric) => {
        const value = computeCustomMetricValue(metric, currentCustomJoints);
        if (!Number.isFinite(value)) return;
        const grade = classifyMetric(metric.key, value);
        const series = (skeletonFramesRef.current || []).map((frame) => computeCustomMetricValue(metric, frame));
        collectSuggestion(buildCustomMetricSuggestion(metric, series, value, grade, "lower"));
      });
    }

    if (pending.length === 0) return;

    pending.forEach(({ key }) => {
      setMetricSuggestionLoadingMap((prev) => ({ ...prev, [key]: true }));
    });

    let cancelled = false;
    const generatePendingSuggestions = async () => {
      for (let index = 0; index < pending.length && !cancelled; index += 1) {
        const { key, suggestion } = pending[index];
        try {
          const result = await generateNaturalSuggestionText(suggestion);
          if (!cancelled) {
            setMetricSuggestionTextMap((prev) => ({ ...prev, [key]: result }));
          }
        } finally {
          inFlightSuggestions.delete(key);
          if (!cancelled) {
            setMetricSuggestionLoadingMap((prev) => ({ ...prev, [key]: false }));
          }
        }
      }
    };

    generatePendingSuggestions();
    return () => {
      cancelled = true;
      pending.forEach(({ key }) => inFlightSuggestions.delete(key));
    };
  }, [
    upperBodyMetrics,
    lowerBodyMetrics,
    allFramesUpperMetrics,
    allFramesLowerMetrics,
    customUpperMetrics,
    customLowerMetrics,
    jointsData,
    currentFrameIndex,
    backliftFrameIndex,
    contactFrameIndex,
    metricSuggestionTextMap,
    generateNaturalSuggestionText
  ]);

  const showToast = (message) => {
    setToastMessage(message);
    if (toastTimeoutRef.current) clearTimeout(toastTimeoutRef.current);
    toastTimeoutRef.current = setTimeout(() => setToastMessage(null), 3000);
  };

  const applySuggestionToSkeleton = (suggestion) => {
    if (!suggestion || !suggestion.metricKey) return;
    if (!suggestion.text) {
      showToast(suggestion.error ? `No AI change to apply: ${suggestion.error}` : "No AI change to apply.");
      return;
    }
    if (!skeletonFramesRef.current || skeletonFramesRef.current.length === 0) return;

    // Save to undo history before applying suggestion
    saveToUndoHistory();

    const primaryFrameIdx = Math.max(0, Math.min(suggestion.frameIndex ?? currentFrameIndex, skeletonFramesRef.current.length - 1));
    const targetFrameIndices = skeletonFramesRef.current
      .map((frame, idx) => (frame ? idx : null))
      .filter((idx) => idx !== null);

    const customMetric = getCustomMetricByKey(suggestion.metricKey);
    const isCustomMetric = Boolean(customMetric);
    const metricJoints = Array.isArray(suggestion.metricJoints) && suggestion.metricJoints.length > 0
      ? suggestion.metricJoints
      : getMetricJointIndices(suggestion.metricKey);
    if (metricJoints.length === 0 || targetFrameIndices.length === 0) return;

    const bonePairs = buildMajorBoneIndices();
    const targetValue = suggestion.targetValue;
    const epsilon = 0.0015;
    const learningRate = 0.08;
    const maxStep = 0.02;
    const sortedFrameIndices = [...new Set(targetFrameIndices)].sort((a, b) => a - b);
    let prevSolved = null;
    let prevSolvedIdx = null;
    const evaluateMetricValue = (frameJoints, prevFrameJoints) => (
      isCustomMetric
        ? computeCustomMetricValue(customMetric, frameJoints)
        : getMetricValueFromJoints(suggestion.metricKey, frameJoints, prevFrameJoints)
    );

    sortedFrameIndices.forEach((frameIdx) => {
      let baseFrame = skeletonFramesRef.current[frameIdx];
      if (!baseFrame) {
        const raw = extractFrameJoints(jointsData?.[frameIdx]);
        baseFrame = centerJointsOnPelvis(raw);
        if (!baseFrame) return;
      }

      const joints = baseFrame.map((j) => [...j]);
      if (prevSolved && prevSolvedIdx !== null && frameIdx === prevSolvedIdx + 1) {
        blendFrameTowardPrevious(joints, prevSolved, new Set(metricJoints), 0.2);
      }

      let prevJoints = null;
      if (frameIdx > 0) {
        if (prevSolved && prevSolvedIdx === frameIdx - 1) {
          prevJoints = prevSolved;
        } else {
          prevJoints = skeletonFramesRef.current[frameIdx - 1]
            || centerJointsOnPelvis(extractFrameJoints(jointsData?.[frameIdx - 1]));
        }
      }
      const tolerance = isCustomMetric
        ? (customMetric.type === "angle" ? 0.6 : 0.015)
        : (METRIC_UNITS[suggestion.metricKey] === "deg" ? 0.6 : 0.015);

      for (let iter = 0; iter < 32; iter++) {
        const currentValue = evaluateMetricValue(joints, prevJoints);
        if (!Number.isFinite(currentValue)) break;
        const error = targetValue - currentValue;
        if (Math.abs(error) < tolerance) break;

        metricJoints.forEach((jointIdx) => {
          if (!joints[jointIdx]) return;
          for (let axis = 0; axis < 3; axis++) {
            const original = joints[jointIdx][axis];

            joints[jointIdx][axis] = original + epsilon;
            const plus = evaluateMetricValue(joints, prevJoints);

            joints[jointIdx][axis] = original - epsilon;
            const minus = evaluateMetricValue(joints, prevJoints);

            joints[jointIdx][axis] = original;
            if (!Number.isFinite(plus) || !Number.isFinite(minus)) continue;

            const gradient = (plus - minus) / (2 * epsilon);
            const step = Math.max(-maxStep, Math.min(maxStep, learningRate * error * gradient));
            joints[jointIdx][axis] = original + step;
          }
        });
        solveFramePosture(frameIdx, joints, {
          passes: 2,
          chainIterations: 8,
          bonePairs
        });
      }

      skeletonFramesRef.current[frameIdx] = joints;
      solveFramePosture(frameIdx, joints, {
        passes: 3,
        chainIterations: 10,
        bonePairs
      });
      prevSolved = joints.map((joint) => (joint ? [...joint] : joint));
      prevSolvedIdx = frameIdx;
    });

    if (sortedFrameIndices.length > 1) {
      smoothJointTrajectories(sortedFrameIndices, metricJoints, 0.15);
    }

    const continuityFrames = [...new Set(sortedFrameIndices.flatMap((idx) => [idx - 1, idx, idx + 1]))]
      .filter((idx) => idx >= 0 && idx < skeletonFramesRef.current.length);
    const lockedByFrame = new Map(sortedFrameIndices.map((idx) => [idx, new Set(metricJoints)]));
    refineFramesWithContinuity(continuityFrames, {
      lockedByFrame,
      warmStartBlend: 0.2,
      passes: 3,
      chainIterations: 10
    });

    setCurrentFrameIndex(primaryFrameIdx);
    recordUserModifiedFrame(primaryFrameIdx);
    setSelectedMetric(suggestion.metricKey);
    setHighlightedJoints(metricJoints);
    setEditedVersion((v) => v + 1);
    setMovementNotice(`${suggestion.metricName || METRIC_LABELS[suggestion.metricKey] || suggestion.metricKey} updated across frames using IK.`);
    if (movementTimeoutRef.current) {
      clearTimeout(movementTimeoutRef.current);
    }
    movementTimeoutRef.current = setTimeout(() => {
      setMovementNotice(null);
      movementTimeoutRef.current = null;
    }, 3000);
  };

  const metricCardStyle = (borderColor, background) => ({
    display: "flex",
    flexDirection: "column",
    gap: "6px",
    padding: "8px 8px 9px",
    borderRadius: "8px",
    background,
    border: `2px solid ${borderColor}`,
    color: "#eaeaea",
    width: "100%",
    minWidth: 0,
    height: "100%",
    minHeight: 0,
    boxSizing: "border-box",
    cursor: "pointer",
    overflow: "hidden"
  });

  const metricIconButtonStyle = (tint) => ({
    background: `rgba(${tint}, 0.2)`,
    border: `1px solid rgba(${tint}, 0.45)`,
    borderRadius: "6px",
    padding: "3px 5px",
    cursor: "pointer",
    display: "flex",
    alignItems: "center",
    justifyContent: "center",
    flexShrink: 0
  });

  const MetricHelpIcon = ({ description, ranges }) => {
    const [showTooltip, setShowTooltip] = React.useState(false);
    const anchorRef = useRef(null);
    return (
      <span style={{ position: "relative", display: "inline-flex", flexShrink: 0 }} ref={anchorRef}>
        <span
          onMouseEnter={() => setShowTooltip(true)}
          onMouseLeave={() => setShowTooltip(false)}
          style={{
            display: "inline-flex",
            alignItems: "center",
            justifyContent: "center",
            width: "16px",
            height: "16px",
            borderRadius: "50%",
            border: "1px solid #ffffff",
            color: "#ffffff",
            fontSize: "12px",
            fontWeight: "bold",
            cursor: "help"
          }}
        >
          ?
        </span>
        {showTooltip && <Tooltip description={description} ranges={ranges} anchorRef={anchorRef} />}
      </span>
    );
  };

  // Header shared by built-in and custom metric cards: name + help + actions on
  // the left, grade and value on the right, all on one row.
  const MetricCardHeader = ({ label, description, ranges, grade, valueText, color, actions }) => (
    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "8px", minWidth: 0, flexShrink: 0 }}>
      <div style={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: "5px", minWidth: 0, flex: 1 }}>
        <span style={{ fontWeight: 600, fontSize: "16px", lineHeight: 1.2, minWidth: 0, overflowWrap: "anywhere" }}>{label}</span>
        {description && <MetricHelpIcon description={description} ranges={ranges} />}
        {actions}
      </div>
      <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: "1px", fontWeight: 700, color, whiteSpace: "nowrap", flexShrink: 0, lineHeight: 1.2 }}>
        <div style={{ fontSize: "15px" }}>{grade}</div>
        <div style={{ fontSize: "14px", opacity: 0.92 }}>{valueText}</div>
      </div>
    </div>
  );

  // "Show Suggestion" / apply buttons. The bubble is fixed-positioned so the
  // scrolling metric grid can't clip it, and it opens above the card when there
  // is room, otherwise below.
  const MetricSuggestionActions = ({ suggestion, onApplySuggestion, lockApplyWhileLoading = false }) => {
    const [bubbleAnchor, setBubbleAnchor] = React.useState(null);
    if (!suggestion) return null;
    const isLoading = !!suggestion.isLoading;
    const applyDisabled = lockApplyWhileLoading && isLoading;
    const suggestionSections = splitSuggestionSections(suggestion.text);
    const buttonStyle = {
      flex: "1 1 auto",
      minWidth: 0,
      padding: "6px",
      borderRadius: "6px",
      fontSize: "12px",
      fontWeight: 700,
      whiteSpace: "nowrap",
      overflow: "hidden",
      textOverflow: "ellipsis"
    };

    let bubbleStyle = null;
    if (bubbleAnchor && !isLoading) {
      const viewportWidth = window.innerWidth;
      const viewportHeight = window.innerHeight;
      const bubbleWidth = Math.min(380, viewportWidth - 24);
      const left = Math.max(12, Math.min(bubbleAnchor.left, viewportWidth - bubbleWidth - 12));
      const spaceAbove = bubbleAnchor.top - 12;
      const spaceBelow = viewportHeight - bubbleAnchor.bottom - 12;
      const openAbove = spaceAbove >= 160 || spaceAbove >= spaceBelow;
      bubbleStyle = {
        position: "fixed",
        left: `${left}px`,
        width: `${bubbleWidth}px`,
        maxHeight: `${Math.max(120, Math.min(260, (openAbove ? spaceAbove : spaceBelow) - 8))}px`,
        ...(openAbove
          ? { bottom: `${viewportHeight - bubbleAnchor.top + 8}px` }
          : { top: `${bubbleAnchor.bottom + 8}px` }),
        overflowY: "auto",
        background: "#121212",
        border: "1px solid #3a3a3a",
        borderRadius: "8px",
        padding: "10px 12px",
        color: "#d6d6d6",
        fontSize: "15px",
        lineHeight: 1.45,
        whiteSpace: "pre-line",
        boxShadow: "0 6px 20px rgba(0, 0, 0, 0.45)",
        zIndex: 200,
        cursor: "default"
      };
    }

    return (
      <div onClick={(e) => e.stopPropagation()} style={{ display: "flex", gap: "6px", alignItems: "center", flexShrink: 0, minWidth: 0 }}>
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            if (isLoading) return;
            if (bubbleAnchor) {
              setBubbleAnchor(null);
              return;
            }
            const rect = e.currentTarget.parentElement.getBoundingClientRect();
            setBubbleAnchor({ left: rect.left, top: rect.top, bottom: rect.bottom });
          }}
          disabled={isLoading}
          title={isLoading ? "Generating..." : "Show suggestion"}
          style={{
            ...buttonStyle,
            background: "#3b3b3b",
            color: "#fff",
            border: "1px solid #555",
            cursor: isLoading ? "not-allowed" : "pointer"
          }}
        >
          {isLoading ? "Generating..." : "Suggestion"}
        </button>
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            if (applyDisabled) return;
            if (onApplySuggestion) onApplySuggestion(suggestion);
          }}
          disabled={applyDisabled}
          title={suggestion.buttonLabel}
          style={{
            ...buttonStyle,
            background: applyDisabled ? "#3b3b3b" : "linear-gradient(135deg, #1aff8c, #b7ff9a)",
            color: applyDisabled ? "#999" : "#000",
            border: "1px solid transparent",
            cursor: applyDisabled ? "not-allowed" : "pointer"
          }}
        >
          {suggestion.buttonLabel}
        </button>
        {bubbleStyle && (
          <div onClick={(e) => e.stopPropagation()} style={bubbleStyle}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "4px" }}>
              <div style={{ fontSize: "13px", fontWeight: 700, color: suggestion.error ? "#ff9b9b" : "#b7ff9a", letterSpacing: "0.3px" }}>
                {suggestion.error ? "Error" : "Problem"}
              </div>
              <button
                type="button"
                onClick={() => setBubbleAnchor(null)}
                title="Close"
                style={{ background: "transparent", border: "none", color: "#888", cursor: "pointer", display: "flex", padding: 0 }}
              >
                <X size={14} />
              </button>
            </div>
            <div style={{ marginBottom: suggestionSections.suggestion ? "8px" : 0, whiteSpace: "pre-line" }}>
              {suggestion.error || suggestionSections.problem}
            </div>
            {suggestionSections.suggestion && (
              <>
                <div style={{ fontSize: "13px", fontWeight: 700, color: "#b7ff9a", letterSpacing: "0.3px", marginBottom: "4px" }}>
                  Suggestion
                </div>
                <div style={{ whiteSpace: "pre-line" }}>{suggestionSections.suggestion}</div>
              </>
            )}
          </div>
        )}
      </div>
    );
  };

  const MetricCard = ({
    param,
    value,
    grade,
    isSelected,
    series,
    baselineSeries,
    description,
    ranges,
    onEdit,
    suggestion = null,
    onApplySuggestion = null
  }) => {
    const borderColor = gradeBaseColor(grade);
    const bgColor = gradeBgColor(grade);

    return (
      <div
        onClick={() => param.key && handleMetricClick(param.key)}
        style={metricCardStyle(borderColor, isSelected ? `${borderColor}44` : bgColor)}
      >
        <MetricCardHeader
          label={param.label}
          description={description}
          ranges={ranges}
          grade={grade}
          valueText={value}
          color={borderColor}
          actions={(
            <button
              onClick={(e) => {
                e.stopPropagation();
                if (onEdit) onEdit();
              }}
              style={metricIconButtonStyle("59, 130, 246")}
              title="Edit metric"
            >
              <Pencil size={12} color="#93c5fd" />
            </button>
          )}
        />
        <TrendMini
          data={series}
          baselineData={baselineSeries}
          onSelectFrame={(frame) => setCurrentFrameIndex(frame)}
          currentIndex={currentFrameIndex}
          classifyKey={param.classifyKey}
          markerIndex={backliftFrameIndex}
          contactIndex={contactFrameIndex}
        />
        <MetricSuggestionActions suggestion={suggestion} onApplySuggestion={onApplySuggestion} />
      </div>
    );
  };

  const closeAddMetricDialog = () => {
    setIsAddMetricDialogOpen(false);
    setEditingMetricContext(null);
    setCustomRangeError("");
    setActiveCustomRangeHandle(null);
    setNewMetricData(getDefaultCustomMetricData("angle"));
  };

  const openAddMetricDialog = (target) => {
    setAddMetricTarget(target);
    setEditingMetricContext(null);
    setCustomRangeError("");
    setNewMetricData(getDefaultCustomMetricData("angle"));
    setIsAddMetricDialogOpen(true);
  };

  const openBuiltInMetricEditDialog = (param, target) => {
    if (!param?.key) return;

    const metricType = param.unit === "m" ? "distance" : "angle";
    const domainDefaults = getDefaultCustomMetricRanges(metricType);
    const overrideRanges = builtInMetricOverrides[param.key]?.ranges;
    const sourceRanges = overrideRanges || getMetricClassificationRanges(param.key);
    const extractBounds = (rangeSpec, fallbackRange) => {
      const intervals = toIntervals(rangeSpec);
      if (!intervals.length) return { ...fallbackRange };
      let min = Number.POSITIVE_INFINITY;
      let max = Number.NEGATIVE_INFINITY;
      intervals.forEach((interval) => {
        if (!Array.isArray(interval) || interval.length < 2) return;
        const a = Number(interval[0]);
        const b = Number(interval[1]);
        if (!Number.isFinite(a) || !Number.isFinite(b)) return;
        min = Math.min(min, a, b);
        max = Math.max(max, a, b);
      });
      if (!Number.isFinite(min) || !Number.isFinite(max)) {
        return { ...fallbackRange };
      }
      return { min, max };
    };

    const roughRanges = {
      ...domainDefaults,
      direction: sourceRanges?.direction === "desc" ? "desc" : "asc",
      gradeOrder: Array.isArray(sourceRanges?.gradeOrder)
        ? [...sourceRanges.gradeOrder]
        : inferGradeOrderFromRanges(sourceRanges, ["elite", "great", "good", "average"]),
      elite: extractBounds(sourceRanges?.elite, domainDefaults.elite),
      great: extractBounds(sourceRanges?.great, domainDefaults.great),
      good: extractBounds(sourceRanges?.good, domainDefaults.good),
      average: extractBounds(sourceRanges?.average, domainDefaults.average)
    };

    const normalizedRanges = boundarySlidersToRanges(
      rangesToBoundarySliders(roughRanges, metricType),
      roughRanges,
      metricType
    );

    const override = builtInMetricOverrides[param.key] || {};
    setAddMetricTarget(target);
    setEditingMetricContext({ key: param.key, target, isBuiltIn: true });
    setCustomRangeError("");
    setNewMetricData({
      name: override.label || param.label || "",
      description: override.description || METRIC_DESCRIPTIONS[param.descriptionKey] || "",
      type: metricType,
      selectedPoints: [],
      ranges: normalizedRanges,
      phases: []
    });
    setIsAddMetricDialogOpen(true);
  };

  const openEditMetricDialog = (metric, target) => {
    if (!metric) return;
    const metricType = metric.type === "distance" ? "distance" : "angle";
    const defaultRanges = getDefaultCustomMetricRanges(metricType);
    const ranges = {
      ...defaultRanges,
      ...(metric.ranges || {}),
      minLimit: defaultRanges.minLimit,
      maxLimit: defaultRanges.maxLimit,
      elite: { ...defaultRanges.elite, ...(metric.ranges?.elite || {}) },
      great: { ...defaultRanges.great, ...(metric.ranges?.great || {}) },
      good: { ...defaultRanges.good, ...(metric.ranges?.good || {}) },
      average: { ...defaultRanges.average, ...(metric.ranges?.average || {}) }
    };
    const normalizedRanges = boundarySlidersToRanges(
      rangesToBoundarySliders(ranges, metricType),
      ranges,
      metricType
    );

    const selectedPoints = Array.isArray(metric.pointNames) && metric.pointNames.length > 0
      ? metric.pointNames
      : (Array.isArray(metric.selectedPoints)
        ? metric.selectedPoints
          .map((idx) => {
            const found = Object.entries(majorKeypoints).find(([, value]) => value === idx);
            return found ? found[0] : null;
          })
          .filter(Boolean)
        : []);

    setAddMetricTarget(target);
    setEditingMetricContext({ key: metric.key, target });
    setCustomRangeError("");
    setNewMetricData({
      name: metric.label || "",
      description: metric.description || "",
      type: metricType,
      selectedPoints,
      ranges: normalizedRanges,
      phases: Array.isArray(metric.phases) ? [...metric.phases] : []
    });
    setIsAddMetricDialogOpen(true);
  };

  const handleSkeletonPointClick = (pointKey) => {
    const requiredPoints = newMetricData.type === "angle" ? 3 : 2;
    setNewMetricData((prev) => {
      const currentSelected = [...prev.selectedPoints];
      const existingIndex = currentSelected.indexOf(pointKey);

      if (existingIndex !== -1) {
        // Deselect if already selected
        currentSelected.splice(existingIndex, 1);
      } else if (currentSelected.length < requiredPoints) {
        // Add if we haven't reached the limit
        currentSelected.push(pointKey);
      }

      return { ...prev, selectedPoints: currentSelected };
    });
  };

  const handlePhaseToggle = (phase) => {
    setNewMetricData((prev) => {
      const currentPhases = [...prev.phases];
      const existingIndex = currentPhases.indexOf(phase);

      if (existingIndex !== -1) {
        currentPhases.splice(existingIndex, 1);
      } else {
        currentPhases.push(phase);
      }

      return { ...prev, phases: currentPhases };
    });
  };

  const updateCustomGradeOrderAt = (slotIndex, gradeKey) => {
    setCustomRangeError("");
    setNewMetricData((prev) => {
      const metricType = prev.type === "distance" ? "distance" : "angle";
      const currentBoundaries = rangesToBoundarySliders(prev.ranges, metricType);
      const defaultOrder = ["elite", "great", "good", "average"];
      const currentOrderRaw = Array.isArray(prev.ranges?.gradeOrder) ? prev.ranges.gradeOrder : defaultOrder;
      const currentOrder = currentOrderRaw
        .map((key) => (typeof key === "string" ? key.toLowerCase() : ""))
        .filter((key, idx, arr) => defaultOrder.includes(key) && arr.indexOf(key) === idx);
      defaultOrder.forEach((key) => {
        if (!currentOrder.includes(key)) currentOrder.push(key);
      });

      const nextOrder = [...currentOrder];
      const existingIndex = nextOrder.indexOf(gradeKey);
      if (existingIndex !== -1) {
        [nextOrder[slotIndex], nextOrder[existingIndex]] = [nextOrder[existingIndex], nextOrder[slotIndex]];
      } else {
        nextOrder[slotIndex] = gradeKey;
      }

      return {
        ...prev,
        ranges: boundarySlidersToRanges(
          currentBoundaries,
          { ...(prev.ranges || {}), gradeOrder: nextOrder },
          metricType
        )
      };
    });
  };

  const reverseCustomRangeOrder = () => {
    setCustomRangeError("");
    setNewMetricData((prev) => {
      const metricType = prev.type === "distance" ? "distance" : "angle";
      const current = rangesToBoundarySliders(prev.ranges, metricType);
      const nextDirection = prev.ranges?.direction === "desc" ? "asc" : "desc";
      return {
        ...prev,
        ranges: boundarySlidersToRanges(
          [...current].reverse(),
          { ...(prev.ranges || {}), direction: nextDirection },
          metricType
        )
      };
    });
  };

  const updateCustomMetricBoundaryValue = (boundaryIndex, rawValue) => {
    const numeric = Number(rawValue);
    if (!Number.isFinite(numeric)) return;
    setCustomRangeError("");
    setNewMetricData((prev) => ({
      ...prev,
      ranges: boundarySlidersToRanges(
        (() => {
          const metricType = prev.type === "distance" ? "distance" : "angle";
          const current = rangesToBoundarySliders(prev.ranges, metricType);
          current[boundaryIndex] = numeric;
          return current;
        })(),
        prev.ranges,
        prev.type === "distance" ? "distance" : "angle"
      )
    }));
  };

  useEffect(() => {
    if (!activeCustomRangeHandle) return;
    const stopDrag = () => setActiveCustomRangeHandle(null);
    window.addEventListener("pointerup", stopDrag);
    window.addEventListener("pointercancel", stopDrag);
    return () => {
      window.removeEventListener("pointerup", stopDrag);
      window.removeEventListener("pointercancel", stopDrag);
    };
  }, [activeCustomRangeHandle]);

  // Range validation lives in ./analysis/customMetrics; bind the metric type
  // currently selected in the dialog.
  const validateCustomMetricRanges = (ranges) => (
    validateCustomRangesForType(ranges, newMetricData.type)
  );

  const handleAddMetricSave = () => {
    if (!newMetricData.name.trim()) return;

    if (editingMetricContext?.isBuiltIn) {
      const metricType = newMetricData.type === "distance" ? "distance" : "angle";
      const normalizedRanges = boundarySlidersToRanges(
        rangesToBoundarySliders(newMetricData.ranges, metricType),
        newMetricData.ranges,
        metricType
      );

      setBuiltInMetricOverrides((prev) => ({
        ...prev,
        [editingMetricContext.key]: {
          ...(prev[editingMetricContext.key] || {}),
          key: editingMetricContext.key,
          label: newMetricData.name,
          description: newMetricData.description,
          type: metricType,
          ranges: normalizedRanges
        }
      }));

      closeAddMetricDialog();
      return;
    }

    const requiredPoints = newMetricData.type === "angle" ? 3 : 2;
    if (newMetricData.selectedPoints.length !== requiredPoints) return;

    const validationError = validateCustomMetricRanges(newMetricData.ranges);
    if (validationError) {
      setCustomRangeError(validationError);
      return;
    }

    const metricType = newMetricData.type === "distance" ? "distance" : "angle";
    const normalizedRanges = boundarySlidersToRanges(
      rangesToBoundarySliders(newMetricData.ranges, metricType),
      newMetricData.ranges,
      metricType
    );

    const metricKey = editingMetricContext?.key || `custom_${Date.now()}_${Math.random().toString(36).slice(2, 9)}`;
    const newMetric = {
      key: metricKey,
      label: newMetricData.name,
      description: newMetricData.description,
      type: newMetricData.type,
      unit: newMetricData.type === "angle" ? "°" : "m",
      selectedPoints: newMetricData.selectedPoints.map((p) => majorKeypoints[p]),
      pointNames: newMetricData.selectedPoints,
      ranges: normalizedRanges,
      phases: newMetricData.phases,
      classifyKey: metricKey,
      descriptionKey: metricKey
    };

    const target = editingMetricContext?.target || addMetricTarget;
    const isEditing = Boolean(editingMetricContext?.key);

    if (target === "upper") {
      setCustomUpperMetrics((prev) => (
        isEditing ? prev.map((metric) => (metric.key === metricKey ? newMetric : metric)) : [...prev, newMetric]
      ));
    } else {
      setCustomLowerMetrics((prev) => (
        isEditing ? prev.map((metric) => (metric.key === metricKey ? newMetric : metric)) : [...prev, newMetric]
      ));
    }

    closeAddMetricDialog();
  };

  const deleteCustomMetric = (metricKey, target) => {
    if (target === "upper") {
      setCustomUpperMetrics((prev) => prev.filter((m) => m.key !== metricKey));
    } else {
      setCustomLowerMetrics((prev) => prev.filter((m) => m.key !== metricKey));
    }
  };

  const AddMetricCard = ({ onClick }) => (
    <div
      onClick={onClick}
      style={{
        display: "flex",
        flexDirection: "column",
        alignItems: "center",
        justifyContent: "center",
        gap: "10px",
        padding: "12px 10px",
        borderRadius: "8px",
        background: "rgba(26, 255, 140, 0.05)",
        border: "2px dashed #1aff8c55",
        color: "#1aff8c",
        width: "100%",
        minWidth: 0,
        height: "100%",
        minHeight: 0,
        boxSizing: "border-box",
        cursor: "pointer",
        transition: "all 0.2s ease"
      }}
      onMouseEnter={(e) => {
        e.currentTarget.style.background = "rgba(26, 255, 140, 0.1)";
        e.currentTarget.style.borderColor = "#1aff8c";
      }}
      onMouseLeave={(e) => {
        e.currentTarget.style.background = "rgba(26, 255, 140, 0.05)";
        e.currentTarget.style.borderColor = "#1aff8c55";
      }}
    >
      <Plus size={30} strokeWidth={1.5} />
      <span style={{ fontSize: "15px", fontWeight: 600 }}>Add Custom Metric</span>
    </div>
  );

  // Define which points belong to which body regions
  const SkeletonPointSelector = ({ selectedPoints, onPointClick, metricType, bodyRegion }) => {
    const requiredPoints = metricType === "angle" ? 3 : 2;

    const isPointEnabled = (pointKey) => {
      if (COMMON_POINTS.includes(pointKey)) return true;
      if (bodyRegion === "upper") {
        return UPPER_BODY_POINTS.includes(pointKey);
      } else {
        return LOWER_BODY_POINTS.includes(pointKey);
      }
    };

    return (
      <div style={{ position: "relative", width: "200px", flexShrink: 0, background: "#0a0a0a", borderRadius: "8px", paddingBottom: "8px" }}>
        <svg width="200" height="320" viewBox="0 0 200 320" style={{ display: "block" }}>
          {/* Draw bones */}
          {SKELETON_DISPLAY_BONES.map(([a, b], idx) => {
            const pA = SKELETON_DISPLAY_POINTS[a];
            const pB = SKELETON_DISPLAY_POINTS[b];
            const boneEnabled = isPointEnabled(a) && isPointEnabled(b);
            return (
              <line
                key={`bone-${idx}`}
                x1={pA.x}
                y1={pA.y}
                x2={pB.x}
                y2={pB.y}
                stroke={boneEnabled ? "#444" : "#222"}
                strokeWidth="3"
                strokeLinecap="round"
              />
            );
          })}

          {/* Draw connection lines between selected points */}
          {selectedPoints.length >= 2 && selectedPoints.map((point, idx) => {
            if (idx === 0) return null;
            const prevPoint = SKELETON_DISPLAY_POINTS[selectedPoints[idx - 1]];
            const currPoint = SKELETON_DISPLAY_POINTS[point];
            return (
              <line
                key={`sel-line-${idx}`}
                x1={prevPoint.x}
                y1={prevPoint.y}
                x2={currPoint.x}
                y2={currPoint.y}
                stroke="#1aff8c"
                strokeWidth="2"
                strokeDasharray="4 2"
              />
            );
          })}

          {/* Draw joints */}
          {Object.entries(SKELETON_DISPLAY_POINTS).map(([key, point]) => {
            const isSelected = selectedPoints.includes(key);
            const selectionIndex = selectedPoints.indexOf(key);
            const enabled = isPointEnabled(key);

            return (
              <g key={key}>
                <circle
                  cx={point.x}
                  cy={point.y}
                  r={isSelected ? 10 : 7}
                  fill={!enabled ? "#333" : isSelected ? "#1aff8c" : "#666"}
                  stroke={!enabled ? "#444" : isSelected ? "#fff" : "#888"}
                  strokeWidth={isSelected ? 2 : 1}
                  style={{ cursor: enabled ? "pointer" : "not-allowed", transition: "all 0.15s ease", opacity: enabled ? 1 : 0.4 }}
                  onClick={() => enabled && onPointClick(key)}
                />
                {isSelected && (
                  <text
                    x={point.x}
                    y={point.y + 4}
                    textAnchor="middle"
                    fill="#000"
                    fontSize="17"
                    fontWeight="bold"
                    style={{ pointerEvents: "none" }}
                  >
                    {selectionIndex + 1}
                  </text>
                )}
              </g>
            );
          })}
        </svg>

        <div style={{
          textAlign: "center",
          fontSize: "14px",
          color: "#888"
        }}>
          Select {requiredPoints} points ({selectedPoints.length}/{requiredPoints})
        </div>
      </div>
    );
  };

  const PhaseSelector = ({ selectedPhases, onPhaseToggle }) => {
    const phases = [
      { key: "preBacklift", label: "Pre-Backlift" },
      { key: "backliftToContact", label: "Backlift to Contact" },
      { key: "postContact", label: "Post-Contact" }
    ];

    return (
      <div style={{
        display: "flex",
        border: "1px solid #3a3a3a",
        borderRadius: "8px",
        overflow: "hidden",
        background: "#0e0e0e"
      }}>
        {phases.map((phase, idx) => {
          const isSelected = selectedPhases.includes(phase.key);
          return (
            <div
              key={phase.key}
              onClick={() => onPhaseToggle(phase.key)}
              style={{
                flex: 1,
                padding: "9px 8px",
                textAlign: "center",
                fontSize: "14px",
                fontWeight: isSelected ? 600 : 400,
                color: isSelected ? "#000" : "#ffffff",
                background: isSelected ? "#1aff8c" : "transparent",
                cursor: "pointer",
                transition: "all 0.2s ease",
                borderRight: idx < phases.length - 1 ? "1px solid #3a3a3a" : "none"
              }}
            >
              {phase.label}
            </div>
          );
        })}
      </div>
    );
  };

  const CustomMetricCard = ({
    metric,
    value,
    currentIndex,
    series,
    onDelete,
    onEdit,
    target,
    suggestion = null,
    onApplySuggestion = null
  }) => {
    const grade = classifyCustomMetric(metric, value);
    const borderColor = gradeBaseColor(grade);
    const bgColor = gradeBgColor(grade);
    const tooltipDescription = metric.description?.trim() || "Custom metric based on selected keypoints.";
    const customRanges = (() => {
      const formatRange = (range) => {
        const min = parseFloat(range?.min);
        const max = parseFloat(range?.max);
        if (!Number.isFinite(min) || !Number.isFinite(max)) return "Not set";
        return `${min.toFixed(2)}-${max.toFixed(2)} ${metric.unit}`;
      };
      return {
        Elite: formatRange(metric.ranges?.elite),
        Great: formatRange(metric.ranges?.great),
        Good: formatRange(metric.ranges?.good),
        Average: formatRange(metric.ranges?.average),
        Poor: "Outside configured ranges"
      };
    })();

    return (
      <div
        onClick={() => handleMetricClick(metric.key)}
        style={metricCardStyle(borderColor, selectedMetric === metric.key ? `${borderColor}44` : bgColor)}
      >
        <MetricCardHeader
          label={metric.label}
          description={tooltipDescription}
          ranges={customRanges}
          grade={grade}
          valueText={value !== null ? `${value.toFixed(2)} ${metric.unit}` : "N/A"}
          color={borderColor}
          actions={(
            <>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  if (onEdit) onEdit(metric, target);
                }}
                style={metricIconButtonStyle("59, 130, 246")}
                title="Edit metric"
              >
                <Pencil size={12} color="#93c5fd" />
              </button>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  onDelete(metric.key, target);
                }}
                style={metricIconButtonStyle("255, 92, 92")}
                title="Delete metric"
              >
                <Trash2 size={12} color="#ff5c5c" />
              </button>
            </>
          )}
        />
        <TrendMini
          data={series}
          onSelectFrame={(frame) => setCurrentFrameIndex(frame)}
          currentIndex={currentIndex}
          classifyKey={metric.key}
          markerIndex={backliftFrameIndex}
          contactIndex={contactFrameIndex}
          customPhases={metric.phases}
        />
        <MetricSuggestionActions suggestion={suggestion} onApplySuggestion={onApplySuggestion} lockApplyWhileLoading />
      </div>
    );
  };


  const isBodyInfoMissing = !heightCm || !weightKg;
  const isBuiltInMetricEdit = Boolean(editingMetricContext?.isBuiltIn);
  const formatMetricRangeDisplay = (metricKey, unit = "") => {
    const ranges = getMetricClassificationRanges(metricKey);
    if (!ranges) return null;

    const decimals = unit === "m" ? 2 : 0;
    const suffix = unit === "m" ? " m" : unit === "°" ? "°" : "";
    const fmt = (value) => Number(value).toFixed(decimals);

    const normalize = (interval) => {
      const a = Number(interval?.[0]);
      const b = Number(interval?.[1]);
      if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
      return [Math.min(a, b), Math.max(a, b)];
    };

    const toLabel = (spec) => {
      const intervals = toIntervals(spec)
        .map((interval) => normalize(interval))
        .filter(Boolean);
      if (!intervals.length) return "Not set";
      return intervals
        .map(([min, max]) => `${fmt(min)}-${fmt(max)}${suffix}`)
        .join(" or ");
    };

    const allIntervals = ["elite", "great", "good", "average"]
      .flatMap((gradeKey) => toIntervals(ranges[gradeKey]))
      .map((interval) => normalize(interval))
      .filter(Boolean)
      .sort((a, b) => a[0] - b[0]);

    const poorLabel = allIntervals.length
      ? `<${fmt(allIntervals[0][0])}${suffix} or >${fmt(allIntervals[allIntervals.length - 1][1])}${suffix}`
      : "Outside configured ranges";

    return {
      Elite: toLabel(ranges.elite),
      Great: toLabel(ranges.great),
      Good: toLabel(ranges.good),
      Average: toLabel(ranges.average),
      Poor: poorLabel
    };
  };

  const canAnalyze = Boolean(person && shot && handedness && selectedView && !isBodyInfoMissing);
  const frameViewerReady = !isFramesLoading && !isPreloadingAssets && frames.length > 0 && Boolean(frameImage);
  const meshReady = !isFramesLoading && !isPreloadingAssets && frames.length > 0 && Boolean(jointsData);
  const addMetricRangeError = validateCustomMetricRanges(newMetricData.ranges);
  const upperGridItemCount = UPPER_BODY_CONFIG.length + customUpperMetrics.length + 1;
  const lowerGridItemCount = LOWER_BODY_CONFIG.length + customLowerMetrics.length + 1;
  // Detected people are shown as anonymous player slots ("Player_001"), never by
  // the example's real name, so the UI doesn't imply the batter was identified.
  // The underlying id is unchanged because caches and saved works key off it.
  const personDisplayName = (personId) => {
    const index = people.indexOf(personId);
    return `Player_${String((index >= 0 ? index : 0) + 1).padStart(3, "0")}`;
  };
  const analyzeButtonLabel = !person
    ? "Select a detected person"
    : !shot
      ? "Select a shot to analyze"
      : !handedness
        ? "Select batsman handedness"
        : !selectedView
          ? "Select camera view"
          : isBodyInfoMissing
            ? "Enter height & weight"
            : `Analyze ${personDisplayName(person)}`;
  const showMetrics = showingSkeletonView && hasAnalyzed;
  const panelStyle = {
    background: "#1a1a1a",
    border: "2px solid #333",
    borderRadius: "12px",
    padding: "14px 16px",
    display: "flex",
    flexDirection: "column",
    gap: "10px",
    minWidth: 0,
    minHeight: 0
  };
  const panelTitleStyle = { margin: 0, fontSize: "22px", lineHeight: 1.15 };
  const fieldStyle = { padding: "8px", background: "#2a2a2a", color: "#fff", border: "1px solid #444", borderRadius: "6px", fontSize: "14px", minWidth: 0, width: "100%" };
  const selectStyle = {
    ...fieldStyle,
    appearance: "none",
    WebkitAppearance: "none",
    MozAppearance: "none",
    paddingRight: "30px",
    cursor: "pointer",
    backgroundImage: `url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%23bbbbbb' stroke-width='2.5' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpolyline points='6 9 12 15 18 9'/%3E%3C/svg%3E")`,
    backgroundRepeat: "no-repeat",
    backgroundPosition: "right 10px center",
    backgroundSize: "12px",
  };
  const frameControlStyle = { padding: "7px 10px", background: "#444", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontSize: "14px", lineHeight: "1", flexShrink: 0 };
  const skeletonActionStyle = { padding: "7px 10px", border: "none", borderRadius: "8px", cursor: "pointer", fontSize: "13px", fontWeight: 700, whiteSpace: "nowrap" };

  return (
    <div style={{ background: "#0a0a0a", height: "100vh", padding: "10px 14px 12px", color: "#b7ff9a", display: "flex", flexDirection: "column", gap: "10px", overflow: "hidden", boxSizing: "border-box" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "8px 24px", flexShrink: 0 }}>
        <h1 style={{ margin: 0, fontSize: "28px", lineHeight: 1.1 }}>PoseForge</h1>
        {showMetrics && (
          <div style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "8px 18px" }}>
            {[
              { label: "Baseline", isBaseline: true },
              { label: "Elite", color: "#1aff8c" },
              { label: "Great", color: "#7CFF9E" },
              { label: "Good", color: "#FFD166" },
              { label: "Average", color: "#FFA500" },
              { label: "Poor", color: "#FF5C5C" }
            ].map((item) => (
              <div key={item.label} style={{ display: "flex", alignItems: "center", gap: "7px" }}>
                {item.isBaseline ? (
                  <div style={{ width: "20px", height: "0px", borderTop: "3px dashed #e5e7eb", opacity: 0.95 }} />
                ) : (
                  <div style={{ width: "14px", height: "14px", borderRadius: "4px", backgroundColor: item.color, boxShadow: `0 0 8px ${item.color}66` }} />
                )}
                <div style={{ color: "#fff", fontSize: "14px", fontWeight: 700, letterSpacing: "0.2px" }}>{item.label}</div>
              </div>
            ))}
            <div style={{ width: "1px", height: "18px", background: "#505050" }} />
            <div style={{ display: "flex", alignItems: "center", gap: "7px" }}>
              <div style={{ width: "13px", height: "13px", borderRadius: "50%", backgroundColor: "#a855f7", boxShadow: "0 0 8px rgba(168,85,247,0.55)" }} />
              <div style={{ color: "#fff", fontSize: "14px", fontWeight: 700, letterSpacing: "0.2px" }}>Backlift</div>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "7px" }}>
              <div style={{ width: "13px", height: "13px", borderRadius: "50%", backgroundColor: "#ec4899", boxShadow: "0 0 8px rgba(236,72,153,0.55)" }} />
              <div style={{ color: "#fff", fontSize: "14px", fontWeight: 700, letterSpacing: "0.2px" }}>Contact</div>
            </div>
          </div>
        )}
      </div>

      {isExampleDialogOpen && (
        <div
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0, 0, 0, 0.82)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 1000,
            padding: "24px"
          }}
        >
          <div style={{
            background: "#131313",
            border: "2px solid #2f3a33",
            borderRadius: "16px",
            padding: "24px",
            width: "min(880px, 100%)",
            maxHeight: "86vh",
            overflowY: "auto",
            boxShadow: "0 24px 60px rgba(0, 0, 0, 0.6)"
          }}>
            <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: "16px" }}>
              <div>
                <h2 style={{ margin: 0, fontSize: "24px" }}>Choose an example</h2>
                <p style={{ margin: "6px 0 0 0", color: "#9fb0a6", fontSize: "14px" }}>
                  Pre-saved pose captures. Picking one applies its settings and loads every frame.
                </p>
              </div>
              {activeExample && (
                <button
                  onClick={() => setIsExampleDialogOpen(false)}
                  title="Close"
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    width: "34px",
                    height: "34px",
                    borderRadius: "50%",
                    background: "#222",
                    color: "#b7ff9a",
                    border: "1px solid #333",
                    cursor: "pointer",
                    flexShrink: 0
                  }}
                >
                  <X size={18} />
                </button>
              )}
            </div>

            {exampleError && (
              <div style={{
                marginTop: "16px",
                padding: "10px 12px",
                borderRadius: "8px",
                background: "#2a1414",
                border: "1px solid #4d2020",
                color: "#ff9b9b",
                fontSize: "13px"
              }}>
                {exampleError}
              </div>
            )}

            {isCatalogLoading ? (
              <div style={{ marginTop: "24px", display: "flex", alignItems: "center", gap: "10px", color: "#9fb0a6" }}>
                <Loader2 size={18} style={{ animation: "spin 1s linear infinite" }} /> Loading examples...
              </div>
            ) : (
              <div style={{
                marginTop: "20px",
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(240px, 1fr))",
                gap: "16px"
              }}>
                {exampleCatalog.map((clip) => {
                  const isActive = activeExample?.id === clip.id;
                  return (
                    <button
                      key={clip.id}
                      onClick={() => applyExampleClip(clip)}
                      style={{
                        display: "flex",
                        flexDirection: "column",
                        gap: "10px",
                        padding: "0",
                        textAlign: "left",
                        background: "#0e0e0e",
                        border: isActive ? "2px solid #1aff8c" : "1px solid #2b2b2b",
                        borderRadius: "12px",
                        overflow: "hidden",
                        cursor: "pointer",
                        color: "#e8e8e8"
                      }}
                    >
                      <div style={{
                        width: "100%",
                        aspectRatio: "16 / 10",
                        background: "#000",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        overflow: "hidden"
                      }}>
                        <img
                          src={exampleThumbnailUrl(clip)}
                          alt={`${clip.label} final frame`}
                          style={{ width: "100%", height: "100%", objectFit: "cover" }}
                        />
                      </div>
                      <div style={{ padding: "0 12px 14px 12px", display: "flex", flexDirection: "column", gap: "6px" }}>
                        <div style={{ fontWeight: 700, fontSize: "16px", color: "#b7ff9a" }}>{clip.label}</div>
                        <div style={{ fontSize: "13px", color: "#9fb0a6" }}>
                          {clip.shot} · {clip.view} view · {clip.handedness} handed
                        </div>
                        <div style={{ fontSize: "12px", color: "#7f8c84" }}>
                          {clip.frameCount} frames · {clip.heightCm} cm · {clip.weightKg} kg
                        </div>
                      </div>
                    </button>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}

      {isApiDialogOpen && (
        <div style={{ position: "fixed", inset: 0, background: "rgba(0, 0, 0, 0.82)", display: "flex", alignItems: "center", justifyContent: "center", zIndex: 1000, padding: "24px" }}>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              saveAiConfig(apiDraft);
              // Regenerate suggestions with the new key/model.
              setMetricSuggestionTextMap({});
              blockSuggestionAgentFor(0);
              setIsApiDialogOpen(false);
            }}
            style={{ background: "#131313", border: "2px solid #2f3a33", borderRadius: "16px", padding: "24px", width: "min(520px, 100%)", display: "flex", flexDirection: "column", gap: "14px", boxShadow: "0 24px 60px rgba(0, 0, 0, 0.6)" }}
          >
            <div style={{ display: "flex", alignItems: "flex-start", justifyContent: "space-between", gap: "16px" }}>
              <div>
                <h2 style={{ margin: 0, fontSize: "24px" }}>API settings</h2>
              </div>
              <button
                type="button"
                onClick={() => setIsApiDialogOpen(false)}
                title="Close"
                style={{ display: "flex", alignItems: "center", justifyContent: "center", width: "34px", height: "34px", borderRadius: "50%", background: "#222", color: "#b7ff9a", border: "1px solid #333", cursor: "pointer", flexShrink: 0 }}
              >
                <X size={18} />
              </button>
            </div>
            <label style={{ display: "flex", flexDirection: "column", gap: "6px", fontSize: "14px", fontWeight: 600 }}>
              API_KEY
              <input
                type="password"
                autoComplete="off"
                value={apiDraft.apiKey}
                onChange={(e) => setApiDraft((prev) => ({ ...prev, apiKey: e.target.value }))}
                placeholder="sk-... / gsk_... / AIza..."
                style={fieldStyle}
              />
            </label>
            <label style={{ display: "flex", flexDirection: "column", gap: "6px", fontSize: "14px", fontWeight: 600 }}>
              MODEL
              <input
                type="text"
                value={apiDraft.model}
                onChange={(e) => setApiDraft((prev) => ({ ...prev, model: e.target.value }))}
                placeholder="provider/model-name"
                style={fieldStyle}
              />
            </label>
            <div style={{ fontSize: "13px", color: "#9fb0a6", display: "flex", flexWrap: "wrap", gap: "6px", alignItems: "center" }}>
              Examples:
              {["groq/openai/gpt-oss-120b", "openai/gpt-4o-mini", "anthropic/claude-sonnet-5-5", "gemini/gemini-2.5-flash"].map((example) => (
                <button
                  key={example}
                  type="button"
                  onClick={() => setApiDraft((prev) => ({ ...prev, model: example }))}
                  style={{ background: "#222", border: "1px solid #333", borderRadius: "6px", color: "#d6d6d6", padding: "3px 8px", fontSize: "12px", cursor: "pointer", fontFamily: "monospace" }}
                >
                  {example}
                </button>
              ))}
            </div>
            <button
              type="submit"
              disabled={!apiDraft.apiKey.trim() || !apiDraft.model.trim()}
              style={{ padding: "10px", background: apiDraft.apiKey.trim() && apiDraft.model.trim() ? "linear-gradient(135deg, #1aff8c, #b7ff9a)" : "#333", color: apiDraft.apiKey.trim() && apiDraft.model.trim() ? "#000" : "#666", border: "none", borderRadius: "8px", fontWeight: 700, cursor: apiDraft.apiKey.trim() && apiDraft.model.trim() ? "pointer" : "not-allowed", fontSize: "16px" }}
            >
              Save
            </button>
          </form>
        </div>
      )}

      {toastMessage && (
        <div role="status" style={{ position: "fixed", bottom: "24px", left: "50%", transform: "translateX(-50%)", background: "#2a1414", border: "1px solid #4d2020", color: "#ff9b9b", borderRadius: "8px", padding: "10px 14px", fontSize: "14px", zIndex: 1100, boxShadow: "0 6px 20px rgba(0, 0, 0, 0.45)", maxWidth: "min(520px, 90vw)" }}>
          {toastMessage}
        </div>
      )}

      <div style={{
        display: "grid",
        gridTemplateColumns: "minmax(250px, 290px) minmax(0, 1.5fr) minmax(350px, 1fr) minmax(220px, 0.85fr)",
        gap: "12px",
        flex: "0 0 clamp(368px, 35vh, 480px)",
        minHeight: 0
      }}>
        <div className="analysis-scroll" style={{ ...panelStyle, overflowY: "auto", justifyContent: showMetrics ? "space-between" : "flex-start" }}>
          <div style={{ display: "flex", alignItems: "baseline", justifyContent: "space-between", gap: "8px" }}>
            <h2 style={panelTitleStyle}>Video Details</h2>
            <button
              type="button"
              onClick={() => {
                setApiDraft(getAiConfig());
                setIsApiDialogOpen(true);
              }}
              style={{ background: "none", border: "none", padding: 0, color: "#2b5fd9", textDecoration: "underline", cursor: "pointer", fontSize: "14px", fontWeight: 600, whiteSpace: "nowrap" }}
            >
              API settings
            </button>
          </div>

          <button
            onClick={() => setIsExampleDialogOpen(true)}
            style={{
              padding: "10px",
              flexShrink: 0,
              background: "linear-gradient(135deg, #1aff8c, #b7ff9a)",
              color: "#000",
              border: "none",
              borderRadius: "8px",
              fontWeight: 700,
              cursor: "pointer",
              fontSize: "16px"
            }}
          >
            Select Video
          </button>
          {/* Video upload is disabled while the app runs on pre-saved examples.
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*"
            hidden
            onChange={handleVideoUpload}
          />
          */}

          {people.length > 0 && (
            <>
              <div>
                <h3 style={{ margin: "0 0 6px 0", fontSize: "16px" }}>Persons Detected</h3>
                <div style={{ display: "flex", flexDirection: "column", gap: "6px", maxHeight: "96px", overflowY: "auto", paddingRight: "2px" }}>
                  {people.map((detectedPerson) => (
                    <button
                      key={detectedPerson}
                      onClick={() => {
                        setSelectedPerson(detectedPerson);
                        setShowingSkeletonView(true);
                        loadPersonData(detectedPerson);
                      }}
                      style={{
                        padding: "8px 12px",
                        textAlign: "left",
                        border: person === detectedPerson ? "2px solid #b7ff9a" : "1px solid #333",
                        borderRadius: "8px",
                        background: person === detectedPerson ? "#102d20" : "#111",
                        color: "#e8e8e8",
                        cursor: "pointer",
                        fontWeight: 600,
                        fontSize: "15px"
                      }}
                    >
                      {personDisplayName(detectedPerson)}
                    </button>
                  ))}
                </div>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: "8px" }}>
                <input
                  type="number"
                  placeholder="Height (cm)"
                  title="Height (cm)"
                  value={heightCm}
                  onChange={(e) => setHeightCm(e.target.value)}
                  min="120"
                  max="230"
                  style={fieldStyle}
                />
                <input
                  type="number"
                  placeholder="Weight (kg)"
                  title="Weight (kg)"
                  value={weightKg}
                  onChange={(e) => setWeightKg(e.target.value)}
                  min="30"
                  max="150"
                  style={fieldStyle}
                />
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: "8px" }}>
                <select
                  value={handedness}
                  onChange={(e) => setSelectedHandedness(e.target.value)}
                  style={selectStyle}
                >
                  <option value="">Handedness</option>
                  <option value="Right">Right Handed</option>
                  <option value="Left">Left Handed</option>
                </select>

                <select
                  value={selectedView}
                  onChange={(e) => setSelectedView(e.target.value)}
                  style={selectStyle}
                >
                  <option value="">Camera view</option>
                  <option value="Side">Side View</option>
                  <option value="Front">Front View</option>
                </select>
              </div>

              <select
                value={shot}
                onChange={(e) => setSelectedShot(e.target.value)}
                style={selectStyle}
              >
                <option value="">Select shot to analyze</option>
                <option value="Straight Drive">Straight Drive</option>
                <option value="Cover Drive">Cover Drive</option>
                <option value="Lofted Drive">Lofted Drive</option>
                <option value="Inside Out">Inside Out</option>
                <option value="Off Drive">Off Drive</option>
                <option value="On Drive">On Drive</option>
                <option value="Flick">Flick</option>
                <option value="Leg Glance">Leg Glance</option>
                <option value="Heave">Heave</option>
                <option value="Square Cut">Square Cut</option>
                <option value="Late Cut">Late Cut</option>
                <option value="Upper Cut">Upper Cut</option>
                <option value="Pull/Hook">Pull/Hook</option>
                <option value="Sweep">Sweep</option>
                <option value="Slog Sweep">Slog Sweep</option>
                <option value="Paddle Sweep">Paddle Sweep</option>
                <option value="Reverse Sweep">Reverse Sweep</option>
                <option value="Switch Hit">Switch Hit</option>
                <option value="Scoop">Scoop</option>
                <option value="Helicopter Shot">Helicopter Shot</option>
                <option value="Leave">Leave</option>
                <option value="Duck">Duck</option>
                <option value="Front Foot Defence">Front Foot Defence</option>
                <option value="Back Foot Defence">Back Foot Defence</option>
              </select>

              <button
                onClick={() => {
                  if (!canAnalyze) return;
                  setShowingSkeletonView(true);
                  setHasAnalyzed(true);
                }}
                disabled={!canAnalyze}
                style={{
                  marginTop: "2px",
                  padding: "11px 14px",
                  flexShrink: 0,
                  background: !canAnalyze ? "#666" : "linear-gradient(135deg, #1aff8c, #b7ff9a)",
                  color: !canAnalyze ? "#999" : "#000",
                  border: "none",
                  borderRadius: "8px",
                  fontWeight: 700,
                  cursor: !canAnalyze ? "not-allowed" : "pointer",
                  opacity: !canAnalyze ? 0.6 : 1,
                  fontSize: "16px"
                }}
              >
                {analyzeButtonLabel}
              </button>
            </>
          )}
        </div>

        <div style={{ ...panelStyle, position: "relative" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", gap: "12px" }}>
            <h2 style={panelTitleStyle}>Frame Viewer</h2>
            <span style={{ fontSize: "13px", color: "#aaa", whiteSpace: "nowrap", visibility: frameViewerReady ? "visible" : "hidden" }}>
              Frame {currentFrameIndex + 1} / {frames.length}
            </span>
          </div>
          {(isFramesLoading || isPreloadingAssets) && (
            <div style={{
              position: "absolute",
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              background: "rgba(0, 0, 0, 0.8)",
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              zIndex: 10,
              borderRadius: "12px"
            }}>
              <div style={{ fontSize: "24px", marginBottom: "20px" }}>
                Loading Frames...
              </div>
              <div style={{
                width: "300px",
                height: "30px",
                background: "#333",
                borderRadius: "15px",
                overflow: "hidden"
              }}>
                <div style={{
                  width: `${loadingProgress}%`,
                  height: "100%",
                  background: "linear-gradient(90deg, #1aff8c, #b7ff9a)",
                  transition: "width 0.3s ease"
                }} />
              </div>
              <div style={{ marginTop: "10px", fontSize: "18px" }}>
                {loadingProgress}%
              </div>
            </div>
          )}
          <div style={{ display: "flex", flexDirection: "column", gap: "10px", flex: 1, minHeight: 0 }}>
            <div style={{ flex: 1, minHeight: 0, borderRadius: "8px", background: "#000", display: "flex", alignItems: "center", justifyContent: "center", overflow: "hidden", position: "relative" }}>
              {frameViewerReady && frameImage ? (
                <>
                  <img
                    ref={frameViewerImageRef}
                    src={frameImage}
                    alt="Frame"
                    onLoad={(event) => {
                      setFrameImageRenderVersion((v) => v + 1);
                      runPoseDetectionOnCurrentFrame(event.currentTarget, currentFrameIndex);
                    }}
                    style={{ position: "absolute", inset: 0, width: "100%", height: "100%", objectFit: "contain", borderRadius: "8px", background: "#000" }}
                  />
                  <canvas
                    ref={frameViewerOverlayRef}
                    style={{
                      position: "absolute",
                      inset: 0,
                      width: "100%",
                      height: "100%",
                      pointerEvents: "none",
                      opacity: showOverlay ? 1 : 0
                    }}
                  />
                  {isPoseDetecting && (
                    <div style={{
                      position: "absolute",
                      bottom: "8px",
                      left: "8px",
                      padding: "4px 10px",
                      background: "rgba(0,0,0,0.7)",
                      color: "#1aff8c",
                      borderRadius: "4px",
                      fontSize: "11px",
                      fontWeight: 600,
                      display: "flex",
                      alignItems: "center",
                      gap: "6px",
                      zIndex: 10
                    }}>
                      <Loader2 size={12} style={{ animation: "spin 1s linear infinite" }} />
                      Detecting pose…
                    </div>
                  )}
                  <button
                    onClick={() => setShowOverlay(!showOverlay)}
                    title={showOverlay ? "Hide overlay" : "Show overlay"}
                    style={{
                      position: "absolute",
                      top: "8px",
                      right: "8px",
                      padding: "6px 10px",
                      background: showOverlay ? "#1aff8c" : "#444",
                      color: showOverlay ? "#000" : "#fff",
                      border: "none",
                      borderRadius: "4px",
                      cursor: "pointer",
                      fontSize: "12px",
                      fontWeight: 600,
                      zIndex: 10,
                      transition: "all 0.2s ease"
                    }}
                  >
                    {showOverlay ? "Hide" : "Show"}
                  </button>
                </>
              ) : (
                <div style={{ color: "#888", fontSize: "14px" }}>Loading frames and models...</div>
              )}
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: "6px", flexShrink: 0, visibility: frameViewerReady ? "visible" : "hidden" }}>
              <button
                onClick={() => setCurrentFrameIndex(0)}
                title="Go to start"
                style={frameControlStyle}
              >
                ⏮
              </button>

              <button
                onClick={() => setCurrentFrameIndex(Math.max(0, currentFrameIndex - 1))}
                title="Previous frame"
                style={frameControlStyle}
              >
                ⏴
              </button>

              <button
                onClick={() => {
                  if (currentFrameIndex === frames.length - 1) {
                    setCurrentFrameIndex(0);
                    setIsPlaying(true);
                  } else {
                    setIsPlaying(!isPlaying);
                  }
                }}
                title={currentFrameIndex === frames.length - 1 ? "Replay" : isPlaying ? "Pause" : "Play"}
                style={{ ...frameControlStyle, background: isPlaying ? "#1aff8c" : "#444", color: isPlaying ? "#000" : "#fff", fontWeight: "bold" }}
              >
                {currentFrameIndex === frames.length - 1 ? "↻" : isPlaying ? "⏸" : "▶"}
              </button>

              <button
                onClick={() => setCurrentFrameIndex(Math.min(frames.length - 1, currentFrameIndex + 1))}
                title="Next frame"
                style={frameControlStyle}
              >
                ⏵
              </button>

              <button
                onClick={() => setCurrentFrameIndex(frames.length - 1)}
                title="Go to end"
                style={frameControlStyle}
              >
                ⏭
              </button>

              <input
                type="range"
                min="0"
                max={Math.max(0, frames.length - 1)}
                value={currentFrameIndex}
                onChange={(e) => setCurrentFrameIndex(Number(e.target.value))}
                style={{ flex: 1, minWidth: 0, marginLeft: "6px", cursor: "pointer" }}
              />
            </div>
          </div>
        </div>

        <div style={{ display: "contents" }}>
          <div ref={skeletonPanelRef} style={{ ...panelStyle, position: "relative" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px" }}>
              <h2 style={panelTitleStyle}>{showingSkeletonView ? "Skeleton" : "3D Mesh"}</h2>
              <div style={{ display: "flex", gap: "6px", alignItems: "center" }}>
                <button
                  onClick={toggleOriginalSkeleton}
                  title={showOriginalSkeleton ? "Hide original skeleton" : "Show original skeleton"}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: "8px",
                    background: "#444",
                    color: showOriginalSkeleton ? "#1aff8c" : "#999",
                    border: "none",
                    borderRadius: "50%",
                    cursor: "pointer",
                    transition: "all 0.2s ease",
                    width: "32px",
                    height: "32px"
                  }}
                >
                  {showOriginalSkeleton ? <Eye size={18} /> : <EyeOff size={18} />}
                </button>

                <button
                  onClick={() => {
                    sharedRotationQuatRef.current.identity();
                    sharedRotationRef.current = { x: 0, y: 0, z: 0 };
                    sharedZoomRef.current = 1;
                    if (meshWrapperRef.current) {
                      meshWrapperRef.current.setRotationFromQuaternion(sharedRotationQuatRef.current);
                    }
                    if (skeletonWrapperRef.current) {
                      skeletonWrapperRef.current.setRotationFromQuaternion(sharedRotationQuatRef.current);
                    }
                    applySharedCameraZoom();
                    if (restFramesRef.current.length > 0) {
                      // Save to undo history before reset
                      saveToUndoHistory();
                      skeletonFramesRef.current = restFramesRef.current.map((frame) =>
                        frame ? frame.map((j) => [...j]) : frame
                      );
                      setEditedVersion((v) => v + 1);
                    }
                  }}
                  title="Reset to original position"
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: "8px",
                    background: "#444",
                    color: "#999",
                    border: "none",
                    borderRadius: "50%",
                    cursor: "pointer",
                    transition: "all 0.2s ease",
                    width: "32px",
                    height: "32px"
                  }}
                >
                  <RotateCw size={18} />
                </button>

                <button
                  onClick={handleUndo}
                  title={`Undo (${undoHistory.length}/${MAX_HISTORY} available)`}
                  disabled={undoHistory.length === 0}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: "8px",
                    background: "#444",
                    color: undoHistory.length > 0 ? "#1aff8c" : "#555",
                    border: "none",
                    borderRadius: "50%",
                    cursor: undoHistory.length > 0 ? "pointer" : "not-allowed",
                    transition: "all 0.2s ease",
                    width: "32px",
                    height: "32px",
                    opacity: undoHistory.length > 0 ? 1 : 0.5
                  }}
                >
                  <Undo2 size={18} />
                </button>

                <button
                  onClick={handleRedo}
                  title={`Redo (${redoHistory.length}/${MAX_HISTORY} available)`}
                  disabled={redoHistory.length === 0}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: "8px",
                    background: "#444",
                    color: redoHistory.length > 0 ? "#1aff8c" : "#555",
                    border: "none",
                    borderRadius: "50%",
                    cursor: redoHistory.length > 0 ? "pointer" : "not-allowed",
                    transition: "all 0.2s ease",
                    width: "32px",
                    height: "32px",
                    opacity: redoHistory.length > 0 ? 1 : 0.5
                  }}
                >
                  <Redo2 size={18} />
                </button>

                {/* Skeleton / 3D mesh view toggle (hidden for now; the viewer
                    stays on the skeleton view). To restore, re-add Repeat2 to
                    the lucide-react import at the top of this file.
                <button
                  onClick={() => setShowingSkeletonView(!showingSkeletonView)}
                  title={showingSkeletonView ? "Switch to 3D Mesh view" : "Switch to Skeleton view"}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "center",
                    padding: "8px",
                    background: "#444",
                    color: "#999",
                    border: "none",
                    borderRadius: "50%",
                    cursor: "pointer",
                    transition: "all 0.2s ease",
                    width: "32px",
                    height: "32px"
                  }}
                >
                  <Repeat2 size={18} />
                </button>
                */}
              </div>
            </div>
            {movementNotice && (
              <div style={{
                position: "absolute",
                top: "64px",
                right: "20px",
                color: "#b7ff9a",
                fontSize: "11px",
                lineHeight: "1.3",
                whiteSpace: "pre-line",
                textAlign: "right",
                background: "#0f0f0f",
                border: "1px solid #2a2a2a",
                borderRadius: "6px",
                padding: "6px 8px",
                maxWidth: "220px",
                pointerEvents: "none",
                zIndex: 5
              }}>
                {movementNotice}
              </div>
            )}
            {isChangesBubbleOpen && (
              <div style={{
                position: "absolute",
                top: "64px",
                right: "20px",
                width: "320px",
                maxHeight: "260px",
                overflowY: "auto",
                color: "#f5f5f5",
                fontSize: "11px",
                lineHeight: "1.35",
                textAlign: "left",
                background: "#101010",
                border: "1px solid #3a3a3a",
                borderRadius: "8px",
                padding: "10px",
                zIndex: 7,
                boxShadow: "0 10px 30px rgba(0, 0, 0, 0.45)"
              }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                  <strong style={{ fontSize: "12px" }}>Changes vs Original Pose</strong>
                  <button
                    onClick={() => setIsChangesBubbleOpen(false)}
                    title="Close changes panel"
                    style={{
                      border: "none",
                      background: "transparent",
                      color: "#aaa",
                      cursor: "pointer",
                      fontSize: "12px",
                      padding: 0,
                      display: "flex",
                      alignItems: "center"
                    }}
                  >
                    <X size={14} />
                  </button>
                </div>

                {changesSnapshot.length === 0 ? (
                  <div style={{ color: "#9ca3af" }}>No detected changes for user-modified frames.</div>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                    <div style={{ color: "#9ca3af" }}>Naming: L = Leading side, R = Trailing side.</div>
                    <div style={{ color: "#9ca3af", fontFamily: "monospace" }}>
                      Axis now: +X={directionalSemantics.positiveAxisMeaning.x}, +Y={directionalSemantics.positiveAxisMeaning.y}, +Z={directionalSemantics.positiveAxisMeaning.z}
                    </div>
                    {changesSnapshot.map((frame) => (
                      <div key={`change_frame_${frame.frameIndex}`} style={{ borderTop: "1px solid #222", paddingTop: "6px" }}>
                        <div style={{ color: "#ffd166", fontWeight: 700 }}>
                          Frame {frame.frameIndex + 1} (edited {frame.editCount || 1}x): {frame.changedCount} joint{frame.changedCount === 1 ? "" : "s"} changed
                        </div>
                        {frame.topChanges.map((joint) => (
                          <div key={`${frame.frameIndex}_${joint.jointLabel}`} style={{ color: "#d1d5db" }}>
                            {joint.jointLabel} ({joint.magnitudeCm.toFixed(1)} cm):
                            X {joint.dxCm >= 0 ? "+" : ""}{joint.dxCm.toFixed(1)},
                            Y {joint.dyCm >= 0 ? "+" : ""}{joint.dyCm.toFixed(1)},
                            Z {joint.dzCm >= 0 ? "+" : ""}{joint.dzCm.toFixed(1)}
                          </div>
                        ))}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
            {!isEditMode && showingSkeletonView && hoveredKeypointPopup && (
              <KeypointHoverPopup popup={hoveredKeypointPopup} />
            )}
            {isEditMode && selectedJointPanel && (() => {
              const { jointIndex, label } = selectedJointPanel;
              const curFrame = skeletonFramesRef.current[currentFrameIndex];
              const restFrame = restFramesRef.current[currentFrameIndex];
              const curPos = curFrame?.[jointIndex];
              const restPos = restFrame?.[jointIndex];
              if (!curPos) return null;
              const axisColors = ['#ff6b6b', '#6bde7c', '#6b9fff'];
              const axisLabels = ['X', 'Y', 'Z'];
              return (
                <div style={{
                  position: 'absolute',
                  bottom: '56px',
                  left: '16px',
                  background: 'rgba(10,10,10,0.96)',
                  border: '1px solid #2a2a2a',
                  borderRadius: '8px',
                  padding: '8px 10px',
                  width: '230px',
                  zIndex: 9,
                  boxShadow: '0 4px 20px rgba(0,0,0,0.8)',
                  userSelect: 'none'
                }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
                    <span style={{ color: '#ddd', fontSize: '14px', fontWeight: 700, letterSpacing: '0.3px' }}>⬡ {label}</span>
                    <button
                      onClick={() => setSelectedJointPanel(null)}
                      style={{ background: 'transparent', border: 'none', color: '#666', cursor: 'pointer', fontSize: '14px', lineHeight: 1, padding: '0 2px' }}
                      title="Close"
                    >×</button>
                  </div>
                  {axisLabels.map((axis, i) => {
                    const cur = curPos[i] ?? 0;
                    const orig = restPos?.[i] ?? 0;
                    const deltaCm = (cur - orig) * 100;
                    return (
                      <div key={axis} style={{ display: 'flex', alignItems: 'center', gap: '5px', marginBottom: '4px' }}>
                        <span style={{ color: axisColors[i], fontSize: '14px', fontWeight: 700, width: '10px', flexShrink: 0 }}>{axis}</span>
                        <input
                          key={`jp-${jointIndex}-${i}-${editedVersion}-${currentFrameIndex}`}
                          type="number"
                          defaultValue={cur.toFixed(4)}
                          step={0.001}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter') e.target.blur();
                            if (e.key === 'Escape') {
                              e.target.value = (skeletonFramesRef.current[currentFrameIndex]?.[jointIndex]?.[i] ?? 0).toFixed(4);
                              e.target.blur();
                            }
                          }}
                          onBlur={(e) => {
                            const val = parseFloat(e.target.value);
                            if (!Number.isFinite(val)) return;
                            const frames = skeletonFramesRef.current;
                            if (frames[currentFrameIndex]?.[jointIndex]) {
                              if (saveToUndoHistoryRef.current) saveToUndoHistoryRef.current();
                              frames[currentFrameIndex][jointIndex][i] = val;
                              recordUserModifiedFrame(currentFrameIndex);
                              setEditedVersion((v) => v + 1);
                            }
                          }}
                          style={{
                            flex: 1,
                            background: '#1a1a1a',
                            border: `1px solid ${axisColors[i]}44`,
                            borderRadius: '4px',
                            color: '#eee',
                            fontSize: '14px',
                            padding: '2px 5px',
                            fontFamily: 'monospace',
                            outline: 'none',
                            minWidth: 0
                          }}
                        />
                        <span style={{
                          color: Math.abs(deltaCm) < 0.05 ? '#555' : deltaCm > 0 ? '#4ade80' : '#f87171',
                          fontSize: '13px',
                          width: '52px',
                          textAlign: 'right',
                          flexShrink: 0,
                          fontFamily: 'monospace'
                        }}>
                          {deltaCm >= 0 ? '+' : ''}{deltaCm.toFixed(1)}cm
                        </span>
                      </div>
                    );
                  })}
                  <div style={{ marginTop: '6px', borderTop: '1px solid #1e1e1e', paddingTop: '5px', display: 'flex', justifyContent: 'space-between' }}>
                    <span style={{ color: '#555', fontSize: '9px' }}>Enter/blur to apply · Esc to cancel</span>
                    <button
                      onClick={() => {
                        const frames = skeletonFramesRef.current;
                        const restFrames = restFramesRef.current;
                        if (frames[currentFrameIndex]?.[jointIndex] && restFrames[currentFrameIndex]?.[jointIndex]) {
                          if (saveToUndoHistoryRef.current) saveToUndoHistoryRef.current();
                          frames[currentFrameIndex][jointIndex][0] = restFrames[currentFrameIndex][jointIndex][0];
                          frames[currentFrameIndex][jointIndex][1] = restFrames[currentFrameIndex][jointIndex][1];
                          frames[currentFrameIndex][jointIndex][2] = restFrames[currentFrameIndex][jointIndex][2];
                          recordUserModifiedFrame(currentFrameIndex);
                          setEditedVersion((v) => v + 1);
                        }
                      }}
                      style={{ background: 'transparent', border: '1px solid #333', borderRadius: '3px', color: '#888', cursor: 'pointer', fontSize: '9px', padding: '1px 5px' }}
                      title="Reset this joint to original position"
                    >Reset</button>
                  </div>
                </div>
              );
            })()}
            <div ref={skeletonContainerRef} style={{ width: "100%", flex: 1, minHeight: 0, background: "#0a0a0a", borderRadius: "8px", overflow: "hidden", cursor: isDraggingRef.current ? 'grabbing' : 'grab', display: showingSkeletonView ? 'block' : 'none', visibility: meshReady ? "visible" : "hidden" }} />
            <div ref={meshContainerRef} style={{ width: "100%", flex: 1, minHeight: 0, background: "#0a0a0a", borderRadius: "8px", overflow: "hidden", cursor: isDraggingRef.current ? 'grabbing' : 'grab', display: showingSkeletonView ? 'none' : 'block', visibility: meshReady ? "visible" : "hidden" }} />
            {!meshReady && (
              <div style={{ position: "absolute", inset: "56px 16px 56px 16px", display: "flex", alignItems: "center", justifyContent: "center", color: "#888", fontSize: "14px", pointerEvents: "none" }}>
                Loading frames and models...
              </div>
            )}

            <div style={{ display: "flex", justifyContent: "flex-end", flexWrap: "wrap", gap: "6px", flexShrink: 0 }}>
              <button
                onClick={() => {
                  const defaultName = `${shot || "Shot"} ${new Date().toLocaleString()}`;
                  setSequenceName(defaultName);
                  setIsSaveDialogOpen(true);
                }}
                title="Save current pose sequence"
                style={{ ...skeletonActionStyle, background: "#2f5cff", color: "#fff" }}
              >
                Save
              </button>

              <button
                onClick={() => setIsEditMode((prev) => !prev)}
                title={isEditMode ? "Exit edit mode" : "Edit skeleton joints"}
                style={{ ...skeletonActionStyle, background: isEditMode ? "#1aff8c" : "#444", color: isEditMode ? "#000" : "#fff" }}
              >
                {isEditMode ? "Editing" : "Edit"}
              </button>

              <button
                onClick={toggleChangesBubble}
                title="Show skeleton changes versus original pose"
                style={{ ...skeletonActionStyle, background: isChangesBubbleOpen ? "#ffd166" : "#444", color: isChangesBubbleOpen ? "#000" : "#fff" }}
              >
                Show Changes
              </button>

              <button
                onClick={() => setIsChatOpen((prev) => !prev)}
                title={isChatOpen ? "Close chat assistant" : "Open chat assistant for skeleton edits"}
                style={{
                  ...skeletonActionStyle,
                  background: isChatOpen ? "#a855f7" : "#444",
                  color: "#fff",
                  display: "flex",
                  alignItems: "center",
                  gap: "4px"
                }}
              >
                <MessageCircle size={16} />
                Chat
              </button>
            </div>

            {/* Chat Assistant Bubble */}
            {isChatOpen && (
              <div style={{
                position: "absolute",
                right: "calc(100% + 8px)",
                top: 0,
                width: "min(380px, 40vw)",
                maxHeight: "min(500px, calc(100vh - 120px))",
                background: "#1a1a1a",
                border: "2px solid #444",
                borderRadius: "16px",
                boxShadow: "0 8px 32px rgba(0,0,0,0.5)",
                display: "flex",
                flexDirection: "column",
                overflow: "hidden",
                zIndex: 100,
                transformOrigin: "top right"
              }}>
                {/* Chat Header */}
                <div style={{
                  padding: "12px 16px",
                  background: "linear-gradient(135deg, #a855f7, #6366f1)",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center"
                }}>
                  <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
                    <MessageCircle size={18} />
                    <span style={{ fontWeight: 700, fontSize: "14px" }}>Skeleton Edit Assistant</span>
                  </div>
                  <button
                    onClick={() => setIsChatOpen(false)}
                    style={{
                      background: "transparent",
                      border: "none",
                      cursor: "pointer",
                      color: "#fff",
                      padding: "4px",
                      display: "flex",
                      alignItems: "center"
                    }}
                  >
                    <X size={18} />
                  </button>
                </div>

                {/* Chat Error */}
                {chatError && (
                  <div style={{
                    padding: "10px 16px",
                    background: "rgba(255, 92, 92, 0.15)",
                    borderBottom: "1px solid rgba(255, 92, 92, 0.3)",
                    fontSize: "12px",
                    color: "#ff5c5c"
                  }}>
                    {chatError}
                  </div>
                )}

                {/* Chat Messages */}
                <div
                  ref={chatContainerRef}
                  style={{
                    flex: 1,
                    overflowY: "auto",
                    padding: "16px",
                    display: "flex",
                    flexDirection: "column",
                    gap: "12px",
                    minHeight: "200px",
                    maxHeight: "300px"
                  }}
                >
                  {chatMessages.length === 0 && (
                    <div style={{ textAlign: "center", color: "#888", fontSize: "13px", padding: "20px" }}>
                      <p style={{ margin: "0 0 8px 0" }}>👋 Hi! I can help you edit the skeleton using natural language.</p>
                      <p style={{ margin: "0 0 6px 0", fontSize: "12px" }}>Use batting-side names: L = Leading, R = Trailing.</p>
                      <p style={{ margin: 0, fontSize: "12px" }}>Try saying: "Raise the L arm by 5cm" or "Move the leading shoulder forward by 2cm"</p>
                    </div>
                  )}
                  {chatMessages.map((msg, idx) => (
                    <div
                      key={idx}
                      style={{
                        alignSelf: msg.role === "user" ? "flex-end" : "flex-start",
                        maxWidth: "85%"
                      }}
                    >
                      <div style={{
                        padding: "10px 14px",
                        borderRadius: msg.role === "user" ? "16px 16px 4px 16px" : "16px 16px 16px 4px",
                        background: msg.role === "user" ? "linear-gradient(135deg, #a855f7, #6366f1)" : "#2a2a2a",
                        color: "#fff",
                        fontSize: "13px",
                        lineHeight: "1.4",
                        whiteSpace: "pre-wrap",
                        wordBreak: "break-word"
                      }}>
                        {msg.content}
                      </div>
                    </div>
                  ))}
                  {isChatLoading && (
                    <div style={{ alignSelf: "flex-start" }}>
                      <div style={{
                        padding: "12px 16px",
                        borderRadius: "16px 16px 16px 4px",
                        background: "#2a2a2a",
                        display: "flex",
                        alignItems: "center",
                        gap: "8px"
                      }}>
                        <Loader2 size={16} style={{ animation: "spin 1s linear infinite" }} />
                        <span style={{ fontSize: "13px", color: "#888" }}>Thinking...</span>
                      </div>
                    </div>
                  )}
                </div>

                {/* Chat Input */}
                <div style={{
                  padding: "12px 16px",
                  borderTop: "1px solid #333",
                  background: "#111"
                }}>
                  <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
                    <button
                      onClick={isListening ? stopVoiceInput : startVoiceInput}
                      title={isListening ? "Stop listening" : "Start voice input"}
                      style={{
                        padding: "10px",
                        background: isListening ? "#ff5c5c" : "#333",
                        color: "#fff",
                        border: "none",
                        borderRadius: "50%",
                        cursor: "pointer",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        animation: isListening ? "pulse 1.5s infinite" : "none"
                      }}
                    >
                      {isListening ? <MicOff size={18} /> : <Mic size={18} />}
                    </button>
                    <input
                      type="text"
                      value={chatInput}
                      onChange={(e) => setChatInput(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && chatInput.trim() && !isChatLoading) {
                          processChatMessage(chatInput.trim());
                          setChatInput("");
                        }
                      }}
                      placeholder={isListening ? "Listening..." : "Type or speak your edit..."}
                      disabled={isChatLoading}
                      style={{
                        flex: 1,
                        padding: "10px 14px",
                        background: "#2a2a2a",
                        border: isListening ? "2px solid #ff5c5c" : "1px solid #444",
                        borderRadius: "24px",
                        color: "#fff",
                        fontSize: "13px",
                        outline: "none"
                      }}
                    />
                    <button
                      onClick={() => {
                        if (chatInput.trim() && !isChatLoading) {
                          processChatMessage(chatInput.trim());
                          setChatInput("");
                        }
                      }}
                      disabled={!chatInput.trim() || isChatLoading}
                      style={{
                        padding: "10px",
                        background: chatInput.trim() && !isChatLoading ? "linear-gradient(135deg, #1aff8c, #b7ff9a)" : "#333",
                        color: chatInput.trim() && !isChatLoading ? "#000" : "#666",
                        border: "none",
                        borderRadius: "50%",
                        cursor: chatInput.trim() && !isChatLoading ? "pointer" : "not-allowed",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center"
                      }}
                    >
                      <Send size={18} />
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div style={panelStyle}>
            <h2 style={panelTitleStyle}>Saved Works</h2>
            {savedSequences.length === 0 ? (
              <p style={{ margin: 0, color: "#999", fontSize: "14px" }}>
                No saved sequences yet.
              </p>
            ) : (
              <div className="analysis-scroll" style={{ display: "flex", flexDirection: "column", gap: "6px", flex: 1, minHeight: 0, overflowY: "auto", paddingRight: "2px" }}>
                {savedSequences.map((sequence) => (
                  <div
                    key={sequence.id}
                    onClick={() => handleLoadSequence(sequence)}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "8px",
                      padding: "9px 10px",
                      borderRadius: "8px",
                      border: "1px solid #2e2e2e",
                      background: "#111",
                      color: "#eaeaea",
                      cursor: "pointer"
                    }}
                  >
                    <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: "4px", minWidth: 0, flex: 1 }}>
                      <span title={sequence.name} style={{ fontSize: "14px", fontWeight: 700, color: "#fff", maxWidth: "100%", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{sequence.name}</span>
                      <span style={{ fontSize: "12px", color: "#a6a6a6" }}>
                        {formatSequenceTimestamp(sequence.createdAt)} • {sequence.frameCount || 0} frames
                      </span>
                    </div>
                    <button
                      onClick={(event) => {
                        event.stopPropagation();
                        handleDeleteSequence(sequence.id);
                      }}
                      title="Delete saved sequence"
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        width: "30px",
                        height: "30px",
                        borderRadius: "6px",
                        border: "1px solid #3a3a3a",
                        background: "#1a1a1a",
                        color: "#ff6b6b",
                        cursor: "pointer",
                        flexShrink: 0
                      }}
                    >
                      <Trash2 size={16} />
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>

      {!hasAnalyzed && (
        <p style={{ margin: "16px 0 0 0", textAlign: "center", color: "#9fb0a6", fontSize: "16px" }}>
          Click the <strong style={{ color: "#b7ff9a" }}>Analyze</strong> button in Video Details to start working on the shot.
        </p>
      )}

      {showMetrics && (
        <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0, overflow: "hidden" }}>
          <div style={{ display: "flex", flexDirection: "column", flex: 1, minHeight: 0 }}>
            <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr) minmax(0, 1fr)", gap: "12px", flex: 1, minHeight: 0 }}>
              {/* Upper Body Metrics */}
              <div
                style={{
                  background: "#111",
                  border: "2px solid #333",
                  borderRadius: "12px",
                  padding: "10px 12px 12px",
                  overflow: "hidden",
                  display: "flex",
                  flexDirection: "column",
                  minHeight: 0,
                  minWidth: 0
                }}
              >
                <h3 style={{ textAlign: "center", margin: "0 0 8px 0", fontSize: "17px", flexShrink: 0 }}>
                  Upper Body Metrics
                </h3>

                {!upperBodyMetrics && (
                  <p style={{ color: "#777", textAlign: "center" }}>
                    Move slider to analyze shot
                  </p>
                )}

                {upperBodyMetrics && (
                  <div className="metric-scroll-row" style={getMetricGridStyle(upperGridItemCount)}>
                    {UPPER_BODY_CONFIG.map((param) => {
                      const override = builtInMetricOverrides[param.key] || null;
                      const value = upperBodyMetrics[param.key];
                      const grade = classifyMetric(param.classifyKey, value);
                      const series = allFramesUpperMetrics.map((m) => m[param.key]);
                      const baselineSeries = baselineUpperMetrics.map((m) => m[param.key]);
                      const suggestion = withNaturalSuggestionText(buildMetricSuggestion(param.key, series, value, grade));
                      const displayParam = override?.label
                        ? { ...param, label: override.label }
                        : param;
                      const displayDescription = override?.description || METRIC_DESCRIPTIONS[param.descriptionKey];

                      return (
                        <MetricCard
                          key={param.key}
                          param={displayParam}
                          value={`${value.toFixed(2)} ${param.unit}`}
                          grade={grade}
                          isSelected={selectedMetric === param.key}
                          series={series}
                          baselineSeries={baselineSeries}
                          description={displayDescription}
                          ranges={formatMetricRangeDisplay(param.classifyKey, param.unit) || METRIC_RANGES[param.descriptionKey]}
                          onEdit={() => openBuiltInMetricEditDialog(param, "upper")}
                          suggestion={suggestion}
                          onApplySuggestion={applySuggestionToSkeleton}
                        />
                      );
                    })}

                    {/* Custom Upper Body Metrics */}
                    {customUpperMetrics.map((metric) => {
                      const joints = skeletonFramesRef.current?.[currentFrameIndex] ||
                        (jointsData?.[currentFrameIndex] ? extractFrameJoints(jointsData[currentFrameIndex]) : null);
                      const value = computeCustomMetricValue(metric, joints);
                      const series = (skeletonFramesRef.current || []).map((frame) => computeCustomMetricValue(metric, frame));
                      const grade = classifyMetric(metric.key, value);
                      const suggestion = withNaturalSuggestionText(
                        buildCustomMetricSuggestion(metric, series, value, grade, "upper")
                      );

                      return (
                        <CustomMetricCard
                          key={metric.key}
                          metric={metric}
                          value={value}
                          currentIndex={currentFrameIndex}
                          series={series}
                          onDelete={deleteCustomMetric}
                          onEdit={openEditMetricDialog}
                          target="upper"
                          suggestion={suggestion}
                          onApplySuggestion={applySuggestionToSkeleton}
                        />
                      );
                    })}

                    {/* Add Metric Card */}
                    <AddMetricCard onClick={() => openAddMetricDialog("upper")} />
                  </div>
                )}
              </div>

              {/* Lower Body Metrics */}
              <div
                style={{
                  background: "#111",
                  border: "2px solid #333",
                  borderRadius: "12px",
                  padding: "10px 12px 12px",
                  overflow: "hidden",
                  display: "flex",
                  flexDirection: "column",
                  minHeight: 0,
                  minWidth: 0
                }}
              >
                <h3 style={{ textAlign: "center", margin: "0 0 8px 0", fontSize: "17px", flexShrink: 0 }}>
                  Lower Body Metrics
                </h3>

                {!lowerBodyMetrics && (
                  <p style={{ color: "#777", textAlign: "center" }}>
                    Move slider to analyze shot
                  </p>
                )}

                {lowerBodyMetrics && (
                  <div className="metric-scroll-row" style={getMetricGridStyle(lowerGridItemCount)}>
                    {LOWER_BODY_CONFIG.map((param) => {
                      const override = builtInMetricOverrides[param.key] || null;
                      const value = lowerBodyMetrics[param.key];
                      const grade = classifyMetric(param.classifyKey, value);
                      const series = allFramesLowerMetrics.map((m) => m[param.key]);
                      const baselineSeries = baselineLowerMetrics.map((m) => m[param.key]);
                      const suggestion = withNaturalSuggestionText(buildMetricSuggestion(param.key, series, value, grade));
                      const displayParam = override?.label
                        ? { ...param, label: override.label }
                        : param;
                      const displayDescription = override?.description || METRIC_DESCRIPTIONS[param.descriptionKey];

                      return (
                        <MetricCard
                          key={param.key}
                          param={displayParam}
                          value={`${value.toFixed(2)} ${param.unit}`}
                          grade={grade}
                          isSelected={selectedMetric === param.key}
                          series={series}
                          baselineSeries={baselineSeries}
                          description={displayDescription}
                          ranges={formatMetricRangeDisplay(param.classifyKey, param.unit) || METRIC_RANGES[param.descriptionKey]}
                          onEdit={() => openBuiltInMetricEditDialog(param, "lower")}
                          suggestion={suggestion}
                          onApplySuggestion={applySuggestionToSkeleton}
                        />
                      );
                    })}

                    {/* Custom Lower Body Metrics */}
                    {customLowerMetrics.map((metric) => {
                      const joints = skeletonFramesRef.current?.[currentFrameIndex] ||
                        (jointsData?.[currentFrameIndex] ? extractFrameJoints(jointsData[currentFrameIndex]) : null);
                      const value = computeCustomMetricValue(metric, joints);
                      const series = (skeletonFramesRef.current || []).map((frame) => computeCustomMetricValue(metric, frame));
                      const grade = classifyMetric(metric.key, value);
                      const suggestion = withNaturalSuggestionText(
                        buildCustomMetricSuggestion(metric, series, value, grade, "lower")
                      );

                      return (
                        <CustomMetricCard
                          key={metric.key}
                          metric={metric}
                          value={value}
                          currentIndex={currentFrameIndex}
                          series={series}
                          onDelete={deleteCustomMetric}
                          onEdit={openEditMetricDialog}
                          target="lower"
                          suggestion={suggestion}
                          onApplySuggestion={applySuggestionToSkeleton}
                        />
                      );
                    })}

                    {/* Add Metric Card */}
                    <AddMetricCard onClick={() => openAddMetricDialog("lower")} />
                  </div>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {isSaveDialogOpen && (
        <div
          onClick={() => {
            if (!isSavingSequence) {
              setIsSaveDialogOpen(false);
            }
          }}
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0,0,0,0.65)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 1000
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: "min(460px, calc(100vw - 40px))",
              background: "#161616",
              border: "1px solid #303030",
              borderRadius: "12px",
              padding: "16px",
              display: "flex",
              flexDirection: "column",
              gap: "12px"
            }}
          >
            <h3 style={{ margin: 0, color: "#fff" }}>Save Sequence</h3>
            <label style={{ fontSize: "13px", color: "#bdbdbd" }}>
              Sequence name
            </label>
            <input
              value={sequenceName}
              onChange={(e) => setSequenceName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  handleSaveSequence();
                } else if (e.key === "Escape" && !isSavingSequence) {
                  setIsSaveDialogOpen(false);
                }
              }}
              autoFocus
              placeholder="e.g. Cover Drive Drill 1"
              style={{
                width: "100%",
                boxSizing: "border-box",
                padding: "10px 12px",
                borderRadius: "8px",
                border: "1px solid #3a3a3a",
                background: "#0e0e0e",
                color: "#fff",
                fontSize: "14px"
              }}
            />
            <div style={{ display: "flex", justifyContent: "flex-end", gap: "8px" }}>
              <button
                onClick={() => setIsSaveDialogOpen(false)}
                disabled={isSavingSequence}
                style={{
                  padding: "8px 12px",
                  borderRadius: "8px",
                  border: "1px solid #3a3a3a",
                  background: "#222",
                  color: "#ddd",
                  cursor: isSavingSequence ? "not-allowed" : "pointer"
                }}
              >
                Cancel
              </button>
              <button
                onClick={handleSaveSequence}
                disabled={isSavingSequence || !sequenceName.trim()}
                style={{
                  padding: "8px 12px",
                  borderRadius: "8px",
                  border: "none",
                  background: "#1aff8c",
                  color: "#000",
                  fontWeight: 700,
                  cursor: isSavingSequence || !sequenceName.trim() ? "not-allowed" : "pointer",
                  opacity: isSavingSequence || !sequenceName.trim() ? 0.6 : 1
                }}
              >
                {isSavingSequence ? "Saving..." : "Save"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Add Metric Dialog */}
      {isAddMetricDialogOpen && (
        <div
          onClick={closeAddMetricDialog}
          style={{
            position: "fixed",
            inset: 0,
            background: "rgba(0,0,0,0.75)",
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 1000
          }}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              width: isBuiltInMetricEdit ? "min(760px, calc(100vw - 40px))" : "min(1180px, calc(100vw - 40px))",
              maxHeight: "calc(100vh - 40px)",
              overflowY: "auto",
              background: "#161616",
              border: "1px solid #303030",
              borderRadius: "12px",
              padding: "20px 24px",
              display: "flex",
              flexDirection: "column",
              gap: "16px",
              fontSize: "15px",
              lineHeight: 1.4
            }}
          >
            <h3 style={{ margin: 0, color: "#fff", fontSize: "22px" }}>
              {editingMetricContext
                ? `${isBuiltInMetricEdit ? "Edit" : "Edit Custom"} ${addMetricTarget === "upper" ? "Upper Body" : "Lower Body"} Metric`
                : `Add Custom ${addMetricTarget === "upper" ? "Upper Body" : "Lower Body"} Metric`}
            </h3>

            <div style={{
              display: "grid",
              gridTemplateColumns: isBuiltInMetricEdit ? "minmax(0, 1fr)" : "minmax(0, 1fr) minmax(0, 1.1fr)",
              gap: "16px 28px",
              alignItems: "start"
            }}>
            <div style={{ display: "flex", flexDirection: "column", gap: "16px", minWidth: 0 }}>
            {/* Name and Description */}
            <div style={{ display: "flex", gap: "16px" }}>
              <div style={{ flex: 1 }}>
                <label style={{ display: "block", fontSize: "15px", color: "#ffffff", marginBottom: "6px" }}>
                  Metric Name *
                </label>
                <input
                  value={newMetricData.name}
                  onChange={(e) => setNewMetricData((prev) => ({ ...prev, name: e.target.value }))}
                  placeholder="e.g. Wrist Angle"
                  style={{
                    width: "100%",
                    boxSizing: "border-box",
                    padding: "8px 10px",
                    borderRadius: "8px",
                    border: "1px solid #3a3a3a",
                    background: "#0e0e0e",
                    color: "#fff",
                    fontSize: "16px"
                  }}
                />
              </div>
              <div style={{ flex: 1 }}>
                <label style={{ display: "block", fontSize: "15px", color: "#ffffff", marginBottom: "6px" }}>
                  Description
                </label>
                <input
                  value={newMetricData.description}
                  onChange={(e) => setNewMetricData((prev) => ({ ...prev, description: e.target.value }))}
                  placeholder="Optional description"
                  style={{
                    width: "100%",
                    boxSizing: "border-box",
                    padding: "8px 10px",
                    borderRadius: "8px",
                    border: "1px solid #3a3a3a",
                    background: "#0e0e0e",
                    color: "#fff",
                    fontSize: "16px"
                  }}
                />
              </div>
            </div>

            {/* Metric Type */}
            {!isBuiltInMetricEdit && (
              <div>
                <label style={{ display: "block", fontSize: "15px", color: "#ffffff", marginBottom: "6px" }}>
                  Metric Type
                </label>
                <div style={{ display: "flex", gap: "12px" }}>
                  <button
                    onClick={() => setNewMetricData((prev) => ({
                      ...prev,
                      type: "angle",
                      selectedPoints: [],
                      ranges: getDefaultCustomMetricRanges("angle")
                    }))}
                    style={{
                      flex: 1,
                      padding: "9px",
                      borderRadius: "8px",
                      border: newMetricData.type === "angle" ? "2px solid #1aff8c" : "1px solid #3a3a3a",
                      background: newMetricData.type === "angle" ? "rgba(26, 255, 140, 0.1)" : "#0e0e0e",
                      color: newMetricData.type === "angle" ? "#1aff8c" : "#888",
                      cursor: "pointer",
                      fontWeight: 600,
                      fontSize: "16px"
                    }}
                  >
                    Angle (3 points)
                  </button>
                  <button
                    onClick={() => setNewMetricData((prev) => ({
                      ...prev,
                      type: "distance",
                      selectedPoints: [],
                      ranges: getDefaultCustomMetricRanges("distance")
                    }))}
                    style={{
                      flex: 1,
                      padding: "9px",
                      borderRadius: "8px",
                      border: newMetricData.type === "distance" ? "2px solid #1aff8c" : "1px solid #3a3a3a",
                      background: newMetricData.type === "distance" ? "rgba(26, 255, 140, 0.1)" : "#0e0e0e",
                      color: newMetricData.type === "distance" ? "#1aff8c" : "#ffffff",
                      cursor: "pointer",
                      fontWeight: 600,
                      fontSize: "16px"
                    }}
                  >
                    Distance (2 points)
                  </button>
                </div>
              </div>
            )}

            {/* Skeleton Point Selection */}
            {!isBuiltInMetricEdit && (
              <div>
                <label style={{ display: "block", fontSize: "15px", color: "#ffffff", marginBottom: "6px" }}>
                  Select Points on Skeleton (click to select/deselect)
                </label>
                <div style={{ display: "flex", alignItems: "flex-start", gap: "16px" }}>
                  <SkeletonPointSelector
                    selectedPoints={newMetricData.selectedPoints}
                    onPointClick={handleSkeletonPointClick}
                    metricType={newMetricData.type}
                    bodyRegion={addMetricTarget}
                  />
                  <div style={{ flex: 1 }}>
                    <div style={{ fontSize: "15px", color: "#ffffff", marginBottom: "10px" }}>
                      {newMetricData.type === "angle"
                        ? "Select 3 points to form an angle. The middle point (2nd selected) will be the vertex."
                        : "Select 2 points to measure the distance between them."}
                    </div>
                    {newMetricData.selectedPoints.length > 0 && (
                      <div style={{ background: "#0e0e0e", padding: "10px", borderRadius: "6px", border: "1px solid #2a2a2a" }}>
                        <div style={{ fontSize: "15px", color: "#ffffff", marginBottom: "6px" }}>Selected Points:</div>
                        {newMetricData.selectedPoints.map((point, idx) => (
                          <div key={point} style={{ fontSize: "15px", color: "#fff", marginBottom: "4px" }}>
                            {idx + 1}. {SKELETON_DISPLAY_POINTS[point]?.label || point}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            )}

            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "16px", minWidth: 0 }}>
            {/* Phase Selection */}
            {!isBuiltInMetricEdit && (
              <div>
                <label style={{ display: "block", fontSize: "15px", color: "#ffffff", marginBottom: "6px" }}>
                  Important Phases (select 1-2 to emphasize, or none/all for equal weight)
                </label>
                <PhaseSelector
                  selectedPhases={newMetricData.phases}
                  onPhaseToggle={handlePhaseToggle}
                />
                <div style={{ fontSize: "15px", color: "#ffffff", marginTop: "6px" }}>
                  {newMetricData.phases.length === 0 || newMetricData.phases.length === 3
                    ? "All phases will be weighted equally in the graph."
                    : `${newMetricData.phases.length} phase(s) selected - the graph will emphasize these phases with thicker lines.`}
                </div>
              </div>
            )}

            {/* Range Definitions with Interactive Slider */}
            <div style={{ minWidth: 0 }}>
              <label style={{ display: "block", fontSize: "15px", color: "#ffffff", marginBottom: "10px" }}>
                Value Ranges (in {newMetricData.type === "angle" ? "degrees" : "meters"})
              </label>

              {/* Single Flexible Gradient Slider */}
              <div style={{
                background: "#0e0e0e",
                padding: "12px 14px",
                borderRadius: "8px",
                border: "1px solid #2a2a2a"
              }}>
                {(() => {
                  const domain = getCustomMetricDomain(newMetricData.type);
                  const safeMinLimit = domain.min;
                  const safeMaxLimit = domain.max;
                  const span = Math.max(0.000001, safeMaxLimit - safeMinLimit);
                  const rangeStep = domain.step;
                  const decimalPlaces = domain.decimals;

                  const toPercent = (value) => ((value - safeMinLimit) / span) * 100;
                  const fromClientX = (clientX) => {
                    const bar = customRangeBarRef.current;
                    if (!bar) return null;
                    const rect = bar.getBoundingClientRect();
                    const pct = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
                    const raw = safeMinLimit + pct * span;
                    const snapped = Math.round(raw / rangeStep) * rangeStep;
                    const bounded = Math.max(safeMinLimit, Math.min(safeMaxLimit, snapped));
                    return Number(bounded.toFixed(decimalPlaces));
                  };

                  const metricType = newMetricData.type === "distance" ? "distance" : "angle";
                  const boundaries = rangesToBoundarySliders(newMetricData.ranges, metricType);
                  const defaultOrder = ["elite", "great", "good", "average"];
                  const gradeOrderRaw = Array.isArray(newMetricData.ranges?.gradeOrder)
                    ? newMetricData.ranges.gradeOrder
                    : defaultOrder;
                  const gradeOrder = gradeOrderRaw
                    .map((key) => (typeof key === "string" ? key.toLowerCase() : ""))
                    .filter((key, idx, arr) => defaultOrder.includes(key) && arr.indexOf(key) === idx);
                  defaultOrder.forEach((key) => {
                    if (!gradeOrder.includes(key)) gradeOrder.push(key);
                  });
                  const gradeKeyToLabel = {
                    elite: "Elite",
                    great: "Great",
                    good: "Good",
                    average: "Average"
                  };
                  const gradeKeyToShort = {
                    elite: "El",
                    great: "Gr",
                    good: "Go",
                    average: "Av"
                  };
                  const gradeColorByKey = {
                    elite: "#1aff8c",
                    great: "#7CFF9E",
                    good: "#FFD166",
                    average: "#FFA500"
                  };

                  const [eliteStart, greatStart, goodStart, averageStart, poorStart] = boundaries;
                  const direction = newMetricData.ranges?.direction === "desc" ? "desc" : "asc";
                  const eliteStartPct = Math.max(0, Math.min(100, toPercent(eliteStart)));
                  const greatStartPct = Math.max(0, Math.min(100, toPercent(greatStart)));
                  const goodStartPct = Math.max(0, Math.min(100, toPercent(goodStart)));
                  const averageStartPct = Math.max(0, Math.min(100, toPercent(averageStart)));
                  const poorStartPct = Math.max(0, Math.min(100, toPercent(poorStart)));
                  const boundarySpecs = [
                    { index: 0, gradeKey: gradeOrder[0], label: gradeKeyToLabel[gradeOrder[0]], short: gradeKeyToShort[gradeOrder[0]], color: gradeColorByKey[gradeOrder[0]], value: eliteStart, pct: eliteStartPct },
                    { index: 1, gradeKey: gradeOrder[1], label: gradeKeyToLabel[gradeOrder[1]], short: gradeKeyToShort[gradeOrder[1]], color: gradeColorByKey[gradeOrder[1]], value: greatStart, pct: greatStartPct },
                    { index: 2, gradeKey: gradeOrder[2], label: gradeKeyToLabel[gradeOrder[2]], short: gradeKeyToShort[gradeOrder[2]], color: gradeColorByKey[gradeOrder[2]], value: goodStart, pct: goodStartPct },
                    { index: 3, gradeKey: gradeOrder[3], label: gradeKeyToLabel[gradeOrder[3]], short: gradeKeyToShort[gradeOrder[3]], color: gradeColorByKey[gradeOrder[3]], value: averageStart, pct: averageStartPct },
                    { index: 4, label: "Right Poor Cutoff", short: "RP", color: "#FF5C5C", value: poorStart, pct: poorStartPct }
                  ];
                  const sortedBoundaries = [...boundaries].sort((a, b) => a - b);
                  const sortedPcts = sortedBoundaries.map((value) => Math.max(0, Math.min(100, toPercent(value))));
                  const leftToRightGradeOrder = direction === "desc" ? [...gradeOrder].reverse() : gradeOrder;

                  const gradient = `linear-gradient(90deg,
                    #ff5c5c 0%,
                    #ff5c5c ${sortedPcts[0]}%,
                    ${gradeColorByKey[leftToRightGradeOrder[0]]} ${sortedPcts[0]}%,
                    ${gradeColorByKey[leftToRightGradeOrder[0]]} ${sortedPcts[1]}%,
                    ${gradeColorByKey[leftToRightGradeOrder[1]]} ${sortedPcts[1]}%,
                    ${gradeColorByKey[leftToRightGradeOrder[1]]} ${sortedPcts[2]}%,
                    ${gradeColorByKey[leftToRightGradeOrder[2]]} ${sortedPcts[2]}%,
                    ${gradeColorByKey[leftToRightGradeOrder[2]]} ${sortedPcts[3]}%,
                    ${gradeColorByKey[leftToRightGradeOrder[3]]} ${sortedPcts[3]}%,
                    ${gradeColorByKey[leftToRightGradeOrder[3]]} ${sortedPcts[4]}%,
                    #ff5c5c ${sortedPcts[4]}%,
                    #ff5c5c 100%)`;

                  const stopDragging = () => setActiveCustomRangeHandle(null);
                  const continueDragging = (event) => {
                    if (!activeCustomRangeHandle) return;
                    const next = fromClientX(event.clientX);
                    if (next === null) return;
                    updateCustomMetricBoundaryValue(activeCustomRangeHandle.index, next);
                  };

                  return (
                    <>
                      <div style={{ fontSize: "15px", color: "#ffffff", marginBottom: "8px" }}>
                        Set 4 sliders and map each segment to any grade you want. Add one extra slider for the outer Poor cutoff.
                      </div>
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: "6px", marginBottom: "8px" }}>
                        {[0, 1, 2, 3].map((slot) => (
                          <div key={`grade-slot-${slot}`}>
                            <div style={{ fontSize: "14px", color: "#ffffff", marginBottom: "4px" }}>Segment {slot + 1}</div>
                            <select
                              value={gradeOrder[slot]}
                              onChange={(e) => updateCustomGradeOrderAt(slot, e.target.value)}
                              style={{
                                width: "100%",
                                background: "#1c1c1c",
                                color: "#ffffff",
                                border: "1px solid #343434",
                                borderRadius: "6px",
                                fontSize: "15px",
                                padding: "6px 8px"
                              }}
                            >
                              {defaultOrder.map((key) => (
                                <option key={`grade-option-${slot}-${key}`} value={key}>
                                  {gradeKeyToLabel[key]}
                                </option>
                              ))}
                            </select>
                          </div>
                        ))}
                      </div>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "8px" }}>
                        <div style={{ fontSize: "15px", color: "#ffffff" }}>
                          Current direction: {direction === "desc" ? "Reverse" : "Default"}
                        </div>
                        <button
                          type="button"
                          onClick={reverseCustomRangeOrder}
                          style={{
                            padding: "6px 10px",
                            fontSize: "14px",
                            fontWeight: 700,
                            borderRadius: "6px",
                            border: "1px solid #3a3a3a",
                            background: "#1d1d1d",
                            color: "#ffffff",
                            cursor: "pointer"
                          }}
                        >
                          Reverse Grade Order
                        </button>
                      </div>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "13px", color: "#ffffff", marginBottom: "30px", fontFamily: "monospace" }}>
                        <span>{safeMinLimit.toFixed(decimalPlaces)}</span>
                        <span>{safeMaxLimit.toFixed(decimalPlaces)}</span>
                      </div>
                      <div
                        ref={customRangeBarRef}
                        onPointerMove={continueDragging}
                        onPointerUp={stopDragging}
                        onPointerCancel={stopDragging}
                        style={{
                          position: "relative",
                          height: "34px",
                          borderRadius: "8px",
                          border: "1px solid #3a3a3a",
                          background: gradient,
                          overflow: "visible",
                          marginBottom: "34px"
                        }}
                      >
                        {boundarySpecs.map((handle) => {
                          const positionRank = [...boundarySpecs]
                            .sort((x, y) => x.value - y.value || x.index - y.index)
                            .findIndex((spec) => spec.index === handle.index);
                          const tagBelow = positionRank % 2 === 1;
                          return (
                            <React.Fragment key={`boundary-${handle.index}`}>
                              <div
                                style={{
                                  position: "absolute",
                                  left: `${handle.pct}%`,
                                  top: tagBelow ? "calc(100% + 6px)" : "-6px",
                                  transform: tagBelow ? "translate(-50%, 0)" : "translate(-50%, -100%)",
                                  padding: "1px 4px",
                                  borderRadius: "4px",
                                  background: "rgba(8, 8, 8, 0.88)",
                                  border: `1px solid ${handle.color}`,
                                  color: handle.color,
                                  fontSize: "14px",
                                  fontWeight: 700,
                                  lineHeight: 1.2,
                                  fontFamily: "monospace",
                                  pointerEvents: "none",
                                  whiteSpace: "nowrap",
                                  zIndex: activeCustomRangeHandle?.index === handle.index ? 21 : 13
                                }}
                              >
                                {handle.short} {handle.value.toFixed(decimalPlaces)}
                              </div>
                              <div
                                onPointerDown={(event) => {
                                  event.preventDefault();
                                  setActiveCustomRangeHandle({ index: handle.index });
                                  const next = fromClientX(event.clientX);
                                  if (next !== null) {
                                    updateCustomMetricBoundaryValue(handle.index, next);
                                  }
                                }}
                                title={`${handle.label} boundary: ${handle.value.toFixed(decimalPlaces)}`}
                                style={{
                                  position: "absolute",
                                  left: `${handle.pct}%`,
                                  top: "50%",
                                  transform: "translate(-50%, -50%)",
                                  width: "16px",
                                  height: "16px",
                                  borderRadius: "50%",
                                  border: "2px solid #0b0b0b",
                                  background: handle.color,
                                  boxShadow: "0 2px 8px rgba(0,0,0,0.45)",
                                  cursor: "grab",
                                  zIndex: activeCustomRangeHandle?.index === handle.index ? 20 : 12
                                }}
                              />
                            </React.Fragment>
                          );
                        })}
                      </div>

                      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: "8px" }}>
                        {(() => {
                          const leftPoorCutoff = sortedBoundaries[0];
                          const rightPoorCutoff = sortedBoundaries[4];
                          const gradeRangeText = (range) => {
                            const lo = Number(range?.min);
                            const hi = Number(range?.max);
                            if (!Number.isFinite(lo) || !Number.isFinite(hi)) return "-";
                            return `${Math.min(lo, hi).toFixed(decimalPlaces)} - ${Math.max(lo, hi).toFixed(decimalPlaces)}`;
                          };
                          const orderedGradeCards = gradeOrder.map((key) => ({
                            label: gradeKeyToLabel[key],
                            color: gradeColorByKey[key],
                            text: gradeRangeText(newMetricData.ranges?.[key])
                          }));

                          return [
                            { label: "Poor (Low)", color: "#FF5C5C", text: `< ${leftPoorCutoff.toFixed(decimalPlaces)}` },
                            ...orderedGradeCards,
                            { label: "Poor (High)", color: "#FF5C5C", text: `> ${rightPoorCutoff.toFixed(decimalPlaces)}` }
                          ];
                        })().map((item) => (
                          <div
                            key={item.label}
                            style={{
                              background: "#171717",
                              border: "1px solid #2a2a2a",
                              borderRadius: "6px",
                              padding: "6px 8px"
                            }}
                          >
                            <div style={{ fontSize: "13px", color: item.color, fontWeight: 700, marginBottom: "4px" }}>
                              {item.label}
                            </div>
                            <div style={{ fontSize: "13px", color: "#ffffff", fontFamily: "monospace" }}>
                              {item.text}
                            </div>
                          </div>
                        ))}
                      </div>
                    </>
                  );
                })()}
              </div>

              <div style={{ fontSize: "13px", color: "#ffffff", marginTop: "8px" }}>
                Angle metrics use a fixed domain of -180 to 180 degrees. Distance metrics use a fixed domain of 0 to 1 meter. Values outside the outermost sliders are Poor. Segment-to-grade mapping is fully customizable.
              </div>
              {(customRangeError || addMetricRangeError) && (
                <div style={{ fontSize: "13px", color: "#ff8a8a", marginTop: "6px" }}>
                  {customRangeError || addMetricRangeError}
                </div>
              )}
            </div>

            </div>
            </div>

            {/* Actions */}
            <div style={{ display: "flex", justifyContent: "flex-end", gap: "10px", borderTop: "1px solid #262626", paddingTop: "14px" }}>
              <button
                onClick={closeAddMetricDialog}
                style={{
                  padding: "10px 16px",
                  borderRadius: "8px",
                  border: "1px solid #3a3a3a",
                  background: "#222",
                  color: "#ddd",
                  cursor: "pointer",
                  fontSize: "15px"
                }}
              >
                Cancel
              </button>
              <button
                onClick={handleAddMetricSave}
                disabled={
                  !newMetricData.name.trim() ||
                  (!isBuiltInMetricEdit && newMetricData.selectedPoints.length !== (newMetricData.type === "angle" ? 3 : 2)) ||
                  Boolean(addMetricRangeError)
                }
                style={{
                  padding: "10px 20px",
                  borderRadius: "8px",
                  border: "none",
                  background: "#1aff8c",
                  color: "#000",
                  fontWeight: 700,
                  cursor:
                    !newMetricData.name.trim() ||
                      (!isBuiltInMetricEdit && newMetricData.selectedPoints.length !== (newMetricData.type === "angle" ? 3 : 2)) ||
                      Boolean(addMetricRangeError)
                      ? "not-allowed"
                      : "pointer",
                  opacity:
                    !newMetricData.name.trim() ||
                      (!isBuiltInMetricEdit && newMetricData.selectedPoints.length !== (newMetricData.type === "angle" ? 3 : 2)) ||
                      Boolean(addMetricRangeError)
                      ? 0.5
                      : 1,
                  fontSize: "15px"
                }}
              >
                {editingMetricContext ? "Update Metric" : "Add Metric"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
