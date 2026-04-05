import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader";
import { Eye, EyeOff, RotateCw, Repeat2, Trash2, Plus, MessageCircle, Send, Mic, MicOff, X, Loader2, Undo2, Redo2, Pencil } from "lucide-react";
import { ChatGroq } from "@langchain/groq";
import { HumanMessage, AIMessage, SystemMessage } from "@langchain/core/messages";

class OneEuroFilter {
  constructor(freq, minCutoff = 1.0, beta = 0.0, dCutoff = 1.0) {
    this.freq = freq;
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.dCutoff = dCutoff;
    this.x = null;
    this.dx = 0;
    this.lastTime = null;
  }

  alpha(cutoff) {
    const te = 1.0 / this.freq;
    const tau = 1.0 / (2 * Math.PI * cutoff);
    return 1.0 / (1.0 + tau / te);
  }

  filter(value) {
    if (this.x === null) {
      this.x = value;
      return value;
    }

    const dx = (value - this.x) * this.freq;
    const edx = this.dx + this.alpha(this.dCutoff) * (dx - this.dx);
    this.dx = edx;

    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    const result = this.x + this.alpha(cutoff) * (value - this.x);
    this.x = result;
    return result;
  }
}

const readClientEnv = (key) => {
  const value = process.env[key];
  return typeof value === "string" ? value.trim() : "";
};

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

  const getDefaultCustomMetricRanges = (type = "angle") => {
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

  const getCustomMetricDomain = (type = "angle") => (
    type === "distance"
      ? { min: 0, max: 1, step: 0.01, decimals: 2 }
      : { min: -180, max: 180, step: 1, decimals: 0 }
  );

  const getDefaultCustomMetricData = (type = "angle") => ({
    name: "",
    description: "",
    type,
    selectedPoints: [],
    ranges: getDefaultCustomMetricRanges(type),
    phases: []
  });

  // Chat state for skeleton editing assistant
  const [isChatOpen, setIsChatOpen] = useState(false);
  const [chatMessages, setChatMessages] = useState([]);
  const [chatInput, setChatInput] = useState("");
  const [isChatLoading, setIsChatLoading] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [chatError, setChatError] = useState(null);
  const [groqApiKey, setGroqApiKey] = useState(() => {
    const envKey = readClientEnv("REACT_APP_GROQ_API_KEY");
    if (envKey) return envKey;
    try {
      return (localStorage.getItem("groq_api_key") || "").trim();
    } catch {
      return "";
    }
  });
  const [showApiKeyInput, setShowApiKeyInput] = useState(false);
  const [metricSuggestionTextMap, setMetricSuggestionTextMap] = useState({});
  const [metricSuggestionLoadingMap, setMetricSuggestionLoadingMap] = useState({});
  const recognitionRef = useRef(null);
  const chatContainerRef = useRef(null);
  const metricSuggestionInFlightRef = useRef(new Set());

  const meshContainerRef = useRef(null);
  const skeletonContainerRef = useRef(null);
  const skeletonPanelRef = useRef(null);
  const meshWrapperRef = useRef(null);
  const skeletonWrapperRef = useRef(null);
  const meshRendererRef = useRef(null);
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
  const fileInputRef = useRef(null);
  const personLoadRequestRef = useRef(0);
  const customRangeBarRef = useRef(null);
  const selectJointForPanelRef = useRef(null);
  const API = readClientEnv("REACT_APP_NGROK_CHANNEL") || readClientEnv("REACT_APP_API_BASE");
  const savedSequenceStorageKey = `saved_sequences_${person}`;


  useEffect(() => {
    selectedMetricRef.current = selectedMetric;
  }, [selectedMetric]);

  useEffect(() => {
    if (!API) {
      console.error(
        "Missing API base URL. Set REACT_APP_NGROK_CHANNEL or REACT_APP_API_BASE in the project root .env, then restart the dev server."
      );
    }
  }, [API]);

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
  }, [person]);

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

  const cloneFrameSequence = (sequence) =>
    (sequence || []).map((frame) => (
      frame ? frame.map((joint) => [...joint]) : null
    ));

  const normalizeModifiedFrames = (value) => {
    if (!Array.isArray(value)) return [];
    const normalized = [];
    const seen = new Set();

    value.forEach((entry) => {
      let frameIndex = null;
      let editCount = 1;
      let lastEditedAt = Date.now();

      if (Number.isInteger(entry)) {
        frameIndex = entry;
      } else if (entry && typeof entry === "object") {
        frameIndex = Number.isInteger(entry.frameIndex) ? entry.frameIndex : null;
        if (Number.isFinite(entry.editCount) && entry.editCount > 0) {
          editCount = Math.round(entry.editCount);
        }
        if (Number.isFinite(entry.lastEditedAt) && entry.lastEditedAt > 0) {
          lastEditedAt = entry.lastEditedAt;
        }
      }

      if (!Number.isInteger(frameIndex) || frameIndex < 0) return;
      if (seen.has(frameIndex)) return;
      seen.add(frameIndex);
      normalized.push({ frameIndex, editCount, lastEditedAt });
    });

    return normalized.sort((a, b) => b.lastEditedAt - a.lastEditedAt);
  };

  function normalizeSavedSequenceRecord(record) {
    if (!record) return null;
    const id = record.id || record.sequenceId || record._id || `${record.name || "sequence"}_${record.createdAt || Date.now()}`;
    const name = record.name || "Untitled Sequence";
    const createdAt = record.createdAt || new Date().toISOString();
    const framesData = record.frames || record.coordinates || record.joints || [];
    const savedModifiedFrames = normalizeModifiedFrames(
      record.userModifiedFrames || record.modifiedFrames || []
    );
    return {
      id: String(id),
      name,
      createdAt,
      frames: cloneFrameSequence(framesData),
      frameCount: Array.isArray(framesData) ? framesData.length : 0,
      userModifiedFrames: savedModifiedFrames
    };
  }

  function getSavedSequencesFromLocal() {
    try {
      const raw = localStorage.getItem(savedSequenceStorageKey);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed)) return [];
      return parsed
        .map((entry) => normalizeSavedSequenceRecord(entry))
        .filter(Boolean)
        .sort((a, b) => new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime());
    } catch {
      return [];
    }
  }

  function persistSavedSequencesToLocal(list) {
    try {
      localStorage.setItem(savedSequenceStorageKey, JSON.stringify(list));
    } catch (err) {
      console.error("Failed to persist saved sequences locally:", err);
    }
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

  const formatSequenceTimestamp = (isoDate) => {
    const date = new Date(isoDate);
    if (Number.isNaN(date.getTime())) return "Unknown time";
    return date.toLocaleString();
  };

  const loadPeople = useCallback(async () => {
    try {
      const response = await fetch(`${API}/people`, { 
  cache: "no-store",
  headers: {
    'ngrok-skip-browser-warning': 'true'
  }
});
      if (!response.ok) return [];
      const data = await response.json();
      const normalized = Array.isArray(data) ? data : [];
      setPeople(normalized);
      return normalized;
    } catch (err) {
      console.error("Error loading people:", err);
      return [];
    }
  }, [API]);

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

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

  const preloadAssetsForPerson = useCallback(async (pid, frameFiles) => {
    if (!pid || !Array.isArray(frameFiles) || frameFiles.length === 0) return;

    setIsPreloadingAssets(true);
    setLoadingProgress(0);
    clearPersonAssetCache(pid);

    const totalTasks = frameFiles.length * 2;
    let completedTasks = 0;
    const updateProgress = () => {
      completedTasks += 1;
      setLoadingProgress(Math.min(100, Math.round((completedTasks / totalTasks) * 100)));
    };

    try {
      for (let i = 0; i < frameFiles.length; i += 1) {
        const frameFile = frameFiles[i];
        const modelRes = await fetch(`${API}/models/${pid}/${frameFile}`, { 
  cache: "no-store",
  headers: {
    'ngrok-skip-browser-warning': 'true'
  }
});
        if (modelRes.ok) {
          const modelBlob = await modelRes.blob();
          const modelUrl = URL.createObjectURL(modelBlob);
          sessionStorage.setItem(`glb_file_${pid}_${i}`, modelUrl);
        }
        updateProgress();
      }

      for (let i = 0; i < frameFiles.length; i += 1) {
        const frameFile = frameFiles[i];
        const frameImageName = frameFile.replace(".glb", ".jpg");
        
const imageRes = await fetch(`${API}/frames/${frameImageName}`, { 
  cache: "no-store",
  headers: {
    'ngrok-skip-browser-warning': 'true'
  }
});
        if (imageRes.ok) {
          const imageBlob = await imageRes.blob();
          const imageUrl = URL.createObjectURL(imageBlob);
          sessionStorage.setItem(`frame_image_${pid}_${i}`, imageUrl);
        }
        updateProgress();
      }
    } finally {
      setLoadingProgress(100);
      setIsPreloadingAssets(false);
    }
  }, [API]);

  useEffect(() => {
    loadPeople();
  }, [loadPeople]);

  const handleVideoUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setIsUploading(true);
    try {
      const formData = new FormData();
      formData.append("video", file);
      const response = await fetch(`${API}/upload`, {
        method: "POST",
        body: formData
      });
      if (!response.ok) {
        throw new Error("Upload request failed");
      }
      const payload = await response.json().catch(() => ({}));
      const processedPeople = Array.isArray(payload?.people) ? payload.people : [];
      const clearAssetCaches = () => {
        const keysToDelete = [];
        for (let i = 0; i < sessionStorage.length; i += 1) {
          const key = sessionStorage.key(i);
          if (!key) continue;
          if (key.startsWith("glb_file_") || key.startsWith("frame_image_")) {
            keysToDelete.push(key);
          }
        }
        keysToDelete.forEach((key) => sessionStorage.removeItem(key));
      };
      clearAssetCaches();

      if (processedPeople.length > 0) {
        const normalized = [...processedPeople].sort();
        setPeople(normalized);
      }
      await loadPeople();
      setSelectedPerson("");
      setCurrentFrameIndex(0);
      setShowingSkeletonView(true);
    } catch (err) {
      console.error("Upload failed:", err);
      alert("Upload failed. Backend not running.");
    } finally {
      setIsUploading(false);
      event.target.value = "";
    }
  };

  const loadFrameImage = async (index) => {
    try {
      if (frames.length === 0) return;
      const frameFilename = frames[index];
      if (!frameFilename) return;

      const cachedUrl = sessionStorage.getItem(`frame_image_${person}_${index}`);
      if (cachedUrl) {
        setFrameImage(cachedUrl);
        return;
      }

      const frameImageName = frameFilename.replace(".glb", ".jpg");
      const imgRes = await fetch(`${API}/frames/${frameImageName}`, {
  headers: {
    'ngrok-skip-browser-warning': 'true'
  }
});

      if (imgRes.ok) {
        const blob = await imgRes.blob();
        const url = URL.createObjectURL(blob);
        setFrameImage(url);
        sessionStorage.setItem(`frame_image_${person}_${index}`, url);
      }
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
    if (!container) return () => {};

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

  const METRIC_LABELS = {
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

  const createAxisGizmo = () => {
    const group = new THREE.Group();
    const axisMeshes = [];

    const shaftLen = 0.25;
    const coneLen = 0.08;
    const shaftRadius = 0.012;
    const coneRadius = 0.03;

    const shaftGeo = new THREE.CylinderGeometry(shaftRadius, shaftRadius, shaftLen, 12);
    const coneGeo = new THREE.ConeGeometry(coneRadius, coneLen, 12);

    const buildAxis = (color, axis) => {
      const axisGroup = new THREE.Group();
      const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.4, metalness: 0.1 });

      const shaft = new THREE.Mesh(shaftGeo, mat);
      shaft.position.y = shaftLen / 2;
      const cone = new THREE.Mesh(coneGeo, mat);
      cone.position.y = shaftLen + coneLen / 2;

      axisGroup.add(shaft);
      axisGroup.add(cone);

      if (axis === "x") axisGroup.rotation.z = -Math.PI / 2;
      if (axis === "z") axisGroup.rotation.x = Math.PI / 2;

      axisGroup.traverse((node) => {
        if (node.isMesh) {
          node.userData.isAxis = true;
          node.userData.axis = axis;
          axisMeshes.push(node);
        }
      });

      group.add(axisGroup);
    };

    buildAxis(0xff4d4d, "x");
    buildAxis(0x4dff4d, "y");
    buildAxis(0x4d7bff, "z");

    axisMeshesRef.current = axisMeshes;
    return group;
  };

  function createConicalBone(start, end, color = 0xffffff) {
    const direction = new THREE.Vector3().subVectors(end, start);
    const length = direction.length();

    const radiusTop = 0.02;
    const radiusBottom = 0.006;

    const geometry = new THREE.CylinderGeometry(
      radiusBottom,
      radiusTop,
      length,
      12,
      1,
      false
    );

    const material = new THREE.MeshStandardMaterial({
      color,
      roughness: 0.4,
      metalness: 0.1
    });

    const bone = new THREE.Mesh(geometry, material);

    const midpoint = new THREE.Vector3().addVectors(start, end).multiplyScalar(0.5);
    bone.position.copy(midpoint);

    bone.quaternion.setFromUnitVectors(
      new THREE.Vector3(0, 1, 0),
      direction.normalize()
    );

    return bone;
  }

  const KEYPOINT_RADIUS = 0.025;
  const KEYPOINT_DEFAULT_COLOR = 0xd4dde4;
  const KEYPOINT_HIGHLIGHT_COLOR = "#4da3ff";
  const ANNOTATION_PRIMARY_COLOR = "#4da3ff";
  const ANNOTATION_SECONDARY_COLOR = "#8bbdff";
  const ANNOTATION_BONE_COLOR = "#8fa3b0";

  function createKeypoint(position, color = KEYPOINT_DEFAULT_COLOR) {
    const geometry = new THREE.SphereGeometry(KEYPOINT_RADIUS, 20, 20);
    const material = new THREE.MeshStandardMaterial({
      color,
      emissive: color,
      emissiveIntensity: 0.25
    });

    const sphere = new THREE.Mesh(geometry, material);
    sphere.position.copy(position);
    return sphere;
  }

  const extractFrameJoints = (frameData) => {
    let joints = frameData?.pred_joint_coords || frameData?.mhr_joints || frameData?.joints;
    if (!joints || !Array.isArray(joints) || joints.length === 0) return null;
    if (joints.length > 1) joints = joints.slice(1);
    return joints;
  };

  const centerJointsOnPelvis = (joints) => {
    if (!joints || joints.length === 0) return null;
    const pelvis = joints[0];
    if (!pelvis) return joints;
    return joints.map((j) => [j[0] - pelvis[0], j[1] - pelvis[1], j[2] - pelvis[2]]);
  };

  const applyBoneConstraints = (joints, bonePairs, restLengths) => {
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

  const clampScalar = (value, min, max) => Math.max(min, Math.min(max, value));
  const add3 = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
  const sub3 = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const scale3 = (v, s) => [v[0] * s, v[1] * s, v[2] * s];
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross3 = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
  ];
  const norm3 = (v) => Math.sqrt(dot3(v, v));
  const normalize3 = (v) => {
    const len = norm3(v);
    return len < 1e-8 ? null : scale3(v, 1 / len);
  };
  const lerp3 = (a, b, t) => [
    a[0] + (b[0] - a[0]) * t,
    a[1] + (b[1] - a[1]) * t,
    a[2] + (b[2] - a[2]) * t
  ];
  const projectOntoPlane = (v, normal) => {
    const nLenSq = dot3(normal, normal);
    if (nLenSq < 1e-8) return [...v];
    const s = dot3(v, normal) / nLenSq;
    return sub3(v, scale3(normal, s));
  };
  const smoothstep = (t) => {
    const x = clampScalar(t, 0, 1);
    return x * x * (3 - 2 * x);
  };

  const dist3 = (a, b) => {
    const dx = b[0] - a[0];
    const dy = b[1] - a[1];
    const dz = b[2] - a[2];
    return Math.sqrt(dx * dx + dy * dy + dz * dz);
  };

  const solveIKChain = (joints, chain, lengths, target, iterations = 8, tolerance = 1e-4) => {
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

  const enforceHingeConstraint = (joints, restFrame, parentIdx, hingeIdx, childIdx, minDeg, maxDeg) => {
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

  const getContiguousFrameGroups = (indices) => {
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

  const computeBoundaryEaseWeights = (indices, totalFrames, edgeSpan = 4, minBoundaryWeight = 0.35) => {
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

  const computeTemporalGaussianWeights = (frameIndices, centerFrameIdx, sigma = 8, minWeight = 0.06) => {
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
      const renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setSize(width, height);
      renderer.setClearColor(0x1a1a1a);
      meshContainerRef.current.appendChild(renderer.domElement);
      meshRendererRef.current = renderer;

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
        console.log(`📥 GLB file not cached, fetching from API...`);
        const response = await fetch(`${API}/models/${person}/${filename}`, {
          headers: {
            'ngrok-skip-browser-warning': 'true'
          }
        });
        const blob = await response.blob();
        objectURL = URL.createObjectURL(blob);
        sessionStorage.setItem(`glb_file_${person}_${currentFrameIndex}`, objectURL);
      } else {
        console.log(`💾 Using cached GLB file`);
      }

      loader.load(
        objectURL,
        (gltf) => {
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

          const cleanupMouseControls = setupMouseControls(renderer.domElement, true);

          camera.near = size / 100;
          camera.far = size * 100;
          camera.updateProjectionMatrix();
          meshCameraBaseRef.current.set(0, size * 0.6, size * 1.2);
          meshCameraRef.current = camera;
          applySharedCameraZoom();

          // Create overlay canvas for joint annotations
          const overlayCanvas = document.createElement('canvas');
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
              const footIdx  = majorKeypoints.L_Foot;

              const pAnkle = transformAndProject(ankleIdx);
              const pFoot  = transformAndProject(footIdx);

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
            const lElbow   = majorKeypoints.L_Elbow;
            const lWrist   = majorKeypoints.L_Wrist;
            const rShoulder = majorKeypoints.R_Shoulder;
            const rElbow   = majorKeypoints.R_Elbow;

            if (selectedMetric === 'frontElbowAngle') {
              const shoulder = transformAndProject(lShoulder);
              const elbow    = transformAndProject(lElbow);
              const wrist    = transformAndProject(lWrist);
              if (shoulder && elbow && wrist) {
                drawAngleArc(elbow, shoulder, wrist, upperBodyMetrics.frontElbowAngle);
              }

            } else if (selectedMetric === 'trunkInclination') {
              // --- TRUNK INCLINATION ---
              // Draw pelvis→neck bone (solid), a vertical dotted reference line
              // dropping down from the pelvis, then an angle arc between the
              // vertical reference and the trunk bone.
              const pelvisIdx = majorKeypoints.Spine3;
              const neckIdx   = majorKeypoints.Neck;

              const pPelvis = transformAndProject(pelvisIdx);
              const pNeck   = transformAndProject(neckIdx);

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
                const refPoint3D = pelvisPos.clone().add(new THREE.Vector3(0, -5*trunkLen, 0));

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
              const headIdx   = 125;

              const pPelvis = transformAndProject(pelvisIdx);
              const pHead   = transformAndProject(headIdx);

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
                  const leftPt  = pVertRef.x <= pHead.x ? pVertRef : pHead;
                  const rightPt = pVertRef.x <= pHead.x ? pHead   : pVertRef;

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

          let animationId;
          const animate = () => {
            animationId = requestAnimationFrame(animate);
            renderer.render(scene, camera);
            drawAnnotations();
          };
          animate();

          meshCleanupRef.current = () => {
            if (animationId) cancelAnimationFrame(animationId);
            if (cleanupMouseControls) cleanupMouseControls();
            overlayCanvas.remove();
            if (meshCameraRef.current === camera) {
              meshCameraRef.current = null;
            }
            renderer.dispose();
          };
        },
        undefined,
        () => {}
      );
    } catch (err) {
      console.error("Error loading mesh:", err);
    }
  };

  const loadPersonData = useCallback(async (pid) => {
    if (!pid) return;

    const requestId = personLoadRequestRef.current + 1;
    personLoadRequestRef.current = requestId;

    setCurrentFrameIndex(0);
    setFrames([]);
    setJointsData(null);
    setFrameImage(null);
    setIsFramesLoading(true);
    setIsPreloadingAssets(false);
    setLoadingProgress(0);

    const MAX_WAIT_MS = 8 * 60 * 1000;
    const RETRY_MS = 2000;
    const startedAt = Date.now();

    try {
      while (Date.now() - startedAt < MAX_WAIT_MS) {
        if (personLoadRequestRef.current !== requestId) return;
        const [framesRes, jointsRes] = await Promise.all([
  fetch(`${API}/person/${pid}`, { 
    cache: "no-store",
    headers: {
      'ngrok-skip-browser-warning': 'true'
    }
  }),
  fetch(`${API}/person/${pid}/joints`, { 
    cache: "no-store",
    headers: {
      'ngrok-skip-browser-warning': 'true'
    }
  })
]);
        if (!framesRes.ok || !jointsRes.ok) {
          await sleep(RETRY_MS);
          continue;
        }

        const framesList = await framesRes.json();
        const jointsDataLoaded = await jointsRes.json();

        const hasFrames = Array.isArray(framesList) && framesList.length > 0;
        const hasJoints = Array.isArray(jointsDataLoaded) && jointsDataLoaded.length > 0;

        if (hasFrames && hasJoints) {
          await preloadAssetsForPerson(pid, framesList);
          if (personLoadRequestRef.current !== requestId) return;
          setFrames(framesList);
          setJointsData(jointsDataLoaded);
          return;
        }

        await sleep(RETRY_MS);
      }

      console.error(`Timed out waiting for ready outputs for person: ${pid}`);
      if (personLoadRequestRef.current === requestId) {
        setFrames([]);
        setJointsData(null);
      }
    } catch (err) {
      console.error("Error loading data:", err);
      if (personLoadRequestRef.current === requestId) {
        setFrames([]);
        setJointsData(null);
      }
    } finally {
      if (personLoadRequestRef.current === requestId) {
        setIsFramesLoading(false);
      }
    }
  }, [API, preloadAssetsForPerson]);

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

  const vec = (a, b) => [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const norm = (v) => Math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

  const angle3D = (a, b, c) => {
    const ba = vec(b, a);
    const bc = vec(b, c);
    const cosAngle = dot(ba, bc) / (norm(ba) * norm(bc));
    const clampedCos = Math.max(-1, Math.min(1, cosAngle));
    return Math.acos(clampedCos) * 180 / Math.PI;
  };

  const scaleToHeight = (joints, heightCm) => {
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

    return heightCm / anatomicalHeight/2;
  };

  function computeLowerBodyMetrics(joints, prevJoints, heightCm) {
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
  const handednessNormalized =
    typeof handedness === "string" ? handedness.trim().toLowerCase() : "";
  const isLeftHandedRef = handednessNormalized === "left";
  if (isFrontView) {
    refDir = [0, 0, -1];
  } else {
    refDir = isLeftHandedRef ? [-1, 0, 0] : [1, 0, 0];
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
    frontFootOrientation = Math.abs(angle)-180;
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
  const createUpperBodyFilters = () => ({
    frontElbowAngle: new OneEuroFilter(30, 0.5, 0.007),
    trunkInclination: new OneEuroFilter(30, 1.0, 0.01),
    shoulderRotation: new OneEuroFilter(30, 1.0, 0.01)
  });

  function computeUpperBodyMetrics(joints, prevJoints, heightCm, filters = null) {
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

  const getMetricValueFromJoints = (metricKey, joints, prevJoints) => {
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
        const handednessNormalized =
          typeof handedness === "string" ? handedness.trim().toLowerCase() : "";
        const isLeftHandedRef = handednessNormalized === "left";
        const refDir = isFrontView ? [0, 0, -1] : isLeftHandedRef ? [-1, 0, 0] : [1, 0, 0];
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

  const METRIC_CLASSIFICATION_RANGES = {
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

  const toIntervals = (rangeSpec) => {
    if (!rangeSpec) return [];
    if (Array.isArray(rangeSpec[0])) {
      return rangeSpec;
    }
    return [rangeSpec];
  };

  const toNumericInterval = (range) => {
    const min = Number(range?.min);
    const max = Number(range?.max);
    if (!Number.isFinite(min) || !Number.isFinite(max)) return null;
    return min <= max ? [min, max] : [max, min];
  };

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


  const gradeBaseColor = (grade) => {
    switch (grade) {
      case "Elite": return "#1aff8c";
      case "Great": return "#7CFF9E";
      case "Good": return "#FFD166";
      case "Average": return "#FFA500";
      case "Poor": return "#FF5C5C";
      default: return "#666";
    }
  };

  const gradeBgColor = (grade) => {
    const base = gradeBaseColor(grade);
    return `${base}22`;
  };

  const darkenHexColor = (hex, factor = 0.5) => {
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
  }, [currentFrameIndex, frames, jointsData, highlightedJoints]);

  useEffect(() => {
    if (!skeletonContainerRef.current || !jointsData) return;

    skeletonContainerRef.current.innerHTML = "";

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1a1a1a);

    const width = skeletonContainerRef.current.clientWidth;
    const height = skeletonContainerRef.current.clientHeight;

    const camera = new THREE.PerspectiveCamera(60, width / height, 0.1, 1000);
    const renderer = new THREE.WebGLRenderer({ antialias: true });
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

      if (currentFrameIndex === 0) {
        setUpperBodyMetrics(null);
        setLowerBodyMetrics(null);
      } else {
        setUpperBodyMetrics(upperMetrics);
        setLowerBodyMetrics(lowerMetrics);
      }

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
          gizmoGroupRef.current = createAxisGizmo();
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
      overlayCtx.setLineDash( [6, 4]);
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
          const footIdx  = majorKeypoints.L_Foot;

          const pAnkle = transformAndProject(ankleIdx);
          const pFoot  = transformAndProject(footIdx);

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
        const lElbow   = majorKeypoints.L_Elbow;
        const lWrist   = majorKeypoints.L_Wrist;
        const rShoulder = majorKeypoints.R_Shoulder;

        if (selectedMetric === 'frontElbowAngle') {
          const shoulder = transformAndProject(lShoulder);
          const elbow    = transformAndProject(lElbow);
          const wrist    = transformAndProject(lWrist);
          if (shoulder && elbow && wrist) {
            drawAngleArc(elbow, shoulder, wrist, upperMetrics.frontElbowAngle);
          }
        } else if (selectedMetric === 'trunkInclination') {
          // --- TRUNK INCLINATION ---
          const pelvisIdx = majorKeypoints.Spine3;
          const neckIdx   = majorKeypoints.Neck;

          const pPelvis = transformAndProject(pelvisIdx);
          const pNeck   = transformAndProject(neckIdx);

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
            const refPoint3D = pelvisPos.clone().add(new THREE.Vector3(0, -5*trunkLen, 0));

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
          const headIdx   = 125;

          const pPelvis = transformAndProject(pelvisIdx);
          const pHead   = transformAndProject(headIdx);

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
              const leftPt  = pVertRef.x <= pHead.x ? pVertRef : pHead;
              const rightPt = pVertRef.x <= pHead.x ? pHead   : pVertRef;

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

    return () => {
      if (animationId) cancelAnimationFrame(animationId);
      if (cleanupPointerHandlers) cleanupPointerHandlers();
      if (cleanupMouseControls) cleanupMouseControls();
      originalSkeletonGroupRef.current = null;
      if (skeletonCameraRef.current === camera) {
        skeletonCameraRef.current = null;
      }
      overlayCanvas.remove();
      renderer.dispose();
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

  const METRIC_DESCRIPTIONS = {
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

  const METRIC_RANGES = { 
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

  const GRADE_PRIORITY = {
    Poor: 0,
    Average: 1,
    Good: 2,
    Great: 3,
    Elite: 4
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

  // Process chat message with LangChain + Groq
  const processChatMessage = useCallback(async (userMessage) => {
    if (!groqApiKey) {
      setChatError("Please enter your Groq API key to use the chat assistant.");
      setShowApiKeyInput(true);
      return;
    }

    setIsChatLoading(true);
    setChatError(null);

    // Add user message to chat
    const newUserMessage = { role: "user", content: userMessage };
    setChatMessages((prev) => [...prev, newUserMessage]);

    try {
      const chat = new ChatGroq({
        apiKey: groqApiKey,
        model: "llama-3.3-70b-versatile",
        temperature: 0.3,
        maxTokens: 2048
      });

      const skeletonContext = getSkeletonContext();
      const frameMetrics = getFrameByFrameMetrics();
      
      const userHasDirectionalIntent = hasExplicitDirectionalIntent(userMessage);

      const systemPrompt = `You are an expert batting biomechanics coach helping users improve their technique by analyzing body movement.
Your goal is to help users understand what aspects of their technique need improvement and provide simple, actionable guidance that anyone can understand—without requiring technical knowledge.

CURRENT STATE:
- Current frame: ${currentFrameIndex + 1} of ${frames.length}
- Edit propagation: always ON by default (use "all" unless user explicitly asks for frame-limited edits)
- Batsman handedness: ${directionalSemantics.handednessLabel}
- Camera view: ${directionalSemantics.viewLabel}

${skeletonContext}

${frameMetrics}

COMMUNICATION GUIDELINES:
1. Always be user-friendly and non-technical—avoid jargon like "increase shoulder rotation" or "change arm angle"
2. Use clear, observable descriptions instead:
   - Instead of: "Increase shoulder rotation"
   - Say: "Your shoulder line is not rotating enough. Focus on rotating your shoulders more toward the bowler early in your movement"
3. Describe the PROBLEM first (what is happening and why it matters), then SOLUTION (what to focus on)
4. Use everyday movement language: "move more", "hold steady", "rotate", "lean", "extend"
5. Explain the benefit: balance, vision, power generation, accuracy, etc.

BIOMECHANICAL PRIORITIES:
1. Keep edits physically plausible and coordinated across body segments.
2. Prefer small, conservative adjustments over large jumps.
3. Maintain balance and stability (pelvis/head control, avoid unrealistic limb displacement).
4. Respect shot phase intent:
   - preBacklift: setup/posture preparation
   - backliftToContact: downswing and contact mechanics
   - postContact: follow-through

BODY REGIONS (use these plain descriptions instead of metric names):
- Trunk/Core: your upright posture and lean forward angle
- Shoulders: rotation and alignment
- Elbows: bend angle and control
- Head/Eyes: steadiness and position
- Stance: how your feet are positioned
- Legs: movement and flexibility
- Knees: angle and stability
- Hips: rotation and drive

KEYPOINT NAMING CONVENTION (IMPORTANT):
- L_* means Leading side in batting stance.
- R_* means Trailing side in batting stance.
- Do not reinterpret L/R as anatomical left/right.
- If user says "left/right", resolve it using batsman handedness; if ambiguous, prefer L/R names in output.

KEYPOINTS YOU MAY MODIFY:
- Body: pelvis, spine1, spine2, spine3, neck, head
- Arms: l shoulder (leading), r shoulder (trailing), l elbow, r elbow, l wrist, r wrist
- Legs: l hip, r hip, l knee, r knee, l ankle, l foot, r ankle, r foot
- Groups: leading arm, trailing arm, leading leg, trailing leg, front leg, back leg, shoulders, elbows, wrists, hands, knees, ankles, feet, arms, legs, torso, upper body, lower body

AXIS REFERENCE (CONTEXT-AWARE):
- ${directionalSemantics.directionLine}
- Return axis as x/y/z whenever possible.
- If using words like left/right/forward/backward as axis, use this mapping exactly.
- For angle corrections, prefer increase/decrease phrasing over positional words.

EDIT SIZE GUIDELINES:
- Units are meters.
- Typical safe delta per edit: 0.005 to 0.06 m.
- Use >0.08 m only if user explicitly asks for a large correction.
- Prefer fewer, high-impact edits over many noisy edits.

OPTIMIZATION RULE:
- If user explicitly specifies direction (up/down/forward/backward/increase/decrease), follow it.
- If direction is not explicit, choose edit direction that improves metric grades toward Good/Great/Elite.
- Prioritize corrections in the most relevant phase/frames for the requested metric.

FRAME TARGETING RULES:
- Use "current" if user asks for current frame only.
- Use frame ranges/indices when user mentions a phase/problem interval.
- If user says "throughout" or no frame restriction is given, use "all".
- For phase-focused fixes, target compact ranges around problematic frames instead of all frames when possible.

OUTPUT FORMAT (STRICT):
Respond with JSON only:
{
  "explanation": "brief description of what will be adjusted and why (plain language, no technical jargon)",
  "edits": [
    {
      "keypoint": "left elbow",
      "axis": "y",
      "delta": 0.02,
      "preserveDirection": true,
      "frames": "10-20"
    }
  ]
}

OUTPUT RULES:
- Do not include markdown fences.
- Do not include any text outside JSON.
- If request is unclear or unsafe/unrealistic, return:
{"explanation":"I need more information to help. Please describe what part of your movement feels off or what you'd like to improve.","edits":[]}

EXAMPLES:
1) User: "my shoulders aren't rotating enough"
{"explanation":"Increasing shoulder rotation during your overall movement to help you generate more power and stay balanced.","edits":[{"keypoint":"l shoulder","axis":"z","delta":0.02,"frames":"5-20"},{"keypoint":"r shoulder","axis":"z","delta":-0.02,"frames":"5-20"}]}

2) User: "I'm leaning too far back"
{"explanation":"Adjusting your posture to have a slight forward lean instead of leaning back, which helps with balance and seeing the ball better.","edits":[{"keypoint":"spine3","axis":"z","delta":0.025,"frames":[3,4,5,6,7,8,9]}]}

3) User: "my head is moving too much at impact"
{"explanation":"Reducing head movement around contact to help you watch the ball and maintain better balance through the shot.","edits":[{"keypoint":"head","axis":"x","delta":-0.008,"frames":"12-18"},{"keypoint":"head","axis":"z","delta":-0.008,"frames":"12-18"}]}`;

      // Build conversation history for memory
      const messages = [
        new SystemMessage(systemPrompt),
        ...chatMessages.slice(-10).map((msg) => 
          msg.role === "user" ? new HumanMessage(msg.content) : new AIMessage(msg.content)
        ),
        new HumanMessage(userMessage)
      ];

      const response = await chat.invoke(messages);
      const responseContent = response.content;

      // Try to parse the response as JSON
      let parsedResponse;
      try {
        // Extract JSON from response (handle markdown code blocks)
        const jsonMatch = responseContent.match(/```(?:json)?\s*([\s\S]*?)```/) || 
                         responseContent.match(/(\{[\s\S]*\})/);
        const jsonStr = jsonMatch ? jsonMatch[1].trim() : responseContent.trim();
        parsedResponse = JSON.parse(jsonStr);
      } catch (parseErr) {
        // If not JSON, treat as plain text response
        parsedResponse = { explanation: responseContent, edits: [] };
      }
      // Apply edits if any
      console.log("[Editing Agent JSON Output]", JSON.stringify(parsedResponse));
      let resultMessage = parsedResponse.explanation || "I processed your request.";
      
      if (parsedResponse.edits && parsedResponse.edits.length > 0) {
        const editResult = applySkeletonEdits(parsedResponse.edits, {
          autoOrientToBetterGrades: !userHasDirectionalIntent,
          directionalText: userMessage
        });
        resultMessage += `\n\n${editResult.message}`;
      }

      // Add assistant response to chat
      setChatMessages((prev) => [...prev, { role: "assistant", content: resultMessage }]);

    } catch (err) {
      console.error("Chat error:", err);
      let errorMessage = "An error occurred while processing your request.";
      
      if (err.message?.includes("401") || err.message?.includes("Invalid API Key")) {
        errorMessage = "Invalid API key. Please check your Groq API key and try again.";
        setShowApiKeyInput(true);
      } else if (err.message?.includes("429")) {
        errorMessage = "Rate limit exceeded. Please wait a moment and try again.";
      } else if (err.message?.includes("network") || err.message?.includes("fetch")) {
        errorMessage = "Network error. Please check your internet connection.";
      }
      
      setChatError(errorMessage);
      setChatMessages((prev) => [...prev, { role: "assistant", content: `Error: ${errorMessage}` }]);
    } finally {
      setIsChatLoading(false);
    }
  }, [groqApiKey, chatMessages, getSkeletonContext, getFrameByFrameMetrics, applySkeletonEdits, currentFrameIndex, frames.length, directionalSemantics]);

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

  // Save API key to localStorage
  const saveApiKey = useCallback((key) => {
    setGroqApiKey(key);
    localStorage.setItem("groq_api_key", key);
    setShowApiKeyInput(false);
    setChatError(null);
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

  const findAbsoluteMinimumIndex = (series) => {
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

  const findMaximumIndex = (series) => {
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

  const quantile = (values, q) => {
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

  const normalizeSeriesRobust = (series) => {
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

  const buildAbsDeltaSeries = (series) => (
    (series || []).map((v, i, arr) => {
      if (i === 0 || !Number.isFinite(v) || !Number.isFinite(arr[i - 1])) return 0;
      return Math.abs(v - arr[i - 1]);
    })
  );

  const TrendMini = ({
    data,
    baselineData = null,
    width = 200,
    height = 120,
    onSelectFrame,
    currentIndex,
    classifyKey,
    markerIndex,
    contactIndex,
    customPhases = null
  }) => {
    const [hoverIndex, setHoverIndex] = React.useState(null);
    if (!data || data.length === 0) {
      return (
        <div style={{ width, height, background: "#0b0b0b", borderRadius: "6px" }} />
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

    const yTicks = Array.from({ length: 5 }, (_, i) => min + (i * range) / 4);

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
      <svg
        width="100%"
        height={height}
        viewBox={`0 0 ${width} ${height}`}
        preserveAspectRatio="none"
        style={{ display: "block", background: "#0b0b0b", borderRadius: "6px", cursor: "pointer" }}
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
        <text
          x="12"
          y={margins.top + plotHeight / 2}
          transform={`rotate(-90 12 ${margins.top + plotHeight / 2})`}
          textAnchor="middle"
          fontSize="11"
          fill="#9ca3af"
          fontFamily="monospace"
        >
          Value
        </text>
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
    );
  };

  const getMetricGridStyle = (itemCount) => {
    const columns = 3;
    const safeCount = Math.max(1, Number(itemCount) || 1);
    const rowCount = Math.max(1, Math.ceil(safeCount / columns));
    return {
      display: "grid",
      gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
      gridTemplateRows: `repeat(${rowCount}, minmax(248px, 1fr))`,
      alignItems: "stretch",
      alignContent: "stretch",
      gap: "10px",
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
    Previous dynamic backlift-frame logic (commented out for now):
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
    Previous dynamic contact-frame logic (commented out for now):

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

  const GRADE_RANK = {
    Poor: 0,
    Average: 1,
    Good: 2,
    Great: 3,
    Elite: 4
  };

  const IMPORTANT_PHASE_METRICS = {
    trunkInclination: "preBacklift",
    shoulderRotation: "backliftToContact",
    hipRotation: "backliftToContact",
    frontKneeAngle: "backliftToContact"
  };

  const METRIC_UNITS = {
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

  const METRIC_REGION_MAP = {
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

    // Create a generic message without specific numeric directions - let the LLM make it user-friendly
    const direction = value < targetMin ? "improve" : value > targetMax ? "adjust" : "refine";
    const genericText = `Your ${metricName.toLowerCase()} needs improvement in the ${phaseLabel}. This affects your balance and technique effectiveness.`;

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
      text: genericText,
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

    // Create a generic message without specific numeric directions - let the LLM make it user-friendly
    const genericText = `Your ${metricName.toLowerCase()} needs improvement in the ${phaseLabel}. This affects your balance and technique effectiveness.`;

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
      text: genericText,
      buttonLabel: `Apply on F${frameIndex + 1}`
    };
  };

  const ensureTwoParagraphSuggestion = (rawText, fallbackText = "") => {
    const source = String(rawText || fallbackText || "")
      .replace(/\r\n/g, "\n")
      .replace(/[ \t]+/g, " ")
      .replace(/\n{3,}/g, "\n\n")
      .trim();

    if (!source) return "";

    const paragraphs = source
      .split(/\n\s*\n/)
      .map((p) => p.trim())
      .filter(Boolean);

    if (paragraphs.length >= 2) {
      return `${paragraphs[0]}\n\n${paragraphs[1]}`;
    }

    const oneLine = paragraphs[0] || source;
    const sentences = (oneLine.match(/[^.!?]+[.!?]?/g) || [])
      .map((s) => s.trim())
      .filter(Boolean);

    if (sentences.length >= 2) {
      return `${sentences[0]}\n\n${sentences.slice(1).join(" ")}`;
    }

    return oneLine;
  };

  const splitSuggestionSections = (text) => {
    const cleaned = String(text || "")
      .replace(/\r\n/g, "\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();

    if (!cleaned) {
      return { problem: "", suggestion: "" };
    }

    const stripLabel = (value) => String(value || "")
      .replace(/^(problem|issue)\s*:\s*/i, "")
      .replace(/^(suggestion|solution|fix)\s*:\s*/i, "")
      .trim();

    const paragraphs = cleaned
      .split(/\n\s*\n/)
      .map((part) => part.trim())
      .filter(Boolean);

    if (paragraphs.length >= 2) {
      return {
        problem: stripLabel(paragraphs[0]),
        suggestion: stripLabel(paragraphs.slice(1).join(" "))
      };
    }

    const sentences = (cleaned.match(/[^.!?]+[.!?]?/g) || [])
      .map((item) => item.trim())
      .filter(Boolean);

    if (sentences.length >= 2) {
      return {
        problem: stripLabel(sentences[0]),
        suggestion: stripLabel(sentences.slice(1).join(" "))
      };
    }

    return { problem: stripLabel(cleaned), suggestion: "" };
  };

  const generateNaturalSuggestionText = useCallback(async (suggestion) => {
    if (!suggestion) return "";
    if (!groqApiKey) return suggestion.text;

    const systemPrompt = `You are a movement coach generating simple, direct coaching suggestions.

Output Format - 2 paragraphs separated by blank line:

PARAGRAPH 1 (Problem): 1 sentence describing what is wrong. Use simple observation without jargon.
  Example: "Your shoulders are rotating too much during the swing."
  Example: "Your front knee is not bending enough."

PARAGRAPH 2 (Solution): 1 sentence with a generic movement action. Use this exact format: [Body part] [direction/movement]
  Examples: "Try to move your shoulder backward." or "Rotate your hip inward." or "Move forward." or "Lean back."
  - Use simple verbs: move, rotate, lean, extend, bend, keep, hold
  - Use simple directions: forward, backward, inward, outward, up, down, left, right
  - Prescriptive language is allowed and preferred: "Try to...", "Focus on...", "Make sure to..."
  - Be direct and minimal: 40 words maximum

Rules:
- NEVER use technical terms: angles, inclination, rotation metrics, elite ranges, technique
- You may use prescriptive coaching phrases such as "try to", "focus on", "make sure", "you should"
- Return exactly 2 paragraphs with 1 blank line between
- Respect direction context (left/right based on handedness and view)`;

    const metricName = suggestion.metricName || METRIC_LABELS[suggestion.metricKey] || suggestion.metricKey;
    const suggestionUnit = suggestion.unit || METRIC_UNITS[suggestion.metricKey] || "m";
    const unit = suggestionUnit === "deg" || suggestionUnit === "°" ? "degrees" : "meters";
    const region = suggestion.region || METRIC_REGION_MAP[suggestion.metricKey] || "arm";

    const humanPrompt = `Movement instructions:
1) ${suggestion.text}

Context:
- Region: ${region}
- Metric: ${metricName}
- Current value: ${Number.isFinite(suggestion.value) ? suggestion.value.toFixed(2) : "N/A"} ${unit}
- Target value: ${Number.isFinite(suggestion.targetValue) ? suggestion.targetValue.toFixed(2) : "N/A"} ${unit}
- Phase: ${suggestion.phaseLabel}
- Grade: ${suggestion.grade}
- Handedness: ${directionalSemantics.handednessLabel}
- Camera view: ${directionalSemantics.viewLabel}
- Direction mapping: ${directionalSemantics.directionLine}

Return only 2 paragraphs: first problem, second solution.`;

    try {
      const chat = new ChatGroq({
        apiKey: groqApiKey,
        model: "llama-3.3-70b-versatile",
        temperature: 0.2,
        maxTokens: 120
      });

      const response = await chat.invoke([
        new SystemMessage(systemPrompt),
        new HumanMessage(humanPrompt)
      ]);

      const text = String(response?.content || "")
        .replace(/\r\n/g, "\n")
        .replace(/[ \t]+/g, " ")
        .replace(/\n{3,}/g, "\n\n")
        .split("\n")
        .map((line) => line.trim())
        .join("\n")
        .trim();
      return ensureTwoParagraphSuggestion(text, suggestion.text);
    } catch (err) {
      console.error("Failed to generate natural metric suggestion:", err);
      return ensureTwoParagraphSuggestion(suggestion.text, suggestion.text);
    }
  }, [groqApiKey, directionalSemantics]);

  const withNaturalSuggestionText = (suggestion) => {
    if (!suggestion) return null;
    const key = buildSuggestionCacheKey(suggestion);
    if (!key) return suggestion;
    const generated = metricSuggestionTextMap[key];
    const isLoading = !!metricSuggestionLoadingMap[key];
    const resolvedText = generated || (isLoading ? "Generating coaching suggestion..." : suggestion.text);
    return {
      ...suggestion,
      text: ensureTwoParagraphSuggestion(resolvedText, suggestion.text),
      isLoading
    };
  };

  useEffect(() => {
    if (!groqApiKey) return;

    const pending = [];

    const collectSuggestion = (suggestion) => {
      if (!suggestion) return;
      const key = buildSuggestionCacheKey(suggestion);
      if (!key) return;
      if (metricSuggestionTextMap[key]) return;
      if (metricSuggestionInFlightRef.current.has(key)) return;
      metricSuggestionInFlightRef.current.add(key);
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

    pending.forEach(async ({ key, suggestion }) => {
      const naturalText = await generateNaturalSuggestionText(suggestion);
      setMetricSuggestionTextMap((prev) => ({ ...prev, [key]: naturalText }));
      setMetricSuggestionLoadingMap((prev) => ({ ...prev, [key]: false }));
      metricSuggestionInFlightRef.current.delete(key);
    });
  }, [
    groqApiKey,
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

  const applySuggestionToSkeleton = (suggestion) => {
    if (!suggestion || !suggestion.metricKey) return;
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
    const [showTooltip, setShowTooltip] = React.useState(false);
    const [showSuggestionBubble, setShowSuggestionBubble] = React.useState(false);
    const tooltipAnchorRef = useRef(null);
    const suggestionSections = splitSuggestionSections(suggestion?.text);
    const borderColor = gradeBaseColor(grade);
    const bgColor = gradeBgColor(grade);

    return (
      <div
        onClick={() => param.key && handleMetricClick(param.key)}
        style={{
          display: "flex",
          flexDirection: "column",
          gap: "8px",
          padding: "12px 10px",
          borderRadius: "8px",
          background: isSelected ? `${borderColor}44` : bgColor,
          border: `2px solid ${borderColor}`,
          color: "#eaeaea",
          width: "100%",
          minWidth: 0,
          height: "100%",
          minHeight: "248px",
          boxSizing: "border-box",
          cursor: "pointer",
          overflow: "visible"
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", fontSize: "15px", gap: "8px", minWidth: 0 }}>
          <span style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: "6px", minWidth: 0, flex: 1 }}>
            {param.label}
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
                    fontSize: "13px",
                    fontWeight: "bold",
                    cursor: "help"
                  }}
                >
                  ?
                </span>
                {showTooltip && <Tooltip description={description} ranges={ranges} anchorRef={tooltipAnchorRef} />}
              </div>
            )}
          </span>
          <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: "2px", fontWeight: 700, color: borderColor, whiteSpace: "nowrap", flexShrink: 0, textAlign: "left" }}>
            <div style={{ fontSize: "15px" }}>{grade}</div>
            <div style={{ fontSize: "14px", opacity: 0.92 }}>{value}</div>
          </div>
        </div>
        <div style={{ display: "flex", justifyContent: "flex-end", alignItems: "center", gap: "6px", fontWeight: 600, color: borderColor, whiteSpace: "nowrap", flexShrink: 0 }}>
          <button
              onClick={(e) => {
                e.stopPropagation();
                if (onEdit) onEdit();
              }}
              style={{
                background: "rgba(59, 130, 246, 0.2)",
                border: "1px solid rgba(59, 130, 246, 0.45)",
                borderRadius: "6px",
                padding: "4px 6px",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center"
              }}
              title="Edit metric"
            >
              <Pencil size={13} color="#93c5fd" />
            </button>
        </div>
        <TrendMini
          data={series}
          baselineData={baselineSeries}
          width={300}
          height={200}
          onSelectFrame={(frame) => setCurrentFrameIndex(frame)}
          currentIndex={currentFrameIndex}
          classifyKey={param.classifyKey}
          markerIndex={backliftFrameIndex}
          contactIndex={contactFrameIndex}
        />
        {suggestion && (
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              border: "1px solid #2d2d2d",
              background: "rgba(0,0,0,0.22)",
              borderRadius: "8px",
              padding: "8px",
              display: "flex",
              flexDirection: "row",
              alignItems: "flex-start",
              justifyContent: "space-between",
              gap: "8px",
              width: "100%",
              boxSizing: "border-box",
              minHeight: "40px",
              maxHeight: "120px",
              overflow: "visible"
            }}
          >
            <div style={{ position: "relative", flexShrink: 0 }}>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  if (!suggestion.isLoading) {
                    setShowSuggestionBubble((prev) => !prev);
                  }
                }}
                disabled={!!suggestion.isLoading}
                style={{
                  flexShrink: 0,
                  padding: "6px 10px",
                  background: "#3b3b3b",
                  color: "#fff",
                  border: "1px solid #555",
                  borderRadius: "6px",
                  cursor: suggestion.isLoading ? "not-allowed" : "pointer",
                  fontSize: "13px",
                  fontWeight: 700,
                  whiteSpace: "nowrap"
                }}
              >
                {suggestion.isLoading ? "Generating..." : "Show Suggestion"}
              </button>
              {showSuggestionBubble && !suggestion.isLoading && (
                <div
                  onClick={(e) => e.stopPropagation()}
                  style={{
                    position: "absolute",
                    left: "calc(100% + 8px)",
                    top: "50%",
                    transform: "translateY(-50%)",
                    width: "min(380px, 48vw)",
                    maxHeight: "220px",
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
                    zIndex: 50
                  }}
                >
                  <div style={{ fontSize: "13px", fontWeight: 700, color: "#b7ff9a", letterSpacing: "0.3px", marginBottom: "4px" }}>
                    Problem
                  </div>
                  <div style={{ marginBottom: suggestionSections.suggestion ? "8px" : 0, whiteSpace: "pre-line" }}>
                    {suggestionSections.problem || suggestion.text}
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
            <button
              onClick={(e) => {
                e.stopPropagation();
                if (onApplySuggestion) onApplySuggestion(suggestion);
              }}
              style={{
                alignSelf: "center",
                flexShrink: 0,
                padding: "6px 10px",
                background: "#1aff8c",
                color: "#000",
                border: "none",
                borderRadius: "6px",
                cursor: "pointer",
                fontSize: "13px",
                fontWeight: 700
              }}
            >
              {suggestion.buttonLabel}
            </button>
          </div>
        )}
      </div>
    );
  };

  const LOWER_BODY_CONFIG = [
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

  const UPPER_BODY_CONFIG = [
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
  const SKELETON_DISPLAY_POINTS = {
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

  const SKELETON_DISPLAY_BONES = [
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

  const normalizeCustomRangeBoundaries = (boundaries, metricType, preferredDirection = null) => {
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

  const inferGradeOrderFromRanges = (ranges, fallbackOrder = ["elite", "great", "good", "average"]) => {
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

  const rangesToBoundarySliders = (ranges, metricType) => {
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

  const boundarySlidersToRanges = (boundaries, previousRanges, metricType) => {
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

  const validateCustomMetricRanges = (ranges) => {
    const metricType = newMetricData.type === "distance" ? "distance" : "angle";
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

  const computeCustomMetricValue = (metric, joints) => {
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

  const classifyCustomMetric = (metric, value) => {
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
        minHeight: "248px",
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
      <Plus size={36} strokeWidth={1.5} />
      <span style={{ fontSize: "15px", fontWeight: 600 }}>Add Custom Metric</span>
    </div>
  );

  // Define which points belong to which body regions
  const COMMON_POINTS = ["Pelvis", "Spine1", "Spine2", "Spine3"];
  const UPPER_BODY_POINTS = ["Head", "Neck", "L_Shoulder", "L_Elbow", "L_Wrist", "R_Shoulder", "R_Elbow", "R_Wrist"];
  const LOWER_BODY_POINTS = ["L_Hip", "L_Knee", "L_Ankle", "L_Foot", "R_Hip", "R_Knee", "R_Ankle", "R_Foot"];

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
      <div style={{ position: "relative", width: "200px", height: "320px", background: "#0a0a0a", borderRadius: "8px", margin: "0 auto" }}>
        <svg width="200" height="320" viewBox="0 0 200 320">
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
                    fontSize="12"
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
          position: "absolute", 
          bottom: "8px", 
          left: "0", 
          right: "0", 
          textAlign: "center", 
          fontSize: "13px", 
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
                padding: "14px 10px",
                textAlign: "center",
                fontSize: "13px",
                fontWeight: isSelected ? 600 : 400,
                color: isSelected ? "#000" : "#aaa",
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
    const [showTooltip, setShowTooltip] = React.useState(false);
    const [showSuggestionBubble, setShowSuggestionBubble] = React.useState(false);
    const tooltipAnchorRef = useRef(null);
    const suggestionSections = splitSuggestionSections(suggestion?.text);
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
        style={{
          display: "flex",
          flexDirection: "column",
          gap: "8px",
          padding: "12px 10px",
          borderRadius: "8px",
          background: selectedMetric === metric.key ? `${borderColor}44` : bgColor,
          border: `2px solid ${borderColor}`,
          color: "#eaeaea",
          width: "100%",
          minWidth: 0,
          height: "100%",
          minHeight: "248px",
          boxSizing: "border-box",
          cursor: "pointer",
          overflow: "visible"
        }}
      >
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", fontSize: "15px", gap: "8px", minWidth: 0 }}>
          <span style={{ fontWeight: 600, display: "flex", alignItems: "center", gap: "6px", minWidth: 0, flex: 1 }}>
            {metric.label}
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
                  fontSize: "13px",
                  fontWeight: "bold",
                  cursor: "help"
                }}
              >
                ?
              </span>
              {showTooltip && <Tooltip description={tooltipDescription} ranges={customRanges} anchorRef={tooltipAnchorRef} />}
            </div>
          </span>

          <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: "2px", fontWeight: 700, color: borderColor, whiteSpace: "nowrap", flexShrink: 0, textAlign: "left" }}>
            <div style={{ fontSize: "15px" }}>{grade}</div>
            <div style={{ fontSize: "14px", opacity: 0.92 }}>{value !== null ? `${value.toFixed(2)} ${metric.unit}` : "N/A"}</div>
          </div>
        </div>

        <div style={{ display: "flex", justifyContent: "flex-end", alignItems: "center", gap: "6px", fontWeight: 600, color: borderColor, whiteSpace: "nowrap", flexShrink: 0 }}>
            <button
              onClick={(e) => {
                e.stopPropagation();
                if (onEdit) onEdit(metric, target);
              }}
              style={{
                background: "rgba(59, 130, 246, 0.2)",
                border: "1px solid rgba(59, 130, 246, 0.45)",
                borderRadius: "6px",
                padding: "4px 6px",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center"
              }}
              title="Edit metric"
            >
              <Pencil size={13} color="#93c5fd" />
            </button>
            <button
              onClick={(e) => {
                e.stopPropagation();
                onDelete(metric.key, target);
              }}
              style={{
                background: "rgba(255, 92, 92, 0.2)",
                border: "1px solid rgba(255, 92, 92, 0.4)",
                borderRadius: "6px",
                padding: "4px 6px",
                cursor: "pointer",
                display: "flex",
                alignItems: "center",
                justifyContent: "center"
              }}
              title="Delete metric"
            >
              <Trash2 size={14} color="#ff5c5c" />
            </button>
        </div>

        <TrendMini
          data={series}
          width={300}
          height={170}
          onSelectFrame={(frame) => setCurrentFrameIndex(frame)}
          currentIndex={currentIndex}
          classifyKey={metric.key}
          markerIndex={backliftFrameIndex}
          contactIndex={contactFrameIndex}
          customPhases={metric.phases}
        />
        {suggestion && (
          <div
            onClick={(e) => e.stopPropagation()}
            style={{
              border: "1px solid #2d2d2d",
              background: "rgba(0,0,0,0.22)",
              borderRadius: "8px",
              padding: "8px",
              display: "flex",
              flexDirection: "row",
              alignItems: "flex-start",
              justifyContent: "space-between",
              gap: "8px",
              width: "100%",
              boxSizing: "border-box",
              minHeight: "40px",
              maxHeight: "120px",
              overflow: "visible"
            }}
          >
            <div style={{ position: "relative", flexShrink: 0 }}>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  if (!suggestion.isLoading) {
                    setShowSuggestionBubble((prev) => !prev);
                  }
                }}
                disabled={!!suggestion.isLoading}
                style={{
                  flexShrink: 0,
                  padding: "6px 10px",
                  background: "#3b3b3b",
                  color: "#fff",
                  border: "1px solid #555",
                  borderRadius: "6px",
                  fontSize: "13px",
                  fontWeight: 700,
                  cursor: suggestion.isLoading ? "not-allowed" : "pointer",
                  whiteSpace: "nowrap",
                  flexShrink: 0
                }}
              >
                {suggestion.isLoading ? "Generating..." : "Show Suggestion"}
              </button>
              {showSuggestionBubble && !suggestion.isLoading && (
                <div
                  onClick={(e) => e.stopPropagation()}
                  style={{
                    position: "absolute",
                    left: "calc(100% + 8px)",
                    top: "50%",
                    transform: "translateY(-50%)",
                    width: "min(380px, 48vw)",
                    maxHeight: "220px",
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
                    zIndex: 50
                  }}
                >
                  <div style={{ fontSize: "13px", fontWeight: 700, color: "#b7ff9a", letterSpacing: "0.3px", marginBottom: "4px" }}>
                    Problem
                  </div>
                  <div style={{ marginBottom: suggestionSections.suggestion ? "8px" : 0, whiteSpace: "pre-line" }}>
                    {suggestionSections.problem || suggestion.text}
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
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                if (onApplySuggestion) onApplySuggestion(suggestion);
              }}
              disabled={!!suggestion.isLoading}
              style={{
                alignSelf: "center",
                background: suggestion.isLoading ? "#3b3b3b" : "linear-gradient(135deg, #1aff8c, #b7ff9a)",
                color: suggestion.isLoading ? "#999" : "#000",
                border: "none",
                borderRadius: "6px",
                padding: "6px 10px",
                fontSize: "13px",
                fontWeight: 700,
                cursor: suggestion.isLoading ? "not-allowed" : "pointer",
                whiteSpace: "nowrap",
                flexShrink: 0
              }}
            >
              {suggestion.buttonLabel}
            </button>
          </div>
        )}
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
            : `Analyze ${person.toUpperCase()}`;

  return (
    <div style={{ background: "#0a0a0a", height: "100vh", padding: "14px", color: "#b7ff9a", display: "flex", flexDirection: "column", gap: "14px", overflow: "hidden", boxSizing: "border-box" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexShrink: 0 }}>
        <h1 style={{ margin: 0 }}>PoseForge</h1>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "320px 1fr 1fr", gap: "14px", flexShrink: 0 }}>
        <div style={{ background: "#1a1a1a", border: "2px solid #333", borderRadius: "12px", padding: "20px", display: "flex", flexDirection: "column", gap: "12px" }}>
          <h2 style={{ margin: 0, fontSize: "24px" }}>Video Details</h2>

          <button
            onClick={() => fileInputRef.current?.click()}
            disabled={isUploading}
            style={{
              padding: "12px",
              background: isUploading ? "#444" : "linear-gradient(135deg, #1aff8c, #b7ff9a)",
              color: isUploading ? "#999" : "#000",
              border: "none",
              borderRadius: "8px",
              fontWeight: 700,
              cursor: isUploading ? "not-allowed" : "pointer",
              fontSize: "16px"
            }}
          >
            {isUploading ? "Processing..." : "Upload Video"}
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="video/*"
            hidden
            onChange={handleVideoUpload}
          />

          {people.length > 0 && (
            <>
              <div>
                <h3 style={{ margin: "4px 0 8px 0", fontSize: "18px" }}>Persons Detected</h3>
                <div style={{ display: "flex", flexDirection: "column", gap: "8px", maxHeight: "150px", overflowY: "auto", paddingRight: "2px" }}>
                  {people.map((detectedPerson) => (
                    <button
                      key={detectedPerson}
                      onClick={() => {
                        setSelectedPerson(detectedPerson);
                        setShowingSkeletonView(true);
                        loadPersonData(detectedPerson);
                      }}
                      style={{
                        padding: "10px 12px",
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
                      {detectedPerson.toUpperCase()}
                    </button>
                  ))}
                </div>
              </div>

              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "10px" }}>
                <input
                  type="number"
                  placeholder="Height (cm)"
                  value={heightCm}
                  onChange={(e) => setHeightCm(e.target.value)}
                  min="120"
                  max="230"
                  style={{ padding: "10px", background: "#2a2a2a", color: "#fff", border: "1px solid #444", borderRadius: "6px", fontSize: "16px" }}
                />
                <input
                  type="number"
                  placeholder="Weight (kg)"
                  value={weightKg}
                  onChange={(e) => setWeightKg(e.target.value)}
                  min="30"
                  max="150"
                  style={{ padding: "10px", background: "#2a2a2a", color: "#fff", border: "1px solid #444", borderRadius: "6px", fontSize: "16px" }}
                />
              </div>

              <select
                value={handedness}
                onChange={(e) => setSelectedHandedness(e.target.value)}
                style={{ padding: "10px", background: "#2a2a2a", color: "#fff", border: "1px solid #444", borderRadius: "6px", fontSize: "16px" }}
              >
                <option value="">Select batsman handedness</option>
                <option value="Right">Right Handed</option>
                <option value="Left">Left Handed</option>
              </select>

              <select
                value={shot}
                onChange={(e) => setSelectedShot(e.target.value)}
                style={{ padding: "10px", background: "#2a2a2a", color: "#fff", border: "1px solid #444", borderRadius: "6px", fontSize: "16px" }}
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

              <select
                value={selectedView}
                onChange={(e) => setSelectedView(e.target.value)}
                style={{ padding: "10px", background: "#2a2a2a", color: "#fff", border: "1px solid #444", borderRadius: "6px", fontSize: "16px" }}
              >
                <option value="">Select camera view</option>
                <option value="Side">Side View</option>
                <option value="Front">Front View</option>
              </select>

              <button
                onClick={() => {
                  if (!canAnalyze) return;
                  setShowingSkeletonView(true);
                  setHasAnalyzed(true);
                }}
                disabled={!canAnalyze}
                style={{
                  marginTop: "4px",
                  padding: "14px 16px",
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

        <div style={{ background: "#1a1a1a", border: "2px solid #333", borderRadius: "12px", padding: "20px", display: "flex", flexDirection: "column", gap: "15px", position: "relative" }}>
          <h2 style={{ margin: 0 }}>Frame Viewer</h2>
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
          <div style={{ display: "flex", gap: "15px", marginTop: "8px" }}>
            <div style={{ flex: 1, height: "300px", borderRadius: "8px", background: "#000", display: "flex", alignItems: "center", justifyContent: "center", overflow: "hidden" }}>
              {frameViewerReady && frameImage ? (
                <img src={frameImage} alt="Frame" style={{ width: "100%", height: "300px", objectFit: "contain", borderRadius: "8px", background: "#000" }} />
              ) : (
                <div style={{ color: "#888", fontSize: "14px" }}>Loading frames and models...</div>
              )}
            </div>
            
            <div style={{ display: "flex", flexDirection: "column", gap: "8px", justifyContent: "center", visibility: frameViewerReady ? "visible" : "hidden" }}>
              <button 
                onClick={() => setCurrentFrameIndex(0)} 
                title="Go to start"
                style={{ padding: "10px 14px", background: "#444", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontSize: "16px", lineHeight: "1" }}
              >
                ⏮
              </button>
              
              <button 
                onClick={() => setCurrentFrameIndex(Math.max(0, currentFrameIndex - 1))} 
                title="Previous frame"
                style={{ padding: "10px 14px", background: "#444", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontSize: "16px", lineHeight: "1" }}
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
                style={{ padding: "10px 14px", background: isPlaying ? "#1aff8c" : "#444", color: isPlaying ? "#000" : "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontSize: "16px", lineHeight: "1", fontWeight: "bold" }}
              >
                {currentFrameIndex === frames.length - 1 ? "↻" : isPlaying ? "⏸" : "▶"}
              </button>

              <button 
                onClick={() => setCurrentFrameIndex(Math.min(frames.length - 1, currentFrameIndex + 1))} 
                title="Next frame"
                style={{ padding: "10px 14px", background: "#444", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontSize: "16px", lineHeight: "1" }}
              >
                ⏵
              </button>
              
              <button 
                onClick={() => setCurrentFrameIndex(frames.length - 1)} 
                title="Go to end"
                style={{ padding: "10px 14px", background: "#444", color: "#fff", border: "none", borderRadius: "6px", cursor: "pointer", fontSize: "16px", lineHeight: "1" }}
              >
                ⏭
              </button>
            </div>
          </div>
          <label style={{ fontSize: "14px", color: "#aaa", visibility: frameViewerReady ? "visible" : "hidden" }}>Frame {currentFrameIndex + 1} / {frames.length}</label>
          <input type="range" min="0" max={Math.max(0, frames.length - 1)} value={currentFrameIndex} onChange={(e) => setCurrentFrameIndex(Number(e.target.value))} style={{ width: "100%", cursor: "pointer", visibility: frameViewerReady ? "visible" : "hidden" }} />
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "20px" }}>
          <div ref={skeletonPanelRef} style={{ background: "#1a1a1a", border: "2px solid #333", borderRadius: "12px", padding: "20px", display: "flex", flexDirection: "column", gap: "15px", position: "relative" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h2 style={{ margin: 0 }}>{showingSkeletonView ? "Skeleton" : "3D Mesh"}</h2>
              <div style={{ display: "flex", gap: "8px", alignItems: "center" }}>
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
                    width: "36px",
                    height: "36px"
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
                    width: "36px",
                    height: "36px"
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
                    width: "36px",
                    height: "36px",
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
                    width: "36px",
                    height: "36px",
                    opacity: redoHistory.length > 0 ? 1 : 0.5
                  }}
                >
                  <Redo2 size={18} />
                </button>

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
                    width: "36px",
                    height: "36px"
                  }}
                >
                  <Repeat2 size={18} />
                </button>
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
                  bottom: '64px',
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
                    <span style={{ color: '#ddd', fontSize: '11px', fontWeight: 700, letterSpacing: '0.3px' }}>⬡ {label}</span>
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
                        <span style={{ color: axisColors[i], fontSize: '11px', fontWeight: 700, width: '10px', flexShrink: 0 }}>{axis}</span>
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
                            fontSize: '11px',
                            padding: '2px 5px',
                            fontFamily: 'monospace',
                            outline: 'none',
                            minWidth: 0
                          }}
                        />
                        <span style={{
                          color: Math.abs(deltaCm) < 0.05 ? '#555' : deltaCm > 0 ? '#4ade80' : '#f87171',
                          fontSize: '10px',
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
            <div ref={skeletonContainerRef} style={{ width: "100%", height: "320px", background: "#0a0a0a", borderRadius: "8px", overflow: "hidden", cursor: isDraggingRef.current ? 'grabbing' : 'grab', display: showingSkeletonView ? 'block' : 'none', visibility: meshReady ? "visible" : "hidden" }} />
            <div ref={meshContainerRef} style={{ width: "100%", height: "320px", background: "#0a0a0a", borderRadius: "8px", overflow: "hidden", cursor: isDraggingRef.current ? 'grabbing' : 'grab', display: showingSkeletonView ? 'none' : 'block', visibility: meshReady ? "visible" : "hidden" }} />
            {!meshReady && (
              <div style={{ position: "absolute", inset: "68px 20px 20px 20px", display: "flex", alignItems: "center", justifyContent: "center", color: "#888", fontSize: "14px", pointerEvents: "none" }}>
                Loading frames and models...
              </div>
            )}

            <div style={{ position: "absolute", right: "16px", bottom: "16px", display: "flex", gap: "8px" }}>
              <button
                onClick={() => {
                  const defaultName = `${shot || "Shot"} ${new Date().toLocaleString()}`;
                  setSequenceName(defaultName);
                  setIsSaveDialogOpen(true);
                }}
                title="Save current pose sequence"
                style={{
                  padding: "8px 10px",
                  background: "#2f5cff",
                  color: "#fff",
                  border: "none",
                  borderRadius: "8px",
                  cursor: "pointer",
                  fontSize: "14px",
                  fontWeight: 700
                }}
              >
                Save
              </button>

              <button
                onClick={() => setIsEditMode((prev) => !prev)}
                title={isEditMode ? "Exit edit mode" : "Edit skeleton joints"}
                style={{
                  padding: "8px 10px",
                  background: isEditMode ? "#1aff8c" : "#444",
                  color: isEditMode ? "#000" : "#fff",
                  border: "none",
                  borderRadius: "8px",
                  cursor: "pointer",
                  fontSize: "14px",
                  fontWeight: 700
                }}
              >
                {isEditMode ? "Editing" : "Edit"}
              </button>

              <button
                onClick={toggleChangesBubble}
                title="Show skeleton changes versus original pose"
                style={{
                  padding: "8px 10px",
                  background: isChangesBubbleOpen ? "#ffd166" : "#444",
                  color: isChangesBubbleOpen ? "#000" : "#fff",
                  border: "none",
                  borderRadius: "8px",
                  cursor: "pointer",
                  fontSize: "14px",
                  fontWeight: 700,
                  opacity: 1
                }}
              >
                Show Changes
              </button>

              <button
                onClick={() => setIsChatOpen((prev) => !prev)}
                title={isChatOpen ? "Close chat assistant" : "Open chat assistant for skeleton edits"}
                style={{
                  padding: "8px 10px",
                  background: isChatOpen ? "#a855f7" : "#444",
                  color: "#fff",
                  border: "none",
                  borderRadius: "8px",
                  cursor: "pointer",
                  fontSize: "14px",
                  fontWeight: 700,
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
              left: "calc(100% + 8px)",
              bottom: "16px",
              width: "380px",
              maxHeight: "500px",
              background: "#1a1a1a",
              border: "2px solid #444",
              borderRadius: "16px",
              boxShadow: "0 8px 32px rgba(0,0,0,0.5)",
              display: "flex",
              flexDirection: "column",
              overflow: "hidden",
              zIndex: 100,
              transformOrigin: "bottom left"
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

              {/* API Key Input */}
              {showApiKeyInput && (
                <div style={{
                  padding: "12px 16px",
                  background: "#2a2a2a",
                  borderBottom: "1px solid #444"
                }}>
                  <p style={{ margin: "0 0 8px 0", fontSize: "12px", color: "#ccc" }}>
                    Enter your Groq API key to use the chat assistant:
                  </p>
                  <div style={{ display: "flex", gap: "8px" }}>
                    <input
                      type="password"
                      placeholder="gsk_..."
                      value={groqApiKey}
                      onChange={(e) => setGroqApiKey(e.target.value)}
                      style={{
                        flex: 1,
                        padding: "8px 12px",
                        background: "#111",
                        border: "1px solid #444",
                        borderRadius: "6px",
                        color: "#fff",
                        fontSize: "13px"
                      }}
                    />
                    <button
                      onClick={() => saveApiKey(groqApiKey)}
                      disabled={!groqApiKey}
                      style={{
                        padding: "8px 16px",
                        background: groqApiKey ? "#1aff8c" : "#444",
                        color: groqApiKey ? "#000" : "#888",
                        border: "none",
                        borderRadius: "6px",
                        fontWeight: 700,
                        cursor: groqApiKey ? "pointer" : "not-allowed"
                      }}
                    >
                      Save
                    </button>
                  </div>
                  <p style={{ margin: "8px 0 0 0", fontSize: "11px", color: "#888" }}>
                    Get your free API key at <a href="https://console.groq.com" target="_blank" rel="noopener noreferrer" style={{ color: "#a855f7" }}>console.groq.com</a>
                  </p>
                </div>
              )}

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

        <div style={{ background: "#1a1a1a", border: "2px solid #333", borderRadius: "12px", padding: "20px", display: "flex", flexDirection: "column", gap: "15px" }}>
            <h2 style={{ margin: 0, fontSize: "24px" }}>Saved Works</h2>
            {savedSequences.length === 0 ? (
              <p style={{ margin: 0, color: "#999", fontSize: "15px" }}>
                No saved sequences yet.
              </p>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "8px", maxHeight: "430px", overflowY: "auto", paddingRight: "2px" }}>
                {savedSequences.map((sequence) => (
                  <div
                    key={sequence.id}
                    onClick={() => handleLoadSequence(sequence)}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: "10px",
                      padding: "12px 14px",
                      borderRadius: "8px",
                      border: "1px solid #2e2e2e",
                      background: "#111",
                      color: "#eaeaea",
                      cursor: "pointer"
                    }}
                  >
                    <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-start", gap: "4px", minWidth: 0, flex: 1 }}>
                      <span style={{ fontSize: "16px", fontWeight: 700, color: "#fff" }}>{sequence.name}</span>
                      <span style={{ fontSize: "13px", color: "#a6a6a6" }}>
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
                        width: "34px",
                        height: "34px",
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

      {showingSkeletonView && hasAnalyzed && (
      <div
        style={{
          display: "flex",
          flexDirection: "column",
          gap: "12px",
          overflow: "hidden",
          flex: 1,
          minHeight: 0
        }}
      >
        <div style={{ display: "flex", flexDirection: "column", gap: "12px", flex: 1, minHeight: 0 }}>
          <div
            style={{
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              justifyContent: "center",
              gap: "16px 24px",
              padding: "2px 8px 6px 8px",
              flexShrink: 0
            }}
          >
            {[
              { label: "Baseline", isBaseline: true },
              { label: "Elite", color: "#1aff8c" },
              { label: "Great", color: "#7CFF9E" },
              { label: "Good", color: "#FFD166" },
              { label: "Average", color: "#FFA500" },
              { label: "Poor", color: "#FF5C5C" }
            ].map((item) => (
              <div key={item.label} style={{ display: "flex", alignItems: "center", gap: "9px" }}>
                {item.isBaseline ? (
                  <div
                    style={{
                      width: "22px",
                      height: "0px",
                      borderTop: "3px dashed #e5e7eb",
                      opacity: 0.95
                    }}
                  />
                ) : (
                  <div style={{ width: "18px", height: "18px", borderRadius: "4px", backgroundColor: item.color, boxShadow: `0 0 10px ${item.color}66` }} />
                )}
                <div style={{ color: "#fff", fontSize: "16px", fontWeight: 700, letterSpacing: "0.2px" }}>{item.label}</div>
              </div>
            ))}
            <div style={{ width: "1px", height: "20px", background: "#505050", margin: "0 4px" }} />
            <div style={{ display: "flex", alignItems: "center", gap: "9px" }}>
              <div style={{ width: "16px", height: "16px", borderRadius: "50%", backgroundColor: "#a855f7", boxShadow: "0 0 10px rgba(168,85,247,0.55)" }} />
              <div style={{ color: "#fff", fontSize: "16px", fontWeight: 700, letterSpacing: "0.2px" }}>Backlift</div>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: "9px" }}>
              <div style={{ width: "16px", height: "16px", borderRadius: "50%", backgroundColor: "#ec4899", boxShadow: "0 0 10px rgba(236,72,153,0.55)" }} />
              <div style={{ color: "#fff", fontSize: "16px", fontWeight: 700, letterSpacing: "0.2px" }}>Contact</div>
            </div>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px", flex: 1, minHeight: 0 }}>
            {/* Upper Body Metrics */}
            <div
              style={{
                background: "#111",
                border: "2px solid #333",
                borderRadius: "12px",
                padding: "14px",
                overflow: "hidden",
                display: "flex",
                flexDirection: "column",
                minHeight: 0
              }}
            >
              <h3 style={{ textAlign: "center", marginBottom: "8px", flexShrink: 0 }}>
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
                padding: "14px",
                overflow: "hidden",
                display: "flex",
                flexDirection: "column",
                minHeight: 0
              }}
            >
              <h3 style={{ textAlign: "center", marginBottom: "8px", flexShrink: 0 }}>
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
              width: "min(680px, calc(100vw - 40px))",
              maxHeight: "calc(100vh - 80px)",
              overflowY: "auto",
              background: "#161616",
              border: "1px solid #303030",
              borderRadius: "12px",
              padding: "24px",
              display: "flex",
              flexDirection: "column",
              gap: "20px",
              fontSize: "15px",
              lineHeight: 1.5
            }}
          >
            <h3 style={{ margin: 0, color: "#fff", fontSize: "22px" }}>
              {editingMetricContext
                ? `${isBuiltInMetricEdit ? "Edit" : "Edit Custom"} ${addMetricTarget === "upper" ? "Upper Body" : "Lower Body"} Metric`
                : `Add Custom ${addMetricTarget === "upper" ? "Upper Body" : "Lower Body"} Metric`}
            </h3>

            {/* Name and Description */}
            <div style={{ display: "flex", gap: "16px" }}>
              <div style={{ flex: 1 }}>
                <label style={{ display: "block", fontSize: "14px", color: "#aaa", marginBottom: "6px" }}>
                  Metric Name *
                </label>
                <input
                  value={newMetricData.name}
                  onChange={(e) => setNewMetricData((prev) => ({ ...prev, name: e.target.value }))}
                  placeholder="e.g. Wrist Angle"
                  style={{
                    width: "100%",
                    boxSizing: "border-box",
                    padding: "10px 12px",
                    borderRadius: "8px",
                    border: "1px solid #3a3a3a",
                    background: "#0e0e0e",
                    color: "#fff",
                    fontSize: "16px"
                  }}
                />
              </div>
              <div style={{ flex: 1 }}>
                <label style={{ display: "block", fontSize: "14px", color: "#aaa", marginBottom: "6px" }}>
                  Description
                </label>
                <input
                  value={newMetricData.description}
                  onChange={(e) => setNewMetricData((prev) => ({ ...prev, description: e.target.value }))}
                  placeholder="Optional description"
                  style={{
                    width: "100%",
                    boxSizing: "border-box",
                    padding: "10px 12px",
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
              <label style={{ display: "block", fontSize: "14px", color: "#aaa", marginBottom: "6px" }}>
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
                    padding: "12px",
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
                    padding: "12px",
                    borderRadius: "8px",
                    border: newMetricData.type === "distance" ? "2px solid #1aff8c" : "1px solid #3a3a3a",
                    background: newMetricData.type === "distance" ? "rgba(26, 255, 140, 0.1)" : "#0e0e0e",
                    color: newMetricData.type === "distance" ? "#1aff8c" : "#888",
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
              <label style={{ display: "block", fontSize: "14px", color: "#aaa", marginBottom: "6px" }}>
                Select Points on Skeleton (click to select/deselect)
              </label>
              <div style={{ display: "flex", alignItems: "flex-start", gap: "20px" }}>
                <SkeletonPointSelector
                  selectedPoints={newMetricData.selectedPoints}
                  onPointClick={handleSkeletonPointClick}
                  metricType={newMetricData.type}
                  bodyRegion={addMetricTarget}
                />
                <div style={{ flex: 1 }}>
                  <div style={{ fontSize: "14px", color: "#888", marginBottom: "10px" }}>
                    {newMetricData.type === "angle"
                      ? "Select 3 points to form an angle. The middle point (2nd selected) will be the vertex."
                      : "Select 2 points to measure the distance between them."}
                  </div>
                  {newMetricData.selectedPoints.length > 0 && (
                    <div style={{ background: "#0e0e0e", padding: "10px", borderRadius: "6px", border: "1px solid #2a2a2a" }}>
                      <div style={{ fontSize: "14px", color: "#aaa", marginBottom: "6px" }}>Selected Points:</div>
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

            {/* Phase Selection */}
            {!isBuiltInMetricEdit && (
            <div>
              <label style={{ display: "block", fontSize: "14px", color: "#aaa", marginBottom: "6px" }}>
                Important Phases (select 1-2 to emphasize, or none/all for equal weight)
              </label>
              <PhaseSelector
                selectedPhases={newMetricData.phases}
                onPhaseToggle={handlePhaseToggle}
              />
              <div style={{ fontSize: "13px", color: "#666", marginTop: "6px" }}>
                {newMetricData.phases.length === 0 || newMetricData.phases.length === 3
                  ? "All phases will be weighted equally in the graph."
                  : `${newMetricData.phases.length} phase(s) selected - the graph will emphasize these phases with thicker lines.`}
              </div>
            </div>
            )}

            {/* Range Definitions with Interactive Slider */}
            <div>
              <label style={{ display: "block", fontSize: "14px", color: "#aaa", marginBottom: "10px" }}>
                Value Ranges (in {newMetricData.type === "angle" ? "degrees" : "meters"})
              </label>

              {/* Single Flexible Gradient Slider */}
              <div style={{
                background: "#0e0e0e",
                padding: "16px",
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
                      <div style={{ fontSize: "13px", color: "#8b8b8b", marginBottom: "8px" }}>
                        Set 4 sliders and map each segment to any grade you want. Add one extra slider for the outer Poor cutoff.
                      </div>
                      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(0, 1fr))", gap: "6px", marginBottom: "8px" }}>
                        {[0, 1, 2, 3].map((slot) => (
                          <div key={`grade-slot-${slot}`}>
                            <div style={{ fontSize: "12px", color: "#8b8b8b", marginBottom: "4px" }}>Segment {slot + 1}</div>
                            <select
                              value={gradeOrder[slot]}
                              onChange={(e) => updateCustomGradeOrderAt(slot, e.target.value)}
                              style={{
                                width: "100%",
                                background: "#1c1c1c",
                                color: "#dedede",
                                border: "1px solid #343434",
                                borderRadius: "6px",
                                fontSize: "13px",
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
                        <div style={{ fontSize: "13px", color: "#8b8b8b" }}>
                          Current direction: {direction === "desc" ? "Reverse" : "Default"}
                        </div>
                        <button
                          type="button"
                          onClick={reverseCustomRangeOrder}
                          style={{
                            padding: "6px 10px",
                            fontSize: "13px",
                            fontWeight: 700,
                            borderRadius: "6px",
                            border: "1px solid #3a3a3a",
                            background: "#1d1d1d",
                            color: "#d6d6d6",
                            cursor: "pointer"
                          }}
                        >
                          Reverse Grade Order
                        </button>
                      </div>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "13px", color: "#6f6f6f", marginBottom: "8px", fontFamily: "monospace" }}>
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
                          height: "38px",
                          borderRadius: "8px",
                          border: "1px solid #3a3a3a",
                          background: gradient,
                          overflow: "visible",
                          marginBottom: "14px"
                        }}
                      >
                        {boundarySpecs.map((handle) => {
                          return (
                            <React.Fragment key={`boundary-${handle.index}`}>
                              <div
                                style={{
                                  position: "absolute",
                                  left: `${handle.pct}%`,
                                  top: "-8px",
                                  transform: "translate(-50%, -100%)",
                                  padding: "1px 4px",
                                  borderRadius: "4px",
                                  background: "rgba(8, 8, 8, 0.88)",
                                  border: `1px solid ${handle.color}`,
                                  color: handle.color,
                                  fontSize: "11px",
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
                              padding: "8px"
                            }}
                          >
                            <div style={{ fontSize: "13px", color: item.color, fontWeight: 700, marginBottom: "4px" }}>
                              {item.label}
                            </div>
                            <div style={{ fontSize: "13px", color: "#cfcfcf", fontFamily: "monospace" }}>
                              {item.text}
                            </div>
                          </div>
                        ))}
                      </div>
                    </>
                  );
                })()}
              </div>

              <div style={{ fontSize: "13px", color: "#666", marginTop: "8px" }}>
                Angle metrics use a fixed domain of -180 to 180 degrees. Distance metrics use a fixed domain of 0 to 1 meter. Values outside the outermost sliders are Poor. Segment-to-grade mapping is fully customizable.
              </div>
              {(customRangeError || addMetricRangeError) && (
                <div style={{ fontSize: "13px", color: "#ff8a8a", marginTop: "6px" }}>
                  {customRangeError || addMetricRangeError}
                </div>
              )}
            </div>

            {/* Actions */}
            <div style={{ display: "flex", justifyContent: "flex-end", gap: "10px", marginTop: "8px" }}>
              <button
                onClick={closeAddMetricDialog}
                style={{
                  padding: "10px 16px",
                  borderRadius: "8px",
                  border: "1px solid #3a3a3a",
                  background: "#222",
                  color: "#ddd",
                  cursor: "pointer",
                  fontSize: "16px"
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
                  fontSize: "16px"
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
