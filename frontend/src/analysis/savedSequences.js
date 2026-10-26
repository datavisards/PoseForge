// Saved edit sequences: shape normalisation and localStorage persistence.
export const cloneFrameSequence = (sequence) =>
  (sequence || []).map((frame) => (
    frame ? frame.map((joint) => [...joint]) : null
  ));

export const normalizeModifiedFrames = (value) => {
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

export function normalizeSavedSequenceRecord(record) {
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

export function readSavedSequences(storageKey) {
  try {
    const raw = localStorage.getItem(storageKey);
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

export function writeSavedSequences(storageKey, list) {
  try {
    localStorage.setItem(storageKey, JSON.stringify(list));
  } catch (err) {
    console.error("Failed to persist saved sequences locally:", err);
  }
}

export const formatSequenceTimestamp = (isoDate) => {
  const date = new Date(isoDate);
  if (Number.isNaN(date.getTime())) return "Unknown time";
  return date.toLocaleString();
};
