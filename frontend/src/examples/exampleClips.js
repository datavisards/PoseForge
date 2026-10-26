// Pre-saved pose examples served as static files from public/examples, used in
// place of the SAM-3D backend. Each clip directory mirrors the pipeline output:
//
//   public/examples/<dir>/meta.json
//   public/examples/<dir>/frames/frame_%04d.jpg
//   public/examples/<dir>/people/<personId>/frame_%04d.glb
//   public/examples/<dir>/people/<personId>/joints.json

export const EXAMPLE_BASE = `${process.env.PUBLIC_URL || ""}/examples`;

// Directories to offer in the example picker.
export const EXAMPLE_DIRS = ["virat_kohli", "kumar_sangakkara"];

const metaUrl = (dir) => `${EXAMPLE_BASE}/${dir}/meta.json`;

export const exampleFrameImageUrl = (clip, frameName) =>
  `${EXAMPLE_BASE}/${clip.dir}/frames/${frameName}.jpg`;

export const exampleMeshUrl = (clip, glbFileName) =>
  `${EXAMPLE_BASE}/${clip.dir}/people/${clip.personId}/${glbFileName}`;

export const exampleJointsUrl = (clip) =>
  `${EXAMPLE_BASE}/${clip.dir}/people/${clip.personId}/joints.json`;

// Thumbnail for the picker card: the clip's last frame.
export const exampleThumbnailUrl = (clip) =>
  exampleFrameImageUrl(clip, clip.lastFrame);

const normalizeClip = (dir, meta) => ({
  id: meta?.id || dir,
  dir,
  label: meta?.label || dir,
  personId: meta?.personId || "person_000",
  shot: meta?.shot || "",
  handedness: meta?.handedness || "",
  view: meta?.view || "",
  heightCm: meta?.heightCm ?? "",
  weightKg: meta?.weightKg ?? "",
  frameCount: meta?.frameCount ?? 0,
  firstFrame: meta?.firstFrame || "frame_0000",
  lastFrame: meta?.lastFrame || "frame_0000"
});

// Reads every example's meta.json so the picker and the applied settings stay
// driven by the files on disk rather than by hardcoded values.
export const loadExampleCatalog = async () => {
  const clips = await Promise.all(
    EXAMPLE_DIRS.map(async (dir) => {
      try {
        const response = await fetch(metaUrl(dir), { cache: "no-store" });
        if (!response.ok) return null;
        return normalizeClip(dir, await response.json());
      } catch (err) {
        console.error(`Failed to read example metadata for ${dir}:`, err);
        return null;
      }
    })
  );
  return clips.filter(Boolean);
};

// The glb filename for a joints.json entry. The pipeline stores an absolute
// pipeline-side path in `mesh`, so fall back to the frame number.
const meshFileNameForEntry = (entry, index) => {
  const meshPath = typeof entry?.mesh === "string" ? entry.mesh : "";
  const fromPath = meshPath.split("/").pop();
  if (fromPath && fromPath.endsWith(".glb")) return fromPath;
  const frameNumber = Number.isInteger(entry?.frame) ? entry.frame : index;
  return `frame_${String(frameNumber).padStart(4, "0")}.glb`;
};

// Loads a clip's timeline: the per-frame glb list (what the backend's
// GET /person/{pid} returned) and the joints payload (GET /person/{pid}/joints).
export const loadExampleTimeline = async (clip) => {
  const response = await fetch(exampleJointsUrl(clip), { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Example joints data missing (HTTP ${response.status})`);
  }

  const jointsData = await response.json();
  if (!Array.isArray(jointsData) || jointsData.length === 0) {
    throw new Error("Example joints data is empty.");
  }

  const frames = jointsData.map(meshFileNameForEntry);
  return { frames, jointsData };
};

// Points the viewer's asset cache at the static example files. The viewer reads
// these sessionStorage keys before it would fetch anything, so pre-seeding them
// with plain URLs means no mesh or frame request ever leaves the app.
export const seedExampleAssetCache = (clip, personKey, frames) => {
  frames.forEach((glbFileName, index) => {
    const frameName = glbFileName.replace(".glb", "");
    try {
      sessionStorage.setItem(`glb_file_${personKey}_${index}`, exampleMeshUrl(clip, glbFileName));
      sessionStorage.setItem(`frame_image_${personKey}_${index}`, exampleFrameImageUrl(clip, frameName));
    } catch (err) {
      // sessionStorage can be full or blocked; the viewer falls back to
      // resolving the example URL on demand.
      console.error("Failed to seed example asset cache:", err);
    }
  });
};

export const clearExampleAssetCache = (personKey) => {
  if (!personKey) return;
  const keysToDelete = [];
  for (let i = 0; i < sessionStorage.length; i += 1) {
    const key = sessionStorage.key(i);
    if (!key) continue;
    if (key.startsWith(`glb_file_${personKey}_`) || key.startsWith(`frame_image_${personKey}_`)) {
      keysToDelete.push(key);
    }
  }
  keysToDelete.forEach((key) => sessionStorage.removeItem(key));
};
