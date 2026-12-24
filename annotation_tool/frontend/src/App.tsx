import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./App.css";
import { api } from "./api";
import { Login } from "./Login";
import { PolygonEditor, type EditorMode, type PolygonEditorHandle } from "./PolygonEditor";
import { BatchPredictPanel } from "./BatchPredictPanel";
import { TeamPanel } from "./TeamPanel";
import { Tutorial } from "./Tutorial";
import { CocoImportPanel } from "./CocoImportPanel";
import { VideoImportPanel } from "./VideoImportPanel";
import { FolderImportPanel } from "./FolderImportPanel";
import type { Annotation, AuthInfo, DetectorEntry, ImageInfo, ImageStatus, ModelEntry } from "./types";

const PAGE_SIZE = 150;
export const ALL_FOLDERS = "__all__";
export const NO_FOLDER = "__none__";

interface TrackAnchor {
  imageId: number;
  filename: string;
  trackId: number;
  categoryName: string;
  isGarbage: boolean;
  polygon: number[][];
}

function nextTrackId(annotations: Annotation[]): number {
  return annotations.reduce((max, a) => Math.max(max, a.track_id), 0) + 1;
}

function App() {
  const [auth, setAuth] = useState<AuthInfo | null>(() => api.getAuth());
  const [showTutorial, setShowTutorial] = useState(() => {
    const initial = api.getAuth();
    return initial != null && !initial.has_completed_tutorial;
  });
  const [sessionNotice, setSessionNotice] = useState("");
  const [images, setImages] = useState<ImageInfo[]>([]);
  const [categories, setCategories] = useState<string[]>([]);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("current");
  const [detectors, setDetectors] = useState<DetectorEntry[]>([]);
  const [selectedDetectorId, setSelectedDetectorId] = useState<string>("classical");
  const [selectedImageId, setSelectedImageId] = useState<number | null>(null);
  const [annotations, setAnnotations] = useState<Annotation[]>([]);
  const [selectedIndex, setSelectedIndex] = useState<number | null>(null);
  const [hideJunk, setHideJunk] = useState(false);
  const [confidenceThreshold, setConfidenceThreshold] = useState(50);
  // classical classifier's reject cutoff, 0-100%. null = use the
  // validated per-bucket calibration (96.4% on realistic junk); a number
  // overrides ALL buckets uniformly for live experimentation -- 50 is
  // stricter than every calibrated bucket (34/40/28), not a safer default.
  const [rejectThresholdOverride, setRejectThresholdOverride] = useState<number | null>(null);
  const [editorMode, setEditorMode] = useState<EditorMode>("edit");
  const [onlyMine, setOnlyMine] = useState(false);
  const [statusFilter, setStatusFilter] = useState<ImageStatus | "all">("all");
  const [selectedFolder, setSelectedFolder] = useState<string>(ALL_FOLDERS);
  const [searchQuery, setSearchQuery] = useState("");
  const [visibleCount, setVisibleCount] = useState(PAGE_SIZE);
  const [busy, setBusy] = useState(false);
  const [status, setStatus] = useState("");
  const [trackAnchor, setTrackAnchor] = useState<TrackAnchor | null>(null);
  const [collapsedIndices, setCollapsedIndices] = useState<Set<number>>(new Set());
  const [inspectorFilter, setInspectorFilter] = useState<"all" | "unclassified" | "junk">("all");
  const [leftPanelOpen, setLeftPanelOpen] = useState(true);
  const [rightPanelOpen, setRightPanelOpen] = useState(true);
  const [frameInputValue, setFrameInputValue] = useState("");
  const [imagesListOpen, setImagesListOpen] = useState(true);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playFps, setPlayFps] = useState(2);
  const editorRef = useRef<PolygonEditorHandle>(null);
  const undoStackRef = useRef<Annotation[][]>([]);
  const lastUndoPushRef = useRef(0);
  const [canUndo, setCanUndo] = useState(false);
  // last-loaded-or-saved snapshot of the current image's annotations, used
  // to detect unsaved edits before something would discard them (switching
  // frames, re-running Predict, logging out, closing the tab)
  const savedSnapshotRef = useRef<string>("[]");
  const isDirty = useMemo(() => JSON.stringify(annotations) !== savedSnapshotRef.current, [annotations]);

  function confirmDiscardIfDirty(): boolean {
    if (!isDirty) return true;
    return window.confirm("You have unsaved changes on this frame. Discard them?");
  }

  function clearUndoHistory() {
    undoStackRef.current = [];
    setCanUndo(false);
  }

  function setAnnotationsTracked(updater: Annotation[] | ((prev: Annotation[]) => Annotation[])) {
    // a polygon drag calls this on every mousemove; coalesce rapid bursts
    // (e.g. one drag gesture) into a single undo step instead of one per pixel
    const now = Date.now();
    const shouldPush = now - lastUndoPushRef.current > 400;
    if (shouldPush) lastUndoPushRef.current = now;
    setAnnotations((prev) => {
      if (shouldPush) {
        undoStackRef.current = [...undoStackRef.current, prev].slice(-50);
        setCanUndo(true);
      }
      return typeof updater === "function" ? (updater as (p: Annotation[]) => Annotation[])(prev) : updater;
    });
  }

  function undo() {
    const stack = undoStackRef.current;
    if (stack.length === 0) return;
    const prevState = stack[stack.length - 1];
    undoStackRef.current = stack.slice(0, -1);
    setCanUndo(undoStackRef.current.length > 0);
    setAnnotations(prevState);
    setStatus("Undid last change");
  }

  useEffect(() => {
    api.setOnUnauthorized(() => {
      setAuth(null);
      setSessionNotice("Session expired — please log in again.");
    });
  }, []);

  const refreshImages = useCallback(() => {
    api
      .listImages(onlyMine && auth ? auth.username : undefined)
      .then((imgs) => {
        setImages(imgs);
        setSelectedImageId((prev) => prev ?? (imgs.length > 0 ? imgs[0].id : null));
      })
      .catch(() => {});
  }, [onlyMine, auth]);

  useEffect(() => {
    if (!auth) return;
    refreshImages();
    api.listCategories().then(setCategories).catch(() => {});
    api.listModels().then(setModels).catch(() => {});
    api.listDetectors().then(setDetectors).catch(() => {});
  }, [auth, refreshImages]);

  // picks up frames landing incrementally from a background import (e.g. a
  // long video extraction) without needing a manual reload
  useEffect(() => {
    if (!auth) return;
    const id = setInterval(refreshImages, 20000);
    return () => clearInterval(id);
  }, [auth, refreshImages]);

  useEffect(() => {
    function onBeforeUnload(e: BeforeUnloadEvent) {
      if (!isDirty) return;
      e.preventDefault();
      e.returnValue = "";
    }
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [isDirty]);

  const selectedImage = useMemo(
    () => images.find((i) => i.id === selectedImageId) ?? null,
    [images, selectedImageId],
  );

  const folders = useMemo(() => {
    const counts = new Map<string, number>();
    for (const img of images) {
      const key = img.video_name ?? NO_FOLDER;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
    return Array.from(counts.entries())
      .map(([key, count]) => ({ key, label: key === NO_FOLDER ? "(no folder)" : key, count }))
      .sort((a, b) => a.label.localeCompare(b.label));
  }, [images]);

  const filteredImages = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return images.filter((img) => {
      if (statusFilter !== "all" && img.status !== statusFilter) return false;
      if (selectedFolder !== ALL_FOLDERS) {
        const key = img.video_name ?? NO_FOLDER;
        if (key !== selectedFolder) return false;
      }
      if (q && !img.filename.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [images, statusFilter, selectedFolder, searchQuery]);

  useEffect(() => {
    setVisibleCount(PAGE_SIZE);
  }, [statusFilter, selectedFolder, searchQuery]);

  async function renameFolder(folderKey: string) {
    if (folderKey === ALL_FOLDERS) return;
    const currentLabel = folders.find((f) => f.key === folderKey)?.label ?? "";
    const newName = window.prompt("New folder name:", currentLabel === "(no folder)" ? "" : currentLabel);
    if (!newName || !newName.trim()) return;
    const oldName = folderKey === NO_FOLDER ? null : folderKey;
    try {
      const res = await api.renameFolder(oldName, newName.trim());
      setStatus(`Renamed ${res.renamed} image(s) to folder "${newName.trim()}"`);
      setSelectedFolder(newName.trim());
      refreshImages();
    } catch (err) {
      setStatus(`Rename failed: ${err}`);
    }
  }

  async function clearFolderAnnotations(folderKey: string) {
    if (folderKey === ALL_FOLDERS) return;
    const label = folders.find((f) => f.key === folderKey)?.label ?? folderKey;
    if (!window.confirm(`Delete ALL annotations on every image in "${label}"? This can't be undone.`)) return;
    const folderName = folderKey === NO_FOLDER ? null : folderKey;
    try {
      const res = await api.clearFolderAnnotations(folderName);
      setStatus(`Cleared ${res.annotations_deleted} annotation(s) across ${res.images_affected} image(s) in "${label}"`);
      refreshImages();
      if (selectedImageId != null) api.getAnnotations(selectedImageId).then(applyLoadedAnnotations);
    } catch (err) {
      setStatus(`Clear annotations failed: ${err}`);
    }
  }

  const currentPosition = useMemo(
    () => filteredImages.findIndex((img) => img.id === selectedImageId) + 1,
    [filteredImages, selectedImageId],
  );

  // indices into `annotations`, filtered per inspectorFilter and sorted by
  // confidence descending (unclassified boxes, with no score, sink to the
  // bottom) — real indices are kept so edits/selection still target the
  // right entry in the underlying (unsorted) annotations array
  const sortedAnnotationIndices = useMemo(() => {
    return annotations
      .map((_, i) => i)
      .filter((i) => {
        const a = annotations[i];
        if (inspectorFilter === "unclassified") return !a.category_name;
        if (inspectorFilter === "junk") return a.is_garbage;
        return true;
      })
      .sort((ia, ib) => (annotations[ib].score ?? -1) - (annotations[ia].score ?? -1));
  }, [annotations, inspectorFilter]);

  useEffect(() => {
    setFrameInputValue(currentPosition > 0 ? String(currentPosition) : "");
  }, [currentPosition]);

  const visibleImages = filteredImages.slice(0, visibleCount);

  function applyLoadedAnnotations(rows: Annotation[]) {
    savedSnapshotRef.current = JSON.stringify(rows);
    setAnnotations(rows);
  }

  useEffect(() => {
    if (selectedImageId == null) return;
    setSelectedIndex(null);
    setCollapsedIndices(new Set());
    clearUndoHistory();
    api.getAnnotations(selectedImageId).then(applyLoadedAnnotations);
  }, [selectedImageId]);

  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      const tag = (e.target as HTMLElement)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      if (editorMode === "draw") {
        if (e.key === "Enter") {
          editorRef.current?.finishDraw();
        } else if (e.key === "Escape") {
          editorRef.current?.cancelDraw();
          setEditorMode("edit");
        }
        return;
      }

      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        undo();
      } else if ((e.key === "Delete" || e.key === "Backspace") && selectedIndex != null) {
        e.preventDefault();
        setAnnotationsTracked((prev) => prev.filter((_, i) => i !== selectedIndex));
        setSelectedIndex(null);
      } else if (e.key === "ArrowRight") {
        goToAdjacentImage(1);
      } else if (e.key === "ArrowLeft") {
        goToAdjacentImage(-1);
      } else if (e.key === "p") {
        runPredict();
      } else if (e.key === "s") {
        save();
      } else if (e.key === "f") {
        editorRef.current?.fitView();
      } else if (e.key === "Escape") {
        setSelectedIndex(null);
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedIndex, filteredImages, selectedImageId, annotations, selectedModelId, editorMode]);

  function selectImage(id: number) {
    if (id === selectedImageId) return;
    if (!confirmDiscardIfDirty()) return;
    setSelectedImageId(id);
  }

  async function deleteImage(id: number, filename: string) {
    if (!window.confirm(`Delete "${filename}" permanently? This removes the file and all its annotations.`)) {
      return;
    }
    try {
      await api.deleteImage(id);
      setImages((prev) => prev.filter((img) => img.id !== id));
      if (selectedImageId === id) {
        setSelectedImageId(null);
      }
      setStatus(`Deleted ${filename}`);
    } catch (err) {
      setStatus(`Delete failed: ${err}`);
    }
  }

  function goToAdjacentImage(delta: number) {
    const list = filteredImages;
    if (selectedImageId == null || list.length === 0) return;
    if (!confirmDiscardIfDirty()) return;
    const idx = list.findIndex((i) => i.id === selectedImageId);
    const next = list[(idx + delta + list.length) % list.length];
    setSelectedImageId(next.id);
  }

  // Auto-advances one frame at a time on an interval while isPlaying, like a
  // video player's play button -- lets you flip through a run of frames
  // without holding a key/mouse button down. Never prompts for unsaved
  // changes mid-playback (that dialog would block the timer); instead it
  // just pauses itself the moment there's something dirty to save, and stops
  // outright at the last frame in the current filter instead of looping.
  useEffect(() => {
    if (!isPlaying) return;
    const id = window.setInterval(() => {
      if (isDirty) {
        setIsPlaying(false);
        setStatus("Playback paused: unsaved changes on this frame");
        return;
      }
      const list = filteredImages;
      const idx = selectedImageId == null ? -1 : list.findIndex((i) => i.id === selectedImageId);
      const next = list[idx + 1];
      if (!next) {
        setIsPlaying(false);
        return;
      }
      setSelectedImageId(next.id);
    }, 1000 / playFps);
    return () => window.clearInterval(id);
  }, [isPlaying, playFps, isDirty, filteredImages, selectedImageId]);

  // stop playback if the frame list changes out from under it (folder/filter
  // switch) or the selection is cleared some other way
  useEffect(() => {
    if (isPlaying && (selectedImageId == null || !filteredImages.some((i) => i.id === selectedImageId))) {
      setIsPlaying(false);
    }
  }, [isPlaying, selectedImageId, filteredImages]);

  function goToNextUnannotated() {
    const list = filteredImages;
    if (list.length === 0) return;
    const startIdx = selectedImageId == null ? -1 : list.findIndex((i) => i.id === selectedImageId);
    const next = list.find(
      (img, i) => i > startIdx && (img.status === "unannotated" || img.status === "in_progress"),
    );
    if (!next) {
      setStatus("No more unannotated frames after this one in the current filter");
      return;
    }
    if (!confirmDiscardIfDirty()) return;
    setSelectedImageId(next.id);
  }

  function goToPosition(position: number) {
    const list = filteredImages;
    if (list.length === 0) return;
    const clamped = Math.max(1, Math.min(list.length, Math.round(position)));
    const target = list[clamped - 1];
    if (target.id === selectedImageId) return;
    if (!confirmDiscardIfDirty()) return;
    setSelectedImageId(target.id);
  }

  async function runPredict() {
    if (selectedImageId == null) return;
    if (!confirmDiscardIfDirty()) return;
    setBusy(true);
    setStatus("Running detector + classifier…");
    try {
      // always fetch every candidate, junk included — visibility of junk is
      // a purely client-side toggle (hideJunk), never a re-fetch
      const predictions = await api.predict(
        selectedImageId,
        false,
        selectedModelId,
        selectedDetectorId,
        rejectThresholdOverride ?? undefined,
      );
      let counter = nextTrackId(annotations);
      const newAnns: Annotation[] = predictions.map((p) => ({
        track_id: counter++,
        category_name: p.category_name,
        polygon: p.polygon,
        is_garbage: p.is_garbage,
        score: p.score,
        source: "model",
        all_scores: p.all_scores,
      }));
      setAnnotationsTracked(newAnns);
      const junkCount = newAnns.filter((a) => a.is_garbage).length;
      setStatus(`${newAnns.length} predictions (${junkCount} junk) — model: ${selectedModelId}`);
    } catch (err) {
      setStatus(`Predict failed: ${err}`);
    } finally {
      setBusy(false);
    }
  }

  async function save() {
    if (selectedImageId == null) return;
    const unclassified = annotations.filter((a) => !a.category_name).length;
    if (unclassified > 0) {
      setStatus(`Classify or remove ${unclassified} unclassified box(es) before saving`);
      return;
    }
    setBusy(true);
    try {
      await api.saveAnnotations(selectedImageId, annotations);
      savedSnapshotRef.current = JSON.stringify(annotations);
      setStatus("Saved");
      refreshImages();
    } catch (err) {
      setStatus(`Save failed: ${err}`);
    } finally {
      setBusy(false);
    }
  }

  function addAnnotationWithPolygon(polygon: number[][]) {
    setAnnotationsTracked((prev) => [
      ...prev,
      {
        track_id: nextTrackId(prev),
        // left unclassified on purpose: position/resize the box over the
        // real sign first, then hit "Classify" to send just this crop to
        // the model instead of guessing a category up front
        category_name: "",
        polygon,
        is_garbage: false,
        score: null,
        source: "human",
      },
    ]);
    setSelectedIndex(annotations.length);
  }

  function addBox() {
    if (!selectedImage) return;
    const cx = selectedImage.width / 2;
    const cy = selectedImage.height / 2;
    const size = Math.min(selectedImage.width, selectedImage.height) * 0.1;
    addAnnotationWithPolygon([
      [cx - size, cy - size],
      [cx + size, cy - size],
      [cx + size, cy + size],
      [cx - size, cy + size],
    ]);
  }

  function handleDrawComplete(polygon: number[][]) {
    addAnnotationWithPolygon(polygon);
    setEditorMode("edit");
  }

  function updateAnnotation(index: number, patch: Partial<Annotation>) {
    setAnnotationsTracked((prev) => prev.map((a, i) => (i === index ? { ...a, ...patch, source: "human" } : a)));
  }

  async function classifyBox(index: number) {
    if (selectedImageId == null) return;
    setStatus("Classifying…");
    try {
      const result = await api.classifyRegion(
        selectedImageId,
        annotations[index].polygon,
        selectedModelId,
        rejectThresholdOverride ?? undefined,
      );
      updateAnnotation(index, {
        category_name: result.category_name ?? "",
        score: result.score,
        is_garbage: result.is_garbage,
        all_scores: result.all_scores,
      });
      setStatus(
        result.category_name
          ? `Classified as ${result.category_name} (${Math.round(result.score * 100)}%)`
          : "Region too small/invalid to classify",
      );
    } catch (err) {
      setStatus(`Classify failed: ${err}`);
    }
  }

  function toggleCollapsed(index: number) {
    setCollapsedIndices((prev) => {
      const next = new Set(prev);
      if (next.has(index)) next.delete(index);
      else next.add(index);
      return next;
    });
  }

  function collapseAll() {
    setCollapsedIndices(new Set(annotations.map((_, i) => i)));
  }

  function expandAll() {
    setCollapsedIndices(new Set());
  }

  function deleteAllJunk() {
    const junkCount = annotations.filter((a) => a.is_garbage).length;
    if (junkCount === 0) return;
    setAnnotationsTracked((prev) => prev.filter((a) => !a.is_garbage));
    setSelectedIndex(null);
    setStatus(`Removed ${junkCount} junk polygons (not saved yet)`);
  }

  function deleteBelowThreshold() {
    const cutoff = confidenceThreshold / 100;
    const removeCount = annotations.filter((a) => a.score != null && a.score < cutoff).length;
    if (removeCount === 0) return;
    setAnnotationsTracked((prev) => prev.filter((a) => a.score == null || a.score >= cutoff));
    setSelectedIndex(null);
    setStatus(`Removed ${removeCount} annotation(s) below ${confidenceThreshold}% confidence (not saved yet)`);
  }

  function handleBatchPredictDone() {
    refreshImages();
    if (selectedImageId != null) {
      clearUndoHistory();
      api.getAnnotations(selectedImageId).then(applyLoadedAnnotations);
    }
  }

  function setTrackStart() {
    if (selectedIndex == null || !selectedImage) return;
    const ann = annotations[selectedIndex];
    setTrackAnchor({
      imageId: selectedImage.id,
      filename: selectedImage.filename,
      trackId: ann.track_id,
      categoryName: ann.category_name,
      isGarbage: ann.is_garbage,
      polygon: ann.polygon,
    });
    setStatus(`Track #${ann.track_id} anchored at ${selectedImage.filename} — go to the last frame and hit "Interpolate to here"`);
  }

  async function interpolateToHere() {
    if (!trackAnchor || selectedIndex == null || !selectedImage) return;
    setBusy(true);
    try {
      const endAnn = annotations[selectedIndex];
      const res = await api.interpolateTrack({
        trackId: trackAnchor.trackId,
        categoryName: trackAnchor.categoryName,
        isGarbage: trackAnchor.isGarbage,
        startImageId: trackAnchor.imageId,
        startPolygon: trackAnchor.polygon,
        endImageId: selectedImage.id,
        endPolygon: endAnn.polygon,
      });
      setStatus(`Interpolated track #${trackAnchor.trackId} across ${res.count} frames`);
      setTrackAnchor(null);
      if (res.updated_images.includes(selectedImage.id)) {
        clearUndoHistory();
        api.getAnnotations(selectedImage.id).then(applyLoadedAnnotations);
      }
      refreshImages();
    } catch (err) {
      setStatus(`Interpolate failed: ${err}`);
    } finally {
      setBusy(false);
    }
  }

  function handleEditorSelect(index: number) {
    setSelectedIndex(index === -1 ? null : index);
  }

  function logout() {
    if (!confirmDiscardIfDirty()) return;
    api.setAuth(null);
    setAuth(null);
  }

  if (!auth) {
    return (
      <Login
        onAuthenticated={(a) => {
          setAuth(a);
          setSessionNotice("");
          setShowTutorial(!a.has_completed_tutorial);
        }}
        notice={sessionNotice}
      />
    );
  }

  return (
    <>
      {showTutorial && <Tutorial onClose={() => setShowTutorial(false)} />}
    <div className={`app ${leftPanelOpen ? "" : "left-collapsed"} ${rightPanelOpen ? "" : "right-collapsed"}`}>
      <aside className={`sidebar ${leftPanelOpen ? "" : "collapsed"}`}>
        <button
          className="panel-collapse-btn"
          onClick={() => setLeftPanelOpen((o) => !o)}
          title={leftPanelOpen ? "Collapse panel" : "Expand panel"}
        >
          {leftPanelOpen ? "◀" : "▶"}
        </button>
        {!leftPanelOpen && (
          <button
            className="logout-btn collapsed-logout"
            onClick={logout}
            title={`Log out (${auth.username})`}
          >
            ⏻
          </button>
        )}
        {leftPanelOpen && (
          <>
        <div className="whoami">
          <span>
            {auth.username} <span className="role-pill">{auth.role}</span>
          </span>
          <button className="logout-btn" onClick={() => setShowTutorial(true)}>
            help
          </button>
          <button className="logout-btn" onClick={logout}>
            log out
          </button>
        </div>

        <button className="section-toggle" onClick={() => setImagesListOpen((o) => !o)}>
          <span>
            Images ({filteredImages.length}/{images.length})
          </span>
          <span>{imagesListOpen ? "▲" : "▼"}</span>
        </button>
        {imagesListOpen && (
          <>
            {auth.role === "annotator" && (
              <label className="only-mine">
                <input type="checkbox" checked={onlyMine} onChange={(e) => setOnlyMine(e.target.checked)} />
                only assigned to me
              </label>
            )}
            <ul className="folder-list">
              <li
                className={selectedFolder === ALL_FOLDERS ? "active" : ""}
                onClick={() => setSelectedFolder(ALL_FOLDERS)}
              >
                <span>all folders</span>
                <span className="folder-count">{images.length}</span>
              </li>
              {folders.map((f) => (
                <li
                  key={f.key}
                  className={selectedFolder === f.key ? "active" : ""}
                  onClick={() => setSelectedFolder(f.key)}
                >
                  <span className="folder-label">{f.label}</span>
                  <span className="folder-count">{f.count}</span>
                  <button
                    className="folder-rename-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      renameFolder(f.key);
                    }}
                    title="Rename this folder"
                  >
                    ✎
                  </button>
                  {auth.role === "reviewer" && (
                    <button
                      className="folder-clear-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        clearFolderAnnotations(f.key);
                      }}
                      title="Delete all annotations in this folder"
                    >
                      🗑
                    </button>
                  )}
                </li>
              ))}
            </ul>
            <input
              className="image-search"
              placeholder="search filename…"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
            <select
              className="image-status-filter"
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value as ImageStatus | "all")}
            >
              <option value="all">all statuses</option>
              <option value="unannotated">unannotated</option>
              <option value="in_progress">in progress</option>
              <option value="annotated">annotated</option>
              <option value="in_review">in review</option>
            </select>
            <ul className="image-list">
              {visibleImages.map((img) => (
                <li
                  key={img.id}
                  className={img.id === selectedImageId ? "active" : ""}
                  onClick={() => selectImage(img.id)}
                >
                  <span className="image-list-filename">{img.filename}</span>
                  {img.track_ids.length > 0 && (
                    <span className="image-list-tracks" title="track_id(s) on this image">
                      T:{img.track_ids.join(",")}
                    </span>
                  )}
                  <span className={`status-pill status-${img.status}`}>{img.status}</span>
                  {auth.role === "reviewer" && (
                    <button
                      className="image-delete-btn"
                      title="Delete this image permanently"
                      onClick={(e) => {
                        e.stopPropagation();
                        deleteImage(img.id, img.filename);
                      }}
                    >
                      ×
                    </button>
                  )}
                </li>
              ))}
            </ul>
            {visibleCount < filteredImages.length && (
              <button className="show-more-btn" onClick={() => setVisibleCount((c) => c + PAGE_SIZE)}>
                Show more ({filteredImages.length - visibleCount} left)
              </button>
            )}
          </>
        )}

        <VideoImportPanel onImported={refreshImages} />
        <FolderImportPanel onImported={refreshImages} />
        {auth.role === "reviewer" && <CocoImportPanel onImported={refreshImages} />}
        <BatchPredictPanel
          modelId={selectedModelId}
          detectorId={selectedDetectorId}
          folders={folders}
          onDone={handleBatchPredictDone}
        />
        {auth.role === "reviewer" && <TeamPanel />}

        <button className="export-link" onClick={() => api.downloadCocoExport()}>
          Export COCO JSON
        </button>
          </>
        )}
      </aside>

      <main className="canvas-area">
        <div className="toolbar">
          <span className="frame-jump">
            <button disabled={!selectedImage} onClick={() => goToAdjacentImage(-1)} title="Previous frame">
              ‹
            </button>
            <input
              type="number"
              min={1}
              max={filteredImages.length || 1}
              value={frameInputValue}
              onChange={(e) => setFrameInputValue(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  const n = Number(frameInputValue);
                  if (!Number.isNaN(n)) goToPosition(n);
                  (e.target as HTMLInputElement).blur();
                }
              }}
              onBlur={() => {
                const n = Number(frameInputValue);
                if (!Number.isNaN(n)) goToPosition(n);
              }}
            />
            <span className="frame-jump-total">/ {filteredImages.length}</span>
            <button disabled={!selectedImage} onClick={() => goToAdjacentImage(1)} title="Next frame">
              ›
            </button>
          </span>
          <span className="play-controls">
            <button
              disabled={!selectedImage}
              className={isPlaying ? "play-btn playing" : "play-btn"}
              onClick={() => setIsPlaying((p) => !p)}
              title={isPlaying ? "Pause" : "Play through frames automatically"}
            >
              {isPlaying ? "⏸" : "▶"}
            </button>
            <input
              type="range"
              className="play-fps-slider"
              min={1}
              max={30}
              step={1}
              value={playFps}
              onChange={(e) => setPlayFps(Number(e.target.value))}
              title="Playback speed (frames per second)"
            />
            <span className="play-fps-value">{playFps} fps</span>
          </span>
          <button
            disabled={filteredImages.length === 0}
            onClick={goToNextUnannotated}
            title="Jump to the next frame that isn't fully annotated yet"
          >
            Next unannotated
          </button>
          <button disabled={busy || !selectedImage} onClick={runPredict}>
            Predict (p)
          </button>
          <select value={selectedModelId} onChange={(e) => setSelectedModelId(e.target.value)} title="classifier model">
            {models.map((m) => (
              <option key={m.id} value={m.id} title={m.notes}>
                {m.label} ({m.num_classes}c)
              </option>
            ))}
          </select>
          <select
            value={selectedDetectorId}
            onChange={(e) => setSelectedDetectorId(e.target.value)}
            title="candidate-region detector"
          >
            {detectors.map((d) => (
              <option key={d.id} value={d.id}>
                {d.label}
              </option>
            ))}
          </select>
          <span
            className="reject-threshold-control"
            title="Classical classifier's reject cutoff. Unchecked = validated calibration (96.4% on realistic junk). Checked overrides ALL size/path buckets with one value -- 50% is stricter than every calibrated bucket (34/40/28), not a safer default, so treat it as a starting point to experiment from, not an upgrade."
          >
            <label>
              <input
                type="checkbox"
                checked={rejectThresholdOverride != null}
                onChange={(e) => setRejectThresholdOverride(e.target.checked ? 50 : null)}
              />
              reject threshold
            </label>
            {rejectThresholdOverride != null ? (
              <>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={rejectThresholdOverride}
                  onChange={(e) => setRejectThresholdOverride(Number(e.target.value))}
                />
                %
              </>
            ) : (
              <span className="reject-threshold-calibrated">calibrated</span>
            )}
          </span>
          <label>
            <input type="checkbox" checked={hideJunk} onChange={(e) => setHideJunk(e.target.checked)} />
            hide junk
          </label>
          <button
            disabled={!annotations.some((a) => a.is_garbage)}
            onClick={deleteAllJunk}
            title="Remove every polygon flagged as junk"
          >
            Delete junk
          </button>
          <span className="threshold-control" title="Remove boxes with confidence below this %">
            <input
              type="number"
              min={0}
              max={100}
              value={confidenceThreshold}
              onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
            />
            %
          </span>
          <button
            disabled={!annotations.some((a) => a.score != null && a.score < confidenceThreshold / 100)}
            onClick={deleteBelowThreshold}
            title="Remove every box with confidence below the threshold"
          >
            Delete below threshold
          </button>
          <button disabled={!selectedImage} onClick={addBox}>
            + Add box
          </button>
          <div className="mode-toggle">
            <button
              className={editorMode === "edit" ? "active" : ""}
              disabled={!selectedImage}
              onClick={() => setEditorMode("edit")}
            >
              Edit
            </button>
            <button
              className={editorMode === "draw" ? "active" : ""}
              disabled={!selectedImage}
              onClick={() => setEditorMode("draw")}
              title="Click to place points, click near the first point (or Enter) to finish, Escape to cancel"
            >
              Draw points
            </button>
          </div>
          <button disabled={!selectedImage} onClick={() => editorRef.current?.fitView()}>
            Fit view (f)
          </button>
          <button disabled={!canUndo} onClick={undo} title="Undo last change (⌘/Ctrl+Z)">
            Undo
          </button>
          <button disabled={busy || !selectedImage} onClick={save} className={isDirty ? "has-unsaved" : ""}>
            {isDirty ? "Save (s) ●" : "Save (s)"}
          </button>
          <span className="status-text">{status}</span>
        </div>
        <div className="toolbar track-toolbar">
          <button disabled={selectedIndex == null} onClick={setTrackStart}>
            Set track start
          </button>
          {trackAnchor ? (
            <>
              <span className="track-anchor-badge">
                track #{trackAnchor.trackId} anchored @ {trackAnchor.filename}
              </span>
              <button
                disabled={busy || selectedIndex == null || !selectedImage || selectedImage.id === trackAnchor.imageId}
                onClick={interpolateToHere}
              >
                Interpolate to here
              </button>
              <button onClick={() => setTrackAnchor(null)}>Cancel</button>
            </>
          ) : (
            <span className="status-text">
              select a box, "Set track start", then go to the last frame the sign is visible in
            </span>
          )}
        </div>
        {selectedImage && (
          <PolygonEditor
            ref={editorRef}
            imageId={selectedImage.id}
            width={selectedImage.width}
            height={selectedImage.height}
            annotations={annotations}
            hideJunk={hideJunk}
            mode={editorMode}
            selectedIndex={selectedIndex}
            onSelect={handleEditorSelect}
            onPolygonChange={(index, polygon) => updateAnnotation(index, { polygon })}
            onDrawComplete={handleDrawComplete}
          />
        )}
      </main>

      <aside className={`inspector ${rightPanelOpen ? "" : "collapsed"}`}>
        <button
          className="panel-collapse-btn"
          onClick={() => setRightPanelOpen((o) => !o)}
          title={rightPanelOpen ? "Collapse panel" : "Expand panel"}
        >
          {rightPanelOpen ? "▶" : "◀"}
        </button>
        {rightPanelOpen && (
          <>
        <h2>
          Annotations ({sortedAnnotationIndices.length}/{annotations.length})
        </h2>
        <select
          className="inspector-filter"
          value={inspectorFilter}
          onChange={(e) => setInspectorFilter(e.target.value as typeof inspectorFilter)}
        >
          <option value="all">all</option>
          <option value="unclassified">unclassified only</option>
          <option value="junk">junk only</option>
        </select>
        <div className="collapse-all-row">
          <button onClick={collapseAll}>Collapse all</button>
          <button onClick={expandAll}>Expand all</button>
        </div>
        <ul className="annotation-list">
          {sortedAnnotationIndices.map((i) => {
            const ann = annotations[i];
            const collapsed = collapsedIndices.has(i);
            // junk annotations never show a category/score in the collapsed
            // summary -- that only becomes visible once "junk" is unchecked
            // below (a real sign)
            const label = ann.is_garbage
              ? "junk"
              : `${ann.category_name || "unclassified"}${
                  ann.score != null ? ` ${Math.round(ann.score * 100)}%` : ""
                }`;
            return (
              <li
                key={i}
                className={`${i === selectedIndex ? "active" : ""} ${ann.is_garbage ? "junk" : ""} ${
                  !ann.category_name ? "unclassified" : ""
                } ${collapsed ? "collapsed" : ""} ${ann.track_conflict ? "track-conflict" : ""}`}
                onClick={() => setSelectedIndex(i)}
              >
                {ann.track_conflict && (
                  <span
                    className="track-conflict-badge"
                    title="This track_id is linked (elsewhere in the same video) to more than one sign category -- the auto-tracker disagrees with itself, check it"
                  >
                    ⚠
                  </span>
                )}
                <button
                  className="collapse-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    toggleCollapsed(i);
                  }}
                  title={collapsed ? "Expand" : "Collapse"}
                >
                  {collapsed ? "▶" : "▼"}
                </button>
                {collapsed ? (
                  <span className="collapsed-summary">{label}</span>
                ) : (
                  <>
                    <input
                      className="track-id-input"
                      type="number"
                      title="track id — shared across frames for the same physical sign"
                      value={ann.track_id}
                      onClick={(e) => e.stopPropagation()}
                      onChange={(e) => updateAnnotation(i, { track_id: Number(e.target.value) })}
                    />
                    <select
                      value={ann.category_name}
                      onChange={(e) => updateAnnotation(i, { category_name: e.target.value })}
                    >
                      {!ann.category_name && <option value="">— unclassified —</option>}
                      {categories.map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                    <label className="garbage-toggle">
                      <input
                        type="checkbox"
                        checked={ann.is_garbage}
                        onChange={(e) => updateAnnotation(i, { is_garbage: e.target.checked })}
                      />
                      junk
                    </label>
                    {ann.score != null && <span className="score">{Math.round(ann.score * 100)}%</span>}
                    <button
                      className="classify-btn"
                      title="Send this crop to the model and fill in class + confidence"
                      onClick={(e) => {
                        e.stopPropagation();
                        classifyBox(i);
                      }}
                    >
                      Classify
                    </button>
                    <button
                      className="delete-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        setAnnotationsTracked((prev) => prev.filter((_, idx) => idx !== i));
                        if (selectedIndex === i) setSelectedIndex(null);
                      }}
                    >
                      ×
                    </button>
                    {ann.all_scores && (
                      <div className="score-breakdown" onClick={(e) => e.stopPropagation()}>
                        {Object.entries(ann.all_scores)
                          .sort((a, b) => b[1] - a[1])
                          .slice(0, 3)
                          .filter(([, p]) => p >= 0.01)
                          .map(([name, p]) => (
                            <span key={name} className="score-breakdown-item">
                              {name} {Math.round(p * 100)}%
                            </span>
                          ))}
                      </div>
                    )}
                  </>
                )}
              </li>
            );
          })}
        </ul>
          </>
        )}
      </aside>
    </div>
    </>
  );
}

export default App;
