import type {
  Annotation,
  AuthInfo,
  ImageInfo,
  ModelEntry,
  PredictionItem,
  StatsResponse,
} from "./types";

const STORAGE_KEY = "sodik_auth";

let currentAuth: AuthInfo | null = null;
try {
  const raw = localStorage.getItem(STORAGE_KEY);
  if (raw) currentAuth = JSON.parse(raw);
} catch {
  currentAuth = null;
}

let onUnauthorized: (() => void) | null = null;

function setAuth(auth: AuthInfo | null) {
  currentAuth = auth;
  if (auth) localStorage.setItem(STORAGE_KEY, JSON.stringify(auth));
  else localStorage.removeItem(STORAGE_KEY);
}

function getAuth(): AuthInfo | null {
  return currentAuth;
}

function setOnUnauthorized(cb: () => void) {
  onUnauthorized = cb;
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  if (currentAuth) headers.set("Authorization", `Bearer ${currentAuth.token}`);
  if (init.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");

  const res = await fetch(path, { ...init, headers });
  if (res.status === 401) {
    setAuth(null);
    onUnauthorized?.();
    throw new Error("Unauthorized");
  }
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}: ${await res.text()}`);
  if (res.status === 204) return undefined as T;
  return res.json();
}

export const api = {
  setAuth,
  getAuth,
  setOnUnauthorized,

  register: (username: string, password: string, role: "annotator" | "reviewer") =>
    request<AuthInfo>("/api/auth/register", {
      method: "POST",
      body: JSON.stringify({ username, password, role }),
    }),

  login: (username: string, password: string) =>
    request<AuthInfo>("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),

  listImages: (assignedTo?: string) =>
    request<ImageInfo[]>(`/api/images${assignedTo ? `?assigned_to=${encodeURIComponent(assignedTo)}` : ""}`),

  listCategories: () => request<string[]>("/api/categories"),

  listModels: () => request<ModelEntry[]>("/api/models"),

  // returns a local blob: URL — the file endpoint requires the bearer token,
  // which a plain <img src="..."> can never send, so we fetch it ourselves
  // and hand Konva an already-authenticated local URL instead.
  async fetchImageObjectUrl(imageId: number): Promise<string> {
    const headers = new Headers();
    if (currentAuth) headers.set("Authorization", `Bearer ${currentAuth.token}`);
    const res = await fetch(`/api/images/${imageId}/file`, { headers });
    if (res.status === 401) {
      setAuth(null);
      onUnauthorized?.();
      throw new Error("Unauthorized");
    }
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    const blob = await res.blob();
    return URL.createObjectURL(blob);
  },

  predict: (
    imageId: number,
    applyFilter: boolean,
    modelId?: string,
    detectorId?: string,
    rejectThresholdPct?: number,
  ) => {
    const params = new URLSearchParams({ apply_filter: String(applyFilter) });
    if (modelId) params.set("model_id", modelId);
    if (detectorId) params.set("detector_id", detectorId);
    // classical-path only; omitted keeps the validated per-bucket calibration
    if (rejectThresholdPct != null) params.set("reject_threshold_pct", String(rejectThresholdPct));
    return request<PredictionItem[]>(`/api/images/${imageId}/predict?${params}`, { method: "POST" });
  },

  listDetectors: () => request<{ id: string; label: string }[]>("/api/detectors"),

  predictAll: (
    modelId: string | undefined,
    detectorId: string | undefined,
    applyFilter: boolean,
    overwrite: boolean,
    folder?: string,
  ) =>
    request<{
      processed: number;
      predicted_images: number;
      skipped: number;
      total_predictions: number;
      stopped: boolean;
    }>("/api/predict_all", {
      method: "POST",
      body: JSON.stringify({
        model_id: modelId,
        detector_id: detectorId,
        apply_filter: applyFilter,
        overwrite,
        folder: folder ?? null,
      }),
    }),

  predictAllProgress: () =>
    request<{ running: boolean; done: number; total: number; stop_requested: boolean }>(
      "/api/predict_all/progress",
    ),

  stopPredictAll: () => request<{ ok: boolean }>("/api/predict_all/stop", { method: "POST" }),

  triageByConfidence: (
    folder: string | undefined,
    garbageBelow: number,
    confidentAtOrAbove: number,
    minMargin: number,
  ) =>
    request<{
      images_touched: number;
      annotations_marked_garbage: number;
      images_marked_review: number;
      images_marked_confident: number;
    }>("/api/predict_all/triage_by_confidence", {
      method: "POST",
      body: JSON.stringify({
        folder: folder ?? null,
        garbage_below: garbageBelow,
        confident_at_or_above: confidentAtOrAbove,
        min_margin: minMargin,
      }),
    }),

  classifyRegion: (imageId: number, polygon: number[][], modelId?: string, rejectThresholdPct?: number) =>
    request<{
      category_name: string | null;
      score: number;
      is_garbage: boolean;
      reject_score: number;
      all_scores: Record<string, number>;
    }>(`/api/images/${imageId}/classify_region`, {
      method: "POST",
      body: JSON.stringify({ polygon, model_id: modelId, reject_threshold_pct: rejectThresholdPct ?? null }),
    }),

  getAnnotations: (imageId: number) => request<Annotation[]>(`/api/images/${imageId}/annotations`),

  interpolateTrack: (params: {
    trackId: number;
    categoryName: string;
    isGarbage: boolean;
    startImageId: number;
    startPolygon: number[][];
    endImageId: number;
    endPolygon: number[][];
  }) =>
    request<{ updated_images: number[]; count: number }>("/api/tracks/interpolate", {
      method: "POST",
      body: JSON.stringify({
        track_id: params.trackId,
        category_name: params.categoryName,
        is_garbage: params.isGarbage,
        start_image_id: params.startImageId,
        start_polygon: params.startPolygon,
        end_image_id: params.endImageId,
        end_polygon: params.endPolygon,
      }),
    }),

  saveAnnotations: (imageId: number, annotations: Annotation[]) =>
    request<{ ok: boolean; saved: number }>(`/api/images/${imageId}/annotations`, {
      method: "PUT",
      body: JSON.stringify({ annotations }),
    }),

  deleteImage: (imageId: number) => request<{ ok: boolean }>(`/api/images/${imageId}`, { method: "DELETE" }),

  assignImage: (imageId: number, username: string | null) =>
    request<{ ok: boolean }>(`/api/images/${imageId}/assign`, {
      method: "POST",
      body: JSON.stringify({ username }),
    }),

  importVideo: (path: string, everyNthFrame: number, maxFrames: number | null, folder?: string) =>
    request<{ extracted: number; inserted: number }>("/api/videos/import", {
      method: "POST",
      body: JSON.stringify({ path, every_nth_frame: everyNthFrame, max_frames: maxFrames, folder: folder || null }),
    }),

  renameFolder: (oldName: string | null, newName: string) =>
    request<{ renamed: number }>("/api/folders/rename", {
      method: "POST",
      body: JSON.stringify({ old_name: oldName, new_name: newName }),
    }),

  clearFolderAnnotations: (folder: string | null) =>
    request<{ images_affected: number; annotations_deleted: number }>("/api/folders/clear_annotations", {
      method: "POST",
      body: JSON.stringify({ folder }),
    }),

  importFolder: (path: string, folder?: string) =>
    request<{ inserted: number; skipped_existing: number; skipped_name_collision: number; folder: string }>(
      "/api/folders/import",
      { method: "POST", body: JSON.stringify({ path, folder: folder || null }) },
    ),

  importCoco: (path: string, overwrite: boolean) =>
    request<{
      matched_images: number;
      unmatched_images: number;
      skipped_existing: number;
      imported_annotations: number;
      skipped_no_polygon: number;
      unmatched_categories: string[];
    }>("/api/import/coco", {
      method: "POST",
      body: JSON.stringify({ path, overwrite }),
    }),

  distribute: (usernames: string[], onlyUnassigned = true) =>
    request<{ distributed: number }>("/api/distribute", {
      method: "POST",
      body: JSON.stringify({ usernames, only_unassigned: onlyUnassigned }),
    }),

  stats: () => request<StatsResponse>("/api/stats"),

  completeTutorial: () => request<{ ok: boolean }>("/api/auth/complete_tutorial", { method: "POST" }),

  async downloadCocoExport() {
    const coco = await request<object>("/api/export/coco");
    const blob = new Blob([JSON.stringify(coco, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "annotations_coco.json";
    a.click();
    URL.revokeObjectURL(url);
  },
};
