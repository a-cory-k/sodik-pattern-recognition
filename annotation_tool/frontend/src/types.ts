export type ImageStatus = "unannotated" | "in_progress" | "annotated" | "in_review";
export type AnnotationSource = "model" | "human";
export type UserRole = "annotator" | "reviewer";

export interface ImageInfo {
  id: number;
  filename: string;
  width: number;
  height: number;
  status: ImageStatus;
  annotated_by: string | null;
  annotated_at: string | null;
  assigned_to: string | null;
  video_name: string | null;
  frame_index: number | null;
  track_ids: number[];
}

export interface Annotation {
  track_id: number;
  category_name: string;
  polygon: number[][];
  is_garbage: boolean;
  score: number | null;
  source: AnnotationSource;
  // UI-only, not persisted: populated after a "Classify" call so the
  // inspector panel can show a probability breakdown, not just top-1
  all_scores?: Record<string, number>;
  track_conflict?: boolean;
}

export interface PredictionItem {
  polygon: number[][];
  category_name: string;
  score: number;
  is_garbage: boolean;
  reject_score: number;
  all_scores: Record<string, number>;
}

export interface ModelEntry {
  id: string;
  label: string;
  num_classes: number;
  notes: string;
}

export interface DetectorEntry {
  id: string;
  label: string;
}

export interface AuthInfo {
  token: string;
  username: string;
  role: UserRole;
  has_completed_tutorial: boolean;
}

export interface StatsResponse {
  total_images: number;
  by_status: Record<string, number>;
  completed_by_annotator: Record<string, Record<string, number>>;
  queue_by_assignee: Record<string, Record<string, number>>;
}
