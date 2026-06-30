/**
 * IntelliModel API client (v2 — runtime-backed).
 * Talks to backend/intellimodel/api.py on port 9000.
 *
 * The pipeline is a single LangGraph run driven by human-in-the-loop decisions:
 * the server reports the stage it has reached and, when it needs input, an
 * `awaiting` decision type plus a `pending` payload. The UI answers via the
 * matching submit endpoint, and can `rewind` to any earlier stage.
 */

export const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) ??
  "http://localhost:9000";

// ─── Shared helpers ──────────────────────────────────────────────────────────
async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, { credentials: "include", ...init });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail ?? body.message ?? detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

function json<T>(path: string, body: unknown, method = "POST"): Promise<T> {
  return request<T>(path, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

// ─── Types ────────────────────────────────────────────────────────────────────
export type TaskType = "regression" | "classification" | "forecasting";

export type Stage =
  | "uploaded" | "starting" | "profiled" | "clarified" | "preprocessed"
  | "recommended" | "validated" | "improved" | "trained" | "deployed" | "error";

export type AwaitingType =
  | "clarify" | "model_selection" | "validation_review"
  | "improvement_confirm" | "deploy" | null;

export interface ModelRec {
  name: string;
  reason: string;
  hyperparameters?: Record<string, unknown>;
}

export type Metrics = Record<string, number | boolean | null>;

export interface ValidationResult {
  model_name: string;
  task_type?: TaskType;
  metrics: Metrics;
  code_path?: string | null;
  overfitting_detected?: boolean | null;
}

export interface ClarificationQuestion {
  header: string;
  question: string;
  options: string[];
  allow_free_text: boolean;
}

export interface ImprovementInfo {
  model_name: string;
  steps: string;
  baseline_metrics: Metrics;
  improved_metrics: Metrics;
  metrics_improved: boolean;
  skipped_already_good?: boolean;
  run_succeeded?: boolean | null;
  run_error?: string | null;
}

export interface PendingPayload {
  type: string;
  questions?: ClarificationQuestion[];
  recommendations?: ModelRec[];
  validation?: Record<string, ValidationResult>;
  improvement?: ImprovementInfo | null;
  artifact_path?: string | null;
}

export interface StatusResponse {
  job_id: string;
  stage: Stage;
  awaiting: AwaitingType;
  pending: PendingPayload | null;
  busy: boolean;
  error: string | null;
  next_nodes?: string[];
  rewindable_stages?: string[];
  task_type?: TaskType | null;
  recommendations?: ModelRec[];
  selected_for_validation?: string[];
  validation?: Record<string, ValidationResult>;
  improvement?: ImprovementInfo | null;
  chosen_model?: string | null;
  artifact_path?: string | null;
  deployment_ready?: boolean;
  clarifications?: Array<{ questions: ClarificationQuestion[]; answers: Record<string, string> }>;
}

export interface UploadResponse {
  job_id: string;
  filename: string;
  target_column: string;
  status: "uploaded";
}

export interface FeaturesResponse {
  job_id: string;
  processed_features: string[];
  raw_features: string[];
  target_column: string | null;
}

export interface PredictResponse {
  job_id: string;
  prediction: number | string;
  target_column: string | null;
  raw: boolean;
}

// ─── Pipeline calls ─────────────────────────────────────────────────────────
export async function uploadDataset(file: File, targetColumn: string, goal: string): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("target_column", targetColumn);
  form.append("goal", goal);
  return request<UploadResponse>("/api/upload", { method: "POST", body: form });
}

export const startPipeline = (jobId: string) =>
  request<{ job_id: string; status: string }>(`/api/start/${jobId}`, { method: "POST" });

export const getStatus = (jobId: string) => request<StatusResponse>(`/api/status/${jobId}`);

export const submitClarification = (jobId: string, answers: Record<string, string>) =>
  json(`/api/clarify/${jobId}`, { answers });

export const submitSelection = (jobId: string, models: string[]) =>
  json(`/api/select/${jobId}`, { models });

export const submitReview = (jobId: string, action: "train" | "improve" | "rerecommend", model?: string) =>
  json(`/api/review/${jobId}`, { action, model });

export const submitImprovementDecision = (jobId: string, accept: boolean) =>
  json(`/api/improve_decision/${jobId}`, { accept });

export const submitDeploy = (jobId: string, deploy: boolean) =>
  json(`/api/deploy/${jobId}`, { deploy });

export const rewindToStage = (jobId: string, stage: string) =>
  json(`/api/rewind/${jobId}`, { stage });

export const getFeatures = (jobId: string) => request<FeaturesResponse>(`/api/features/${jobId}`);

export const predict = (jobId: string, features: Record<string, unknown>, raw: boolean) =>
  json<PredictResponse>(`/api/predict/${jobId}`, { features, raw });

export const apiHealth = () => request<{ status: string }>("/api/health");

// ─── Auth (unchanged) ──────────────────────────────────────────────────────
export interface AuthUser {
  id: number;
  email: string | null;
  email_verified: boolean;
  name: string | null;
  picture_url: string | null;
  created_at: string;
  updated_at: string;
}

export async function signInWithGoogle(credential: string): Promise<AuthUser> {
  return json<AuthUser>("/api/auth/google", { credential });
}

export async function getAuthMe(): Promise<AuthUser | null> {
  const res = await fetch(`${API_BASE}/api/auth/me`, { credentials: "include" });
  if (!res.ok) return null;
  return res.json() as Promise<AuthUser>;
}

export async function logoutAuth(): Promise<void> {
  await fetch(`${API_BASE}/api/auth/logout`, { method: "POST", credentials: "include" });
}
