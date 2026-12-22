import type { ModelWeights } from "./classifier";
import type { HandLandmarks } from "./features";
import type { LabelInfo } from "./labels";

export interface HealthResponse {
  status: string;
  feature_mode: "legacy15" | "enhanced94";
  model_version: string;
  metrics: ModelWeights["metrics"];
}

export interface LabelsResponse {
  labels: LabelInfo[];
  total_legacy_samples: number;
  total_v2_samples: number;
}

export interface TrainResponse {
  version: string;
  feature_mode: "legacy15" | "enhanced94";
  input_dim: number;
  metrics: ModelWeights["metrics"];
}

export interface CorrectResponse {
  original: string;
  corrected: string;
  provider: string;
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  labels: () => requestJson<LabelsResponse>("/api/labels"),
  weights: () => requestJson<ModelWeights>("/api/model/weights"),
  uploadSamples: (labelId: number, landmarksList: HandLandmarks[]) =>
    requestJson<{ label_id: number; added: number }>("/api/samples", {
      method: "POST",
      body: JSON.stringify({ label_id: labelId, landmarks_list: landmarksList }),
    }),
  deleteSamples: (labelId: number) =>
    requestJson<{ label_id: number; deleted: number }>(`/api/samples/${labelId}`, {
      method: "DELETE",
    }),
  train: (mode: "auto" | "legacy15" | "enhanced94" = "auto") =>
    requestJson<TrainResponse>("/api/model/train", {
      method: "POST",
      body: JSON.stringify({ mode }),
    }),
  correctText: (text: string) =>
    requestJson<CorrectResponse>("/api/correct", {
      method: "POST",
      body: JSON.stringify({ text }),
    }),
};
