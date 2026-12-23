import type { ModelWeights } from "./classifier";
import type { HandLandmarks } from "./features";
import { DEFAULT_LABEL_SPECS, type LabelInfo } from "./labels";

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
  static_mode?: boolean;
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

const API_BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

async function fetchStaticWeights(): Promise<ModelWeights> {
  const res = await fetch("/model_weights.json");
  if (!res.ok) {
    throw new Error("기본 모델 파일을 불러올 수 없습니다.");
  }
  return (await res.json()) as ModelWeights;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),

  weights: async (): Promise<ModelWeights> => {
    try {
      return await requestJson<ModelWeights>("/api/model/weights");
    } catch {
      return await fetchStaticWeights();
    }
  },

  labels: async (): Promise<LabelsResponse> => {
    try {
      return await requestJson<LabelsResponse>("/api/labels");
    } catch {
      const weights = await fetchStaticWeights();
      const labels: LabelInfo[] = DEFAULT_LABEL_SPECS.map((spec) => {
        const stat = weights.class_stats?.[String(spec.id)];
        const count = stat?.count ?? 0;
        return {
          ...spec,
          legacy_count: weights.feature_mode === "legacy15" ? count : 0,
          v2_count: weights.feature_mode === "enhanced94" ? count : 0,
        };
      });
      return {
        labels,
        total_legacy_samples: labels.reduce((s, l) => s + l.legacy_count, 0),
        total_v2_samples: labels.reduce((s, l) => s + l.v2_count, 0),
        static_mode: true,
      };
    }
  },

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
