/**
 * On-device personal hand calibration store using IndexedDB.
 * Stores per-label feature centroids & stds locally with JSON export/import.
 */
import type { ClassStat } from "./classifier";

export interface CalibrationProfile {
  featureMode: "legacy15" | "enhanced94";
  updatedAt: string;
  entries: Record<string, ClassStat>;
}

const DB_NAME = "signlang-v3-calibration";
const STORE_NAME = "profiles";
const PROFILE_KEY = "default";

function hasIndexedDb(): boolean {
  return typeof indexedDB !== "undefined";
}

function openDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

export function computeCalibrationEntry(samples: Array<Float32Array | number[]>): ClassStat {
  if (samples.length === 0) {
    throw new Error("캘리브레이션 샘플이 비어 있습니다.");
  }
  const dim = samples[0].length;
  const mean = new Array<number>(dim).fill(0);
  for (const s of samples) {
    for (let i = 0; i < dim; i++) {
      mean[i] += s[i];
    }
  }
  for (let i = 0; i < dim; i++) {
    mean[i] /= samples.length;
  }

  const std = new Array<number>(dim).fill(0);
  for (const s of samples) {
    for (let i = 0; i < dim; i++) {
      const diff = s[i] - mean[i];
      std[i] += diff * diff;
    }
  }
  for (let i = 0; i < dim; i++) {
    std[i] = Math.max(Math.sqrt(std[i] / samples.length), 1e-3);
  }

  return {
    count: samples.length,
    mean: mean.map((v) => Number(v.toFixed(6))),
    std: std.map((v) => Number(v.toFixed(6))),
  };
}

export async function loadCalibrationProfile(): Promise<CalibrationProfile | null> {
  if (!hasIndexedDb()) return null;
  try {
    const db = await openDb();
    return await new Promise<CalibrationProfile | null>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, "readonly");
      const req = tx.objectStore(STORE_NAME).get(PROFILE_KEY);
      req.onsuccess = () => resolve((req.result as CalibrationProfile | undefined) ?? null);
      req.onerror = () => reject(req.error);
    });
  } catch {
    return null;
  }
}

export async function saveCalibrationProfile(profile: CalibrationProfile): Promise<void> {
  if (!hasIndexedDb()) return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const req = tx.objectStore(STORE_NAME).put(profile, PROFILE_KEY);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

export async function clearCalibrationProfile(): Promise<void> {
  if (!hasIndexedDb()) return;
  const db = await openDb();
  await new Promise<void>((resolve, reject) => {
    const tx = db.transaction(STORE_NAME, "readwrite");
    const req = tx.objectStore(STORE_NAME).delete(PROFILE_KEY);
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
}

export function exportCalibrationJson(profile: CalibrationProfile): string {
  return JSON.stringify(profile, null, 2);
}

export function parseCalibrationJson(raw: string): CalibrationProfile {
  const parsed = JSON.parse(raw) as Partial<CalibrationProfile>;
  if (
    (parsed.featureMode !== "legacy15" && parsed.featureMode !== "enhanced94") ||
    typeof parsed.entries !== "object" ||
    parsed.entries === null
  ) {
    throw new Error("올바른 캘리브레이션 프로파일 JSON 형식이 아닙니다.");
  }
  return {
    featureMode: parsed.featureMode,
    updatedAt: parsed.updatedAt ?? new Date().toISOString(),
    entries: parsed.entries,
  };
}
