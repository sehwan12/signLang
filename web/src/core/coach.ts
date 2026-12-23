/**
 * Explainable 3D Geometric Posture Coach.
 * Compares live hand features against target class centroid/std (Z-score)
 * to highlight deviant joints and generate 1-line Korean coaching cues.
 */
import type { CalibrationProfile } from "./calibration";
import {
  BrowserMLPClassifier,
  type ClassStat,
  type ModelWeights,
} from "./classifier";
import {
  extractEnhanced94Features,
  extractLegacy15Features,
  type HandLandmarks,
} from "./features";

export interface PartFeedback {
  partId: string;
  label: string;
  severity: number; // mean abs Z-score
  joints: number[];
  cue: string;
}

export interface PostureEvaluation {
  targetLabelId: number;
  targetSymbol: string;
  similarityScore: number; // 0..100
  isMatched: boolean;
  usedCalibration: boolean;
  deviantJoints: number[];
  primaryCue: string;
  parts: PartFeedback[];
  predictedSymbol: string | null;
  predictedConfidence: number;
}

interface FingerGroup {
  id: string;
  name: string;
  angleIndices: number[];
  joints: number[];
}

const FINGER_GROUPS: FingerGroup[] = [
  { id: "thumb", name: "엄지", angleIndices: [0, 1, 2], joints: [1, 2, 3, 4] },
  { id: "index", name: "검지", angleIndices: [3, 4, 5], joints: [5, 6, 7, 8] },
  { id: "middle", name: "중지", angleIndices: [6, 7, 8], joints: [9, 10, 11, 12] },
  { id: "ring", name: "약지", angleIndices: [9, 10, 11], joints: [13, 14, 15, 16] },
  { id: "pinky", name: "새끼손가락", angleIndices: [12, 13, 14], joints: [17, 18, 19, 20] },
];

const PALM_JOINTS = [0, 5, 9, 13, 17];

export function evaluatePosture(
  landmarks: HandLandmarks,
  targetLabelId: number,
  targetSymbol: string,
  weights: ModelWeights,
  calibration: CalibrationProfile | null = null,
  classifier?: BrowserMLPClassifier | null
): PostureEvaluation {
  const isEnhanced = weights.feature_mode === "enhanced94";
  const feats = isEnhanced
    ? extractEnhanced94Features(landmarks)
    : extractLegacy15Features(landmarks);

  const key = String(targetLabelId);
  const calibratedStat: ClassStat | undefined =
    calibration && calibration.featureMode === weights.feature_mode
      ? calibration.entries[key]
      : undefined;
  const stat: ClassStat | undefined = calibratedStat ?? weights.class_stats?.[key];

  const clf = classifier ?? new BrowserMLPClassifier(weights);
  const pred = clf.predictFeatures(feats);

  if (!stat || stat.mean.length !== feats.length) {
    const matched = pred.labelId === targetLabelId && pred.confidence >= 0.65;
    return {
      targetLabelId,
      targetSymbol,
      similarityScore: matched ? Math.round(pred.confidence * 100) : Math.round(pred.confidence * 50),
      isMatched: matched,
      usedCalibration: false,
      deviantJoints: [],
      primaryCue: matched
        ? `'${targetSymbol}' 자세가 정확합니다`
        : `'${targetSymbol}' 데이터 통계가 부족해 모델 확률로 판정 중입니다`,
      parts: [],
      predictedSymbol: pred.symbol,
      predictedConfidence: pred.confidence,
    };
  }

  // Floor std so tight training samples don't trigger hyper-sensitive Z-scores
  const angleStdFloor = isEnhanced ? 0.08 : 10.0;
  const dirStdFloor = 0.18;

  const parts: PartFeedback[] = [];

  // 1. Evaluate 5 finger flexion groups (indices 0..14)
  for (const fg of FINGER_GROUPS) {
    let signedSum = 0;
    let absSum = 0;
    for (const idx of fg.angleIndices) {
      const std = Math.max(stat.std[idx], angleStdFloor);
      const z = (feats[idx] - stat.mean[idx]) / std;
      signedSum += z;
      absSum += Math.abs(z);
    }
    const meanSigned = signedSum / fg.angleIndices.length;
    const meanAbs = absSum / fg.angleIndices.length;
    // Larger flexion angle = more bent; negative diff = needs more bending
    const cue =
      meanSigned > 0
        ? `${fg.name}를 조금 더 펴주세요`
        : `${fg.name}를 안으로 더 접어주세요`;

    parts.push({
      partId: fg.id,
      label: fg.name,
      severity: meanAbs,
      joints: fg.joints,
      cue,
    });
  }

  // 2. Evaluate palm normal & hand tilt in 94D mode
  if (isEnhanced && feats.length >= 24) {
    // Palm normal vector [15..17] (Z component index 17 distinguishes front vs back)
    let palmAbs = 0;
    for (let i = 15; i <= 17; i++) {
      const std = Math.max(stat.std[i], dirStdFloor);
      palmAbs += Math.abs(feats[i] - stat.mean[i]) / std;
    }
    palmAbs /= 3;
    const zDiff = feats[17] - stat.mean[17];
    const palmCue =
      Math.abs(zDiff) > 0.35
        ? zDiff > 0
          ? "손등이 보이도록 손바닥 방향을 돌려주세요"
          : "손바닥이 정면을 향하게 돌려주세요"
        : "손바닥 각도를 가이드에 맞춰 돌려주세요";

    parts.push({
      partId: "palm",
      label: "손바닥 방향",
      severity: palmAbs * 1.15, // slightly prioritize orientation fixes (ㅏ vs ㅗ)
      joints: PALM_JOINTS,
      cue: palmCue,
    });

    // Hand orientation up/across vectors [18..23]
    let tiltAbs = 0;
    for (let i = 18; i <= 23; i++) {
      const std = Math.max(stat.std[i], dirStdFloor);
      tiltAbs += Math.abs(feats[i] - stat.mean[i]) / std;
    }
    tiltAbs /= 6;
    parts.push({
      partId: "tilt",
      label: "손 기울기",
      severity: tiltAbs,
      joints: [0, 9, 5, 17],
      cue: "손목과 손가락 끝 방향을 가이드 각도에 맞춰주세요",
    });
  }

  parts.sort((a, b) => b.severity - a.severity);

  const avgSeverity = parts.reduce((acc, p) => acc + p.severity, 0) / Math.max(1, parts.length);
  const similarityScore = Math.max(
    0,
    Math.min(100, Math.round(100 * Math.exp(-avgSeverity / 2.2)))
  );

  const DEVIATION_THRESHOLD = 1.35;
  const deviantJointSet = new Set<number>();
  for (const p of parts) {
    if (p.severity >= DEVIATION_THRESHOLD) {
      for (const j of p.joints) deviantJointSet.add(j);
    }
  }

  const isMatched =
    (pred.labelId === targetLabelId && pred.confidence >= 0.65) ||
    (similarityScore >= 82 && deviantJointSet.size === 0);

  const primaryCue = isMatched
    ? `정확합니다. '${targetSymbol}' 자세를 유지해 주세요`
    : parts[0] && parts[0].severity >= 0.85
    ? parts[0].cue
    : `'${targetSymbol}' 모양에 맞춰 손가락 간격을 다듬어 주세요`;

  return {
    targetLabelId,
    targetSymbol,
    similarityScore,
    isMatched,
    usedCalibration: Boolean(calibratedStat),
    deviantJoints: isMatched ? [] : Array.from(deviantJointSet),
    primaryCue,
    parts,
    predictedSymbol: pred.symbol,
    predictedConfidence: pred.confidence,
  };
}
