import { describe, expect, it } from "vitest";
import { computeCalibrationEntry, exportCalibrationJson, parseCalibrationJson } from "../calibration";
import type { ModelWeights } from "../classifier";
import { evaluatePosture, type PostureEvaluation } from "../coach";
import { decomposeHangul, LEARNING_STAGES } from "../drills";
import { extractEnhanced94Features, type HandLandmarks } from "../features";
import { FeedbackStabilizer } from "../feedbackStabilizer";

function openHand(): HandLandmarks {
  return [
    [0.0, 0.0, 0.0],
    [-0.2, -0.1, 0.0], [-0.35, -0.25, 0.0], [-0.45, -0.4, 0.0], [-0.55, -0.5, 0.0],
    [-0.15, -0.5, 0.0], [-0.15, -0.75, 0.0], [-0.15, -0.95, 0.0], [-0.15, -1.1, 0.0],
    [0.0, -0.55, 0.0], [0.0, -0.82, 0.0], [0.0, -1.05, 0.0], [0.0, -1.2, 0.0],
    [0.15, -0.5, 0.0], [0.15, -0.75, 0.0], [0.15, -0.95, 0.0], [0.15, -1.1, 0.0],
    [0.3, -0.42, 0.0], [0.32, -0.62, 0.0], [0.34, -0.78, 0.0], [0.36, -0.9, 0.0],
  ];
}

describe("decomposeHangul & LEARNING_STAGES", () => {
  it("decomposes standard syllables, compound vowels, and compound finals", () => {
    expect(decomposeHangul("한글")).toEqual([
      { syllable: "한", jamo: ["ㅎ", "ㅏ", "ㄴ"] },
      { syllable: "글", jamo: ["ㄱ", "ㅡ", "ㄹ"] },
    ]);

    expect(decomposeHangul("사과")).toEqual([
      { syllable: "사", jamo: ["ㅅ", "ㅏ"] },
      { syllable: "과", jamo: ["ㄱ", "ㅗ", "ㅏ"] },
    ]);

    expect(decomposeHangul("앉아")).toEqual([
      { syllable: "앉", jamo: ["ㅇ", "ㅏ", "ㄴ", "ㅈ"] },
      { syllable: "아", jamo: ["ㅇ", "ㅏ"] },
    ]);
  });

  it("defines 5 progressive KSL learning stages with guidance fading", () => {
    expect(LEARNING_STAGES).toHaveLength(5);
    expect(LEARNING_STAGES[0].guideMode).toBe("full");
    expect(LEARNING_STAGES[4].guideMode).toBe("faded");
    expect(LEARNING_STAGES[0].items).toEqual(["ㄱ", "ㄴ", "ㅁ", "ㅅ", "ㅇ"]);
  });
});

describe("evaluatePosture", () => {
  it("highlights palm orientation mismatch when hand is flipped (ㅏ vs ㅗ)", () => {
    const front = openHand();
    const back: HandLandmarks = front.map(([x, y, z]) => [-x, y, -z]);
    const frontFeats = Array.from(extractEnhanced94Features(front));

    const mockWeights: ModelWeights = {
      version: "test",
      feature_mode: "enhanced94",
      input_dim: 94,
      classes: [18, 22],
      class_symbols: ["ㅏ", "ㅗ"],
      class_stats: {
        "18": { count: 20, mean: frontFeats, std: new Array(94).fill(0.1) },
      },
      scaler: { mean: new Array(94).fill(0), scale: new Array(94).fill(1) },
      mlp: {
        activation: "relu",
        coefs: [
          Array.from({ length: 94 }, () => [0, 0]),
          [[0], [0]],
        ],
        intercepts: [[0, 0], [0]],
      },
      metrics: {
        sample_count: 20,
        num_classes: 2,
        train_accuracy: 1,
        cv_accuracy: 1,
        top_confusions: [],
      },
    };

    const goodEval = evaluatePosture(front, 18, "ㅏ", mockWeights);
    expect(goodEval.similarityScore).toBeGreaterThanOrEqual(95);
    expect(goodEval.isMatched).toBe(true);
    expect(goodEval.deviantJoints).toEqual([]);

    const flippedEval = evaluatePosture(back, 18, "ㅏ", mockWeights);
    expect(flippedEval.isMatched).toBe(false);
    expect(flippedEval.deviantJoints).toContain(0);
    expect(flippedEval.deviantJoints).toContain(5);
    expect(flippedEval.primaryCue).toContain("손바닥");
  });
});

describe("FeedbackStabilizer", () => {
  const makeEval = (
    score: number,
    matched: boolean,
    topPart: { partId: string; severity: number; joints: number[]; cue: string }
  ): PostureEvaluation => ({
    targetLabelId: 0,
    targetSymbol: "ㄱ",
    similarityScore: score,
    isMatched: matched,
    usedCalibration: false,
    deviantJoints: matched ? [] : topPart.joints,
    primaryCue: topPart.cue,
    parts: [
      { ...topPart, label: "부위" },
      { partId: "pinky", label: "새끼", severity: 0.3, joints: [17, 18, 19, 20], cue: "새끼 펴기" },
    ],
    predictedSymbol: matched ? "ㄱ" : "ㄴ",
    predictedConfidence: matched ? 0.9 : 0.3,
  });

  it("suppresses error rings and cues while moving (Motion-Pause Gate)", () => {
    const stab = new FeedbackStabilizer();
    const raw = makeEval(40, false, {
      partId: "index",
      severity: 2.2,
      joints: [5, 6, 7, 8],
      cue: "검지를 조금 더 펴주세요",
    });
    const moving = stab.update(raw, 0.08, 1000);
    expect(moving?.isMoving).toBe(true);
    expect(moving?.deviantJoints).toEqual([]);
    expect(moving?.primaryCue).toBe("손모양을 맞추는 중...");
  });

  it("holds a coaching cue for at least 1,200ms (Dwell Lock) and releases immediately on match", () => {
    const stab = new FeedbackStabilizer({ cueMinDwellMs: 1200 });
    const rawIndex = makeEval(50, false, {
      partId: "index",
      severity: 2.1,
      joints: [5, 6, 7, 8],
      cue: "검지를 조금 더 펴주세요",
    });
    const rawThumb = makeEval(52, false, {
      partId: "thumb",
      severity: 2.3,
      joints: [1, 2, 3, 4],
      cue: "엄지를 안으로 더 접어주세요",
    });

    const t0 = stab.update(rawIndex, 0.005, 1000);
    expect(t0?.primaryCue).toBe("검지를 조금 더 펴주세요");

    // 400ms later: different part spikes, but cue remains calmly locked
    const t1 = stab.update(rawThumb, 0.005, 1400);
    expect(t1?.primaryCue).toBe("검지를 조금 더 펴주세요");

    // Immediately unlocks when user achieves matched posture
    const matchedRaw = makeEval(92, true, {
      partId: "index",
      severity: 0.2,
      joints: [5, 6, 7, 8],
      cue: "정확합니다",
    });
    const t2 = stab.update(matchedRaw, 0.005, 1600);
    expect(t2?.isMatched).toBe(true);
    expect(t2?.deviantJoints).toEqual([]);
    expect(t2?.primaryCue).toContain("좋아요");
  });
});

describe("calibration profile utilities", () => {
  it("computes entry mean/std and round-trips JSON export/import", () => {
    const entry = computeCalibrationEntry([
      new Float32Array([1, 2, 3]),
      new Float32Array([3, 4, 5]),
    ]);
    expect(entry.count).toBe(2);
    expect(entry.mean).toEqual([2, 3, 4]);
    expect(entry.std[0]).toBeCloseTo(1, 4);

    const json = exportCalibrationJson({
      featureMode: "enhanced94",
      updatedAt: "2026-12-23T00:00:00Z",
      entries: { "18": entry },
    });
    const parsed = parseCalibrationJson(json);
    expect(parsed.featureMode).toBe("enhanced94");
    expect(parsed.entries["18"].mean).toEqual([2, 3, 4]);
  });
});
