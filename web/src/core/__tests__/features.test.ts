import { describe, expect, it } from "vitest";
import {
  computeHandVelocity,
  ENHANCED_DIM,
  extractEnhanced94Features,
  extractLegacy15Features,
  LEGACY_DIM,
  mirrorLandmarksX,
  type HandLandmarks,
} from "../features";
import { BrowserMLPClassifier, HoldToCommitGate, type ModelWeights } from "../classifier";

function syntheticOpenHand(): HandLandmarks {
  return [
    [0.0, 0.0, 0.0],
    [-0.2, -0.1, 0.0], [-0.35, -0.25, 0.0], [-0.45, -0.4, 0.0], [-0.55, -0.5, 0.0],
    [-0.15, -0.5, 0.0], [-0.15, -0.75, 0.0], [-0.15, -0.95, 0.0], [-0.15, -1.1, 0.0],
    [0.0, -0.55, 0.0], [0.0, -0.82, 0.0], [0.0, -1.05, 0.0], [0.0, -1.2, 0.0],
    [0.15, -0.5, 0.0], [0.15, -0.75, 0.0], [0.15, -0.95, 0.0], [0.15, -1.1, 0.0],
    [0.3, -0.42, 0.0], [0.32, -0.62, 0.0], [0.34, -0.78, 0.0], [0.36, -0.9, 0.0],
  ];
}

describe("Feature Extraction (94-dim & 15-dim)", () => {
  it("distinguishes front vs back of hand via palm normal vector (ㅏ vs ㅗ)", () => {
    const front = syntheticOpenHand();
    const back: HandLandmarks = front.map(([x, y, z]) => [-x, y, -z]);

    const legFront = extractLegacy15Features(front);
    const legBack = extractLegacy15Features(back);
    expect(legFront.length).toBe(LEGACY_DIM);
    for (let i = 0; i < LEGACY_DIM; i++) {
      expect(Math.abs(legFront[i] - legBack[i])).toBeLessThan(1e-3);
    }

    const enhFront = extractEnhanced94Features(front);
    const enhBack = extractEnhanced94Features(back);
    expect(enhFront.length).toBe(ENHANCED_DIM);
    // Palm normal Z is index 17
    expect(Math.sign(enhFront[17])).toBe(-Math.sign(enhBack[17]));
    expect(Math.abs(enhFront[17] - enhBack[17])).toBeGreaterThan(1.5);
  });

  it("is scale and translation invariant", () => {
    const base = syntheticOpenHand();
    const moved: HandLandmarks = base.map(([x, y, z]) => [x * 3 + 5, y * 3 - 2, z * 3 + 1]);
    const f1 = extractEnhanced94Features(base);
    const f2 = extractEnhanced94Features(moved);
    for (let i = 0; i < ENHANCED_DIM; i++) {
      expect(Math.abs(f1[i] - f2[i])).toBeLessThan(1e-4);
    }
  });

  it("computes hand velocity accurately", () => {
    const a = syntheticOpenHand();
    const b: HandLandmarks = a.map(([x, y, z]) => [x + 0.1, y, z]);
    expect(computeHandVelocity(a, b)).toBeCloseTo(0.1, 4);
  });

  it("mirrors X coordinates cleanly for left-handed normalization", () => {
    const right = syntheticOpenHand();
    const mirrored = mirrorLandmarksX(right);
    expect(mirrored.length).toBe(21);
    expect(mirrored[0][0]).toBeCloseTo(1 - right[0][0], 6);

    // Joint angles remain identical after X-mirroring
    const legR = extractLegacy15Features(right);
    const legM = extractLegacy15Features(mirrored);
    for (let i = 0; i < LEGACY_DIM; i++) {
      expect(Math.abs(legR[i] - legM[i])).toBeLessThan(1e-3);
    }

    // Palm normal flips sign when mirrored once, and double-mirror restores exact 94-dim features
    const enhR = extractEnhanced94Features(right);
    const enhM = extractEnhanced94Features(mirrored);
    const enhMM = extractEnhanced94Features(mirrorLandmarksX(mirrored));
    expect(Math.sign(enhR[17])).toBe(-Math.sign(enhM[17]));
    for (let i = 0; i < ENHANCED_DIM; i++) {
      expect(Math.abs(enhR[i] - enhMM[i])).toBeLessThan(1e-4);
    }
  });
});

describe("BrowserMLPClassifier & HoldToCommitGate", () => {
  it("runs MLP forward pass and hold-to-commit gate cleanly", () => {
    const mockWeights: ModelWeights = {
      version: "test",
      feature_mode: "legacy15",
      input_dim: 2,
      classes: [0, 18],
      class_symbols: ["ㄱ", "ㅏ"],
      scaler: { mean: [0, 0], scale: [1, 1] },
      mlp: {
        activation: "relu",
        coefs: [
          [
            [1, -1],
            [0, 1],
          ],
          [[2], [-2]],
        ],
        intercepts: [[0, 0], [0]],
      },
      metrics: {
        sample_count: 10,
        num_classes: 2,
        train_accuracy: 1,
        cv_accuracy: 1,
        top_confusions: [],
      },
    };

    const clf = new BrowserMLPClassifier(mockWeights);
    const pred = clf.predictFeatures([3, 0]);
    expect(pred.symbol).toBe("ㅏ");
    expect(pred.confidence).toBeGreaterThan(0.95);

    const gate = new HoldToCommitGate();
    const cfg = {
      holdDurationMs: 500,
      cooldownMs: 300,
      confidenceThreshold: 0.7,
      velocityThreshold: 0.05,
    };

    // High velocity blocks
    const s0 = gate.update(pred, 0.2, 1000, cfg);
    expect(s0.blockedBy).toBe("velocity");
    expect(s0.committedSymbol).toBeNull();

    // Steady hold starts
    const s1 = gate.update(pred, 0.005, 1100, cfg);
    expect(s1.progress).toBe(0);

    // Mid-hold
    const s2 = gate.update(pred, 0.005, 1350, cfg);
    expect(s2.progress).toBeCloseTo(0.5, 2);

    // Commit!
    const s3 = gate.update(pred, 0.005, 1650, cfg);
    expect(s3.committedSymbol).toBe("ㅏ");

    // Cooldown immediately after commit
    const s4 = gate.update(pred, 0.005, 1750, cfg);
    expect(s4.blockedBy).toBe("cooldown");
  });
});
