/**
 * In-browser MLP inference engine + Temporal Smoothing / Velocity Gate / Hold-to-Commit.
 * Runs StandardScaler -> ReLU MLP -> Softmax in <1ms per frame.
 */
import {
  extractEnhanced94Features,
  extractLegacy15Features,
  type HandLandmarks,
} from "./features";

export interface ClassStat {
  count: number;
  mean: number[];
  std: number[];
}

export interface ModelWeights {
  version: string;
  feature_mode: "legacy15" | "enhanced94";
  input_dim: number;
  classes: number[];
  class_symbols: string[];
  class_stats?: Record<string, ClassStat>;
  scaler: {
    mean: number[];
    scale: number[];
  };
  mlp: {
    activation: "relu";
    coefs: number[][][];
    intercepts: number[][];
  };
  metrics: {
    sample_count: number;
    num_classes: number;
    train_accuracy: number;
    cv_accuracy: number | null;
    top_confusions: Array<{
      true_label: string;
      pred_label: string;
      count: number;
    }>;
  };
}

export interface PredictionResult {
  labelId: number;
  symbol: string;
  confidence: number;
  topK: Array<{ labelId: number; symbol: string; confidence: number }>;
}

function softmax(logits: Float64Array): Float64Array {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) {
    exps[i] /= sum || 1;
  }
  return exps;
}

export class BrowserMLPClassifier {
  public readonly weights: ModelWeights;

  constructor(weights: ModelWeights) {
    this.weights = weights;
  }

  public predictFeatures(rawFeatures: Float32Array | number[]): PredictionResult {
    const { scaler, mlp, classes, class_symbols } = this.weights;
    const dim = scaler.mean.length;

    // 1. StandardScaler
    let act = new Float64Array(dim);
    for (let i = 0; i < dim; i++) {
      const s = scaler.scale[i] || 1;
      act[i] = (rawFeatures[i] - scaler.mean[i]) / s;
    }

    // 2. Dense layers (ReLU on hidden layers, linear on output layer)
    const numLayers = mlp.coefs.length;
    for (let l = 0; l < numLayers; l++) {
      const W = mlp.coefs[l]; // shape: [inDim, outDim]
      const b = mlp.intercepts[l]; // shape: [outDim]
      const outDim = b.length;
      const inDim = act.length;
      const next = new Float64Array(outDim);
      const isOutput = l === numLayers - 1;

      for (let j = 0; j < outDim; j++) {
        let acc = b[j];
        for (let i = 0; i < inDim; i++) {
          acc += act[i] * W[i][j];
        }
        next[j] = isOutput ? acc : acc > 0 ? acc : 0;
      }
      act = next;
    }

    // 3. Softmax probabilities
    let probs: Float64Array;
    if (classes.length === 2 && act.length === 1) {
      // Binary classification in scikit-learn outputs 1 logit
      const p1 = 1 / (1 + Math.exp(-act[0]));
      probs = new Float64Array([1 - p1, p1]);
    } else {
      probs = softmax(act);
    }

    const ranked = classes
      .map((labelId, idx) => ({
        labelId,
        symbol: class_symbols[idx] ?? String(labelId),
        confidence: probs[idx] ?? 0,
      }))
      .sort((a, b) => b.confidence - a.confidence);

    const best = ranked[0];
    return {
      labelId: best.labelId,
      symbol: best.symbol,
      confidence: best.confidence,
      topK: ranked.slice(0, 3),
    };
  }

  public predictLandmarks(landmarks: HandLandmarks): PredictionResult {
    const feats =
      this.weights.feature_mode === "enhanced94"
        ? extractEnhanced94Features(landmarks)
        : extractLegacy15Features(landmarks);
    return this.predictFeatures(feats);
  }
}

export interface HoldGateConfig {
  holdDurationMs: number;
  cooldownMs: number;
  confidenceThreshold: number;
  velocityThreshold: number;
}

export interface HoldGateStatus {
  candidateSymbol: string | null;
  confidence: number;
  progress: number; // 0..1
  committedSymbol: string | null;
  blockedBy: "none" | "velocity" | "confidence" | "cooldown";
}

/**
 * Prevents accidental transition triggers by requiring a steady hand
 * (low velocity), high confidence, and continuous hold duration.
 */
export class HoldToCommitGate {
  private activeSymbol: string | null = null;
  private holdStartMs = 0;
  private cooldownUntilMs = 0;

  public reset(): void {
    this.activeSymbol = null;
    this.holdStartMs = 0;
  }

  public update(
    prediction: PredictionResult | null,
    velocity: number,
    nowMs: number,
    config: HoldGateConfig
  ): HoldGateStatus {
    if (!prediction) {
      this.reset();
      return {
        candidateSymbol: null,
        confidence: 0,
        progress: 0,
        committedSymbol: null,
        blockedBy: "none",
      };
    }

    if (nowMs < this.cooldownUntilMs) {
      this.reset();
      return {
        candidateSymbol: prediction.symbol,
        confidence: prediction.confidence,
        progress: 0,
        committedSymbol: null,
        blockedBy: "cooldown",
      };
    }

    if (velocity > config.velocityThreshold) {
      this.reset();
      return {
        candidateSymbol: prediction.symbol,
        confidence: prediction.confidence,
        progress: 0,
        committedSymbol: null,
        blockedBy: "velocity",
      };
    }

    if (prediction.confidence < config.confidenceThreshold) {
      this.reset();
      return {
        candidateSymbol: prediction.symbol,
        confidence: prediction.confidence,
        progress: 0,
        committedSymbol: null,
        blockedBy: "confidence",
      };
    }

    if (this.activeSymbol !== prediction.symbol) {
      this.activeSymbol = prediction.symbol;
      this.holdStartMs = nowMs;
      return {
        candidateSymbol: prediction.symbol,
        confidence: prediction.confidence,
        progress: 0,
        committedSymbol: null,
        blockedBy: "none",
      };
    }

    const elapsed = nowMs - this.holdStartMs;
    const progress = Math.min(1, elapsed / Math.max(100, config.holdDurationMs));
    if (progress >= 1) {
      const committed = this.activeSymbol;
      this.reset();
      this.cooldownUntilMs = nowMs + config.cooldownMs;
      return {
        candidateSymbol: committed,
        confidence: prediction.confidence,
        progress: 1,
        committedSymbol: committed,
        blockedBy: "none",
      };
    }

    return {
      candidateSymbol: prediction.symbol,
      confidence: prediction.confidence,
      progress,
      committedSymbol: null,
      blockedBy: "none",
    };
  }
}
