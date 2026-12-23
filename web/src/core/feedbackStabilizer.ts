/**
 * Temporal Feedback Stabilizer for calm, low-cognitive-load posture coaching.
 *
 * Applies motor-learning UX principles:
 * 1. Motion-Pause Gate: suppresses error cues/rings while the hand is moving.
 * 2. EMA Smoothing: smoothly glides similarity score & per-part severities.
 * 3. Schmitt-Trigger Hysteresis: eliminates flickering at pass / highlight thresholds.
 * 4. Cue Dwell Lock (1,200ms): holds a coaching sentence long enough to read calmly,
 *    while immediately releasing when the user hits the target posture.
 * 5. Single Salient Part Focus: highlights only the #1 most deviant part at a time.
 */
import type { PartFeedback, PostureEvaluation } from "./coach";

export interface StabilizerConfig {
  motionVelocityThreshold: number;
  scoreEmaAlpha: number;
  partEmaAlpha: number;
  matchEnterScore: number;
  matchExitScore: number;
  highlightEnterZ: number;
  highlightExitZ: number;
  cueMinDwellMs: number;
}

export const DEFAULT_STABILIZER_CONFIG: StabilizerConfig = {
  motionVelocityThreshold: 0.03,
  scoreEmaAlpha: 0.15,
  partEmaAlpha: 0.18,
  matchEnterScore: 80,
  matchExitScore: 68,
  highlightEnterZ: 1.45,
  highlightExitZ: 1.05,
  cueMinDwellMs: 1200,
};

export interface StabilizedEvaluation extends PostureEvaluation {
  isMoving: boolean;
}

export class FeedbackStabilizer {
  private readonly cfg: StabilizerConfig;
  private emaScore: number | null = null;
  private emaParts = new Map<string, number>();
  private matchedState = false;
  private activePartId: string | null = null;
  private lockedCue = "";
  private cueLockedUntilMs = 0;
  private lastTargetKey = "";

  constructor(config: Partial<StabilizerConfig> = {}) {
    this.cfg = { ...DEFAULT_STABILIZER_CONFIG, ...config };
  }

  public reset(): void {
    this.emaScore = null;
    this.emaParts.clear();
    this.matchedState = false;
    this.activePartId = null;
    this.lockedCue = "";
    this.cueLockedUntilMs = 0;
    this.lastTargetKey = "";
  }

  public update(
    raw: PostureEvaluation | null,
    velocity: number,
    nowMs: number
  ): StabilizedEvaluation | null {
    if (!raw) {
      this.reset();
      return null;
    }

    const targetKey = `${raw.targetLabelId}:${raw.targetSymbol}`;
    if (this.lastTargetKey !== targetKey) {
      this.reset();
      this.lastTargetKey = targetKey;
    }

    // 1. Motion-Pause Gate: stay calm while user is moving hand into pose
    if (velocity > this.cfg.motionVelocityThreshold) {
      this.matchedState = false;
      this.activePartId = null;
      return {
        ...raw,
        similarityScore: this.emaScore !== null ? Math.round(this.emaScore) : raw.similarityScore,
        isMatched: false,
        isMoving: true,
        deviantJoints: [],
        primaryCue: "손모양을 맞추는 중...",
      };
    }

    // 2. EMA smoothing for similarity score
    if (this.emaScore === null) {
      this.emaScore = raw.similarityScore;
    } else {
      this.emaScore =
        this.cfg.scoreEmaAlpha * raw.similarityScore +
        (1 - this.cfg.scoreEmaAlpha) * this.emaScore;
    }
    const smoothScore = Math.round(this.emaScore);

    // 3. EMA smoothing for each anatomical part
    const smoothParts: PartFeedback[] = raw.parts.map((p) => {
      const prev = this.emaParts.get(p.partId);
      const nextVal =
        prev === undefined
          ? p.severity
          : this.cfg.partEmaAlpha * p.severity + (1 - this.cfg.partEmaAlpha) * prev;
      this.emaParts.set(p.partId, nextVal);
      return { ...p, severity: nextVal };
    });
    smoothParts.sort((a, b) => b.severity - a.severity);

    // 4. Schmitt-Trigger Hysteresis for match state
    if (!this.matchedState) {
      if (raw.isMatched || smoothScore >= this.cfg.matchEnterScore) {
        this.matchedState = true;
      }
    } else {
      if (!raw.isMatched && smoothScore < this.cfg.matchExitScore) {
        this.matchedState = false;
      }
    }

    // 5. Hysteresis + Single Most-Salient Part Focus for visual ring highlight
    let highlightedJoints: number[] = [];
    if (this.matchedState) {
      this.activePartId = null;
    } else if (smoothParts.length > 0) {
      const currentActive = this.activePartId
        ? smoothParts.find((p) => p.partId === this.activePartId)
        : undefined;

      if (currentActive && currentActive.severity >= this.cfg.highlightExitZ) {
        highlightedJoints = currentActive.joints;
      } else {
        const top = smoothParts[0];
        if (top.severity >= this.cfg.highlightEnterZ) {
          this.activePartId = top.partId;
          highlightedJoints = top.joints;
        } else {
          this.activePartId = null;
        }
      }
    }

    // 6. Cue Dwell Lock (1,200ms minimum hold, immediate unlock on match)
    let nextCue = raw.primaryCue;
    if (this.matchedState) {
      nextCue = `좋아요! '${raw.targetSymbol}' 모양을 잠시 유지해 주세요`;
      this.lockedCue = nextCue;
      this.cueLockedUntilMs = nowMs + 400;
    } else {
      const activePart = this.activePartId
        ? smoothParts.find((p) => p.partId === this.activePartId)
        : smoothParts[0];
      const candidateCue =
        activePart && activePart.severity >= 0.9
          ? activePart.cue
          : `'${raw.targetSymbol}' 그림에 맞춰 손가락을 천천히 다듬어 보세요`;

      if (!this.lockedCue || nowMs >= this.cueLockedUntilMs) {
        this.lockedCue = candidateCue;
        this.cueLockedUntilMs = nowMs + this.cfg.cueMinDwellMs;
      }
      nextCue = this.lockedCue;
    }

    return {
      ...raw,
      similarityScore: smoothScore,
      isMatched: this.matchedState,
      isMoving: false,
      deviantJoints: highlightedJoints,
      primaryCue: nextCue,
      parts: smoothParts,
    };
  }
}
