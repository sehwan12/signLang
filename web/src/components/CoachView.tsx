import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  Check,
  CheckCircle2,
  Download,
  RotateCcw,
  SkipForward,
  Sliders,
  Upload,
  Volume2,
} from "lucide-react";
import {
  clearCalibrationProfile,
  computeCalibrationEntry,
  exportCalibrationJson,
  loadCalibrationProfile,
  parseCalibrationJson,
  saveCalibrationProfile,
  type CalibrationProfile,
} from "../core/calibration";
import { BrowserMLPClassifier, type ModelWeights } from "../core/classifier";
import { evaluatePosture } from "../core/coach";
import {
  CONFUSION_PAIR_DRILLS,
  decomposeHangul,
  LEARNING_STAGES,
  loadLearningProgress,
  markStageItemDone,
  resetLearningProgress,
  type LearningProgress,
} from "../core/drills";
import {
  extractEnhanced94Features,
  extractLegacy15Features,
} from "../core/features";
import {
  FeedbackStabilizer,
  type StabilizedEvaluation,
} from "../core/feedbackStabilizer";
import { speakKorean } from "../core/tts";
import { useHandTracker, type FrameData } from "../hooks/useHandTracker";
import { SignGuideCard } from "./SignGuideCard";

interface CoachViewProps {
  weights: ModelWeights | null;
}

const HOLD_TO_PASS_MS = 750;
const CALIBRATION_FRAMES = 15;
const UI_THROTTLE_MS = 125; // 8Hz calm HUD updates (canvas skeleton stays 60FPS)

export function CoachView({ weights }: CoachViewProps) {
  const [stageId, setStageId] = useState<number>(1);
  const [stageItemIdx, setStageItemIdx] = useState<number>(0);
  const [stage4SubMode, setStage4SubMode] = useState<"vowels" | "pairs">("vowels");
  const [confusionIdx, setConfusionIdx] = useState(0);
  const [confusionTurn, setConfusionTurn] = useState<0 | 1>(0);

  // Stage 5 Word / Name dictation state
  const [activeWord, setActiveWord] = useState(LEARNING_STAGES[4].items[0]);
  const [customWordInput, setCustomWordInput] = useState("");
  const [jamoCursor, setJamoCursor] = useState(0);

  // Persistent Stage Progress & Session Telemetry
  const [progress, setProgress] = useState<LearningProgress>(() => loadLearningProgress());
  const [completedCount, setCompletedCount] = useState(0);
  const [streak, setStreak] = useState(0);
  const [scoreSum, setScoreSum] = useState(0);
  const [passBanner, setPassBanner] = useState<string | null>(null);

  // Local IndexedDB Calibration
  const [calibration, setCalibration] = useState<CalibrationProfile | null>(null);
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [calibCount, setCalibCount] = useState(0);
  const [calibMsg, setCalibMsg] = useState<string | null>(null);

  // Stabilized live evaluation state (throttled to ~8Hz)
  const [evaluation, setEvaluation] = useState<StabilizedEvaluation | null>(null);
  const [passProgress, setPassProgress] = useState(0);

  const stabilizerRef = useRef(new FeedbackStabilizer());
  const lastUiPushRef = useRef(0);
  const highlightJointsRef = useRef<number[]>([]);
  const holdStartRef = useRef<number | null>(null);
  const cooldownUntilRef = useRef<number>(0);
  const calibratingRef = useRef(false);
  const calibBufferRef = useRef<Float32Array[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activeStage = useMemo(
    () => LEARNING_STAGES.find((s) => s.id === stageId) ?? LEARNING_STAGES[0],
    [stageId]
  );

  const classifier = useMemo(
    () => (weights ? new BrowserMLPClassifier(weights) : null),
    [weights]
  );

  const symbolToId = useMemo(() => {
    const map = new Map<string, number>();
    if (!weights) return map;
    weights.classes.forEach((id, idx) => {
      const sym = weights.class_symbols[idx];
      if (sym) map.set(sym, id);
    });
    return map;
  }, [weights]);

  // Decomposed syllables for Stage 5 word drill
  const wordSteps = useMemo(() => decomposeHangul(activeWord), [activeWord]);
  const flatWordJamo = useMemo(
    () => wordSteps.flatMap((s) => s.jamo),
    [wordSteps]
  );

  // Determine current target symbol based on stage
  const targetSymbol = useMemo(() => {
    if (activeStage.kind === "word") {
      return flatWordJamo[jamoCursor] ?? flatWordJamo[0] ?? "ㄱ";
    }
    if (activeStage.kind === "mixed" && stage4SubMode === "pairs") {
      return CONFUSION_PAIR_DRILLS[confusionIdx].pair[confusionTurn];
    }
    return activeStage.items[stageItemIdx] ?? activeStage.items[0];
  }, [activeStage, stageItemIdx, stage4SubMode, confusionIdx, confusionTurn, flatWordJamo, jamoCursor]);

  const targetLabelId = symbolToId.get(targetSymbol) ?? -1;

  // Reset stabilizer cleanly whenever target changes
  useEffect(() => {
    stabilizerRef.current.reset();
    holdStartRef.current = null;
    highlightJointsRef.current = [];
    setPassProgress(0);
    setEvaluation(null);
  }, [targetSymbol, stageId]);

  useEffect(() => {
    void loadCalibrationProfile().then((prof) => {
      if (prof) setCalibration(prof);
    });
  }, []);

  const handleSelectStage = (nextId: number) => {
    setStageId(nextId);
    setStageItemIdx(0);
    setJamoCursor(0);
    setStage4SubMode("vowels");
    if (nextId === 5) {
      setActiveWord(LEARNING_STAGES[4].items[0]);
    }
  };

  const advanceTarget = useCallback(
    (score: number) => {
      setCompletedCount((c) => c + 1);
      setStreak((s) => s + 1);
      setScoreSum((sum) => sum + score);

      if (activeStage.kind === "word") {
        const next = jamoCursor + 1;
        if (next >= flatWordJamo.length) {
          setProgress((prev) => markStageItemDone(prev, activeStage.id, activeWord));
          setPassBanner(`'${activeWord}' 단어 완성!`);
          speakKorean(activeWord);
          setJamoCursor(0);
        } else {
          setPassBanner(`'${targetSymbol}' 통과`);
          setJamoCursor(next);
        }
      } else if (activeStage.kind === "mixed" && stage4SubMode === "pairs") {
        setConfusionTurn((t) => (t === 0 ? 1 : 0));
        setPassBanner(`'${targetSymbol}' 통과 (${score}%)`);
      } else {
        setProgress((prev) => markStageItemDone(prev, activeStage.id, targetSymbol));
        setPassBanner(`'${targetSymbol}' 통과 (${score}%)`);
        setStageItemIdx((idx) => (idx + 1) % activeStage.items.length);
      }

      window.setTimeout(() => setPassBanner(null), 1500);
    },
    [activeStage, activeWord, flatWordJamo.length, jamoCursor, stage4SubMode, targetSymbol]
  );

  const finishCalibration = useCallback(async () => {
    calibratingRef.current = false;
    setIsCalibrating(false);
    const batch = calibBufferRef.current.slice();
    calibBufferRef.current = [];
    if (!weights || targetLabelId < 0 || batch.length === 0) return;

    const entry = computeCalibrationEntry(batch);
    const nextProfile: CalibrationProfile = {
      featureMode: weights.feature_mode,
      updatedAt: new Date().toISOString(),
      entries: {
        ...(calibration && calibration.featureMode === weights.feature_mode
          ? calibration.entries
          : {}),
        [String(targetLabelId)]: entry,
      },
    };
    await saveCalibrationProfile(nextProfile);
    setCalibration(nextProfile);
    setCalibMsg(`'${targetSymbol}' 내 손모양을 기억했습니다 (${batch.length}장 로컬 저장)`);
  }, [calibration, targetLabelId, targetSymbol, weights]);

  const handleFrame = useCallback(
    (frame: FrameData) => {
      if (!weights || !frame.landmarks || targetLabelId < 0) {
        stabilizerRef.current.reset();
        highlightJointsRef.current = [];
        holdStartRef.current = null;
        if (frame.timestampMs - lastUiPushRef.current >= UI_THROTTLE_MS) {
          lastUiPushRef.current = frame.timestampMs;
          setPassProgress(0);
          setEvaluation(null);
        }
        return;
      }

      if (calibratingRef.current) {
        const feats =
          weights.feature_mode === "enhanced94"
            ? extractEnhanced94Features(frame.landmarks)
            : extractLegacy15Features(frame.landmarks);
        calibBufferRef.current.push(feats);
        setCalibCount(calibBufferRef.current.length);
        if (calibBufferRef.current.length >= CALIBRATION_FRAMES) {
          void finishCalibration();
        }
        return;
      }

      const rawEval = evaluatePosture(
        frame.landmarks,
        targetLabelId,
        targetSymbol,
        weights,
        calibration,
        classifier
      );
      const stable = stabilizerRef.current.update(rawEval, frame.velocity, frame.timestampMs);
      if (!stable) return;

      // Update 60FPS canvas joint ring smoothly (only top-1 salient part, empty while moving)
      highlightJointsRef.current = stable.deviantJoints;

      let nextPct = 0;
      if (frame.timestampMs < cooldownUntilRef.current) {
        holdStartRef.current = null;
      } else if (stable.isMatched && !stable.isMoving) {
        if (holdStartRef.current === null) {
          holdStartRef.current = frame.timestampMs;
        }
        const elapsed = frame.timestampMs - holdStartRef.current;
        nextPct = Math.min(1, elapsed / HOLD_TO_PASS_MS);
        if (nextPct >= 1) {
          holdStartRef.current = null;
          cooldownUntilRef.current = frame.timestampMs + 700;
          lastUiPushRef.current = frame.timestampMs;
          setPassProgress(0);
          setEvaluation(stable);
          advanceTarget(stable.similarityScore);
          return;
        }
      } else {
        holdStartRef.current = null;
      }

      // Throttle React text/score HUD updates to ~8Hz for calm visual rhythm
      if (frame.timestampMs - lastUiPushRef.current >= UI_THROTTLE_MS) {
        lastUiPushRef.current = frame.timestampMs;
        setEvaluation(stable);
        setPassProgress(nextPct);
      }
    },
    [
      advanceTarget,
      calibration,
      classifier,
      finishCalibration,
      targetLabelId,
      targetSymbol,
      weights,
    ]
  );

  const {
    videoRef,
    canvasRef,
    isCameraActive,
    isModelLoading,
    error,
    fps,
    startCamera,
    stopCamera,
  } = useHandTracker(handleFrame, highlightJointsRef);

  const startLocalCalibration = () => {
    if (!isCameraActive || targetLabelId < 0 || isCalibrating) return;
    setCalibMsg(null);
    calibBufferRef.current = [];
    setCalibCount(0);
    calibratingRef.current = true;
    setIsCalibrating(true);
  };

  const handleExportCalibration = () => {
    if (!calibration) return;
    const blob = new Blob([exportCalibrationJson(calibration)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `sonmal-calibration-${calibration.featureMode}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportCalibration = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = parseCalibrationJson(text);
      await saveCalibrationProfile(parsed);
      setCalibration(parsed);
      setCalibMsg(`저장된 손모양을 불러왔습니다 (${Object.keys(parsed.entries).length}개)`);
    } catch (err) {
      setCalibMsg(err instanceof Error ? err.message : "불러오기에 실패했습니다.");
    } finally {
      e.target.value = "";
    }
  };

  const handleClearCalibration = async () => {
    await clearCalibrationProfile();
    setCalibration(null);
    setCalibMsg("이 기기에 저장된 손모양을 초기화했습니다.");
  };

  const handleCustomWordSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = customWordInput.trim();
    if (!trimmed) return;
    setActiveWord(trimmed);
    setJamoCursor(0);
    setCustomWordInput("");
  };

  const calibratedCount =
    calibration && weights && calibration.featureMode === weights.feature_mode
      ? Object.keys(calibration.entries).length
      : 0;
  const avgScore = completedCount > 0 ? Math.round(scoreSum / completedCount) : 0;
  const stageDoneSet = new Set(progress[activeStage.id] ?? []);
  const shouldFadeGuide = activeStage.guideMode === "faded";

  return (
    <div className="flex flex-col">
      {/* Top 5-Stage Curriculum Step Bar (Freely Navigable, Progress Tracked) */}
      <div className="border-b border-[var(--line)] bg-[var(--surface)]">
        <div className="grid grid-cols-2 divide-y divide-[var(--line)] sm:grid-cols-5 sm:divide-x sm:divide-y-0">
          {LEARNING_STAGES.map((st) => {
            const doneCount = (progress[st.id] ?? []).length;
            const total = st.items.length;
            const isComplete = doneCount >= total;
            const isActive = st.id === activeStage.id;
            return (
              <button
                key={st.id}
                onClick={() => handleSelectStage(st.id)}
                className={`relative flex flex-col items-start px-4 py-3 text-left transition-colors duration-150 ${
                  isActive ? "bg-[var(--bg)]" : "hover:bg-[var(--bg)]/60"
                }`}
              >
                {isActive && (
                  <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
                )}
                <div className="flex w-full items-center justify-between text-[var(--text-sm)] tabular">
                  <span
                    className={`font-semibold ${
                      isActive ? "text-[var(--accent)]" : "text-[var(--ink-muted)]"
                    }`}
                  >
                    {st.shortTitle}
                  </span>
                  <span
                    className={`inline-flex items-center gap-1 ${
                      isComplete ? "font-semibold text-[var(--accent)]" : "text-[var(--ink-muted)]"
                    }`}
                  >
                    {isComplete && <Check className="h-3.5 w-3.5" />}
                    {doneCount}/{total}
                  </span>
                </div>
                <div className="mt-0.5 text-[var(--text-sm)] font-medium text-[var(--ink)]">
                  {st.title.split("·")[1]?.trim() ?? st.title}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Main 2-Column Coaching Workspace */}
      <div className="grid grid-cols-1 lg:min-h-[calc(100vh-7.5rem)] lg:grid-cols-12">
        {/* Left 7 cols: Practice Camera + Calm Stabilized Feedback + Calibration */}
        <section className="flex flex-col border-b border-[var(--line)] lg:col-span-7 lg:border-b-0 lg:border-r">
          <div className="flex items-center justify-between gap-2 border-b border-[var(--line)] px-4 py-3 sm:px-6">
            <h1 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
              연습 카메라
            </h1>
            <div className="flex items-center gap-3 text-[var(--text-sm)] tabular sm:gap-4">
              {passBanner && (
                <span className="font-semibold text-[var(--accent)]">{passBanner}</span>
              )}
              {isCameraActive && (
                <>
                  <span className="text-[var(--ink-muted)]">{fps} FPS</span>
                  <button
                    onClick={stopCamera}
                    className="flex items-center gap-1.5 font-medium text-[var(--danger)] transition-opacity duration-150 hover:opacity-75"
                  >
                    <CameraOff className="h-3.5 w-3.5" /> 끄기
                  </button>
                </>
              )}
            </div>
          </div>

          {/* Camera frame with single-salient-part highlight */}
          <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#1a1a18] sm:aspect-video">
            <video ref={videoRef} playsInline muted className="h-full w-full -scale-x-100 object-cover" />
            <canvas
              ref={canvasRef}
              className="pointer-events-none absolute inset-0 h-full w-full -scale-x-100 object-cover"
            />

            {!isCameraActive && (
              <div className="absolute inset-0 flex flex-col items-center justify-center bg-[var(--surface-muted)] px-5 py-6 text-center">
                <p className="text-[var(--text-body)] font-medium text-[var(--ink)]">
                  내 손모양을 보고 어느 손가락을 고치면 좋을지 차분하게 알려드립니다
                </p>
                <p className="mt-1 hidden max-w-md text-[var(--text-sm)] text-[var(--ink-muted)] sm:block">
                  손을 멈추고 모양을 유지하면 가장 먼저 고쳐야 할 손가락 한 곳만 주황색 동그라미로 표시됩니다.
                </p>
                <button
                  onClick={startCamera}
                  disabled={isModelLoading || !weights}
                  className="mt-4 inline-flex min-h-[44px] items-center gap-2 rounded-[2px] bg-[var(--accent)] px-5 py-2.5 text-[var(--text-sm)] font-semibold text-white transition-colors duration-150 hover:bg-[var(--accent-hover)] disabled:opacity-40 sm:mt-5"
                >
                  <Camera className="h-4 w-4" />
                  {isModelLoading ? "카메라 준비 중..." : "연습 카메라 켜기"}
                </button>
                {error && (
                  <p className="mt-3 text-[var(--text-sm)] text-[var(--danger)]">{error}</p>
                )}
              </div>
            )}

            {isCalibrating && (
              <div className="absolute bottom-0 left-0 right-0 bg-[var(--accent)] px-4 py-2 text-center text-[var(--text-sm)] font-semibold text-white tabular">
                '{targetSymbol}' 내 손모양 기억하는 중 ({calibCount} / {CALIBRATION_FRAMES})
              </div>
            )}
          </div>

          {/* 2px Hold-to-pass gauge + Calm Stabilized Coaching Strip */}
          <div className="border-b border-[var(--line)] bg-[var(--surface)]">
            <div className="h-[2px] w-full bg-[var(--line)]">
              <div
                className="h-full bg-[var(--accent)] transition-[width] duration-150"
                style={{ width: `${Math.round(passProgress * 100)}%` }}
              />
            </div>

            <div className="grid grid-cols-1 divide-y divide-[var(--line)] sm:grid-cols-12 sm:divide-x sm:divide-y-0">
              <div className="flex items-center justify-between px-4 py-3 sm:col-span-3 sm:block sm:px-6 sm:py-3.5">
                <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">연습할 글자</div>
                <div className="flex items-baseline gap-2.5 sm:mt-1">
                  <span className="font-display text-2xl font-bold text-[var(--accent)]">
                    {targetSymbol}
                  </span>
                  <span className="text-[var(--text-sm)] font-medium text-[var(--ink)] tabular">
                    {evaluation ? `${evaluation.similarityScore}%` : "—"}
                  </span>
                </div>
              </div>

              <div className="px-4 py-3 sm:col-span-6 sm:px-5 sm:py-3.5">
                <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">손모양 안내</div>
                <div className="mt-1 text-[var(--text-body)] font-medium text-[var(--ink)]">
                  {targetLabelId < 0
                    ? `'${targetSymbol}'은 아직 등록되지 않았어요. 다음 글자로 넘어가거나 '내 수어 학습'에서 추가해 보세요`
                    : evaluation
                    ? evaluation.primaryCue
                    : "손을 카메라에 보여주면 손모양 안내가 시작됩니다"}
                </div>
              </div>

              <div className="flex items-center justify-between px-4 py-3 sm:col-span-3 sm:block sm:px-6 sm:py-3.5">
                <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">현재 상태</div>
                <div className="text-[var(--text-sm)] font-medium text-[var(--ink)] tabular sm:mt-1.5">
                  {evaluation ? (
                    evaluation.isMoving ? (
                      <span className="text-[var(--ink-muted)]">움직이는 중</span>
                    ) : evaluation.isMatched ? (
                      <span className="inline-flex items-center gap-1 text-[var(--accent)]">
                        <CheckCircle2 className="h-4 w-4" /> 통과 유지 중
                      </span>
                    ) : (
                      <span>
                        감지: {evaluation.predictedSymbol ?? "—"} (
                        {Math.round(evaluation.predictedConfidence * 100)}%)
                      </span>
                    )
                  ) : (
                    <span className="text-[var(--ink-muted)]">대기 중</span>
                  )}
                </div>
              </div>
            </div>
          </div>

          {/* On-Device Personal Calibration Bar */}
          <div className="px-4 py-4 sm:px-6">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 text-[var(--text-sm)] font-semibold text-[var(--ink)]">
                <Sliders className="h-4 w-4 text-[var(--ink-muted)]" />
                내 손에 맞게 맞추기 (이 기기에 저장)
              </div>
              <span className="text-[var(--text-sm)] text-[var(--ink-muted)] tabular">
                맞춤 저장 {calibratedCount}개
              </span>
            </div>

            <div className="mt-3 flex flex-wrap items-center gap-2.5">
              <button
                onClick={startLocalCalibration}
                disabled={!isCameraActive || targetLabelId < 0 || isCalibrating}
                className="min-h-[38px] rounded-[2px] bg-[var(--ink)] px-3.5 py-1.5 text-[var(--text-sm)] font-medium text-white transition-colors duration-150 hover:bg-[var(--accent)] disabled:opacity-35"
              >
                '{targetSymbol}' 내 손으로 기억하기
              </button>

              <button
                onClick={handleExportCalibration}
                disabled={!calibration}
                className="inline-flex min-h-[38px] items-center gap-1.5 rounded-[2px] border border-[var(--line)] px-3 py-1.5 text-[var(--text-sm)] text-[var(--ink)] transition-colors duration-150 hover:border-[var(--ink)] disabled:opacity-35"
              >
                <Download className="h-3.5 w-3.5" /> 내보내기
              </button>

              <button
                onClick={() => fileInputRef.current?.click()}
                className="inline-flex min-h-[38px] items-center gap-1.5 rounded-[2px] border border-[var(--line)] px-3 py-1.5 text-[var(--text-sm)] text-[var(--ink)] transition-colors duration-150 hover:border-[var(--ink)]"
              >
                <Upload className="h-3.5 w-3.5" /> 불러오기
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="application/json"
                onChange={handleImportCalibration}
                className="hidden"
              />

              {calibration && (
                <button
                  onClick={handleClearCalibration}
                  className="inline-flex min-h-[38px] items-center gap-1 text-[var(--text-sm)] text-[var(--ink-muted)] hover:text-[var(--danger)]"
                >
                  <RotateCcw className="h-3.5 w-3.5" /> 초기화
                </button>
              )}
            </div>

            {calibMsg && (
              <p className="mt-2.5 border-l-2 border-[var(--accent)] pl-3 text-[var(--text-sm)] text-[var(--ink)]">
                {calibMsg}
              </p>
            )}
          </div>
        </section>

        {/* Right 5 cols: Adaptive Sign Guide + Active Stage Practice */}
        <section className="flex flex-col bg-[var(--surface)] lg:col-span-5">
          {/* Guidance Fading: Full open on Stages 1-3, collapsed with '힌트 보기' on Stages 4-5 */}
          <SignGuideCard symbol={targetSymbol} defaultCollapsed={shouldFadeGuide} />

          {/* Active Stage Body */}
          <div className="flex-1 px-4 py-5 sm:px-6">
            <div className="flex items-start justify-between gap-2">
              <div>
                <h2 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
                  {activeStage.title}
                </h2>
                <p className="mt-1 text-[var(--text-sm)] text-[var(--ink-muted)]">
                  {activeStage.description}
                </p>
              </div>
              {activeStage.kind === "word" && (
                <button
                  onClick={() => speakKorean(activeWord)}
                  className="shrink-0 inline-flex items-center gap-1 text-[var(--text-sm)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                >
                  <Volume2 className="h-4 w-4" /> 듣기
                </button>
              )}
            </div>

            {/* Stages 1, 2, 3: Progressive Jamo Grid */}
            {activeStage.kind === "jamo" && (
              <div className="mt-5">
                <div className="grid grid-cols-5 gap-px border border-[var(--line)] bg-[var(--line)]">
                  {activeStage.items.map((sym, idx) => {
                    const isCurrent = idx === stageItemIdx;
                    const isDone = stageDoneSet.has(sym);
                    return (
                      <button
                        key={sym}
                        onClick={() => setStageItemIdx(idx)}
                        className={`relative flex h-14 flex-col items-center justify-center transition-colors duration-100 ${
                          isCurrent
                            ? "bg-[var(--accent)] text-white"
                            : isDone
                            ? "bg-[var(--accent-soft)] text-[var(--ink)]"
                            : "bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--bg)]"
                        }`}
                      >
                        <span className="font-display text-xl font-bold">{sym}</span>
                        {isDone && !isCurrent && (
                          <span className="text-[11px] font-semibold text-[var(--accent)]">완료</span>
                        )}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Stage 4: Compound Vowels + Confusion Pairs */}
            {activeStage.kind === "mixed" && (
              <div className="mt-4">
                <div className="flex gap-4 border-b border-[var(--line)] text-[var(--text-sm)]">
                  <button
                    onClick={() => setStage4SubMode("vowels")}
                    className={`relative py-2 font-medium ${
                      stage4SubMode === "vowels"
                        ? "text-[var(--ink)]"
                        : "text-[var(--ink-muted)]"
                    }`}
                  >
                    복합 모음 9개
                    {stage4SubMode === "vowels" && (
                      <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
                    )}
                  </button>
                  <button
                    onClick={() => setStage4SubMode("pairs")}
                    className={`relative py-2 font-medium ${
                      stage4SubMode === "pairs"
                        ? "text-[var(--ink)]"
                        : "text-[var(--ink-muted)]"
                    }`}
                  >
                    헷갈리는 쌍 비교
                    {stage4SubMode === "pairs" && (
                      <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
                    )}
                  </button>
                </div>

                {stage4SubMode === "vowels" ? (
                  <div className="mt-4 grid grid-cols-5 gap-px border border-[var(--line)] bg-[var(--line)]">
                    {activeStage.items.map((sym, idx) => {
                      const isCurrent = idx === stageItemIdx;
                      const isDone = stageDoneSet.has(sym);
                      return (
                        <button
                          key={sym}
                          onClick={() => setStageItemIdx(idx)}
                          className={`relative flex h-14 flex-col items-center justify-center transition-colors duration-100 ${
                            isCurrent
                              ? "bg-[var(--accent)] text-white"
                              : isDone
                              ? "bg-[var(--accent-soft)] text-[var(--ink)]"
                              : "bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--bg)]"
                          }`}
                        >
                          <span className="font-display text-xl font-bold">{sym}</span>
                          {isDone && !isCurrent && (
                            <span className="text-[11px] font-semibold text-[var(--accent)]">완료</span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                ) : (
                  <div className="mt-3 divide-y divide-[var(--line)] border-b border-[var(--line)]">
                    {CONFUSION_PAIR_DRILLS.map((drill, idx) => {
                      const active = idx === confusionIdx;
                      return (
                        <button
                          key={drill.id}
                          onClick={() => {
                            setConfusionIdx(idx);
                            setConfusionTurn(0);
                          }}
                          className={`w-full py-3 text-left transition-colors duration-100 ${
                            active ? "bg-[var(--accent-soft)] px-3" : "px-1 hover:bg-[var(--bg)]"
                          }`}
                        >
                          <div className="flex items-center justify-between">
                            <span className="font-display text-lg font-bold text-[var(--ink)]">
                              {drill.title}
                            </span>
                            {active && (
                              <span className="text-[var(--text-sm)] font-semibold text-[var(--accent)]">
                                현재 목표: {drill.pair[confusionTurn]}
                              </span>
                            )}
                          </div>
                          <p className="mt-1 text-[var(--text-sm)] text-[var(--ink-muted)]">
                            {drill.tip}
                          </p>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {/* Stage 5: Real-world Word & Custom Name Spelling */}
            {activeStage.kind === "word" && (
              <div className="mt-4">
                <div className="flex flex-wrap gap-4 border-y border-[var(--line)] py-4">
                  {(() => {
                    let runningIdx = 0;
                    return wordSteps.map((step, sIdx) => {
                      const start = runningIdx;
                      runningIdx += step.jamo.length;
                      const isSyllableDone = jamoCursor >= runningIdx;
                      return (
                        <div key={sIdx} className="flex flex-col items-start">
                          <span
                            className={`font-display text-3xl font-bold ${
                              isSyllableDone ? "text-[var(--accent)]" : "text-[var(--ink)]"
                            }`}
                          >
                            {step.syllable}
                          </span>
                          <div className="mt-2 flex gap-1.5">
                            {step.jamo.map((jm, jIdx) => {
                              const globalIdx = start + jIdx;
                              const isCurrent = globalIdx === jamoCursor;
                              const isDone = globalIdx < jamoCursor;
                              return (
                                <span
                                  key={jIdx}
                                  className={`inline-flex h-8 w-8 items-center justify-center border text-[var(--text-sm)] font-semibold ${
                                    isCurrent
                                      ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                                      : isDone
                                      ? "border-[var(--ink)] bg-[var(--ink)] text-white"
                                      : "border-[var(--line)] bg-[var(--bg)] text-[var(--ink-muted)]"
                                  }`}
                                >
                                  {jm}
                                </span>
                              );
                            })}
                          </div>
                        </div>
                      );
                    });
                  })()}
                </div>

                <div className="mt-4 grid grid-cols-3 gap-px border border-[var(--line)] bg-[var(--line)]">
                  {activeStage.items.map((word) => {
                    const isDone = stageDoneSet.has(word);
                    return (
                      <button
                        key={word}
                        onClick={() => {
                          setActiveWord(word);
                          setJamoCursor(0);
                        }}
                        className={`flex items-center justify-between px-3 py-2.5 text-left transition-colors duration-100 ${
                          activeWord === word
                            ? "bg-[var(--accent-soft)] font-semibold text-[var(--ink)]"
                            : "bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--bg)]"
                        }`}
                      >
                        <span>{word}</span>
                        {isDone && <Check className="h-3.5 w-3.5 text-[var(--accent)]" />}
                      </button>
                    );
                  })}
                </div>

                <form onSubmit={handleCustomWordSubmit} className="mt-4 flex gap-2">
                  <input
                    type="text"
                    value={customWordInput}
                    onChange={(e) => setCustomWordInput(e.target.value)}
                    placeholder="내 이름이나 단어 직접 입력 (예: 지민)"
                    maxLength={12}
                    className="min-h-[42px] flex-1 rounded-[2px] border border-[var(--line)] bg-[var(--bg)] px-3 text-[var(--text-sm)] text-[var(--ink)] placeholder:text-[var(--ink-muted)] focus:border-[var(--ink)] focus:outline-none"
                  />
                  <button
                    type="submit"
                    className="min-h-[42px] rounded-[2px] border border-[var(--line-strong)] px-4 text-[var(--text-sm)] font-semibold text-[var(--ink)] hover:bg-[var(--surface-muted)]"
                  >
                    적용
                  </button>
                </form>
              </div>
            )}

            {/* Calm Part-by-Part Check (visible on jamo/mixed modes when hand is steady) */}
            {evaluation && !evaluation.isMoving && evaluation.parts.length > 0 && (
              <div className="mt-5 border-t border-[var(--line)] pt-4">
                <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">손가락별 확인</div>
                <ul className="mt-2 divide-y divide-[var(--line)] text-[var(--text-sm)]">
                  {evaluation.parts.slice(0, 4).map((p) => (
                    <li key={p.partId} className="flex items-center justify-between py-2">
                      <span className="font-medium text-[var(--ink)]">{p.label}</span>
                      <span
                        className={
                          p.severity >= 1.45
                            ? "font-semibold text-[var(--accent)]"
                            : "text-[var(--ink-muted)]"
                        }
                      >
                        {p.severity >= 1.45
                          ? "조정 필요"
                          : p.severity >= 0.9
                          ? "거의 맞음"
                          : "정확함"}
                      </span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Session Telemetry & Controls Footer */}
          <div className="border-t border-[var(--line)] bg-[var(--bg)] px-4 py-4 sm:px-6">
            <div className="grid grid-cols-3 divide-x divide-[var(--line)] text-center tabular">
              <div>
                <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">완료</div>
                <div className="mt-0.5 text-lg font-bold text-[var(--ink)]">{completedCount}</div>
              </div>
              <div>
                <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">연속 성공</div>
                <div className="mt-0.5 text-lg font-bold text-[var(--accent)]">{streak}</div>
              </div>
              <div>
                <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">평균 일치도</div>
                <div className="mt-0.5 text-lg font-bold text-[var(--ink)]">{avgScore}%</div>
              </div>
            </div>

            <div className="mt-4 flex items-center justify-between">
              <button
                onClick={() => setProgress(resetLearningProgress())}
                className="text-[var(--text-sm)] text-[var(--ink-muted)] underline underline-offset-4 hover:text-[var(--ink)]"
              >
                진도 초기화
              </button>
              <button
                onClick={() => advanceTarget(evaluation?.similarityScore ?? 80)}
                className="inline-flex min-h-[38px] items-center gap-1.5 rounded-[2px] border border-[var(--line-strong)] px-3.5 py-1.5 text-[var(--text-sm)] font-medium text-[var(--ink)] transition-colors duration-150 hover:bg-[var(--surface-muted)]"
              >
                <SkipForward className="h-3.5 w-3.5" /> 다음 글자로 넘어가기
              </button>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
}
