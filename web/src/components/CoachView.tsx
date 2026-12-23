import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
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
import { evaluatePosture, type PostureEvaluation } from "../core/coach";
import {
  CONFUSION_PAIR_DRILLS,
  decomposeHangul,
  PRESET_WORD_DRILLS,
} from "../core/drills";
import {
  extractEnhanced94Features,
  extractLegacy15Features,
} from "../core/features";
import { speakKorean } from "../core/tts";
import { useHandTracker, type FrameData } from "../hooks/useHandTracker";
import { SignGuideCard } from "./SignGuideCard";

interface CoachViewProps {
  weights: ModelWeights | null;
}

type DrillMode = "jamo" | "confusion" | "word";

const HOLD_TO_PASS_MS = 700;
const CALIBRATION_FRAMES = 15;

export function CoachView({ weights }: CoachViewProps) {
  const [mode, setMode] = useState<DrillMode>("word");
  const [selectedJamoSymbol, setSelectedJamoSymbol] = useState("ㄱ");
  const [confusionIdx, setConfusionIdx] = useState(0);
  const [confusionTurn, setConfusionTurn] = useState<0 | 1>(0);

  // Word / Visual Phonics Drill state
  const [activeWord, setActiveWord] = useState(PRESET_WORD_DRILLS[0].word);
  const [customWordInput, setCustomWordInput] = useState("");
  const [jamoCursor, setJamoCursor] = useState(0);

  // Session telemetry
  const [completedCount, setCompletedCount] = useState(0);
  const [streak, setStreak] = useState(0);
  const [scoreSum, setScoreSum] = useState(0);
  const [passBanner, setPassBanner] = useState<string | null>(null);

  // Local IndexedDB Calibration
  const [calibration, setCalibration] = useState<CalibrationProfile | null>(null);
  const [isCalibrating, setIsCalibrating] = useState(false);
  const [calibCount, setCalibCount] = useState(0);
  const [calibMsg, setCalibMsg] = useState<string | null>(null);

  // Live evaluation state
  const [evaluation, setEvaluation] = useState<PostureEvaluation | null>(null);
  const [passProgress, setPassProgress] = useState(0);

  const highlightJointsRef = useRef<number[]>([]);
  const holdStartRef = useRef<number | null>(null);
  const cooldownUntilRef = useRef<number>(0);
  const calibratingRef = useRef(false);
  const calibBufferRef = useRef<Float32Array[]>([]);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const classifier = useMemo(
    () => (weights ? new BrowserMLPClassifier(weights) : null),
    [weights]
  );

  // Map symbol -> labelId from active model weights
  const symbolToId = useMemo(() => {
    const map = new Map<string, number>();
    if (!weights) return map;
    weights.classes.forEach((id, idx) => {
      const sym = weights.class_symbols[idx];
      if (sym) map.set(sym, id);
    });
    return map;
  }, [weights]);

  const availableJamo = useMemo(() => {
    if (!weights) return [];
    return weights.class_symbols.filter(
      (s) => s !== "clear" && s !== "space" && s !== "backspace"
    );
  }, [weights]);

  // Decomposed syllables for word drill
  const wordSteps = useMemo(() => decomposeHangul(activeWord), [activeWord]);
  const flatWordJamo = useMemo(
    () => wordSteps.flatMap((s) => s.jamo),
    [wordSteps]
  );

  // Determine current target symbol
  const targetSymbol = useMemo(() => {
    if (mode === "jamo") return selectedJamoSymbol;
    if (mode === "confusion") {
      return CONFUSION_PAIR_DRILLS[confusionIdx].pair[confusionTurn];
    }
    return flatWordJamo[jamoCursor] ?? flatWordJamo[0] ?? "ㄱ";
  }, [mode, selectedJamoSymbol, confusionIdx, confusionTurn, flatWordJamo, jamoCursor]);

  const targetLabelId = symbolToId.get(targetSymbol) ?? -1;

  // Load saved IndexedDB calibration on mount
  useEffect(() => {
    void loadCalibrationProfile().then((prof) => {
      if (prof) setCalibration(prof);
    });
  }, []);

  const advanceTarget = useCallback(
    (score: number) => {
      setCompletedCount((c) => c + 1);
      setStreak((s) => s + 1);
      setScoreSum((sum) => sum + score);

      if (mode === "confusion") {
        setConfusionTurn((t) => (t === 0 ? 1 : 0));
        setPassBanner(`'${targetSymbol}' 통과 (${score}%)`);
      } else if (mode === "word") {
        const next = jamoCursor + 1;
        if (next >= flatWordJamo.length) {
          setPassBanner(`'${activeWord}' 단어 완성!`);
          speakKorean(activeWord);
          setJamoCursor(0);
        } else {
          setPassBanner(`'${targetSymbol}' 통과`);
          setJamoCursor(next);
        }
      } else {
        setPassBanner(`'${targetSymbol}' 자세 통과 (${score}%)`);
      }
      window.setTimeout(() => setPassBanner(null), 1400);
    },
    [activeWord, flatWordJamo.length, jamoCursor, mode, targetSymbol]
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
    setCalibMsg(`'${targetSymbol}' 내 손 맞춤 보정 완료 (${batch.length}프레임 로컬 저장)`);
  }, [calibration, targetLabelId, targetSymbol, weights]);

  const handleFrame = useCallback(
    (frame: FrameData) => {
      if (!weights || !frame.landmarks || targetLabelId < 0) {
        highlightJointsRef.current = [];
        holdStartRef.current = null;
        setPassProgress(0);
        setEvaluation(null);
        return;
      }

      // Calibration recording branch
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

      const ev = evaluatePosture(
        frame.landmarks,
        targetLabelId,
        targetSymbol,
        weights,
        calibration,
        classifier
      );
      highlightJointsRef.current = ev.deviantJoints;
      setEvaluation(ev);

      if (frame.timestampMs < cooldownUntilRef.current) {
        holdStartRef.current = null;
        setPassProgress(0);
        return;
      }

      if (ev.isMatched && frame.velocity < 0.04) {
        if (holdStartRef.current === null) {
          holdStartRef.current = frame.timestampMs;
        }
        const elapsed = frame.timestampMs - holdStartRef.current;
        const pct = Math.min(1, elapsed / HOLD_TO_PASS_MS);
        setPassProgress(pct);
        if (pct >= 1) {
          holdStartRef.current = null;
          cooldownUntilRef.current = frame.timestampMs + 600;
          setPassProgress(0);
          advanceTarget(ev.similarityScore);
        }
      } else {
        holdStartRef.current = null;
        setPassProgress(0);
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
    a.download = `signlang-calibration-${calibration.featureMode}.json`;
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
      setCalibMsg(`프로파일을 불러왔습니다 (${Object.keys(parsed.entries).length}종)`);
    } catch (err) {
      setCalibMsg(err instanceof Error ? err.message : "프로파일 불러오기 실패");
    } finally {
      e.target.value = "";
    }
  };

  const handleClearCalibration = async () => {
    await clearCalibrationProfile();
    setCalibration(null);
    setCalibMsg("로컬 캘리브레이션 프로파일을 초기화했습니다.");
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

  return (
    <div className="grid grid-cols-1 lg:min-h-[calc(100vh-3.5rem)] lg:grid-cols-12">
      {/* Left 7 cols: Optical Coaching Viewport + Real-time Geometry Feedback + Calibration */}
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

        {/* Camera frame with deviant joint highlighting */}
        <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#1a1a18] sm:aspect-video">
          <video ref={videoRef} playsInline muted className="h-full w-full -scale-x-100 object-cover" />
          <canvas
            ref={canvasRef}
            className="pointer-events-none absolute inset-0 h-full w-full -scale-x-100 object-cover"
          />

          {!isCameraActive && (
            <div className="absolute inset-0 flex flex-col items-center justify-center bg-[var(--surface-muted)] px-5 py-6 text-center">
              <p className="text-[var(--text-body)] font-medium text-[var(--ink)]">
                내 손모양을 보고 어느 손가락을 고치면 좋을지 바로 알려드립니다
              </p>
              <p className="mt-1 hidden max-w-md text-[var(--text-sm)] text-[var(--ink-muted)] sm:block">
                고쳐야 할 손가락은 화면에 주황색 동그라미로 표시됩니다.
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

        {/* 2px Hold-to-pass gauge + Live Coaching Readout */}
        <div className="border-b border-[var(--line)] bg-[var(--surface)]">
          <div className="h-[2px] w-full bg-[var(--line)]">
            <div
              className="h-full bg-[var(--accent)] transition-[width] duration-75"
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
                  evaluation.isMatched ? (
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

        {/* On-Device Personal Calibration Bar (IndexedDB) */}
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

      {/* Right 5 cols: Target Sign Guide Illustration + Drill Modes */}
      <section className="flex flex-col bg-[var(--surface)] lg:col-span-5">
        {/* Live Step-by-Step Hand Illustration Guide for Current Target */}
        <SignGuideCard symbol={targetSymbol} />

        {/* Mode tabs */}
        <div className="grid grid-cols-3 border-b border-[var(--line)] text-[var(--text-sm)]">
          {(
            [
              ["word", "단어 연습"],
              ["confusion", "헷갈리는 글자"],
              ["jamo", "글자별 연습"],
            ] as const
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setMode(id)}
              className={`relative py-3 text-center font-medium transition-colors duration-150 ${
                mode === id
                  ? "text-[var(--ink)]"
                  : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
              }`}
            >
              {label}
              {mode === id && (
                <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
              )}
            </button>
          ))}
        </div>

        {/* Active Drill Body */}
        <div className="flex-1 px-4 py-5 sm:px-6">
          {mode === "word" && (
            <div>
              <div className="flex items-center justify-between">
                <h2 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
                  단어 따라 만들기
                </h2>
                <button
                  onClick={() => speakKorean(activeWord)}
                  className="inline-flex items-center gap-1 text-[var(--text-sm)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
                >
                  <Volume2 className="h-4 w-4" /> 발음 듣기
                </button>
              </div>

              {/* Syllable-by-syllable visual phonics board */}
              <div className="mt-4 flex flex-wrap gap-4 border-y border-[var(--line)] py-5">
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

              {/* Preset words */}
              <div className="mt-5">
                <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">추천 연습 단어</div>
                <div className="mt-2 grid grid-cols-3 gap-px border border-[var(--line)] bg-[var(--line)]">
                  {PRESET_WORD_DRILLS.map((item) => (
                    <button
                      key={item.word}
                      onClick={() => {
                        setActiveWord(item.word);
                        setJamoCursor(0);
                      }}
                      className={`px-3 py-2.5 text-left transition-colors duration-100 ${
                        activeWord === item.word
                          ? "bg-[var(--accent-soft)] text-[var(--ink)] font-semibold"
                          : "bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--bg)]"
                      }`}
                    >
                      <div className="text-[var(--text-body)]">{item.word}</div>
                    </button>
                  ))}
                </div>
              </div>

              {/* Custom word / name dictation input */}
              <form onSubmit={handleCustomWordSubmit} className="mt-5 flex gap-2">
                <input
                  type="text"
                  value={customWordInput}
                  onChange={(e) => setCustomWordInput(e.target.value)}
                  placeholder="직접 단어 또는 이름 입력 (예: 서울)"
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

          {mode === "confusion" && (
            <div>
              <h2 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
                헷갈리는 글자 연습
              </h2>
              <p className="mt-1 text-[var(--text-sm)] text-[var(--ink-muted)]">
                손모양이 비슷해서 헷갈리기 쉬운 글자를 번갈아 따라 해 보세요.
              </p>

              <div className="mt-4 divide-y divide-[var(--line)] border-y border-[var(--line)]">
                {CONFUSION_PAIR_DRILLS.map((drill, idx) => {
                  const active = idx === confusionIdx;
                  return (
                    <button
                      key={drill.id}
                      onClick={() => {
                        setConfusionIdx(idx);
                        setConfusionTurn(0);
                      }}
                      className={`w-full py-3.5 text-left transition-colors duration-100 ${
                        active ? "bg-[var(--accent-soft)] px-3" : "hover:bg-[var(--bg)] px-1"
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
            </div>
          )}

          {mode === "jamo" && (
            <div>
              <h2 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
                글자별 손모양 연습
              </h2>
              <p className="mt-1 text-[var(--text-sm)] text-[var(--ink-muted)]">
                연습하고 싶은 글자를 고르면 손가락별로 잘 맞는지 바로 알려드립니다.
              </p>

              <div className="mt-4 grid grid-cols-6 gap-px border border-[var(--line)] bg-[var(--line)] sm:grid-cols-7">
                {availableJamo.map((sym) => (
                  <button
                    key={sym}
                    onClick={() => setSelectedJamoSymbol(sym)}
                    className={`flex h-11 items-center justify-center text-[var(--text-body)] font-medium transition-colors duration-100 ${
                      selectedJamoSymbol === sym
                        ? "bg-[var(--accent)] text-white"
                        : "bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--bg)]"
                    }`}
                  >
                    {sym}
                  </button>
                ))}
              </div>

              {evaluation && evaluation.parts.length > 0 && (
                <div className="mt-5 border-t border-[var(--line)] pt-4">
                  <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">
                    손가락별 확인
                  </div>
                  <ul className="mt-2 divide-y divide-[var(--line)] text-[var(--text-sm)]">
                    {evaluation.parts.slice(0, 5).map((p) => (
                      <li key={p.partId} className="flex items-center justify-between py-2">
                        <span className="font-medium text-[var(--ink)]">{p.label}</span>
                        <span
                          className={
                            p.severity >= 1.35
                              ? "font-semibold text-[var(--accent)]"
                              : "text-[var(--ink-muted)]"
                          }
                        >
                          {p.severity >= 1.35
                            ? "조정 필요"
                            : p.severity >= 0.85
                            ? "거의 맞음"
                            : "정확함"}
                        </span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Session Telemetry & Quick Skip Footer */}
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

          <div className="mt-4 flex justify-end">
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
  );
}
