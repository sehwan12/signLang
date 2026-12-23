import { useCallback, useMemo, useRef, useState } from "react";
import {
  Camera,
  CameraOff,
  Check,
  Copy,
  Delete,
  Eraser,
  SlidersHorizontal,
  Sparkles,
  Volume2,
  VolumeX,
} from "lucide-react";
import { api } from "../core/api";
import {
  BrowserMLPClassifier,
  HoldToCommitGate,
  type HoldGateStatus,
  type ModelWeights,
  type PredictionResult,
} from "../core/classifier";
import { mirrorLandmarksX } from "../core/features";
import { HangulAutomata } from "../core/hangulAutomata";
import { isTtsSupported, speakKorean, stopSpeaking } from "../core/tts";
import { useHandTracker, type FrameData } from "../hooks/useHandTracker";
import { SignGuideCard } from "./SignGuideCard";

interface TranslatorViewProps {
  weights: ModelWeights | null;
}

const QUICK_JAMO = [
  "ㄱ", "ㄴ", "ㄷ", "ㄹ", "ㅁ", "ㅂ", "ㅅ", "ㅇ", "ㅈ",
  "ㅎ", "ㅏ", "ㅓ", "ㅗ", "ㅜ", "ㅡ", "ㅣ", "ㅐ", "ㅔ",
];

export function TranslatorView({ weights }: TranslatorViewProps) {
  const automataRef = useRef(new HangulAutomata({ doubleConsonantShortcut: true }));
  const gateRef = useRef(new HoldToCommitGate());
  const lastHudPushRef = useRef(0);
  const emaConfRef = useRef(0);
  const emaMlpMsRef = useRef(0);

  const [text, setText] = useState("");
  const [composing, setComposing] = useState("");
  const [corrected, setCorrected] = useState<string | null>(null);
  const [correctProvider, setCorrectProvider] = useState<string | null>(null);
  const [isCorrecting, setIsCorrecting] = useState(false);
  const [copied, setCopied] = useState(false);

  // Settings
  const [holdDurationMs, setHoldDurationMs] = useState(800);
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.7);
  const [velocityThreshold, setVelocityThreshold] = useState(0.035);
  const [doubleConsonantShortcut, setDoubleConsonantShortcut] = useState(true);
  const [autoSpeakOnSpace, setAutoSpeakOnSpace] = useState(false);
  const [leftHandMode, setLeftHandMode] = useState(false);
  const [mirrorCamera, setMirrorCamera] = useState(true);
  const [mlpMs, setMlpMs] = useState(0);
  const [showSettings, setShowSettings] = useState(false);
  const [showBeginnerGuide, setShowBeginnerGuide] = useState(true);
  const [guideSymbol, setGuideSymbol] = useState("ㄱ");

  const [hud, setHud] = useState<{
    pred: PredictionResult | null;
    gate: HoldGateStatus;
  }>({
    pred: null,
    gate: {
      candidateSymbol: null,
      confidence: 0,
      progress: 0,
      committedSymbol: null,
      blockedBy: "none",
    },
  });

  const classifier = useMemo(
    () => (weights ? new BrowserMLPClassifier(weights) : null),
    [weights]
  );

  const syncAutomataState = useCallback(() => {
    setText(automataRef.current.getText());
    setComposing(automataRef.current.getComposingChar());
  }, []);

  const commitSymbol = useCallback(
    (symbol: string) => {
      automataRef.current.setDoubleConsonantShortcut(doubleConsonantShortcut);
      automataRef.current.input(symbol);
      syncAutomataState();
      setCorrected(null);

      if (symbol === "space" && autoSpeakOnSpace) {
        const words = automataRef.current.getText().trim().split(/\s+/);
        const lastWord = words[words.length - 1];
        if (lastWord) speakKorean(lastWord);
      }
    },
    [autoSpeakOnSpace, doubleConsonantShortcut, syncAutomataState]
  );

  const handleFrame = useCallback(
    (frame: FrameData) => {
      if (!classifier || !frame.landmarks) {
        const gate = gateRef.current.update(null, 0, frame.timestampMs, {
          holdDurationMs,
          cooldownMs: 450,
          confidenceThreshold,
          velocityThreshold,
        });
        emaConfRef.current = 0;
        if (frame.timestampMs - lastHudPushRef.current >= 120) {
          lastHudPushRef.current = frame.timestampMs;
          setHud({ pred: null, gate });
        }
        return;
      }

      const effectiveLandmarks = leftHandMode
        ? mirrorLandmarksX(frame.landmarks)
        : frame.landmarks;
      const t0 = performance.now();
      const pred = classifier.predictLandmarks(effectiveLandmarks);
      const inferMs = performance.now() - t0;
      emaMlpMsRef.current =
        emaMlpMsRef.current === 0
          ? inferMs
          : 0.2 * inferMs + 0.8 * emaMlpMsRef.current;

      const gate = gateRef.current.update(pred, frame.velocity, frame.timestampMs, {
        holdDurationMs,
        cooldownMs: 450,
        confidenceThreshold,
        velocityThreshold,
      });

      emaConfRef.current =
        emaConfRef.current === 0
          ? pred.confidence
          : 0.2 * pred.confidence + 0.8 * emaConfRef.current;

      if (gate.committedSymbol) {
        commitSymbol(gate.committedSymbol);
        lastHudPushRef.current = frame.timestampMs;
        setMlpMs(Math.round(emaMlpMsRef.current * 100) / 100);
        setHud({ pred: { ...pred, confidence: emaConfRef.current }, gate });
        return;
      }

      if (frame.timestampMs - lastHudPushRef.current >= 120) {
        lastHudPushRef.current = frame.timestampMs;
        setMlpMs(Math.round(emaMlpMsRef.current * 100) / 100);
        setHud({ pred: { ...pred, confidence: emaConfRef.current }, gate });
      }
    },
    [
      classifier,
      commitSymbol,
      confidenceThreshold,
      holdDurationMs,
      leftHandMode,
      velocityThreshold,
    ]
  );

  const {
    videoRef,
    canvasRef,
    isCameraActive,
    isModelLoading,
    error,
    fps,
    landmarkerMs,
    startCamera,
    stopCamera,
  } = useHandTracker(handleFrame);

  const handleCorrect = async () => {
    const raw = automataRef.current.getText().trim();
    if (!raw) return;
    setIsCorrecting(true);
    try {
      const res = await api.correctText(raw);
      setCorrected(res.corrected);
      setCorrectProvider(res.provider);
    } catch {
      setCorrected(raw);
      setCorrectProvider("error");
    } finally {
      setIsCorrecting(false);
    }
  };

  const handleCopy = async () => {
    const target = corrected ?? text;
    if (!target) return;
    await navigator.clipboard.writeText(target);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  };

  const displayCommitted = composing
    ? text.slice(0, Math.max(0, text.length - composing.length))
    : text;

  const statusText =
    hud.gate.blockedBy === "velocity"
      ? "이동 중 대기"
      : hud.gate.blockedBy === "confidence"
      ? "신뢰도 부족"
      : hud.gate.blockedBy === "cooldown"
      ? "입력 완료"
      : hud.pred
      ? "인식 안정"
      : "손 대기 중";

  return (
    <div className="grid grid-cols-1 lg:min-h-[calc(100vh-3.5rem)] lg:grid-cols-12">
      {/* Left 7 cols: Optical Input & Signal Readout */}
      <section className="flex flex-col border-b border-[var(--line)] lg:col-span-7 lg:border-b-0 lg:border-r">
        {/* Viewport header strip */}
        <div className="flex items-center justify-between gap-2 border-b border-[var(--line)] px-4 py-3 sm:px-6">
          <h1 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
            카메라 화면
          </h1>
          <div className="flex items-center gap-3 text-[var(--text-sm)] tabular sm:gap-4">
            {leftHandMode && (
              <span className="border border-[var(--line)] px-1.5 py-0.5 text-[11px] font-medium text-[var(--ink-muted)]">
                왼손 모드
              </span>
            )}
            {isCameraActive && (
              <>
                <span className="hidden text-[var(--ink-muted)] sm:inline">
                  MP {landmarkerMs.toFixed(1)}ms · MLP {mlpMs.toFixed(2)}ms
                </span>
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

        {/* Sharp 0px Camera Frame */}
        <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#1a1a18] sm:aspect-video">
          <video
            ref={videoRef}
            playsInline
            muted
            className={`h-full w-full object-cover ${mirrorCamera ? "-scale-x-100" : ""}`}
          />
          <canvas
            ref={canvasRef}
            className={`pointer-events-none absolute inset-0 h-full w-full object-cover ${
              mirrorCamera ? "-scale-x-100" : ""
            }`}
          />

          {!isCameraActive && (
            <div className="absolute inset-0 flex flex-col items-center justify-center bg-[var(--surface-muted)] px-5 py-6 text-center">
              <svg
                width="44"
                height="44"
                viewBox="0 0 48 48"
                fill="none"
                aria-hidden="true"
                className="mb-3 text-[var(--ink-muted)] sm:mb-4"
              >
                <path d="M4 14V4H14" stroke="currentColor" strokeWidth="1.5" />
                <path d="M34 4H44V14" stroke="currentColor" strokeWidth="1.5" />
                <path d="M44 34V44H34" stroke="currentColor" strokeWidth="1.5" />
                <path d="M14 44H4V34" stroke="currentColor" strokeWidth="1.5" />
                <circle cx="24" cy="24" r="3" fill="#e1560d" />
              </svg>
              <p className="text-[var(--text-body)] font-medium text-[var(--ink)]">
                카메라로 손모양을 보여주면 한글로 바꿔드립니다
              </p>
              <p className="mt-1 hidden max-w-md text-[var(--text-sm)] text-[var(--ink-muted)] sm:block">
                모든 인식은 내 기기에서 바로 처리되며, 카메라 영상은 외부로 저장되지 않습니다.
              </p>
              <button
                onClick={startCamera}
                disabled={isModelLoading || !classifier}
                className="mt-4 inline-flex min-h-[44px] items-center gap-2 rounded-[2px] bg-[var(--accent)] px-5 py-2.5 text-[var(--text-sm)] font-semibold text-white transition-colors duration-150 hover:bg-[var(--accent-hover)] disabled:opacity-40 sm:mt-5"
              >
                <Camera className="h-4 w-4" />
                {isModelLoading ? "카메라 준비 중..." : "카메라 켜기"}
              </button>
              {error && (
                <p className="mt-3 text-[var(--text-sm)] text-[var(--danger)]">{error}</p>
              )}
            </div>
          )}
        </div>

        {/* Hairline Signal Readout Strip (responsive: 1-col stacked on mobile -> 3-col on sm+) */}
        <div className="relative border-b border-[var(--line)] bg-[var(--surface)]">
          <div className="h-[2px] w-full bg-[var(--line)]">
            <div
              className="h-full bg-[var(--accent)] transition-[width] duration-75"
              style={{ width: `${Math.round(hud.gate.progress * 100)}%` }}
            />
          </div>

          <div className="grid grid-cols-1 divide-y divide-[var(--line)] sm:grid-cols-3 sm:divide-x sm:divide-y-0">
            <div className="flex items-center justify-between px-4 py-3 sm:block sm:px-6 sm:py-3.5">
              <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">인식된 글자</div>
              <div className="flex items-baseline gap-2.5 sm:mt-1">
                <span className="font-display text-2xl font-bold text-[var(--ink)]">
                  {hud.pred ? hud.pred.symbol : "—"}
                </span>
                <span className="text-[var(--text-sm)] font-medium text-[var(--ink-muted)] tabular">
                  {hud.pred ? `${Math.round(hud.pred.confidence * 100)}%` : ""}
                </span>
              </div>
            </div>

            <div className="flex items-center justify-between px-4 py-3 sm:block sm:px-5 sm:py-3.5">
              <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">비슷한 글자</div>
              <div className="flex flex-wrap justify-end gap-x-3 gap-y-1 text-[var(--text-sm)] tabular text-[var(--ink)] sm:mt-2 sm:justify-start">
                {hud.pred ? (
                  hud.pred.topK.map((item, i) => (
                    <span
                      key={item.labelId}
                      className={i === 0 ? "font-semibold" : "text-[var(--ink-muted)]"}
                    >
                      {item.symbol} {Math.round(item.confidence * 100)}%
                    </span>
                  ))
                ) : (
                  <span className="text-[var(--ink-muted)]">손을 보여주세요</span>
                )}
              </div>
            </div>

            <div className="flex items-center justify-between px-4 py-3 sm:block sm:px-6 sm:py-3.5">
              <div className="flex items-center gap-2 text-[var(--text-sm)] text-[var(--ink-muted)] sm:justify-between">
                <span>입력 진행</span>
                <span className="tabular font-medium text-[var(--ink)]">
                  {Math.round(hud.gate.progress * 100)}%
                </span>
              </div>
              <div
                className={`text-[var(--text-sm)] font-medium sm:mt-2 ${
                  hud.gate.blockedBy === "cooldown"
                    ? "text-[var(--accent)]"
                    : "text-[var(--ink)]"
                }`}
              >
                {statusText}
              </div>
            </div>
          </div>
        </div>

        {/* Collapsible Sensitivity Controls */}
        <div className="px-4 py-3.5 sm:px-6">
          <button
            onClick={() => setShowSettings((v) => !v)}
            className="flex min-h-[36px] w-full items-center justify-between text-[var(--text-sm)] font-medium text-[var(--ink)]"
          >
            <span className="flex items-center gap-2">
              <SlidersHorizontal className="h-4 w-4 text-[var(--ink-muted)]" />
              인식 및 입력 설정
            </span>
            <span className="text-[var(--ink-muted)]">{showSettings ? "접기" : "펼치기"}</span>
          </button>

          {showSettings && (
            <div className="mt-4 grid grid-cols-1 gap-x-8 gap-y-5 border-t border-[var(--line)] pt-4 sm:grid-cols-2">
              <label className="flex flex-col gap-2 text-[var(--text-sm)]">
                <div className="flex justify-between">
                  <span className="text-[var(--ink-muted)]">글자 입력 대기 시간</span>
                  <span className="tabular font-medium">{(holdDurationMs / 1000).toFixed(2)}초</span>
                </div>
                <input
                  type="range"
                  min={300}
                  max={1500}
                  step={50}
                  value={holdDurationMs}
                  onChange={(e) => setHoldDurationMs(Number(e.target.value))}
                  className="te-slider"
                />
              </label>

              <label className="flex flex-col gap-2 text-[var(--text-sm)]">
                <div className="flex justify-between">
                  <span className="text-[var(--ink-muted)]">인식 정확도 기준</span>
                  <span className="tabular font-medium">{Math.round(confidenceThreshold * 100)}%</span>
                </div>
                <input
                  type="range"
                  min={0.5}
                  max={0.95}
                  step={0.05}
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                  className="te-slider"
                />
              </label>

              <label className="flex flex-col gap-2 text-[var(--text-sm)]">
                <div className="flex justify-between">
                  <span className="text-[var(--ink-muted)]">손 흔들림 허용</span>
                  <span className="tabular font-medium">{velocityThreshold.toFixed(3)}</span>
                </div>
                <input
                  type="range"
                  min={0.01}
                  max={0.08}
                  step={0.005}
                  value={velocityThreshold}
                  onChange={(e) => setVelocityThreshold(Number(e.target.value))}
                  className="te-slider"
                />
              </label>

              <div className="flex flex-col justify-center gap-3 text-[var(--text-sm)]">
                <label className="flex cursor-pointer items-center gap-2.5 text-[var(--ink)]">
                  <input
                    type="checkbox"
                    checked={doubleConsonantShortcut}
                    onChange={(e) => setDoubleConsonantShortcut(e.target.checked)}
                    className="h-4 w-4 accent-[var(--accent)]"
                  />
                  같은 자음 2연속 입력 시 쌍자음 변환
                </label>
                <label className="flex cursor-pointer items-center gap-2.5 text-[var(--ink)]">
                  <input
                    type="checkbox"
                    checked={autoSpeakOnSpace}
                    onChange={(e) => setAutoSpeakOnSpace(e.target.checked)}
                    className="h-4 w-4 accent-[var(--accent)]"
                  />
                  띄어쓰기마다 직전 단어 자동 읽기
                </label>
                <label className="flex cursor-pointer items-center gap-2.5 text-[var(--ink)]">
                  <input
                    type="checkbox"
                    checked={leftHandMode}
                    onChange={(e) => setLeftHandMode(e.target.checked)}
                    className="h-4 w-4 accent-[var(--accent)]"
                  />
                  왼손 모드 (좌표 좌우 반전 정규화)
                </label>
                <label className="flex cursor-pointer items-center gap-2.5 text-[var(--ink)]">
                  <input
                    type="checkbox"
                    checked={mirrorCamera}
                    onChange={(e) => setMirrorCamera(e.target.checked)}
                    className="h-4 w-4 accent-[var(--accent)]"
                  />
                  카메라 거울 모드 (화면 좌우 반전)
                </label>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Right 5 cols: Hangul Output Sheet & Responsive Key Matrix */}
      <section className="flex flex-col bg-[var(--surface)] lg:col-span-5">
        {/* Output header */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] px-4 py-3 sm:px-6">
          <h2 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
            번역 결과
          </h2>
          <div className="flex items-center gap-3 text-[var(--text-sm)]">
            <button
              onClick={() => commitSymbol("backspace")}
              title="자소 삭제"
              className="flex items-center gap-1 py-1 text-[var(--ink-muted)] transition-colors duration-150 hover:text-[var(--ink)]"
            >
              <Delete className="h-4 w-4" /> 삭제
            </button>
            <button
              onClick={() => commitSymbol("clear")}
              title="전체 삭제"
              className="flex items-center gap-1 py-1 text-[var(--ink-muted)] transition-colors duration-150 hover:text-[var(--ink)]"
            >
              <Eraser className="h-4 w-4" /> 비우기
            </button>
            <button
              onClick={handleCopy}
              title="복사"
              className="flex items-center gap-1 py-1 font-medium text-[var(--ink)] transition-opacity duration-150 hover:opacity-70"
            >
              {copied ? (
                <Check className="h-4 w-4 text-[var(--accent)]" />
              ) : (
                <Copy className="h-4 w-4" />
              )}
              {copied ? "복사됨" : "복사"}
            </button>
          </div>
        </div>

        {/* Open Korean typography composition sheet */}
        <div className="flex flex-1 flex-col justify-between px-4 py-5 sm:px-6 sm:py-6">
          <div>
            <div className="min-h-28 break-keep text-2xl font-medium leading-snug tracking-tight text-[var(--ink)] sm:min-h-40 sm:text-[1.75rem]">
              {text ? (
                <>
                  <span>{displayCommitted}</span>
                  {composing && (
                    <span className="border-b-2 border-[var(--accent)] bg-[var(--accent-soft)] px-0.5 text-[var(--ink)]">
                      {composing}
                    </span>
                  )}
                </>
              ) : (
                <p className="text-[var(--text-body)] font-normal text-[var(--ink-muted)]">
                  손모양을 잠시 유지하거나, 아래 글자를 눌러 한글이 어떻게 만들어지는지 확인해 보세요.
                </p>
              )}
            </div>

            {corrected !== null && (
              <div className="mt-5 border-l-2 border-[var(--accent)] pl-4">
                <div className="flex items-center justify-between text-[var(--text-sm)] text-[var(--ink-muted)]">
                  <span>교정된 문장</span>
                  <span>{correctProvider}</span>
                </div>
                <p className="mt-1 text-[var(--text-heading)] font-medium text-[var(--ink)]">
                  {corrected}
                </p>
              </div>
            )}
          </div>

          {/* Responsive Action Row */}
          <div className="mt-6 border-t border-[var(--line)] pt-5 sm:mt-8">
            <div className="grid grid-cols-1 gap-2.5 sm:flex sm:items-center">
              <button
                onClick={() => speakKorean(corrected ?? text)}
                disabled={!isTtsSupported() || !(corrected ?? text).trim()}
                className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-[2px] bg-[var(--ink)] px-4 py-2.5 text-[var(--text-sm)] font-semibold text-white transition-colors duration-150 hover:bg-[var(--accent)] disabled:opacity-35"
              >
                <Volume2 className="h-4 w-4" /> 음성으로 읽기
              </button>

              <div className="flex gap-2.5">
                <button
                  onClick={handleCorrect}
                  disabled={isCorrecting || !text.trim()}
                  className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-[2px] border border-[var(--line-strong)] px-4 py-2.5 text-[var(--text-sm)] font-semibold text-[var(--ink)] transition-colors duration-150 hover:bg-[var(--surface-muted)] disabled:opacity-35 sm:flex-none"
                >
                  <Sparkles className="h-4 w-4" />
                  {isCorrecting ? "교정 중..." : "문장 자동 교정"}
                </button>

                <button
                  onClick={stopSpeaking}
                  title="음성 중지"
                  aria-label="음성 중지"
                  className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded-[2px] border border-[var(--line)] text-[var(--ink-muted)] transition-colors duration-150 hover:border-[var(--ink)] hover:text-[var(--ink)]"
                >
                  <VolumeX className="h-4 w-4" />
                </button>
              </div>
            </div>
            <p className="mt-2.5 text-[var(--text-sm)] text-[var(--ink-muted)]">
              문장 자동 교정 시 입력한 텍스트가 교정 서버로 전송될 수 있습니다. 민감한 개인정보 입력에 주의해 주세요.
            </p>
          </div>
        </div>

        {/* Responsive 1px Hairline Key Matrix (6 cols on mobile -> 9 cols on sm+) */}
        <div className="border-t border-[var(--line)] bg-[var(--bg)]">
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 text-[var(--text-sm)] sm:px-6">
            <div className="flex items-center gap-3">
              <span className="text-[var(--ink-muted)]">손모양 가이드 · 눌러보기</span>
              <button
                onClick={() => setShowBeginnerGuide((v) => !v)}
                className="font-medium text-[var(--accent)] underline underline-offset-4 transition-opacity duration-150 hover:opacity-75"
              >
                {showBeginnerGuide ? "그림 숨기기" : "그림 보기"}
              </button>
            </div>
            <button
              onClick={() => commitSymbol("space")}
              className="py-1 font-medium text-[var(--ink)] underline underline-offset-4 transition-opacity duration-150 hover:opacity-70"
            >
              띄어쓰기 (Space)
            </button>
          </div>

          {showBeginnerGuide && <SignGuideCard symbol={guideSymbol} compact />}

          <div className="grid grid-cols-6 gap-px border-t border-[var(--line)] bg-[var(--line)] sm:grid-cols-9">
            {QUICK_JAMO.map((j) => (
              <button
                key={j}
                onMouseEnter={() => setGuideSymbol(j)}
                onFocus={() => setGuideSymbol(j)}
                onClick={() => {
                  setGuideSymbol(j);
                  commitSymbol(j);
                }}
                className={`flex h-12 items-center justify-center text-[var(--text-body)] font-medium transition-colors duration-100 sm:h-11 ${
                  showBeginnerGuide && guideSymbol === j
                    ? "bg-[var(--accent-soft)] text-[var(--ink)]"
                    : "bg-[var(--surface)] text-[var(--ink)] hover:bg-[var(--surface-muted)]"
                } active:bg-[var(--accent)] active:text-white`}
              >
                {j}
              </button>
            ))}
          </div>
        </div>
      </section>
    </div>
  );
}
