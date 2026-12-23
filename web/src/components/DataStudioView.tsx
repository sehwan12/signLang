import { useCallback, useEffect, useRef, useState } from "react";
import {
  BookOpen,
  Camera,
  CameraOff,
  Play,
  RefreshCw,
  Trash2,
} from "lucide-react";
import { api, type TrainResponse } from "../core/api";
import type { HandLandmarks } from "../core/features";
import type { LabelInfo } from "../core/labels";
import { useHandTracker, type FrameData } from "../hooks/useHandTracker";
import { SignGuideCard } from "./SignGuideCard";

interface DataStudioViewProps {
  onModelUpdated: () => Promise<void>;
}

export function DataStudioView({ onModelUpdated }: DataStudioViewProps) {
  const [labels, setLabels] = useState<LabelInfo[]>([]);
  const [category, setCategory] = useState<"consonant" | "vowel" | "control">("consonant");
  const [selectedLabel, setSelectedLabel] = useState<LabelInfo | null>(null);
  const [targetFrames, setTargetFrames] = useState(30);
  const [countdown, setCountdown] = useState<number | null>(null);
  const [capturedCount, setCapturedCount] = useState(0);
  const [isRecording, setIsRecording] = useState(false);
  const [isTraining, setIsTraining] = useState(false);
  const [trainResult, setTrainResult] = useState<TrainResponse | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [showGuide, setShowGuide] = useState(false);
  const [isStaticMode, setIsStaticMode] = useState(false);

  const recordingRef = useRef(false);
  const bufferRef = useRef<HandLandmarks[]>([]);
  const targetFramesRef = useRef(targetFrames);
  targetFramesRef.current = targetFrames;
  const selectedLabelRef = useRef<LabelInfo | null>(null);
  selectedLabelRef.current = selectedLabel;

  const fetchLabels = useCallback(async () => {
    const res = await api.labels();
    setLabels(res.labels);
    setIsStaticMode(Boolean(res.static_mode));
    if (!selectedLabelRef.current && res.labels.length > 0) {
      setSelectedLabel(res.labels[0]);
    }
  }, []);

  useEffect(() => {
    void fetchLabels();
  }, [fetchLabels]);

  const finishRecording = useCallback(async () => {
    recordingRef.current = false;
    setIsRecording(false);
    const label = selectedLabelRef.current;
    const batch = bufferRef.current.slice();
    bufferRef.current = [];

    if (!label || batch.length === 0) return;
    try {
      const res = await api.uploadSamples(label.id, batch);
      setStatusMsg(`'${label.symbol}' 라벨에 94차원 샘플 ${res.added}개를 저장했습니다.`);
      await fetchLabels();
    } catch (e) {
      setStatusMsg(e instanceof Error ? e.message : "샘플 저장에 실패했습니다.");
    }
  }, [fetchLabels]);

  const handleFrame = useCallback(
    (frame: FrameData) => {
      if (!recordingRef.current || !frame.landmarks) return;
      bufferRef.current.push(frame.landmarks);
      setCapturedCount(bufferRef.current.length);
      if (bufferRef.current.length >= targetFramesRef.current) {
        void finishRecording();
      }
    },
    [finishRecording]
  );

  const { videoRef, canvasRef, isCameraActive, isModelLoading, startCamera, stopCamera } =
    useHandTracker(handleFrame);

  const startCaptureFlow = () => {
    if (!selectedLabel || !isCameraActive || isRecording) return;
    setStatusMsg(null);
    setCapturedCount(0);
    bufferRef.current = [];

    let sec = 3;
    setCountdown(sec);
    const timer = window.setInterval(() => {
      sec -= 1;
      if (sec <= 0) {
        window.clearInterval(timer);
        setCountdown(null);
        recordingRef.current = true;
        setIsRecording(true);
      } else {
        setCountdown(sec);
      }
    }, 1000);
  };

  const handleDeleteLabel = async (label: LabelInfo) => {
    const res = await api.deleteSamples(label.id);
    setStatusMsg(`'${label.symbol}' 94차원 샘플 ${res.deleted}개를 삭제했습니다.`);
    await fetchLabels();
  };

  const handleTrain = async (mode: "auto" | "enhanced94" | "legacy15") => {
    setIsTraining(true);
    setStatusMsg(null);
    try {
      const res = await api.train(mode);
      setTrainResult(res);
      setStatusMsg(
        `모델 학습 완료 (${res.feature_mode}, CV 정확도 ${
          res.metrics.cv_accuracy !== null
            ? `${(res.metrics.cv_accuracy * 100).toFixed(1)}%`
            : "N/A"
        })`
      );
      await onModelUpdated();
    } catch (e) {
      setStatusMsg(e instanceof Error ? e.message : "모델 학습에 실패했습니다.");
    } finally {
      setIsTraining(false);
    }
  };

  const filteredLabels = labels.filter((l) => l.category === category);
  const totalV2 = labels.reduce((acc, l) => acc + l.v2_count, 0);
  const readyV2Classes = labels.filter((l) => l.v2_count >= 5).length;

  return (
    <div className="grid grid-cols-1 lg:min-h-[calc(100vh-3.5rem)] lg:grid-cols-12">
      {/* Left 5 cols: Capture Rig & Training Table */}
      <section className="flex flex-col border-b border-[var(--line)] lg:col-span-5 lg:border-b-0 lg:border-r">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--line)] px-4 py-3 sm:px-6">
          <h1 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
            내 손모양 촬영
          </h1>
          <div className="flex items-center gap-3 text-[var(--text-sm)] sm:gap-4">
            <button
              onClick={() => setShowGuide((v) => !v)}
              className="flex items-center gap-1.5 text-[var(--ink-muted)] transition-colors duration-150 hover:text-[var(--ink)]"
            >
              <BookOpen className="h-4 w-4" />
              {showGuide ? "수어 표 닫기" : "수어 표"}
            </button>
            {isCameraActive && (
              <button
                onClick={stopCamera}
                className="flex items-center gap-1 font-medium text-[var(--danger)]"
              >
                <CameraOff className="h-3.5 w-3.5" /> 끄기
              </button>
            )}
          </div>
        </div>

        {/* Sharp Capture Viewport */}
        <div className="relative aspect-[4/3] w-full overflow-hidden bg-[#1a1a18] sm:aspect-video">
          <video ref={videoRef} playsInline muted className="h-full w-full -scale-x-100 object-cover" />
          <canvas
            ref={canvasRef}
            className="pointer-events-none absolute inset-0 h-full w-full -scale-x-100 object-cover"
          />

          {!isCameraActive && (
            <div className="absolute inset-0 flex flex-col items-center justify-center bg-[var(--surface-muted)] px-5 py-6 text-center">
              <p className="text-[var(--text-body)] font-medium text-[var(--ink)]">
                내 손모양을 촬영해 인식 정확도를 높일 수 있습니다
              </p>
              <button
                onClick={startCamera}
                disabled={isModelLoading}
                className="mt-4 inline-flex min-h-[44px] items-center gap-2 rounded-[2px] bg-[var(--ink)] px-5 py-2.5 text-[var(--text-sm)] font-semibold text-white transition-colors duration-150 hover:bg-[var(--accent)]"
              >
                <Camera className="h-4 w-4" />
                {isModelLoading ? "카메라 준비 중..." : "카메라 켜기"}
              </button>
            </div>
          )}

          {countdown !== null && (
            <div className="absolute inset-0 flex items-center justify-center bg-[#141413]/70">
              <span className="font-display text-7xl font-bold text-white tabular">
                {countdown}
              </span>
            </div>
          )}

          {isRecording && (
            <div className="absolute bottom-0 left-0 right-0 bg-[var(--accent)] px-4 py-2 text-center text-[var(--text-sm)] font-semibold text-white tabular">
              촬영 중 ({selectedLabel?.symbol}) {capturedCount} / {targetFrames}장
            </div>
          )}
        </div>

        {/* Capture Controls */}
        {selectedLabel && <SignGuideCard symbol={selectedLabel.symbol} compact />}

        <div className="border-b border-[var(--line)] bg-[var(--surface)] px-4 py-4 sm:px-6">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-[var(--text-sm)] text-[var(--ink-muted)]">선택한 글자</div>
              <div className="mt-0.5 flex items-baseline gap-2.5">
                <span className="font-display text-2xl font-bold text-[var(--ink)]">
                  {selectedLabel?.symbol ?? "—"}
                </span>
                <span className="text-[var(--text-sm)] text-[var(--ink-muted)]">
                  {selectedLabel?.name}
                </span>
              </div>
            </div>

            <label className="flex flex-col text-right text-[var(--text-sm)] text-[var(--ink-muted)]">
              <span>촬영 횟수</span>
              <select
                value={targetFrames}
                onChange={(e) => setTargetFrames(Number(e.target.value))}
                className="mt-1 min-h-[38px] rounded-[2px] border border-[var(--line)] bg-[var(--bg)] px-2.5 py-1.5 text-[var(--text-sm)] text-[var(--ink)] tabular"
              >
                <option value={20}>20장</option>
                <option value={30}>30장</option>
                <option value={50}>50장</option>
              </select>
            </label>
          </div>

          <button
            onClick={startCaptureFlow}
            disabled={!isCameraActive || !selectedLabel || isRecording || countdown !== null}
            className="mt-4 flex min-h-[44px] w-full items-center justify-center gap-2 rounded-[2px] bg-[var(--accent)] px-4 py-2.5 text-[var(--text-sm)] font-semibold text-white transition-colors duration-150 hover:bg-[var(--accent-hover)] disabled:opacity-35"
          >
            <Play className="h-4 w-4" /> 3초 후 자동 촬영 시작
          </button>
        </div>

        {/* One-Click Retrain Section */}
        <div className="flex-1 px-4 py-5 sm:px-6">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-[var(--text-body)] font-semibold text-[var(--ink)]">
              AI 다시 학습하기
            </h2>
            <span className="text-[var(--text-sm)] text-[var(--ink-muted)] tabular">
              내 촬영 {totalV2}장 · {readyV2Classes}개 글자 준비
            </span>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-2.5 sm:flex sm:items-center">
            <button
              onClick={() => handleTrain("auto")}
              disabled={isTraining}
              className="inline-flex min-h-[44px] flex-1 items-center justify-center gap-2 rounded-[2px] bg-[var(--ink)] px-4 py-2.5 text-[var(--text-sm)] font-semibold text-white transition-colors duration-150 hover:bg-[var(--accent)] disabled:opacity-35"
            >
              <RefreshCw className={`h-4 w-4 ${isTraining ? "animate-spin" : ""}`} />
              {isTraining ? "학습 중..." : "새로 학습하기"}
            </button>
            <button
              onClick={() => handleTrain("legacy15")}
              disabled={isTraining}
              className="min-h-[44px] rounded-[2px] border border-[var(--line-strong)] px-3.5 py-2.5 text-[var(--text-sm)] font-medium text-[var(--ink)] transition-colors duration-150 hover:bg-[var(--surface-muted)] disabled:opacity-35"
            >
              기본 설정 복원
            </button>
          </div>

          {isStaticMode && (
            <p className="mt-3 border-l-2 border-[var(--accent)] pl-3 text-[var(--text-sm)] text-[var(--ink-muted)]">
              현재 웹 배포(정적) 모드입니다. 개인 손모양 맞춤 저장은 상단 '따라하기 연습' 탭에서 바로 사용하실 수 있으며, 전체 AI 재학습은 로컬 서버 실행 시 활성화됩니다.
            </p>
          )}

          {statusMsg && (
            <p className="mt-4 border-l-2 border-[var(--accent)] pl-3 text-[var(--text-sm)] text-[var(--ink)]">
              {statusMsg}
            </p>
          )}

          {trainResult && (
            <div className="mt-5 border-t border-[var(--line)] pt-4 text-[var(--text-sm)] tabular">
              <div className="grid grid-cols-3 gap-2 border-b border-[var(--line)] pb-3">
                <div>
                  <div className="text-[var(--ink-muted)]">인식 방식</div>
                  <div className="mt-0.5 font-semibold">
                    {trainResult.feature_mode === "enhanced94" ? "정밀 인식" : "기본 인식"}
                  </div>
                </div>
                <div>
                  <div className="text-[var(--ink-muted)]">예상 정확도</div>
                  <div className="mt-0.5 font-semibold text-[var(--accent)]">
                    {trainResult.metrics.cv_accuracy !== null
                      ? `${(trainResult.metrics.cv_accuracy * 100).toFixed(1)}%`
                      : "N/A"}
                  </div>
                </div>
                <div>
                  <div className="text-[var(--ink-muted)]">학습된 글자</div>
                  <div className="mt-0.5 font-semibold">{trainResult.metrics.num_classes}개</div>
                </div>
              </div>

              {trainResult.metrics.top_confusions.length > 0 && (
                <div className="mt-3">
                  <div className="text-[var(--ink-muted)]">자주 헷갈리는 글자 (추가 촬영 추천)</div>
                  <ul className="mt-2 divide-y divide-[var(--line)]">
                    {trainResult.metrics.top_confusions.map((c, idx) => (
                      <li key={idx} className="flex justify-between py-1.5">
                        <span className="font-medium">
                          {c.true_label} → {c.pred_label}
                        </span>
                        <span className="text-[var(--ink-muted)]">{c.count}회</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>
      </section>

      {/* Right 7 cols: Responsive 39-Label Structural Matrix */}
      <section className="flex flex-col bg-[var(--surface)] lg:col-span-7">
        {showGuide && (
          <div className="border-b border-[var(--line)] bg-white p-4 sm:px-6">
            <img
              src="/guides/koreanSign.jpg"
              alt="한국어 지문자 가이드"
              className="max-h-72 w-full object-contain"
            />
          </div>
        )}

        {/* Responsive Category Underline Tabs */}
        <div className="flex flex-col border-b border-[var(--line)] sm:flex-row sm:items-center sm:justify-between sm:px-6">
          <h2 className="px-4 py-3 text-[var(--text-body)] font-semibold text-[var(--ink)] sm:px-0">
            글자별 촬영 현황
          </h2>
          <div className="grid grid-cols-3 border-t border-[var(--line)] text-[var(--text-sm)] tabular sm:flex sm:h-full sm:items-center sm:gap-5 sm:border-t-0">
            {(["consonant", "vowel", "control"] as const).map((cat) => (
              <button
                key={cat}
                onClick={() => setCategory(cat)}
                className={`relative py-2.5 text-center font-medium transition-colors duration-150 sm:py-3 ${
                  category === cat
                    ? "text-[var(--ink)]"
                    : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                }`}
              >
                {cat === "consonant" ? "자음 19" : cat === "vowel" ? "모음 17" : "기능 3"}
                {category === cat && (
                  <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
                )}
              </button>
            ))}
          </div>
        </div>

        {/* Hairline Key Matrix using gap-px (2 cols -> 3 cols -> 4 cols -> 5 cols) */}
        <div className="grid grid-cols-2 gap-px border-b border-[var(--line)] bg-[var(--line)] sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5">
          {filteredLabels.map((item) => {
            const isSelected = selectedLabel?.id === item.id;
            const isReady = item.v2_count >= 20;
            return (
              <div
                key={item.id}
                onClick={() => setSelectedLabel(item)}
                className={`group relative cursor-pointer p-3.5 transition-colors duration-100 sm:p-4 ${
                  isSelected
                    ? "bg-[var(--accent-soft)]"
                    : "bg-[var(--surface)] hover:bg-[var(--bg)]"
                }`}
              >
                {isSelected && (
                  <span className="absolute left-0 right-0 top-0 h-[2px] bg-[var(--accent)]" />
                )}
                <div className="flex items-start justify-between">
                  <span className="font-display text-2xl font-bold text-[var(--ink)]">
                    {item.symbol}
                  </span>
                  {item.v2_count > 0 && (
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDeleteLabel(item);
                      }}
                      title="94D 샘플 삭제"
                      aria-label={`${item.symbol} 샘플 삭제`}
                      className="p-1 text-[var(--ink-muted)] opacity-100 transition-opacity duration-150 hover:text-[var(--danger)] sm:opacity-0 sm:group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  )}
                </div>

                <div className="mt-1 text-[var(--text-sm)] text-[var(--ink-muted)]">
                  {item.name}
                </div>

                <div className="mt-3 flex items-center justify-between text-[var(--text-sm)] tabular sm:mt-4">
                  <span
                    className={
                      isReady
                        ? "font-semibold text-[var(--accent)]"
                        : item.v2_count > 0
                        ? "font-medium text-[var(--ink)]"
                        : "text-[var(--ink-muted)]"
                    }
                  >
                    내 촬영 {item.v2_count}
                  </span>
                  <span className="text-[var(--ink-muted)]">기본 {item.legacy_count}</span>
                </div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
}
