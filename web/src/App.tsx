import { useCallback, useEffect, useState } from "react";
import { ShieldCheck, Trash2 } from "lucide-react";
import { api } from "./core/api";
import { clearCalibrationProfile } from "./core/calibration";
import type { ModelWeights } from "./core/classifier";
import { resetLearningProgress } from "./core/drills";
import { CoachView } from "./components/CoachView";
import { DataStudioView } from "./components/DataStudioView";
import { TranslatorView } from "./components/TranslatorView";

type Tab = "translate" | "coach" | "studio";

const NAV_ITEMS: Array<{ id: Tab; label: string }> = [
  { id: "translate", label: "수어 번역" },
  { id: "coach", label: "따라하기 연습" },
  { id: "studio", label: "내 수어 학습" },
];

function getInitialTab(): Tab {
  if (typeof window === "undefined") return "translate";
  const param = new URLSearchParams(window.location.search).get("tab");
  if (param === "coach" || param === "studio" || param === "translate") return param;
  return "translate";
}

export function App() {
  const [tab, setTab] = useState<Tab>(getInitialTab);
  const [weights, setWeights] = useState<ModelWeights | null>(null);
  const [serverError, setServerError] = useState<string | null>(null);
  const [showPrivacy, setShowPrivacy] = useState(false);
  const [clearedNotice, setClearedNotice] = useState(false);

  const loadWeights = useCallback(async () => {
    try {
      const w = await api.weights();
      setWeights(w);
      setServerError(null);
    } catch (e) {
      setServerError(
        e instanceof Error
          ? e.message
          : "서버에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요."
      );
    }
  }, []);

  useEffect(() => {
    void loadWeights();
  }, [loadWeights]);

  const handleClearAllLocalData = async () => {
    await clearCalibrationProfile();
    resetLearningProgress();
    setClearedNotice(true);
    window.setTimeout(() => setClearedNotice(false), 3000);
  };

  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--ink)] flex flex-col overflow-x-hidden">
      <header className="sticky top-0 z-20 border-b border-[var(--line)] bg-[var(--bg)]/95 backdrop-blur-sm">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-x-6 gap-y-0 px-4 sm:h-14 sm:flex-nowrap sm:px-6">
          <div className="flex h-12 w-full items-center justify-between sm:h-full sm:w-auto sm:justify-start sm:gap-8">
            <a
              href="#top"
              onClick={(e) => {
                e.preventDefault();
                setTab("translate");
              }}
              aria-label="손말 홈으로 이동"
              className="font-display text-lg font-bold tracking-tight text-[var(--ink)]"
            >
              손말
            </a>

            {/* Mobile compact status */}
            <div className="flex items-center gap-2 text-[var(--text-sm)] tabular sm:hidden">
              {weights ? (
                <span className="text-[var(--ink-muted)]">
                  {weights.feature_mode === "enhanced94" ? "정밀 인식" : "기본 인식"}
                  {weights.metrics.cv_accuracy !== null
                    ? ` · ${(weights.metrics.cv_accuracy * 100).toFixed(0)}%`
                    : ""}
                </span>
              ) : (
                <span className="font-medium text-[var(--danger)]">연결 안 됨</span>
              )}
            </div>

            {/* Desktop inline tabs */}
            <nav className="hidden h-full items-center gap-6 sm:flex" aria-label="주요 메뉴">
              {NAV_ITEMS.map((item) => (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`relative flex h-full items-center text-[var(--text-sm)] font-medium transition-colors duration-150 ${
                    tab === item.id
                      ? "text-[var(--ink)]"
                      : "text-[var(--ink-muted)] hover:text-[var(--ink)]"
                  }`}
                >
                  {item.label}
                  {tab === item.id && (
                    <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
                  )}
                </button>
              ))}
            </nav>
          </div>

          {/* Desktop status readout */}
          <div className="hidden items-center gap-4 text-[var(--text-sm)] tabular sm:flex shrink-0">
            {weights ? (
              <>
                <span className="text-[var(--ink-muted)]">
                  {weights.feature_mode === "enhanced94" ? "정밀 인식 사용 중" : "기본 인식 사용 중"}
                </span>
                {weights.metrics.cv_accuracy !== null && (
                  <span className="font-medium text-[var(--ink)]">
                    정확도 {(weights.metrics.cv_accuracy * 100).toFixed(1)}%
                  </span>
                )}
              </>
            ) : (
              <span className="font-medium text-[var(--danger)]">서버 연결 대기 중</span>
            )}
          </div>
        </div>

        {/* Mobile full-width 3-column tab bar */}
        <nav
          className="grid grid-cols-3 border-t border-[var(--line)] sm:hidden"
          aria-label="모바일 주요 메뉴"
        >
          {NAV_ITEMS.map((item, idx) => (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={`relative py-2.5 text-center text-[var(--text-sm)] font-medium transition-colors duration-150 ${
                idx > 0 ? "border-l border-[var(--line)]" : ""
              } ${tab === item.id ? "text-[var(--ink)]" : "text-[var(--ink-muted)]"}`}
            >
              {item.label}
              {tab === item.id && (
                <span className="absolute bottom-0 left-0 right-0 h-[2px] bg-[var(--accent)]" />
              )}
            </button>
          ))}
        </nav>
      </header>

      {serverError && (
        <div className="border-b border-[var(--danger)]/30 bg-[#fdf2f2]">
          <div className="mx-auto flex flex-wrap items-center justify-between gap-2 max-w-[1440px] px-4 py-2.5 text-[var(--text-sm)] text-[var(--danger)] sm:px-6">
            <span className="break-all">{serverError}</span>
            <button
              onClick={loadWeights}
              className="shrink-0 font-medium underline underline-offset-4 hover:opacity-80"
            >
              다시 연결
            </button>
          </div>
        </div>
      )}

      <main className="mx-auto w-full max-w-[1440px] flex-1">
        {tab === "translate" ? (
          <TranslatorView weights={weights} />
        ) : tab === "coach" ? (
          <CoachView weights={weights} />
        ) : (
          <DataStudioView onModelUpdated={loadWeights} />
        )}
      </main>

      {/* Privacy & Security Footer Strip */}
      <footer className="border-t border-[var(--line)] bg-[var(--bg)]">
        <div className="mx-auto max-w-[1440px] px-4 py-3 sm:px-6">
          <div className="flex flex-wrap items-center justify-between gap-3 text-[var(--text-sm)]">
            <div className="flex items-center gap-2 text-[var(--ink-muted)]">
              <ShieldCheck className="h-4 w-4 text-[var(--ink)]" />
              <span>카메라 영상은 브라우저 안에서만 처리되며 외부로 전송되지 않습니다.</span>
            </div>
            <button
              onClick={() => setShowPrivacy((v) => !v)}
              className="font-medium text-[var(--ink)] underline underline-offset-4 transition-opacity duration-150 hover:opacity-70"
            >
              {showPrivacy ? "안내 닫기" : "개인정보 및 보안 안내"}
            </button>
          </div>

          {showPrivacy && (
            <div className="mt-4 grid grid-cols-1 gap-4 border-t border-[var(--line)] pt-4 text-[var(--text-sm)] sm:grid-cols-3">
              <div>
                <div className="font-semibold text-[var(--ink)]">1. 카메라 영상 비전송</div>
                <p className="mt-1 text-[var(--ink-muted)]">
                  손 인식은 기기 내 브라우저(WebAssembly)에서 직접 실행됩니다. 웹캠 영상·얼굴·배경은 서버에 전송되거나 저장되지 않습니다.
                </p>
              </div>
              <div>
                <div className="font-semibold text-[var(--ink)]">2. 로컬 기기 저장</div>
                <p className="mt-1 text-[var(--ink-muted)]">
                  내 손 맞춤 보정 값과 5단계 학습 진도는 현재 브라우저(IndexedDB · localStorage)에만 보관되며 아래 버튼으로 즉시 삭제할 수 있습니다.
                </p>
              </div>
              <div>
                <div className="font-semibold text-[var(--ink)]">3. 문장 교정 및 권한 제한</div>
                <p className="mt-1 text-[var(--ink-muted)]">
                  문장 자동 교정 버튼을 누른 경우에만 텍스트가 교정 API로 전송되며 서버에 기록되지 않습니다. 마이크와 위치 권한은 원천 차단되어 있습니다.
                </p>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-[var(--line)] pt-3 sm:col-span-3">
                <button
                  onClick={handleClearAllLocalData}
                  className="inline-flex items-center gap-1.5 font-medium text-[var(--danger)] underline underline-offset-4 hover:opacity-75"
                >
                  <Trash2 className="h-3.5 w-3.5" /> 이 기기에 저장된 보정·진도 데이터 모두 삭제
                </button>
                {clearedNotice && (
                  <span className="font-medium text-[var(--accent)]">
                    이 기기에 저장된 모든 로컬 데이터를 삭제했습니다.
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      </footer>
    </div>
  );
}

export default App;
