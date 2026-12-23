import { useCallback, useEffect, useState } from "react";
import { api } from "./core/api";
import type { ModelWeights } from "./core/classifier";
import { CoachView } from "./components/CoachView";
import { DataStudioView } from "./components/DataStudioView";
import { TranslatorView } from "./components/TranslatorView";

type Tab = "translate" | "coach" | "studio";

const NAV_ITEMS: Array<{ id: Tab; label: string }> = [
  { id: "translate", label: "수어 번역" },
  { id: "coach", label: "따라하기 연습" },
  { id: "studio", label: "내 수어 학습" },
];

export function App() {
  const [tab, setTab] = useState<Tab>("translate");
  const [weights, setWeights] = useState<ModelWeights | null>(null);
  const [serverError, setServerError] = useState<string | null>(null);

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
              className="font-display text-lg font-bold tracking-tight text-[var(--ink)]"
            >
              SignLang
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
    </div>
  );
}

export default App;
