import { useEffect, useState } from "react";
import { BookOpen, Eye, EyeOff } from "lucide-react";
import { getSignGuide } from "../core/signGuides";

interface SignGuideCardProps {
  symbol: string;
  compact?: boolean;
  defaultCollapsed?: boolean;
}

export function SignGuideCard({
  symbol,
  compact = false,
  defaultCollapsed = false,
}: SignGuideCardProps) {
  const [showFullChart, setShowFullChart] = useState(false);
  const [isCollapsed, setIsCollapsed] = useState(defaultCollapsed);
  const guide = getSignGuide(symbol);

  useEffect(() => {
    setIsCollapsed(defaultCollapsed);
  }, [symbol, defaultCollapsed]);

  if (!guide) return null;

  if (isCollapsed) {
    return (
      <div className="flex items-center justify-between border-b border-[var(--line)] bg-[var(--bg)] px-4 py-3 sm:px-6">
        <div className="flex items-baseline gap-2.5">
          <span className="font-display text-2xl font-bold text-[var(--ink)]">
            {guide.symbol}
          </span>
          <span className="text-[var(--text-sm)] text-[var(--ink-muted)]">
            {guide.name} · 힌트 없이 먼저 만들어 보세요
          </span>
        </div>
        <button
          type="button"
          onClick={() => setIsCollapsed(false)}
          className="inline-flex items-center gap-1.5 text-[var(--text-sm)] font-semibold text-[var(--accent)] underline underline-offset-4 transition-opacity duration-150 hover:opacity-75"
        >
          <Eye className="h-3.5 w-3.5" /> 힌트 보기
        </button>
      </div>
    );
  }

  return (
    <div className="border-b border-[var(--line)] bg-[var(--bg)]">
      <div className={`flex items-start gap-4 ${compact ? "p-3.5 sm:px-5" : "p-4 sm:px-6"}`}>
        {/* Edge-to-edge cropped jamo illustration (no white corner bleed) */}
        <div
          className={`shrink-0 overflow-hidden border border-[var(--line)] bg-[#5a4e4a] ${
            compact ? "h-20 w-20 sm:h-24 sm:w-24" : "h-24 w-24 sm:h-28 sm:w-28"
          }`}
        >
          <img
            src={guide.imageUrl}
            alt={`${guide.symbol} (${guide.name}) 수어 손모양`}
            className="h-full w-full scale-[1.15] object-cover"
          />
        </div>

        {/* Plain Korean beginner guide */}
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div className="flex items-baseline gap-2">
              <span className="font-display text-2xl font-bold text-[var(--ink)]">
                {guide.symbol}
              </span>
              <span className="text-[var(--text-sm)] font-medium text-[var(--ink-muted)]">
                {guide.name}
              </span>
            </div>
            <span className="text-[var(--text-sm)] font-semibold text-[var(--accent)]">
              {guide.palmFacing}
            </span>
          </div>

          <p className="mt-1.5 text-[var(--text-sm)] leading-relaxed text-[var(--ink)]">
            {guide.howTo}
          </p>

          <p className="mt-1 text-[var(--text-sm)] text-[var(--ink-muted)]">
            팁: {guide.tip}
          </p>

          <div className="mt-2 flex flex-wrap items-center gap-4">
            <button
              type="button"
              onClick={() => setShowFullChart((v) => !v)}
              className="inline-flex items-center gap-1.5 text-[var(--text-sm)] font-medium text-[var(--ink)] underline underline-offset-4 transition-opacity duration-150 hover:opacity-70"
            >
              <BookOpen className="h-3.5 w-3.5" />
              {showFullChart ? "전체 수어 표 닫기" : "전체 수어 표 보기"}
            </button>

            {defaultCollapsed && (
              <button
                type="button"
                onClick={() => setIsCollapsed(true)}
                className="inline-flex items-center gap-1 text-[var(--text-sm)] text-[var(--ink-muted)] hover:text-[var(--ink)]"
              >
                <EyeOff className="h-3.5 w-3.5" /> 힌트 숨기기
              </button>
            )}
          </div>
        </div>
      </div>

      {showFullChart && (
        <div className="border-t border-[var(--line)] bg-white p-4">
          <img
            src="/guides/koreanSign.jpg"
            alt="한국어 지문자 전체 표"
            className="mx-auto max-h-80 w-full object-contain"
          />
        </div>
      )}
    </div>
  );
}
