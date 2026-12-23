interface BrandLogoProps {
  size?: number;
  showWordmark?: boolean;
}

export function BrandLogo({ size = 26, showWordmark = true }: BrandLogoProps) {
  return (
    <span className="inline-flex items-center gap-2 select-none">
      <svg
        width={size}
        height={size}
        viewBox="0 0 32 32"
        fill="none"
        aria-hidden="true"
        className="shrink-0"
      >
        <path
          d="M4.5 20.5 C5 11.2 11.2 4.8 21.5 4.5 C16.8 9.2 14.4 13.2 14.2 17.2 C10.4 17.6 7.2 18.8 4.5 20.5 Z"
          fill="#141413"
        />
        <path
          d="M27.5 11.5 C27 20.8 20.8 27.2 10.5 27.5 C15.2 22.8 17.6 18.8 17.8 14.8 C21.6 14.4 24.8 13.2 27.5 11.5 Z"
          fill="#E1560D"
        />
      </svg>

      {showWordmark && (
        <span className="flex items-baseline gap-1.5">
          <span className="font-display text-lg font-bold tracking-tight text-[var(--ink)]">
            손말
          </span>
          <span className="font-display hidden text-[var(--text-sm)] font-medium tracking-tight text-[var(--ink-muted)] sm:inline">
            SONMAL
          </span>
        </span>
      )}
    </span>
  );
}
