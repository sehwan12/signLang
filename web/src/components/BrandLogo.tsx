interface BrandLogoProps {
  size?: number;
  showWordmark?: boolean;
}

export function BrandLogo({ size = 26, showWordmark = true }: BrandLogoProps) {
  return (
    <span className="inline-flex items-center gap-2.5 select-none">
      <svg
        width={size}
        height={size}
        viewBox="0 0 32 32"
        fill="none"
        aria-hidden="true"
        className="shrink-0"
      >
        <rect width="32" height="32" rx="3" fill="#141413" />
        <rect x="6.5" y="13" width="3.5" height="12" rx="1" fill="#F3F3F0" />
        <rect x="12" y="7.5" width="3.5" height="17.5" rx="1" fill="#F3F3F0" />
        <rect x="17.5" y="10" width="3.5" height="15" rx="1" fill="#F3F3F0" />
        <rect x="6.5" y="21.5" width="14.5" height="3.5" rx="1" fill="#F3F3F0" />
        <circle cx="24.5" cy="10.25" r="2.75" fill="#E1560D" />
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
