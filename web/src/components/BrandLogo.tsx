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
        <rect width="32" height="32" rx="4" fill="#141413" />
        {/* Angled thumb on left */}
        <rect
          x="5.6"
          y="14.2"
          width="3.2"
          height="8.8"
          rx="1.6"
          transform="rotate(-38 7.2 18.6)"
          fill="#F3F3F0"
        />
        {/* 4 fingers (index, middle, ring, pinky) */}
        <rect x="10.2" y="8.0" width="2.7" height="10.5" rx="1.35" fill="#F3F3F0" />
        <rect x="13.7" y="6.0" width="2.7" height="12.5" rx="1.35" fill="#F3F3F0" />
        <rect x="17.2" y="7.4" width="2.7" height="11.1" rx="1.35" fill="#F3F3F0" />
        <rect x="20.7" y="10.4" width="2.7" height="8.6" rx="1.35" fill="#F3F3F0" />
        {/* Rounded palm base */}
        <path
          d="M10.2 16.5 H23.4 V20.5 C23.4 24.1 20.6 26.5 16.8 26.5 C12.8 26.5 9.8 24.0 9.6 20.4 L8.4 18.2 L10.2 16.5 Z"
          fill="#F3F3F0"
        />
        {/* Signal Orange speech arc */}
        <path
          d="M23.5 5.2 C25.8 6.1 27.1 8.0 27.4 10.3"
          stroke="#E1560D"
          strokeWidth="2.2"
          strokeLinecap="round"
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
