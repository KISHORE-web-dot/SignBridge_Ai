interface BrandLogoProps {
  className?: string;
  animateStroke?: boolean;
}

/**
 * Original minimalist geometric emblem for SignBridge:
 * Two architectural arcs forming a bridge span over a sculpted palm contour,
 * anchored by a single vermilion landmark node.
 */
export function BrandLogo({ className = 'w-7 h-7', animateStroke = false }: BrandLogoProps) {
  return (
    <svg
      viewBox="0 0 36 36"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      aria-hidden="true"
    >
      {/* Architectural bridge arch */}
      <path
        d="M5 24.5C5 15.8 11.1 9.5 18.5 9.5C25.9 9.5 31 15.8 31 24.5"
        stroke="#122620"
        strokeWidth="2.1"
        strokeLinecap="round"
        className={animateStroke ? 'animate-preloader-stroke' : undefined}
      />
      {/* Inner hand-span contour */}
      <path
        d="M10.5 25C10.5 19.6 14 15.8 18.5 15.8C23 15.8 25.5 19.6 25.5 25"
        stroke="#122620"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeOpacity="0.58"
        className={animateStroke ? 'animate-preloader-stroke' : undefined}
      />
      {/* Baseline horizon */}
      <line
        x1="4.5"
        y1="27.5"
        x2="31.5"
        y2="27.5"
        stroke="#122620"
        strokeWidth="1.5"
        strokeLinecap="round"
      />
      {/* Single vermilion landmark focal point (accent used sparingly) */}
      <circle cx="18.5" cy="9.5" r="2.75" fill="#C84322" />
    </svg>
  );
}
