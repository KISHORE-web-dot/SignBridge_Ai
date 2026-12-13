interface RevealSegment {
  text: string;
  accent?: boolean;
  italic?: boolean;
}

interface RevealLine {
  segments: RevealSegment[];
}

interface LayeredTextRevealProps {
  lines: RevealLine[];
  active: boolean;
  className?: string;
}

/**
 * Layered editorial text reveal:
 * 1. Each line rises cleanly out of a baseline clip mask with staggered cubic-bezier easing.
 * 2. A synchronized foreground text layer sweeps a linear colourful light-up highlight
 *    across the letterforms and dissolves smoothly into the resting high-contrast ink.
 */
export function LayeredTextReveal({ lines, active, className = '' }: LayeredTextRevealProps) {
  return (
    <h1
      className={`font-medium tracking-[-0.03em] leading-[0.95] text-[#122620] text-balance ${className}`}
      style={{ fontFamily: 'var(--font-display)' }}
    >
      {lines.map((line, lineIndex) => {
        const riseDelay = `${lineIndex * 115}ms`;
        const sweepDelay = `${lineIndex * 130 + 180}ms`;
        const plainText = line.segments.map((s) => s.text).join('');

        return (
          <span key={lineIndex} className="block overflow-hidden py-[0.06em] -my-[0.06em]">
            <span
              className={`relative inline-block reveal-line-base ${
                active ? 'reveal-line-active' : ''
              }`}
              style={{ animationDelay: riseDelay }}
            >
              {/* Resting high-contrast ink layer */}
              <span>
                {line.segments.map((seg, segIdx) => (
                  <span
                    key={segIdx}
                    className={`${seg.accent ? 'text-[#C84322]' : 'text-[#122620]'} ${
                      seg.italic ? 'italic font-normal' : ''
                    }`}
                  >
                    {seg.text}
                  </span>
                ))}
              </span>

              {/* Layered linear colourful light-up pass */}
              <span
                aria-hidden="true"
                className={`absolute inset-0 select-none reveal-lightup-overlay ${
                  active ? 'reveal-lightup-active' : 'opacity-0'
                }`}
                style={{ animationDelay: sweepDelay }}
              >
                {line.segments.map((seg, segIdx) => (
                  <span key={segIdx} className={seg.italic ? 'italic font-normal' : ''}>
                    {seg.text}
                  </span>
                ))}
              </span>
              <span className="sr-only">{plainText}</span>
            </span>
          </span>
        );
      })}
    </h1>
  );
}
