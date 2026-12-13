import { useEffect, useState } from 'react';
import { BrandLogo } from './BrandLogo';

interface PreloaderProps {
  onComplete: () => void;
}

export function Preloader({ onComplete }: PreloaderProps) {
  const [exiting, setExiting] = useState(false);
  const [unmounted, setUnmounted] = useState(false);

  useEffect(() => {
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced) {
      setUnmounted(true);
      onComplete();
      return;
    }

    // Crisp, short ~760ms tactile reveal before lifting the paper curtain
    const liftTimer = window.setTimeout(() => {
      setExiting(true);
      onComplete();
    }, 760);

    const unmountTimer = window.setTimeout(() => {
      setUnmounted(true);
    }, 1220);

    return () => {
      window.clearTimeout(liftTimer);
      window.clearTimeout(unmountTimer);
    };
  }, [onComplete]);

  if (unmounted) return null;

  return (
    <div
      aria-hidden="true"
      className={`fixed inset-0 z-50 flex flex-col items-center justify-center bg-[#EFECE6] transition-transform duration-[460ms] ease-[cubic-bezier(0.22,1,0.36,1)] ${
        exiting ? '-translate-y-full pointer-events-none' : 'translate-y-0'
      }`}
    >
      <div className="flex flex-col items-center gap-5 px-6">
        <div className="flex items-center gap-3">
          <BrandLogo className="w-9 h-9" animateStroke />
          <span
            className="text-2xl font-medium tracking-[-0.02em] text-[#122620]"
            style={{ fontFamily: 'var(--font-display)' }}
          >
            SignBridge
          </span>
        </div>
        <div className="w-40 h-[1.5px] bg-[#122620]/15 overflow-hidden">
          <div className="w-full h-full bg-[#C84322] animate-preloader-bar" />
        </div>
      </div>
    </div>
  );
}
