import { useEffect, useRef } from 'react';
import { drawHandSkeleton } from '../lib/handTracker';
import type { Landmark3D } from '../types/signbridge';

interface HandViewportProps {
  mode: 'webcam' | 'sample';
  videoStream: MediaStream | null;
  landmarks: Landmark3D[] | null;
  mirrored: boolean;
  showIndices: boolean;
  overlayTitle?: string;
  overlaySubtitle?: string;
  statusLabel?: string;
  statusTone?: 'nominal' | 'warn' | 'muted';
  sampleGroundTruth?: string | null;
  onVideoReady?: (videoEl: HTMLVideoElement | null) => void;
  borderless?: boolean;
}

export function HandViewport({
  mode,
  videoStream,
  landmarks,
  mirrored,
  showIndices,
  overlayTitle,
  overlaySubtitle,
  statusLabel,
  statusTone = 'muted',
  sampleGroundTruth,
  onVideoReady,
  borderless = false,
}: HandViewportProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    if (mode === 'webcam' && videoStream) {
      video.srcObject = videoStream;
      video.play().catch(() => {});
      onVideoReady?.(video);
    } else {
      video.srcObject = null;
      onVideoReady?.(null);
    }
  }, [mode, videoStream, onVideoReady]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId = 0;

    const renderFrame = () => {
      const width = canvas.width;
      const height = canvas.height;
      ctx.clearRect(0, 0, width, height);

      if (mode === 'webcam' && videoRef.current && videoRef.current.readyState >= 2) {
        ctx.save();
        if (mirrored) {
          ctx.translate(width, 0);
          ctx.scale(-1, 1);
        }
        ctx.drawImage(videoRef.current, 0, 0, width, height);
        ctx.restore();

        if (landmarks) {
          drawHandSkeleton(ctx, landmarks, width, height, {
            mirrored,
            showIndices,
            showGrid: false,
          });
        }
      } else {
        // Deep architectural pine canvas stage
        ctx.fillStyle = '#122620';
        ctx.fillRect(0, 0, width, height);

        drawHandSkeleton(ctx, landmarks ?? [], width, height, {
          mirrored: false,
          showIndices,
          showGrid: true,
        });

        ctx.save();
        ctx.font = '500 10px "IBM Plex Mono", monospace';
        ctx.fillStyle = 'rgba(239, 236, 230, 0.45)';
        for (let t = 0.2; t <= 0.81; t += 0.2) {
          ctx.fillText(t.toFixed(1), t * width - 8, height - 8);
          ctx.fillText(t.toFixed(1), 8, t * height + 3);
        }
        ctx.restore();
      }

      if (mode === 'webcam' && videoStream) {
        animId = requestAnimationFrame(renderFrame);
      }
    };

    renderFrame();
    return () => {
      if (animId) cancelAnimationFrame(animId);
    };
  }, [mode, videoStream, landmarks, mirrored, showIndices]);

  const statusColorClass =
    statusTone === 'nominal'
      ? 'text-[#EFECE6]'
      : statusTone === 'warn'
        ? 'text-[#E39A7B]'
        : 'text-[#EFECE6]/60';

  return (
    <div
      className={`relative w-full h-full bg-[#122620] overflow-hidden ${
        borderless ? '' : 'aspect-[16/10] rounded-sm border border-[#122620]/15'
      }`}
    >
      <video ref={videoRef} playsInline muted className="hidden" />
      <canvas
        ref={canvasRef}
        width={960}
        height={600}
        className="w-full h-full object-contain block cursor-crosshair"
      />

      {(overlayTitle || statusLabel) && (
        <div className="absolute top-4 left-4 bg-[#122620]/88 backdrop-blur-sm border border-[#EFECE6]/15 rounded-[2px] px-4 py-3 text-[#EFECE6] max-w-xs">
          {statusLabel && (
            <div className={`text-[11px] font-mono tracking-wide ${statusColorClass}`}>
              {statusLabel}
            </div>
          )}
          {overlayTitle && (
            <div className="text-xl font-medium tracking-tight text-[#EFECE6] mt-0.5 font-mono">
              {overlayTitle}
            </div>
          )}
          {overlaySubtitle && (
            <div className="text-xs font-mono tabular-nums text-[#EFECE6]/75 mt-0.5">
              {overlaySubtitle}
            </div>
          )}
        </div>
      )}

      <div className="absolute top-4 right-4 bg-[#122620]/88 backdrop-blur-sm border border-[#EFECE6]/15 rounded-[2px] px-3.5 py-1.5 text-xs font-mono text-[#EFECE6]/85 flex items-center gap-2">
        <span>{mode === 'webcam' ? 'Webcam Feed' : 'Recorded Sample'}</span>
        {sampleGroundTruth && (
          <>
            <span className="text-[#EFECE6]/35">/</span>
            <span className="text-[#EFECE6]">{sampleGroundTruth}</span>
          </>
        )}
      </div>

      {!landmarks && (
        <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none px-6 text-center">
          <div className="bg-[#122620]/88 border border-[#EFECE6]/15 rounded-[2px] px-6 py-4 max-w-sm">
            <p className="text-sm font-medium text-[#EFECE6]">
              {mode === 'webcam'
                ? videoStream
                  ? 'Hold one hand in front of the camera'
                  : 'Webcam is paused'
                : 'Select a recorded pose to inspect'}
            </p>
            <p className="text-xs text-[#EFECE6]/68 mt-1.5 leading-relaxed">
              {mode === 'webcam'
                ? 'MediaPipe extracts 21 normalized 3D landmarks per frame.'
                : 'Inspect captured landmarks from datasets/stage1_static/real_hand_landmarks.csv.'}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
