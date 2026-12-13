import { useEffect, useState } from 'react';
import { ArrowUpRight, Camera } from 'lucide-react';
import { fetchSamplesApi, predictApi } from '../lib/api';
import { featuresToLandmarks } from '../lib/handTracker';
import { predictStage1BrowserOnnx } from '../lib/onnxClient';
import type { Landmark3D, ModelEvaluation, PredictionResult } from '../types/signbridge';
import heroHandPaper from '../assets/images/hero_hand_paper_1797160847533.jpg';
import heroHandConcrete from '../assets/images/hero_hand_concrete_1797160846172.jpg';
import heroHandGlass from '../assets/images/hero_hand_glass_1797160846781.jpg';
import { HandViewport } from './HandViewport';
import { LayeredTextReveal } from './LayeredTextReveal';

type HeroMediaKey = 'paper' | 'concrete' | 'glass' | 'live';

interface MediaOption {
  id: HeroMediaKey;
  label: string;
  src?: string;
  alt: string;
  caption: string;
}

const MEDIA_OPTIONS: MediaOption[] = [
  {
    id: 'paper',
    label: 'Cotton Paper',
    src: heroHandPaper,
    alt: 'Open palm hand gesture casting crisp single-angle natural daylight shadows on raw handmade cotton paper and limestone',
    caption: 'Open Palm · Natural directional window light on handmade cotton paper',
  },
  {
    id: 'concrete',
    label: 'Raw Concrete',
    src: heroHandConcrete,
    alt: 'OK sign hand gesture lit by hard angled morning sun beside a raw porous concrete monolith',
    caption: 'OK Sign · Single-angle morning light against cast architectural concrete',
  },
  {
    id: 'glass',
    label: 'Fluted Glass',
    src: heroHandGlass,
    alt: 'Open hand signing behind vertical fluted architectural glass resting on raw stone under diagonal daylight',
    caption: 'Five Fingers · Skylight refraction across ribbed architectural glass',
  },
  {
    id: 'live',
    label: 'Live 21-Point',
    alt: 'Interactive 21-point 3D hand landmark recognition viewport',
    caption: 'Live MediaPipe Skeleton · Stage 1 ONNX MLP & Random Forest classification',
  },
];

interface EditorialHeroProps {
  revealReady: boolean;
  webcamActive: boolean;
  videoStream: MediaStream | null;
  liveLandmarks: Landmark3D[] | null;
  modelEvaluation: ModelEvaluation | null;
  stage1OnnxReady?: boolean;
  onVideoReady: (videoEl: HTMLVideoElement | null) => void;
  onOpenRecognize: () => void;
  onOpenTrain: () => void;
  onStartWebcam: () => void;
}

export function EditorialHero({
  revealReady,
  webcamActive,
  videoStream,
  liveLandmarks,
  modelEvaluation,
  stage1OnnxReady = false,
  onVideoReady,
  onOpenRecognize,
  onOpenTrain,
  onStartWebcam,
}: EditorialHeroProps) {
  const [mediaKey, setMediaKey] = useState<HeroMediaKey>('paper');
  const [sampleLandmarks, setSampleLandmarks] = useState<Landmark3D[] | null>(null);
  const [samplePrediction, setSamplePrediction] = useState<PredictionResult | null>(null);
  const [imageErrorMap, setImageErrorMap] = useState<Record<string, boolean>>({});

  // When user switches hero media to "Live 21-Point", load a real recorded sample if webcam is off
  useEffect(() => {
    if (mediaKey !== 'live' || webcamActive) return;
    let cancelled = false;
    fetchSamplesApi({ dataset: 'real', label: 'OPEN_PALM', limit: 1, random: true })
      .then(async (res) => {
        if (cancelled || res.samples.length === 0) return;
        const sample = res.samples[0];
        setSampleLandmarks(featuresToLandmarks(sample.features));
        const pred = stage1OnnxReady
          ? await predictStage1BrowserOnnx(sample.features).catch(() =>
              predictApi(sample.features, 'rf')
            )
          : await predictApi(sample.features, 'rf');
        if (!cancelled) setSamplePrediction(pred);
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, [mediaKey, webcamActive, stage1OnnxReady]);

  // Auto-switch to live mode if user starts webcam while on hero
  useEffect(() => {
    if (webcamActive) {
      setMediaKey('live');
    }
  }, [webcamActive]);

  const activeMedia = MEDIA_OPTIONS.find((m) => m.id === mediaKey) ?? MEDIA_OPTIONS[0];

  return (
    <section className="relative overflow-hidden min-h-[calc(100vh-4.5rem)] flex flex-col justify-between pt-8 sm:pt-12 lg:pt-16 pb-10">
      {/* Main Architectural Stage: Spread across the full 1440px viewport without congestion */}
      <div className="relative z-10 max-w-[1440px] w-full mx-auto px-6 lg:px-12 flex-1 flex flex-col justify-between gap-12 lg:gap-0">
        {/* ROW 1 — Monumental Display Title sweeping freely across upper canvas (NO eyebrow) */}
        <div className="relative z-20 max-w-[1160px] pointer-events-none">
          <LayeredTextReveal
            active={revealReady}
            className="text-[clamp(3.15rem,6.9vw,6.35rem)]"
            lines={[
              {
                segments: [{ text: 'Every hand gesture,' }],
              },
              {
                segments: [
                  { text: 'translated', accent: true, italic: true },
                  { text: ' in real time.' },
                ],
              },
            ]}
          />
        </div>

        {/* ROW 2 — Spread Composition: Airy left editorial copy + separate CTA anchor + HUGE nearly-overflowing subject on right */}
        <div className="relative grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-8 items-end mt-4 lg:mt-8">
          {/* Left Editorial Column — Spread generously with open negative space */}
          <div className="lg:col-span-5 xl:col-span-4 relative z-20 flex flex-col justify-between gap-10 lg:pb-8">
            <p className="text-[17px] sm:text-[18px] leading-[1.68] text-[#122620]/82 max-w-[36ch]">
              SignBridge pairs a 99.77% Stage 1 hand-pose classifier with a 262-sign temporal ISL
              BiGRU sequence model, backed by live MediaPipe tracking and real dataset training.
            </p>

            {/* Primary CTA Button — Sole vermilion button anchor, widely spaced from body prose */}
            <div className="flex flex-wrap items-center gap-6 pt-2">
              <button
                type="button"
                onClick={onOpenRecognize}
                className="inline-flex items-center gap-2.5 px-7 py-4 text-sm font-medium text-[#EFECE6] bg-[#C84322] rounded-sm hover:bg-[#AE371A] focus-visible:outline-2 focus-visible:outline-offset-3 focus-visible:outline-[#C84322] transition-colors duration-200 whitespace-nowrap shrink-0 cursor-pointer"
              >
                Open Recognition Studio
                <ArrowUpRight className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={onOpenTrain}
                className="text-sm font-medium text-[#122620] underline underline-offset-6 decoration-[#122620]/30 hover:decoration-[#C84322] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
              >
                Inspect {modelEvaluation ? `${modelEvaluation.totalSamples.toLocaleString()} samples` : 'dataset & model'}
              </button>
            </div>

            {/* Media Switch Control — Frosted architectural glass strip */}
            <div className="pt-4 lg:pt-8">
              <div className="inline-flex flex-wrap items-center gap-1 p-1 glass-surface rounded-sm">
                {MEDIA_OPTIONS.map((option) => {
                  const selected = option.id === mediaKey;
                  return (
                    <button
                      key={option.id}
                      type="button"
                      onClick={() => setMediaKey(option.id)}
                      className={`px-3.5 py-2 text-xs font-medium rounded-[2px] transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                        selected
                          ? 'bg-[#122620] text-[#EFECE6]'
                          : 'text-[#122620]/72 hover:text-[#122620]'
                      }`}
                    >
                      {option.label}
                    </button>
                  );
                })}
              </div>
              <p className="text-xs text-[#122620]/62 mt-3 max-w-md leading-relaxed">
                {activeMedia.caption}
              </p>
            </div>
          </div>

          {/* Right Subject Column — HUGE sculptural photograph nearly overflowing off the right & bottom edges */}
          <div className="lg:col-span-7 xl:col-span-8 relative lg:-mr-20 xl:-mr-28 lg:-mb-16 lg:-mt-20">
            <div className="relative w-full aspect-[4/3] overflow-hidden bg-[#122620] shadow-[0_28px_70px_-24px_rgba(18,38,32,0.34)]">
              {mediaKey === 'live' ? (
                <div className="w-full h-full flex flex-col bg-[#0b0e17]">
                  <div className="flex-1 relative">
                    <HandViewport
                      mode={webcamActive ? 'webcam' : 'sample'}
                      videoStream={videoStream}
                      landmarks={webcamActive ? liveLandmarks : sampleLandmarks}
                      mirrored={true}
                      showIndices={true}
                      overlayTitle={
                        webcamActive
                          ? liveLandmarks
                            ? 'Tracking 21 Points'
                            : 'Show Hand'
                          : samplePrediction?.predictedLabel ?? 'OPEN_PALM'
                      }
                      overlaySubtitle={
                        webcamActive
                          ? 'Live webcam stream'
                          : samplePrediction
                            ? `${(samplePrediction.confidence * 100).toFixed(1)}% confidence · Recorded sample`
                            : 'Loading real landmark frame'
                      }
                      statusLabel={webcamActive ? 'Webcam Active' : 'Sample Preview'}
                      statusTone="nominal"
                      onVideoReady={onVideoReady}
                      borderless
                    />
                  </div>
                  {!webcamActive && (
                    <div className="px-5 py-3 bg-[#122620] text-[#EFECE6] flex items-center justify-between gap-4 border-t border-[#EFECE6]/12">
                      <span className="text-xs text-[#EFECE6]/80">
                        Previewing recorded MediaPipe landmarks from your dataset.
                      </span>
                      <button
                        type="button"
                        onClick={onStartWebcam}
                        className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium bg-[#C84322] text-[#EFECE6] rounded-[2px] hover:bg-[#AE371A] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
                      >
                        <Camera className="w-3.5 h-3.5" />
                        Enable Camera
                      </button>
                    </div>
                  )}
                </div>
              ) : (
                <>
                  {MEDIA_OPTIONS.filter((m) => m.src).map((item) => {
                    const isCurrent = item.id === mediaKey;
                    const failed = imageErrorMap[item.id];
                    return (
                      <div
                        key={item.id}
                        className={`absolute inset-0 transition-opacity duration-500 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                          isCurrent ? 'opacity-100 z-10' : 'opacity-0 z-0 pointer-events-none'
                        }`}
                      >
                        {!failed && item.src ? (
                          <img
                            src={item.src}
                            alt={item.alt}
                            referrerPolicy="no-referrer"
                            onError={() =>
                              setImageErrorMap((prev) => ({ ...prev, [item.id]: true }))
                            }
                            className="w-full h-full object-cover object-center scale-[1.03]"
                          />
                        ) : (
                          <div className="w-full h-full bg-[#122620] flex items-center justify-center p-10 text-center">
                            <span
                              className="text-2xl text-[#EFECE6]/85"
                              style={{ fontFamily: 'var(--font-display)' }}
                            >
                              {item.label}
                            </span>
                          </div>
                        )}
                      </div>
                    );
                  })}

                  {/* Subtle architectural glass corner index */}
                  <div className="absolute bottom-5 left-5 z-20 glass-surface px-4 py-2 text-xs font-mono tabular-nums text-[#122620]">
                    {mediaKey === 'paper' && 'Study 01 / Cotton Paper'}
                    {mediaKey === 'concrete' && 'Study 02 / Cast Concrete'}
                    {mediaKey === 'glass' && 'Study 03 / Fluted Glass'}
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
