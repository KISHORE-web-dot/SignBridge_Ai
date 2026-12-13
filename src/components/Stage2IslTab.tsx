import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  Camera,
  Download,
  Play,
  Plus,
  RotateCcw,
  Square,
  Trash2,
  Undo2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import {
  addStage2ManifestApi,
  downloadCsvApi,
  fetchLabelsApi,
  fetchStage2ManifestApi,
  predictOnnxStage2Api,
} from '../lib/api';
import {
  drawPoseAndHandsSkeleton,
  type Stage2FrameDetection,
} from '../lib/handTracker';
import { getBrowserModelsMetadata, predictStage2BrowserOnnx } from '../lib/onnxClient';
import { STAGE2_MAX_FRAMES } from '../lib/onnxPreprocess';
import { formatSignForSpeech, isSpeechSupported, speakText, stopSpeech } from '../lib/speech';
import type {
  AuthStatus,
  LabelInventoryItem,
  OnnxRuntimeStatus,
  Stage2Engine,
  Stage2ManifestRow,
  Stage2PredictionResult,
} from '../types/signbridge';
import { AdminAccessBar } from './AdminAccessBar';

const STAGE2_CANDIDATE_LABELS = [
  'HELLO',
  'THANK_YOU',
  'PLEASE',
  'SORRY',
  'YES',
  'NO',
  'HELP',
  'WATER',
  'FOOD',
  'STOP',
];

interface Stage2IslTabProps {
  refreshSignal: number;
  webcamActive: boolean;
  videoStream: MediaStream | null;
  liveStage2Frame: Stage2FrameDetection | null;
  webcamError: string | null;
  onVideoReady: (videoEl: HTMLVideoElement | null) => void;
  onStartWebcam: () => void;
  nodeOnnxStatus: OnnxRuntimeStatus | null;
  browserOnnxStatus: OnnxRuntimeStatus | null;
  onRefreshOnnxStatus: () => void;
  authStatus: AuthStatus | null;
  onAuthChanged: () => void;
}

export function Stage2IslTab({
  refreshSignal,
  webcamActive,
  videoStream,
  liveStage2Frame,
  webcamError,
  onVideoReady,
  onStartWebcam,
  nodeOnnxStatus,
  browserOnnxStatus,
  onRefreshOnnxStatus,
  authStatus,
  onAuthChanged,
}: Stage2IslTabProps) {
  const [engine, setEngine] = useState<Stage2Engine>('onnx-web');
  const [mirrored, setMirrored] = useState(true);
  const [capturing, setCapturing] = useState(true);
  const [autoPredict, setAutoPredict] = useState(true);
  const [bufferFrames, setBufferFrames] = useState<number[][]>([]);
  const [stage2Pred, setStage2Pred] = useState<Stage2PredictionResult | null>(null);
  const [stage2Error, setStage2Error] = useState<string | null>(null);
  const [stage2Classes, setStage2Classes] = useState<string[]>([]);
  const [vocabFilter, setVocabFilter] = useState('');
  const [sentenceTokens, setSentenceTokens] = useState<string[]>([]);
  const [autoAppendPhrase, setAutoAppendPhrase] = useState(false);
  const [ttsEnabled, setTtsEnabled] = useState(false);
  const [liveAnnouncement, setLiveAnnouncement] = useState('');

  const speechAvailable = useMemo(() => isSpeechSupported(), []);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const inFlightRef = useRef(false);
  const lastAutoPredictRef = useRef(0);
  const autoEngineRef = useRef(false);
  const lastAutoTokenRef = useRef<string | null>(null);
  const lastSpokenRef = useRef<string | null>(null);
  const lastAnnounceTsRef = useRef(0);

  const [labels, setLabels] = useState<LabelInventoryItem[]>([]);
  const [manifest, setManifest] = useState<Stage2ManifestRow[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [videoId, setVideoId] = useState('ISL_001');
  const [signerId, setSignerId] = useState('SIGNER_01');
  const [label, setLabel] = useState('HELLO');
  const [dominantHand, setDominantHand] = useState<'right' | 'left' | 'both'>('right');
  const [fps, setFps] = useState(30);
  const [frameCount, setFrameCount] = useState(90);
  const [videoPath, setVideoPath] = useState('datasets/stage2_isl/videos/ISL_001.mp4');
  const [validationStatus, setValidationStatus] = useState<'pending' | 'reviewed' | 'validated'>(
    'pending'
  );
  const [notes, setNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);

  useEffect(() => {
    return () => stopSpeech();
  }, []);

  useEffect(() => {
    getBrowserModelsMetadata()
      .then((meta) => setStage2Classes(meta.stage2.classes))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (autoEngineRef.current) return;
    if (browserOnnxStatus?.stage2.ready) {
      setEngine('onnx-web');
      autoEngineRef.current = true;
    } else if (nodeOnnxStatus?.stage2.ready) {
      setEngine('onnx-node');
      autoEngineRef.current = true;
    }
  }, [browserOnnxStatus, nodeOnnxStatus]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;
    if (webcamActive && videoStream) {
      video.srcObject = videoStream;
      video.play().catch(() => {});
      onVideoReady(video);
    } else {
      video.srcObject = null;
      onVideoReady(null);
    }
  }, [webcamActive, videoStream, onVideoReady]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animId = 0;
    const render = () => {
      const width = canvas.width;
      const height = canvas.height;
      ctx.clearRect(0, 0, width, height);

      if (webcamActive && videoRef.current && videoRef.current.readyState >= 2) {
        ctx.save();
        if (mirrored) {
          ctx.translate(width, 0);
          ctx.scale(-1, 1);
        }
        ctx.drawImage(videoRef.current, 0, 0, width, height);
        ctx.restore();

        if (liveStage2Frame) {
          drawPoseAndHandsSkeleton(ctx, liveStage2Frame, width, height, mirrored);
        }
      } else {
        ctx.fillStyle = '#122620';
        ctx.fillRect(0, 0, width, height);
      }

      if (webcamActive && videoStream) {
        animId = requestAnimationFrame(render);
      }
    };

    render();
    return () => {
      if (animId) cancelAnimationFrame(animId);
    };
  }, [webcamActive, videoStream, liveStage2Frame, mirrored]);

  const runStage2Sequence = useCallback(
    async (frames: number[][]) => {
      if (frames.length === 0 || inFlightRef.current) return;
      inFlightRef.current = true;
      try {
        const res =
          engine === 'onnx-web'
            ? await predictStage2BrowserOnnx(frames)
            : await predictOnnxStage2Api(frames);
        setStage2Pred(res);
        setStage2Error(null);
      } catch (err) {
        setStage2Error(err instanceof Error ? err.message : 'Stage 2 inference failed');
      } finally {
        inFlightRef.current = false;
      }
    },
    [engine]
  );

  // Append incoming 225-feature frames to the 48-frame rolling window
  useEffect(() => {
    if (!webcamActive || !capturing || !liveStage2Frame) return;
    const hasSignal =
      liveStage2Frame.leftHand !== null ||
      liveStage2Frame.rightHand !== null ||
      liveStage2Frame.pose !== null;
    if (!hasSignal) return;

    setBufferFrames((prev) => {
      const next = [...prev, liveStage2Frame.features225];
      return next.length > STAGE2_MAX_FRAMES ? next.slice(-STAGE2_MAX_FRAMES) : next;
    });
  }, [webcamActive, capturing, liveStage2Frame]);

  // Periodically classify when autoPredict is active and >= 12 frames are buffered
  useEffect(() => {
    if (!autoPredict || bufferFrames.length < 12) return;
    const now = performance.now();
    if (now - lastAutoPredictRef.current < 450) return;
    lastAutoPredictRef.current = now;
    void runStage2Sequence(bufferFrames);
  }, [autoPredict, bufferFrames, runStage2Sequence]);

  useEffect(() => {
    if (!stage2Pred || stage2Pred.confidence < 0.4) return;
    const sign = stage2Pred.predictedLabel;
    if (!sign || sign === 'UNKNOWN') return;

    if (autoAppendPhrase && lastAutoTokenRef.current !== sign) {
      lastAutoTokenRef.current = sign;
      setSentenceTokens((prev) => [...prev, sign]);
    }
    if (ttsEnabled && lastSpokenRef.current !== sign) {
      lastSpokenRef.current = sign;
      speakText(sign);
    }
    const now = Date.now();
    if (now - lastAnnounceTsRef.current >= 1000) {
      lastAnnounceTsRef.current = now;
      setLiveAnnouncement(
        `Stage 2 prediction: ${formatSignForSpeech(sign)} at ${(
          stage2Pred.confidence * 100
        ).toFixed(0)} percent confidence`
      );
    }
  }, [stage2Pred, autoAppendPhrase, ttsEnabled]);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [lblRes, manRes] = await Promise.all([
        fetchLabelsApi(),
        fetchStage2ManifestApi(),
      ]);
      setLabels(lblRes.labels);
      setManifest(manRes.entries);
      const nextNum = String(manRes.entries.length + 1).padStart(3, '0');
      setVideoId(`ISL_${nextNum}`);
      setVideoPath(`datasets/stage2_isl/videos/ISL_${nextNum}.mp4`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load Stage 2 data');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll, refreshSignal]);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const res = await addStage2ManifestApi({
        video_id: videoId,
        signer_id: signerId,
        label,
        dominant_hand: dominantHand,
        fps,
        frame_count: frameCount,
        video_path: videoPath,
        validation_status: validationStatus,
        notes,
      });
      setManifest((prev) => [...prev, res.entry]);
      const nextNum = String(manifest.length + 2).padStart(3, '0');
      setVideoId(`ISL_${nextNum}`);
      setVideoPath(`datasets/stage2_isl/videos/ISL_${nextNum}.mp4`);
      setNotes('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save manifest entry');
    } finally {
      setSubmitting(false);
    }
  };

  const stage2ClassSet = useMemo(
    () => new Set(stage2Classes.map((c) => c.toUpperCase())),
    [stage2Classes]
  );

  const stage1Items = labels.filter((l) => l.stage === 'Stage 1');
  const stage2Items = labels.filter((l) => l.stage === 'Stage 2');

  const activeOnnxSlot =
    engine === 'onnx-web' ? browserOnnxStatus?.stage2 : nodeOnnxStatus?.stage2;

  const filteredVocab = useMemo(() => {
    const q = vocabFilter.trim().toLowerCase();
    if (!q) return stage2Classes;
    return stage2Classes.filter((cls) => cls.toLowerCase().includes(q));
  }, [stage2Classes, vocabFilter]);

  const sentenceText = sentenceTokens.map(formatSignForSpeech).join(' ');

  return (
    <div className="space-y-8">
      <div className="sr-only" aria-live="polite" aria-atomic="true">
        {liveAnnouncement}
      </div>

      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1
            className="text-3xl sm:text-4xl font-medium tracking-[-0.02em] text-[#122620]"
            style={{ fontFamily: 'var(--font-display)' }}
          >
            Stage 2 Indian Sign Language
          </h1>
          <p className="text-sm text-[#122620]/82 mt-3 leading-relaxed max-w-3xl">
            Live 48-frame temporal BiGRU inference across 262 ISL classes using MediaPipe dual-hand
            and 33-point pose landmarks (225 features/frame), alongside the candidate vocabulary
            collection manifest.
          </p>
        </div>

        <button
          type="button"
          disabled={!speechAvailable}
          onClick={() => {
            if (ttsEnabled) {
              stopSpeech();
              setTtsEnabled(false);
            } else {
              setTtsEnabled(true);
            }
          }}
          aria-pressed={ttsEnabled}
          className={`inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium rounded-[2px] border transition-colors cursor-pointer disabled:opacity-45 ${
            ttsEnabled
              ? 'bg-[#122620] text-[#EFECE6] border-[#122620]'
              : 'glass-surface text-[#122620] border-[#122620]/20 hover:border-[#122620]/50'
          }`}
        >
          {ttsEnabled ? <Volume2 className="w-3.5 h-3.5" /> : <VolumeX className="w-3.5 h-3.5" />}
          {speechAvailable
            ? ttsEnabled
              ? 'Voice Readout: On'
              : 'Voice Readout: Off'
            : 'Voice Unavailable'}
        </button>
      </div>

      {/* Stage 2 Live BiGRU Sequence Inference Studio */}
      <section className="grid grid-cols-1 lg:grid-cols-[320px_1fr] gap-6 items-start">
        <aside className="glass-surface rounded-sm p-6 space-y-5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#122620]">Stage 2 BiGRU Engine</h2>
            <button
              type="button"
              onClick={onRefreshOnnxStatus}
              className="text-[11px] font-medium text-[#122620]/65 hover:text-[#122620] underline underline-offset-2 cursor-pointer"
            >
              Recheck
            </button>
          </div>

          <div className="space-y-1.5">
            {(
              [
                {
                  id: 'onnx-web' as Stage2Engine,
                  label: 'ONNX BiGRU · Browser',
                  ready: Boolean(browserOnnxStatus?.stage2.ready),
                  sub: browserOnnxStatus?.stage2.ready ? 'ort-web · ready' : 'weights missing',
                },
                {
                  id: 'onnx-node' as Stage2Engine,
                  label: 'ONNX BiGRU · Node API',
                  ready: Boolean(nodeOnnxStatus?.stage2.ready),
                  sub: nodeOnnxStatus?.stage2.ready ? 'ort-node · ready' : 'weights missing',
                },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => {
                  setEngine(opt.id);
                  setStage2Error(null);
                }}
                className={`w-full flex items-center justify-between px-2.5 py-2 rounded-[2px] border text-left transition-colors cursor-pointer ${
                  engine === opt.id
                    ? 'bg-[#122620] text-[#EFECE6] border-[#122620]'
                    : 'bg-[#EFECE6]/55 text-[#122620] border-[#122620]/15 hover:border-[#122620]/40'
                }`}
              >
                <span className="font-medium text-xs">{opt.label}</span>
                <span
                  className={`text-[10px] font-mono ${
                    engine === opt.id
                      ? 'text-[#EFECE6]/80'
                      : opt.ready
                        ? 'text-[#122620]/65'
                        : 'text-[#C84322]'
                  }`}
                >
                  {opt.sub}
                </span>
              </button>
            ))}
          </div>

          <div className="pt-4 border-t border-[#122620]/12 text-xs text-[#122620]/70 space-y-1.5">
            <div className="flex justify-between">
              <span>Sequence window</span>
              <span className="font-mono tabular-nums text-[#122620]">
                {bufferFrames.length} / {STAGE2_MAX_FRAMES} frames
              </span>
            </div>
            <div className="flex justify-between">
              <span>Features / frame</span>
              <span className="font-mono tabular-nums text-[#122620]">225 (L+R+Pose)</span>
            </div>
            <div className="flex justify-between">
              <span>Normalization</span>
              <span className="font-mono text-[#122620]">shoulder center / span</span>
            </div>
            <div className="flex justify-between">
              <span>Top-1 / Top-5 test acc</span>
              <span className="font-mono tabular-nums text-[#122620]">
                {(((activeOnnxSlot?.testTop1Accuracy ?? 0.888) * 100)).toFixed(1)}% /{' '}
                {(((activeOnnxSlot?.testTop5Accuracy ?? 0.9643) * 100)).toFixed(1)}%
              </span>
            </div>
          </div>

          <div className="pt-4 border-t border-[#122620]/12 space-y-2.5">
            {!webcamActive ? (
              <button
                type="button"
                onClick={onStartWebcam}
                className="w-full inline-flex items-center justify-center gap-2 px-3 py-2.5 text-xs font-medium rounded-[2px] bg-[#C84322] text-[#EFECE6] hover:bg-[#AE371A] cursor-pointer"
              >
                <Camera className="w-3.5 h-3.5" />
                Start Camera for Stage 2
              </button>
            ) : (
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  onClick={() => setCapturing((c) => !c)}
                  className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium rounded-[2px] bg-[#122620] text-[#EFECE6] hover:bg-[#1B372E] cursor-pointer"
                >
                  {capturing ? <Square className="w-3 h-3" /> : <Play className="w-3 h-3" />}
                  {capturing ? 'Pause Buf' : 'Record Buf'}
                </button>
                <button
                  type="button"
                  disabled={bufferFrames.length === 0}
                  onClick={() => void runStage2Sequence(bufferFrames)}
                  className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium rounded-[2px] bg-[#C84322] text-[#EFECE6] hover:bg-[#AE371A] disabled:opacity-45 cursor-pointer"
                >
                  Classify
                </button>
              </div>
            )}

            <div className="flex items-center justify-between gap-2">
              <button
                type="button"
                onClick={() => {
                  setBufferFrames([]);
                  setStage2Pred(null);
                }}
                className="inline-flex items-center gap-1 text-xs font-medium text-[#122620]/70 hover:text-[#122620] cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                Clear buffer
              </button>
              <label className="inline-flex items-center gap-1.5 text-xs text-[#122620]/78 cursor-pointer">
                <input
                  type="checkbox"
                  checked={autoPredict}
                  onChange={(e) => setAutoPredict(e.target.checked)}
                  className="accent-[#122620]"
                />
                Auto-classify
              </label>
            </div>

            <label className="flex items-center justify-between text-xs text-[#122620]/78 cursor-pointer">
              <span>Mirror camera view</span>
              <input
                type="checkbox"
                checked={mirrored}
                onChange={(e) => setMirrored(e.target.checked)}
                className="accent-[#122620]"
              />
            </label>
          </div>

          {activeOnnxSlot?.error && (
            <div className="border border-[#C84322]/35 bg-[#C84322]/6 rounded-[2px] p-3 text-[11px] text-[#C84322] leading-relaxed space-y-1">
              <p>{activeOnnxSlot.error}</p>
              {activeOnnxSlot.error.includes('external weights') && (
                <p className="text-[#122620]/75">
                  PyTorch exported external weights: place{' '}
                  <span className="font-mono">stage2_isl_bigru.onnx.data</span> in{' '}
                  <span className="font-mono">public/models/</span> or re-export in Kaggle with{' '}
                  <span className="font-mono">dynamo=False</span>, then click Recheck.
                </p>
              )}
            </div>
          )}
          {webcamError && (
            <div className="text-[11px] text-[#C84322] leading-relaxed">{webcamError}</div>
          )}
        </aside>

        <div className="space-y-5 min-w-0">
          {stage2Error && (
            <div
              role="alert"
              className="glass-surface border-[#C84322]/40 text-[#B53718] rounded-sm px-4 py-2.5 text-xs font-medium"
            >
              {stage2Error}
            </div>
          )}

          <div className="grid grid-cols-1 xl:grid-cols-[1fr_290px] gap-6 items-start">
            <div className="relative w-full aspect-[16/10] bg-[#122620] rounded-sm border border-[#122620]/15 overflow-hidden">
              <video ref={videoRef} playsInline muted className="hidden" />
              <canvas
                ref={canvasRef}
                width={960}
                height={600}
                aria-label="Stage 2 dual-hand and pose skeleton viewport"
                className="w-full h-full object-contain block"
              />
              <div className="absolute top-4 left-4 bg-[#122620]/90 backdrop-blur-sm border border-[#EFECE6]/18 rounded-[2px] px-4 py-3 text-[#EFECE6] max-w-xs">
                <div className="text-[11px] font-mono text-[#EFECE6]/82">
                  {webcamActive
                    ? `Buffer ${bufferFrames.length}/${STAGE2_MAX_FRAMES} frames`
                    : 'Camera inactive'}
                </div>
                <div className="text-xl font-medium tracking-tight text-[#EFECE6] mt-0.5 font-mono">
                  {stage2Pred ? stage2Pred.predictedLabel : 'Waiting for sequence'}
                </div>
                <div className="text-xs font-mono tabular-nums text-[#EFECE6]/85 mt-0.5">
                  {stage2Pred
                    ? `${(stage2Pred.confidence * 100).toFixed(1)}% · ${stage2Pred.framesUsed}f · ${stage2Pred.inferenceMs.toFixed(1)} ms`
                    : 'Left Hand + Right Hand + Pose (225-d)'}
                </div>
              </div>

              <div className="absolute bottom-3 left-4 right-4 flex flex-wrap items-center gap-2 text-[11px] font-mono">
                <span
                  className={`px-2 py-0.5 rounded-[2px] border ${
                    liveStage2Frame?.leftHand
                      ? 'bg-[#122620]/88 border-[#EFECE6]/35 text-[#EFECE6]'
                      : 'bg-[#122620]/75 border-[#EFECE6]/18 text-[#EFECE6]/75'
                  }`}
                >
                  L-Hand {liveStage2Frame?.leftHand ? '21/21' : '—'}
                </span>
                <span
                  className={`px-2 py-0.5 rounded-[2px] border ${
                    liveStage2Frame?.rightHand
                      ? 'bg-[#122620]/88 border-[#EFECE6]/35 text-[#EFECE6]'
                      : 'bg-[#122620]/75 border-[#EFECE6]/18 text-[#EFECE6]/75'
                  }`}
                >
                  R-Hand {liveStage2Frame?.rightHand ? '21/21' : '—'}
                </span>
                <span
                  className={`px-2 py-0.5 rounded-[2px] border ${
                    liveStage2Frame?.pose
                      ? 'bg-[#122620]/88 border-[#EFECE6]/35 text-[#EFECE6]'
                      : 'bg-[#122620]/75 border-[#EFECE6]/18 text-[#EFECE6]/75'
                  }`}
                >
                  Pose {liveStage2Frame?.pose ? '33/33' : '—'}
                </span>
              </div>
            </div>

            <div className="glass-surface rounded-sm p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-xs font-semibold text-[#122620]">Top-5 ISL Predictions</h3>
                <span className="text-[11px] font-mono text-[#122620]/75">
                  {stage2Classes.length || 262} signs
                </span>
              </div>
              {stage2Pred ? (
                <div className="space-y-3">
                  {stage2Pred.top5.map((entry, idx) => {
                    const pct = entry.probability * 100;
                    const isTop = idx === 0;
                    return (
                      <div key={entry.label}>
                        <div className="flex items-center justify-between text-xs mb-1">
                          <span
                            className={`font-mono truncate ${
                              isTop ? 'font-semibold text-[#122620]' : 'text-[#122620]/78'
                            }`}
                          >
                            {entry.label}
                          </span>
                          <span className="font-mono tabular-nums text-[#122620]/86 ml-2">
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-1.5 bg-[#122620]/10 rounded-full overflow-hidden">
                          <div
                            className={`h-full transition-all duration-150 ${
                              isTop ? 'bg-[#C84322]' : 'bg-[#122620]/50'
                            }`}
                            style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                  <div className="pt-2 border-t border-[#122620]/10 text-[11px] font-mono text-[#122620]/75">
                    {stage2Pred.modelId}
                  </div>
                </div>
              ) : (
                <p className="text-xs text-[#122620]/78 leading-relaxed">
                  Start the camera to stream 225-feature hand and pose sequences into the 48-frame
                  BiGRU buffer, then classify continuously or manually.
                </p>
              )}
            </div>
          </div>

          {/* Stage 2 Sentence Builder */}
          <div className="glass-surface rounded-sm p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="text-xs font-semibold text-[#122620]">
                ISL Phrase Builder
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <label className="inline-flex items-center gap-1.5 text-xs text-[#122620]/85 mr-1 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoAppendPhrase}
                    onChange={(e) => setAutoAppendPhrase(e.target.checked)}
                    className="accent-[#122620]"
                  />
                  Auto-append (≥40%)
                </label>
                <button
                  type="button"
                  disabled={!stage2Pred}
                  onClick={() =>
                    stage2Pred && setSentenceTokens((prev) => [...prev, stage2Pred.predictedLabel])
                  }
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium bg-[#122620] text-[#EFECE6] rounded-[2px] hover:bg-[#1B372E] disabled:opacity-45 cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" />
                  Add Sign
                </button>
                <button
                  type="button"
                  disabled={sentenceTokens.length === 0}
                  onClick={() => setSentenceTokens((prev) => prev.slice(0, -1))}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium border border-[#122620]/22 text-[#122620] rounded-[2px] disabled:opacity-45 cursor-pointer"
                >
                  <Undo2 className="w-3.5 h-3.5" />
                  Undo
                </button>
                <button
                  type="button"
                  disabled={sentenceTokens.length === 0}
                  onClick={() => {
                    setSentenceTokens([]);
                    lastAutoTokenRef.current = null;
                  }}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium border border-[#122620]/22 text-[#122620] rounded-[2px] disabled:opacity-45 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Clear
                </button>
                <button
                  type="button"
                  disabled={!speechAvailable || sentenceTokens.length === 0}
                  onClick={() => speakText(sentenceText)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium bg-[#C84322] text-[#EFECE6] rounded-[2px] disabled:opacity-45 cursor-pointer"
                >
                  <Volume2 className="w-3.5 h-3.5" />
                  Speak
                </button>
              </div>
            </div>
            <div className="min-h-[40px] px-3.5 py-2.5 bg-[#EFECE6]/75 border border-[#122620]/15 rounded-[2px] flex flex-wrap items-center gap-2">
              {sentenceTokens.length === 0 ? (
                <span className="text-xs text-[#122620]/70">
                  Sequence predictions added here form full ISL sentences.
                </span>
              ) : (
                sentenceTokens.map((tok, idx) => (
                  <button
                    key={`${tok}-${idx}`}
                    type="button"
                    onClick={() =>
                      setSentenceTokens((prev) => prev.filter((_, i) => i !== idx))
                    }
                    className="px-2 py-0.5 text-xs font-mono bg-[#122620] text-[#EFECE6] rounded-[2px] hover:bg-[#C84322] cursor-pointer"
                  >
                    {formatSignForSpeech(tok)} ×
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      </section>

      {/* Stage 2 ONNX Vocabulary Browser (262 classes) */}
      {stage2Classes.length > 0 && (
        <section className="glass-surface rounded-sm p-5 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-[#122620]">
                Stage 2 ONNX Vocabulary ({stage2Classes.length} ISL Signs)
              </h2>
              <p className="text-xs text-[#122620]/75 mt-0.5">
                Loaded from public/models/models_metadata.json
              </p>
            </div>
            <input
              type="search"
              value={vocabFilter}
              onChange={(e) => setVocabFilter(e.target.value)}
              placeholder="Filter ISL signs..."
              className="w-56 px-3 py-1.5 text-xs font-mono bg-[#EFECE6]/70 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
            />
          </div>
          <div className="flex flex-wrap gap-1.5 max-h-40 overflow-y-auto pt-1">
            {filteredVocab.map((cls) => (
              <span
                key={cls}
                className="px-2 py-0.5 text-[11px] font-mono rounded-[2px] border border-[#122620]/14 bg-[#EFECE6]/60 text-[#122620]/88"
              >
                {cls}
              </span>
            ))}
          </div>
        </section>
      )}

      <AdminAccessBar
        authStatus={authStatus}
        onAuthChanged={onAuthChanged}
        actionScope="Stage 2 manifest logging & CSV export"
      />

      {error && (
        <div
          role="alert"
          className="glass-surface border-[#C84322]/40 text-[#B53718] rounded-sm px-4 py-3 text-xs font-medium"
        >
          {error}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="glass-surface rounded-sm overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#122620]/12 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#122620]">Stage 1 · Static Hand Poses</h2>
            <span className="text-xs font-mono text-[#122620]/58">{stage1Items.length} labels</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="bg-[#EFECE6]/70 border-b border-[#122620]/12 text-[#122620]/62">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Label</th>
                  <th className="py-2.5 px-4 font-medium text-right">Real Samples</th>
                  <th className="py-2.5 px-4 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#122620]/8">
                {stage1Items.map((item) => (
                  <tr key={item.label} className="hover:bg-[#122620]/4">
                    <td className="py-2 px-4 font-mono font-medium text-[#122620]">{item.label}</td>
                    <td className="py-2 px-4 font-mono tabular-nums text-right text-[#122620]">
                      {(item.recordedCount ?? 0).toLocaleString()}
                    </td>
                    <td className="py-2 px-4 text-[#122620]/68">{item.dataStatus}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="glass-surface rounded-sm overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#122620]/12 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#122620]">
              Stage 2 · ISL Candidate Vocabulary
            </h2>
            <span className="text-xs font-mono text-[#122620]/58">{stage2Items.length} labels</span>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="bg-[#EFECE6]/70 border-b border-[#122620]/12 text-[#122620]/62">
                <tr>
                  <th className="py-2.5 px-4 font-medium">Candidate Label</th>
                  <th className="py-2.5 px-4 font-medium text-right">Logged Videos</th>
                  <th className="py-2.5 px-4 font-medium">Guidance</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#122620]/8">
                {stage2Items.map((item) => {
                  const vidCount = manifest.filter((m) => m.label === item.label).length;
                  const inOnnx =
                    stage2ClassSet.size > 0 && stage2ClassSet.has(item.label.toUpperCase());
                  return (
                    <tr key={item.label} className="hover:bg-[#122620]/4">
                      <td className="py-2 px-4 font-mono font-medium text-[#122620]">
                        <div>{item.label}</div>
                        {stage2ClassSet.size > 0 && (
                          <div
                            className={`text-[10px] mt-0.5 ${
                              inOnnx ? 'text-[#122620]/75' : 'text-[#B53718]'
                            }`}
                          >
                            {inOnnx ? 'In 262-class ONNX' : 'Starter-only (not in 262-class ONNX)'}
                          </div>
                        )}
                      </td>
                      <td className="py-2 px-4 font-mono tabular-nums text-right text-[#122620]">
                        {vidCount}
                      </td>
                      <td className="py-2 px-4 text-[#122620]/78">{item.dataStatus}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-[360px_1fr] gap-6 items-start">
        <form onSubmit={handleSubmit} className="glass-surface rounded-sm p-6 space-y-4">
          <h3 className="text-sm font-semibold text-[#122620]">Log ISL Video Sequence</h3>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="video-id">
                Video ID
              </label>
              <input
                id="video-id"
                type="text"
                required
                value={videoId}
                onChange={(e) => setVideoId(e.target.value)}
                className="w-full px-2.5 py-2 text-xs font-mono bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
              />
            </div>
            <div>
              <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="signer-id">
                Signer ID
              </label>
              <input
                id="signer-id"
                type="text"
                required
                value={signerId}
                onChange={(e) => setSignerId(e.target.value)}
                className="w-full px-2.5 py-2 text-xs font-mono bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
              />
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="isl-label">
                Candidate Label
              </label>
              <select
                id="isl-label"
                value={label}
                onChange={(e) => setLabel(e.target.value)}
                className="w-full px-2.5 py-2 text-xs font-mono bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
              >
                <optgroup label="Starter Vocabulary">
                  {STAGE2_CANDIDATE_LABELS.map((lbl) => (
                    <option key={lbl} value={lbl}>
                      {lbl}
                    </option>
                  ))}
                </optgroup>
                {stage2Classes.length > 0 && (
                  <optgroup label={`Trained ISL Model (${stage2Classes.length} signs)`}>
                    {stage2Classes.map((cls) => (
                      <option key={`cls-${cls}`} value={cls}>
                        {cls}
                      </option>
                    ))}
                  </optgroup>
                )}
              </select>
            </div>
            <div>
              <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="dom-hand">
                Dominant Hand
              </label>
              <select
                id="dom-hand"
                value={dominantHand}
                onChange={(e) =>
                  setDominantHand(e.target.value as 'right' | 'left' | 'both')
                }
                className="w-full px-2.5 py-2 text-xs bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
              >
                <option value="right">Right</option>
                <option value="left">Left</option>
                <option value="both">Two-handed</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="fps">
                FPS
              </label>
              <input
                id="fps"
                type="number"
                min={1}
                max={240}
                value={fps}
                onChange={(e) => setFps(Number(e.target.value))}
                className="w-full px-2.5 py-2 text-xs font-mono bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
              />
            </div>
            <div>
              <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="frame-count">
                Frame Count
              </label>
              <input
                id="frame-count"
                type="number"
                min={1}
                max={100000}
                value={frameCount}
                onChange={(e) => setFrameCount(Number(e.target.value))}
                className="w-full px-2.5 py-2 text-xs font-mono bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="video-path">
              Video Path
            </label>
            <input
              id="video-path"
              type="text"
              value={videoPath}
              onChange={(e) => setVideoPath(e.target.value)}
              className="w-full px-2.5 py-2 text-xs font-mono bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
            />
          </div>

          <div>
            <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="val-status">
              Validation Status
            </label>
            <select
              id="val-status"
              value={validationStatus}
              onChange={(e) =>
                setValidationStatus(e.target.value as 'pending' | 'reviewed' | 'validated')
              }
              className="w-full px-2.5 py-2 text-xs bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
            >
              <option value="pending">Pending consultant review</option>
              <option value="reviewed">Reviewed</option>
              <option value="validated">Validated ISL sign</option>
            </select>
          </div>

          <div>
            <label className="block text-xs text-[#122620]/70 mb-1" htmlFor="isl-notes">
              Regional / Non-manual Notes
            </label>
            <input
              id="isl-notes"
              type="text"
              placeholder="e.g., eyebrow raise, regional variant"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              className="w-full px-2.5 py-2 text-xs bg-[#EFECE6]/60 border border-[#122620]/20 rounded-[2px] focus:outline-none focus:border-[#122620]"
            />
          </div>

          {stage2ClassSet.size > 0 && !stage2ClassSet.has(label.toUpperCase()) && (
            <p className="text-[11px] text-[#B53718] leading-relaxed">
              Note: <span className="font-mono">{label}</span> is a starter candidate label and is
              not part of the 262-class ONNX BiGRU vocabulary yet.
            </p>
          )}

          <button
            type="submit"
            disabled={submitting || !authStatus?.authenticated}
            className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2.5 text-xs font-medium text-[#EFECE6] bg-[#C84322] rounded-[2px] hover:bg-[#AE371A] disabled:opacity-45 transition-colors whitespace-nowrap cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            {submitting ? 'Saving...' : 'Add to Manifest CSV'}
          </button>
        </form>

        <section className="glass-surface rounded-sm overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#122620]/12 flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-sm font-semibold text-[#122620]">
              ISL Video Manifest (isl_video_manifest_template.csv)
            </h3>
            <button
              type="button"
              disabled={!authStatus?.authenticated}
              onClick={() => {
                setError(null);
                downloadCsvApi('manifest', 'isl_video_manifest.csv').catch((err) =>
                  setError(err instanceof Error ? err.message : 'Export failed')
                );
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#122620] border border-[#122620]/22 rounded-[2px] hover:border-[#122620]/50 disabled:opacity-45 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Export CSV
            </button>
          </div>

          {loading ? (
            <div className="px-5 py-8 text-xs text-[#122620]/75">Loading manifest...</div>
          ) : manifest.length === 0 ? (
            <div className="px-5 py-8 text-xs text-[#122620]/78 leading-relaxed">
              No Stage 2 video sequences logged yet. Use the form on the left to register verified
              ISL video recordings into datasets/stage2_isl/isl_video_manifest_template.csv.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-[#EFECE6]/70 border-b border-[#122620]/12 text-[#122620]/78">
                  <tr>
                    <th className="py-2.5 px-4 font-medium">Video ID</th>
                    <th className="py-2.5 px-3 font-medium">Signer</th>
                    <th className="py-2.5 px-3 font-medium">Label</th>
                    <th className="py-2.5 px-3 font-medium">Hand</th>
                    <th className="py-2.5 px-3 font-medium text-right">FPS / Frames</th>
                    <th className="py-2.5 px-3 font-medium">Status</th>
                    <th className="py-2.5 px-4 font-medium">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#122620]/8">
                  {manifest.map((row, idx) => (
                    <tr key={`${row.video_id}-${idx}`} className="hover:bg-[#122620]/4">
                      <td className="py-2 px-4 font-mono font-medium text-[#122620]">
                        {row.video_id}
                      </td>
                      <td className="py-2 px-3 font-mono text-[#122620]/75">{row.signer_id}</td>
                      <td className="py-2 px-3 font-mono font-semibold text-[#122620]">
                        {row.label}
                      </td>
                      <td className="py-2 px-3 text-[#122620]/75 capitalize">
                        {row.dominant_hand}
                      </td>
                      <td className="py-2 px-3 font-mono tabular-nums text-right text-[#122620]/75">
                        {row.fps} / {row.frame_count}
                      </td>
                      <td className="py-2 px-3 text-[#122620]/75 capitalize">
                        {row.validation_status}
                      </td>
                      <td className="py-2 px-4 text-[#122620]/65 max-w-xs truncate">
                        {row.notes || '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
