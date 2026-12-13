import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  Check,
  Copy,
  ImagePlus,
  Pause,
  Play,
  Plus,
  RotateCcw,
  SkipForward,
  Trash2,
  Undo2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { fetchSamplesApi, predictApi } from '../lib/api';
import {
  detectHandInImage,
  featuresToLandmarks,
  landmarksToFeatures,
} from '../lib/handTracker';
import { predictStage1BrowserOnnx } from '../lib/onnxClient';
import { formatSignForSpeech, isSpeechSupported, speakText, stopSpeech } from '../lib/speech';
import {
  LANDMARK_NAMES,
  STAGE1_LABELS,
  type Landmark3D,
  type ModelEvaluation,
  type OnnxRuntimeStatus,
  type PredictionResult,
  type SampleRecord,
  type Stage1Engine,
  type Stage1Label,
} from '../types/signbridge';
import { HandViewport } from './HandViewport';

interface HistoryEntry {
  label: string;
  confidence: number;
}

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const ACCEPTED_IMAGE_TYPES = new Set(['image/jpeg', 'image/png', 'image/webp']);

interface LiveRecognitionTabProps {
  webcamActive: boolean;
  videoStream: MediaStream | null;
  liveLandmarks: Landmark3D[] | null;
  webcamError: string | null;
  onVideoReady: (videoEl: HTMLVideoElement | null) => void;
  onStartWebcam: () => void;
  modelEvaluation: ModelEvaluation | null;
  nodeOnnxStatus: OnnxRuntimeStatus | null;
  browserOnnxStatus: OnnxRuntimeStatus | null;
  onRefreshOnnxStatus: () => void;
}

export function LiveRecognitionTab({
  webcamActive,
  videoStream,
  liveLandmarks,
  webcamError,
  onVideoReady,
  onStartWebcam,
  modelEvaluation,
  nodeOnnxStatus,
  browserOnnxStatus,
  onRefreshOnnxStatus,
}: LiveRecognitionTabProps) {
  const [sourceMode, setSourceMode] = useState<'webcam' | 'sample' | 'image'>(
    webcamActive ? 'webcam' : 'sample'
  );
  const [engine, setEngine] = useState<Stage1Engine>('rf-node');
  const autoSwitchedRef = useRef(false);
  const [mirrored, setMirrored] = useState(true);
  const [showIndices, setShowIndices] = useState(true);

  const [confidenceThreshold, setConfidenceThreshold] = useState(0.4);
  const [minimumVotes, setMinimumVotes] = useState(4);
  const [windowSize] = useState(10);

  const [selectedSampleLabel, setSelectedSampleLabel] = useState<Stage1Label>('OPEN_PALM');
  const [samples, setSamples] = useState<SampleRecord[]>([]);
  const [sampleIndex, setSampleIndex] = useState(0);
  const [isPlayingSamples, setIsPlayingSamples] = useState(false);
  const [sampleLoading, setSampleLoading] = useState(false);

  // Uploaded image state
  const [uploadedImageUrl, setUploadedImageUrl] = useState<string | null>(null);
  const [uploadedImageEl, setUploadedImageEl] = useState<HTMLImageElement | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [uploadedLandmarks, setUploadedLandmarks] = useState<Landmark3D[] | null>(null);
  const [imageBusy, setImageBusy] = useState(false);
  const [imageStatus, setImageStatus] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [latestPrediction, setLatestPrediction] = useState<PredictionResult | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [predictError, setPredictError] = useState<string | null>(null);
  const [bottomTab, setBottomTab] = useState<'landmarks' | 'history'>('landmarks');

  // Sentence Builder + TTS + Accessibility Announcer
  const [sentenceTokens, setSentenceTokens] = useState<string[]>([]);
  const [autoAppendSentence, setAutoAppendSentence] = useState(false);
  const [ttsEnabled, setTtsEnabled] = useState(false);
  const [copiedPhrase, setCopiedPhrase] = useState(false);
  const [liveAnnouncement, setLiveAnnouncement] = useState('');

  const speechAvailable = useMemo(() => isSpeechSupported(), []);
  const inFlightRef = useRef(false);
  const lastPredictTsRef = useRef(0);
  const lastAutoTokenRef = useRef<string | null>(null);
  const lastSpokenLabelRef = useRef<string | null>(null);
  const lastAnnounceTsRef = useRef(0);

  useEffect(() => {
    return () => {
      stopSpeech();
    };
  }, []);

  useEffect(() => {
    return () => {
      if (uploadedImageUrl) {
        URL.revokeObjectURL(uploadedImageUrl);
      }
    };
  }, [uploadedImageUrl]);

  useEffect(() => {
    if (webcamActive) {
      setSourceMode('webcam');
      setIsPlayingSamples(false);
      setHistory([]);
    }
  }, [webcamActive]);

  useEffect(() => {
    let cancelled = false;
    setSampleLoading(true);
    fetchSamplesApi({ dataset: 'real', label: selectedSampleLabel, limit: 30, random: true })
      .then((res) => {
        if (cancelled) return;
        setSamples(res.samples);
        setSampleIndex(0);
        setHistory([]);
      })
      .catch((err) => {
        if (!cancelled) {
          setPredictError(err instanceof Error ? err.message : 'Failed to load samples');
        }
      })
      .finally(() => {
        if (!cancelled) setSampleLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedSampleLabel]);

  const activeSample = samples[sampleIndex] ?? null;

  const activeLandmarks: Landmark3D[] | null = useMemo(() => {
    if (sourceMode === 'webcam') return liveLandmarks;
    if (sourceMode === 'image') return uploadedLandmarks;
    if (activeSample) return featuresToLandmarks(activeSample.features);
    return null;
  }, [sourceMode, liveLandmarks, uploadedLandmarks, activeSample]);

  // Auto-prefer browser ONNX Stage 1 MLP once its weights are verified ready
  useEffect(() => {
    if (autoSwitchedRef.current) return;
    if (browserOnnxStatus?.stage1.ready) {
      setEngine('onnx-web');
      autoSwitchedRef.current = true;
    } else if (nodeOnnxStatus?.stage1.ready) {
      setEngine('onnx-node');
      autoSwitchedRef.current = true;
    }
  }, [browserOnnxStatus, nodeOnnxStatus]);

  const runInference = useCallback(
    async (features: number[]) => {
      if (inFlightRef.current) return;
      inFlightRef.current = true;
      try {
        let result: PredictionResult;
        if (engine === 'onnx-web') {
          result = await predictStage1BrowserOnnx(features);
        } else if (engine === 'onnx-node') {
          result = await predictApi(features, 'onnx');
        } else {
          result = await predictApi(features, 'rf');
        }
        setLatestPrediction(result);
        setPredictError(null);
        setHistory((prev) => {
          const next = [...prev, { label: result.predictedLabel, confidence: result.confidence }];
          return next.slice(-windowSize);
        });
      } catch (err) {
        setPredictError(err instanceof Error ? err.message : 'Prediction failed');
      } finally {
        inFlightRef.current = false;
      }
    },
    [windowSize, engine]
  );

  useEffect(() => {
    if (sourceMode !== 'webcam') return;
    if (!liveLandmarks) {
      setHistory([]);
      setLatestPrediction(null);
      return;
    }

    const now = performance.now();
    if (now - lastPredictTsRef.current < 95) return;
    lastPredictTsRef.current = now;

    const features = landmarksToFeatures(liveLandmarks);
    void runInference(features);
  }, [sourceMode, liveLandmarks, runInference]);

  useEffect(() => {
    if (sourceMode !== 'sample' || !activeSample) return;
    void runInference(activeSample.features);
  }, [sourceMode, activeSample, runInference]);

  useEffect(() => {
    if (sourceMode !== 'image' || !uploadedLandmarks) return;
    void runInference(landmarksToFeatures(uploadedLandmarks));
  }, [sourceMode, uploadedLandmarks, runInference]);

  useEffect(() => {
    if (!isPlayingSamples || sourceMode !== 'sample' || samples.length === 0) return;
    const timer = window.setInterval(() => {
      setSampleIndex((prev) => (prev + 1) % samples.length);
    }, 320);
    return () => window.clearInterval(timer);
  }, [isPlayingSamples, sourceMode, samples.length]);

  const handleImageUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    setPredictError(null);
    setImageStatus(null);

    if (!ACCEPTED_IMAGE_TYPES.has(file.type)) {
      setPredictError('Unsupported image format. Upload a JPG, PNG, or WebP photo.');
      return;
    }
    if (file.size > MAX_IMAGE_BYTES) {
      setPredictError('Image exceeds the 10 MB size limit.');
      return;
    }

    setSourceMode('image');
    setIsPlayingSamples(false);
    setHistory([]);
    setLatestPrediction(null);
    setUploadedLandmarks(null);
    setImageBusy(true);
    setUploadedFileName(file.name);

    const objectUrl = URL.createObjectURL(file);
    setUploadedImageUrl(objectUrl);

    try {
      const img = await new Promise<HTMLImageElement>((resolve, reject) => {
        const el = new Image();
        el.onload = () => resolve(el);
        el.onerror = () => reject(new Error('Failed to decode the uploaded image file.'));
        el.src = objectUrl;
      });

      setUploadedImageEl(img);
      const landmarks = await detectHandInImage(img);
      if (!landmarks) {
        setUploadedLandmarks(null);
        setImageStatus(
          'No hand landmarks detected in this image. Try a clearer photo with one visible hand.'
        );
      } else {
        setUploadedLandmarks(landmarks);
        setImageStatus(`Extracted 21 3D landmarks from ${file.name}.`);
      }
    } catch (err) {
      setUploadedLandmarks(null);
      setPredictError(err instanceof Error ? err.message : 'Unable to process uploaded image.');
    } finally {
      setImageBusy(false);
    }
  };

  const stabilized = useMemo(() => {
    if (!activeLandmarks) {
      return {
        displayLabel: 'No Hand Detected',
        averageConfidence: 0,
        voteCount: 0,
        isStable: false,
        isOod: false,
      };
    }

    if (sourceMode === 'image') {
      if (!latestPrediction) {
        return {
          displayLabel: 'Classifying...',
          averageConfidence: 0,
          voteCount: 0,
          isStable: false,
          isOod: false,
        };
      }
      if (latestPrediction.predictedLabel === 'UNKNOWN') {
        return {
          displayLabel: 'Unknown / Unclear Pose',
          averageConfidence: 0,
          voteCount: 1,
          isStable: false,
          isOod: true,
        };
      }
      if (latestPrediction.confidence >= confidenceThreshold) {
        return {
          displayLabel: latestPrediction.predictedLabel,
          averageConfidence: latestPrediction.confidence,
          voteCount: 1,
          isStable: true,
          isOod: false,
        };
      }
      return {
        displayLabel: 'Uncertain',
        averageConfidence: latestPrediction.confidence,
        voteCount: 1,
        isStable: false,
        isOod: false,
      };
    }

    if (history.length === 0) {
      return {
        displayLabel: 'No Hand Detected',
        averageConfidence: 0,
        voteCount: 0,
        isStable: false,
        isOod: false,
      };
    }

    const counts = new Map<string, number>();
    for (const item of history) {
      counts.set(item.label, (counts.get(item.label) ?? 0) + 1);
    }

    let mostCommonLabel = history[history.length - 1].label;
    let voteCount = 0;
    for (const [label, count] of counts.entries()) {
      if (count > voteCount) {
        mostCommonLabel = label;
        voteCount = count;
      }
    }

    const matchingConfs = history
      .filter((h) => h.label === mostCommonLabel)
      .map((h) => h.confidence);
    const averageConfidence =
      matchingConfs.reduce((sum, c) => sum + c, 0) / Math.max(1, matchingConfs.length);

    if (mostCommonLabel === 'UNKNOWN') {
      return {
        displayLabel: 'Unknown / Unclear Pose',
        averageConfidence: 0,
        voteCount,
        isStable: false,
        isOod: true,
      };
    }

    if (voteCount >= minimumVotes && averageConfidence >= confidenceThreshold) {
      return {
        displayLabel: mostCommonLabel,
        averageConfidence,
        voteCount,
        isStable: true,
        isOod: false,
      };
    }

    return {
      displayLabel: 'Uncertain',
      averageConfidence,
      voteCount,
      isStable: false,
      isOod: false,
    };
  }, [activeLandmarks, sourceMode, latestPrediction, history, minimumVotes, confidenceThreshold]);

  // Auto-append newly stabilized sign to sentence builder & trigger optional TTS once per pose change
  useEffect(() => {
    if (!stabilized.isStable || stabilized.isOod) {
      if (!activeLandmarks || stabilized.displayLabel === 'Uncertain') {
        lastAutoTokenRef.current = null;
        lastSpokenLabelRef.current = null;
      }
      return;
    }

    const sign = stabilized.displayLabel;
    if (autoAppendSentence && lastAutoTokenRef.current !== sign) {
      lastAutoTokenRef.current = sign;
      setSentenceTokens((prev) => [...prev, sign]);
    }

    if (ttsEnabled && lastSpokenLabelRef.current !== sign) {
      lastSpokenLabelRef.current = sign;
      speakText(sign);
    }
  }, [stabilized, activeLandmarks, autoAppendSentence, ttsEnabled]);

  // Debounced screen-reader announcement
  useEffect(() => {
    const now = Date.now();
    if (!stabilized.isStable) return;
    if (now - lastAnnounceTsRef.current < 1000) return;
    lastAnnounceTsRef.current = now;
    setLiveAnnouncement(
      `Detected ${formatSignForSpeech(stabilized.displayLabel)} at ${(
        stabilized.averageConfidence * 100
      ).toFixed(0)} percent confidence`
    );
  }, [stabilized]);

  const sentenceText = sentenceTokens.map(formatSignForSpeech).join(' ');

  const handleCopyPhrase = async () => {
    if (!sentenceText) return;
    try {
      await navigator.clipboard.writeText(sentenceText);
      setCopiedPhrase(true);
      window.setTimeout(() => setCopiedPhrase(false), 1500);
    } catch {
      // Clipboard might be restricted in sandboxed iframe
    }
  };

  const statusTone = !activeLandmarks
    ? 'muted'
    : stabilized.isStable
      ? 'nominal'
      : 'warn';

  const statusText = !activeLandmarks
    ? 'No hand landmarks'
    : stabilized.isOod
      ? 'Out-of-distribution landmarks rejected'
      : sourceMode === 'image'
        ? stabilized.isStable
          ? 'Classified from uploaded image'
          : 'Low confidence on uploaded image'
        : stabilized.isStable
          ? `Stable (${stabilized.voteCount}/${history.length} votes)`
          : `Accumulating votes (${stabilized.voteCount}/${minimumVotes} required)`;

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
            Live Recognition
          </h1>
          <p className="text-xs text-[#122620]/78 mt-1.5">
            Stage 1 static hand-pose recognition (10 classes) with spatial landmark normalization.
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

      <div className="grid grid-cols-1 lg:grid-cols-[320px_1fr] gap-8 items-start">
        <aside className="glass-surface rounded-sm p-6 space-y-6">
          <div>
            <h2 className="text-sm font-semibold text-[#122620]">Input Source</h2>
            <p className="text-xs text-[#122620]/78 mt-1.5 leading-relaxed">
              Switch between live MediaPipe webcam tracking, recorded dataset frames, or an uploaded photo.
            </p>
            <div className="grid grid-cols-3 gap-1 p-1 bg-[#122620]/8 rounded-[2px] mt-3">
              <button
                type="button"
                onClick={() => {
                  setSourceMode('sample');
                  setHistory([]);
                }}
                className={`px-2 py-2 text-xs font-medium rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                  sourceMode === 'sample'
                    ? 'bg-[#122620] text-[#EFECE6]'
                    : 'text-[#122620]/80 hover:text-[#122620]'
                }`}
              >
                Sample
              </button>
              <button
                type="button"
                onClick={() => {
                  setSourceMode('webcam');
                  setIsPlayingSamples(false);
                  setHistory([]);
                  if (!webcamActive) onStartWebcam();
                }}
                className={`px-2 py-2 text-xs font-medium rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                  sourceMode === 'webcam'
                    ? 'bg-[#122620] text-[#EFECE6]'
                    : 'text-[#122620]/80 hover:text-[#122620]'
                }`}
              >
                Camera
              </button>
              <button
                type="button"
                onClick={() => {
                  setSourceMode('image');
                  setIsPlayingSamples(false);
                  setHistory([]);
                }}
                className={`px-2 py-2 text-xs font-medium rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                  sourceMode === 'image'
                    ? 'bg-[#122620] text-[#EFECE6]'
                    : 'text-[#122620]/80 hover:text-[#122620]'
                }`}
              >
                Image
              </button>
            </div>
            {webcamError && (
              <p role="alert" className="text-xs text-[#C84322] mt-2.5 leading-relaxed">
                {webcamError}
              </p>
            )}
          </div>

          {sourceMode === 'image' && (
            <div className="pt-5 border-t border-[#122620]/12 space-y-3">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-[#122620]">Upload Hand Image</h3>
                <span className="text-[11px] font-mono text-[#122620]/75">JPG / PNG / WebP</span>
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={(e) => void handleImageUpload(e)}
                className="sr-only"
                aria-label="Upload hand pose image"
              />
              <button
                type="button"
                disabled={imageBusy}
                onClick={() => fileInputRef.current?.click()}
                className="w-full inline-flex items-center justify-center gap-2 px-3 py-2.5 text-xs font-medium rounded-[2px] bg-[#C84322] text-[#EFECE6] hover:bg-[#AE371A] disabled:opacity-50 cursor-pointer"
              >
                <ImagePlus className="w-4 h-4" />
                {imageBusy ? 'Detecting Landmarks...' : 'Choose Image File'}
              </button>
              {uploadedFileName && (
                <div className="text-xs font-mono text-[#122620]/80 truncate">
                  File: {uploadedFileName}
                </div>
              )}
              {imageStatus && (
                <p className="text-xs text-[#122620]/78 leading-relaxed">{imageStatus}</p>
              )}
            </div>
          )}

          {sourceMode === 'sample' && (
            <div className="pt-5 border-t border-[#122620]/12">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-semibold text-[#122620]">Test Recorded Pose</h3>
                <span className="text-xs font-mono tabular-nums text-[#122620]/75">
                  {samples.length > 0 ? `#${sampleIndex + 1}/${samples.length}` : '0'}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-1.5 mt-3">
                {STAGE1_LABELS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() => setSelectedSampleLabel(item.label)}
                    className={`px-2.5 py-2 text-left text-xs font-medium rounded-[2px] border transition-colors whitespace-nowrap truncate cursor-pointer ${
                      selectedSampleLabel === item.label
                        ? 'bg-[#122620] text-[#EFECE6] border-[#122620]'
                        : 'bg-[#EFECE6]/55 text-[#122620]/88 border-[#122620]/15 hover:border-[#122620]/45'
                    }`}
                  >
                    {item.displayName}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-2 mt-3.5">
                <button
                  type="button"
                  disabled={sampleLoading || samples.length === 0}
                  onClick={() => setIsPlayingSamples((p) => !p)}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium rounded-[2px] bg-[#C84322] text-[#EFECE6] hover:bg-[#AE371A] disabled:opacity-45 whitespace-nowrap cursor-pointer"
                >
                  {isPlayingSamples ? (
                    <Pause className="w-3.5 h-3.5" />
                  ) : (
                    <Play className="w-3.5 h-3.5" />
                  )}
                  {isPlayingSamples ? 'Pause Stream' : 'Stream Frames'}
                </button>
                <button
                  type="button"
                  disabled={sampleLoading || samples.length === 0}
                  onClick={() => setSampleIndex((prev) => (prev + 1) % Math.max(1, samples.length))}
                  className="inline-flex items-center justify-center gap-1 px-3 py-2 text-xs font-medium rounded-[2px] border border-[#122620]/25 text-[#122620] hover:bg-[#122620]/6 disabled:opacity-45 whitespace-nowrap cursor-pointer"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  Next
                </button>
              </div>
            </div>
          )}

          <div className="pt-5 border-t border-[#122620]/12 space-y-4">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#122620]">Prediction Smoother</h3>
              <button
                type="button"
                onClick={() => setHistory([])}
                className="inline-flex items-center gap-1 text-xs font-medium text-[#122620]/78 hover:text-[#122620] whitespace-nowrap cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                Reset
              </button>
            </div>

            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <label htmlFor="conf-threshold" className="text-[#122620]/82">
                  Confidence threshold
                </label>
                <span className="font-mono tabular-nums font-medium text-[#122620]">
                  {(confidenceThreshold * 100).toFixed(0)}%
                </span>
              </div>
              <input
                id="conf-threshold"
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={confidenceThreshold}
                onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                className="w-full accent-[#122620]"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs mb-1.5">
                <label htmlFor="min-votes" className="text-[#122620]/82">
                  Minimum votes (window of {windowSize})
                </label>
                <span className="font-mono tabular-nums font-medium text-[#122620]">
                  {minimumVotes} / {windowSize}
                </span>
              </div>
              <input
                id="min-votes"
                type="range"
                min={1}
                max={windowSize}
                step={1}
                value={minimumVotes}
                onChange={(e) => setMinimumVotes(Number(e.target.value))}
                className="w-full accent-[#122620]"
              />
            </div>

            <div className="space-y-2.5 pt-1">
              <label className="flex items-center justify-between text-xs text-[#122620]/86 cursor-pointer">
                <span>Mirror viewport</span>
                <input
                  type="checkbox"
                  checked={mirrored}
                  onChange={(e) => setMirrored(e.target.checked)}
                  className="accent-[#122620]"
                />
              </label>
              <label className="flex items-center justify-between text-xs text-[#122620]/86 cursor-pointer">
                <span>Show 21 landmark indices</span>
                <input
                  type="checkbox"
                  checked={showIndices}
                  onChange={(e) => setShowIndices(e.target.checked)}
                  className="accent-[#122620]"
                />
              </label>
            </div>
          </div>

          <div className="pt-5 border-t border-[#122620]/12 text-xs text-[#122620]/78 space-y-3">
            <div className="flex items-center justify-between">
              <div className="font-semibold text-[#122620]">Inference Engine</div>
              <button
                type="button"
                onClick={onRefreshOnnxStatus}
                className="text-[11px] font-medium text-[#122620]/78 hover:text-[#122620] underline underline-offset-2 cursor-pointer"
              >
                Recheck
              </button>
            </div>

            <div className="space-y-1.5">
              {(
                [
                  {
                    id: 'onnx-web' as Stage1Engine,
                    label: 'ONNX MLP · Browser',
                    sub: browserOnnxStatus?.stage1.ready
                      ? 'ort-web · ready'
                      : 'weights missing',
                    ready: Boolean(browserOnnxStatus?.stage1.ready),
                  },
                  {
                    id: 'onnx-node' as Stage1Engine,
                    label: 'ONNX MLP · Node API',
                    sub: nodeOnnxStatus?.stage1.ready
                      ? 'ort-node · ready'
                      : 'weights missing',
                    ready: Boolean(nodeOnnxStatus?.stage1.ready),
                  },
                  {
                    id: 'rf-node' as Stage1Engine,
                    label: 'Random Forest · Node',
                    sub: modelEvaluation
                      ? `${(modelEvaluation.accuracy * 100).toFixed(1)}% ${
                          modelEvaluation.splitStrategy === 'burst-grouped' ? 'burst' : 'acc'
                        }`
                      : 'initializing',
                    ready: Boolean(modelEvaluation),
                  },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    setEngine(opt.id);
                    setHistory([]);
                    setPredictError(null);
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
                        ? 'text-[#EFECE6]/90'
                        : opt.ready
                          ? 'text-[#122620]/75'
                          : 'text-[#B53718]'
                    }`}
                  >
                    {opt.sub}
                  </span>
                </button>
              ))}
            </div>

            {(engine === 'onnx-web' || engine === 'onnx-node') && (
              <div className="space-y-1 pt-1">
                <div className="flex justify-between">
                  <span>Normalization</span>
                  <span className="font-mono text-[#122620]">wrist_0 / palm_9</span>
                </div>
                <div className="flex justify-between">
                  <span>MLP test accuracy</span>
                  <span className="font-mono tabular-nums text-[#122620]">
                    {(
                      ((engine === 'onnx-web'
                        ? browserOnnxStatus?.stage1.testAccuracy
                        : nodeOnnxStatus?.stage1.testAccuracy) ?? 0.9977) * 100
                    ).toFixed(2)}
                    %
                  </span>
                </div>
                {((engine === 'onnx-web' && browserOnnxStatus?.stage1.error) ||
                  (engine === 'onnx-node' && nodeOnnxStatus?.stage1.error)) && (
                  <div className="text-[11px] text-[#B53718] leading-relaxed pt-1 space-y-1">
                    <p>
                      {engine === 'onnx-web'
                        ? browserOnnxStatus?.stage1.error
                        : nodeOnnxStatus?.stage1.error}
                    </p>
                    {(engine === 'onnx-web'
                      ? browserOnnxStatus?.stage1.error
                      : nodeOnnxStatus?.stage1.error
                    )?.includes('external weights') && (
                      <p className="text-[#122620]/80">
                        Add <span className="font-mono">stage1_hand_pose_mlp.onnx.data</span> to{' '}
                        <span className="font-mono">public/models/</span> (or export with{' '}
                        <span className="font-mono">dynamo=False</span>). Random Forest · Node works
                        immediately meanwhile.
                      </p>
                    )}
                  </div>
                )}
              </div>
            )}

            {engine === 'rf-node' &&
              (modelEvaluation ? (
                <div className="space-y-1 pt-1">
                  <div className="flex justify-between">
                    <span>Dataset</span>
                    <span className="font-mono text-[#122620]">{modelEvaluation.datasetKey}</span>
                  </div>
                  <div className="flex justify-between">
                    <span>Split strategy</span>
                    <span className="font-mono text-[#122620]">
                      {modelEvaluation.splitStrategy ?? 'stratified'}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Test accuracy</span>
                    <span className="font-mono tabular-nums text-[#122620]">
                      {(modelEvaluation.accuracy * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span>Trees</span>
                    <span className="font-mono tabular-nums text-[#122620]">
                      {modelEvaluation.config.nEstimators}
                    </span>
                  </div>
                </div>
              ) : (
                <div>Initializing Random Forest...</div>
              ))}
          </div>
        </aside>

        <div className="space-y-6 min-w-0">
          {predictError && (
            <div
              role="alert"
              className="glass-surface border-[#C84322]/40 text-[#B53718] rounded-sm px-4 py-2.5 text-xs font-medium"
            >
              {predictError}
            </div>
          )}

          <div className="grid grid-cols-1 xl:grid-cols-[1fr_280px] gap-6 items-start">
            <HandViewport
              mode={sourceMode}
              videoStream={videoStream}
              uploadedImageEl={uploadedImageEl}
              landmarks={activeLandmarks}
              mirrored={mirrored}
              showIndices={showIndices}
              overlayTitle={stabilized.displayLabel}
              overlaySubtitle={
                activeLandmarks
                  ? stabilized.isOod
                    ? 'Degenerate or non-hand landmark geometry'
                    : `Confidence ${(stabilized.averageConfidence * 100).toFixed(1)}% · ${
                        latestPrediction ? `${latestPrediction.inferenceMs.toFixed(1)} ms` : '—'
                      }`
                  : 'Waiting for hand pose'
              }
              statusLabel={statusText}
              statusTone={statusTone}
              sampleGroundTruth={
                sourceMode === 'sample'
                  ? activeSample?.label ?? null
                  : sourceMode === 'image'
                    ? uploadedFileName
                    : null
              }
              onVideoReady={onVideoReady}
            />

            <div className="glass-surface rounded-sm p-5">
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-xs font-semibold text-[#122620]">Class Probabilities</h3>
                <span className="text-[11px] font-mono text-[#122620]/75">10 poses</span>
              </div>
              <div className="space-y-3">
                {(
                  latestPrediction?.probabilities ??
                  STAGE1_LABELS.map((l) => ({ label: l.label, probability: 0 }))
                ).map((entry) => {
                  const pct = entry.probability * 100;
                  const isTop =
                    latestPrediction &&
                    latestPrediction.predictedLabel !== 'UNKNOWN' &&
                    entry.label === latestPrediction.predictedLabel;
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
              </div>
            </div>
          </div>

          {/* Multi-Sign Sentence Builder */}
          <section className="glass-surface rounded-sm p-5 space-y-3.5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-[#122620]">
                  Sign-to-Sentence Builder
                </h2>
                <p className="text-xs text-[#122620]/75 mt-0.5">
                  Compose multi-sign sequences manually or automatically when predictions stabilize.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <label className="inline-flex items-center gap-1.5 text-xs text-[#122620]/86 mr-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={autoAppendSentence}
                    onChange={(e) => setAutoAppendSentence(e.target.checked)}
                    className="accent-[#122620]"
                  />
                  Auto-append stable sign
                </label>
                <button
                  type="button"
                  disabled={!stabilized.isStable || stabilized.isOod}
                  onClick={() => setSentenceTokens((prev) => [...prev, stabilized.displayLabel])}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#122620] text-[#EFECE6] rounded-[2px] hover:bg-[#1B372E] disabled:opacity-45 cursor-pointer"
                >
                  <Plus className="w-3.5 h-3.5" />
                  Add Sign
                </button>
                <button
                  type="button"
                  disabled={sentenceTokens.length === 0}
                  onClick={() => setSentenceTokens((prev) => prev.slice(0, -1))}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium border border-[#122620]/22 text-[#122620] rounded-[2px] hover:border-[#122620]/50 disabled:opacity-45 cursor-pointer"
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
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium border border-[#122620]/22 text-[#122620] rounded-[2px] hover:border-[#122620]/50 disabled:opacity-45 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  Clear
                </button>
                <button
                  type="button"
                  disabled={!speechAvailable || sentenceTokens.length === 0}
                  onClick={() => speakText(sentenceText)}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium bg-[#C84322] text-[#EFECE6] rounded-[2px] hover:bg-[#AE371A] disabled:opacity-45 cursor-pointer"
                >
                  <Volume2 className="w-3.5 h-3.5" />
                  Speak Phrase
                </button>
                <button
                  type="button"
                  disabled={sentenceTokens.length === 0}
                  onClick={() => void handleCopyPhrase()}
                  className="inline-flex items-center gap-1 px-2.5 py-1.5 text-xs font-medium border border-[#122620]/22 text-[#122620] rounded-[2px] hover:border-[#122620]/50 disabled:opacity-45 cursor-pointer"
                >
                  {copiedPhrase ? (
                    <Check className="w-3.5 h-3.5" />
                  ) : (
                    <Copy className="w-3.5 h-3.5" />
                  )}
                  {copiedPhrase ? 'Copied' : 'Copy'}
                </button>
              </div>
            </div>

            <div className="min-h-[46px] px-4 py-3 bg-[#EFECE6]/75 border border-[#122620]/15 rounded-[2px] flex flex-wrap items-center gap-2">
              {sentenceTokens.length === 0 ? (
                <span className="text-xs text-[#122620]/70">
                  No signs queued yet. Hold a pose until stable or click &ldquo;Add Sign&rdquo;.
                </span>
              ) : (
                sentenceTokens.map((tok, idx) => (
                  <button
                    key={`${tok}-${idx}`}
                    type="button"
                    title="Click to remove token"
                    onClick={() =>
                      setSentenceTokens((prev) => prev.filter((_, itemIdx) => itemIdx !== idx))
                    }
                    className="px-2.5 py-1 text-xs font-mono font-medium bg-[#122620] text-[#EFECE6] rounded-[2px] hover:bg-[#C84322] transition-colors cursor-pointer"
                  >
                    {formatSignForSpeech(tok)} ×
                  </button>
                ))
              )}
            </div>
          </section>

          <section className="glass-surface rounded-sm overflow-hidden">
            <div className="flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-b border-[#122620]/12">
              <div className="flex items-center gap-1 bg-[#122620]/6 p-1 rounded-[2px]">
                <button
                  type="button"
                  onClick={() => setBottomTab('landmarks')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                    bottomTab === 'landmarks'
                      ? 'bg-[#122620] text-[#EFECE6]'
                      : 'text-[#122620]/78 hover:text-[#122620]'
                  }`}
                >
                  21 Landmark Coordinates
                </button>
                <button
                  type="button"
                  onClick={() => setBottomTab('history')}
                  className={`px-3 py-1.5 text-xs font-medium rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                    bottomTab === 'history'
                      ? 'bg-[#122620] text-[#EFECE6]'
                      : 'text-[#122620]/78 hover:text-[#122620]'
                  }`}
                >
                  Sliding Window ({history.length}/{windowSize})
                </button>
              </div>
              <div className="text-xs text-[#122620]/75 font-mono">63 features (x0–z20)</div>
            </div>

            {bottomTab === 'landmarks' ? (
              <div className="overflow-x-auto max-h-64 overflow-y-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead className="sticky top-0 bg-[#EFECE6] border-b border-[#122620]/12 text-[#122620]/78">
                    <tr>
                      <th className="py-2.5 px-4 font-medium">Index</th>
                      <th className="py-2.5 px-4 font-medium">Anatomical Joint</th>
                      <th className="py-2.5 px-4 font-medium text-right">X</th>
                      <th className="py-2.5 px-4 font-medium text-right">Y</th>
                      <th className="py-2.5 px-4 font-medium text-right">Z (Depth)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#122620]/8 font-mono tabular-nums">
                    {LANDMARK_NAMES.map((name, idx) => {
                      const pt = activeLandmarks?.[idx];
                      return (
                        <tr key={name} className="hover:bg-[#122620]/4">
                          <td className="py-1.5 px-4 text-[#122620]/75">{idx}</td>
                          <td className="py-1.5 px-4 font-sans text-[#122620]">{name}</td>
                          <td className="py-1.5 px-4 text-right text-[#122620]">
                            {pt ? pt.x.toFixed(4) : '—'}
                          </td>
                          <td className="py-1.5 px-4 text-right text-[#122620]">
                            {pt ? pt.y.toFixed(4) : '—'}
                          </td>
                          <td className="py-1.5 px-4 text-right text-[#122620]/82">
                            {pt ? pt.z.toFixed(4) : '—'}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="p-5">
                {history.length === 0 ? (
                  <p className="text-xs text-[#122620]/75">
                    No frames in the rolling prediction buffer yet. Step through recorded samples or
                    enable the camera to observe temporal majority voting.
                  </p>
                ) : (
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5">
                    {history.map((entry, i) => (
                      <div
                        key={`${i}-${entry.label}`}
                        className="border border-[#122620]/14 rounded-[2px] px-3 py-2 bg-[#EFECE6]/70"
                      >
                        <div className="text-[11px] font-mono text-[#122620]/75">Frame {i + 1}</div>
                        <div className="text-xs font-mono font-semibold text-[#122620] truncate mt-0.5">
                          {entry.label}
                        </div>
                        <div className="text-[11px] font-mono tabular-nums text-[#122620]/80 mt-0.5">
                          {(entry.confidence * 100).toFixed(1)}%
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
