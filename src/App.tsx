import { useCallback, useEffect, useRef, useState } from 'react';
import { Camera, CameraOff } from 'lucide-react';
import { fetchAuthStatusApi, fetchModelStatusApi, fetchOnnxStatusApi } from './lib/api';
import {
  detectStage2Landmarks,
  getHandLandmarker,
  getPoseLandmarker,
  type Stage2FrameDetection,
} from './lib/handTracker';
import { getBrowserOnnxStatus } from './lib/onnxClient';
import type { AuthStatus, Landmark3D, ModelEvaluation, OnnxRuntimeStatus } from './types/signbridge';
import { BrandLogo } from './components/BrandLogo';
import { Preloader } from './components/Preloader';
import { EditorialHero } from './components/EditorialHero';
import { LiveRecognitionTab } from './components/LiveRecognitionTab';
import { CollectDataTab } from './components/CollectDataTab';
import { ValidateTrainTab } from './components/ValidateTrainTab';
import { Stage2IslTab } from './components/Stage2IslTab';

type TabKey = 'home' | 'live' | 'collect' | 'validate' | 'stage2';

const NAV_LINKS: Array<{ id: TabKey; label: string }> = [
  { id: 'home', label: 'Overview' },
  { id: 'live', label: 'Recognize' },
  { id: 'collect', label: 'Collect' },
  { id: 'validate', label: 'Train' },
  { id: 'stage2', label: 'Stage 2 ISL' },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('home');
  const [revealReady, setRevealReady] = useState(false);
  const [modelEvaluation, setModelEvaluation] = useState<ModelEvaluation | null>(null);
  const [nodeOnnxStatus, setNodeOnnxStatus] = useState<OnnxRuntimeStatus | null>(null);
  const [browserOnnxStatus, setBrowserOnnxStatus] = useState<OnnxRuntimeStatus | null>(null);
  const [authStatus, setAuthStatus] = useState<AuthStatus | null>(null);
  const [datasetRefreshSignal, setDatasetRefreshSignal] = useState(0);

  // Shared webcam + MediaPipe HandLandmarker / PoseLandmarker state
  const [webcamActive, setWebcamActive] = useState(false);
  const [webcamLoading, setWebcamLoading] = useState(false);
  const [webcamError, setWebcamError] = useState<string | null>(null);
  const [videoStream, setVideoStream] = useState<MediaStream | null>(null);
  const [liveLandmarks, setLiveLandmarks] = useState<Landmark3D[] | null>(null);
  const [liveStage2Frame, setLiveStage2Frame] = useState<Stage2FrameDetection | null>(null);

  const activeVideoRef = useRef<HTMLVideoElement | null>(null);
  const trackingRafRef = useRef<number>(0);
  const activeTabRef = useRef<TabKey>(activeTab);
  activeTabRef.current = activeTab;

  const refreshAuthStatus = useCallback(() => {
    fetchAuthStatusApi()
      .then((res) => setAuthStatus(res))
      .catch(() => {});
  }, []);

  const refreshOnnxStatus = useCallback(() => {
    fetchOnnxStatusApi()
      .then((res) => setNodeOnnxStatus(res))
      .catch(() => {});
    getBrowserOnnxStatus()
      .then((res) => setBrowserOnnxStatus(res))
      .catch(() => {});
  }, []);

  useEffect(() => {
    let cancelled = false;
    refreshOnnxStatus();
    refreshAuthStatus();
    fetchModelStatusApi()
      .then((evalRes) => {
        if (!cancelled) setModelEvaluation(evalRes);
      })
      .catch(() => {
        window.setTimeout(() => {
          if (cancelled) return;
          fetchModelStatusApi()
            .then((res) => {
              if (!cancelled) setModelEvaluation(res);
            })
            .catch(() => {});
        }, 1500);
      });

    return () => {
      cancelled = true;
    };
  }, [refreshOnnxStatus, refreshAuthStatus]);

  const stopWebcam = useCallback(() => {
    if (trackingRafRef.current) {
      cancelAnimationFrame(trackingRafRef.current);
      trackingRafRef.current = 0;
    }
    setVideoStream((prev) => {
      prev?.getTracks().forEach((track) => track.stop());
      return null;
    });
    setWebcamActive(false);
    setLiveLandmarks(null);
    setLiveStage2Frame(null);
  }, []);

  const startWebcam = useCallback(async () => {
    if (webcamActive || webcamLoading) return;
    setWebcamLoading(true);
    setWebcamError(null);

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Webcam API is unavailable in this browser context.');
      }

      const [stream] = await Promise.all([
        navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 960 }, height: { ideal: 600 }, facingMode: 'user' },
          audio: false,
        }),
        getHandLandmarker(),
      ]);

      setVideoStream(stream);
      setWebcamActive(true);
    } catch (err) {
      const msg =
        err instanceof Error
          ? err.message
          : 'Unable to start webcam or initialize MediaPipe HandLandmarker.';
      setWebcamError(
        `${msg} You can still test live Stage 1 ONNX / Random Forest inference using Recorded Sample mode.`
      );
      stopWebcam();
    } finally {
      setWebcamLoading(false);
    }
  }, [webcamActive, webcamLoading, stopWebcam]);

  useEffect(() => {
    return () => {
      stopWebcam();
    };
  }, [stopWebcam]);

  useEffect(() => {
    if (!webcamActive) return;

    let cancelled = false;
    let lastVideoTime = -1;

    const runDetection = async () => {
      let handLandmarker;
      try {
        handLandmarker = await getHandLandmarker();
      } catch (err) {
        if (!cancelled) {
          setWebcamError(
            err instanceof Error ? err.message : 'MediaPipe HandLandmarker failed to initialize.'
          );
        }
        return;
      }

      let poseLandmarkerPromise: ReturnType<typeof getPoseLandmarker> | null = null;
      let poseLandmarker: Awaited<ReturnType<typeof getPoseLandmarker>> | null = null;

      const tick = () => {
        if (cancelled) return;
        const video = activeVideoRef.current;
        if (video && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
          lastVideoTime = video.currentTime;
          try {
            if (activeTabRef.current === 'stage2') {
              if (!poseLandmarker && !poseLandmarkerPromise) {
                poseLandmarkerPromise = getPoseLandmarker()
                  .then((pl) => {
                    poseLandmarker = pl;
                    return pl;
                  })
                  .catch((err) => {
                    poseLandmarkerPromise = null;
                    if (!cancelled) {
                      setWebcamError(
                        err instanceof Error
                          ? `PoseLandmarker failed to initialize: ${err.message}`
                          : 'MediaPipe PoseLandmarker failed to initialize for Stage 2.'
                      );
                    }
                    return null as never;
                  });
              }
              if (poseLandmarker) {
                const frame = detectStage2Landmarks(
                  handLandmarker,
                  poseLandmarker,
                  video,
                  performance.now()
                );
                setLiveStage2Frame(frame);
                setLiveLandmarks(frame.rightHand ?? frame.leftHand ?? null);
              }
            } else {
              const results = handLandmarker.detectForVideo(video, performance.now());
              if (results.landmarks && results.landmarks.length > 0) {
                const firstHand = results.landmarks[0].map((pt) => ({
                  x: pt.x,
                  y: pt.y,
                  z: pt.z,
                }));
                setLiveLandmarks(firstHand);
              } else {
                setLiveLandmarks(null);
              }
            }
          } catch {
            // Skip occasional frame decode race
          }
        }
        trackingRafRef.current = requestAnimationFrame(tick);
      };

      trackingRafRef.current = requestAnimationFrame(tick);
    };

    void runDetection();
    return () => {
      cancelled = true;
      if (trackingRafRef.current) {
        cancelAnimationFrame(trackingRafRef.current);
        trackingRafRef.current = 0;
      }
    };
  }, [webcamActive]);

  const handleVideoReady = useCallback((videoEl: HTMLVideoElement | null) => {
    activeVideoRef.current = videoEl;
  }, []);

  const handlePreloaderComplete = useCallback(() => {
    setRevealReady(true);
  }, []);

  return (
    <div className="min-h-screen flex flex-col physical-paper-backdrop text-[#122620]">
      <Preloader onComplete={handlePreloaderComplete} />

      {/* Simple, Uncomplicated 3-Zone Editorial Header with Original Logo */}
      <header className="sticky top-0 z-30 glass-surface border-x-0 border-t-0">
        <div className="max-w-[1440px] mx-auto px-6 lg:px-12 h-[4.5rem] flex items-center justify-between gap-8">
          <a
            href="#overview"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('home');
            }}
            className="inline-flex items-center gap-2.5 text-[#122620] whitespace-nowrap shrink-0"
          >
            <BrandLogo className="w-7 h-7" />
            <span
              className="text-xl font-medium tracking-[-0.02em]"
              style={{ fontFamily: 'var(--font-display)' }}
            >
              SignBridge
            </span>
          </a>

          <nav
            className="hidden md:flex items-center gap-8"
            aria-label="Primary navigation"
          >
            {NAV_LINKS.map((link) => {
              const isActive = activeTab === link.id;
              return (
                <button
                  key={link.id}
                  type="button"
                  onClick={() => setActiveTab(link.id)}
                  className={`text-sm font-medium transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer pb-0.5 border-b ${
                    isActive
                      ? 'text-[#122620] border-[#C84322]'
                      : 'text-[#122620]/68 border-transparent hover:text-[#122620]'
                  }`}
                >
                  {link.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              disabled={webcamLoading}
              onClick={() => {
                if (webcamActive) {
                  stopWebcam();
                } else {
                  if (activeTab === 'validate') {
                    setActiveTab('live');
                  }
                  void startWebcam();
                }
              }}
              className={`inline-flex items-center gap-2 px-4 py-2.5 text-xs font-medium rounded-sm transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                webcamActive
                  ? 'bg-[#122620] text-[#EFECE6] hover:bg-[#1B372E]'
                  : 'border border-[#122620]/28 text-[#122620] hover:border-[#122620] hover:bg-[#122620] hover:text-[#EFECE6]'
              } disabled:opacity-60`}
            >
              {webcamActive ? (
                <>
                  <CameraOff className="w-3.5 h-3.5" />
                  Stop Camera
                </>
              ) : (
                <>
                  <Camera className="w-3.5 h-3.5" />
                  {webcamLoading ? 'Starting...' : 'Start Camera'}
                </>
              )}
            </button>
          </div>
        </div>

        {/* Clean mobile nav row */}
        <div className="md:hidden border-t border-[#122620]/10 px-6 py-2.5 flex items-center gap-5 overflow-x-auto">
          {NAV_LINKS.map((link) => {
            const isActive = activeTab === link.id;
            return (
              <button
                key={link.id}
                type="button"
                onClick={() => setActiveTab(link.id)}
                className={`text-xs font-medium whitespace-nowrap shrink-0 ${
                  isActive ? 'text-[#C84322]' : 'text-[#122620]/70'
                }`}
              >
                {link.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Main Content */}
      <main className="relative z-10 flex-1">
        {activeTab === 'home' && (
          <>
            <EditorialHero
              revealReady={revealReady}
              webcamActive={webcamActive}
              videoStream={videoStream}
              liveLandmarks={liveLandmarks}
              modelEvaluation={modelEvaluation}
              stage1OnnxReady={Boolean(browserOnnxStatus?.stage1.ready)}
              onVideoReady={handleVideoReady}
              onOpenRecognize={() => setActiveTab('live')}
              onOpenTrain={() => setActiveTab('validate')}
              onStartWebcam={() => void startWebcam()}
            />

            {/* Uncluttered Editorial Pipeline Strip below the fold */}
            <section className="border-t border-[#122620]/14 py-20">
              <div className="max-w-[1440px] mx-auto px-6 lg:px-12 grid grid-cols-1 md:grid-cols-3 gap-12 lg:gap-16">
                <div className="space-y-3">
                  <div className="text-xs font-mono tabular-nums text-[#122620]/75">01</div>
                  <h2
                    className="text-2xl font-medium text-[#122620]"
                    style={{ fontFamily: 'var(--font-display)' }}
                  >
                    Stage 1 Hand-Pose Studio
                  </h2>
                  <p className="text-sm leading-relaxed text-[#122620]/82">
                    Extracts 21 3D hand joints from webcam, uploaded photos, or CSV samples across
                    10 static hand poses with majority-vote smoothing and phrase building.
                  </p>
                  <button
                    type="button"
                    onClick={() => setActiveTab('live')}
                    className="text-xs font-medium text-[#122620] underline underline-offset-4 decoration-[#122620]/40 hover:decoration-[#C84322] cursor-pointer pt-1"
                  >
                    Open Live Recognition
                  </button>
                </div>

                <div className="space-y-3">
                  <div className="text-xs font-mono tabular-nums text-[#122620]/75">02</div>
                  <h2
                    className="text-2xl font-medium text-[#122620]"
                    style={{ fontFamily: 'var(--font-display)' }}
                  >
                    Real Sample Collection
                  </h2>
                  <p className="text-sm leading-relaxed text-[#122620]/82">
                    Record labeled 63-feature static hand poses directly into your Stage 1 CSV
                    dataset using single-key shortcuts for rapid capture.
                  </p>
                  <button
                    type="button"
                    onClick={() => setActiveTab('collect')}
                    className="text-xs font-medium text-[#122620] underline underline-offset-4 decoration-[#122620]/40 hover:decoration-[#C84322] cursor-pointer pt-1"
                  >
                    Collect Hand Samples
                  </button>
                </div>

                <div className="space-y-3">
                  <div className="text-xs font-mono tabular-nums text-[#122620]/75">03</div>
                  <h2
                    className="text-2xl font-medium text-[#122620]"
                    style={{ fontFamily: 'var(--font-display)' }}
                  >
                    Validation &amp; Stage 2 ISL
                  </h2>
                  <p className="text-sm leading-relaxed text-[#122620]/82">
                    Audit{' '}
                    {modelEvaluation
                      ? `${modelEvaluation.totalSamples.toLocaleString()} Stage 1 samples (${(
                          modelEvaluation.accuracy * 100
                        ).toFixed(1)}% ${modelEvaluation.splitStrategy ?? 'RF'} accuracy)`
                      : 'Stage 1 data'}
                    , verify Stage 1 ONNX MLP, and inspect the 262-sign Stage 2 ISL BiGRU pipeline.
                  </p>
                  <div className="flex flex-wrap items-center gap-5 pt-1">
                    <button
                      type="button"
                      onClick={() => setActiveTab('validate')}
                      className="text-xs font-medium text-[#122620] underline underline-offset-4 decoration-[#122620]/40 hover:decoration-[#C84322] cursor-pointer"
                    >
                      Validate &amp; Train
                    </button>
                    <button
                      type="button"
                      onClick={() => setActiveTab('stage2')}
                      className="text-xs font-medium text-[#122620] underline underline-offset-4 decoration-[#122620]/40 hover:decoration-[#C84322] cursor-pointer"
                    >
                      Stage 2 ISL (262 signs)
                    </button>
                  </div>
                </div>
              </div>
            </section>
          </>
        )}

        {activeTab === 'live' && (
          <div className="max-w-[1440px] w-full mx-auto px-6 lg:px-12 py-8">
            <LiveRecognitionTab
              webcamActive={webcamActive}
              videoStream={videoStream}
              liveLandmarks={liveLandmarks}
              webcamError={webcamError}
              onVideoReady={handleVideoReady}
              onStartWebcam={() => void startWebcam()}
              modelEvaluation={modelEvaluation}
              nodeOnnxStatus={nodeOnnxStatus}
              browserOnnxStatus={browserOnnxStatus}
              onRefreshOnnxStatus={refreshOnnxStatus}
            />
          </div>
        )}

        {activeTab === 'collect' && (
          <div className="max-w-[1440px] w-full mx-auto px-6 lg:px-12 py-8">
            <CollectDataTab
              webcamActive={webcamActive}
              videoStream={videoStream}
              liveLandmarks={liveLandmarks}
              webcamError={webcamError}
              onVideoReady={handleVideoReady}
              onStartWebcam={() => void startWebcam()}
              onDatasetMutated={() => setDatasetRefreshSignal((n) => n + 1)}
              authStatus={authStatus}
              onAuthChanged={refreshAuthStatus}
            />
          </div>
        )}

        {activeTab === 'validate' && (
          <div className="max-w-[1440px] w-full mx-auto px-6 lg:px-12 py-8">
            <ValidateTrainTab
              modelEvaluation={modelEvaluation}
              onModelTrained={(evalRes) => setModelEvaluation(evalRes)}
              refreshSignal={datasetRefreshSignal}
              nodeOnnxStatus={nodeOnnxStatus}
              browserOnnxStatus={browserOnnxStatus}
              onRefreshOnnxStatus={refreshOnnxStatus}
              authStatus={authStatus}
              onAuthChanged={refreshAuthStatus}
            />
          </div>
        )}

        {activeTab === 'stage2' && (
          <div className="max-w-[1440px] w-full mx-auto px-6 lg:px-12 py-8">
            <Stage2IslTab
              refreshSignal={datasetRefreshSignal}
              webcamActive={webcamActive}
              videoStream={videoStream}
              liveStage2Frame={liveStage2Frame}
              webcamError={webcamError}
              onVideoReady={handleVideoReady}
              onStartWebcam={() => void startWebcam()}
              nodeOnnxStatus={nodeOnnxStatus}
              browserOnnxStatus={browserOnnxStatus}
              onRefreshOnnxStatus={refreshOnnxStatus}
              authStatus={authStatus}
              onAuthChanged={refreshAuthStatus}
            />
          </div>
        )}
      </main>

      {/* Quiet Editorial Footer */}
      <footer className="relative z-10 border-t border-[#122620]/12 py-7">
        <div className="max-w-[1440px] mx-auto px-6 lg:px-12 flex flex-wrap items-center justify-between gap-4 text-xs text-[#122620]/78">
          <span style={{ fontFamily: 'var(--font-display)' }} className="text-sm text-[#122620]">
            SignBridge AI
          </span>
          <div className="flex items-center gap-6">
            <button
              type="button"
              onClick={() => setActiveTab('live')}
              className="hover:text-[#122620] cursor-pointer"
            >
              Recognize
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('collect')}
              className="hover:text-[#122620] cursor-pointer"
            >
              Collect
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('validate')}
              className="hover:text-[#122620] cursor-pointer"
            >
              Train
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('stage2')}
              className="hover:text-[#122620] cursor-pointer"
            >
              Stage 2 ISL
            </button>
          </div>
        </div>
      </footer>
    </div>
  );
}
