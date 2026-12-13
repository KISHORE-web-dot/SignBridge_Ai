import { useCallback, useEffect, useState } from 'react';
import { Camera, Download, PlusCircle } from 'lucide-react';
import { downloadCsvApi, saveSampleApi, validateDatasetApi } from '../lib/api';
import { landmarksToFeatures } from '../lib/handTracker';
import { STAGE1_LABELS, type AuthStatus, type Landmark3D, type Stage1Label } from '../types/signbridge';
import { AdminAccessBar } from './AdminAccessBar';
import { HandViewport } from './HandViewport';

interface CapturedLogItem {
  timestamp: string;
  label: string;
  totalForLabel: number;
}

interface CollectDataTabProps {
  webcamActive: boolean;
  videoStream: MediaStream | null;
  liveLandmarks: Landmark3D[] | null;
  webcamError: string | null;
  onVideoReady: (videoEl: HTMLVideoElement | null) => void;
  onStartWebcam: () => void;
  onDatasetMutated: () => void;
  authStatus: AuthStatus | null;
  onAuthChanged: () => void;
}

export function CollectDataTab({
  webcamActive,
  videoStream,
  liveLandmarks,
  webcamError,
  onVideoReady,
  onStartWebcam,
  onDatasetMutated,
  authStatus,
  onAuthChanged,
}: CollectDataTabProps) {
  const [selectedLabel, setSelectedLabel] = useState<Stage1Label>('OPEN_PALM');
  const [labelCounts, setLabelCounts] = useState<Record<string, number>>({});
  const [totalSamples, setTotalSamples] = useState<number>(0);
  const [saving, setSaving] = useState(false);
  const [feedback, setFeedback] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sessionLog, setSessionLog] = useState<CapturedLogItem[]>([]);

  const loadCounts = useCallback(async () => {
    try {
      const report = await validateDatasetApi('real');
      const map: Record<string, number> = {};
      for (const item of report.classDistribution) {
        map[item.label] = item.count;
      }
      setLabelCounts(map);
      setTotalSamples(report.totalSamples);
    } catch {
      // ignore initial count error
    }
  }, []);

  useEffect(() => {
    void loadCounts();
  }, [loadCounts]);

  const handleCapture = useCallback(async () => {
    if (saving) return;
    if (!authStatus?.authenticated) {
      setError('Unlock Admin access above before recording samples to the dataset.');
      return;
    }
    if (!liveLandmarks) {
      setError('No hand detected. Start the camera and hold your hand in frame before capturing.');
      return;
    }

    setSaving(true);
    setError(null);
    try {
      const features = landmarksToFeatures(liveLandmarks);
      const res = await saveSampleApi(selectedLabel, features);
      setLabelCounts((prev) => ({ ...prev, [selectedLabel]: res.labelCount }));
      setTotalSamples(res.totalSamples);
      setSessionLog((prev) => [
        { timestamp: res.timestamp, label: res.label, totalForLabel: res.labelCount },
        ...prev.slice(0, 14),
      ]);
      setFeedback(`Saved ${res.label} sample (#${res.labelCount} for this class).`);
      onDatasetMutated();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save sample');
    } finally {
      setSaving(false);
    }
  }, [saving, authStatus, liveLandmarks, selectedLabel, onDatasetMutated]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;

      const matched = STAGE1_LABELS.find((item) => item.key === e.key);
      if (matched) {
        e.preventDefault();
        setSelectedLabel(matched.label);
        setFeedback(`Selected label: ${matched.label}`);
        return;
      }

      if (e.code === 'Space') {
        e.preventDefault();
        void handleCapture();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [handleCapture]);

  return (
    <div className="space-y-6">
      <div>
        <h1
          className="text-3xl sm:text-4xl font-medium tracking-[-0.02em] text-[#122620]"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          Collect Hand Samples
        </h1>
      </div>

      <AdminAccessBar
        authStatus={authStatus}
        onAuthChanged={onAuthChanged}
        actionScope="sample capture & CSV export"
      />

      <div className="grid grid-cols-1 lg:grid-cols-[340px_1fr] gap-8 items-start">
        <aside className="glass-surface rounded-sm p-6 space-y-5">
          <div>
            <h2 className="text-sm font-semibold text-[#122620]">Pose Labels</h2>
            <p className="text-xs text-[#122620]/78 mt-1.5 leading-relaxed">
              Press keys 1–9 or 0 to select a Stage 1 hand pose, then press Space to append 63
              normalized coordinates to real_hand_landmarks.csv.
            </p>
          </div>

          <div className="space-y-1.5">
            {STAGE1_LABELS.map((item) => {
              const active = selectedLabel === item.label;
              const count = labelCounts[item.label] ?? 0;
              return (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => setSelectedLabel(item.label)}
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-[2px] border text-xs transition-colors cursor-pointer ${
                    active
                      ? 'bg-[#122620] text-[#EFECE6] border-[#122620]'
                      : 'bg-[#EFECE6]/55 text-[#122620] border-[#122620]/14 hover:border-[#122620]/45'
                  }`}
                >
                  <span className="flex items-center gap-2.5 min-w-0">
                    <span
                      className={`font-mono text-[11px] px-1.5 py-0.5 rounded-[2px] ${
                        active
                          ? 'bg-[#EFECE6]/15 text-[#EFECE6]'
                          : 'bg-[#EFECE6] border border-[#122620]/15 text-[#122620]/78'
                      }`}
                    >
                      {item.key}
                    </span>
                    <span className="font-medium truncate">{item.displayName}</span>
                  </span>
                  <span
                    className={`font-mono tabular-nums text-[11px] ${
                      active ? 'text-[#EFECE6]/85' : 'text-[#122620]/75'
                    }`}
                  >
                    {count.toLocaleString()}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="pt-4 border-t border-[#122620]/12 space-y-2.5">
            <button
              type="button"
              disabled={saving || !liveLandmarks || !authStatus?.authenticated}
              onClick={() => void handleCapture()}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 text-xs font-medium text-[#EFECE6] bg-[#C84322] rounded-[2px] hover:bg-[#AE371A] disabled:bg-[#122620]/20 disabled:text-[#122620]/70 transition-colors whitespace-nowrap cursor-pointer"
            >
              <PlusCircle className="w-4 h-4" />
              {saving ? 'Saving Sample...' : `Capture ${selectedLabel} (Space)`}
            </button>

            {!webcamActive && (
              <button
                type="button"
                onClick={onStartWebcam}
                className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium text-[#122620] border border-[#122620]/28 rounded-[2px] hover:bg-[#122620] hover:text-[#EFECE6] transition-colors whitespace-nowrap cursor-pointer"
              >
                <Camera className="w-4 h-4" />
                Enable Camera to Record
              </button>
            )}

            <button
              type="button"
              disabled={!authStatus?.authenticated}
              onClick={() => {
                setError(null);
                downloadCsvApi('real', 'real_hand_landmarks.csv').catch((err) =>
                  setError(err instanceof Error ? err.message : 'Export failed')
                );
              }}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-xs font-medium text-[#122620]/88 border border-[#122620]/20 rounded-[2px] hover:border-[#122620]/50 disabled:opacity-45 transition-colors whitespace-nowrap cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Export CSV ({totalSamples.toLocaleString()})
            </button>
          </div>
        </aside>

        <div className="space-y-6 min-w-0">
          {(error || webcamError) && (
            <div
              role="alert"
              className="glass-surface border-[#C84322]/40 text-[#B53718] rounded-sm px-4 py-2.5 text-xs font-medium"
            >
              {error || webcamError}
            </div>
          )}
          {feedback && !error && (
            <div
              aria-live="polite"
              className="glass-surface border-[#122620]/25 text-[#122620] rounded-sm px-4 py-2.5 text-xs font-mono"
            >
              {feedback}
            </div>
          )}

          <HandViewport
            mode="webcam"
            videoStream={videoStream}
            landmarks={liveLandmarks}
            mirrored={true}
            showIndices={true}
            overlayTitle={selectedLabel}
            overlaySubtitle={
              liveLandmarks
                ? authStatus?.authenticated
                  ? 'Hand detected — press Space to append sample'
                  : 'Unlock Admin access above to save sample'
                : 'Position one hand clearly in camera frame'
            }
            statusLabel={liveLandmarks ? 'Ready to capture' : 'No hand detected'}
            statusTone={liveLandmarks ? 'nominal' : 'muted'}
            onVideoReady={onVideoReady}
          />

          <section className="glass-surface rounded-sm">
            <div className="flex items-center justify-between px-5 py-3.5 border-b border-[#122620]/12">
              <h3 className="text-xs font-semibold text-[#122620]">Session Capture Log</h3>
              <span className="text-xs font-mono tabular-nums text-[#122620]/75">
                {sessionLog.length} captured this session
              </span>
            </div>
            {sessionLog.length === 0 ? (
              <div className="px-5 py-6 text-xs text-[#122620]/75 leading-relaxed">
                Captured samples appear here and are immediately appended to
                datasets/stage1_static/real_hand_landmarks.csv. Retrain the Random Forest on the
                Train tab after collecting new samples.
              </div>
            ) : (
              <div className="divide-y divide-[#122620]/8 max-h-56 overflow-y-auto">
                {sessionLog.map((entry, idx) => (
                  <div
                    key={`${entry.timestamp}-${idx}`}
                    className="flex items-center justify-between px-5 py-2.5 text-xs font-mono"
                  >
                    <span className="font-semibold text-[#122620]">{entry.label}</span>
                    <span className="text-[#122620]/75 tabular-nums">
                      Class total: {entry.totalForLabel} ·{' '}
                      {new Date(entry.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </section>
        </div>
      </div>
    </div>
  );
}
