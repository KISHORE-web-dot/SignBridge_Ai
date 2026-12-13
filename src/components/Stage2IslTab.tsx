import { useCallback, useEffect, useState, type FormEvent } from 'react';
import { Download, Plus } from 'lucide-react';
import {
  addStage2ManifestApi,
  downloadCsvApi,
  fetchLabelsApi,
  fetchStage2ManifestApi,
} from '../lib/api';
import type { LabelInventoryItem, Stage2ManifestRow } from '../types/signbridge';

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

export function Stage2IslTab({ refreshSignal }: { refreshSignal: number }) {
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

  const stage1Items = labels.filter((l) => l.stage === 'Stage 1');
  const stage2Items = labels.filter((l) => l.stage === 'Stage 2');

  return (
    <div className="space-y-8">
      <div>
        <h1
          className="text-3xl sm:text-4xl font-medium tracking-[-0.02em] text-[#122620]"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          Stage 2 Indian Sign Language
        </h1>
        <p className="text-sm text-[#122620]/74 mt-3 leading-relaxed max-w-3xl">
          Stage 2 candidate labels represent a vocabulary collection plan rather than verified
          one-to-one universal signs. Preserve complete video sequences and validate meaning and
          regional usage with Deaf and ISL-fluent consultants before sequence training.
        </p>
      </div>

      {error && (
        <div className="glass-surface border-[#C84322]/40 text-[#C84322] rounded-sm px-4 py-3 text-xs">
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
                  return (
                    <tr key={item.label} className="hover:bg-[#122620]/4">
                      <td className="py-2 px-4 font-mono font-medium text-[#122620]">
                        {item.label}
                      </td>
                      <td className="py-2 px-4 font-mono tabular-nums text-right text-[#122620]">
                        {vidCount}
                      </td>
                      <td className="py-2 px-4 text-[#122620]/68">{item.dataStatus}</td>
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
                {STAGE2_CANDIDATE_LABELS.map((lbl) => (
                  <option key={lbl} value={lbl}>
                    {lbl}
                  </option>
                ))}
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

          <button
            type="submit"
            disabled={submitting}
            className="w-full inline-flex items-center justify-center gap-1.5 px-4 py-2.5 text-xs font-medium text-[#EFECE6] bg-[#C84322] rounded-[2px] hover:bg-[#AE371A] disabled:opacity-50 transition-colors whitespace-nowrap cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" />
            {submitting ? 'Saving...' : 'Add to Manifest CSV'}
          </button>
        </form>

        <section className="glass-surface rounded-sm overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#122620]/12 flex items-center justify-between gap-4">
            <h3 className="text-sm font-semibold text-[#122620]">
              ISL Video Manifest (isl_video_manifest_template.csv)
            </h3>
            <button
              type="button"
              onClick={() => {
                setError(null);
                downloadCsvApi('manifest', 'isl_video_manifest.csv').catch((err) =>
                  setError(err instanceof Error ? err.message : 'Export failed')
                );
              }}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#122620] border border-[#122620]/22 rounded-[2px] hover:border-[#122620]/50 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Export CSV
            </button>
          </div>

          {loading ? (
            <div className="px-5 py-8 text-xs text-[#122620]/62">Loading manifest...</div>
          ) : manifest.length === 0 ? (
            <div className="px-5 py-8 text-xs text-[#122620]/65 leading-relaxed">
              No Stage 2 video sequences logged yet. Use the form on the left to register verified
              ISL video recordings into datasets/stage2_isl/isl_video_manifest_template.csv.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-[#EFECE6]/70 border-b border-[#122620]/12 text-[#122620]/62">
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
                  {manifest.map((row) => (
                    <tr key={row.video_id} className="hover:bg-[#122620]/4">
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
