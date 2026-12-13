import { useCallback, useEffect, useState } from 'react';
import { Download, Play, RefreshCw } from 'lucide-react';
import { downloadCsvApi, trainModelApi, validateDatasetApi } from '../lib/api';
import type {
  AuthStatus,
  ModelEvaluation,
  OnnxRuntimeStatus,
  TrainRequestConfig,
  ValidationReport,
} from '../types/signbridge';
import { AdminAccessBar } from './AdminAccessBar';

interface ValidateTrainTabProps {
  modelEvaluation: ModelEvaluation | null;
  onModelTrained: (evalResult: ModelEvaluation) => void;
  refreshSignal: number;
  nodeOnnxStatus?: OnnxRuntimeStatus | null;
  browserOnnxStatus?: OnnxRuntimeStatus | null;
  onRefreshOnnxStatus?: () => void;
  authStatus: AuthStatus | null;
  onAuthChanged: () => void;
}

export function ValidateTrainTab({
  modelEvaluation,
  onModelTrained,
  refreshSignal,
  nodeOnnxStatus,
  browserOnnxStatus,
  onRefreshOnnxStatus,
  authStatus,
  onAuthChanged,
}: ValidateTrainTabProps) {
  const [datasetKey, setDatasetKey] = useState<'real' | 'synthetic'>('real');
  const [validation, setValidation] = useState<ValidationReport | null>(null);
  const [validating, setValidating] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);

  const [nEstimators, setNEstimators] = useState(60);
  const [maxDepth, setMaxDepth] = useState(20);
  const [minSamplesSplit, setMinSamplesSplit] = useState(4);
  const [testSize, setTestSize] = useState(0.2);
  const [classWeightBalanced, setClassWeightBalanced] = useState(true);
  const [training, setTraining] = useState(false);
  const [trainError, setTrainError] = useState<string | null>(null);

  const runValidation = useCallback(async (target: 'real' | 'synthetic') => {
    setValidating(true);
    setValidationError(null);
    try {
      const report = await validateDatasetApi(target);
      setValidation(report);
    } catch (err) {
      setValidationError(err instanceof Error ? err.message : 'Validation failed');
    } finally {
      setValidating(false);
    }
  }, []);

  useEffect(() => {
    void runValidation(datasetKey);
  }, [datasetKey, refreshSignal, runValidation]);

  const handleTrain = async () => {
    setTraining(true);
    setTrainError(null);
    try {
      const cfg: TrainRequestConfig = {
        datasetKey,
        nEstimators,
        maxDepth,
        minSamplesSplit,
        testSize,
        classWeightBalanced,
      };
      const result = await trainModelApi(cfg);
      onModelTrained(result);
    } catch (err) {
      setTrainError(err instanceof Error ? err.message : 'Training failed');
    } finally {
      setTraining(false);
    }
  };

  const maxClassCount = Math.max(
    1,
    ...(validation?.classDistribution.map((c) => c.count) ?? [1])
  );

  const cmMax = Math.max(1, ...(modelEvaluation?.confusionMatrix.flat() ?? [1]));

  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <h1
          className="text-3xl sm:text-4xl font-medium tracking-[-0.02em] text-[#122620]"
          style={{ fontFamily: 'var(--font-display)' }}
        >
          Validate &amp; Train
        </h1>
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 p-1 glass-surface rounded-[2px]">
            <button
              type="button"
              onClick={() => setDatasetKey('real')}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                datasetKey === 'real'
                  ? 'bg-[#122620] text-[#EFECE6]'
                  : 'text-[#122620]/70 hover:text-[#122620]'
              }`}
            >
              Real Landmarks CSV
            </button>
            <button
              type="button"
              onClick={() => setDatasetKey('synthetic')}
              className={`px-3.5 py-1.5 text-xs font-medium rounded-[2px] transition-colors whitespace-nowrap cursor-pointer ${
                datasetKey === 'synthetic'
                  ? 'bg-[#122620] text-[#EFECE6]'
                  : 'text-[#122620]/70 hover:text-[#122620]'
              }`}
            >
              Synthetic Starter CSV
            </button>
          </div>
          <button
            type="button"
            disabled={validating}
            onClick={() => void runValidation(datasetKey)}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#122620] glass-surface rounded-[2px] hover:border-[#122620]/45 disabled:opacity-50 whitespace-nowrap cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${validating ? 'animate-spin' : ''}`} />
            Re-validate
          </button>
          <button
            type="button"
            disabled={!authStatus?.authenticated}
            onClick={() => {
              const filename =
                datasetKey === 'real'
                  ? 'real_hand_landmarks.csv'
                  : 'synthetic_hand_landmarks.csv';
              setValidationError(null);
              downloadCsvApi(datasetKey, filename).catch((err) =>
                setValidationError(err instanceof Error ? err.message : 'Export failed')
              );
            }}
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-[#122620] glass-surface rounded-[2px] hover:border-[#122620]/45 disabled:opacity-45 whitespace-nowrap cursor-pointer"
          >
            <Download className="w-3.5 h-3.5" />
            Download CSV
          </button>
        </div>
      </div>

      <AdminAccessBar
        authStatus={authStatus}
        onAuthChanged={onAuthChanged}
        actionScope="model retraining & CSV export"
      />

      {validationError && (
        <div
          role="alert"
          className="glass-surface border-[#C84322]/40 text-[#B53718] rounded-sm px-4 py-3 text-xs font-medium"
        >
          {validationError}
        </div>
      )}

      {validation && (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-4">
          <div className="glass-surface rounded-sm p-4">
            <div className="text-xs text-[#122620]/75">Validation Status</div>
            <div
              className={`text-xl font-semibold font-mono mt-1 ${
                validation.passed ? 'text-[#122620]' : 'text-[#C84322]'
              }`}
            >
              {validation.passed ? 'PASSED' : 'FAILED'}
            </div>
            <div className="text-[11px] text-[#122620]/75 mt-1">
              {validation.missingColumns.length === 0
                ? 'All 63 features present'
                : `${validation.missingColumns.length} missing columns`}
            </div>
          </div>

          <div className="glass-surface rounded-sm p-4">
            <div className="text-xs text-[#122620]/75">Total Samples</div>
            <div className="text-2xl font-semibold font-mono tabular-nums text-[#122620] mt-1">
              {validation.totalSamples.toLocaleString()}
            </div>
            <div className="text-[11px] text-[#122620]/75 mt-1">
              {validation.totalColumns} columns · {validation.classDistribution.length} classes
            </div>
          </div>

          <div className="glass-surface rounded-sm p-4">
            <div className="text-xs text-[#122620]/75">Missing / Invalid</div>
            <div className="text-2xl font-semibold font-mono tabular-nums text-[#122620] mt-1">
              {validation.missingValues + validation.nonNumericValues + validation.infiniteValues}
            </div>
            <div className="text-[11px] text-[#122620]/75 mt-1">
              NaN: {validation.nonNumericValues} · Inf: {validation.infiniteValues}
            </div>
          </div>

          <div className="glass-surface rounded-sm p-4">
            <div className="text-xs text-[#122620]/75">Outside [0, 1]</div>
            <div className="text-2xl font-semibold font-mono tabular-nums text-[#122620] mt-1">
              {validation.outsideUnitRange.toLocaleString()}
            </div>
            <div className="text-[11px] text-[#122620]/75 mt-1">Includes signed Z depth</div>
          </div>

          <div className="glass-surface rounded-sm p-4">
            <div className="text-xs text-[#122620]/75">Exact Duplicates</div>
            <div className="text-2xl font-semibold font-mono tabular-nums text-[#122620] mt-1">
              {validation.duplicateRows.toLocaleString()}
            </div>
            <div className="text-[11px] text-[#122620]/75 mt-1">Row-level equality check</div>
          </div>
        </div>
      )}

      {validation && validation.warnings.length > 0 && (
        <div className="glass-surface rounded-sm px-4 py-3 space-y-1">
          {validation.warnings.map((w, idx) => (
            <p key={idx} className="text-xs text-[#122620]/80">
              {w}
            </p>
          ))}
        </div>
      )}

      {(nodeOnnxStatus || browserOnnxStatus) && (
        <section className="glass-surface rounded-sm p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <h2 className="text-sm font-semibold text-[#122620]">
                Trained ONNX Neural Models (Kaggle Exports)
              </h2>
              <p className="text-xs text-[#122620]/65 mt-0.5">
                Runtime verification across <span className="font-mono">public/models/</span> for
                Node Express API (<span className="font-mono">onnxruntime-node</span>) and
                in-browser WASM (<span className="font-mono">onnxruntime-web</span>).
              </p>
            </div>
            {onRefreshOnnxStatus && (
              <button
                type="button"
                onClick={onRefreshOnnxStatus}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#122620] border border-[#122620]/20 rounded-[2px] hover:border-[#122620]/50 cursor-pointer"
              >
                <RefreshCw className="w-3 h-3" />
                Recheck ONNX
              </button>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-xs">
            <div className="border border-[#122620]/14 rounded-[2px] p-4 bg-[#EFECE6]/55 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-mono font-semibold text-[#122620]">
                  stage1_hand_pose_mlp.onnx
                </span>
                <span className="font-mono tabular-nums text-[#122620]">
                  {(
                    ((nodeOnnxStatus?.stage1.testAccuracy ??
                      browserOnnxStatus?.stage1.testAccuracy ??
                      0.9977) * 100)
                  ).toFixed(2)}
                  % Test Acc
                </span>
              </div>
              <div className="flex flex-wrap gap-x-4 gap-y-1 text-[#122620]/70">
                <span>
                  Classes: <strong className="text-[#122620]">10 static poses</strong>
                </span>
                <span>
                  Node API:{' '}
                  <strong
                    className={
                      nodeOnnxStatus?.stage1.ready ? 'text-[#122620]' : 'text-[#C84322]'
                    }
                  >
                    {nodeOnnxStatus?.stage1.ready ? 'Ready' : 'Weights missing'}
                  </strong>
                </span>
                <span>
                  Browser WASM:{' '}
                  <strong
                    className={
                      browserOnnxStatus?.stage1.ready ? 'text-[#122620]' : 'text-[#C84322]'
                    }
                  >
                    {browserOnnxStatus?.stage1.ready ? 'Ready' : 'Weights missing'}
                  </strong>
                </span>
              </div>
              {(nodeOnnxStatus?.stage1.error || browserOnnxStatus?.stage1.error) && (
                <p className="text-[11px] text-[#C84322] leading-relaxed">
                  {nodeOnnxStatus?.stage1.error || browserOnnxStatus?.stage1.error}
                </p>
              )}
            </div>

            <div className="border border-[#122620]/14 rounded-[2px] p-4 bg-[#EFECE6]/55 space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-mono font-semibold text-[#122620]">
                  stage2_isl_bigru.onnx
                </span>
                <span className="font-mono tabular-nums text-[#122620]">
                  {(
                    ((nodeOnnxStatus?.stage2.testTop1Accuracy ??
                      browserOnnxStatus?.stage2.testTop1Accuracy ??
                      0.888) * 100)
                  ).toFixed(1)}
                  % Top-1 ·{' '}
                  {(
                    ((nodeOnnxStatus?.stage2.testTop5Accuracy ??
                      browserOnnxStatus?.stage2.testTop5Accuracy ??
                      0.9643) * 100)
                  ).toFixed(1)}
                  % Top-5
                </span>
              </div>
              <div className="flex flex-wrap gap-x-4 gap-y-1 text-[#122620]/70">
                <span>
                  Classes: <strong className="text-[#122620]">262 ISL signs</strong>
                </span>
                <span>
                  Node API:{' '}
                  <strong
                    className={
                      nodeOnnxStatus?.stage2.ready ? 'text-[#122620]' : 'text-[#C84322]'
                    }
                  >
                    {nodeOnnxStatus?.stage2.ready ? 'Ready' : 'Weights missing'}
                  </strong>
                </span>
                <span>
                  Browser WASM:{' '}
                  <strong
                    className={
                      browserOnnxStatus?.stage2.ready ? 'text-[#122620]' : 'text-[#C84322]'
                    }
                  >
                    {browserOnnxStatus?.stage2.ready ? 'Ready' : 'Weights missing'}
                  </strong>
                </span>
              </div>
              {(nodeOnnxStatus?.stage2.error || browserOnnxStatus?.stage2.error) && (
                <p className="text-[11px] text-[#C84322] leading-relaxed">
                  {nodeOnnxStatus?.stage2.error || browserOnnxStatus?.stage2.error}
                </p>
              )}
            </div>
          </div>
        </section>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 items-start">
        <section className="glass-surface rounded-sm p-6">
          <div className="flex items-center justify-between mb-5">
            <h2 className="text-sm font-semibold text-[#122620]">Class Distribution</h2>
            <span className="text-xs font-mono text-[#122620]/58">
              {validation?.classDistribution.length ?? 0} labels
            </span>
          </div>
          <div className="space-y-3.5">
            {(validation?.classDistribution ?? []).map((row) => (
              <div key={row.label}>
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-mono font-medium text-[#122620]">{row.label}</span>
                  <span className="font-mono tabular-nums text-[#122620]/70">
                    {row.count.toLocaleString()} ({row.percentage.toFixed(1)}%)
                  </span>
                </div>
                <div className="h-2 bg-[#122620]/10 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-[#122620] rounded-full"
                    style={{ width: `${(row.count / maxClassCount) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="glass-surface rounded-sm p-6 space-y-5">
          <div>
            <h2 className="text-sm font-semibold text-[#122620]">Random Forest Classifier</h2>
            <p className="text-xs text-[#122620]/78 mt-1.5 leading-relaxed">
              Trains on wrist-centered, palm-scaled 3D landmarks with burst-grouped temporal
              hold-out splitting on webcam sequences to prevent frame leakage.
            </p>
          </div>

          <div className="grid grid-cols-2 gap-4">
            <div>
              <label
                htmlFor="n-estimators"
                className="flex justify-between text-xs text-[#122620]/75 mb-1.5"
              >
                <span>Estimators (trees)</span>
                <span className="font-mono tabular-nums font-medium text-[#122620]">
                  {nEstimators}
                </span>
              </label>
              <input
                id="n-estimators"
                type="range"
                min={15}
                max={150}
                step={5}
                value={nEstimators}
                onChange={(e) => setNEstimators(Number(e.target.value))}
                className="w-full accent-[#122620]"
              />
            </div>

            <div>
              <label
                htmlFor="max-depth"
                className="flex justify-between text-xs text-[#122620]/75 mb-1.5"
              >
                <span>Max tree depth</span>
                <span className="font-mono tabular-nums font-medium text-[#122620]">
                  {maxDepth}
                </span>
              </label>
              <input
                id="max-depth"
                type="range"
                min={6}
                max={28}
                step={2}
                value={maxDepth}
                onChange={(e) => setMaxDepth(Number(e.target.value))}
                className="w-full accent-[#122620]"
              />
            </div>

            <div>
              <label
                htmlFor="min-split"
                className="flex justify-between text-xs text-[#122620]/75 mb-1.5"
              >
                <span>Min samples split</span>
                <span className="font-mono tabular-nums font-medium text-[#122620]">
                  {minSamplesSplit}
                </span>
              </label>
              <input
                id="min-split"
                type="range"
                min={2}
                max={16}
                step={1}
                value={minSamplesSplit}
                onChange={(e) => setMinSamplesSplit(Number(e.target.value))}
                className="w-full accent-[#122620]"
              />
            </div>

            <div>
              <label
                htmlFor="test-size"
                className="flex justify-between text-xs text-[#122620]/75 mb-1.5"
              >
                <span>Test split ratio</span>
                <span className="font-mono tabular-nums font-medium text-[#122620]">
                  {(testSize * 100).toFixed(0)}%
                </span>
              </label>
              <input
                id="test-size"
                type="range"
                min={0.1}
                max={0.4}
                step={0.05}
                value={testSize}
                onChange={(e) => setTestSize(Number(e.target.value))}
                className="w-full accent-[#122620]"
              />
            </div>
          </div>

          <label className="flex items-center justify-between text-xs text-[#122620]/80 pt-1 cursor-pointer">
            <span>Balanced class weights (compensates for unequal sample counts)</span>
            <input
              type="checkbox"
              checked={classWeightBalanced}
              onChange={(e) => setClassWeightBalanced(e.target.checked)}
              className="accent-[#122620]"
            />
          </label>

          {trainError && (
            <div className="border border-[#C84322]/40 text-[#C84322] rounded-[2px] px-3 py-2 text-xs">
              {trainError}
            </div>
          )}

          <button
            type="button"
            disabled={training || !authStatus?.authenticated}
            onClick={() => void handleTrain()}
            className="w-full inline-flex items-center justify-center gap-2 px-4 py-3 text-xs font-medium text-[#EFECE6] bg-[#C84322] rounded-[2px] hover:bg-[#AE371A] disabled:opacity-45 transition-colors whitespace-nowrap cursor-pointer"
          >
            <Play className="w-3.5 h-3.5" />
            {training
              ? `Training ${nEstimators} Trees on ${datasetKey} dataset...`
              : `Train Random Forest on ${datasetKey === 'real' ? 'Real' : 'Synthetic'} Dataset`}
          </button>

          {modelEvaluation && (
            <div className="pt-4 border-t border-[#122620]/12 space-y-3 text-xs">
              <div className="grid grid-cols-3 gap-3">
                <div>
                  <div className="text-[#122620]/75">Test Accuracy</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-[#122620] mt-0.5">
                    {(modelEvaluation.accuracy * 100).toFixed(2)}%
                  </div>
                </div>
                <div>
                  <div className="text-[#122620]/75">Macro / Weighted F1</div>
                  <div className="text-lg font-mono font-semibold tabular-nums text-[#122620] mt-0.5">
                    {(modelEvaluation.macroAvg.f1Score * 100).toFixed(1)}% /{' '}
                    {(modelEvaluation.weightedAvg.f1Score * 100).toFixed(1)}%
                  </div>
                </div>
                <div>
                  <div className="text-[#122620]/75">Train / Test</div>
                  <div className="text-sm font-mono tabular-nums text-[#122620] mt-1.5">
                    {modelEvaluation.trainSamples} / {modelEvaluation.testSamples}
                  </div>
                </div>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[#122620]/78 pt-1 border-t border-[#122620]/8">
                <span>
                  Split: {modelEvaluation.splitStrategy ?? 'stratified'}
                  {modelEvaluation.burstCount ? ` (${modelEvaluation.burstCount} bursts)` : ''}
                </span>
                <span>
                  {modelEvaluation.normalized ? 'Wrist/palm normalized' : 'Raw coords'}
                  {typeof modelEvaluation.chronologicalAccuracy === 'number'
                    ? ` · Chronological ${(modelEvaluation.chronologicalAccuracy * 100).toFixed(1)}%`
                    : ''}
                </span>
              </div>
            </div>
          )}
        </section>
      </div>

      {modelEvaluation && (
        <div className="grid grid-cols-1 xl:grid-cols-[440px_1fr] gap-6 items-start">
          <section className="glass-surface rounded-sm overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[#122620]/12 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#122620]">Classification Report</h3>
              <span className="text-xs font-mono text-[#122620]/58">
                {modelEvaluation.trainingDurationMs} ms · {modelEvaluation.datasetKey}
              </span>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-[#EFECE6]/70 border-b border-[#122620]/12 text-[#122620]/62">
                  <tr>
                    <th className="py-2.5 px-4 font-medium">Class</th>
                    <th className="py-2.5 px-3 font-medium text-right">Precision</th>
                    <th className="py-2.5 px-3 font-medium text-right">Recall</th>
                    <th className="py-2.5 px-3 font-medium text-right">F1</th>
                    <th className="py-2.5 px-4 font-medium text-right">Support</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#122620]/8 font-mono tabular-nums">
                  {modelEvaluation.classificationReport.map((row) => (
                    <tr key={row.label} className="hover:bg-[#122620]/4">
                      <td className="py-2 px-4 font-medium text-[#122620]">{row.label}</td>
                      <td className="py-2 px-3 text-right text-[#122620]/78">
                        {(row.precision * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-3 text-right text-[#122620]/78">
                        {(row.recall * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-3 text-right font-semibold text-[#122620]">
                        {(row.f1Score * 100).toFixed(1)}%
                      </td>
                      <td className="py-2 px-4 text-right text-[#122620]/58">{row.support}</td>
                    </tr>
                  ))}
                  <tr className="bg-[#EFECE6]/70 font-semibold border-t border-[#122620]/14">
                    <td className="py-2.5 px-4 font-sans text-[#122620]">Weighted Avg</td>
                    <td className="py-2.5 px-3 text-right text-[#122620]">
                      {(modelEvaluation.weightedAvg.precision * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right text-[#122620]">
                      {(modelEvaluation.weightedAvg.recall * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-3 text-right text-[#C84322]">
                      {(modelEvaluation.weightedAvg.f1Score * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-4 text-right text-[#122620]/80">
                      {modelEvaluation.testSamples}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>

          <section className="glass-surface rounded-sm overflow-hidden">
            <div className="px-5 py-3.5 border-b border-[#122620]/12 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-[#122620]">Confusion Matrix</h3>
              <span className="text-xs text-[#122620]/58">Rows: Actual · Columns: Predicted</span>
            </div>
            <div className="p-4 overflow-x-auto">
              <table className="w-full border-collapse text-[11px] font-mono tabular-nums">
                <thead>
                  <tr>
                    <th className="p-1.5 text-left text-[#122620]/50 font-normal">
                      Actual \ Pred
                    </th>
                    {modelEvaluation.classes.map((cls) => (
                      <th
                        key={cls}
                        className="p-1.5 text-center font-medium text-[#122620]/72 max-w-[64px] truncate"
                        title={cls}
                      >
                        {cls.replace('_', ' ').slice(0, 6)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {modelEvaluation.confusionMatrix.map((row, rIdx) => (
                    <tr key={modelEvaluation.classes[rIdx]}>
                      <td className="p-1.5 pr-3 text-[#122620] font-medium whitespace-nowrap">
                        {modelEvaluation.classes[rIdx]}
                      </td>
                      {row.map((val, cIdx) => {
                        const isDiag = rIdx === cIdx;
                        const intensity = val / cmMax;
                        let cellClass = 'bg-[#122620]/4 text-[#122620]/30';
                        if (val > 0 && isDiag) {
                          cellClass =
                            intensity > 0.45
                              ? 'bg-[#122620] text-[#EFECE6] font-semibold'
                              : 'bg-[#122620]/25 text-[#122620] font-semibold';
                        } else if (val > 0 && !isDiag) {
                          cellClass = 'bg-[#C84322]/18 text-[#C84322] font-semibold';
                        }
                        return (
                          <td
                            key={cIdx}
                            className={`p-1.5 text-center border border-[#EFECE6] ${cellClass}`}
                            title={`Actual: ${modelEvaluation.classes[rIdx]} | Predicted: ${modelEvaluation.classes[cIdx]} | Count: ${val}`}
                          >
                            {val}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {validation && validation.featureSummary.length > 0 && (
        <section className="glass-surface rounded-sm overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#122620]/12 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-[#122620]">
              Feature Distribution Statistics ({validation.featureSummary.length} features)
            </h3>
            <span className="text-xs font-mono text-[#122620]/58">
              Min · Max · Mean · Std Dev
            </span>
          </div>
          <div className="overflow-x-auto max-h-64 overflow-y-auto">
            <table className="w-full text-left border-collapse text-xs font-mono tabular-nums">
              <thead className="sticky top-0 bg-[#EFECE6] border-b border-[#122620]/12 text-[#122620]/62">
                <tr>
                  <th className="py-2.5 px-4 font-sans font-medium">Feature</th>
                  <th className="py-2.5 px-4 font-sans font-medium text-right">Min</th>
                  <th className="py-2.5 px-4 font-sans font-medium text-right">Max</th>
                  <th className="py-2.5 px-4 font-sans font-medium text-right">Mean</th>
                  <th className="py-2.5 px-4 font-sans font-medium text-right">Std Dev</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#122620]/8">
                {validation.featureSummary.map((stat) => (
                  <tr key={stat.feature} className="hover:bg-[#122620]/4">
                    <td className="py-1.5 px-4 font-medium text-[#122620]">{stat.feature}</td>
                    <td className="py-1.5 px-4 text-right text-[#122620]/75">
                      {stat.min.toFixed(4)}
                    </td>
                    <td className="py-1.5 px-4 text-right text-[#122620]/75">
                      {stat.max.toFixed(4)}
                    </td>
                    <td className="py-1.5 px-4 text-right text-[#122620]">
                      {stat.mean.toFixed(4)}
                    </td>
                    <td className="py-1.5 px-4 text-right text-[#122620]/65">
                      {stat.std.toFixed(4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
