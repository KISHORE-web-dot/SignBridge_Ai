import fs from 'node:fs/promises';
import path from 'node:path';
import {
  readCsvFile,
  REAL_FEATURE_COLUMNS,
  SYNTHETIC_FEATURE_COLUMNS,
} from './csvUtils.ts';
import type { FeatureStat, SampleRecord, ValidationReport } from '../../src/types/signbridge.ts';

export interface LoadedDataset {
  datasetKey: 'real' | 'synthetic';
  fileName: string;
  filePath: string;
  headers: string[];
  featureColumns: string[];
  samples: SampleRecord[];
  rawRows: string[][];
}

interface DatasetCacheEntry {
  mtimeMs: number;
  size: number;
  loaded: LoadedDataset;
  validation?: ValidationReport;
}

const datasetCache = new Map<string, DatasetCacheEntry>();

export function getDatasetMeta(rootDir: string, datasetKey: 'real' | 'synthetic') {
  if (datasetKey === 'synthetic') {
    return {
      datasetKey,
      fileName: 'synthetic_hand_landmarks.csv',
      filePath: path.join(rootDir, 'datasets', 'stage1_static', 'synthetic_hand_landmarks.csv'),
      featureColumns: SYNTHETIC_FEATURE_COLUMNS,
    };
  }
  return {
    datasetKey: 'real' as const,
    fileName: 'real_hand_landmarks.csv',
    filePath: path.join(rootDir, 'datasets', 'stage1_static', 'real_hand_landmarks.csv'),
    featureColumns: REAL_FEATURE_COLUMNS,
  };
}

export async function loadDataset(
  rootDir: string,
  datasetKey: 'real' | 'synthetic'
): Promise<LoadedDataset> {
  const meta = getDatasetMeta(rootDir, datasetKey);
  const st = await fs.stat(meta.filePath);
  const cached = datasetCache.get(meta.filePath);
  if (cached && cached.mtimeMs === st.mtimeMs && cached.size === st.size) {
    return cached.loaded;
  }

  const { headers, rows } = await readCsvFile(meta.filePath);

  const headerIndex = new Map<string, number>();
  headers.forEach((h, idx) => headerIndex.set(h, idx));

  const labelIdx = headerIndex.get('label') ?? -1;
  const tsIdx = headerIndex.get('timestamp') ?? headerIndex.get('sample_id') ?? -1;
  const featureIndices = meta.featureColumns.map((col) => headerIndex.get(col) ?? -1);

  const samples: SampleRecord[] = [];
  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const label = labelIdx >= 0 ? (row[labelIdx] ?? '').trim() : '';
    const timestamp = tsIdx >= 0 ? (row[tsIdx] ?? '').trim() : String(i + 1);
    const features = featureIndices.map((idx) => {
      if (idx < 0 || idx >= row.length) return Number.NaN;
      const val = row[idx].trim();
      if (val === '') return Number.NaN;
      return Number(val);
    });
    samples.push({ id: i + 1, timestamp, label, features });
  }

  const loaded: LoadedDataset = {
    datasetKey: meta.datasetKey,
    fileName: meta.fileName,
    filePath: meta.filePath,
    headers,
    featureColumns: meta.featureColumns,
    samples,
    rawRows: rows,
  };

  datasetCache.set(meta.filePath, { mtimeMs: st.mtimeMs, size: st.size, loaded });
  return loaded;
}

export async function validateDataset(
  rootDir: string,
  datasetKey: 'real' | 'synthetic'
): Promise<ValidationReport> {
  const meta = getDatasetMeta(rootDir, datasetKey);
  const st = await fs.stat(meta.filePath);
  const cachedBefore = datasetCache.get(meta.filePath);
  if (
    cachedBefore &&
    cachedBefore.mtimeMs === st.mtimeMs &&
    cachedBefore.size === st.size &&
    cachedBefore.validation
  ) {
    return cachedBefore.validation;
  }

  const loaded = await loadDataset(rootDir, datasetKey);
  const { headers, featureColumns, rawRows, samples, fileName } = loaded;

  const headerSet = new Set(headers);
  const missingColumns = featureColumns.filter((col) => !headerSet.has(col));
  const labelPresent = headerSet.has('label');

  // 1. Missing values across entire table
  let missingValues = 0;
  for (const row of rawRows) {
    for (let c = 0; c < headers.length; c++) {
      const cell = row[c];
      if (cell === undefined || cell.trim() === '') {
        missingValues++;
      }
    }
  }

  // 2. Class distribution
  const classCounts = new Map<string, number>();
  let allLabelsPresent = labelPresent;
  for (const s of samples) {
    if (!s.label) {
      allLabelsPresent = false;
    } else {
      classCounts.set(s.label, (classCounts.get(s.label) ?? 0) + 1);
    }
  }

  const totalSamples = samples.length;
  const classDistribution = Array.from(classCounts.entries())
    .map(([label, count]) => ({
      label,
      count,
      percentage: totalSamples > 0 ? (count / totalSamples) * 100 : 0,
    }))
    .sort((a, b) => b.count - a.count);

  // 3. Numerical validation & feature summary stats
  let nonNumericValues = 0;
  let infiniteValues = 0;
  let outsideUnitRange = 0;
  const featureSummary: FeatureStat[] = [];

  if (missingColumns.length === 0) {
    const numFeatures = featureColumns.length;
    const mins = new Float64Array(numFeatures).fill(Infinity);
    const maxs = new Float64Array(numFeatures).fill(-Infinity);
    const sums = new Float64Array(numFeatures);
    const counts = new Int32Array(numFeatures);

    for (const s of samples) {
      for (let f = 0; f < numFeatures; f++) {
        const v = s.features[f];
        if (Number.isNaN(v)) {
          nonNumericValues++;
        } else if (!Number.isFinite(v)) {
          infiniteValues++;
        } else {
          if (v < 0 || v > 1) outsideUnitRange++;
          if (v < mins[f]) mins[f] = v;
          if (v > maxs[f]) maxs[f] = v;
          sums[f] += v;
          counts[f]++;
        }
      }
    }

    const means = new Float64Array(numFeatures);
    for (let f = 0; f < numFeatures; f++) {
      means[f] = counts[f] > 0 ? sums[f] / counts[f] : 0;
    }

    const sqDiffs = new Float64Array(numFeatures);
    for (const s of samples) {
      for (let f = 0; f < numFeatures; f++) {
        const v = s.features[f];
        if (Number.isFinite(v)) {
          const d = v - means[f];
          sqDiffs[f] += d * d;
        }
      }
    }

    for (let f = 0; f < numFeatures; f++) {
      const n = counts[f];
      const variance = n > 1 ? sqDiffs[f] / (n - 1) : 0;
      featureSummary.push({
        feature: featureColumns[f],
        min: n > 0 ? mins[f] : 0,
        max: n > 0 ? maxs[f] : 0,
        mean: means[f],
        std: Math.sqrt(variance),
      });
    }
  }

  // 4. Exact duplicate rows
  const seen = new Set<string>();
  let duplicateRows = 0;
  for (const row of rawRows) {
    const sig = row.join('\u0001');
    if (seen.has(sig)) {
      duplicateRows++;
    } else {
      seen.add(sig);
    }
  }

  // 5. Warnings & Final status (matches ml/evaluation/validate_dataset.py)
  const warnings: string[] = [];
  if (outsideUnitRange > 0) {
    warnings.push(
      `${outsideUnitRange.toLocaleString()} coordinate values fall outside [0, 1]. Negative Z depth or edge landmarks are normal in MediaPipe.`
    );
  }
  if (duplicateRows > 0) {
    warnings.push(`${duplicateRows} exact duplicate rows detected in dataset.`);
  }
  if (datasetKey === 'synthetic') {
    warnings.push(
      'Synthetic placeholder dataset is for pipeline verification only; train on real webcam landmarks for live recognition.'
    );
  }

  const passed =
    missingColumns.length === 0 &&
    allLabelsPresent &&
    nonNumericValues === 0 &&
    infiniteValues === 0 &&
    totalSamples > 0;

  const report: ValidationReport = {
    datasetKey,
    fileName,
    totalSamples,
    totalColumns: headers.length,
    expectedFeatureCount: featureColumns.length,
    missingColumns,
    missingValues,
    nonNumericValues,
    infiniteValues,
    outsideUnitRange,
    duplicateRows,
    classDistribution,
    featureSummary,
    passed,
    warnings,
    validatedAt: new Date().toISOString(),
  };

  const cacheEntry = datasetCache.get(meta.filePath);
  if (cacheEntry && cacheEntry.mtimeMs === st.mtimeMs && cacheEntry.size === st.size) {
    cacheEntry.validation = report;
  }

  return report;
}
