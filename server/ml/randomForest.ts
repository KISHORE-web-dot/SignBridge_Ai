import type {
  ClassMetrics,
  ModelEvaluation,
  PredictionResult,
  SampleRecord,
  TrainRequestConfig,
} from '../../src/types/signbridge.ts';

interface TreeNode {
  leaf: boolean;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  probabilities?: number[];
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export class RandomForestModel {
  public readonly modelId: string;
  public readonly classes: string[];
  public readonly evaluation: ModelEvaluation;
  private readonly trees: TreeNode[];
  private readonly numFeatures: number;

  constructor(
    modelId: string,
    classes: string[],
    trees: TreeNode[],
    numFeatures: number,
    evaluation: ModelEvaluation
  ) {
    this.modelId = modelId;
    this.classes = classes;
    this.trees = trees;
    this.numFeatures = numFeatures;
    this.evaluation = evaluation;
  }

  public predictProba(features: number[]): PredictionResult {
    const start = performance.now();
    if (features.length !== this.numFeatures) {
      throw new Error(`Expected ${this.numFeatures} features, received ${features.length}`);
    }

    const numClasses = this.classes.length;
    const avgProbs = new Float64Array(numClasses);

    for (let t = 0; t < this.trees.length; t++) {
      let node = this.trees[t];
      while (!node.leaf) {
        const val = features[node.featureIndex!];
        node = val <= node.threshold! ? node.left! : node.right!;
      }
      const leafProbs = node.probabilities!;
      for (let c = 0; c < numClasses; c++) {
        avgProbs[c] += leafProbs[c];
      }
    }

    const invTrees = 1 / this.trees.length;
    let bestIdx = 0;
    let bestProb = -1;
    const probabilities: Array<{ label: string; probability: number }> = [];

    for (let c = 0; c < numClasses; c++) {
      const p = avgProbs[c] * invTrees;
      probabilities.push({ label: this.classes[c], probability: p });
      if (p > bestProb) {
        bestProb = p;
        bestIdx = c;
      }
    }

    probabilities.sort((a, b) => b.probability - a.probability);
    const inferenceMs = Math.max(0.05, performance.now() - start);

    return {
      predictedLabel: this.classes[bestIdx],
      confidence: bestProb,
      probabilities,
      modelId: this.modelId,
      inferenceMs,
    };
  }
}

export function trainRandomForest(
  samples: SampleRecord[],
  config: TrainRequestConfig
): RandomForestModel {
  const startTime = performance.now();
  const validSamples = samples.filter(
    (s) => s.label && s.features.length === 63 && s.features.every((v) => Number.isFinite(v))
  );

  if (validSamples.length < 20) {
    throw new Error('At least 20 valid samples are required to train the model.');
  }

  const classes = Array.from(new Set(validSamples.map((s) => s.label))).sort();
  const numClasses = classes.length;
  const numFeatures = 63;
  const classToIndex = new Map<string, number>();
  classes.forEach((cls, i) => classToIndex.set(cls, i));

  // Stratified train/test split (matching random_state=42, stratify=y)
  const rng = mulberry32(42);
  const byClass: number[][] = Array.from({ length: numClasses }, () => []);
  validSamples.forEach((s, idx) => {
    byClass[classToIndex.get(s.label)!].push(idx);
  });

  const trainIndices: number[] = [];
  const testIndices: number[] = [];

  for (let c = 0; c < numClasses; c++) {
    const arr = byClass[c];
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    const nTest = Math.max(1, Math.round(arr.length * config.testSize));
    for (let i = 0; i < arr.length; i++) {
      if (i < nTest && arr.length > 1) {
        testIndices.push(arr[i]);
      } else {
        trainIndices.push(arr[i]);
      }
    }
  }

  // Pack training data into flat Float64Array for cache-friendly speed
  const nTrain = trainIndices.length;
  const XTrain = new Float64Array(nTrain * numFeatures);
  const yTrain = new Int32Array(nTrain);
  const trainClassCounts = new Int32Array(numClasses);

  for (let i = 0; i < nTrain; i++) {
    const s = validSamples[trainIndices[i]];
    const clsIdx = classToIndex.get(s.label)!;
    yTrain[i] = clsIdx;
    trainClassCounts[clsIdx]++;
    const offset = i * numFeatures;
    for (let f = 0; f < numFeatures; f++) {
      XTrain[offset + f] = s.features[f];
    }
  }

  // Balanced class weights (matching scikit-learn class_weight="balanced")
  const classWeights = new Float64Array(numClasses);
  for (let c = 0; c < numClasses; c++) {
    if (config.classWeightBalanced && trainClassCounts[c] > 0) {
      classWeights[c] = nTrain / (numClasses * trainClassCounts[c]);
    } else {
      classWeights[c] = 1.0;
    }
  }

  const mtry = Math.max(1, Math.floor(Math.sqrt(numFeatures)));
  const numBins = 20;
  const featurePool = Array.from({ length: numFeatures }, (_, i) => i);

  // Reusable scratch buffers for histogram split evaluation
  const binWeights = new Float64Array(numBins * numClasses);
  const leftCounts = new Float64Array(numClasses);

  function buildLeaf(indices: Int32Array): TreeNode {
    const counts = new Float64Array(numClasses);
    let totalW = 0;
    for (let i = 0; i < indices.length; i++) {
      const c = yTrain[indices[i]];
      const w = classWeights[c];
      counts[c] += w;
      totalW += w;
    }
    const probabilities = new Array<number>(numClasses);
    for (let c = 0; c < numClasses; c++) {
      probabilities[c] = totalW > 0 ? counts[c] / totalW : 1 / numClasses;
    }
    return { leaf: true, probabilities };
  }

  function buildTree(indices: Int32Array, depth: number): TreeNode {
    const n = indices.length;
    if (n < config.minSamplesSplit || depth >= config.maxDepth) {
      return buildLeaf(indices);
    }

    // Compute parent weighted class totals and purity check
    const totalCounts = new Float64Array(numClasses);
    let totalWeight = 0;
    let nonZeroClasses = 0;

    for (let i = 0; i < n; i++) {
      const c = yTrain[indices[i]];
      if (totalCounts[c] === 0) nonZeroClasses++;
      const w = classWeights[c];
      totalCounts[c] += w;
      totalWeight += w;
    }

    if (nonZeroClasses <= 1) {
      return buildLeaf(indices);
    }

    let parentSumSq = 0;
    for (let c = 0; c < numClasses; c++) {
      parentSumSq += totalCounts[c] * totalCounts[c];
    }
    const parentGini = 1 - parentSumSq / (totalWeight * totalWeight);

    // Partial Fisher-Yates to sample mtry random features
    for (let i = 0; i < mtry; i++) {
      const j = i + Math.floor(rng() * (numFeatures - i));
      const tmp = featurePool[i];
      featurePool[i] = featurePool[j];
      featurePool[j] = tmp;
    }

    let bestGain = 0;
    let bestFeature = -1;
    let bestThreshold = 0;

    for (let fi = 0; fi < mtry; fi++) {
      const f = featurePool[fi];
      let minVal = Infinity;
      let maxVal = -Infinity;

      for (let i = 0; i < n; i++) {
        const v = XTrain[indices[i] * numFeatures + f];
        if (v < minVal) minVal = v;
        if (v > maxVal) maxVal = v;
      }

      const range = maxVal - minVal;
      if (range <= 1e-12) continue;

      binWeights.fill(0);
      const scale = numBins / range;

      for (let i = 0; i < n; i++) {
        const idx = indices[i];
        const v = XTrain[idx * numFeatures + f];
        let b = Math.floor((v - minVal) * scale);
        if (b >= numBins) b = numBins - 1;
        else if (b < 0) b = 0;
        const c = yTrain[idx];
        binWeights[b * numClasses + c] += classWeights[c];
      }

      leftCounts.fill(0);
      let leftWeight = 0;

      for (let b = 0; b < numBins - 1; b++) {
        const bOffset = b * numClasses;
        for (let c = 0; c < numClasses; c++) {
          const bw = binWeights[bOffset + c];
          leftCounts[c] += bw;
          leftWeight += bw;
        }

        const rightWeight = totalWeight - leftWeight;
        if (leftWeight <= 1e-9 || rightWeight <= 1e-9) continue;

        let leftSumSq = 0;
        let rightSumSq = 0;
        for (let c = 0; c < numClasses; c++) {
          const lc = leftCounts[c];
          const rc = totalCounts[c] - lc;
          leftSumSq += lc * lc;
          rightSumSq += rc * rc;
        }

        const leftGini = 1 - leftSumSq / (leftWeight * leftWeight);
        const rightGini = 1 - rightSumSq / (rightWeight * rightWeight);
        const weightedGini = (leftWeight * leftGini + rightWeight * rightGini) / totalWeight;
        const gain = parentGini - weightedGini;

        if (gain > bestGain) {
          bestGain = gain;
          bestFeature = f;
          bestThreshold = minVal + ((b + 1) / numBins) * range;
        }
      }
    }

    if (bestFeature === -1 || bestGain <= 1e-7) {
      return buildLeaf(indices);
    }

    let leftLen = 0;
    for (let i = 0; i < n; i++) {
      if (XTrain[indices[i] * numFeatures + bestFeature] <= bestThreshold) {
        leftLen++;
      }
    }

    if (leftLen === 0 || leftLen === n) {
      return buildLeaf(indices);
    }

    const leftIdx = new Int32Array(leftLen);
    const rightIdx = new Int32Array(n - leftLen);
    let li = 0;
    let ri = 0;

    for (let i = 0; i < n; i++) {
      const idx = indices[i];
      if (XTrain[idx * numFeatures + bestFeature] <= bestThreshold) {
        leftIdx[li++] = idx;
      } else {
        rightIdx[ri++] = idx;
      }
    }

    return {
      leaf: false,
      featureIndex: bestFeature,
      threshold: bestThreshold,
      left: buildTree(leftIdx, depth + 1),
      right: buildTree(rightIdx, depth + 1),
    };
  }

  // Train bootstrap ensemble
  const nTrees = Math.min(200, Math.max(5, Math.round(config.nEstimators)));
  const trees: TreeNode[] = [];

  for (let t = 0; t < nTrees; t++) {
    const sampleIdx = new Int32Array(nTrain);
    for (let i = 0; i < nTrain; i++) {
      sampleIdx[i] = Math.floor(rng() * nTrain);
    }
    trees.push(buildTree(sampleIdx, 0));
  }

  // Evaluate on stratified hold-out test split
  const confusionMatrix: number[][] = Array.from({ length: numClasses }, () =>
    new Array<number>(numClasses).fill(0)
  );
  let correct = 0;

  const tempModelId = `rf-${config.datasetKey}-${Date.now().toString(36)}`;
  const tempEvalPlaceholder = {} as ModelEvaluation;
  const evaluatorModel = new RandomForestModel(
    tempModelId,
    classes,
    trees,
    numFeatures,
    tempEvalPlaceholder
  );

  for (let i = 0; i < testIndices.length; i++) {
    const sample = validSamples[testIndices[i]];
    const trueIdx = classToIndex.get(sample.label)!;
    const pred = evaluatorModel.predictProba(sample.features);
    const predIdx = classToIndex.get(pred.predictedLabel)!;
    confusionMatrix[trueIdx][predIdx]++;
    if (trueIdx === predIdx) correct++;
  }

  const testSamplesCount = testIndices.length;
  const accuracy = testSamplesCount > 0 ? correct / testSamplesCount : 0;

  const classificationReport: ClassMetrics[] = [];
  let macroP = 0;
  let macroR = 0;
  let macroF1 = 0;
  let weightedP = 0;
  let weightedR = 0;
  let weightedF1 = 0;

  for (let c = 0; c < numClasses; c++) {
    const tp = confusionMatrix[c][c];
    let rowSum = 0;
    let colSum = 0;
    for (let j = 0; j < numClasses; j++) {
      rowSum += confusionMatrix[c][j];
      colSum += confusionMatrix[j][c];
    }

    const precision = colSum > 0 ? tp / colSum : 0;
    const recall = rowSum > 0 ? tp / rowSum : 0;
    const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

    classificationReport.push({
      label: classes[c],
      precision,
      recall,
      f1Score,
      support: rowSum,
    });

    macroP += precision;
    macroR += recall;
    macroF1 += f1Score;
    weightedP += precision * rowSum;
    weightedR += recall * rowSum;
    weightedF1 += f1Score * rowSum;
  }

  const trainingDurationMs = Math.round(performance.now() - startTime);

  const evaluation: ModelEvaluation = {
    modelId: tempModelId,
    datasetKey: config.datasetKey,
    trainedAt: new Date().toISOString(),
    trainingDurationMs,
    config,
    totalSamples: validSamples.length,
    trainSamples: nTrain,
    testSamples: testSamplesCount,
    accuracy,
    macroAvg: {
      precision: numClasses > 0 ? macroP / numClasses : 0,
      recall: numClasses > 0 ? macroR / numClasses : 0,
      f1Score: numClasses > 0 ? macroF1 / numClasses : 0,
    },
    weightedAvg: {
      precision: testSamplesCount > 0 ? weightedP / testSamplesCount : 0,
      recall: testSamplesCount > 0 ? weightedR / testSamplesCount : 0,
      f1Score: testSamplesCount > 0 ? weightedF1 / testSamplesCount : 0,
    },
    classes,
    classificationReport,
    confusionMatrix,
  };

  return new RandomForestModel(tempModelId, classes, trees, numFeatures, evaluation);
}
