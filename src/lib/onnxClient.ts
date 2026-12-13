import * as ort from 'onnxruntime-web';
import {
  isStage1Degenerate,
  normalizeStage1Landmarks,
  ONNX_MODEL_FILES,
  packStage2Sequence,
  softmaxAndRank,
  STAGE2_FEATURES_PER_FRAME,
  STAGE2_MAX_FRAMES,
  type ModelsMetadata,
} from './onnxPreprocess';
import type {
  OnnxModelSlotStatus,
  OnnxRuntimeStatus,
  PredictionResult,
  Stage2PredictionResult,
} from '../types/signbridge';

ort.env.wasm.wasmPaths = '/ort/';
ort.env.wasm.numThreads = 1;

let metadataCache: ModelsMetadata | null = null;
let metadataPromise: Promise<ModelsMetadata> | null = null;

interface BrowserSlot {
  session: ort.InferenceSession | null;
  status: OnnxModelSlotStatus;
}

let stage1Slot: BrowserSlot | null = null;
let stage1Promise: Promise<BrowserSlot> | null = null;

let stage2Slot: BrowserSlot | null = null;
let stage2Promise: Promise<BrowserSlot> | null = null;

async function fetchBinaryIfPresent(url: string): Promise<Uint8Array | null> {
  const res = await fetch(url, { cache: 'no-store' });
  if (!res.ok) return null;
  const contentType = (res.headers.get('content-type') ?? '').toLowerCase();
  if (contentType.includes('text/html')) {
    // Vite / Express SPA fallback returned index.html for a missing file
    return null;
  }
  const buf = await res.arrayBuffer();
  if (buf.byteLength === 0) return null;
  return new Uint8Array(buf);
}

export async function getBrowserModelsMetadata(): Promise<ModelsMetadata> {
  if (metadataCache) return metadataCache;
  if (!metadataPromise) {
    metadataPromise = (async () => {
      const res = await fetch(`/models/${ONNX_MODEL_FILES.metadata}`);
      if (!res.ok) {
        throw new Error(`Failed to fetch models_metadata.json (${res.status})`);
      }
      const data = (await res.json()) as ModelsMetadata;
      metadataCache = data;
      return data;
    })().catch((err) => {
      metadataPromise = null;
      throw err;
    });
  }
  return metadataPromise;
}

async function createBrowserSlot(
  modelFile: string,
  externalDataFile: string,
  classesCount: number
): Promise<BrowserSlot> {
  const modelUrl = `/models/${modelFile}`;
  const dataUrl = `/models/${externalDataFile}`;

  const [modelBytes, externalBytes] = await Promise.all([
    fetchBinaryIfPresent(modelUrl),
    fetchBinaryIfPresent(dataUrl),
  ]);

  if (!modelBytes) {
    return {
      session: null,
      status: {
        ready: false,
        modelFile,
        externalDataFile,
        externalDataPresent: externalBytes !== null,
        classesCount,
        error: `Missing model file public/models/${modelFile}`,
      },
    };
  }

  try {
    const options: ort.InferenceSession.SessionOptions = {
      executionProviders: ['wasm'],
    };
    if (externalBytes) {
      options.externalData = [
        {
          path: externalDataFile,
          data: externalBytes,
        },
      ];
    }

    const session = await ort.InferenceSession.create(modelBytes, options);
    return {
      session,
      status: {
        ready: true,
        modelFile,
        externalDataFile,
        externalDataPresent: externalBytes !== null,
        classesCount,
        error: null,
      },
    };
  } catch (err) {
    const rawMsg = err instanceof Error ? err.message : String(err);
    const missingExternal =
      externalBytes === null &&
      (rawMsg.toLowerCase().includes('external') ||
        rawMsg.includes('.onnx.data') ||
        rawMsg.toLowerCase().includes('initializer'));

    return {
      session: null,
      status: {
        ready: false,
        modelFile,
        externalDataFile,
        externalDataPresent: externalBytes !== null,
        classesCount,
        error: missingExternal
          ? `Missing external weights file public/models/${externalDataFile}`
          : rawMsg,
      },
    };
  }
}

export async function ensureBrowserStage1(): Promise<BrowserSlot> {
  if (stage1Slot) return stage1Slot;
  if (!stage1Promise) {
    stage1Promise = (async () => {
      const meta = await getBrowserModelsMetadata();
      const slot = await createBrowserSlot(
        ONNX_MODEL_FILES.stage1Model,
        ONNX_MODEL_FILES.stage1Data,
        meta.stage1.classes.length
      );
      if (slot.status.ready) stage1Slot = slot;
      return slot;
    })().finally(() => {
      stage1Promise = null;
    });
  }
  return stage1Promise;
}

export async function ensureBrowserStage2(): Promise<BrowserSlot> {
  if (stage2Slot) return stage2Slot;
  if (!stage2Promise) {
    stage2Promise = (async () => {
      const meta = await getBrowserModelsMetadata();
      const slot = await createBrowserSlot(
        ONNX_MODEL_FILES.stage2Model,
        ONNX_MODEL_FILES.stage2Data,
        meta.stage2.classes.length
      );
      if (slot.status.ready) stage2Slot = slot;
      return slot;
    })().finally(() => {
      stage2Promise = null;
    });
  }
  return stage2Promise;
}

export async function getBrowserOnnxStatus(): Promise<OnnxRuntimeStatus> {
  const meta = await getBrowserModelsMetadata();
  const [s1, s2] = await Promise.all([ensureBrowserStage1(), ensureBrowserStage2()]);
  return {
    metadataLoaded: true,
    stage1: {
      ...s1.status,
      normalization: meta.stage1.normalization,
      testAccuracy: meta.stage1.test_accuracy,
    },
    stage2: {
      ...s2.status,
      maxFrames: meta.stage2.max_frames,
      featuresPerFrame: meta.stage2.features_per_frame,
      landmarkOrder: meta.stage2.landmark_order,
      testTop1Accuracy: meta.stage2.test_top1_accuracy,
      testTop5Accuracy: meta.stage2.test_top5_accuracy,
    },
  };
}

export async function predictStage1BrowserOnnx(features: number[]): Promise<PredictionResult> {
  const [meta, slot] = await Promise.all([getBrowserModelsMetadata(), ensureBrowserStage1()]);
  if (!slot.session) {
    throw new Error(slot.status.error ?? 'Stage 1 browser ONNX session unavailable.');
  }

  const start = performance.now();
  if (isStage1Degenerate(features)) {
    return {
      predictedLabel: 'UNKNOWN',
      confidence: 0,
      probabilities: meta.stage1.classes.map((label) => ({ label, probability: 0 })),
      modelId: `${ONNX_MODEL_FILES.stage1Model} (ort-web)`,
      inferenceMs: Number((performance.now() - start).toFixed(2)),
    };
  }
  const normalized = normalizeStage1Landmarks(features);
  const inputName = slot.session.inputNames[0] ?? 'landmarks';
  const outputName = slot.session.outputNames[0] ?? 'logits';
  const inputTensor = new ort.Tensor('float32', normalized, [1, normalized.length]);

  const outputs = await slot.session.run({ [inputName]: inputTensor });
  const logitsTensor = outputs[outputName];
  const ranked = softmaxAndRank(logitsTensor.data as Float32Array, meta.stage1.classes);

  const top = ranked[0] ?? { label: 'UNKNOWN', probability: 0 };
  return {
    predictedLabel: top.label,
    confidence: top.probability,
    probabilities: ranked,
    modelId: `${ONNX_MODEL_FILES.stage1Model} (ort-web)`,
    inferenceMs: Number((performance.now() - start).toFixed(2)),
  };
}

export async function predictStage2BrowserOnnx(
  frames: number[][]
): Promise<Stage2PredictionResult> {
  const [meta, slot] = await Promise.all([getBrowserModelsMetadata(), ensureBrowserStage2()]);
  if (!slot.session) {
    throw new Error(slot.status.error ?? 'Stage 2 browser ONNX session unavailable.');
  }

  const start = performance.now();
  const maxFrames = meta.stage2.max_frames ?? STAGE2_MAX_FRAMES;
  const featuresPerFrame = meta.stage2.features_per_frame ?? STAGE2_FEATURES_PER_FRAME;
  const { sequenceData, length } = packStage2Sequence(frames, maxFrames, featuresPerFrame);

  const seqInputName = slot.session.inputNames[0] ?? 'sequence';
  const lenInputName = slot.session.inputNames[1] ?? 'lengths';
  const sequenceTensor = new ort.Tensor('float32', sequenceData, [
    1,
    maxFrames,
    featuresPerFrame,
  ]);
  const lengthsTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(length)]), [1]);

  const outputs = await slot.session.run({
    [seqInputName]: sequenceTensor,
    [lenInputName]: lengthsTensor,
  });
  const outputName = slot.session.outputNames[0] ?? 'logits';
  const logitsTensor = outputs[outputName];
  const top5 = softmaxAndRank(logitsTensor.data as Float32Array, meta.stage2.classes, 5);

  const top = top5[0] ?? { label: 'UNKNOWN', probability: 0 };
  return {
    predictedLabel: top.label,
    confidence: top.probability,
    top5,
    framesUsed: length,
    modelId: `${ONNX_MODEL_FILES.stage2Model} (ort-web)`,
    inferenceMs: Number((performance.now() - start).toFixed(2)),
  };
}
