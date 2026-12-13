import fs from 'node:fs/promises';
import path from 'node:path';
import * as ort from 'onnxruntime-node';
import {
  isStage1Degenerate,
  normalizeStage1Landmarks,
  ONNX_MODEL_FILES,
  packStage2Sequence,
  softmaxAndRank,
  STAGE2_FEATURES_PER_FRAME,
  STAGE2_MAX_FRAMES,
  type ModelsMetadata,
} from '../../src/lib/onnxPreprocess.ts';
import type {
  OnnxModelSlotStatus,
  OnnxRuntimeStatus,
  PredictionResult,
  Stage2PredictionResult,
} from '../../src/types/signbridge.ts';

interface LoadedSlot {
  session: ort.InferenceSession | null;
  status: OnnxModelSlotStatus;
}

async function fileExists(targetPath: string): Promise<boolean> {
  try {
    await fs.access(targetPath);
    return true;
  } catch {
    return false;
  }
}

export class OnnxInferenceManager {
  private readonly modelsDir: string;
  private metadata: ModelsMetadata | null = null;
  private stage1Slot: LoadedSlot;
  private stage2Slot: LoadedSlot;
  private initPromise: Promise<void> | null = null;

  constructor(rootDir: string) {
    this.modelsDir = path.join(rootDir, 'public', 'models');
    this.stage1Slot = {
      session: null,
      status: {
        ready: false,
        modelFile: ONNX_MODEL_FILES.stage1Model,
        externalDataFile: ONNX_MODEL_FILES.stage1Data,
        externalDataPresent: false,
        classesCount: 0,
        error: 'Not initialized yet',
      },
    };
    this.stage2Slot = {
      session: null,
      status: {
        ready: false,
        modelFile: ONNX_MODEL_FILES.stage2Model,
        externalDataFile: ONNX_MODEL_FILES.stage2Data,
        externalDataPresent: false,
        classesCount: 0,
        error: 'Not initialized yet',
      },
    };
  }

  public async ensureInitialized(): Promise<void> {
    if (!this.initPromise) {
      this.initPromise = this.initializeInternal();
    }
    return this.initPromise;
  }

  private async loadSlot(
    modelFile: string,
    externalDataFile: string,
    classesCount: number
  ): Promise<LoadedSlot> {
    const modelPath = path.join(this.modelsDir, modelFile);
    const dataPath = path.join(this.modelsDir, externalDataFile);
    const modelPresent = await fileExists(modelPath);
    const externalDataPresent = await fileExists(dataPath);

    if (!modelPresent) {
      return {
        session: null,
        status: {
          ready: false,
          modelFile,
          externalDataFile,
          externalDataPresent,
          classesCount,
          error: `Missing model file public/models/${modelFile}`,
        },
      };
    }

    try {
      const session = await ort.InferenceSession.create(modelPath);
      return {
        session,
        status: {
          ready: true,
          modelFile,
          externalDataFile,
          externalDataPresent,
          classesCount,
          error: null,
        },
      };
    } catch (err) {
      const rawMsg = err instanceof Error ? err.message : String(err);
      const isMissingExternal =
        rawMsg.includes('External data path does not exist') ||
        rawMsg.includes('.onnx.data');
      const friendlyError = isMissingExternal
        ? `Missing external weights file public/models/${externalDataFile}`
        : rawMsg;

      return {
        session: null,
        status: {
          ready: false,
          modelFile,
          externalDataFile,
          externalDataPresent,
          classesCount,
          error: friendlyError,
        },
      };
    }
  }

  private async initializeInternal(): Promise<void> {
    const metadataPath = path.join(this.modelsDir, ONNX_MODEL_FILES.metadata);
    try {
      const raw = await fs.readFile(metadataPath, 'utf-8');
      this.metadata = JSON.parse(raw) as ModelsMetadata;
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Failed to load models_metadata.json';
      this.metadata = null;
      this.stage1Slot.status.error = msg;
      this.stage2Slot.status.error = msg;
      return;
    }

    const [s1, s2] = await Promise.all([
      this.loadSlot(
        ONNX_MODEL_FILES.stage1Model,
        ONNX_MODEL_FILES.stage1Data,
        this.metadata.stage1.classes.length
      ),
      this.loadSlot(
        ONNX_MODEL_FILES.stage2Model,
        ONNX_MODEL_FILES.stage2Data,
        this.metadata.stage2.classes.length
      ),
    ]);

    this.stage1Slot = s1;
    this.stage2Slot = s2;

    if (s1.status.ready) {
      console.log(`[SignBridge AI] Node ONNX Stage 1 ready (${s1.status.classesCount} classes)`);
    } else {
      console.warn(`[SignBridge AI] Node ONNX Stage 1 unavailable: ${s1.status.error}`);
    }

    if (s2.status.ready) {
      console.log(`[SignBridge AI] Node ONNX Stage 2 ready (${s2.status.classesCount} classes)`);
    } else {
      console.warn(`[SignBridge AI] Node ONNX Stage 2 unavailable: ${s2.status.error}`);
    }
  }

  public async getStatus(): Promise<OnnxRuntimeStatus> {
    await this.ensureInitialized();
    // Re-probe any unready slot in case weights were uploaded without restarting Node
    if (this.metadata) {
      if (!this.stage1Slot.status.ready) {
        this.stage1Slot = await this.loadSlot(
          ONNX_MODEL_FILES.stage1Model,
          ONNX_MODEL_FILES.stage1Data,
          this.metadata.stage1.classes.length
        );
      }
      if (!this.stage2Slot.status.ready) {
        this.stage2Slot = await this.loadSlot(
          ONNX_MODEL_FILES.stage2Model,
          ONNX_MODEL_FILES.stage2Data,
          this.metadata.stage2.classes.length
        );
      }
    }
    const meta = this.metadata;
    return {
      metadataLoaded: meta !== null,
      stage1: {
        ...this.stage1Slot.status,
        normalization: meta?.stage1.normalization ?? 'wrist_origin_idx_0_palm_scale_idx_9',
        testAccuracy: meta?.stage1.test_accuracy ?? 0,
      },
      stage2: {
        ...this.stage2Slot.status,
        maxFrames: meta?.stage2.max_frames ?? STAGE2_MAX_FRAMES,
        featuresPerFrame: meta?.stage2.features_per_frame ?? STAGE2_FEATURES_PER_FRAME,
        landmarkOrder: meta?.stage2.landmark_order ?? [
          'left_hand(21)',
          'right_hand(21)',
          'pose(33)',
        ],
        testTop1Accuracy: meta?.stage2.test_top1_accuracy ?? 0,
        testTop5Accuracy: meta?.stage2.test_top5_accuracy ?? 0,
      },
    };
  }

  public async predictStage1(features: number[]): Promise<PredictionResult> {
    await this.ensureInitialized();
    if (!this.metadata || !this.stage1Slot.session) {
      throw new Error(this.stage1Slot.status.error ?? 'Stage 1 ONNX model is not loaded.');
    }

    const start = performance.now();
    if (isStage1Degenerate(features)) {
      return {
        predictedLabel: 'UNKNOWN',
        confidence: 0,
        probabilities: this.metadata.stage1.classes.map((label) => ({ label, probability: 0 })),
        modelId: `${ONNX_MODEL_FILES.stage1Model} (ort-node)`,
        inferenceMs: Number((performance.now() - start).toFixed(2)),
      };
    }
    const normalized = normalizeStage1Landmarks(features);
    const inputName = this.stage1Slot.session.inputNames[0] ?? 'landmarks';
    const outputName = this.stage1Slot.session.outputNames[0] ?? 'logits';
    const inputTensor = new ort.Tensor('float32', normalized, [1, normalized.length]);

    const outputs = await this.stage1Slot.session.run({ [inputName]: inputTensor });
    const logitsTensor = outputs[outputName];
    const ranked = softmaxAndRank(
      logitsTensor.data as Float32Array,
      this.metadata.stage1.classes
    );

    const top = ranked[0] ?? { label: 'UNKNOWN', probability: 0 };
    return {
      predictedLabel: top.label,
      confidence: top.probability,
      probabilities: ranked,
      modelId: `${ONNX_MODEL_FILES.stage1Model} (ort-node)`,
      inferenceMs: Number((performance.now() - start).toFixed(2)),
    };
  }

  public async predictStage2(frames: number[][]): Promise<Stage2PredictionResult> {
    await this.ensureInitialized();
    if (!this.metadata || !this.stage2Slot.session) {
      throw new Error(this.stage2Slot.status.error ?? 'Stage 2 ONNX model is not loaded.');
    }

    const start = performance.now();
    const maxFrames = this.metadata.stage2.max_frames ?? STAGE2_MAX_FRAMES;
    const featuresPerFrame =
      this.metadata.stage2.features_per_frame ?? STAGE2_FEATURES_PER_FRAME;
    const { sequenceData, length } = packStage2Sequence(frames, maxFrames, featuresPerFrame);

    const seqInputName = this.stage2Slot.session.inputNames[0] ?? 'sequence';
    const lenInputName = this.stage2Slot.session.inputNames[1] ?? 'lengths';
    const sequenceTensor = new ort.Tensor('float32', sequenceData, [
      1,
      maxFrames,
      featuresPerFrame,
    ]);
    const lengthsTensor = new ort.Tensor('int64', BigInt64Array.from([BigInt(length)]), [1]);

    const outputs = await this.stage2Slot.session.run({
      [seqInputName]: sequenceTensor,
      [lenInputName]: lengthsTensor,
    });
    const outputName = this.stage2Slot.session.outputNames[0] ?? 'logits';
    const logitsTensor = outputs[outputName];
    const top5 = softmaxAndRank(
      logitsTensor.data as Float32Array,
      this.metadata.stage2.classes,
      5
    );

    const top = top5[0] ?? { label: 'UNKNOWN', probability: 0 };
    return {
      predictedLabel: top.label,
      confidence: top.probability,
      top5,
      framesUsed: length,
      modelId: `${ONNX_MODEL_FILES.stage2Model} (ort-node)`,
      inferenceMs: Number((performance.now() - start).toFixed(2)),
    };
  }
}
