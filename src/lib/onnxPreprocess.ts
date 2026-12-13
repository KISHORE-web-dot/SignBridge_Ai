import type { Landmark3D } from '../types/signbridge';

export interface ModelsMetadata {
  stage1: {
    classes: string[];
    normalization: string;
    test_accuracy: number;
  };
  stage2: {
    classes: string[];
    max_frames: number;
    features_per_frame: number;
    landmark_order: string[];
    test_top1_accuracy: number;
    test_top5_accuracy: number;
  };
}

export const STAGE1_FEATURE_COUNT = 63;
export const STAGE2_MAX_FRAMES = 48;
export const STAGE2_FEATURES_PER_FRAME = 225;

export const ONNX_MODEL_FILES = {
  metadata: 'models_metadata.json',
  stage1Model: 'stage1_hand_pose_mlp.onnx',
  stage1Data: 'stage1_hand_pose_mlp.onnx.data',
  stage2Model: 'stage2_isl_bigru.onnx',
  stage2Data: 'stage2_isl_bigru.onnx.data',
} as const;

/**
 * Normalizes 21 3D hand landmarks (63 floats) using wrist origin (idx 0)
 * and palm scale (Euclidean distance from wrist idx 0 to middle MCP idx 9).
 */
export function normalizeStage1Landmarks(features: number[]): Float32Array {
  if (features.length !== STAGE1_FEATURE_COUNT) {
    throw new Error(`Expected ${STAGE1_FEATURE_COUNT} Stage 1 features, received ${features.length}`);
  }

  const wx = features[0];
  const wy = features[1];
  const wz = features[2];

  // Landmark index 9 starts at feature offset 27 (9 * 3)
  const mx = features[27] - wx;
  const my = features[28] - wy;
  const mz = features[29] - wz;
  const rawScale = Math.hypot(mx, my, mz);
  const scale = rawScale > 1e-6 ? rawScale : 1.0;

  const out = new Float32Array(STAGE1_FEATURE_COUNT);
  for (let i = 0; i < 21; i++) {
    const base = i * 3;
    out[base] = (features[base] - wx) / scale;
    out[base + 1] = (features[base + 1] - wy) / scale;
    out[base + 2] = (features[base + 2] - wz) / scale;
  }
  return out;
}

function appendLandmarkTriples(
  out: number[],
  landmarks: Landmark3D[] | null | undefined,
  expectedCount: number
) {
  for (let i = 0; i < expectedCount; i++) {
    const pt = landmarks?.[i];
    if (pt && Number.isFinite(pt.x) && Number.isFinite(pt.y) && Number.isFinite(pt.z)) {
      out.push(pt.x, pt.y, pt.z);
    } else {
      out.push(0, 0, 0);
    }
  }
}

/**
 * Packs one frame of Stage 2 landmarks into 225 floats:
 * [left_hand(21 * 3), right_hand(21 * 3), pose(33 * 3)].
 */
export function buildStage2FrameFeatures(
  leftHand: Landmark3D[] | null | undefined,
  rightHand: Landmark3D[] | null | undefined,
  pose: Landmark3D[] | null | undefined
): number[] {
  const out: number[] = [];
  appendLandmarkTriples(out, leftHand, 21);
  appendLandmarkTriples(out, rightHand, 21);
  appendLandmarkTriples(out, pose, 33);
  return out;
}

/**
 * Packs a temporal sequence of 225-feature frames into a fixed [1, maxFrames, featuresPerFrame]
 * Float32Array buffer (taking the most recent maxFrames if longer, zero-padding if shorter).
 */
export function packStage2Sequence(
  frames: number[][],
  maxFrames = STAGE2_MAX_FRAMES,
  featuresPerFrame = STAGE2_FEATURES_PER_FRAME
): { sequenceData: Float32Array; length: number } {
  if (!Array.isArray(frames) || frames.length === 0) {
    throw new Error('Stage 2 inference requires at least 1 landmark frame.');
  }

  const sliced = frames.length > maxFrames ? frames.slice(-maxFrames) : frames;
  const sequenceData = new Float32Array(maxFrames * featuresPerFrame);

  for (let t = 0; t < sliced.length; t++) {
    const frame = sliced[t];
    if (!Array.isArray(frame) || frame.length !== featuresPerFrame) {
      throw new Error(
        `Frame ${t} expected ${featuresPerFrame} features, received ${Array.isArray(frame) ? frame.length : 0}`
      );
    }
    const rowOffset = t * featuresPerFrame;
    for (let f = 0; f < featuresPerFrame; f++) {
      const val = frame[f];
      sequenceData[rowOffset + f] = Number.isFinite(val) ? val : 0;
    }
  }

  return { sequenceData, length: sliced.length };
}

/**
 * Computes numerically stable softmax over logits and returns ranked label probabilities.
 */
export function softmaxAndRank(
  logits: ArrayLike<number>,
  classes: string[],
  topK?: number
): Array<{ label: string; probability: number }> {
  const count = Math.min(logits.length, classes.length);
  if (count === 0) return [];

  let maxLogit = -Infinity;
  for (let i = 0; i < count; i++) {
    const v = Number(logits[i]);
    if (v > maxLogit) maxLogit = v;
  }

  const exps = new Float64Array(count);
  let sumExp = 0;
  for (let i = 0; i < count; i++) {
    const e = Math.exp(Number(logits[i]) - maxLogit);
    exps[i] = e;
    sumExp += e;
  }

  const denom = sumExp > 0 ? sumExp : 1;
  const items: Array<{ label: string; probability: number }> = new Array(count);
  for (let i = 0; i < count; i++) {
    items[i] = {
      label: classes[i],
      probability: exps[i] / denom,
    };
  }

  items.sort((a, b) => b.probability - a.probability);
  return typeof topK === 'number' ? items.slice(0, topK) : items;
}
