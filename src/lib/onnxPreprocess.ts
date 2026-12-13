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

/**
 * Returns true when 63 Stage 1 features represent a degenerate, zeroed, or
 * collapsed non-hand geometry (non-finite values, tiny palm span, or near-zero spread).
 */
export function isStage1Degenerate(features: number[]): boolean {
  if (!Array.isArray(features) || features.length !== STAGE1_FEATURE_COUNT) {
    return true;
  }
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < 21; i++) {
    const x = features[i * 3];
    const y = features[i * 3 + 1];
    const z = features[i * 3 + 2];
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      return true;
    }
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const palmScale = Math.hypot(
    features[27] - features[0],
    features[28] - features[1],
    features[29] - features[2]
  );
  const spread = Math.hypot(maxX - minX, maxY - minY);
  return palmScale < 1e-4 || spread < 1e-4;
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

const STAGE2_LEFT_SHOULDER_IDX = 42 + 11; // pose landmark 11 -> index 53 (offset 159)
const STAGE2_RIGHT_SHOULDER_IDX = 42 + 12; // pose landmark 12 -> index 54 (offset 162)

function isLandmarkPresent(frame: number[], landmarkIdx: number): boolean {
  const base = landmarkIdx * 3;
  const x = frame[base];
  const y = frame[base + 1];
  const z = frame[base + 2];
  return (
    Number.isFinite(x) &&
    Number.isFinite(y) &&
    Number.isFinite(z) &&
    (x !== 0 || y !== 0 || z !== 0)
  );
}

function medianValue(values: number[], fallback: number): number {
  if (values.length === 0) return fallback;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) * 0.5
    : sorted[mid];
}

/**
 * Normalizes and packs a temporal sequence of 225-feature holistic frames
 * ([left_hand(21), right_hand(21), pose(33)]) into [1, maxFrames, featuresPerFrame].
 * Matches Kaggle training: centers valid landmarks around shoulder midpoint (pose 11 & 12),
 * scales by median shoulder span (fallback 0.25), and preserves absent (0,0,0) landmarks.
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
  const landmarkCount = Math.floor(featuresPerFrame / 3);

  // Measure shoulder spans and centers per frame
  const validSpans: number[] = [];
  const frameCenters: Array<[number, number, number] | null> = new Array(sliced.length).fill(null);

  for (let t = 0; t < sliced.length; t++) {
    const frame = sliced[t];
    if (!Array.isArray(frame) || frame.length !== featuresPerFrame) {
      throw new Error(
        `Frame ${t} expected ${featuresPerFrame} features, received ${Array.isArray(frame) ? frame.length : 0}`
      );
    }

    if (
      isLandmarkPresent(frame, STAGE2_LEFT_SHOULDER_IDX) &&
      isLandmarkPresent(frame, STAGE2_RIGHT_SHOULDER_IDX)
    ) {
      const lOff = STAGE2_LEFT_SHOULDER_IDX * 3;
      const rOff = STAGE2_RIGHT_SHOULDER_IDX * 3;
      const lx = frame[lOff];
      const ly = frame[lOff + 1];
      const lz = frame[lOff + 2];
      const rx = frame[rOff];
      const ry = frame[rOff + 1];
      const rz = frame[rOff + 2];

      const span = Math.hypot(lx - rx, ly - ry);
      if (span > 1e-3) {
        validSpans.push(span);
      }
      frameCenters[t] = [(lx + rx) * 0.5, (ly + ry) * 0.5, (lz + rz) * 0.5];
    }
  }

  const rawMedianSpan = medianValue(validSpans, 0.25);
  const scale = Math.max(rawMedianSpan, 1e-3);

  // Detect if sequence is already shoulder-centered and scaled (e.g. pre-normalized input)
  const validCenterList = frameCenters.filter((c): c is [number, number, number] => c !== null);
  const meanCenter: [number, number, number] =
    validCenterList.length > 0
      ? [
          validCenterList.reduce((s, c) => s + c[0], 0) / validCenterList.length,
          validCenterList.reduce((s, c) => s + c[1], 0) / validCenterList.length,
          validCenterList.reduce((s, c) => s + c[2], 0) / validCenterList.length,
        ]
      : [0.5, 0.5, 0];

  const alreadyNormalized =
    validCenterList.length > 0 &&
    Math.hypot(meanCenter[0], meanCenter[1]) < 0.03 &&
    Math.abs(rawMedianSpan - 1.0) < 0.12;

  for (let t = 0; t < sliced.length; t++) {
    const frame = sliced[t];
    const rowOffset = t * featuresPerFrame;
    const center = frameCenters[t] ?? meanCenter;

    for (let l = 0; l < landmarkCount; l++) {
      const base = l * 3;
      if (!isLandmarkPresent(frame, l)) {
        // Keep missing hands / pose landmarks strictly zeroed
        continue;
      }

      if (alreadyNormalized) {
        sequenceData[rowOffset + base] = frame[base];
        sequenceData[rowOffset + base + 1] = frame[base + 1];
        sequenceData[rowOffset + base + 2] = frame[base + 2];
      } else {
        sequenceData[rowOffset + base] = (frame[base] - center[0]) / scale;
        sequenceData[rowOffset + base + 1] = (frame[base + 1] - center[1]) / scale;
        sequenceData[rowOffset + base + 2] = (frame[base + 2] - center[2]) / scale;
      }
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
