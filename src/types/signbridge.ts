export type Stage1Label =
  | 'OPEN_PALM'
  | 'CLOSED_FIST'
  | 'THUMB_UP'
  | 'THUMB_DOWN'
  | 'ONE'
  | 'TWO'
  | 'THREE'
  | 'FOUR'
  | 'OK_SIGN'
  | 'POINTING';

export interface Landmark3D {
  x: number;
  y: number;
  z: number;
}

export interface SampleRecord {
  id: number;
  timestamp: string;
  label: string;
  features: number[]; // 63 numeric values (21 landmarks * x,y,z)
}

export interface FeatureStat {
  feature: string;
  min: number;
  max: number;
  mean: number;
  std: number;
}

export interface ValidationReport {
  datasetKey: 'real' | 'synthetic';
  fileName: string;
  totalSamples: number;
  totalColumns: number;
  expectedFeatureCount: number;
  missingColumns: string[];
  missingValues: number;
  nonNumericValues: number;
  infiniteValues: number;
  outsideUnitRange: number;
  duplicateRows: number;
  classDistribution: Array<{ label: string; count: number; percentage: number }>;
  featureSummary: FeatureStat[];
  passed: boolean;
  warnings: string[];
  validatedAt: string;
}

export interface TrainRequestConfig {
  datasetKey: 'real' | 'synthetic';
  nEstimators: number;
  maxDepth: number;
  minSamplesSplit: number;
  testSize: number;
  classWeightBalanced: boolean;
}

export interface ClassMetrics {
  label: string;
  precision: number;
  recall: number;
  f1Score: number;
  support: number;
}

export interface ModelEvaluation {
  modelId: string;
  datasetKey: 'real' | 'synthetic';
  trainedAt: string;
  trainingDurationMs: number;
  config: TrainRequestConfig;
  totalSamples: number;
  trainSamples: number;
  testSamples: number;
  accuracy: number;
  macroAvg: { precision: number; recall: number; f1Score: number };
  weightedAvg: { precision: number; recall: number; f1Score: number };
  classes: string[];
  classificationReport: ClassMetrics[];
  confusionMatrix: number[][];
  splitStrategy?: 'burst-grouped' | 'chronological-block' | 'stratified';
  burstCount?: number;
  chronologicalAccuracy?: number;
  normalized?: boolean;
}

export interface AuthStatus {
  configured: boolean;
  envOverride: boolean;
  authenticated: boolean;
  role: 'admin' | null;
}

export type Stage1Engine = 'rf-node' | 'onnx-web' | 'onnx-node';
export type Stage2Engine = 'onnx-web' | 'onnx-node';

export interface OnnxModelSlotStatus {
  ready: boolean;
  modelFile: string;
  externalDataFile: string;
  externalDataPresent: boolean;
  classesCount: number;
  error: string | null;
}

export interface OnnxRuntimeStatus {
  metadataLoaded: boolean;
  stage1: OnnxModelSlotStatus & {
    normalization: string;
    testAccuracy: number;
  };
  stage2: OnnxModelSlotStatus & {
    maxFrames: number;
    featuresPerFrame: number;
    landmarkOrder: string[];
    testTop1Accuracy: number;
    testTop5Accuracy: number;
  };
}

export interface Stage2PredictionResult {
  predictedLabel: string;
  confidence: number;
  top5: Array<{ label: string; probability: number }>;
  framesUsed: number;
  modelId: string;
  inferenceMs: number;
}

export interface PredictionResult {
  predictedLabel: string;
  confidence: number;
  probabilities: Array<{ label: string; probability: number }>;
  modelId: string;
  inferenceMs: number;
}

export interface LabelInventoryItem {
  stage: string;
  label: string;
  dataStatus: string;
  recordedCount?: number;
}

export interface Stage2ManifestRow {
  video_id: string;
  signer_id: string;
  label: string;
  dominant_hand: 'right' | 'left' | 'both';
  fps: number;
  frame_count: number;
  video_path: string;
  validation_status: 'pending' | 'reviewed' | 'validated';
  notes: string;
}

export const STAGE1_LABELS: Array<{ key: string; label: Stage1Label; displayName: string }> = [
  { key: '1', label: 'OPEN_PALM', displayName: 'Open Palm' },
  { key: '2', label: 'CLOSED_FIST', displayName: 'Closed Fist' },
  { key: '3', label: 'THUMB_UP', displayName: 'Thumb Up' },
  { key: '4', label: 'THUMB_DOWN', displayName: 'Thumb Down' },
  { key: '5', label: 'ONE', displayName: 'One' },
  { key: '6', label: 'TWO', displayName: 'Two' },
  { key: '7', label: 'THREE', displayName: 'Three' },
  { key: '8', label: 'FOUR', displayName: 'Four' },
  { key: '9', label: 'OK_SIGN', displayName: 'OK Sign' },
  { key: '0', label: 'POINTING', displayName: 'Pointing' },
];

export const LANDMARK_NAMES: string[] = [
  'Wrist',
  'Thumb CMC',
  'Thumb MCP',
  'Thumb IP',
  'Thumb Tip',
  'Index MCP',
  'Index PIP',
  'Index DIP',
  'Index Tip',
  'Middle MCP',
  'Middle PIP',
  'Middle DIP',
  'Middle Tip',
  'Ring MCP',
  'Ring PIP',
  'Ring DIP',
  'Ring Tip',
  'Pinky MCP',
  'Pinky PIP',
  'Pinky DIP',
  'Pinky Tip',
];

export const HAND_CONNECTIONS: Array<[number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20], // Pinky & Palm
];
