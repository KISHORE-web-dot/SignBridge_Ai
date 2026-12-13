import { FilesetResolver, HandLandmarker, PoseLandmarker } from '@mediapipe/tasks-vision';
import { HAND_CONNECTIONS, type Landmark3D } from '../types/signbridge';
import { buildStage2FrameFeatures } from './onnxPreprocess';

let visionPromise: ReturnType<typeof FilesetResolver.forVisionTasks> | null = null;
let landmarkerInstance: HandLandmarker | null = null;
let landmarkerPromise: Promise<HandLandmarker> | null = null;
let imageLandmarkerInstance: HandLandmarker | null = null;
let imageLandmarkerPromise: Promise<HandLandmarker> | null = null;
let poseLandmarkerInstance: PoseLandmarker | null = null;
let poseLandmarkerPromise: Promise<PoseLandmarker> | null = null;

async function getVisionFileset() {
  if (!visionPromise) {
    visionPromise = FilesetResolver.forVisionTasks(
      'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm'
    ).catch((err) => {
      visionPromise = null;
      throw err;
    });
  }
  return visionPromise;
}

export async function getHandLandmarker(): Promise<HandLandmarker> {
  if (landmarkerInstance) return landmarkerInstance;
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const vision = await getVisionFileset();
      const landmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: 0.65,
        minHandPresenceConfidence: 0.65,
        minTrackingConfidence: 0.65,
      });
      landmarkerInstance = landmarker;
      return landmarker;
    })().catch((err) => {
      landmarkerPromise = null;
      throw err;
    });
  }
  return landmarkerPromise;
}

export async function getImageHandLandmarker(): Promise<HandLandmarker> {
  if (imageLandmarkerInstance) return imageLandmarkerInstance;
  if (!imageLandmarkerPromise) {
    imageLandmarkerPromise = (async () => {
      const vision = await getVisionFileset();
      const modelAssetPath =
        'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
      try {
        const landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath, delegate: 'GPU' },
          runningMode: 'IMAGE',
          numHands: 1,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
        });
        imageLandmarkerInstance = landmarker;
        return landmarker;
      } catch {
        const landmarker = await HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath, delegate: 'CPU' },
          runningMode: 'IMAGE',
          numHands: 1,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
        });
        imageLandmarkerInstance = landmarker;
        return landmarker;
      }
    })().catch((err) => {
      imageLandmarkerPromise = null;
      throw err;
    });
  }
  return imageLandmarkerPromise;
}

export async function detectHandInImage(
  imageEl: HTMLImageElement
): Promise<Landmark3D[] | null> {
  const landmarker = await getImageHandLandmarker();
  const result = landmarker.detect(imageEl);
  const first = result.landmarks?.[0];
  if (!first || first.length < 21) return null;
  return first.map((pt) => ({ x: pt.x, y: pt.y, z: pt.z }));
}

export async function getPoseLandmarker(): Promise<PoseLandmarker> {
  if (poseLandmarkerInstance) return poseLandmarkerInstance;
  if (!poseLandmarkerPromise) {
    poseLandmarkerPromise = (async () => {
      const vision = await getVisionFileset();
      const poseLandmarker = await PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task',
          delegate: 'GPU',
        },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: 0.5,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      });
      poseLandmarkerInstance = poseLandmarker;
      return poseLandmarker;
    })().catch((err) => {
      poseLandmarkerPromise = null;
      throw err;
    });
  }
  return poseLandmarkerPromise;
}

export interface Stage2FrameDetection {
  leftHand: Landmark3D[] | null;
  rightHand: Landmark3D[] | null;
  pose: Landmark3D[] | null;
  features225: number[];
}

/**
 * Extracts left hand (21), right hand (21), and pose (33) landmarks for one video frame
 * and packs them into the 225-feature vector expected by stage2_isl_bigru.onnx.
 */
export function detectStage2Landmarks(
  handLandmarker: HandLandmarker,
  poseLandmarker: PoseLandmarker,
  video: HTMLVideoElement,
  timestampMs: number
): Stage2FrameDetection {
  const handResults = handLandmarker.detectForVideo(video, timestampMs);
  const poseResults = poseLandmarker.detectForVideo(video, timestampMs);

  let leftHand: Landmark3D[] | null = null;
  let rightHand: Landmark3D[] | null = null;

  const detectedHands = handResults.landmarks ?? [];
  const handednesses = handResults.handednesses ?? [];

  for (let i = 0; i < detectedHands.length; i++) {
    const pts = detectedHands[i].map((pt) => ({ x: pt.x, y: pt.y, z: pt.z }));
    const label = handednesses[i]?.[0]?.categoryName?.toLowerCase() ?? '';
    if (label === 'left' && !leftHand) {
      leftHand = pts;
    } else if (label === 'right' && !rightHand) {
      rightHand = pts;
    } else if (!rightHand) {
      rightHand = pts;
    } else if (!leftHand) {
      leftHand = pts;
    }
  }

  const rawPose = poseResults.landmarks?.[0];
  const pose = rawPose ? rawPose.map((pt) => ({ x: pt.x, y: pt.y, z: pt.z })) : null;

  return {
    leftHand,
    rightHand,
    pose,
    features225: buildStage2FrameFeatures(leftHand, rightHand, pose),
  };
}

export function landmarksToFeatures(landmarks: Landmark3D[]): number[] {
  const out: number[] = [];
  for (let i = 0; i < 21; i++) {
    const pt = landmarks[i] ?? { x: 0, y: 0, z: 0 };
    out.push(pt.x, pt.y, pt.z);
  }
  return out;
}

export function featuresToLandmarks(features: number[]): Landmark3D[] {
  const pts: Landmark3D[] = [];
  for (let i = 0; i < 21; i++) {
    pts.push({
      x: features[i * 3] ?? 0,
      y: features[i * 3 + 1] ?? 0,
      z: features[i * 3 + 2] ?? 0,
    });
  }
  return pts;
}

const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

export function drawHandSkeleton(
  ctx: CanvasRenderingContext2D,
  landmarks: Landmark3D[],
  width: number,
  height: number,
  options: { mirrored?: boolean; showIndices?: boolean; showGrid?: boolean } = {}
) {
  const { mirrored = false, showIndices = false, showGrid = false } = options;

  if (showGrid) {
    ctx.save();
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    const step = 0.1;
    for (let t = step; t < 1; t += step) {
      const gx = t * width;
      const gy = t * height;
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, height);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(width, gy);
      ctx.stroke();
    }
    ctx.restore();
  }

  if (landmarks.length < 21) return;

  const toScreen = (pt: Landmark3D) => ({
    x: (mirrored ? 1 - pt.x : pt.x) * width,
    y: pt.y * height,
  });

  // Draw bone connections
  ctx.save();
  ctx.strokeStyle = 'rgba(239, 236, 230, 0.85)';
  ctx.lineWidth = 2.25;
  ctx.lineCap = 'round';
  for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
    const p1 = toScreen(landmarks[startIdx]);
    const p2 = toScreen(landmarks[endIdx]);
    ctx.beginPath();
    ctx.moveTo(p1.x, p1.y);
    ctx.lineTo(p2.x, p2.y);
    ctx.stroke();
  }

  // Draw joints — accent color (#C84322) used sparingly on fingertips and wrist anchor
  for (let i = 0; i < 21; i++) {
    const p = toScreen(landmarks[i]);
    const isWrist = i === 0;
    const isTip = FINGERTIP_INDICES.has(i);
    const radius = isWrist ? 6 : isTip ? 5.5 : 3.8;

    ctx.beginPath();
    ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = isWrist || isTip ? '#C84322' : '#EFECE6';
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#122620';
    ctx.stroke();

    if (showIndices) {
      ctx.font = '500 10px "IBM Plex Mono", monospace';
      ctx.fillStyle = '#EFECE6';
      ctx.fillText(String(i), p.x + 7, p.y - 5);
    }
  }
  ctx.restore();
}

export function drawPoseAndHandsSkeleton(
  ctx: CanvasRenderingContext2D,
  detection: Pick<Stage2FrameDetection, 'leftHand' | 'rightHand' | 'pose'>,
  width: number,
  height: number,
  mirrored: boolean
) {
  const toScreen = (pt: Landmark3D) => ({
    x: (mirrored ? 1 - pt.x : pt.x) * width,
    y: pt.y * height,
  });

  if (detection.pose && detection.pose.length >= 33) {
    ctx.save();
    ctx.strokeStyle = 'rgba(239, 236, 230, 0.35)';
    ctx.lineWidth = 1.75;
    for (const conn of PoseLandmarker.POSE_CONNECTIONS) {
      const a = detection.pose[conn.start];
      const b = detection.pose[conn.end];
      if (!a || !b) continue;
      const p1 = toScreen(a);
      const p2 = toScreen(b);
      ctx.beginPath();
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
      ctx.stroke();
    }
    ctx.fillStyle = 'rgba(239, 236, 230, 0.7)';
    for (let i = 0; i < 33; i++) {
      const p = toScreen(detection.pose[i]);
      ctx.beginPath();
      ctx.arc(p.x, p.y, 2.8, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();
  }

  if (detection.leftHand) {
    drawHandSkeleton(ctx, detection.leftHand, width, height, { mirrored, showIndices: false });
  }
  if (detection.rightHand) {
    drawHandSkeleton(ctx, detection.rightHand, width, height, { mirrored, showIndices: false });
  }
}
