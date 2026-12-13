import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { HAND_CONNECTIONS, type Landmark3D } from '../types/signbridge';

let landmarkerInstance: HandLandmarker | null = null;
let landmarkerPromise: Promise<HandLandmarker> | null = null;

export async function getHandLandmarker(): Promise<HandLandmarker> {
  if (landmarkerInstance) return landmarkerInstance;
  if (!landmarkerPromise) {
    landmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(
        'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm'
      );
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
