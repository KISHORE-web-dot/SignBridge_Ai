import express from 'express';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer as createViteServer } from 'vite';
import {
  appendCsvRow,
  escapeCsvCell,
  parseCsvText,
  readCsvFile,
  REAL_FEATURE_COLUMNS,
} from './server/ml/csvUtils.ts';
import { loadDataset, validateDataset } from './server/ml/validateDataset.ts';
import {
  RandomForestModel,
  trainRandomForest,
  validateAndNormalizeStage1Features,
} from './server/ml/randomForest.ts';
import { OnnxInferenceManager } from './server/ml/onnxInference.ts';
import { AdminAuthManager, createRateLimiter } from './server/ml/security.ts';
import type {
  LabelInventoryItem,
  Stage2ManifestRow,
  TrainRequestConfig,
} from './src/types/signbridge.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT_DIR = __dirname;

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';

const VALID_STAGE1_LABELS = new Set([
  'OPEN_PALM',
  'CLOSED_FIST',
  'THUMB_UP',
  'THUMB_DOWN',
  'ONE',
  'TWO',
  'THREE',
  'FOUR',
  'OK_SIGN',
  'POINTING',
]);

let activeModel: RandomForestModel | null = null;
let trainingPromise: Promise<RandomForestModel> | null = null;
const onnxManager = new OnnxInferenceManager(ROOT_DIR);
const adminAuth = new AdminAuthManager(ROOT_DIR);

async function ensureActiveModel(): Promise<RandomForestModel> {
  if (activeModel) return activeModel;
  if (!trainingPromise) {
    trainingPromise = (async () => {
      const loaded = await loadDataset(ROOT_DIR, 'real');
      const model = trainRandomForest(loaded.samples, {
        datasetKey: 'real',
        nEstimators: 45,
        maxDepth: 20,
        minSamplesSplit: 4,
        testSize: 0.2,
        classWeightBalanced: true,
      });
      activeModel = model;
      console.log(
        `[SignBridge AI] Initial Random Forest trained on ${loaded.samples.length} real samples ` +
          `(${(model.evaluation.accuracy * 100).toFixed(2)}% ${model.evaluation.splitStrategy ?? 'test'} accuracy in ${model.evaluation.trainingDurationMs}ms)`
      );
      return model;
    })().finally(() => {
      trainingPromise = null;
    });
  }
  return trainingPromise;
}

function isModelUnavailableError(message: string): boolean {
  const lower = message.toLowerCase();
  return (
    lower.includes('missing') ||
    lower.includes('not loaded') ||
    lower.includes('unavailable') ||
    lower.includes('external weights')
  );
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', 1);

  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Permissions-Policy', 'camera=(self), microphone=()');
    next();
  });

  app.use(express.json({ limit: '4mb' }));
  app.use('/ort', express.static(path.join(ROOT_DIR, 'node_modules', 'onnxruntime-web', 'dist')));

  const authLimiter = createRateLimiter({ windowMs: 60_000, max: 15, name: 'auth' });
  const readLimiter = createRateLimiter({ windowMs: 60_000, max: 180, name: 'api-read' });
  const predictLimiter = createRateLimiter({ windowMs: 60_000, max: 600, name: 'predict' });
  const writeLimiter = createRateLimiter({ windowMs: 60_000, max: 120, name: 'dataset-write' });
  const trainLimiter = createRateLimiter({ windowMs: 60_000, max: 10, name: 'model-train' });

  // Auth status & admin unlock routes
  app.get('/api/auth/status', readLimiter, async (req, res) => {
    try {
      const cfg = await adminAuth.isConfigured();
      const token = adminAuth.extractBearerToken(req);
      const session = adminAuth.verifyToken(token);
      res.json({
        configured: cfg.configured,
        envOverride: cfg.envOverride,
        authenticated: session !== null,
        role: session?.role ?? null,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to read auth status';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/auth/setup', authLimiter, async (req, res) => {
    try {
      const { passcode } = (req.body ?? {}) as { passcode?: unknown };
      if (typeof passcode !== 'string') {
        res.status(400).json({ error: 'Passcode string is required.' });
        return;
      }
      const token = await adminAuth.setupInitialAdmin(passcode);
      res.status(201).json({
        authenticated: true,
        role: 'admin',
        token,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Admin setup failed';
      const status = message.includes('already') || message.includes('controlled') ? 409 : 400;
      res.status(status).json({ error: message });
    }
  });

  app.post('/api/auth/login', authLimiter, async (req, res) => {
    try {
      const cfg = await adminAuth.isConfigured();
      if (!cfg.configured) {
        res.status(409).json({
          error: 'Admin passcode is not configured yet. Complete initial setup first.',
        });
        return;
      }
      const { passcode } = (req.body ?? {}) as { passcode?: unknown };
      if (typeof passcode !== 'string' || !passcode.trim()) {
        res.status(400).json({ error: 'Passcode is required.' });
        return;
      }
      const token = await adminAuth.verifyLogin(passcode);
      if (!token) {
        res.status(401).json({ error: 'Invalid admin passcode.' });
        return;
      }
      res.json({
        authenticated: true,
        role: 'admin',
        token,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Login failed';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/auth/logout', authLimiter, (req, res) => {
    const token = adminAuth.extractBearerToken(req);
    adminAuth.revokeToken(token);
    res.json({ authenticated: false, role: null });
  });

  // Health check
  app.get('/api/health', readLimiter, (_req, res) => {
    res.json({
      status: 'ok',
      modelReady: activeModel !== null,
      modelId: activeModel?.modelId ?? null,
    });
  });

  // Dataset validation (ports ml/evaluation/validate_dataset.py)
  app.get('/api/dataset/validate', readLimiter, async (req, res) => {
    try {
      const datasetKey = req.query.dataset === 'synthetic' ? 'synthetic' : 'real';
      const report = await validateDataset(ROOT_DIR, datasetKey);
      res.json(report);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to validate dataset';
      res.status(500).json({ error: message });
    }
  });

  // Fetch recorded landmark samples (optionally filtered by label)
  app.get('/api/dataset/samples', readLimiter, async (req, res) => {
    try {
      const datasetKey = req.query.dataset === 'synthetic' ? 'synthetic' : 'real';
      const labelFilter = typeof req.query.label === 'string' ? req.query.label.trim() : '';
      const limit = Math.min(200, Math.max(1, Number(req.query.limit) || 24));
      const randomMode = req.query.random === 'true';

      const loaded = await loadDataset(ROOT_DIR, datasetKey);
      const filtered = labelFilter
        ? loaded.samples.filter((s) => s.label === labelFilter)
        : loaded.samples;

      let selected = filtered;
      if (randomMode && filtered.length > limit) {
        const picked: typeof filtered = [];
        const step = Math.max(1, Math.floor(filtered.length / limit));
        const offset = Math.floor(Math.random() * step);
        for (let i = offset; i < filtered.length && picked.length < limit; i += step) {
          picked.push(filtered[i]);
        }
        selected = picked;
      } else {
        selected = filtered.slice(-limit).reverse();
      }

      res.json({
        datasetKey,
        totalMatching: filtered.length,
        totalDataset: loaded.samples.length,
        samples: selected,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load samples';
      res.status(500).json({ error: message });
    }
  });

  // Append a newly captured hand landmark sample (Admin-protected + landmark sanity validation)
  app.post('/api/dataset/samples', writeLimiter, adminAuth.requireAdmin, async (req, res) => {
    try {
      const { label, features } = (req.body ?? {}) as { label?: unknown; features?: unknown };

      if (typeof label !== 'string' || !VALID_STAGE1_LABELS.has(label)) {
        res.status(400).json({ error: 'Invalid Stage 1 label.' });
        return;
      }

      if (
        !Array.isArray(features) ||
        features.length !== 63 ||
        !features.every((v) => typeof v === 'number' && Number.isFinite(v))
      ) {
        res.status(400).json({ error: 'Expected 63 finite numeric landmark coordinates.' });
        return;
      }

      const normCheck = validateAndNormalizeStage1Features(features);
      if (!normCheck.valid) {
        res.status(400).json({ error: `Rejected landmark sample: ${normCheck.reason}` });
        return;
      }

      const csvPath = path.join(ROOT_DIR, 'datasets', 'stage1_static', 'real_hand_landmarks.csv');
      const timestamp = new Date().toISOString();
      const headers = ['timestamp', 'label', ...REAL_FEATURE_COLUMNS];

      await appendCsvRow(csvPath, headers, [timestamp, label, ...features]);

      const loaded = await loadDataset(ROOT_DIR, 'real');
      const labelCount = loaded.samples.filter((s) => s.label === label).length;

      res.status(201).json({
        saved: true,
        timestamp,
        label,
        labelCount,
        totalSamples: loaded.samples.length,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to save sample';
      res.status(500).json({ error: message });
    }
  });

  // Model status & evaluation metrics
  app.get('/api/model/status', readLimiter, async (_req, res) => {
    try {
      const model = await ensureActiveModel();
      res.json(model.evaluation);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load model status';
      res.status(500).json({ error: message });
    }
  });

  // Train Random Forest model (Admin-protected + strict rate limit)
  app.post('/api/model/train', trainLimiter, adminAuth.requireAdmin, async (req, res) => {
    try {
      const body = (req.body ?? {}) as Partial<TrainRequestConfig>;
      const datasetKey = body.datasetKey === 'synthetic' ? 'synthetic' : 'real';
      const config: TrainRequestConfig = {
        datasetKey,
        nEstimators: Math.min(200, Math.max(10, Number(body.nEstimators) || 60)),
        maxDepth: Math.min(30, Math.max(4, Number(body.maxDepth) || 20)),
        minSamplesSplit: Math.min(20, Math.max(2, Number(body.minSamplesSplit) || 4)),
        testSize: Math.min(0.4, Math.max(0.1, Number(body.testSize) || 0.2)),
        classWeightBalanced: body.classWeightBalanced !== false,
      };

      const loaded = await loadDataset(ROOT_DIR, datasetKey);
      const model = trainRandomForest(loaded.samples, config);
      activeModel = model;

      res.json(model.evaluation);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Model training failed';
      res.status(500).json({ error: message });
    }
  });

  // Live single-frame landmark inference (Random Forest or Stage 1 ONNX)
  app.post('/api/predict', predictLimiter, async (req, res) => {
    try {
      const { features, engine } = (req.body ?? {}) as { features?: unknown; engine?: unknown };
      if (
        !Array.isArray(features) ||
        features.length !== 63 ||
        !features.every((v) => typeof v === 'number' && Number.isFinite(v))
      ) {
        res.status(400).json({ error: 'Expected 63 finite numeric landmark features.' });
        return;
      }

      if (engine === 'onnx') {
        const prediction = await onnxManager.predictStage1(features);
        res.json(prediction);
        return;
      }

      const model = await ensureActiveModel();
      const prediction = model.predictProba(features);
      res.json(prediction);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Inference error';
      res.status(isModelUnavailableError(message) ? 503 : 500).json({ error: message });
    }
  });

  // Backend ONNX status (Stage 1 MLP + Stage 2 ISL BiGRU)
  app.get('/api/onnx/status', readLimiter, async (_req, res) => {
    try {
      const status = await onnxManager.getStatus();
      res.json(status);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to inspect ONNX status';
      res.status(500).json({ error: message });
    }
  });

  // Backend ONNX Stage 1 inference
  app.post('/api/onnx/predict/stage1', predictLimiter, async (req, res) => {
    try {
      const { features } = (req.body ?? {}) as { features?: unknown };
      if (
        !Array.isArray(features) ||
        features.length !== 63 ||
        !features.every((v) => typeof v === 'number' && Number.isFinite(v))
      ) {
        res.status(400).json({ error: 'Expected 63 finite numeric landmark features.' });
        return;
      }
      const prediction = await onnxManager.predictStage1(features);
      res.json(prediction);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Stage 1 ONNX inference error';
      res.status(isModelUnavailableError(message) ? 503 : 500).json({ error: message });
    }
  });

  // Backend ONNX Stage 2 ISL sequence inference (1..48 frames of 225 features)
  app.post('/api/onnx/predict/stage2', predictLimiter, async (req, res) => {
    try {
      const { frames } = (req.body ?? {}) as { frames?: unknown };
      if (
        !Array.isArray(frames) ||
        frames.length === 0 ||
        !frames.every(
          (f) =>
            Array.isArray(f) &&
            f.length === 225 &&
            f.every((v) => typeof v === 'number' && Number.isFinite(v))
        )
      ) {
        res
          .status(400)
          .json({ error: 'Expected a non-empty array of 225-feature landmark frames.' });
        return;
      }
      const prediction = await onnxManager.predictStage2(frames as number[][]);
      res.json(prediction);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Stage 2 ONNX inference error';
      res.status(isModelUnavailableError(message) ? 503 : 500).json({ error: message });
    }
  });

  // All 20 labels inventory (datasets/all_20_labels.csv + real counts)
  app.get('/api/labels', readLimiter, async (_req, res) => {
    try {
      const labelsPath = path.join(ROOT_DIR, 'datasets', 'all_20_labels.csv');
      const { rows } = await readCsvFile(labelsPath);
      const realData = await loadDataset(ROOT_DIR, 'real');

      const counts = new Map<string, number>();
      for (const s of realData.samples) {
        counts.set(s.label, (counts.get(s.label) ?? 0) + 1);
      }

      const items: LabelInventoryItem[] = rows.map((row) => {
        const stage = (row[0] ?? '').trim();
        const label = (row[1] ?? '').trim();
        const dataStatus = (row[2] ?? '').trim();
        const recordedCount = counts.get(label) ?? 0;
        return {
          stage,
          label,
          dataStatus:
            stage === 'Stage 1' && recordedCount > 0
              ? `${recordedCount.toLocaleString()} real webcam samples recorded`
              : dataStatus,
          recordedCount,
        };
      });

      res.json({ labels: items });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to load label inventory';
      res.status(500).json({ error: message });
    }
  });

  // Stage 2 ISL video manifest
  app.get('/api/stage2/manifest', readLimiter, async (_req, res) => {
    try {
      const manifestPath = path.join(
        ROOT_DIR,
        'datasets',
        'stage2_isl',
        'isl_video_manifest_template.csv'
      );
      const { rows } = await readCsvFile(manifestPath);
      const entries: Stage2ManifestRow[] = rows
        .filter((r) => r.length >= 3 && r[0].trim() !== '')
        .map((r) => ({
          video_id: r[0] ?? '',
          signer_id: r[1] ?? '',
          label: r[2] ?? '',
          dominant_hand: (r[3] as Stage2ManifestRow['dominant_hand']) || 'right',
          fps: Number(r[4]) || 30,
          frame_count: Number(r[5]) || 0,
          video_path: r[6] ?? '',
          validation_status:
            (r[7] as Stage2ManifestRow['validation_status']) || 'pending',
          notes: r[8] ?? '',
        }));
      res.json({ entries });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to read Stage 2 manifest';
      res.status(500).json({ error: message });
    }
  });

  app.post('/api/stage2/manifest', writeLimiter, adminAuth.requireAdmin, async (req, res) => {
    try {
      const body = (req.body ?? {}) as Partial<Stage2ManifestRow>;
      const videoId = String(body.video_id ?? '').trim();
      const signerId = String(body.signer_id ?? '').trim();
      const label = String(body.label ?? '').trim();

      if (!videoId || !signerId || !label) {
        res.status(400).json({ error: 'video_id, signer_id, and label are required.' });
        return;
      }

      if (videoId.length > 64 || signerId.length > 64 || label.length > 80) {
        res.status(400).json({ error: 'Field length exceeds allowed limits.' });
        return;
      }

      const manifestPath = path.join(
        ROOT_DIR,
        'datasets',
        'stage2_isl',
        'isl_video_manifest_template.csv'
      );

      // Prevent duplicate video_id entries
      try {
        const existing = await readCsvFile(manifestPath);
        const duplicate = existing.rows.some(
          (r) => (r[0] ?? '').trim().toLowerCase() === videoId.toLowerCase()
        );
        if (duplicate) {
          res.status(409).json({
            error: `Video ID "${videoId}" already exists in isl_video_manifest_template.csv.`,
          });
          return;
        }
      } catch {
        // Manifest file might not exist yet; appendCsvRow creates it
      }

      const dominantHand =
        body.dominant_hand === 'left' || body.dominant_hand === 'both'
          ? body.dominant_hand
          : 'right';
      const fps = Math.max(1, Math.min(240, Number(body.fps) || 30));
      const frameCount = Math.max(1, Math.min(100000, Number(body.frame_count) || 90));
      const videoPath = String(
        body.video_path ?? `datasets/stage2_isl/videos/${videoId}.mp4`
      ).trim();
      const validationStatus =
        body.validation_status === 'reviewed' || body.validation_status === 'validated'
          ? body.validation_status
          : 'pending';
      const notes = String(body.notes ?? '').trim().slice(0, 500);

      const headers = [
        'video_id',
        'signer_id',
        'label',
        'dominant_hand',
        'fps',
        'frame_count',
        'video_path',
        'validation_status',
        'notes',
      ];

      await appendCsvRow(manifestPath, headers, [
        videoId,
        signerId,
        label,
        dominantHand,
        fps,
        frameCount,
        videoPath,
        validationStatus,
        notes,
      ]);

      res.status(201).json({
        entry: {
          video_id: videoId,
          signer_id: signerId,
          label,
          dominant_hand: dominantHand,
          fps,
          frame_count: frameCount,
          video_path: videoPath,
          validation_status: validationStatus,
          notes,
        },
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to append Stage 2 entry';
      res.status(500).json({ error: message });
    }
  });

  // CSV export endpoint (Admin-protected + strict dataset parameter validation + formula neutralization)
  app.get('/api/dataset/export', readLimiter, adminAuth.requireAdmin, async (req, res) => {
    try {
      const target = req.query.dataset === undefined ? 'real' : String(req.query.dataset);
      let filePath = '';
      let downloadName = '';

      if (target === 'real') {
        filePath = path.join(ROOT_DIR, 'datasets', 'stage1_static', 'real_hand_landmarks.csv');
        downloadName = 'real_hand_landmarks.csv';
      } else if (target === 'synthetic') {
        filePath = path.join(ROOT_DIR, 'datasets', 'stage1_static', 'synthetic_hand_landmarks.csv');
        downloadName = 'synthetic_hand_landmarks.csv';
      } else if (target === 'manifest') {
        filePath = path.join(ROOT_DIR, 'datasets', 'stage2_isl', 'isl_video_manifest_template.csv');
        downloadName = 'isl_video_manifest.csv';
      } else {
        res.status(400).json({
          error: 'Invalid dataset parameter. Expected "real", "synthetic", or "manifest".',
        });
        return;
      }

      const rawContent = await fs.readFile(filePath, 'utf-8');
      const parsed = parseCsvText(rawContent);
      const safeLines: string[] = [];
      if (parsed.headers.length > 0) {
        safeLines.push(parsed.headers.map(escapeCsvCell).join(','));
        for (const row of parsed.rows) {
          safeLines.push(row.map(escapeCsvCell).join(','));
        }
      }

      res.setHeader('Content-Type', 'text/csv; charset=utf-8');
      res.setHeader('Content-Disposition', `attachment; filename="${downloadName}"`);
      res.send(safeLines.join('\n') + (safeLines.length > 0 ? '\n' : ''));
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Export failed';
      res.status(500).json({ error: message });
    }
  });

  // Catch unknown /api/* endpoints as explicit 404 JSON rather than falling through to SPA HTML
  app.use('/api', (_req, res) => {
    res.status(404).json({
      success: false,
      error: 'API endpoint not found',
    });
  });

  if (IS_PROD) {
    const distDir = path.join(ROOT_DIR, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: false,
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`[SignBridge AI] Server running at http://0.0.0.0:${PORT}`);
    // Pre-train Random Forest on real dataset asynchronously so first request is instant
    ensureActiveModel().catch((err) => {
      console.error('[SignBridge AI] Initial model training failed:', err);
    });
    // Initialize ONNX Runtime sessions asynchronously
    onnxManager.ensureInitialized().catch((err) => {
      console.error('[SignBridge AI] ONNX initialization failed:', err);
    });
  });
}

startServer().catch((err) => {
  console.error('[SignBridge AI] Fatal startup error:', err);
  process.exit(1);
});
