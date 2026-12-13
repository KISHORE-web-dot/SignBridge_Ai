# SignBridge AI — Repair Log

**Baseline Checkpoint:** `e30973a` (`audit-baseline: pre-repair checkpoint`)  
**Scope:** Full-stack repair across ML robustness, API/auth security, accessibility, UX reliability, and essential demonstration workflows without rebuilding the architecture or altering datasets (`datasets/`) or model graphs (`public/models/*.onnx`).

---

## 1. Machine Learning Pipeline Repairs

### 1.1 Spatial Invariance, Normalization & Out-of-Distribution Rejection (`server/ml/randomForest.ts`, `src/types/signbridge.ts`)
- **Root Cause:** The in-process Random Forest previously trained and predicted on raw `[0, 1]` screen-space MediaPipe coordinates (`x0..z20`), causing sensitivity to hand translation and camera distance, and returning confident false predictions (`THUMB_DOWN` at ~50.7%) for degenerate/zero-vector inputs.
- **Repair:**
  - Added `validateAndNormalizeStage1Features(features)` using `normalizeStage1Landmarks()` (wrist landmark `idx 0` shifted to `(0, 0, 0)` and coordinates divided by palm span `distance(idx 0, idx 9)`).
  - Enforced OOD / malformed input rejection inside `predictProba()`: inputs with non-finite coordinates, `palmScale < 1e-4`, more than 5 zero-origin triples, or normalized magnitude `> 15.0` immediately return `predictedLabel: "UNKNOWN"` with `confidence: 0` and all class probabilities zeroed.
  - Added `splitStrategy`, `burstCount`, and `normalized` telemetry fields on `ModelEvaluation`.
- **Verification:** Shifted `ONE` (`+0.35x, -0.25y`) and scaled `TWO` (`0.55x`) both classify accurately (`ONE`, `TWO`), while all-zero and mostly-missing vectors return `UNKNOWN` (`confidence: 0`).

### 1.2 Temporal Burst-Grouped Data Splitting (`server/ml/randomForest.ts`)
- **Root Cause:** Stratified random sampling split continuous webcam frames (recorded seconds apart in `real_hand_landmarks.csv`) across both train and test folds, leaking near-identical poses and inflating apparent test accuracy (`99.30%`).
- **Repair:**
  - Added timestamp-aware burst grouping (`BURST_GAP_MS = 2000`) when samples contain ISO timestamps (79 distinct recording bursts across the 10 classes in `real_hand_landmarks.csv`).
  - Whole recording bursts are assigned atomically to either train or test splits (falling back to chronological-block hold-out for single-burst classes, and stratified splitting only for synthetic non-timestamped rows).
- **Verification:** Initial boot and manual retraining on `real_hand_landmarks.csv` (5,737 rows, 79 bursts) report `splitStrategy: "burst-grouped"`, `normalized: true`, `64.96%` unseen-burst test accuracy, and `64.37%` Macro F1 — an honest measure of cross-session generalization.

### 1.3 ONNX Runtime Restoration, Parity & Degenerate-Hand OOD Guard (`server/ml/onnxInference.ts`, `src/lib/onnxClient.ts`, `src/lib/onnxPreprocess.ts`)
- **Root Cause:** After uploading `public/models/stage1_hand_pose_mlp.onnx.data` and `public/models/stage2_isl_bigru.onnx.data`, `server/ml/onnxInference.ts` (`getStatus()`) still referenced removed `STAGE1_*`/`STAGE2_*` constants, and `normalizeStage1Landmarks()` fell back to `scale = 1.0` on all-zero vectors (causing Stage 1 ONNX to predict `THUMB_DOWN` at 70.1% confidence).
- **Repair & Verification:**
  - Updated `getStatus()` in `server/ml/onnxInference.ts` to use `ONNX_MODEL_FILES.*`.
  - Added `isStage1Degenerate()` in `src/lib/onnxPreprocess.ts` and guarded both `predictStage1()` (`ort-node`) and `predictStage1BrowserOnnx()` (`ort-web`) to return `UNKNOWN` (`confidence: 0`) for zeroed/collapsed landmarks (`palmScale < 1e-4 || spread < 1e-4`).
  - Verified both Stage 1 MLP (10 classes) and Stage 2 BiGRU (262 classes) load and run cleanly with numerical parity across Node (`onnxruntime-node`) and Headless Chromium (`onnxruntime-web`).
  - Fixed narrow mobile (`390x844`) horizontal overflow (`38px`) in `src/components/LiveRecognitionTab.tsx` and wrapped manifest header controls in `src/components/Stage2IslTab.tsx`.

---

## 2. Backend Security, Validation & Performance Repairs

### 2.1 Admin Authentication & Write Protection (`server/ml/security.ts`, `server.ts`, `.env.example`, `.gitignore`)
- **Root Cause:** Mutating endpoints (`POST /api/model/train`, `POST /api/dataset/samples`, `POST /api/stage2/manifest`) and CSV downloads (`GET /api/dataset/export`) had no authentication or rate limiting.
- **Repair:**
  - Created `AdminAuthManager` supporting `process.env.ADMIN_PASSCODE` override or one-time local admin passcode claiming (`POST /api/auth/setup`) stored as a salted `crypto.scrypt` hash in `.signbridge-admin.json` (`0600`, git-ignored).
  - Implemented HMAC-SHA256 Bearer session tokens stored strictly in server memory (12h TTL) and timing-safe comparison via `crypto.timingSafeEqual`.
  - Exposed `/api/auth/status`, `/api/auth/setup`, `/api/auth/login`, and `/api/auth/logout`.
  - Protected `POST /api/model/train`, `POST /api/dataset/samples`, `POST /api/stage2/manifest`, and `GET /api/dataset/export` with `adminAuth.requireAdmin`.

### 2.2 Rate Limiting, Security Headers & HTTP Semantics (`server.ts`)
- Added `createRateLimiter()` sliding-window buckets (`auth`: 15/min, `model-train`: 10/min, `dataset-write`: 120/min, `api-read`: 180/min, `predict`: 600/min) returning `429` JSON + `Retry-After`.
- Disabled `x-powered-by`, enabled `trust proxy`, and set `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and `Permissions-Policy: camera=(self), microphone=()`.
- Added strict validation on `POST /api/dataset/samples` (rejects degenerate/zero landmarks with `400`), `POST /api/stage2/manifest` (field bounds + `409` duplicate `video_id` conflict), and `GET /api/dataset/export` (`400` on invalid `?dataset=` parameter).
- Added catch-all `app.use('/api', ...)` returning explicit `404` JSON instead of `200 text/html`.

### 2.3 CSV Formula Injection Sanitization (`server/ml/csvUtils.ts`, `server.ts`)
- Added `sanitizeCsvString()` inside `escapeCsvCell()` neutralizing cells starting with `=`, `+`, `-`, `@`, `\t`, `\r` (and stripping control characters) while explicitly preserving valid negative floating-point numbers (`-0.05231`, `-1.5e-4`).
- Updated `GET /api/dataset/export` to parse and sanitize exported CSV rows cleanly on download.

### 2.4 Dataset Caching (`server/ml/validateDataset.ts`)
- Stored computed `ValidationReport` objects in `datasetCache` keyed by file `mtimeMs` + `size`, cutting repeated `/api/dataset/validate?dataset=real` response latency from `119.9 ms` (cold) to `22.0 ms` (cached).

---

## 3. Frontend Features, Auth UI, Viewport & Accessibility Repairs

### 3.1 Client Auth & API Integration (`src/lib/api.ts`, `src/components/AdminAccessBar.tsx`, `src/App.tsx`)
- Kept admin Bearer tokens strictly in JS memory (`setAdminToken`/`getAdminToken`, never `localStorage`/`sessionStorage`).
- Built `AdminAccessBar` for first-run passcode setup, admin unlock, and session lock directly inside `CollectDataTab`, `ValidateTrainTab`, and `Stage2IslTab`.

### 3.2 Uploaded Image Inference, Sentence Builder & Speech (`src/lib/handTracker.ts`, `src/lib/speech.ts`, `src/components/LiveRecognitionTab.tsx`, `src/components/Stage2IslTab.tsx`)
- Added `getImageHandLandmarker()` (`runningMode: 'IMAGE'`, GPU with CPU fallback) and `detectHandInImage()` in `src/lib/handTracker.ts`.
- Added **Upload Image** (`JPG`, `PNG`, `WebP`, <= 10 MB) as a third input mode in `LiveRecognitionTab`, with `HandViewport` aspect-ratio skeleton alignment and ObjectURL cleanup.
- Added **Sign-to-Sentence Builder** (manual `Add Sign`, confidence-gated `Auto-append`, token removal, `Undo`, `Clear`, `Copy`, `Speak`) in both Stage 1 (`LiveRecognitionTab`) and Stage 2 (`Stage2IslTab`).
- Added optional browser Web Speech API TTS readout toggle (`src/lib/speech.ts`, off by default, speaks stabilized pose transitions once without repeat spam, cancels cleanly on unmount).

### 3.3 Viewport, Error Surfacing, Stage Integrity & Accessibility (`src/components/HandViewport.tsx`, `src/App.tsx`, `src/components/Stage2IslTab.tsx`)
- Fixed `HandViewport` unmount `srcObject` cleanup and `mirrored` rendering in `'sample'` mode; added `'image'` mode canvas overlay.
- Surfaced `PoseLandmarker` initialization errors in `App.tsx` instead of swallowing rejections silently.
- Distinguished Stage 1's 10 static hand poses from Stage 2's 262-class ISL vocabulary across `App.tsx` and `Stage2IslTab.tsx` (explicitly badging starter candidate labels not in `models_metadata.json`'s 262 classes), and fixed manifest table keys to `${row.video_id}-${idx}`.
- Added debounced `aria-live="polite"` prediction announcers, `role="alert"` error banners, canvas `aria-label` attributes, and increased muted label opacity (`>= /75` on light paper and `>= /82` on dark pine surfaces).

---

## 4. Modified & Added Files (`git diff --stat e30973a`)

- **Modified (15):** `.env.example`, `.gitignore`, `server.ts`, `server/ml/csvUtils.ts`, `server/ml/randomForest.ts`, `server/ml/validateDataset.ts`, `src/App.tsx`, `src/components/CollectDataTab.tsx`, `src/components/HandViewport.tsx`, `src/components/LiveRecognitionTab.tsx`, `src/components/Stage2IslTab.tsx`, `src/components/ValidateTrainTab.tsx`, `src/lib/api.ts`, `src/lib/handTracker.ts`, `src/types/signbridge.ts`
- **Created (3):** `server/ml/security.ts`, `src/components/AdminAccessBar.tsx`, `src/lib/speech.ts`
- **Untouched:** All CSV files in `datasets/` and all model files in `public/models/`.
