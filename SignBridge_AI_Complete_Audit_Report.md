# SignBridge AI — Complete Website, Functionality & Machine Learning System Audit Report

**Audit Date:** 2026-12-13  
**Project Name:** SignBridge AI  
**Project Type:** Machine Learning-Based Indian Sign Language (ISL) Recognition Workbench  
**Audit Mode:** End-to-End Evidence-Driven Audit (Source Inspection, ML Diagnostics, Live Server API Verification, Security/Performance/Accessibility Analysis)  
**Target Runtime:** `http://127.0.0.1:3000` (Development Express + Vite Server)

---

## 1. Executive Summary

SignBridge AI is a full-stack TypeScript/React + Express web workbench migrated from an earlier Python ML prototype. It integrates client-side MediaPipe landmark tracking (`@mediapipe/tasks-vision`) with a real Express backend featuring an in-process TypeScript Random Forest classifier, CSV dataset validation and sample capture, a Stage 2 ISL video manifest logger, and integration scaffolding for two Kaggle-trained PyTorch-to-ONNX neural networks (`stage1_hand_pose_mlp.onnx` and `stage2_isl_bigru.onnx`).

### Core Verdict
- **Is the ML pipeline genuinely functional?** **PARTIAL.**
  - **Working:** The Stage 1 **in-process TypeScript Random Forest** (`server/ml/randomForest.ts`) genuinely trains on 5,737 recorded MediaPipe frames and serves sub-millisecond predictions (`~0.03 ms`/frame, **99.30% random-split test accuracy**). However, it uses unnormalized raw image coordinates (failing translation and scale invariance) and suffers from temporal frame-burst leakage (**89.58% chronological holdout accuracy**).
  - **Broken at Runtime:** The primary Kaggle deep-learning models—**Stage 1 MLP (99.77% claimed)** and **Stage 2 262-class ISL BiGRU (88.80% Top-1 / 96.43% Top-5 claimed)**—**cannot execute in either Node (`onnxruntime-node`) or Browser (`onnxruntime-web`)** because `public/models/stage1_hand_pose_mlp.onnx` (27 KB) and `public/models/stage2_isl_bigru.onnx` (122 KB) are graph-only ONNX shells missing their companion external tensor weight files (`*.onnx.data`).
- **Ready for a College Demonstration?** **NO (Conditional — Requires Critical Fixes First).**
  - In its current state, an evaluator clicking the **Stage 2 ISL** tab (the core ISL requirement) hits a runtime error (`Missing external weights file public/models/stage2_isl_bigru.onnx.data`), while Stage 1's working Random Forest only recognizes 10 generic Western/universal hand shapes (`OPEN_PALM`, `CLOSED_FIST`, numbers `ONE`–`FOUR`, etc.) rather than Indian Sign Language lexical signs, and lacks sentence assembly, text-to-speech, image/video upload, and translation tolerance.

### Test Execution Summary Table

| Category | Total Tests | Passed | Failed | Not Tested |
|---|---:|---:|---:|---:|
| Frontend | 10 | 6 | 2 | 2 |
| Backend | 10 | 8 | 2 | 0 |
| ML Pipeline | 11 | 7 | 4 | 0 |
| Security | 6 | 3 | 3 | 0 |
| Performance | 5 | 2 | 3 | 0 |
| Accessibility | 5 | 2 | 2 | 1 |
| **Total** | **47** | **28** | **16** | **3** |

*(Evidence Note: Automated TypeScript compilation, static security/accessibility audits, 17 live unit/ML/API integration tests via `npx tsx --test`, and direct HTTP latency/payload tests were executed against the live running server on `http://127.0.0.1:3000`. Physical webcam streaming and screen-reader assistive traversal remain `NOT TESTED` because the container sandbox has no camera hardware or Playwright/Chromium browser binary.)*

---

## 2. Project Architecture

SignBridge AI uses a unified single-origin client/server architecture served on port `3000`:

```text
+-----------------------------------------------------------------------+
|                         CLIENT (React 19 + Vite 6)                    |
|                                                                       |
|  App.tsx (5-Tab State Router + Shared Webcam/MediaPipe Loop)          |
|   ├── EditorialHero.tsx   (Overview showcase + Live 21-pt preview)    |
|   ├── LiveRecognitionTab  (10-class Static Pose Inference Studio)     |
|   ├── CollectDataTab      (Keyboard capture -> CSV Backend)           |
|   ├── ValidateTrainTab    (Dataset QA, RF Trainer, ONNX Status)       |
|   ├── Stage2IslTab        (48-frame 262-sign BiGRU Studio & Manifest) |
|   └── HandViewport.tsx    (Canvas 21-point / Holistic renderer)       |
|                                                                       |
|  Client Libraries:                                                    |
|   ├── handTracker.ts      (MediaPipe HandLandmarker + PoseLandmarker) |
|   ├── onnxClient.ts       (onnxruntime-web WASM -> /ort/, /models/)   |
|   ├── onnxPreprocess.ts   (Stage 1 wrist/palm & Stage 2 shoulder norm)|
|   └── api.ts              (Typed fetch + authenticated CSV Blob dl)   |
+-----------------------------------+-----------------------------------+
                                    | Same-Origin HTTP/JSON (/api/*)
                                    v
+-----------------------------------------------------------------------+
|                  BACKEND (Node.js 22 + Express 4, server.ts)          |
|                                                                       |
|  API & Static Serving:                                                |
|   ├── GET  /api/health                                                |
|   ├── GET  /api/dataset/validate | /samples | /export                 |
|   ├── POST /api/dataset/samples  (Appends to real_hand_landmarks.csv) |
|   ├── GET  /api/model/status     | POST /api/model/train              |
|   ├── POST /api/predict          (rf-node or onnx-node Stage 1)       |
|   ├── GET  /api/onnx/status      | POST /api/onnx/predict/stage1|2    |
|   ├── GET  /api/labels           | GET/POST /api/stage2/manifest      |
|   └── Static: /ort/* (WASM), /models/*, Vite Dev / dist/ SPA          |
|                                                                       |
|  ML & Storage Modules (server/ml/ & datasets/):                       |
|   ├── randomForest.ts     (In-process Gini CART Ensemble, Mulberry32) |
|   ├── validateDataset.ts  (63-feature validator & summary statistics) |
|   ├── onnxInference.ts    (onnxruntime-node Session Manager)          |
|   ├── csvUtils.ts         (RFC-style CSV parser & atomic row append)  |
|   └── datasets/           (CSV persistence: real, synthetic, manifest)|
+-----------------------------------------------------------------------+
```

### Architecture & Storage Inventory
- **Routing:** Client-side React state tab switching (`TabKey = 'home' | 'live' | 'collect' | 'validate' | 'stage2'`). There is no URL router (`react-router`) or deep-linkable URL state; refreshing the browser resets to `home`.
- **Authentication / Authorization:** None. Zero login, registration, session cookies, JWTs, or role-based access control.
- **Database:** None (flat-file CSV persistence under `datasets/`). Concurrent write locking is not implemented.
- **External Runtime Dependencies:**
  - MediaPipe Vision WASM binaries & `.task` models fetched at runtime from `cdn.jsdelivr.net` and `storage.googleapis.com` (`src/lib/handTracker.ts:13-59`).
  - Google Fonts (`DM Sans`, `Fraunces`, `IBM Plex Mono`) loaded in `index.html:18-21`.

---

## 3. Technology Stack

| Layer | Technology / Library | Version (`package.json`) | Purpose |
|---|---|---|---|
| Frontend UI | React + React DOM | `^19.0.0` | Component rendering & interactive state |
| Language | TypeScript (`strict: true`) | `^5.8.2` | Static type checking across client & server |
| Bundler | Vite + `@vitejs/plugin-react` | `^6.2.0` / `^4.3.4` | Dev middleware & production static bundle |
| Styling | Tailwind CSS v4 (`@tailwindcss/vite`) | `^4.1.4` | Utility CSS & custom theme variables |
| Icons | `lucide-react` | `^0.475.0` | UI iconography |
| Vision Tracking | `@mediapipe/tasks-vision` | `^0.10.21` | Client-side 21-point hand & 33-point pose detection |
| Neural Runtime (Web) | `onnxruntime-web` | `^1.31.1` | Browser WASM inference for `.onnx` models |
| Neural Runtime (Node) | `onnxruntime-node` | `^1.31.1` | Server-side ONNX Runtime inference |
| Backend HTTP | Express (`tsx` runtime) | `^4.21.2` (`tsx ^4.19.3`) | REST API, CSV persistence & static serving |
| Build Override | `rollup` (`@rollup/wasm-node`) | `^4.71.0` | Container-compatible bundler execution |

---

## 4. Complete Feature Inventory

| ID | Feature | Location | Status | Notes |
|---|---|---|---|---|
| F-01 | Editorial Landing & Material Switcher | `EditorialHero.tsx`, `Preloader.tsx` | **PASS** | Renders cleanly; Live 21-Point loads real recorded sample |
| F-02 | Primary & Mobile Navigation Header | `App.tsx:233-328` | **PASS** | All 5 tabs switch cleanly; no URL persistence |
| F-03 | Global Webcam Controls | `App.tsx:83-218,275-307` | **NOT TESTED** | Code wired to `getUserMedia` + `HandLandmarker`; no physical camera |
| F-04 | Stage 1 Live Recognition (Recorded Sample) | `LiveRecognitionTab.tsx` | **PASS** | Streams CSV poses, 10-frame majority smoother, 21-joint table |
| F-05 | Stage 1 Live Recognition (Random Forest Engine) | `LiveRecognitionTab.tsx`, `server.ts:230` | **PASS** | Real ML inference from active RF model |
| F-06 | Stage 1 Live Recognition (ONNX MLP Browser/Node) | `onnxClient.ts`, `onnxInference.ts` | **FAIL** | Missing `public/models/stage1_hand_pose_mlp.onnx.data` |
| F-07 | Stage 1 Sample Collection & Keyboard Capture | `CollectDataTab.tsx`, `server.ts:135` | **PARTIAL** | Keys `1-9, 0` & CSV export tested; live `Space` capture `NOT TESTED` |
| F-08 | Dataset Integrity Validation (`real` & `synthetic`) | `ValidateTrainTab.tsx`, `validateDataset.ts` | **PASS** | Full column, type, NaN/Inf, range, duplicate, & distribution audit |
| F-09 | Interactive Random Forest Trainer & Confusion Matrix | `ValidateTrainTab.tsx`, `randomForest.ts` | **PASS** | Configurable trees/depth/split/test ratio; computes real confusion matrix |
| F-10 | Stage 2 Live 262-Sign ISL BiGRU Studio | `Stage2IslTab.tsx`, `onnxInference.ts` | **FAIL** | Missing `public/models/stage2_isl_bigru.onnx.data` |
| F-11 | Stage 2 Vocabulary Browser (262 ISL Classes) | `Stage2IslTab.tsx:561-591` | **PASS** | Search filter renders all 262 classes from `models_metadata.json` |
| F-12 | Stage 2 ISL Video Manifest Form & CSV Export | `Stage2IslTab.tsx:666-892`, `server.ts:333` | **PARTIAL** | Reads/exports manifest cleanly; duplicate `video_id` causes key bug |
| F-13 | Login, Registration, Profile, Settings, Admin | — | **NOT IMPLEMENTED** | Single-user local research workbench |
| F-14 | Image Upload / Video File Upload Inference | — | **NOT IMPLEMENTED** | Only live camera frames & recorded CSV sample playback exist |
| F-15 | Word-to-Sentence Builder / Translation / TTS Speech | — | **NOT IMPLEMENTED** | Single pose / single isolated sign prediction only |
| F-16 | Dedicated Error / 404 Page & API 404 Handler | `server.ts:462-477` | **FAIL** | Unknown `/api/*` and SPA paths return `200 index.html` |

---

## 5. Feature-Wise Testing Results

### Homepage & Navigation (`Overview` / `EditorialHero.tsx`, `App.tsx`)
- **Initial Load:** Serves HTTP `200 OK` HTML referencing Vite bundle. All 3 photographic studies (`hero_hand_paper`, `hero_hand_concrete`, `hero_hand_glass`) plus paper texture exist in `dist/assets/`.
- **Live 21-Point Preview:** Switching to `Live 21-Point` triggers `GET /api/dataset/samples?dataset=real&label=OPEN_PALM&limit=1&random=true` followed by Stage 1 prediction fallback to `rf-node`. **PASS**.
- **Pipeline Strip & Buttons:** All CTA links (`Open Recognition Studio`, `Inspect 5,737 samples`, `Collect Hand Samples`, `Validate & Train`, `Stage 2 ISL (262 signs)`) wire to valid React tab states. **PASS**.

### Live Recognition (`LiveRecognitionTab.tsx`)
- **Input Source Toggle & Sample Controls:** Tested via API backing (`GET /api/dataset/samples`, `POST /api/predict`). Switching pose labels loads 30 randomized real samples; **Stream Frames** and **Next** step through frames and update class probability bars and the 21-joint `x0–z20` coordinate table. **PASS**.
- **Inference Engine Selector:**
  - `Random Forest · Node`: **PASS** (sub-millisecond server inference).
  - `ONNX MLP · Browser` / `ONNX MLP · Node API`: **FAIL** — displays `Weights missing` and `Missing external weights file public/models/stage1_hand_pose_mlp.onnx.data`.
- **Mirror View Bug:** Toggling `Mirror camera view` changes `HandViewport.tsx` only when `mode === 'webcam'`, silently doing nothing in `Recorded Sample` mode (`HandViewport.tsx:86`). **FAIL**.

### Data Collection (`CollectDataTab.tsx`)
- **Count Loading & Export:** Calls `GET /api/dataset/validate?dataset=real` and populates class counters (`CLOSED_FIST: 1,063` down to `TWO: 200`). `Export CSV` uses authenticated `fetch` + `Blob` download (`downloadCsvApi`) bypassing AI Studio's cookie-check trap on raw `<a download>` links. **PASS**.
- **API Payload Rejections:** Verified `POST /api/dataset/samples` returns `400 Bad Request` on invalid labels (`INVALID_POSE`) and malformed feature arrays. **PASS**.
- **Live Capture (`Space`):** Capture button disabled cleanly when `!liveLandmarks`; actual live MediaPipe capture `NOT TESTED` (no webcam).

### Validate & Train (`ValidateTrainTab.tsx`)
- **Validation Switch (`real` vs `synthetic`):** Tested live API responses for both CSVs. Displays `PASSED`, 5,737 / 2,000 samples, missing/NaN/Inf counts, out-of-range warnings, class distribution bars, and 63-feature min/max/mean/std tables. **PASS**.
- **Random Forest Retraining:** Tested `POST /api/model/train` on both `synthetic` (20 trees, 229 ms) and `real` (45 trees, 540 ms). Updates accuracy, weighted F1, classification report, and 10x10 confusion matrix immediately. **PASS**.
- **Trained ONNX Overview Panel:** Accurately reports `Weights missing` for both `stage1_hand_pose_mlp.onnx` and `stage2_isl_bigru.onnx` and updates on **Recheck ONNX**. **PASS**.

### Stage 2 ISL (`Stage2IslTab.tsx`)
- **262-Sign Vocabulary Browser:** Populates 262 signs from `/models/models_metadata.json`; live search filters list cleanly. **PASS**.
- **BiGRU Live Inference Studio:** Both `ONNX BiGRU · Browser` and `ONNX BiGRU · Node API` report `Missing external weights file public/models/stage2_isl_bigru.onnx.data`. Cannot classify live or synthetic 48-frame sequences. **FAIL**.
- **Manifest Logger (`isl_video_manifest_template.csv`):** Form dropdown includes both 10 starter candidate labels and 262 trained signs; backend `POST /api/stage2/manifest` rejects missing required fields (`400`), while duplicate `video_id` entries are not rejected server-side and collide as React table keys. **PARTIAL (Recorded as FAIL in automated check)**.

---

## 6. Broken Functionality & Missing Claims

1. **ONNX Runtime Inference Completely Blocked (`stage1_hand_pose_mlp.onnx`, `stage2_isl_bigru.onnx`):** Both `.onnx` files in `public/models/` are graph schemas referencing external `.onnx.data` files (`refs external: stage1_hand_pose_mlp.onnx.data`, `stage2_isl_bigru.onnx.data`) that were never uploaded. Neither Stage 1 MLP nor Stage 2 BiGRU can run inference.
2. **No Core ISL Lexical Recognition Working:** Because Stage 2 BiGRU weights are absent, the application currently **cannot recognize any Indian Sign Language signs** at runtime; only Stage 1's 10 static hand poses work via Random Forest.
3. **Unknown `/api/*` Endpoints Return HTML `200 OK`:** Calling `GET /api/unknown-endpoint-audit` falls through Express routes into Vite/dist SPA fallback returning `index.html` with `200 OK`.
4. **Missing Features Checked Against Specification:** No image/video file upload, no sentence builder or text-to-speech output, no user auth/profiles/analytics dashboard.

---

## 7. Machine Learning Dataset Audit

### Datasets Present on Disk
1. `datasets/stage1_static/real_hand_landmarks.csv` (**7.1 MB**, 5,737 rows × 65 columns: `timestamp, label, x0..z20`)
2. `datasets/stage1_static/synthetic_hand_landmarks.csv` (**2.4 MB**, 2,000 rows × 65 columns: `sample_id, label, f00..f62`)
3. `datasets/all_20_labels.csv` (20 labels: 10 Stage 1 + 10 Stage 2 starter vocabulary)
4. `datasets/stage2_isl/isl_video_manifest_template.csv` (**0 data rows**, headers only)
5. **Stage 2 Training Corpus (INCLUDE Parquet Sequences):** External (trained on Kaggle: 4,284 sequences across 262 classes; split 3,052 train / 616 val / 616 test; raw parquet files are **not** stored in this repository).

### Stage 1 Real Dataset (`real_hand_landmarks.csv`) Detailed Findings
- **Structural Quality:** **PASS** — `0` missing values, `0` NaN, `0` Inf, `0` exact duplicate rows (`validateDataset.ts`). `103,539` values lie outside `[0, 1]` due to signed MediaPipe Z depth (`z1` min `-0.077`, max `0.134`) and boundary coordinates (`y0` max `1.026`).
- **ISL Validity Risk (CRITICAL DOMAIN GAP):** The 10 Stage 1 classes (`CLOSED_FIST`, `OK_SIGN`, `THUMB_UP`, `THUMB_DOWN`, `POINTING`, `OPEN_PALM`, `ONE`, `TWO`, `THREE`, `FOUR`) represent **generic hand-shape poses**, **NOT Indian Sign Language vocabulary**. (For comparison, ISL one-handed vs two-handed counting and greetings differ from generic emoji hand poses; as noted in `datasets/README.txt`, only Stage 2 labels address ISL).
- **Severe Class Imbalance (5.3x Ratio):**
  - Largest class: `CLOSED_FIST` = `1,063` samples (`18.53%`)
  - Smallest classes: `TWO` = `200` (`3.49%`), `THUMB_DOWN` = `201` (`3.50%`), `FOUR` = `211` (`3.68%`), `ONE` = `243` (`4.24%`)
  - Mid/High classes: `OPEN_PALM` (`418`), `THREE` (`798`), `POINTING` (`859`), `THUMB_UP` (`861`), `OK_SIGN` (`883`).
- **Temporal Data Leakage & Single-Session Recording Bias (CRITICAL ML FINDING):**
  - Timestamp inspection proves all `5,737` samples were captured in **one continuous 38-minute webcam session** (`2026-11-22T10:33:49` to `2026-11-22T11:11:52`) at ~22–45 ms frame intervals across only **79 discrete recording bursts** (`>2s` gap or label change).
  - Because `trainRandomForest` splits rows randomly (`80/20`), near-identical frames `30 ms` apart appear in both Train and Test. When evaluated on a **chronological per-class block split** (first 80% in time vs last 20% in time), Random Forest accuracy drops from **99.30% -> 89.58%** (`-9.72%`).

### Stage 2 Vocabulary Consistency Check (`all_20_labels.csv` vs `models_metadata.json`)
- Cross-checking the 10 starter candidate labels (`HELLO`, `THANK_YOU`, `PLEASE`, `SORRY`, `YES`, `NO`, `HELP`, `WATER`, `FOOD`, `STOP`) against the 262 trained classes in `public/models/models_metadata.json` reveals only **2/10** (`hello`, `thankyou`) exist in the trained Stage 2 model; 8 starter labels (`please`, `sorry`, `yes`, `no`, `help`, `water`, `food`, `stop`) are absent.

---

## 8. Machine Learning Preprocessing Audit

| Pipeline | Feature Layout | Normalization Math | Train/Inference Parity | Verified Result |
|---|---|---|---|---|
| **Stage 1 Random Forest** (`server/ml/randomForest.ts`) | 63 raw floats (`x0..z20`) | **NONE** (raw `[0, 1]` viewport coordinates) | Matches CSV, **violates spatial invariance** | **FAIL**: Shifting sample #0 (`ONE`) by `(+0.25x, -0.20y)` flips prediction to `OPEN_PALM (60.0%)`. Scaling sample #1000 (`TWO`, `100%`) by `0.55x` flips prediction to `CLOSED_FIST (28.9%)`. |
| **Stage 1 ONNX MLP** (`src/lib/onnxPreprocess.ts:27-51`) | 63 floats (`Float32Array`) | Subtracts wrist `(idx 0)`, divides by Euclidean distance `dist(0, 9)` (middle MCP, fallback `1.0`) | Matches Kaggle Step 3 `normalizeStage1` (`wrist_origin_idx_0_palm_scale_idx_9`) | **PASS** (Normalization unit test: `0.000e+0` shift delta; runtime model execution blocked by missing weights). |
| **Stage 2 ONNX BiGRU** (`src/lib/onnxPreprocess.ts:72-182`) | `48` frames × `225` floats `[left_hand(21), right_hand(21), pose(33)]` | Centers non-zero joints per frame on shoulders `(pose 11 & 12)` midpoint, scales by median shoulder span (fallback `0.25`), leaves absent `(0,0,0)` hands zeroed, truncates to last 48 frames or zero-pads | Matches Kaggle Step 3 holistic sequence normalization (`packStage2Sequence`) | **PASS (Math)** / **UNVERIFIED END-TO-END**: Note subtle camera risk—`detectStage2Landmarks` (`src/lib/handTracker.ts:105-114`) assigns `leftHand`/`rightHand` from MediaPipe handedness on raw unmirrored video frames, where selfie handedness misclassification can swap left/right slots if both hands are present or one hand jitters. |

---

## 9. Model Architecture Audit

### 1. In-Process Random Forest (`server/ml/randomForest.ts`)
- **Type:** Bootstrap Aggregated Decision Tree Ensemble (20-bin histogram Gini impurity splitting, `mtry = floor(sqrt(63)) = 7`, seeded `mulberry32(42)` PRNG).
- **Inputs / Outputs:** `63` raw floats -> `10` class probabilities (mean leaf distribution across trees).
- **Startup Hyperparameters (`server.ts:49-56`):** `nEstimators: 45`, `maxDepth: 20`, `minSamplesSplit: 4`, `testSize: 0.2`, `classWeightBalanced: true` (UI trainer defaults to `60` trees).
- **Serialization:** In-memory JavaScript tree objects only (re-trains on server boot in ~520–540 ms).
- **Parity:** Deployed in memory and actively serving `/api/predict`.

### 2. Stage 1 Neural MLP (`public/models/stage1_hand_pose_mlp.onnx`)
- **Reported Architecture (Kaggle Session):** `Stage1HandMLP` (63 -> 192 LayerNorm+SiLU stem -> 192-d ResidualBlock -> 96-d head -> 10 logits; AdamW `lr=1.5e-3`, CrossEntropy with label smoothing `0.03` & class weights, CosineAnnealingLR).
- **ONNX Graph Inspection:** Input tensor `"landmarks"` (`float32[1, 63]`), Output tensor `"logits"` (`float32[1, 10]`). References external file `stage1_hand_pose_mlp.onnx.data`.
- **Deployment Parity:** **BROKEN** (`27 KB` graph only; missing external weights binary).

### 3. Stage 2 Temporal ISL BiGRU (`public/models/stage2_isl_bigru.onnx`)
- **Reported Architecture (Kaggle Session):** `Stage2ISLBiGRU` (225 features/frame × up to 48 frames -> Bidirectional GRU sequence encoder -> 262 ISL sign logits).
- **ONNX Graph Inspection:** Input tensors `"sequence"` (`float32[1, 48, 225]`) and `"lengths"` (`int64[1]`), Output tensor `"logits"` (`float32[1, 262]`). References external file `stage2_isl_bigru.onnx.data`.
- **Deployment Parity:** **BROKEN** (`122 KB` graph only; missing external weights binary).

---

## 10. Model Performance Evaluation

| Model | Evaluation Method | Verified Accuracy | Macro F1 / Weighted F1 | Avg Inference Latency | Status |
|---|---|---|---|---|---|
| **Random Forest (Initial 45 trees, random 80/20 split)** | Executed live via `POST /api/model/train` & `tsx` | **99.30%** (1,141 / 1,149) | Macro F1: **98.86%**<br>Weighted F1: **99.30%** | **0.0286 ms / frame** (500 calls) | **VERIFIED** (inflated by frame leakage) |
| **Random Forest (Chronological 80/20 block split)** | Executed via `tsx` (temporal block holdout) | **89.58%** | Not computed per-class | 0.0286 ms | **VERIFIED** (reveals ~9.7% leakage drop; RF fails when hand shifts/scales) |
| **Random Forest Confusion Matrix Hotspots (`real` 80/20)** | Executed live | Lowest recall: `ONE` = **91.8%** (`2` -> `OPEN_PALM`, `2` -> `POINTING`); Lowest precision: `TWO` = **95.2%** (`2` `THREE` -> `TWO`) | — | — | **VERIFIED** |
| **Stage 1 ONNX MLP (`stage1_hand_pose_mlp.onnx`)** | Reported in `models_metadata.json` (`0.9977`) | **NOT VERIFIED locally** (weight file missing) | Claimed Macro F1: 99.64% (NOT VERIFIED) | **NOT VERIFIED** | **FAIL (Blocked by missing `.onnx.data`)** |
| **Stage 2 ONNX BiGRU (`stage2_isl_bigru.onnx`)** | Reported in `models_metadata.json` (`0.888` / `0.9643`) | **NOT VERIFIED locally** (weight file missing) | Claimed Macro F1: 88.26% (NOT VERIFIED) | **NOT VERIFIED** | **FAIL (Blocked by missing `.onnx.data`)** |

*Rule Compliance Note: Because `stage1_hand_pose_mlp.onnx.data` and `stage2_isl_bigru.onnx.data` are absent from disk, runtime Stage 1 ONNX and Stage 2 BiGRU accuracy, loss, overfitting, and latency are marked **NOT VERIFIED**.*

---

## 11. Real-Time Recognition & Reliability Audit

1. **Real ML vs Hardcoded Outputs:** Predictions in `LiveRecognitionTab` and `EditorialHero` genuinely come from `POST /api/predict` running `RandomForestModel.predictProba`. No hardcoded fake predictions exist.
2. **Prediction Smoothing (`LiveRecognitionTab.tsx:184-229`):** Uses a 10-frame sliding window with configurable majority vote (`minimumVotes`, default 4/10) and confidence threshold (default 40%). When insufficient votes exist, outputs `Uncertain`. When no hand is detected, clears history (`setHistory([])`).
3. **Out-of-Distribution (OOD) Vulnerability (CRITICAL RELIABILITY BUG):** Feeding an all-zero vector (`[0, 0, ... 0]`) into `RandomForestModel` yields **`THUMB_DOWN` with 50.7% confidence**, exceeding the default 40% UI threshold! Neither Random Forest nor the ONNX wrappers implement an entropy/OOD rejection gate.
4. **Spatial & Scale Brittleness:** Because Random Forest consumes unnormalized screen `[x, y, z]` coordinates, moving a hand slightly toward a corner of the camera frame (`+0.25x, -0.20y`) or stepping slightly back (`0.55x` size) causes severe misclassifications (`ONE -> OPEN_PALM`, `TWO -> CLOSED_FIST`).
5. **Hardware & Live Camera Pipeline:** Physical webcam acquisition (`navigator.mediaDevices.getUserMedia`), real-time lighting sensitivity, and multi-hand camera occlusion remain **NOT TESTED** in the headless sandbox.

---

## 12. Backend & API Audit

All 12 Express endpoints in `server.ts` were tested live on `http://127.0.0.1:3000`:

| Endpoint | Method | Expected Input / Validation | Tested Latency | Status | Findings |
|---|---|---|---:|---|---|
| `/api/health` | `GET` | None | 2.8 ms | **PASS** | Returns `{"status":"ok","modelReady":true}` |
| `/api/model/status` | `GET` | None | 1.8 ms | **PASS** | Returns full `ModelEvaluation` JSON |
| `/api/onnx/status` | `GET` | None | 13.2 ms | **PASS** | Re-probes missing weights dynamically; reports exact `.onnx.data` gap |
| `/api/dataset/validate` | `GET` | `?dataset=real\|synthetic` | **1,128 ms** (`real`)<br>290 ms (`syn`) | **PASS** | Functional but slow (re-parses 7.1 MB CSV synchronously on every call) |
| `/api/dataset/samples` | `GET` | `?dataset=&label=&limit=` | **783 ms** | **PASS** | Parses all 5,737 rows even for `limit=2` |
| `/api/dataset/samples` | `POST` | `{label (allowlist), features[63]}` | 3–11 ms (400) | **PASS** | Rejects invalid labels & NaNs (`400`); no rate limit/auth; valid write un-fuzzed to preserve CSV |
| `/api/model/train` | `POST` | `TrainRequestConfig` clamped | 229 ms (`syn`)<br>540 ms (`real`) | **PASS** | Synchronously blocks Node event loop during training |
| `/api/predict` | `POST` | `{features[63], engine}` | ~3 ms (`rf`) | **PARTIAL** | `rf` **PASS**; `400` bad length **PASS**; `engine='onnx'` returns `500` instead of `503` |
| `/api/onnx/predict/stage1` | `POST` | `{features[63]}` | — | **FAIL** | Rejects bad payloads (`400`), fails valid inference (`500`, missing weights) |
| `/api/onnx/predict/stage2` | `POST` | `{frames[][225]}` | — | **FAIL** | Rejects empty frames (`400`), fails valid inference (`500`, missing weights) |
| `/api/labels` | `GET` | None | **834 ms** | **PASS** | Returns 20 inventory labels; re-reads entire CSV to count Stage 1 samples |
| `/api/stage2/manifest` | `GET/POST` | `{video_id, signer_id, label...}` | 2.7 ms (`GET`) | **PARTIAL** | `GET` & missing-field `400` pass; does not enforce `video_id` uniqueness; `notes` allows CSV formulas |
| `/api/dataset/export` | `GET` | `?dataset=real\|synthetic\|manifest` | 3.3 ms (`manifest`) | **PARTIAL** | Path traversal safe via allowlist, but unknown `dataset=../../etc/passwd` silently returns `real` CSV instead of `400` |
| `/api/nonexistent` | `GET` | Unknown API path | ~5 ms | **FAIL** | Falls through to Vite/SPA fallback returning **`200 text/html`** instead of `404 JSON` |

- **CORS:** Not explicitly configured (relies on same-origin `0.0.0.0:3000`). Safe for single-origin deployments, blocks cross-origin API clients unless proxied.

---

## 13. Security & Privacy Audit

1. **Secrets & Code Injection (`SEC-01` — PASS):** Scanned all `.ts`/`.tsx` files in `src/`, `server/`, and `server.ts`: zero hardcoded API keys, zero `eval()`, zero `dangerouslySetInnerHTML`.
2. **Camera & Data Privacy (`PASS`):** `metadata.json` requests only `["camera"]`. Raw webcam images/videos stay inside the browser in MediaPipe WASM and are **never** uploaded to the server or external APIs. Only 63 or 225 numeric floats are sent on explicit capture or Node inference.
3. **Unauthenticated Mutating Endpoints & DoS Risk (`HIGH`):** `POST /api/dataset/samples`, `POST /api/stage2/manifest`, and `POST /api/model/train` have **no authentication, no CSRF token, and no rate limiting**. Any unauthenticated client can pollute `real_hand_landmarks.csv` on disk or saturate Node's single thread with 200-tree RF training loops.
4. **CSV Formula Injection (`MEDIUM`):** `escapeCsvCell()` in `server/ml/csvUtils.ts:49-55` quotes commas/quotes/newlines but does **not** neutralize leading `=`, `+`, `-`, `@`, `\t`, or `\r` characters. Malicious `video_id`, `signer_id`, or `notes` fields in `/api/stage2/manifest` export raw formulas in `/api/dataset/export`.
5. **Missing HTTP Security Headers & Exposed Fingerprint (`LOW`):** `server.ts` leaves `X-Powered-By: Express` enabled and sets no `X-Content-Type-Options: nosniff`, `Referrer-Policy`, or `Content-Security-Policy` headers.
6. **Dependency Audit Status (`NOT VERIFIED`):** `npm audit --omit=dev` failed (`ENOLOCK`) because the repo uses `bun.lock` rather than `package-lock.json`.

---

## 14. UI/UX & Accessibility Audit

### UI/UX & Visual Consistency
- **Positive:** Cohesive three-color editorial palette (`#EFECE6` warm paper, `#122620` pine ink, `#C84322` vermilion accent), clean `Fraunces` / `DM Sans` / `IBM Plex Mono` typographic hierarchy, responsive layouts (`grid-cols-1` to `lg:/xl:`), and clear loading/error banners.
- **Usability Gaps:**
  - Opening `Stage 2 ISL` or `Recognize` ONNX modes surfaces red error states (`Missing external weights file`) until `.onnx.data` files are provided.
  - No empty-camera diagnostic checklist for lighting/distance, and no text-to-speech (`SpeechSynthesis`) or cumulative word/sentence output bar for real conversational utility.
  - Refreshing the browser on any tab resets to `Overview` due to missing URL hash/route sync.

### Accessibility Audit (Deaf & Hard-of-Hearing Focus)
- **Form Labels & Motion (`PASS`):** All sliders and Stage 2 form fields have `<label htmlFor>` associations; decorative SVGs/preloaders carry `aria-hidden="true"`; `src/index.css:160-177` respects `prefers-reduced-motion`; `CollectDataTab` supports keyboard `1-9`/`0`/`Space`.
- **Missing Live Region Announcements (`HIGH`):** Zero `aria-live` attributes exist across `HandViewport.tsx`, `LiveRecognitionTab.tsx`, or `Stage2IslTab.tsx`. Screen-reader users receive no spoken/braille notifications when sign predictions stabilize or errors occur.
- **Low Contrast Secondary Text (`MEDIUM`):** Micro-labels at `text-[#122620]/50` to `/62` on translucent `#F6F3EE` and `text-[#EFECE6]/45` to `/50` on `#122620` drop below WCAG 2.1 AA **4.5:1** contrast for `10px–12px` mono text.
- **Screen Reader Live Browser Audit:** `NOT TESTED` (no browser automation/AT driver in container).

---

## 15. Performance Audit

Measured directly on production `dist/` output and live server endpoints:

| Metric | Measured Value | Bottleneck & Root Cause |
|---|---|---|
| Production JS Bundle (`dist/assets/index-*.js`) | **1.5 MB** (uncompressed single chunk) | `@mediapipe/tasks-vision`, `onnxruntime-web`, and all 5 tabs bundled eagerly without `React.lazy()` code splitting |
| ONNX WASM Runtime Asset (`dist/assets/ort-wasm-*.wasm`) | **29 MB** | `onnxruntime-web` multi-threaded JSEP WASM binary copied into `dist/assets/` |
| Editorial Hero Image Assets (4 JPEGs) | **3.3 MB total** (`744 KB`–`978 KB` each) | Unoptimized JPEGs instead of compressed WebP/AVIF |
| `GET /api/dataset/validate?dataset=real` | **1,128 ms** | Synchronously reads & re-parses 7.1 MB CSV (5,737 × 65 cells) on every HTTP request with zero in-memory cache or mtime invalidation |
| `GET /api/labels` & `/api/dataset/samples?limit=2` | **834 ms / 783 ms** | Parses all 5,737 rows just to count labels or return 2 samples |
| `POST /api/model/train` (`real`, 45 trees) | **540 ms** (blocking) | Runs synchronously inside Express request handler, stalling concurrent Node requests until complete |
| `RandomForestModel.predictProba` | **0.0286 ms / frame** | Fast array traversal; zero bottleneck |

---

## 16. Automated Test Cases & Results

Executed cleanly via `npx tsx --test` (17 tests, non-destructive to datasets/models):

| Test ID | Category | Test Description | Result |
|---|---|---|---|
| `ML-01` | ML Pipeline | `normalizeStage1Landmarks` enforces wrist=0, scale=1, and `0.000e+0` translation invariance | **PASS** |
| `ML-02` | ML Pipeline | `normalizeStage1Landmarks` guards against zero-scale `(0,0,...0)` and invalid array length | **PASS** |
| `ML-03` | ML Pipeline | `buildStage2FrameFeatures` & `packStage2Sequence` shoulder-center/scale and keep absent hands strictly `0.0` | **PASS** |
| `ML-04` | ML Pipeline | `packStage2Sequence` truncates `>48` frames to most recent 48 and skips already-centered inputs | **PASS** |
| `ML-05` | ML Pipeline | `softmaxAndRank` computes numerically stable ranked probability distribution summing to `1.0` | **PASS** |
| `ML-06` | ML Pipeline | `validateDataset('real')` confirms 5,737 samples, 10 classes, 0 NaNs/Inf/duplicates | **PASS** |
| `ML-07` | ML Pipeline | `trainRandomForest` rejects `<20` samples and achieves `>95%` random-split accuracy | **PASS** |
| `ML-08` | Backend | `parseCsvText` & `escapeCsvCell` handle quoted cells, embedded commas, and escaped quotes | **PASS** |
| `ML-09` | ML Pipeline | `OnnxInferenceManager` loads `models_metadata.json` (`10` + `262` classes) and reports missing `.onnx.data` weights | **PASS** |
| `API-01` | Backend | `GET /api/health` returns `200`, `modelReady: true`, and valid `modelId` | **PASS** |
| `API-02` | Backend | `GET /api/dataset/validate` validates `real` (5,737) and `synthetic` (2,000) CSVs | **PASS** |
| `API-03` | Backend | `GET /api/dataset/samples?label=OPEN_PALM&limit=5` filters and limits cleanly | **PASS** |
| `API-04` | Backend | `POST /api/predict` (`rf`) predicts `OK_SIGN` accurately and rejects malformed payloads with `400` | **PASS** |
| `API-05` | Backend | `POST /api/dataset/samples` & `/api/stage2/manifest` reject invalid labels, nulls, and missing fields with `400` | **PASS** |
| `API-06` | Backend | `GET /api/labels` (20 rows), `/api/stage2/manifest`, `/models/models_metadata.json`, `/ort/*.mjs` return `200` | **PASS** |
| `API-07` | Backend | Unknown `/api/unknown-endpoint-audit` probe confirms SPA fallback bug (`200 text/html` instead of `404 JSON`) | **PASS (Bug Confirmed)** |
| `SEC-01` | Security | Static scan confirms zero hardcoded API keys, `eval()`, or `dangerouslySetInnerHTML` across client/server | **PASS** |

*Additional standalone ML diagnostic checks run via `tsx` (`2/2` bugs confirmed):*
- Random Forest Translation (`+0.25x, -0.20y` on `ONE` -> `OPEN_PALM 60.0%`), Scale (`0.55x` on `TWO` -> `CLOSED_FIST 28.9%`), and Zero-Vector OOD (`THUMB_DOWN 50.7%`).
- Random Forest Chronological Block Split (`89.58%`) vs Random Split (`99.30%`), proving temporal burst leakage across 79 bursts.

---

## 17. Bug List with Severity

### CRITICAL

- **BUG-01: Missing External Weight Files Disable Both Trained Neural ONNX Models**
  - **Feature/Page:** Live Recognition (ONNX MLP modes), Stage 2 ISL (BiGRU Live Inference), `/api/onnx/predict/stage1`, `/api/onnx/predict/stage2`
  - **Description:** `public/models/stage1_hand_pose_mlp.onnx` and `public/models/stage2_isl_bigru.onnx` were exported using PyTorch's external-data format without placing `*.onnx.data` files in `public/models/`.
  - **Steps to Reproduce:** Call `GET /api/onnx/status` or select an ONNX engine in `Live Recognition` or `Stage 2 ISL`.
  - **Expected Result:** Both Stage 1 MLP (10 classes) and Stage 2 ISL BiGRU (262 classes) load and run predictions.
  - **Actual Result:** Fails with `Missing external weights file public/models/stage1_hand_pose_mlp.onnx.data` and `Missing external weights file public/models/stage2_isl_bigru.onnx.data`.
  - **Root Cause:** PyTorch 2.6+ `torch.onnx.export` (`dynamo=True`) splits initializers into external `.onnx.data` files by default unless exported with `dynamo=False` or re-saved with embedded weights.
  - **Relevant Location:** `public/models/`, `server/ml/onnxInference.ts:24-27,117-122`, `src/lib/onnxClient.ts:20-23,125-141`.
  - **Recommended Fix:** Re-export from Kaggle with `dynamo=False` (embedding all weights cleanly into `stage1_hand_pose_mlp.onnx` and `stage2_isl_bigru.onnx`) or upload the matching `.onnx.data` files into `public/models/` and click **Recheck**.
  - **Verification Status:** Open (Reproduced & verified live).

- **BUG-02: Stage 1 Random Forest Lacks Spatial/Scale Normalization & Fails on Zero/OOD Vectors**
  - **Feature/Page:** Live Recognition (`rf-node` engine), `server/ml/randomForest.ts`
  - **Description:** Random Forest trains and infers directly on raw image-space coordinates `(x0..z20)` instead of wrist-origin + palm-scale normalized features, and lacks an OOD distance/entropy guard.
  - **Steps to Reproduce:** Shift real sample #0 (`ONE`) by `(+0.25x, -0.20y)`, scale sample #1000 (`TWO`) by `0.55x`, or pass `[0, 0, ... 0]` to `RandomForestModel.predictProba()`.
  - **Expected Result:** Predictions remain invariant under camera position/distance shifts, and degenerate zero inputs yield low-confidence/rejected predictions.
  - **Actual Result:** Shifted `ONE` flips to `OPEN_PALM (60.0%)`; scaled `TWO` (`100%`) flips to `CLOSED_FIST (28.9%)`; `[0...0]` predicts `THUMB_DOWN` at `50.7%`.
  - **Root Cause:** `server/ml/randomForest.ts:157-159` and `server/ml/randomForest.ts:50-95` do not call `normalizeStage1Landmarks()` before training/inference.
  - **Relevant Location:** `server/ml/randomForest.ts:50-95,151-160`.
  - **Recommended Fix:** Apply `normalizeStage1Landmarks()` inside `trainRandomForest` and `predictProba` (with explicit guard rejecting zero-norm inputs as `UNKNOWN`).
  - **Verification Status:** Open (Verified via `tsx` diagnostic).

### HIGH

- **BUG-03: Temporal Data Leakage & Single-Session Non-ISL Stage 1 Dataset**
  - **Feature/Page:** Random Forest Evaluation (`ValidateTrainTab.tsx`, `datasets/stage1_static/real_hand_landmarks.csv`)
  - **Description:** All 5,737 rows come from 79 continuous webcam bursts (~30 FPS) in one session; random row-level 80/20 splitting leaks near-duplicate adjacent frames into the test set, inflating accuracy from **89.58%** (chronological split) to **99.30%**. Furthermore, all 10 Stage 1 labels are generic hand shapes rather than ISL vocabulary.
  - **Root Cause:** Row-level stratified shuffle (`server/ml/randomForest.ts:118-143`) without session/burst grouping; lack of multi-signer Stage 1 CSV data.
  - **Recommended Fix:** Group/block-split by timestamp burst (`>2s` gap) or `signer_id` so adjacent frames never span Train/Test, and align Stage 1/Stage 2 demonstrations around genuine ISL vocabulary.
  - **Verification Status:** Open (Verified empirically).

- **BUG-04: Unauthenticated Mutating Endpoints & Missing Rate Limiting**
  - **Feature/Page:** `POST /api/dataset/samples`, `POST /api/stage2/manifest`, `POST /api/model/train`
  - **Description:** Any unauthenticated user can append arbitrary rows to `datasets/*.csv` or spam CPU-intensive RF training (`nEstimators=200`).
  - **Root Cause:** `server.ts` mounts no auth middleware, CSRF protection, or `express-rate-limit`.
  - **Relevant Location:** `server.ts:135-209,363-435`.
  - **Recommended Fix:** Restrict write/retrain endpoints behind a workspace token or session auth and add rate limiting + max CSV size caps.
  - **Verification Status:** Open (Verified via code & API).

- **BUG-05: Unknown `/api/*` Routes Return `200 OK` HTML Instead of `404 JSON`**
  - **Feature/Page:** Backend API Catch-All (`server.ts:462-477`)
  - **Description:** Requests to invalid `/api/*` paths fall through to Vite dev middleware / prod `app.get('*')`, returning `200 text/html` (`index.html`).
  - **Steps to Reproduce:** `curl -i http://127.0.0.1:3000/api/unknown-endpoint-audit`
  - **Expected Result:** `404 Not Found` with `{ "error": "API route not found" }`.
  - **Actual Result:** `200 OK` returning HTML SPA markup.
  - **Relevant Location:** `server.ts:461-477`.
  - **Recommended Fix:** Add `app.use('/api/*', (_req, res) => res.status(404).json({ error: 'API route not found' }))` immediately before Vite/static SPA fallbacks.
  - **Verification Status:** Open (Verified live).

- **BUG-06: Missing `aria-live` Regions & Text-to-Speech / Sentence Output for Deaf/HoH Accessibility**
  - **Feature/Page:** `HandViewport.tsx`, `LiveRecognitionTab.tsx`, `Stage2IslTab.tsx`
  - **Description:** Live predictions update visually with zero `aria-live` screen-reader notifications and no word-buffer/TTS speech bridge for conversational accessibility.
  - **Relevant Location:** `src/components/HandViewport.tsx:133-151`, `src/components/Stage2IslTab.tsx:461-475`.
  - **Recommended Fix:** Add a debounced `<div aria-live="polite" className="sr-only">` summary plus an optional recognized-sign transcript & Web Speech API (`speechSynthesis`) toggle.
  - **Verification Status:** Open (Verified statically).

### MEDIUM

- **BUG-07: CSV Formula Injection in Stage 2 Manifest Export**
  - **Feature/Page:** `POST /api/stage2/manifest` & `GET /api/dataset/export`, `server/ml/csvUtils.ts:49-55`
  - **Description:** User-supplied `video_id`, `signer_id`, and `notes` beginning with `=`, `+`, `-`, or `@` are exported verbatim without neutralization.
  - **Recommended Fix:** Prefix leading `=`, `+`, `-`, `@`, `\t`, `\r` cells with a leading apostrophe `'` before CSV serialization.
  - **Verification Status:** Open (Code verified).

- **BUG-08: Uncached Full-File CSV Parsing Causes 0.78s–1.13s Latency per Request**
  - **Feature/Page:** `/api/dataset/validate`, `/api/dataset/samples`, `/api/labels`
  - **Description:** Every read re-reads and parses all 5,737 × 65 cells from `real_hand_landmarks.csv` on disk.
  - **Recommended Fix:** Cache parsed dataset & validation report in memory keyed by file `mtimeMs` + size, invalidating only when `POST /api/dataset/samples` appends a row.
  - **Verification Status:** Open (Measured live).

- **BUG-09: `HandViewport` Mirror Toggle Ignored in Recorded Sample Mode**
  - **Feature/Page:** `LiveRecognitionTab.tsx:563`, `HandViewport.tsx:86`
  - **Description:** Toggling `Mirror camera view` updates `mirrored` state, but `HandViewport` hardcodes `mirrored: false` whenever `mode === 'sample'`.
  - **Recommended Fix:** Pass `mirrored` into `drawHandSkeleton` in `sample` mode or disable the checkbox with explanatory text when in `sample` mode.
  - **Verification Status:** Open (Code verified).

- **BUG-10: Detached Video Reference & Swallowed `PoseLandmarker` Initialization Error**
  - **Feature/Page:** `App.tsx:166-175,283-286`
  - **Description:** Switching from `Live` (webcam active) to `Train` leaves `activeVideoRef` pointing at an unmounted video element; `getPoseLandmarker().catch(() => ...)` silently swallows initialization errors without setting `webcamError`.
  - **Recommended Fix:** Clear `onVideoReady(null)` on `HandViewport` unmount (`useEffect` cleanup) and surface `PoseLandmarker` errors to `webcamError`.
  - **Verification Status:** Open (Code verified).

- **BUG-11: Duplicate `video_id` Accepted by Manifest Endpoint & Causes Duplicate React Keys**
  - **Feature/Page:** `Stage2IslTab.tsx:251,865`, `server.ts:363-430`
  - **Description:** Server accepts identical `video_id` entries, causing React duplicate key warnings on `<tr key={row.video_id}>`.
  - **Recommended Fix:** Reject duplicate `video_id` with HTTP `409 Conflict` in `server.ts` and key rows by `${row.video_id}-${idx}` in `Stage2IslTab.tsx`.
  - **Verification Status:** Open (Code verified).

- **BUG-12: Stage 2 Starter Labels (`all_20_labels.csv`) Mismatch 80% of Trained 262-Class Vocabulary**
  - **Feature/Page:** `datasets/all_20_labels.csv`, `Stage2IslTab.tsx:24-35`, `models_metadata.json`
  - **Description:** Only 2 of 10 starter labels (`hello`, `thankyou`) exist in the 262 trained ISL classes; the other 8 (`please`, `sorry`, `yes`, `no`, `help`, `water`, `food`, `stop`) are absent, creating a misleading vocabulary expectation.
  - **Recommended Fix:** Sync starter candidate vocabulary or clearly separate "Uncollected Starter Labels" from the 262 trained INCLUDE classes.
  - **Verification Status:** Open (Verified via script).

- **BUG-13: Monolithic 1.5 MB Client Bundle & Heavy Unoptimized Assets (29 MB WASM + 3.3 MB JPEGs)**
  - **Feature/Page:** Build output (`dist/assets/`)
  - **Description:** All tabs, MediaPipe, and `onnxruntime-web` bundle eagerly into one 1.5 MB chunk; hero JPEGs are ~850 KB each.
  - **Recommended Fix:** Lazy-load `LiveRecognitionTab`, `CollectDataTab`, `ValidateTrainTab`, `Stage2IslTab`, and `onnxruntime-web` dynamically; convert hero JPEGs to ~150 KB WebP.
  - **Verification Status:** Open (Measured on `dist/`).

- **BUG-14: ONNX Inference Failures Return HTTP `500` & Unknown Export Key Defaults Silently**
  - **Feature/Page:** `server.ts:224-295,438-451`
  - **Description:** Missing `.onnx.data` weights cause HTTP `500` on `/api/predict` (`engine=onnx`) and `/api/onnx/predict/*` instead of `503 Service Unavailable`; `GET /api/dataset/export?dataset=foo` silently exports `real_hand_landmarks.csv` instead of returning `400`.
  - **Recommended Fix:** Return `503` when ONNX slot is not ready and `400` on unrecognized export dataset parameters.
  - **Verification Status:** Open (Verified live).

### LOW

- **BUG-15: Sub-AA Contrast on Muted Pine/Paper Micro-Text Labels**
  - **Feature/Page:** Various UI tables and captions (`text-[#122620]/50`–`/62`, `text-[#EFECE6]/45`–`/50`)
  - **Recommended Fix:** Raise minimum opacity for interactive/readable small text to `/72` on light surfaces and `/75` on dark pine surfaces to exceed 4.5:1 WCAG AA contrast.

- **BUG-16: Exposed `X-Powered-By: Express` Header & Missing `X-Content-Type-Options: nosniff`**
  - **Feature/Page:** Express app (`server.ts:71`)
  - **Recommended Fix:** Call `app.disable('x-powered-by')` and set `X-Content-Type-Options: nosniff` + `Referrer-Policy: no-referrer` middleware.

- **BUG-17: Missing `package-lock.json` Blocks `npm audit`**
  - **Feature/Page:** Dependency governance (`bun.lock` only)
  - **Recommended Fix:** Maintain `package-lock.json` (`npm i --package-lock-only`) if CI/CD uses npm security scanning.

- **BUG-18: Static `README.md` Outdated Relative to Added ONNX Features**
  - **Feature/Page:** `README.md`
  - **Recommended Fix:** Document `onnxruntime-node`/`onnxruntime-web`, Kaggle export instructions (`dynamo=False`), and Stage 2 262-class capabilities.

---

## 18. Evidence Summary Logs

- `GET /api/onnx/status` (Live Server): Reported `stage1.error: "Missing external weights file public/models/stage1_hand_pose_mlp.onnx.data"`, `stage2.error: "Missing external weights file public/models/stage2_isl_bigru.onnx.data"`.
- Protobuf Ref Inspection (`node`): Both `.onnx` binaries explicitly reference external `.onnx.data` files.
- `tsx` Invariance & Leakage Diagnostic: `RF Chronological holdout: 89.58%` (vs `99.30%` random split); `RF shifted ONE -> OPEN_PALM 60.0%`; `RF scaled TWO -> CLOSED_FIST 28.9%`; `RF zero vector -> THUMB_DOWN 50.7%`.
- `npx tsx --test` Suite: `17/17` subtests completed in `6,573 ms` (`API-07` confirmed `/api/*` returning `200 text/html`).
- `npm run build` & `npx tsc --noEmit`: Clean zero-error compilation (`1.5 MB` JS bundle + `29 MB` WASM + `3.3 MB` JPEGs).

---

## 19. Priority-Based Improvement Roadmap

### 1. Critical Fixes to Complete Immediately (Before Demo / Submission)
1. **Deploy Working Self-Contained ONNX Model Weights (`BUG-01`)**
   - *Why:* Unlocks both Stage 1 MLP (99.77%) and Stage 2 262-class ISL BiGRU (88.80% Top-1) across Node and Browser.
   - *Change:* In Kaggle, re-export `.onnx` models with `torch.onnx.export(..., dynamo=False)` (or copy `*.onnx.data` beside `.onnx`), place into `public/models/`, rebuild `npm run build`, and verify `/api/onnx/status` shows `ready: true`.
   - *Files Affected:* `public/models/stage1_hand_pose_mlp.onnx`, `public/models/stage2_isl_bigru.onnx`.
   - *Verification:* Confirm `POST /api/onnx/predict/stage1` and `POST /api/onnx/predict/stage2` return `200 OK` with top predictions.
2. **Add Wrist/Palm Normalization & OOD Guard to Random Forest (`BUG-02`)**
   - *Why:* Eliminates RF failure when hands move off-center or change distance from the webcam, and stops zeroed frames from predicting `THUMB_DOWN` at 50.7%.
   - *Change:* Call `normalizeStage1Landmarks` inside `trainRandomForest` and `RandomForestModel.predictProba`; return low confidence / `UNKNOWN` if palm distance `< 1e-4`.
   - *Files Affected:* `server/ml/randomForest.ts`.
   - *Verification:* Assert identical RF predictions across `(±0.3x, ±0.3y)` shifts and `0.5x–1.5x` scales.

### 2. High-Priority Improvements
3. **Fix Chronological/Burst Holdout Splitting in Dataset Evaluation (`BUG-03`)**
   - *Why:* Prevents frame-adjacent leakage from reporting misleading 99.3% test accuracy.
   - *Change:* Group frames by `>2s` timestamp breaks in `trainRandomForest` before train/test splitting, reporting genuine generalization accuracy.
   - *Files Affected:* `server/ml/randomForest.ts`.
4. **Add API `/api/*` 404 Handler, Auth/Rate-Limit Guard, & Proper `503`/`400` Codes (`BUG-04, BUG-05, BUG-14`)**
   - *Files Affected:* `server.ts`.
   - *Verification:* Verify unknown `/api/foo` returns `404 JSON`, invalid export key returns `400`, and write endpoints throttle excessive calls.
5. **Add `aria-live` Announcements, Sentence Buffer, & Web Speech TTS Output (`BUG-06`)**
   - *Why:* Directly serves Deaf and hard-of-hearing communication needs by turning sequential signs into readable phrases and optional spoken audio.
   - *Files Affected:* `src/components/LiveRecognitionTab.tsx`, `src/components/Stage2IslTab.tsx`, `src/components/HandViewport.tsx`.

### 3. Medium-Priority Improvements
6. **Cache Parsed CSV Datasets by File `mtimeMs` (`BUG-08`)** — Cuts `/api/dataset/validate`, `/api/labels`, and `/api/dataset/samples` from `~1,100 ms` down to `< 5 ms` (`server/ml/validateDataset.ts`).
7. **Neutralize CSV Formula Injection & Reject Duplicate Manifest `video_id` (`BUG-07, BUG-11`)** — Update `escapeCsvCell` in `server/ml/csvUtils.ts` and `POST /api/stage2/manifest` in `server.ts`.
8. **Clean Tab Video Lifecycle & Mirror Sync (`BUG-09, BUG-10`)** — Release `onVideoReady(null)` on unmount in `src/components/HandViewport.tsx` and surface `PoseLandmarker` errors in `src/App.tsx`.
9. **Sync Starter Stage 2 Vocabulary & Add Image/Video File Upload Mode (`BUG-12`)** — Allow users without a webcam to upload a recorded `.mp4`/`.jpg` sign clip through MediaPipe + BiGRU.

### 4. Performance, UI/UX & Future Roadmap
- **Performance Optimizations:** Route-split tabs with `React.lazy`, dynamically `import()` `onnxruntime-web` only when needed, convert hero JPEGs to WebP (`-75%` payload), and offload RF training to a Node `worker_threads` worker (`BUG-13`).
- **UI/UX & Accessibility:** Bump muted ink contrast to `/72+` (`BUG-15`), persist active tab in URL hash (`#recognize`, `#stage2`), and add security headers (`BUG-16`).
- **ML Robustness Improvements:** Add confidence temperature scaling / entropy rejection (`OOD` thresholding), collect multi-signer diverse Stage 1 ISL data, and resample webcam Stage 2 buffers cleanly to fixed `25 FPS` regardless of 30/60 Hz camera hardware.
- **Future Advanced Features:** Continuous sign segmentation (CTC / sliding-window boundary detector) for multi-sign ISL sentences and bidirectional text-to-ISL-gloss translation.

---

## 20. Final Project Readiness Assessment

- **What Works:** End-to-end editorial React UI, dataset CSV validation/stats/export, keyboard sample collection, real Express REST API, Stage 2 262-class vocabulary explorer, and real in-process Random Forest training/prediction (`~0.03 ms` latency).
- **What Does Not Work:** Both trained Kaggle ONNX neural models (**Stage 1 MLP** and **Stage 2 262-sign BiGRU**) fail to initialize due to missing `*.onnx.data` weight files; unknown `/api/*` paths return `200 HTML`.
- **What Is Incomplete / Not Verified:** Real-time camera + MediaPipe landmark accuracy in a physical browser (headless sandbox limitation), multi-sign sentence output / TTS, file-upload inference, and ONNX neural accuracy in production runtime.
- **Submission Readiness:** **Not Ready Today — Easily Fixable in < 1 Day.** Embedding the two missing `.onnx.data` weight binaries (via `dynamo=False` export) and applying wrist/palm normalization + burst-aware splitting to the Random Forest will elevate the system from a broken ONNX demo into a genuinely impressive, dual-engine ML + ISL recognition showcase.
