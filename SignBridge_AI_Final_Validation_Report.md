# SignBridge AI — Final Validation Report

**Validated Build:** Production build (`npm run build`), TypeScript lint (`tsc --noEmit`), Node + Express + Vite server (`http://127.0.0.1:3000`), and Headless Chromium Playwright E2E + WASM execution  
**Validation Rule:** Only executed, empirically observed results are marked `PASS`. Hardware devices unavailable in the sandbox (physical webcam video capture, audio speaker output) are labeled `NOT TESTED`.

---

## 1. Build & Static Type Validation

| Check | Command / Tool | Result | Details |
| :--- | :--- | :--- | :--- |
| TypeScript check | `lint_applet` (`tsc --noEmit`) | **PASS** | 0 errors across frontend, shared types, and server modules |
| Production bundle | `compile_applet` (`npm run build`) | **PASS** | Vite client + server compilation succeeded cleanly |
| Dataset & model integrity | Workspace check | **PASS** | Zero unintended modifications to `datasets/*.csv` or `public/models/*` |

---

## 2. ONNX Runtime Verification (Node.js & Browser WASM)

Both external weight binaries (`public/models/stage1_hand_pose_mlp.onnx.data` and `public/models/stage2_isl_bigru.onnx.data`) are present and verified in both runtimes:

| Check | Runtime | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| Model & asset status (`GET /api/onnx/status`, `/models/*`, `/ort/*`) | Node + HTTP | `metadataLoaded: true`, Stage 1 `ready: true` (`10` classes, `428,928` B `.onnx.data`), Stage 2 `ready: true` (`262` classes, `5,805,464` B `.onnx.data`), `/ort/ort-wasm-simd-threaded.wasm` HTTP `200 application/wasm` | **PASS** |
| Stage 1 MLP accuracy & invariance (`POST /api/onnx/predict/stage1`, `/api/predict?engine=onnx`) | `onnxruntime-node` | **100 / 100 (100.00%)** on 100 evenly sampled real rows across all 10 classes; shifted `ONE` -> `ONE (0.8715)` (exact parity); `0.55x` scaled `TWO` -> `TWO (0.9876)`; zero-vector -> `UNKNOWN` (`confidence: 0`) | **PASS** |
| Stage 2 BiGRU inference (`POST /api/onnx/predict/stage2`) | `onnxruntime-node` | Verified 1, 12, 48, and 60-frame 225-d holistic sequences (`framesUsed` capped at `48`, `~4.3–6.6 ms`, valid 262-class top-5 probabilities); invalid payloads rejected with HTTP `400` | **PASS** |
| Browser WASM Stage 1 MLP (`onnxruntime-web`) | Headless Chromium | Auto-selected `ONNX MLP · Browser` (`ort-web · ready`); classified `OPEN_PALM`, `ONE`, `TWO`, `OK_SIGN`, `THUMB_UP` in UI; exact probability parity with Node (`ONE 0.8715` in `5.0 ms`); zero-vector -> `UNKNOWN` | **PASS** |
| Browser WASM Stage 2 BiGRU (`onnxruntime-web`) | Headless Chromium | `ONNX BiGRU · Browser` (`ort-web · ready`); 48-frame 225-d sequence inference (`48.4 ms`) matched `ort-node` (`5.84 ms`) on top-1 (`temple`, `0.0681`) and top-5 probabilities | **PASS** |

---

## 3. Full Site UI, API, ML Robustness & Security Validation

| Test ID | Check Description | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| `T1` | Health & RF status (`GET /api/health`, `/api/model/status`) | `200`, `status: "ok"`, `splitStrategy: "burst-grouped"`, `accuracy: 64.96%` | **PASS** |
| `T2` | Unknown API route (`GET /api/does-not-exist`) | `404 application/json` (`{"success":false,"error":"API endpoint not found"}`) | **PASS** |
| `T3` | Dataset validation cache (`GET /api/dataset/validate?dataset=real`) | 5,737 samples, `passed: true`; cold `89.9 ms` -> cached `4.3 ms` (~21x speedup) | **PASS** |
| `T4` | RF spatial & OOD robustness (`POST /api/predict`, `engine: "rf"`) | Shifted `ONE` -> `ONE`; `0.55x` scaled `TWO` -> `TWO`; zero-vector -> `UNKNOWN` | **PASS** |
| `T5` | Auth & endpoint protection (`GET /api/auth/status`, unauthenticated `POST /api/model/train`, `GET /api/dataset/export`) | `configured: true`, `envOverride: true`; unauthenticated mutations/exports return HTTP `401` | **PASS** |
| `T6` | Full Browser E2E across all 5 tabs (`Overview`, `Recognize`, `Collect`, `Train`, `Stage 2 ISL`) | All 5 tabs, Sentence Builder, Sliding Window, Engine Switching, ONNX status cards (`Ready`), and 262-class vocabulary filter (`thankyou`) verified; **0 console errors, 0 page errors, 0 HTTP >=400 errors** | **PASS** |
| `T7` | Mobile responsive layout (`390x844`) | `0px` horizontal overflow across all 5 tabs (`Overview`, `Recognize`, `Collect`, `Train`, `Stage 2 ISL`) | **PASS** |
| `T8` | Physical webcam hardware stream, interactive image file picker, & speaker audio playback | Requires live camera hardware, OS file dialog, and audio output device outside headless Chromium | **NOT TESTED** |
