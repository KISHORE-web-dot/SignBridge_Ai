# SignBridge AI — Final Validation Report

**Validated Build:** Production build (`npm run build`), TypeScript lint (`tsc --noEmit`), and live Node + Express + Vite server (`http://127.0.0.1:3000`)  
**Validation Rule:** Only executed, empirically observed results are marked `PASS`. Capabilities blocked by missing external model binaries or requiring an interactive browser camera/headless DOM session are labeled accurately as `BLOCKED` or `NOT TESTED`.

---

## 1. Build & Static Type Validation

| Check | Command / Tool | Result | Details |
| :--- | :--- | :--- | :--- |
| TypeScript check | `lint_applet` (`tsc --noEmit`) | **PASS** | 0 errors across frontend, shared types, and server modules |
| Production bundle | `compile_applet` (`npm run build`) | **PASS** | Vite client + server compilation succeeded cleanly |
| Dataset & model integrity | `git status` / `git diff` | **PASS** | Zero modifications to `datasets/*.csv` or `public/models/*` |

---

## 2. Live API, ML Robustness & Security Validation Suite

Executed directly against the restarted live server at `http://127.0.0.1:3000`:

| Test ID | Check Description | Observed Result | Status |
| :--- | :--- | :--- | :--- |
| `T1` | Health & security headers (`GET /api/health`) | `200`, `modelReady: true`, `x-powered-by: null`, `x-content-type-options: nosniff`, `referrer-policy: no-referrer` | **PASS** |
| `T2` | Frontend HTML, 20 labels inventory & Stage 2 manifest read | `GET /` `200 text/html`; `/api/labels` returned 20 items; `/api/stage2/manifest` returned array cleanly | **PASS** |
| `T3` | Unknown API route fallback (`GET /api/unknown_endpoint_xyz`) | `404 application/json` (`{"success":false,"error":"API endpoint not found"}`) | **PASS** |
| `T4` | Dataset validation cache (`GET /api/dataset/validate?dataset=real`) | 5,737 samples, `passed: true`; cold `119.9 ms` -> cached `22.0 ms` (~5.4x speedup) | **PASS** |
| `T5` | RF burst-grouped split & spatial/OOD robustness (`POST /api/predict`) | `splitStrategy: "burst-grouped"`, `burstCount: 79`, `normalized: true`, `acc: 64.96%`, `macroF1: 64.37%`; shifted `ONE` -> `ONE`; `0.55x` scaled `TWO` -> `TWO`; zero-vector & sparse-hand -> `UNKNOWN` (`conf: 0`) | **PASS** |
| `T6` | Missing ONNX weight status (`POST /api/onnx/predict/stage1`, `/stage2`) | Returns HTTP `503` with explicit external-weights diagnostic | **PASS** |
| `T7a` | Unauthenticated protection (`POST /api/model/train`, `/api/dataset/samples`, `/api/stage2/manifest`, `GET /api/dataset/export`) | All return HTTP `401` | **PASS** |
| `T7b` | Auth setup, login, authenticated RF retrain (`526 ms`), duplicate `video_id` (`409`), invalid export param (`400`), logout revocation | `setup` -> `201`, duplicate `setup` -> `409`, `retrain` -> `200`, duplicate manifest `video_id` -> `409`, invalid `?dataset=` -> `400`, post-logout export -> `401` | **PASS** |
| `T8` | Rate limiting (`POST /api/auth/login`) & CSV formula sanitization | `429` + `Retry-After` triggered after 15 req/min; `=CMD()`, `+1+1`, `-cmd`, `@SUM` escaped; negative MediaPipe `-0.05231` preserved | **PASS** |

---

## 3. Capabilities Blocked or Requiring Interactive Browser Session

| Area | Status | Reason / Condition |
| :--- | :--- | :--- |
| Stage 1 ONNX MLP inference (`onnx-node` & `onnx-web`) | **BLOCKED** | `public/models/stage1_hand_pose_mlp.onnx.data` is absent from the workspace |
| Stage 2 ISL 262-class BiGRU inference (`onnx-node` & `onnx-web`) | **BLOCKED** | `public/models/stage2_isl_bigru.onnx.data` is absent from the workspace |
| Live webcam hardware capture, uploaded image DOM decode, & browser Web Speech TTS playback | **NOT TESTED** | No headless browser / virtual webcam / audio device session executed in sandbox; verified via `tsc --noEmit` + Vite build + code path inspection |
