# SignBridge AI

Web-based hand landmark extraction, dataset validation, Random Forest training, and Indian Sign Language (ISL) ONNX inference workbench built with Node.js, Express, Vite, React, ONNX Runtime, and MediaPipe Tasks Vision.

## Features

- **Stage 1 Live Recognition**: Real-time 21-point hand tracking via webcam (`@mediapipe/tasks-vision`) or recorded sample playback from `datasets/stage1_static/real_hand_landmarks.csv`. Supports three selectable inference engines:
  - **ONNX MLP · Browser** (`onnxruntime-web` running `public/models/stage1_hand_pose_mlp.onnx` with wrist/palm-scale normalization)
  - **ONNX MLP · Node API** (`onnxruntime-node` via `POST /api/onnx/predict/stage1` or `POST /api/predict`)
  - **Random Forest · Node** (in-process TypeScript classifier trained on real or synthetic CSV datasets)
- **Stage 2 ISL Sequence Recognition**: 48-frame temporal BiGRU inference across 262 ISL sign classes (`public/models/stage2_isl_bigru.onnx`) using dual-hand + 33-point pose landmarks (`225` features/frame) via `onnxruntime-web` or `onnxruntime-node` (`POST /api/onnx/predict/stage2`), alongside the ISL video manifest logger (`datasets/stage2_isl/isl_video_manifest_template.csv`).
- **Collect Data**: Capture 63-feature hand landmark samples with keyboard shortcuts (`1`–`9`, `0` to select a Stage 1 pose; `Space` to save) directly to `datasets/stage1_static/real_hand_landmarks.csv`.
- **Validate & Train**: Dataset integrity checks (63 landmark columns, missing/NaN/infinite values, `[0, 1]` range checks, duplicate rows, class distribution, feature statistics) and interactive Random Forest training with classification report and confusion matrix.

## Running

```bash
npm install
npm run dev
```

The server listens on `http://0.0.0.0:3000`.
