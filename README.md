# SignBridge AI

Web-based hand landmark extraction, dataset validation, Random Forest training, and Indian Sign Language (ISL) recognition workbench migrated to Node.js, Express, Vite, React, and MediaPipe Tasks Vision.

## Features

- **Live Recognition**: Real-time 21-point hand tracking via webcam (`@mediapipe/tasks-vision`) or recorded sample playback from `datasets/stage1_static/real_hand_landmarks.csv`, with a configurable 10-frame majority-vote prediction smoother and live 3D coordinate readout.
- **Collect Data**: Capture 63-feature hand landmark samples with keyboard shortcuts (`1`–`9`, `0` to select a Stage 1 pose; `Space` to save) directly to `datasets/stage1_static/real_hand_landmarks.csv`.
- **Validate & Train**: Full dataset integrity checks (63 landmark columns, missing/NaN/infinite values, `[0, 1]` range checks, duplicate rows, class distribution, feature statistics) and an in-process TypeScript Random Forest trainer with classification report and confusion matrix.
- **Stage 2 ISL**: 20-label vocabulary inventory and Stage 2 ISL video manifest logger (`datasets/stage2_isl/isl_video_manifest_template.csv`).

## Running

```bash
npm install
npm run dev
```

The server listens on `http://0.0.0.0:3000`.
