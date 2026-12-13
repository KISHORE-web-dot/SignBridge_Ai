# SignBridge AI — Remaining Issues & Required User Artifacts

## 1. Blocked Capabilities (Missing Model Weight Binaries)

Both Kaggle neural network models cannot execute inference in Node (`onnxruntime-node`) or Browser WASM (`onnxruntime-web`) until their external weight files are provided:

1. **Missing File:** `public/models/stage1_hand_pose_mlp.onnx.data`  
   - **Impact:** Stage 1 ONNX MLP inference (`onnx-web` and `onnx-node`) returns HTTP `503` / browser error (`Missing external weights file`). Live Recognition currently operates using the repaired, spatially normalized **Random Forest (`rf-node`)** engine.
2. **Missing File:** `public/models/stage2_isl_bigru.onnx.data`  
   - **Impact:** Stage 2 262-class ISL BiGRU sequence inference returns HTTP `503`. The Stage 2 UI, 262-sign vocabulary browser, MediaPipe dual-hand + pose viewport, Sentence Builder, and video manifest logging remain fully functional.

### How to Unblock ONNX Inference
- Either place the companion `stage1_hand_pose_mlp.onnx.data` and `stage2_isl_bigru.onnx.data` binaries inside `public/models/` alongside the existing `.onnx` files, **or**
- Re-export the PyTorch checkpoints in Kaggle as self-contained single-file ONNX models using `torch.onnx.export(..., dynamo=False)` (so weights are embedded directly inside each `.onnx` file) and overwrite `public/models/*.onnx`, then click **Recheck ONNX** in the UI.

---

## 2. Dataset Generalization Constraints (Honest ML Finding)

- **Cross-Burst Random Forest Accuracy (`64.96%` / `64.37%` Macro F1):**  
  Removing intra-burst temporal frame leakage and normalizing wrist/palm scale revealed that `datasets/stage1_static/real_hand_landmarks.csv` contains 79 tight continuous bursts across 10 static poses with limited camera-angle and signer diversity. Collecting additional bursts from varied angles, lighting, and left/right hands via the **Collect** tab (after unlocking Admin access) will improve unseen-session RF accuracy.
- **Stage 2 Starter Labels vs. 262-Class Vocabulary:**  
  `datasets/all_20_labels.csv` includes starter Stage 2 candidate words (`THANK_YOU`, `PLEASE`, `SORRY`, `YES`, `NO`, `HELP`, `FOOD`, `STOP`) that are not present in the Kaggle 262-class `models_metadata.json` export (`HELLO` and `WATER` match). The UI now flags starter-only labels explicitly so users know which words are recognized by the Kaggle Stage 2 model.

---

## 3. Environment & Security Notes

- **First-Run Admin Setup:** Mutating endpoints (`/api/model/train`, `/api/dataset/samples`, `/api/stage2/manifest`, `/api/dataset/export`) require unlocking Admin access. On first launch (unless `ADMIN_PASSCODE` is set in `.env`), any operator can claim the initial passcode via the inline **Admin Access Bar** (`POST /api/auth/setup`), stored locally in `.signbridge-admin.json` (`0600`). In multi-user deployments, configure `ADMIN_PASSCODE` and `SESSION_SECRET` in environment variables before starting the server.
- **Unverified Interactive Browser Hardware Paths:** Physical webcam streaming, file picker image landmark detection, and browser `window.speechSynthesis` audio playback were type-checked and built cleanly (`tsc --noEmit` + Vite build) but require an interactive desktop/mobile browser with camera permissions and audio output to verify end-to-end.
