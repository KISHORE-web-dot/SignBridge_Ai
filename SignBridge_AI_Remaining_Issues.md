# SignBridge AI — Remaining Notes & Dataset Constraints

## 1. ONNX Models Status — Unblocked & Verified
- Both `public/models/stage1_hand_pose_mlp.onnx` + `stage1_hand_pose_mlp.onnx.data` and `public/models/stage2_isl_bigru.onnx` + `stage2_isl_bigru.onnx.data` are now present and verified working in both Node (`onnxruntime-node`) and Browser WASM (`onnxruntime-web`).
- Stage 1 MLP achieved **100.00%** on 100 evenly sampled real rows with exact translation/scale invariance and `UNKNOWN` OOD rejection on zero/collapsed landmarks.

---

## 2. Dataset Generalization Constraints (Honest ML Finding)
- **Cross-Burst Random Forest Accuracy (`64.96%`):**  
  Removing intra-burst temporal frame leakage and normalizing wrist/palm scale revealed that `datasets/stage1_static/real_hand_landmarks.csv` contains 79 tight continuous bursts across 10 static poses with limited camera-angle and signer diversity. Collecting additional bursts from varied angles, lighting, and left/right hands via the **Collect** tab (after unlocking Admin access) will improve unseen-session Random Forest accuracy.
- **Stage 2 Starter Labels vs. 262-Class Vocabulary:**  
  `datasets/all_20_labels.csv` includes starter Stage 2 candidate words (`THANK_YOU`, `PLEASE`, `SORRY`, `YES`, `NO`, `HELP`, `FOOD`, `STOP`) that are not present in the Kaggle 262-class `models_metadata.json` export (`HELLO` and `WATER` match). The UI badges starter-only labels explicitly so users know which signs are covered by the trained Stage 2 model.

---

## 3. Environment & Hardware Notes
- **Admin Environment Configuration:** `ADMIN_PASSCODE` and `SESSION_SECRET` are configured via environment variables (`envOverride: true`), protecting mutating/export routes (`/api/model/train`, `/api/dataset/samples`, `/api/stage2/manifest`, `/api/dataset/export`).
- **Physical Browser Hardware Paths:** Live webcam video tracking, OS image upload selection, and speaker Web Speech TTS output require an interactive desktop or mobile browser with camera and audio permissions.
