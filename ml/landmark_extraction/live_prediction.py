
import cv2
import mediapipe as mp
import joblib
import pandas as pd

from pathlib import Path

# --------------------------------
# 1. Project paths
# --------------------------------

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "ml" / "models" / "random_forest_model.pkl"

# --------------------------------
# 2. Load trained model
# --------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

print("Random Forest model loaded successfully!")

# Feature names must match the training dataset.
FEATURE_COLUMNS = [
    f"f{i:02d}" for i in range(63)
]

# --------------------------------
# 3. Initialize MediaPipe
# --------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# --------------------------------
# 4. Open webcam
# --------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot access webcam!")

print("Webcam started!")
print("Press Q to quit.")

# --------------------------------
# 5. Live prediction loop
# --------------------------------

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Unable to read webcam frame.")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    results = hands.process(rgb_frame)

    prediction_text = "No hand detected"

    if results.multi_hand_landmarks:

        hand_landmarks = results.multi_hand_landmarks[0]

        # Draw hand landmarks
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )

        # Extract 21 landmarks × 3 coordinates
        features = []

        for landmark in hand_landmarks.landmark:

            features.extend([
                landmark.x,
                landmark.y,
                landmark.z
            ])

        # Convert to DataFrame
        input_data = pd.DataFrame(
            [features],
            columns=FEATURE_COLUMNS
        )

        # Predict
        prediction = model.predict(input_data)[0]

        prediction_text = str(prediction)

    # --------------------------------
    # 6. Display result
    # --------------------------------

    cv2.putText(
        frame,
        f"TEST ONLY: {prediction_text}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "Synthetic model - predictions are not valid",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 255),
        1
    )

    cv2.imshow(
        "SignBridge AI - Live Prediction",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --------------------------------
# 7. Release resources
# --------------------------------

cap.release()
hands.close()
cv2.destroyAllWindows()

print("Webcam closed.")
