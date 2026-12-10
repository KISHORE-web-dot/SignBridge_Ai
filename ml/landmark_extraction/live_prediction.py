import cv2
import mediapipe as mp
import pandas as pd
import joblib

from pathlib import Path
from collections import deque, Counter


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "ml" / "models" / "real_hand_pose_model.pkl"


# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

model = joblib.load(MODEL_PATH)

print("Real hand pose model loaded successfully!")


# ==========================================
# 3. FEATURE NAMES
# ==========================================

FEATURE_COLUMNS = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]


# ==========================================
# 4. MEDIAPIPE INITIALIZATION
# ==========================================

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)


# ==========================================
# 5. PREDICTION SETTINGS
# ==========================================

prediction_history = deque(maxlen=10)

CONFIDENCE_THRESHOLD = 0.40
MINIMUM_VOTES = 4


# ==========================================
# 6. WEBCAM INITIALIZATION
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam could not be opened.")
    hands.close()
    raise SystemExit


print("Webcam started!")
print("Press Q to quit.")


# ==========================================
# 7. REAL-TIME PREDICTION
# ==========================================

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        # Mirror webcam
        frame = cv2.flip(frame, 1)

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        # Detect hand landmarks
        results = hands.process(rgb_frame)

        display_label = "No Hand Detected"
        display_confidence = 0.0

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Extract 63 features
                features = []

                for landmark in hand_landmarks.landmark:

                    features.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                # Prepare input
                input_data = pd.DataFrame(
                    [features],
                    columns=FEATURE_COLUMNS
                )

                # Predict probabilities
                probabilities = model.predict_proba(input_data)[0]

                # Get highest probability
                best_index = probabilities.argmax()

                predicted_label = model.classes_[best_index]

                confidence = probabilities[best_index]
                print(
                  f"Prediction: {predicted_label} | "
                  f"Confidence: {confidence:.2f}"
                    )

                # Store prediction
                prediction_history.append(
                    (predicted_label, confidence)
                )

                # Count recent predictions
                label_counts = Counter(
                    label for label, conf in prediction_history
                )

                most_common_label, vote_count = (
                    label_counts.most_common(1)[0]
                )

                # Calculate average confidence for selected label
                label_confidences = [
                    conf
                    for label, conf in prediction_history
                    if label == most_common_label
                ]

                average_confidence = sum(
                    label_confidences
                ) / len(label_confidences)

                # Accept only stable predictions
                if (
                    vote_count >= MINIMUM_VOTES
                    and average_confidence >= CONFIDENCE_THRESHOLD
                ):

                    display_label = most_common_label

                    display_confidence = average_confidence

                else:

                    display_label = "Uncertain"

                    display_confidence = average_confidence

        else:

            # Clear old predictions when no hand is detected
            prediction_history.clear()

        # ==========================================
        # 8. DISPLAY RESULTS
        # ==========================================

        cv2.putText(
            frame,
            f"Prediction: {display_label}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {display_confidence * 100:.1f}%",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.imshow(
            "SignBridge AI - Live Recognition",
            frame
        )

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    cap.release()

    hands.close()

    cv2.destroyAllWindows()

    print("Webcam stopped.")