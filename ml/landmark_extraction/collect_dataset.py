import cv2
import mediapipe as mp
import pandas as pd

from pathlib import Path
from datetime import datetime

# -----------------------------------
# 1. Project paths
# -----------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "stage1_static"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_DIR / "real_hand_landmarks.csv"

# -----------------------------------
# 2. Define labels
# -----------------------------------

LABELS = {
    ord('1'): "OPEN_PALM",
    ord('2'): "CLOSED_FIST",
    ord('3'): "THUMB_UP",
    ord('4'): "THUMB_DOWN",
    ord('5'): "ONE",
    ord('6'): "TWO",
    ord('7'): "THREE",
    ord('8'): "FOUR",
    ord('9'): "OK_SIGN",
    ord('0'): "POINTING"
}

current_label = None

# -----------------------------------
# 3. Initialize MediaPipe
# -----------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# -----------------------------------
# 4. CSV feature columns
# -----------------------------------

FEATURE_COLUMNS = []

for i in range(21):
    FEATURE_COLUMNS.extend([
        f"x{i}",
        f"y{i}",
        f"z{i}"
    ])

COLUMNS = ["timestamp", "label"] + FEATURE_COLUMNS

# -----------------------------------
# 5. Open webcam
# -----------------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Unable to access webcam!")

print("\nSIGNBRIDGE AI - DATA COLLECTION")
print("--------------------------------")

for key, label in LABELS.items():
    print(f"{chr(key)} = {label}")

print("\nSPACE = Capture sample")
print("Q = Quit")

# -----------------------------------
# 6. Main loop
# -----------------------------------

try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Unable to read webcam.")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        hand_detected = False
        landmarks = None

        if results.multi_hand_landmarks:

            hand_detected = True

            landmarks = results.multi_hand_landmarks[0]

            mp_drawing.draw_landmarks(
                frame,
                landmarks,
                mp_hands.HAND_CONNECTIONS
            )

        # -----------------------------------
        # Display instructions
        # -----------------------------------

        label_text = current_label if current_label else "Select a label"

        cv2.putText(
            frame,
            f"Label: {label_text}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        status = "Hand detected" if hand_detected else "No hand detected"

        cv2.putText(
            frame,
            status,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            "SPACE: Capture | 1-9,0: Select | Q: Quit",
            (20, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.imshow(
            "SignBridge AI - Dataset Collection",
            frame
        )

        key = cv2.waitKey(1) & 0xFF

        # -----------------------------------
        # Select label
        # -----------------------------------

        if key in LABELS:

            current_label = LABELS[key]

            print(f"\nSelected label: {current_label}")

        # -----------------------------------
        # Capture sample
        # -----------------------------------

        elif key == ord(' '):

            if current_label is None:
                print("Please select a label first.")

            elif not hand_detected:
                print("No hand detected. Try again.")

            else:

                features = []

                for landmark in landmarks.landmark:

                    features.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                row = {
                    "timestamp": datetime.now().isoformat(),
                    "label": current_label
                }

                for column, value in zip(
                    FEATURE_COLUMNS,
                    features
                ):
                    row[column] = value

                df = pd.DataFrame([row], columns=COLUMNS)

                df.to_csv(
                    CSV_PATH,
                    mode="a",
                    header=not CSV_PATH.exists(),
                    index=False
                )

                print(
                    f"Sample saved: {current_label}"
                )

        # -----------------------------------
        # Exit
        # -----------------------------------

        elif key == ord('q'):
            break

finally:

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

print("\nDataset collection stopped.")
print("Dataset location:", CSV_PATH)