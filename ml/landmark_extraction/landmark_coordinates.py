import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

frame_count = 0

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        print("Unable to access webcam")
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:

        for hand_index, hand_landmarks in enumerate(
            results.multi_hand_landmarks
        ):

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            frame_count += 1

            if frame_count % 30 == 0:

                print("\nHand detected!")

                for landmark_id, landmark in enumerate(
                    hand_landmarks.landmark
                ):

                    print(
                        f"Point {landmark_id}: "
                        f"X={landmark.x:.4f}, "
                        f"Y={landmark.y:.4f}, "
                        f"Z={landmark.z:.4f}"
                    )

    cv2.imshow("SignBridge AI - Landmark Extraction", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()