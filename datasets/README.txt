SignBridge AI - 20 label starter data

STAGE 1
- synthetic_hand_landmarks.csv contains 2,000 artificial rows (200 per static-pose class).
- It has 63 numeric feature columns (f00...f62), plus label and sample_id.
- This data is ONLY for testing CSV loading, preprocessing, and training code.
- It is NOT real MediaPipe output and will NOT train a reliable webcam hand-pose recognizer.
- Replace it with real collected webcam landmarks before evaluating recognition.

STAGE 2
- isl_video_manifest_template.csv is intentionally empty except for headers.
- The 10 labels are a vocabulary/collection plan, not verified labels for specific ISL signs.
- Do not invent or synthesize landmark coordinates for these signs.
- Collect real video examples and validate each sign's meaning and regional usage with reliable ISL resources and Deaf/ISL-fluent consultants.
- Many signs use motion, two hands, facial expression, and body posture; preserve video sequences.

STAGE 1 labels:
OPEN_PALM, CLOSED_FIST, THUMB_UP, THUMB_DOWN, ONE, TWO, THREE, FOUR, OK_SIGN, POINTING

STAGE 2 candidate labels:
HELLO, THANK_YOU, PLEASE, SORRY, YES, NO, HELP, WATER, FOOD, STOP

Important:
These candidate labels are not guaranteed to map one-to-one to a single universal ISL sign.
