
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "datasets" /
    "stage1_static" /
    "real_hand_landmarks.csv"
)

MODEL_DIR = ROOT / "ml" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "real_hand_pose_model.pkl"

# =====================================
# 2. LOAD DATASET
# =====================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

data = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# =====================================
# 3. PREPARE FEATURES
# =====================================

feature_columns = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

X = data[feature_columns].astype(float)
y = data["label"]

print("\nClass distribution:")
print(y.value_counts())

# =====================================
# 4. TRAIN TEST SPLIT
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# =====================================
# 5. INITIALIZE MODEL
# =====================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=4,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

# =====================================
# 6. TRAIN MODEL
# =====================================

print("\nTraining real hand-pose model...")

model.fit(X_train, y_train)

print("Training completed!")

# =====================================
# 7. PREDICTION
# =====================================

predictions = model.predict(X_test)

# =====================================
# 8. EVALUATION
# =====================================

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

print("\nClassification Report:")

report = classification_report(
    y_test,
    predictions,
    zero_division=0
)

print(report)

print("\nConfusion Matrix:")

cm = confusion_matrix(
    y_test,
    predictions,
    labels=model.classes_
)

print(pd.DataFrame(
    cm,
    index=model.classes_,
    columns=model.classes_
))

# =====================================
# 9. SAVE MODEL
# =====================================

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Location:", MODEL_PATH)
