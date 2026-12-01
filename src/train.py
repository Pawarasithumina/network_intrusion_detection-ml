
import joblib
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "network_traffic.csv"
MODEL_PATH = ROOT / "models" / "intrusion_model.joblib"

FEATURES = [
    "duration",
    "src_bytes",
    "dst_bytes",
    "packet_count",
    "failed_logins",
]

TARGET = "is_intrusion"


def train_model(data_path=DATA_PATH):
    """Train and evaluate the intrusion detection model."""

    df = pd.read_csv(data_path)

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
 # Build a pipeline for scaling features and classifying network traffic.
    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight="balanced",
            ),
        ),
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "confusion_matrix": confusion_matrix(
            y_test, predictions
        ).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            zero_division=0,
        ),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return model, metrics


if __name__ == "__main__":
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Run: python -m src.data_generator"
        )

    model, results = train_model()

    print("Model training completed!")
    print(f"Accuracy: {results['accuracy']:.4f}")

    print("\nConfusion Matrix:")
    print(results["confusion_matrix"])

    print("\nClassification Report:")
    print(results["classification_report"])

    print("\nModel saved to:", MODEL_PATH)
