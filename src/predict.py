
from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "intrusion_model.joblib"


def predict_traffic(
    duration,
    src_bytes,
    dst_bytes,
    packet_count,
    failed_logins,
    model_path=None,
):
    """Predict whether a network connection is an intrusion."""

    if model_path is None:
        model_path = MODEL_PATH

    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            "Model not found. Run: python -m src.train"
        )

    model = joblib.load(model_path)

    sample = pd.DataFrame([{
        "duration": duration,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "packet_count": packet_count,
        "failed_logins": failed_logins,
    }])

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][1]

    label = "Intrusion" if prediction == 1 else "Normal"

    return {
        "prediction": label,
        "intrusion_probability": float(probability),
    }


if __name__ == "__main__":
    result = predict_traffic(
        duration=0.3,
        src_bytes=4000,
        dst_bytes=100,
        packet_count=100,
        failed_logins=5,
    )

    print("Prediction:", result["prediction"])
    print(
        "Intrusion probability:",
        f"{result['intrusion_probability']:.2%}",
    )
