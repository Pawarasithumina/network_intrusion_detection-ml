import joblib
import pytest
from sklearn.ensemble import RandomForestClassifier

import src.predict as predict_module
from src.data_generator import generate_network_data
from src.predict import predict_traffic
from src.train import FEATURES, TARGET


def test_predict_traffic_with_temporary_model(tmp_path):
    df = generate_network_data(n_samples=500)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(df[FEATURES], df[TARGET])

    model_path = tmp_path / "intrusion_model.joblib"
    joblib.dump(model, model_path)

    sample = df.loc[df[TARGET] == 1, FEATURES].iloc[[0]]
    result = predict_traffic(**sample.iloc[0].to_dict(), model_path=str(model_path))
    expected_probability = model.predict_proba(sample)[0][1]

    assert result["prediction"] == "Intrusion"
    assert result["intrusion_probability"] == pytest.approx(expected_probability)
    assert 0 <= result["intrusion_probability"] <= 1


def test_predict_traffic_uses_default_model_path(tmp_path, monkeypatch):
    df = generate_network_data(n_samples=100)
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(df[FEATURES], df[TARGET])

    model_path = tmp_path / "intrusion_model.joblib"
    joblib.dump(model, model_path)
    monkeypatch.setattr(predict_module, "MODEL_PATH", model_path)

    result = predict_traffic(
        duration=0.3,
        src_bytes=4000,
        dst_bytes=100,
        packet_count=100,
        failed_logins=5,
    )

    assert result["prediction"] in {"Intrusion", "Normal"}
    assert 0.0 <= result["intrusion_probability"] <= 1.0


def test_predict_traffic_missing_model_raises_file_not_found(tmp_path):
    model_path = tmp_path / "missing_model.joblib"

    with pytest.raises(FileNotFoundError, match="Model not found"):
        predict_traffic(
            duration=0.3,
            src_bytes=4000,
            dst_bytes=100,
            packet_count=100,
            failed_logins=5,
            model_path=model_path,
        )
