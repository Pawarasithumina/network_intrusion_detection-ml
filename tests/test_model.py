
import pandas as pd
import pytest

from src.data_generator import generate_network_data
from src.train import train_model, FEATURES


def test_dataset_generation():
    df = generate_network_data(n_samples=100)

    assert len(df) == 100
    assert "is_intrusion" in df.columns
    assert set(df["is_intrusion"].unique()) == {0, 1}


def test_dataset_features():
    df = generate_network_data()

    for feature in FEATURES:
        assert feature in df.columns


def test_dataset_has_no_missing_values():
    df = generate_network_data()

    assert not df.isnull().any().any()


def test_model_training(tmp_path):
    df = generate_network_data(n_samples=500)

    data_path = tmp_path / "test_data.csv"
    df.to_csv(data_path, index=False)

    model, metrics = train_model(data_path)

    assert model is not None
    assert 0 <= metrics["accuracy"] <= 1


def test_model_prediction(tmp_path):
    df = generate_network_data(n_samples=500)

    data_path = tmp_path / "test_data.csv"
    df.to_csv(data_path, index=False)

    model, _ = train_model(data_path)

    sample = pd.DataFrame([{
        "duration": 0.3,
        "src_bytes": 4000,
        "dst_bytes": 100,
        "packet_count": 100,
        "failed_logins": 5,
    }])

    prediction = model.predict(sample)

    assert prediction[0] in [0, 1]
