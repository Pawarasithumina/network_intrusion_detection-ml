
from pathlib import Path

import numpy as np
import pandas as pd


def generate_network_data(
    n_samples=2000,
    random_state=42,
):
    """Generate synthetic network traffic records."""

    rng = np.random.default_rng(random_state)

    normal_count = n_samples // 2
    intrusion_count = n_samples - normal_count

    normal = pd.DataFrame({
        "duration": rng.exponential(2, normal_count),
        "src_bytes": rng.normal(500, 150, normal_count).clip(0),
        "dst_bytes": rng.normal(1200, 300, normal_count).clip(0),
        "packet_count": rng.poisson(20, normal_count),
        "failed_logins": rng.binomial(2, 0.05, normal_count),
        "is_intrusion": 0,
    })

    intrusion = pd.DataFrame({
        "duration": rng.exponential(0.5, intrusion_count),
        "src_bytes": rng.normal(3000, 1000, intrusion_count).clip(0),
        "dst_bytes": rng.normal(200, 100, intrusion_count).clip(0),
        "packet_count": rng.poisson(80, intrusion_count),
        "failed_logins": rng.poisson(4, intrusion_count),
        "is_intrusion": 1,
    })

    data = pd.concat(
        [normal, intrusion],
        ignore_index=True,
    )

    return data.sample(
        frac=1,
        random_state=random_state,
    ).reset_index(drop=True)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    output = root / "data" / "raw" / "network_traffic.csv"

    output.parent.mkdir(parents=True, exist_ok=True)

    df = generate_network_data()
    df.to_csv(output, index=False)

    print("Dataset generated successfully!")
    print("Shape:", df.shape)
    print("\nClass distribution:")
    print(df["is_intrusion"].value_counts())
    print("\nSaved to:", output)
