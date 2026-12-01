
# Network Intrusion Detection ML

A machine learning classification project that identifies
potentially suspicious network traffic using a Random Forest model.

## Project Overview

This project demonstrates a basic machine learning workflow
for network intrusion classification using synthetic data.

The model classifies network connections into:

- Normal traffic (0)
- Intrusion traffic (1)

**Note:** The dataset is synthetically generated for educational
purposes. This project is not a production-ready security system.

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Pytest

## Project Structure

```text
network-intrusion-detection-ml/
├── data/
├── models/
├── notebooks/
├── src/
│   ├── data_generator.py
│   ├── train.py
│   └── predict.py
├── tests/
├── README.md
├── requirements.txt
└── .gitignore
```

## Setup

Clone the repository:

```bash
git clone <your-repository-url>
cd network-intrusion-detection-ml
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Generate Dataset

```bash
python -m src.data_generator
```

## Train Model

```bash
python -m src.train
```

## Run Prediction

```bash
python -m src.predict
```

## Run Tests

```bash
pytest -q
```

## Input Features

| Feature | Description |
|---|---|
| duration | Connection duration |
| src_bytes | Source bytes |
| dst_bytes | Destination bytes |
| packet_count | Number of packets |
| failed_logins | Failed login attempts |

## Future Improvements

- Use a real network traffic dataset.
- Compare multiple classification algorithms.
- Add feature importance analysis.
- Build a simple interactive dashboard.
- Improve model evaluation.

## Disclaimer

This project uses synthetic data and is intended
for educational and demonstration purposes only.
