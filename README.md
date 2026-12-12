# Ethereum (ETH) Price Forecasting

Forecast the next-day Ethereum closing price from lag and rolling-window features, using a time-based split (no shuffling, to avoid leaking the future into training).

Part of a bachelor-level machine learning projects collection by **Muhammad Bilal**.

## Dataset

ETH-USD daily price history downloaded at run time with `yfinance`. Features: lagged closes (1, 2, 3, 7 days), 7/14-day rolling mean and standard deviation, daily return, and trading volume.

## Models

- Random Forest
- XGBoost
- MLP Neural Network

## Approach

- Train/test split (80/20) with a fixed random seed, so results are reproducible.
- Feature scaling (`StandardScaler`) for linear models and neural networks, which need it; tree-based models (Random Forest, XGBoost) use the original features.
- All models are evaluated on the same held-out test set for a fair comparison.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## Results

Run `python main.py` to generate the results. If a `results.md` file is present in this repository, it contains the real output from an actual run of `main.py`.

## Project structure

```
.
├── main.py            # training and evaluation code
├── requirements.txt   # Python dependencies
├── results.md         # real run output (where included)
└── README.md
```

## Author

Muhammad Bilal ([@muhammadbilal1010](https://github.com/muhammadbilal1010))
