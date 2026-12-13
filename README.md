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

- Time-based train/test split (80/20, no shuffling), so the model is only ever tested on days after its training data.
- Feature scaling (`StandardScaler`) for the MLP, which needs it; tree-based models (Random Forest, XGBoost) use the original features.
- All models are evaluated on the same held-out test period with R², MAE, MSE and RMSE; see `results.md` for a real run.

## How to run

```bash
pip install -r requirements.txt
python main.py
```

## Results

See [`results.md`](results.md) for the real output from an actual run on 2026-12-13. Run `python main.py` to reproduce it; numbers may vary slightly with library versions and, for Ethereum, with newer price data.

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
