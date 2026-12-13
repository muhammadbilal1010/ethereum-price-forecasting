# Results

Real output from running `python main.py` locally on 2026-12-13 (ETH-USD daily history downloaded with yfinance at run time; time-based 80/20 split, fixed random seed 42; feature rows span 2021-12-27 to 2026-12-11). Re-running on a later date will use newer price data, so numbers will change.

```text
Rows used: 1811 (train 1448, test 363)
| Model              |     R2 |     MAE |        MSE |     RMSE |
|:-------------------|-------:|--------:|-----------:|---------:|
| MLP Neural Network | 0.9484 | 70.2110 |  9877.2290 |  99.3842 |
| XGBoost            | 0.9407 | 73.4321 | 11361.4268 | 106.5900 |
| Random Forest      | 0.9380 | 77.4026 | 11872.4635 | 108.9608 |

Best model by R2: MLP Neural Network
```

Note: high R² for next-day price levels is expected because tomorrow's price is usually close to today's; it does not mean the direction or size of price moves is predicted this accurately. Educational project only — not financial advice.
