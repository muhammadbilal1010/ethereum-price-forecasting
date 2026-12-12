"""Ethereum (ETH) next-day price forecasting.

Downloads ETH-USD history with yfinance, builds lag/rolling features and
compares Random Forest, XGBoost and an MLP using a time-based split.
Educational project only - this is not financial advice.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


def load_features(period="5y"):
    import yfinance as yf
    df = yf.download("ETH-USD", period=period, interval="1d",
                     auto_adjust=True, progress=False)
    if df.empty:
        raise RuntimeError("No ETH-USD data returned. Check your internet connection.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Close", "Volume"]].copy()
    for lag in (1, 2, 3, 7):
        df[f"close_lag_{lag}"] = df["Close"].shift(lag)
    df["rolling_mean_7"] = df["Close"].shift(1).rolling(7).mean()
    df["rolling_mean_14"] = df["Close"].shift(1).rolling(14).mean()
    df["rolling_std_7"] = df["Close"].shift(1).rolling(7).std()
    df["daily_return"] = df["Close"].pct_change().shift(1)
    df["target_next_close"] = df["Close"].shift(-1)
    return df.dropna()


def evaluate(name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"Model": name, "R2": r2_score(y_true, y_pred),
            "MAE": mean_absolute_error(y_true, y_pred),
            "MSE": mse, "RMSE": np.sqrt(mse)}


if __name__ == "__main__":
    df = load_features()
    X = df.drop(columns=["Close", "target_next_close"])
    y = df["target_next_close"]
    split = int(len(df) * 0.8)  # time-based split: train on the past only
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    models = {
        "Random Forest": (RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1), X_train, X_test),
        "XGBoost": (XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                    subsample=0.9, colsample_bytree=0.9, random_state=42), X_train, X_test),
        "MLP Neural Network": (MLPRegressor(hidden_layer_sizes=(128, 64),
                    max_iter=1000, random_state=42), X_train_s, X_test_s),
    }
    rows = []
    for name, (model, Xtr, Xte) in models.items():
        model.fit(Xtr, y_train)
        rows.append(evaluate(name, y_test, model.predict(Xte)))
    results = pd.DataFrame(rows).sort_values("R2", ascending=False)
    print(f"Rows used: {len(df)} (train {len(X_train)}, test {len(X_test)})")
    print(results.to_markdown(index=False, floatfmt=".4f"))
    print(f"\nBest model by R2: {results.iloc[0]['Model']}")
