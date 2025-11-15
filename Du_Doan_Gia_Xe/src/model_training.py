import os
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

MODELS_DIR = "models"
SCALER_FILE = os.path.join(MODELS_DIR, "scaler.joblib")

def _pick_best_model(X_train, y_train):
    """
    Thử vài mô hình đơn giản và chọn mô hình có RMSE CV thấp nhất.
    """
    candidates = {
        "Ridge(alpha=1.0)": Ridge(alpha=1.0, random_state=42),
        "Lasso(alpha=0.001)": Lasso(alpha=0.001, random_state=42, max_iter=10000),
        "RandomForest(200)": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    }
    scores = {}
    for name, model in candidates.items():
        neg_mse = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_mean_squared_error", n_jobs=-1)
        rmse = np.sqrt(-neg_mse).mean()
        scores[name] = rmse
        print(f"CV RMSE {name}: {rmse:.4f}")
    best = min(scores, key=scores.get)
    print(f"➡️  Chọn mô hình tốt nhất: {best}")
    return candidates[best], best

def train_and_evaluate(df_clean: pd.DataFrame, model_path: str):
    """
    Train theo bộ feature đã làm sạch (khớp predict.py), scale và lưu scaler + model.
    """
    feature_cols = [
        "Present_Price", "Kms_Driven", "Owner", "Car_Age",
        "Fuel_Type_Diesel", "Fuel_Type_Petrol",
        "Seller_Type_Individual", "Transmission_Manual"
    ]
    target_col = "Selling_Price"

    X = df_clean[feature_cols].values
    y = df_clean[target_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Chuẩn hoá (để khớp với predict.py sẽ dùng scaler)
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(scaler, SCALER_FILE)
    print(f"💾 Đã lưu scaler vào: {SCALER_FILE}")

    # Chọn mô hình
    best_model, best_name = _pick_best_model(X_train_sc, y_train)

    # Train & eval
    best_model.fit(X_train_sc, y_train)
    y_pred = best_model.predict(X_test_sc)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"🎯 Test RMSE: {rmse:.4f}")
    print(f"📈 Test R^2:  {r2:.4f}")

    # Lưu model
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    joblib.dump(best_model, model_path)
    print(f"💾 Đã lưu model vào: {model_path} (Mô hình: {best_name})")

    return best_model