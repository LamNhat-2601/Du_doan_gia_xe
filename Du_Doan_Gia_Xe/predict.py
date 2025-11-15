# predict.py — nhập tay & in kết quả VND (tự đổi từ lakh INR -> VND nếu cần)
# -*- coding: utf-8 -*-
import os
import sys
import joblib
import pandas as pd
from datetime import datetime

# ==== CẤU HÌNH NHANH ====
MODEL_PATH = "models/best_model.joblib"
SCALER_PATH = "models/scaler.joblib"

# Nếu model dự đoán ra đơn vị gì?
#   - "lakh_inr": đầu ra là lakh INR -> sẽ đổi sang VND khi in
#   - "vnd"     : đầu ra đã là VND -> in thẳng
MODEL_UNIT = "lakh_inr"
VND_PER_INR = 300.0  # tỉ giá quy đổi (có thể chỉnh)

EXPECTED_COLUMNS = [
    "Present_Price", "Kms_Driven", "Owner", "Car_Age",
    "Fuel_Type_Diesel", "Fuel_Type_Petrol",
    "Seller_Type_Individual", "Transmission_Manual"
]

# ========= Nhập tay tiện dụng =========
def ask_float(prompt: str, default: float) -> float:
    while True:
        s = input(f"{prompt} [{default}]: ").strip()
        if not s:
            return float(default)
        try:
            return float(s.replace(",", ""))
        except ValueError:
            print("  ⚠️  Hãy nhập số hợp lệ (có thể có dấu phẩy).")

def ask_int(prompt: str, default: int) -> int:
    while True:
        s = input(f"{prompt} [{default}]: ").strip()
        if not s:
            return int(default)
        try:
            return int(s.replace(",", ""))
        except ValueError:
            print("  ⚠️  Hãy nhập số nguyên hợp lệ.")

def ask_choice(prompt: str, choices: list, default: str) -> str:
    disp = "/".join(choices)
    default = default if default in choices else choices[0]
    while True:
        s = input(f"{prompt} ({disp}) [{default}]: ").strip()
        if not s:
            return default
        val = s.title()
        if val in choices:
            return val
        print(f"  ⚠️  Chọn 1 trong: {disp}")

# ========= Tiền xử lý & dự đoán =========
def preprocess(car_info: dict) -> pd.DataFrame:
    # Tính Car_Age từ Year nếu cần
    if "Year" in car_info and "Car_Age" not in car_info:
        car_info["Car_Age"] = datetime.now().year - int(car_info["Year"])
        car_info.pop("Year", None)

    df = pd.DataFrame([car_info])
    df = pd.get_dummies(df, drop_first=True)
    df = df.reindex(columns=EXPECTED_COLUMNS, fill_value=0)

    for c in ["Present_Price", "Kms_Driven", "Owner", "Car_Age"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)
    return df

def convert_pred_to_vnd(y_raw: float) -> float:
    if MODEL_UNIT == "lakh_inr":
        return float(y_raw) * 100_000.0 * VND_PER_INR
    return float(y_raw)  # MODEL_UNIT = "vnd"

def format_vnd(v: float) -> str:
    return f"{float(v):,.0f} VND"

def predict(car_info: dict) -> float:
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("❌ Không tìm thấy model/scaler. Hãy chạy `python main.py` để train trước.")
        sys.exit(1)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    X = preprocess(car_info)
    X_scaled = scaler.transform(X.values)  # dùng numpy array để tránh cảnh báo 'feature names'
    y_raw = float(model.predict(X_scaled)[0])
    y_vnd = convert_pred_to_vnd(y_raw)
    return y_vnd

# ========= Chạy chương trình =========
if __name__ == "__main__":
    print("📝 Nhập thông tin xe (Enter để dùng gợi ý trong ngoặc vuông):")
    year   = ask_int("Năm sản xuất", datetime.now().year - 5)
    price  = ask_float("Giá hiện tại (VND)", 600_000_000)
    kms    = ask_float("Số km đã đi", 40_000)
    owner  = ask_int("Số đời chủ (0/1/2)", 0)
    fuel   = ask_choice("Loại nhiên liệu", ["Petrol", "Diesel", "CNG"], "Petrol")
    seller = ask_choice("Loại người bán", ["Individual", "Dealer"], "Individual")
    trans  = ask_choice("Hộp số", ["Manual", "Automatic"], "Manual")

    car = {
        "Year": year,
        "Present_Price": price,  # VND
        "Kms_Driven": kms,
        "Owner": owner,
        "Fuel_Type": fuel,
        "Seller_Type": seller,
        "Transmission": trans,
    }

    print("\n🔧 Tham số dự đoán:")
    for k, v in car.items():
        print(f"  - {k}: {v}")

    y_vnd = predict(car)
    print("\n💵 Kết quả dự đoán (VND):")
    print(f"  • {format_vnd(y_vnd)}")
