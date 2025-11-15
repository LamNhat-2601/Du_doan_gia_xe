# src/data_cleaning.py
# -*- coding: utf-8 -*-
import os
from typing import List

import numpy as np
import pandas as pd

DATA_DIR = "data"
CLEAN_FILE = os.path.join(DATA_DIR, "clean_car_data.csv")


def load_data(path: str) -> pd.DataFrame:
    """
    Load raw CSV from `path`.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {path}")
    df = pd.read_csv(path)
    print(f"✅ Đã nạp dữ liệu: {path} | shape={df.shape}")
    return df


def explore_data(df: pd.DataFrame) -> None:
    """
    In ra mô tả nhanh để kiểm tra dữ liệu ban đầu.
    """
    print("\n🔎 Thống kê nhanh:")
    try:
        print(df.describe(include="all").T.head(20))
    except Exception:
        print(df.describe().T.head(20))

    print("\n🔎 Kiểu dữ liệu:")
    print(df.dtypes)

    print("\n🔎 Số lượng NA theo cột:")
    print(df.isna().sum())


def _ensure_columns(df: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Đảm bảo tất cả cột trong `columns` đều có mặt trong df (nếu thiếu thì thêm với 0).
    """
    for c in columns:
        if c not in df.columns:
            df[c] = 0
    return df


def _clip_outliers_iqr(series: pd.Series) -> pd.Series:
    """
    Cắt bớt ngoại lai theo IQR.
    """
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    return series.clip(lower, upper)


def clean_data_and_save(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Làm sạch & chuẩn hoá dữ liệu theo cấu trúc dự kiến của predict.py.
    Trả về DataFrame đã sẵn sàng train, và lưu thành data/clean_car_data.csv.
    """
    df = df_raw.copy()

    # Chuẩn hoá tên cột phổ biến
    rename_map = {
        "Selling Price": "Selling_Price",
        "Present Price": "Present_Price",
        "Kms Driven": "Kms_Driven",
        "Fuel Type": "Fuel_Type",
        "Seller Type": "Seller_Type",
        "Transmission": "Transmission",
        "Owner Type": "Owner",
        "Owners": "Owner",
        "Year_of_Registration": "Year",
    }
    df.rename(columns=rename_map, inplace=True)

    # Xoá dòng trống hoàn toàn, strip text
    df.dropna(how="all", inplace=True)
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].astype(str).str.strip()

    # Bổ sung Car_Age
    if "Car_Age" not in df.columns:
        if "Year" in df.columns:
            current_year = pd.Timestamp.now().year
            df["Car_Age"] = current_year - df["Year"].astype(int)
        else:
            df["Car_Age"] = 5  

    # Ép kiểu số cho các cột số nếu tồn tại
    for col in ["Present_Price", "Kms_Driven", "Owner", "Selling_Price", "Car_Age"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Điền NA bằng median cho cột số
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Cắt ngoại lai nhẹ nhàng cho vài cột
    for col in ["Present_Price", "Kms_Driven", "Selling_Price", "Car_Age"]:
        if col in df.columns:
            df[col] = _clip_outliers_iqr(df[col])

    # One-hot 3 cột phân loại chính
    cat_cols = []
    if "Fuel_Type" in df.columns:
        cat_cols.append("Fuel_Type")
    if "Seller_Type" in df.columns:
        cat_cols.append("Seller_Type")
    if "Transmission" in df.columns:
        cat_cols.append("Transmission")

    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Đảm bảo đúng bộ feature theo predict.py
    expected_features = [
        "Present_Price", "Kms_Driven", "Owner", "Car_Age",
        "Fuel_Type_Diesel", "Fuel_Type_Petrol",
        "Seller_Type_Individual", "Transmission_Manual"
    ]
    df = _ensure_columns(df, expected_features)

    if "Selling_Price" not in df.columns:
        raise ValueError("Thiếu cột mục tiêu 'Selling_Price' trong dữ liệu!")
    columns_to_keep = ["Selling_Price"] + expected_features
    df = df[columns_to_keep].copy()

    df.drop_duplicates(inplace=True)

    # Lưu
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(CLEAN_FILE, index=False)
    print(f"💾 Đã lưu dữ liệu sạch tại: {CLEAN_FILE} | shape={df.shape}")
    return df