# src/visualization.py
# -*- coding: utf-8 -*-
import os

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from matplotlib.ticker import FuncFormatter

# ---- Global style ----
sns.set(context="notebook", style="whitegrid")
plt.rcParams["figure.figsize"] = (9, 6)
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["figure.autolayout"] = True

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# -------- Đơn vị & formatter (VND -> TR) --------
VND_PER_INR = 300.0
LAKH_TO_VND = 100_000 * VND_PER_INR  # 1 lakh INR = 100.000 INR

def _ensure_vnd_series(s: pd.Series) -> pd.Series:
    """
    Nếu thang đo còn nhỏ (max < 1e6) ta coi dữ liệu là 'lakh INR' và đổi sang VND.
    Dùng cho các cột giá: Selling_Price, Present_Price.
    """
    s = pd.to_numeric(s, errors="coerce")
    return s * LAKH_TO_VND if s.dropna().max() < 1_000_000 else s

def _vnd_to_tr(v: float) -> float:
    return float(v) / 1_000_000.0

def _tr_str(v: float) -> str:
    """3_000_000 -> '3TR'; 3_500_000 -> '3.5TR' (bỏ .0 dư)."""
    tr = _vnd_to_tr(v)
    s = f"{tr:.1f}".rstrip("0").rstrip(".")
    return f"{s}TR"

def _tr_formatter(x, pos):
    return _tr_str(x)

TR_FORMATTER = FuncFormatter(_tr_formatter)

def _save_show(fig: plt.Figure, name: str):
    """Lưu ảnh vào figures/<name>.png và hiển thị."""
    path = os.path.join(FIG_DIR, f"{name}.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.show()

def _annotate_bars(ax, compact_tr: bool = True, show_unit: bool = False):
    """
    Ghi nhãn trên đỉnh cột; mặc định rút gọn theo TR, không kèm 'VND' để ngắn gọn.
    """
    for p in ax.patches:
        v = p.get_height()
        label_core = _tr_str(v) if compact_tr else f"{v:,.0f}"
        label = f"{label_core} VND" if show_unit else label_core
        ax.annotate(
            label,
            (p.get_x() + p.get_width() / 2.0, v),
            ha="center", va="bottom", fontsize=9,
            xytext=(0, 4), textcoords="offset points", clip_on=True
        )

# ------------------ Boxplots ------------------
def plot_box_selling_price(df: pd.DataFrame):
    sp_vnd = _ensure_vnd_series(df["Selling_Price"])
    fig, ax = plt.subplots()
    sns.boxplot(x=sp_vnd, ax=ax)
    ax.set_title("Phân phối giá bán (TR VND)")
    ax.set_xlabel("Giá bán (TR VND)")
    ax.xaxis.set_major_formatter(TR_FORMATTER)
    sns.despine(left=True, bottom=False)
    _save_show(fig, "box_selling_price")

def plot_box_present_price(df: pd.DataFrame):
    pp_vnd = _ensure_vnd_series(df["Present_Price"])
    fig, ax = plt.subplots()
    sns.boxplot(x=pp_vnd, ax=ax)
    ax.set_title("Phân phối giá hiện tại (TR VND)")
    ax.set_xlabel("Giá hiện tại (TR VND)")
    ax.xaxis.set_major_formatter(TR_FORMATTER)
    sns.despine(left=True, bottom=False)
    _save_show(fig, "box_present_price")

def plot_box_kms(df: pd.DataFrame):
    fig, ax = plt.subplots()
    sns.boxplot(x=df["Kms_Driven"], ax=ax)
    ax.set_title("Phân phối số km đã đi (Kms_Driven)")
    ax.set_xlabel("Km đã đi")
    sns.despine(left=True, bottom=False)
    _save_show(fig, "box_kms_driven")

def plot_box_age(df: pd.DataFrame):
    age = df["Car_Age"] if "Car_Age" in df.columns else (pd.Timestamp.now().year - df["Year"])
    fig, ax = plt.subplots()
    sns.boxplot(x=age, ax=ax)
    ax.set_title("Phân phối tuổi xe (Car_Age)")
    ax.set_xlabel("Năm tuổi")
    sns.despine(left=True, bottom=False)
    _save_show(fig, "box_car_age")

# ------------------ Barplots theo nhóm ------------------
def plot_price_by_fuel(df: pd.DataFrame):
    if "Fuel_Type" not in df.columns or "Selling_Price" not in df.columns:
        return
    tmp = pd.DataFrame({
        "Fuel_Type": df["Fuel_Type"],
        "Selling_Price_VND": _ensure_vnd_series(df["Selling_Price"]),
    })
    order = tmp.groupby("Fuel_Type")["Selling_Price_VND"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots()
    sns.barplot(
        data=tmp, x="Fuel_Type", y="Selling_Price_VND",
        order=order, estimator=np.mean, errorbar=None, ax=ax  # ci=None -> errorbar=None
    )
    ax.set_title("Giá bán trung bình theo loại nhiên liệu (TR VND)")
    ax.set_xlabel("Loại nhiên liệu")
    ax.set_ylabel("Giá bán trung bình (TR VND)")
    ax.yaxis.set_major_formatter(TR_FORMATTER)
    _annotate_bars(ax)  # gọn: 'x.xTR'
    sns.despine()
    _save_show(fig, "price_by_fuel_type")

def plot_price_by_seller(df: pd.DataFrame):
    if "Seller_Type" not in df.columns or "Selling_Price" not in df.columns:
        return
    tmp = pd.DataFrame({
        "Seller_Type": df["Seller_Type"],
        "Selling_Price_VND": _ensure_vnd_series(df["Selling_Price"]),
    })
    order = tmp.groupby("Seller_Type")["Selling_Price_VND"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots()
    sns.barplot(
        data=tmp, x="Seller_Type", y="Selling_Price_VND",
        order=order, estimator=np.mean, errorbar=None, ax=ax
    )
    ax.set_title("Giá bán trung bình theo loại người bán (TR VND)")
    ax.set_xlabel("Người bán")
    ax.set_ylabel("Giá bán trung bình (TR VND)")
    ax.yaxis.set_major_formatter(TR_FORMATTER)
    _annotate_bars(ax)
    sns.despine()
    _save_show(fig, "price_by_seller_type")

def plot_price_by_transmission(df: pd.DataFrame):
    if "Transmission" not in df.columns or "Selling_Price" not in df.columns:
        return
    tmp = pd.DataFrame({
        "Transmission": df["Transmission"],
        "Selling_Price_VND": _ensure_vnd_series(df["Selling_Price"]),
    })
    order = tmp.groupby("Transmission")["Selling_Price_VND"].mean().sort_values(ascending=False).index
    fig, ax = plt.subplots()
    sns.barplot(
        data=tmp, x="Transmission", y="Selling_Price_VND",
        order=order, estimator=np.mean, errorbar=None, ax=ax
    )
    ax.set_title("Giá bán trung bình theo hộp số (TR VND)")
    ax.set_xlabel("Hộp số")
    ax.set_ylabel("Giá bán trung bình (TR VND)")
    ax.yaxis.set_major_formatter(TR_FORMATTER)
    _annotate_bars(ax)
    sns.despine()
    _save_show(fig, "price_by_transmission")

# ------------------ Phân phối ------------------
def plot_distribution(df: pd.DataFrame):
    cols = [c for c in ["Selling_Price", "Present_Price", "Kms_Driven", "Car_Age"] if c in df.columns]
    for c in cols:
        fig, ax = plt.subplots()
        series = df[c]
        if c in ["Selling_Price", "Present_Price"]:
            series = _ensure_vnd_series(series)
            sns.histplot(series, kde=True, ax=ax, bins=30)
            ax.xaxis.set_major_formatter(TR_FORMATTER)
            ax.set_xlabel(f"{c} (TR VND)")
        else:
            sns.histplot(series, kde=True, ax=ax, bins=30)
            ax.set_xlabel(c)
        ax.set_title(f"Phân phối {c}")
        ax.set_ylabel("Tần suất")
        sns.despine()
        _save_show(fig, f"dist_{c.lower()}")

# ------------------ Ma trận tương quan (đủ số nhưng gọn) ------------------
def plot_correlation(
    df: pd.DataFrame,
    method: str = "spearman",      
    log_skewed: bool = True,      
    digits: int = 2,              
    use_upper_triangle: bool = True
):
    # chọn cột chính nếu có, nếu không fallback toàn bộ số
    use_cols = [c for c in ["Selling_Price", "Present_Price", "Kms_Driven", "Owner", "Car_Age"] if c in df.columns]
    num_df = df[use_cols].copy() if len(use_cols) >= 2 else df.select_dtypes(include=[np.number]).copy()

    # đổi về VND cho giá nếu thang đo nhỏ
    for col in ["Selling_Price", "Present_Price"]:
        if col in num_df.columns:
            num_df[col] = _ensure_vnd_series(num_df[col])

    # log1p cho biến lệch
    if log_skewed:
        for col in ["Selling_Price", "Present_Price", "Kms_Driven"]:
            if col in num_df.columns:
                num_df[col] = np.log1p(num_df[col])

    # tính tương quan
    corr = num_df.corr(method=method)

    # sắp xếp cột theo |corr| với Selling_Price (nếu có)
    sort_by = "Selling_Price"
    if sort_by in corr.columns:
        order = corr[sort_by].abs().sort_values(ascending=False).index.tolist()
        corr = corr.loc[order, order]

    # mask tam giác trên
    mask = np.triu(np.ones_like(corr, dtype=bool)) if use_upper_triangle else None

    # kích thước động theo số cột (đỡ chật)
    n = corr.shape[0]
    fig_w = max(6, 1.2 * n + 2)
    fig_h = max(5, 1.1 * n + 1)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        corr, mask=mask,
        annot=True, fmt=f".{digits}f",
        cmap="RdBu_r", vmin=-1, vmax=1, center=0,
        square=True, linewidths=.5,
        cbar_kws={"shrink": .85, "ticks": [-1, -0.5, 0, 0.5, 1]},
        annot_kws={"size": 9},
        ax=ax
    )
    ax.set_title("Ma trận tương quan (gọn, đầy đủ số)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    _save_show(fig, "correlation_heatmap")
