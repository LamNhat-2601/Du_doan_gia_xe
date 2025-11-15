import os
from src.data_cleaning import load_data, explore_data, clean_data_and_save
from src.visualization import (
    plot_distribution,
    plot_correlation,
    plot_price_by_fuel,
    plot_price_by_seller,
    plot_price_by_transmission,
    plot_box_selling_price,
    plot_box_present_price,
    plot_box_kms,
    plot_box_age
)
from src.model_training import train_and_evaluate

DATA_PATH = "data/car data.csv"


def main():
    print("🚗 Car Price Pipeline\n")

    # 1) Load raw data
    try:
        df_raw = load_data(DATA_PATH)
    except FileNotFoundError:
        print("❌ Không tìm thấy dữ liệu. Hãy đặt file CSV tại:", DATA_PATH)
        print("   Gợi ý cột: Year, Present_Price, Kms_Driven, Owner, Fuel_Type, Seller_Type, Transmission, Selling_Price")
        return

    # 2) Quick EDA
    explore_data(df_raw)

    # 3) Clean & save
    df_clean = clean_data_and_save(df_raw)
    print("\n✅ Dữ liệu sau khi làm sạch (5 dòng đầu):")
    print(df_clean.head())

    # 4) Visualization (hiển thị và lưu PNG vào figures/)
    print("\n📊 Vẽ biểu đồ để khám phá dữ liệu...")
    try:
        plot_box_selling_price(df_clean)
        plot_box_present_price(df_clean)
        plot_box_kms(df_clean)
        plot_box_age(df_clean)

        if all(col in df_raw.columns for col in ["Fuel_Type", "Selling_Price"]):
            plot_price_by_fuel(df_raw)
        if all(col in df_raw.columns for col in ["Seller_Type", "Selling_Price"]):
            plot_price_by_seller(df_raw)
        if all(col in df_raw.columns for col in ["Transmission", "Selling_Price"]):
            plot_price_by_transmission(df_raw)

        plot_distribution(df_clean)
        plot_correlation(df_clean)
    except Exception as viz_err:
        print("⚠️ Lỗi khi vẽ biểu đồ:", viz_err)

    # 5) Train model
    os.makedirs("models", exist_ok=True)
    _ = train_and_evaluate(df_clean, "models/best_model.joblib")

    print("\n🎉 Toàn bộ pipeline đã chạy xong!")
    print("👉 Dùng file predict.py để thử dự đoán giá xe mới.")


if __name__ == "__main__":
    main()