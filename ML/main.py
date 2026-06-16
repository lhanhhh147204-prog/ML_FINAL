import os
import sys
import io
import matplotlib.pyplot as plt
from preprocessing.preprocessor import load_data, preprocess_data
from models.model_trainer import train_and_evaluate_models, analyze_feature_importances, plot_confusion_matrices, plot_roc_curves

def main():
    # Fix unicode printing on Windows
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
    
    print("="*50)
    print("DỰ ÁN MACHINE LEARNING: DỰ ĐOÁN KẾT QUẢ HỌC TẬP")
    print("="*50)

    # 1. Tải dữ liệu
    file_path = "dataset.csv"
    if not os.path.exists(file_path):
        print(f"Lỗi: Không tìm thấy file dữ liệu '{file_path}'")
        return

    print("\\n[1] Đang tải dữ liệu...")
    df = load_data(file_path)
    print(f"Dữ liệu tải thành công. Kích thước: {df.shape}")

    # 2. Tiền xử lý dữ liệu
    print("\\n[2] Đang tiền xử lý dữ liệu (Điền khuyết, Mã hóa One-Hot, Cân bằng SMOTE, Chuẩn hóa)...")
    X_train, X_test, y_train, y_test, feature_names = preprocess_data(df, target_col='Exam_Score', classification_threshold=60)
    print(f"Kích thước tập Train (đã cân bằng): {X_train.shape[0]} mẫu")
    print(f"Kích thước tập Test: {X_test.shape[0]} mẫu")

    # 3. Huấn luyện và đánh giá mô hình
    print("\\n[3] Bắt đầu huấn luyện các mô hình Machine Learning (bao gồm XGBoost & LightGBM)...")
    trained_models, results, predictions, probabilities = train_and_evaluate_models(X_train, X_test, y_train, y_test)

    # In ra bảng tổng kết hiệu suất
    print("\\n" + "="*50)
    print("TỔNG KẾT HIỆU SUẤT MÔ HÌNH (ACCURACY)")
    print("="*50)
    for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"- {name}: {acc*100:.2f}%")

    # 4. Trực quan hóa kết quả
    print("\\n[4] Đang vẽ các biểu đồ đánh giá (ROC Curve & Confusion Matrix)...")
    plot_confusion_matrices(predictions, y_test)
    plot_roc_curves(probabilities, y_test)

    # 5. Phân tích yếu tố ảnh hưởng
    print("\\n[5] Đang phân tích Yếu tố ảnh hưởng (Feature Importances)...")
    # Lấy mô hình XGBoost để phân tích, nếu không có thì lấy Random Forest
    rf_model = trained_models.get("XGBoost") or trained_models.get("Random Forest")
    if rf_model:
        analyze_feature_importances(rf_model, feature_names)

    print("\\nHoàn thành dự án!")

if __name__ == "__main__":
    main()
