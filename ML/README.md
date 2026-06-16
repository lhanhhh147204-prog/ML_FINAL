# Dự án Machine Learning: Dự đoán Kết quả Học tập (Student Performance Prediction)

Dự án này sử dụng các mô hình Học máy (Machine Learning) để dự đoán sinh viên Đậu/Rớt dựa trên các thông số như giờ học, số ngày vắng mặt, thói quen sinh hoạt và hồ sơ cá nhân. 

Điểm nổi bật của dự án này là việc phát hiện và xử lý triệt để hiện tượng **Mất cân bằng dữ liệu (Imbalanced Data)** bằng thuật toán **SMOTE**, kết hợp với việc so sánh hiệu năng giữa các mô hình truyền thống (Decision Tree, SVM...) và các mô hình Boosting hiện đại (XGBoost, LightGBM).

---

## 🛠 Yêu cầu Hệ thống (Prerequisites)

- Máy tính đã cài đặt sẵn **Python** (phiên bản 3.8 trở lên).
- Trình soạn thảo mã nguồn (đề xuất: VS Code).

---

## 🚀 Hướng dẫn Cài đặt và Chạy code

### Bước 1: Mở Terminal
Mở thư mục dự án `ML` trong VS Code. Mở cửa sổ Terminal (phím tắt: `` Ctrl + ` ``) và đảm bảo đường dẫn đang ở đúng thư mục dự án:
```bash
C:\Users\lehoa\ML>
```

### Bước 2: Cài đặt thư viện
Chạy câu lệnh dưới đây để tự động cài đặt tất cả các thư viện cần thiết (Chỉ cần chạy 1 lần duy nhất):
```bash
pip install -r requirements.txt
```

### Bước 3: Khởi chạy Dự án
Gõ lệnh sau vào Terminal và nhấn Enter:
```bash
python main.py
```

---

## 📊 Cấu trúc Luồng chạy (Pipeline)
Sau khi nhấn chạy, chương trình sẽ tự động thực hiện 5 bước công nghiệp:
1. **Tải dữ liệu:** Đọc file `dataset.csv`.
2. **Tiền xử lý:** Điền giá trị khuyết thiếu, mã hóa dữ liệu phân loại (One-hot encoding), chuẩn hóa tính năng (Scaling) và **Cân bằng dữ liệu với SMOTE**.
3. **Huấn luyện Mô hình:** Huấn luyện đồng loạt 6 mô hình: Decision Tree, Random Forest, SVM, Logistic Regression, XGBoost, LightGBM.
4. **Báo cáo Hiệu suất:** In ra màn hình Terminal chỉ số Accuracy, Precision, Recall và F1-Score của từng mô hình.
5. **Vẽ Biểu đồ Trực quan:** Máy tính tự động phân tích và xuất ra các file hình ảnh báo cáo.

---

## 📂 Kết quả đầu ra (Outputs)
Khi Terminal thông báo **"Hoàn thành dự án!"**, bạn có thể cuộn lên xem kết quả phân tích trong Terminal. 
Đồng thời, dự án sẽ tự động sinh ra **3 file ảnh** ở thư mục gốc để bạn dùng cho báo cáo/slide:
*   `confusion_matrices.png`: Ma trận nhầm lẫn của tất cả 6 mô hình.
*   `roc_curves.png`: Đánh giá đường cong ROC và chỉ số AUC.
*   `feature_importances.png`: Trực quan hóa các yếu tố tác động lớn nhất đến việc học sinh thi rớt (Trích xuất từ mô hình).

---
*Lưu ý: Đọc thêm file `Data_Analysis_Insights.md` để hiểu sâu hơn về tư duy phản biện (Critical Thinking) trong việc phân tích bộ dữ liệu này trước khi đem đi báo cáo.*
