# Ghi chú Chuyên sâu về Dữ liệu và Mô hình (Expert Insights)

Tài liệu này lưu trữ các phân tích kỹ thuật chuyên sâu về bộ dữ liệu `dataset.csv` và hành vi của các mô hình Machine Learning trong dự án. Nó cực kỳ hữu ích để bạn đưa vào báo cáo môn học nhằm thể hiện tư duy phản biện (Critical Thinking) đối với dữ liệu.

## 1. Vấn đề 1: Độ chính xác ảo tưởng (The Illusion of 99% Accuracy)
Trong lần chạy đầu tiên, các mô hình đạt độ chính xác ~99.8%. Trong thực tế, kết quả học tập của con người bị ảnh hưởng bởi rất nhiều yếu tố ngoại cảnh khó lường, do đó một mô hình đạt 99% thường là dấu hiệu của "Red Flag" (Báo động đỏ).
**Nguyên nhân:**
- Sự tồn tại của cột `Previous_Scores` (Điểm số trước đây) trong dữ liệu gây ra hiện tượng **Rò rỉ dữ liệu (Data Leakage)**. Mô hình chỉ cần "nhìn" vào điểm cũ để đoán điểm mới mà phớt lờ hoàn toàn các thói quen sinh hoạt (Sleep Hours, Hours Studied...).

## 2. Vấn đề 2: "Sự lười biếng" của mô hình do Mất cân bằng dữ liệu (Imbalanced Data)
Sau khi loại bỏ cột `Previous_Scores` để ép mô hình phải thực sự học từ các đặc điểm hành vi, độ chính xác vẫn đạt trên 99%. 
Khi phân tích sâu vào báo cáo `Classification Report`, một sự thật khác được phơi bày:
- **Tập kiểm tra (Test Set) có 1322 học sinh:**
  - Số lượng Đậu (Pass): 1311 học sinh.
  - Số lượng Rớt (Fail): 11 học sinh.
- **Hành vi của thuật toán:** Do tỉ lệ chênh lệch quá khủng khiếp, các thuật toán (như Random Forest, SVM) đã chọn chiến thuật "Học lười": **Dự đoán tất cả học sinh đều Đậu**.
- **Kết quả:** Mô hình đoán đúng 1311/1322 học sinh, mang lại **Accuracy = 99.16%**, nhưng chỉ số `Recall` cho nhóm Rớt là `0.00` (Không tìm ra được học sinh nào bị rớt).

## 3. Bài học rút ra (Takeaways)
1. **Không bao giờ tin tưởng tuyệt đối vào Accuracy:** Khi dữ liệu bị lệch (Skewed / Imbalanced), Accuracy là một thước đo đánh lừa. Phải luôn kiểm tra `Precision`, `Recall`, và `F1-Score` của lớp thiểu số (Minority class).
2. **Kỹ thuật Cân bằng dữ liệu (Balancing Techniques):** Để giải quyết bài toán này, bắt buộc phải sử dụng các kỹ thuật như **SMOTE (Synthetic Minority Over-sampling Technique)** để sinh ra thêm dữ liệu mô phỏng cho nhóm học sinh bị Rớt trước khi đưa vào huấn luyện mô hình. Bằng cách đó, mô hình mới thực sự "học" được những dấu hiệu của một học sinh có nguy cơ thi rớt.
