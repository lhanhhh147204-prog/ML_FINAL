import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder, OrdinalEncoder
from imblearn.over_sampling import SMOTE

def load_data(file_path):
    """Đọc dữ liệu từ file csv"""
    try:
        data = pd.pd.read_csv(file_path)
    except AttributeError:
        data = pd.read_csv(file_path)
    return data

def preprocess_data(data, target_col='Exam_Score', classification_threshold=60):
    """
    Xử lý dữ liệu: điền khuyết, chuyển đổi target, mã hóa biến phân loại và chuẩn hóa.
    """
    df = data.copy()

    # 0. Loại bỏ Data Leakage để đánh giá sức mạnh thực sự của mô hình
    if 'Previous_Scores' in df.columns:
        df = df.drop(columns=['Previous_Scores'])

    # 1. Điền khuyết (Missing value imputation)
    # Lấy ra các cột dạng số và dạng phân loại
    num_cols = df.select_dtypes(include=['int64', 'float64']).columns
    cat_cols = df.select_dtypes(include=['object']).columns

    # Điền khuyết bằng trung vị (median) cho dạng số và mode cho phân loại
    num_imputer = SimpleImputer(strategy='median')
    if len(num_cols) > 0:
        df[num_cols] = num_imputer.fit_transform(df[num_cols])

    cat_imputer = SimpleImputer(strategy='most_frequent')
    if len(cat_cols) > 0:
        df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

    # 2. Tạo Target (Classification: Pass/Fail)
    if target_col in df.columns:
        # Nếu điểm >= classification_threshold thì Pass (1), ngược lại Fail (0)
        df['Pass'] = (df[target_col] >= classification_threshold).astype(int)
        df = df.drop(columns=[target_col])

    # 3. Mã hóa biến phân loại (Categorical Encoding)
    # Xác định các cột ordinal (có thứ bậc)
    ordinal_mapping = {
        'Low': 0, 'Medium': 1, 'High': 2,
        'Near': 0, 'Moderate': 1, 'Far': 2,
        'Negative': 0, 'Neutral': 1, 'Positive': 2,
        'High School': 0, 'College': 1, 'Postgraduate': 2
    }
    
    # Mã hóa chung các cột có các từ trên
    for col in df.select_dtypes(include=['object']).columns:
        unique_vals = df[col].unique()
        # Kiểm tra xem có chứa các giá trị ordinal phổ biến không
        if any(val in ordinal_mapping for val in unique_vals):
            df[col] = df[col].map(lambda x: ordinal_mapping.get(x, x))
            
    # Đối với các cột phân loại khác (danh nghĩa hoặc Binary)
    cat_cols_remaining = df.select_dtypes(include=['object']).columns
    df = pd.get_dummies(df, columns=cat_cols_remaining, drop_first=True)
    
    # Đảm bảo các cột dummy dạng bool được chuyển về int (0 và 1)
    for col in df.columns:
        if df[col].dtype == 'bool':
            df[col] = df[col].astype(int)

    # Tách X, y
    X = df.drop(columns=['Pass'])
    y = df['Pass']

    # 4. Chia tập Train / Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Chuẩn hóa đặc trưng (Feature Scaling)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # 6. Cân bằng dữ liệu với SMOTE (Chỉ áp dụng trên tập Train để tránh Data Leakage)
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    # Lưu lại tên cột để phục vụ trực quan hóa
    feature_names = X.columns.tolist()

    return X_train_resampled, X_test, y_train_resampled, y_test, feature_names
