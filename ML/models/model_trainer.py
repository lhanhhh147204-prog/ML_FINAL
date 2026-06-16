import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, roc_curve, auc

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Huấn luyện và đánh giá 6 mô hình: Decision Tree, Random Forest, SVM, Logistic Regression, XGBoost, LightGBM.
    """
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
        "SVM (Support Vector Machine)": SVC(random_state=42, kernel='rbf', probability=True),
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "XGBoost": XGBClassifier(random_state=42, eval_metric='logloss'),
        "LightGBM": LGBMClassifier(random_state=42)
    }

    results = {}
    trained_models = {}
    predictions = {}
    probabilities = {}

    for name, model in models.items():
        print(f"\\n[{name}] Đang huấn luyện...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Lấy xác suất dự đoán để vẽ ROC curve
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = None
            
        acc = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        results[name] = acc
        trained_models[name] = model
        predictions[name] = y_pred
        probabilities[name] = y_prob
        
        print(f"Độ chính xác (Accuracy): {acc:.4f}")
        print("Classification Report:")
        print(report)

    return trained_models, results, predictions, probabilities

def plot_confusion_matrices(predictions, y_test):
    """
    Vẽ Confusion Matrix cho tất cả các mô hình để so sánh.
    """
    num_models = len(predictions)
    cols = 3
    rows = (num_models + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten()
    
    for i, (name, y_pred) in enumerate(predictions.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
        axes[i].set_title(f'Confusion Matrix - {name}')
        axes[i].set_xlabel('Predicted Label')
        axes[i].set_ylabel('True Label')
        
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    plt.savefig("confusion_matrices.png")
    print("Đã lưu biểu đồ Confusion Matrices vào 'confusion_matrices.png'")

def plot_roc_curves(probabilities, y_test):
    """
    Vẽ đường cong ROC-AUC cho tất cả các mô hình trên cùng một biểu đồ.
    """
    plt.figure(figsize=(10, 8))
    
    for name, y_prob in probabilities.items():
        if y_prob is not None:
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
            
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)')
    plt.ylabel('True Positive Rate (TPR)')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    plt.savefig("roc_curves.png")
    print("Đã lưu biểu đồ ROC Curves vào 'roc_curves.png'")

def analyze_feature_importances(model, feature_names):
    """
    Trích xuất và vẽ biểu đồ độ quan trọng của các đặc trưng (chỉ áp dụng cho Tree-based models).
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        # Lấy top 15 tính năng quan trọng nhất cho dễ nhìn
        top_n = min(15, len(indices))
        indices = indices[:top_n]

        sorted_features = [feature_names[i] for i in indices]
        sorted_importances = importances[indices]

        plt.figure(figsize=(12, 8))
        sns.barplot(x=sorted_importances, y=sorted_features, hue=sorted_features, legend=False, palette="viridis")
        plt.title(f"Top {top_n} Yếu tố Ảnh hưởng (Feature Importances)", fontsize=16)
        plt.xlabel("Độ quan trọng (Importance Score)", fontsize=12)
        plt.ylabel("Đặc trưng (Features)", fontsize=12)
        plt.tight_layout()
        
        plt.savefig("feature_importances.png")
        print("Đã lưu biểu đồ Feature Importances vào 'feature_importances.png'.")
    else:
        print("Mô hình này không hỗ trợ thuộc tính feature_importances_")
