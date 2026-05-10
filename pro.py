# =========================================
# STUDENT PASS / FAIL PREDICTION - FINAL VERSION
# KNN vs MLP - Binary Classification
# =========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

import matplotlib.pyplot as plt
import seaborn as sns

# =========================================
# 1. LOAD DATASET
# =========================================
df = pd.read_csv("StudentPerformanceFactors.csv")

# =========================================
# 2. CREATE TARGET (PASS / FAIL)
# Exam_Score >= 70 -> 1, else 0
# =========================================
df["Pass_Fail"] = (df["Exam_Score"] >= 70).astype(int)
df = df.drop(columns=["Exam_Score"])

# =========================================
# 3. FEATURES & TARGET
# =========================================
X = df.drop(columns=["Pass_Fail"])
y = df["Pass_Fail"]

# =========================================
# 4. ANALYZE CLASS DISTRIBUTION
# =========================================
sns.countplot(x=y)
plt.title("Pass vs Fail Distribution")
plt.show()

print("Class distribution:")
print(y.value_counts())

# =========================================
# 5. NUMERICAL & CATEGORICAL COLUMNS
# =========================================
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

# =========================================
# 6. PREPROCESSING
# =========================================
numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numerical_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# =========================================
# 7. TRAIN / TEST SPLIT
# =========================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================================
# 8. MODEL 1 - KNN
# =========================================
knn_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", KNeighborsClassifier(n_neighbors=5))
])

knn_pipeline.fit(X_train, y_train)
y_pred_knn = knn_pipeline.predict(X_test)

print("\n===== KNN RESULTS =====")
print("Accuracy:", accuracy_score(y_test, y_pred_knn))
print(confusion_matrix(y_test, y_pred_knn))
print(classification_report(y_test, y_pred_knn))

# =========================================
# 9. MODEL 2 - MLP (Neural Network)
# =========================================
mlp_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=500,
        random_state=42
    ))
])

mlp_pipeline.fit(X_train, y_train)
y_pred_mlp = mlp_pipeline.predict(X_test)

print("\n===== MLP RESULTS =====")
print("Accuracy:", accuracy_score(y_test, y_pred_mlp))
print("F1 Score:", f1_score(y_test, y_pred_mlp))
print(confusion_matrix(y_test, y_pred_mlp))
print(classification_report(y_test, y_pred_mlp))

# =========================================
# 10. CONFUSION MATRIX PLOTS
# =========================================
plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_knn),
            annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix - KNN")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

plt.figure(figsize=(6, 4))
sns.heatmap(confusion_matrix(y_test, y_pred_mlp),
            annot=True, fmt="d", cmap="Greens")
plt.title("Confusion Matrix - MLP")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# =========================================
# 11. ACCURACY & F1 COMPARISON
# =========================================
acc_knn = accuracy_score(y_test, y_pred_knn)
acc_mlp = accuracy_score(y_test, y_pred_mlp)
f1_knn = f1_score(y_test, y_pred_knn)
f1_mlp = f1_score(y_test, y_pred_mlp)

plt.figure(figsize=(7, 4))
plt.bar(["KNN Acc", "MLP Acc"], [acc_knn, acc_mlp], color=["blue", "green"])
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Accuracy Comparison")
plt.show()

plt.figure(figsize=(7, 4))
plt.bar(["KNN F1", "MLP F1"], [f1_knn, f1_mlp], color=["blue", "green"])
plt.ylim(0, 1)
plt.ylabel("F1 Score")
plt.title("F1 Score Comparison")
plt.show()
