import os
import platform
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)

from sklearn.decomposition import PCA

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ==========================
# 创建目录
# ==========================

os.makedirs("images", exist_ok=True)

# ==========================
# 环境信息
# ==========================

print("=" * 60)
print("实验环境")
print("=" * 60)

print("OS:", platform.platform())
print("Python:", platform.python_version())

try:
    import sklearn
    print("scikit-learn:", sklearn.__version__)
except:
    pass

try:
    import xgboost
    print("xgboost:", xgboost.__version__)
except:
    pass

print("=" * 60)

# ==========================
# 读取数据
# ==========================

df = pd.read_csv("housing.csv")

print(df.head())
print(df.shape)

# ==========================
# 特征与标签
# ==========================

target = "median_house_value"

X = df.drop(columns=[target])
y = df[target]

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

# ==========================
# 预处理
# ==========================

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

# ==========================
# 划分数据
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# 评价函数
# ==========================

def evaluate(model, name):

    pipeline = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    pred = pipeline.predict(X_test)

    r2 = r2_score(y_test, pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, pred)
    )

    mae = mean_absolute_error(
        y_test,
        pred
    )

    print(
        f"{name:<20}"
        f"R2={r2:.4f} "
        f"RMSE={rmse:.2f} "
        f"MAE={mae:.2f}"
    )

    return pipeline, r2, rmse, mae


# ==========================
# 对比实验
# ==========================

results = []

models = {

    "LinearRegression":
        LinearRegression(),

    "DecisionTree":
        DecisionTreeRegressor(
            random_state=42
        ),

    "KNN":
        KNeighborsRegressor(
            n_neighbors=5
        ),

    "SVR":
        SVR(),

    "RandomForest":
        RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

    "XGBoost":
        XGBRegressor(
            n_estimators=300,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective="reg:squarederror"
        )
}

trained_models = {}

for name, model in models.items():

    pipe, r2, rmse, mae = evaluate(
        model,
        name
    )

    trained_models[name] = pipe

    results.append(
        [name, r2, rmse, mae]
    )

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "R2",
        "RMSE",
        "MAE"
    ]
)

results_df.to_csv(
    "model_results.csv",
    index=False
)

print(results_df)

# ==========================
# 算法对比柱状图
# ==========================

plt.figure(figsize=(8, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="R2"
)

plt.xticks(rotation=20)

plt.title(
    "Model Comparison (R2)"
)

plt.tight_layout()

plt.savefig(
    "images/model_comparison.png",
    dpi=300
)

plt.close()

# ==========================
# XGBoost参数影响曲线
# ==========================

estimators_list = [
    50,
    100,
    200,
    300,
    400,
    500
]

r2_scores = []

for n in estimators_list:

    model = XGBRegressor(
        n_estimators=n,
        learning_rate=0.1,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="reg:squarederror"
    )

    pipe = Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipe.fit(X_train, y_train)

    pred = pipe.predict(X_test)

    r2_scores.append(
        r2_score(
            y_test,
            pred
        )
    )

plt.figure(figsize=(8, 5))

plt.plot(
    estimators_list,
    r2_scores,
    marker="o"
)

plt.xlabel(
    "n_estimators"
)

plt.ylabel(
    "R2 Score"
)

plt.title(
    "Effect of n_estimators"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    "images/parameter_curve.png",
    dpi=300
)

plt.close()

# ==========================
# 特征重要性
# ==========================

xgb_pipe = trained_models["XGBoost"]

feature_names = (
    xgb_pipe.named_steps[
        "preprocessor"
    ].get_feature_names_out()
)

importance = (
    xgb_pipe.named_steps[
        "model"
    ].feature_importances_
)

imp_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": importance
    }
)

imp_df = imp_df.sort_values(
    by="Importance",
    ascending=False
)

top20 = imp_df.head(20)

plt.figure(
    figsize=(10, 7)
)

sns.barplot(
    data=top20,
    y="Feature",
    x="Importance"
)

plt.title(
    "Top 20 Feature Importance"
)

plt.tight_layout()

plt.savefig(
    "images/feature_importance.png",
    dpi=300
)

plt.close()

# ==========================
# PCA可视化
# ==========================

X_processed = preprocessor.fit_transform(X)

if hasattr(
    X_processed,
    "toarray"
):
    X_processed = X_processed.toarray()

pca = PCA(
    n_components=2
)

X_pca = pca.fit_transform(
    X_processed
)

plt.figure(
    figsize=(8, 6)
)

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=df[target],
    s=5
)

plt.colorbar(scatter)

plt.title(
    "PCA Visualization"
)

plt.tight_layout()

plt.savefig(
    "images/pca_visualization.png",
    dpi=300
)

plt.close()

# ==========================
# 回归混淆矩阵
# ==========================

pred = xgb_pipe.predict(
    X_test
)

bins = np.quantile(
    y_test,
    [0, 0.33, 0.66, 1]
)

true_class = np.digitize(
    y_test,
    bins
)

pred_class = np.digitize(
    pred,
    bins
)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(
    true_class,
    pred_class
)

plt.figure(
    figsize=(6, 5)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title(
    "Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    "images/confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================
# 真实值 VS 预测值
# ==========================

plt.figure(
    figsize=(6, 6)
)

plt.scatter(
    y_test,
    pred,
    alpha=0.4
)

plt.xlabel(
    "True Value"
)

plt.ylabel(
    "Predicted Value"
)

plt.title(
    "True vs Predicted"
)

plt.tight_layout()

plt.savefig(
    "images/prediction_scatter.png",
    dpi=300
)

plt.close()

print("\n所有图表已保存到 images 目录")
print("结果已保存到 model_results.csv")