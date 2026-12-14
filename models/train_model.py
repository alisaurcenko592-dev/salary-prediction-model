"""
Обучение модели предсказания зарплаты.
Запускать из корня проекта: python models/train_model.py
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Загрузка данных ───────────────────────────────────────────────────────────
print("Загрузка датасета...")
df = pd.read_csv("data/vacancies.csv")
print(f"  {len(df)} строк, признаки: {list(df.columns)}")

# ── Признаки и целевая переменная ─────────────────────────────────────────────
CAT_FEATURES = ["stack", "city", "education", "work_format", "english_level"]
NUM_FEATURES = ["experience_years"]
TARGET = "salary"

X = df[CAT_FEATURES + NUM_FEATURES]
y = np.log1p(df[TARGET])          # log-трансформация: снижает влияние выбросов

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"  Train: {len(X_train)}, Test: {len(X_test)}")

# ── Пайплайн предобработки ────────────────────────────────────────────────────
preprocessor = ColumnTransformer(transformers=[
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_FEATURES),
    ("num", StandardScaler(), NUM_FEATURES),
])

# ── Модели для сравнения ──────────────────────────────────────────────────────
MODELS = {
    "LinearRegression":        LinearRegression(),
    "RandomForestRegressor":   RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
    "GradientBoostingRegressor": GradientBoostingRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, random_state=42
    ),
}

results = {}
best_model_name = None
best_r2 = -np.inf

print("\n--- Сравнение моделей (5-fold CV на train) ---")
for name, model in MODELS.items():
    pipe = Pipeline([("prep", preprocessor), ("model", model)])
    cv_r2 = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2")
    results[name] = cv_r2.mean()
    print(f"  {name:30s}  R² = {cv_r2.mean():.4f} ± {cv_r2.std():.4f}")
    if cv_r2.mean() > best_r2:
        best_r2 = cv_r2.mean()
        best_model_name = name

print(f"\nЛучшая модель: {best_model_name}")

# ── Финальное обучение лучшей модели ──────────────────────────────────────────
best_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", MODELS[best_model_name]),
])
best_pipe.fit(X_train, y_train)

# ── Оценка на тесте ───────────────────────────────────────────────────────────
y_pred_log = best_pipe.predict(X_test)
y_pred     = np.expm1(y_pred_log)
y_true     = np.expm1(y_test)

mae  = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
r2   = r2_score(y_true, y_pred)
mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

print("\n--- Метрики на тестовой выборке ---")
print(f"  MAE  = {mae:,.0f} ₽")
print(f"  RMSE = {rmse:,.0f} ₽")
print(f"  R²   = {r2:.4f}")
print(f"  MAPE = {mape:.2f}%")

metrics = {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape,
           "best_model": best_model_name}
os.makedirs("models", exist_ok=True)
with open("models/metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2)

# ── Визуализация ──────────────────────────────────────────────────────────────
os.makedirs("notebooks", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Scatter: предсказанное vs реальное
axes[0].scatter(y_true, y_pred, alpha=0.3, s=12, color="#4a7cf7")
mn = min(y_true.min(), y_pred.min())
mx = max(y_true.max(), y_pred.max())
axes[0].plot([mn, mx], [mn, mx], "r--", lw=1.5)
axes[0].set_xlabel("Реальная зарплата, ₽")
axes[0].set_ylabel("Предсказанная зарплата, ₽")
axes[0].set_title("Предсказание vs Реальность")

# Residuals
residuals = y_pred - y_true
axes[1].hist(residuals, bins=50, color="#6c8ef5", edgecolor="white", linewidth=0.3)
axes[1].axvline(0, color="red", lw=1.5, linestyle="--")
axes[1].set_xlabel("Остатки, ₽")
axes[1].set_ylabel("Количество")
axes[1].set_title("Распределение остатков")

plt.tight_layout()
plt.savefig("notebooks/model_evaluation.png", dpi=120)
plt.close()
print("\nГрафик сохранён: notebooks/model_evaluation.png")

# ── Сохранение модели ─────────────────────────────────────────────────────────
model_path = "models/salary_model.pkl"
joblib.dump(best_pipe, model_path)
print(f"Модель сохранена: {model_path}")

# Сохранить список категорий для приложения
categories = {col: sorted(df[col].unique().tolist()) for col in CAT_FEATURES}
categories["experience_years_range"] = [int(df["experience_years"].min()),
                                         int(df["experience_years"].max())]
with open("models/categories.json", "w", encoding="utf-8") as f:
    json.dump(categories, f, ensure_ascii=False, indent=2)
print("Категории сохранены: models/categories.json")
