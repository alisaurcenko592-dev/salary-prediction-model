"""
Генерация синтетического датасета вакансий с зарплатными ожиданиями.
Основан на реальных диапазонах hh.ru (Россия, 2023–2024).
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 5000

# ── Категориальные признаки ───────────────────────────────────────────────

STACKS = {
    "Data Science / ML":   {"base": 160_000, "std": 40_000},
    "Data Analyst":        {"base": 110_000, "std": 28_000},
    "Backend Python/Java": {"base": 150_000, "std": 38_000},
    "Frontend JS/React":   {"base": 130_000, "std": 32_000},
    "DevOps / MLOps":      {"base": 155_000, "std": 36_000},
    "Product Manager":     {"base": 125_000, "std": 30_000},
    "QA Engineer":         {"base":  90_000, "std": 22_000},
    "System Analyst":      {"base": 105_000, "std": 25_000},
}

CITIES = {
    "Москва":           1.00,
    "Санкт-Петербург":  0.87,
    "Екатеринбург":     0.71,
    "Новосибирск":      0.70,
    "Казань":           0.68,
    "Нижний Новгород":  0.66,
    "Другой регион":    0.60,
}

EDU_BONUS = {
    "Бакалавр": 0,
    "Магистр":  15_000,
    "Среднее специальное": -10_000,
    "PhD":      28_000,
}

FORMAT_BONUS = {
    "Офис":    0,
    "Удалёнка": 13_000,
    "Гибрид":   7_000,
}

ENG_LEVELS = ["A2", "B1", "B2", "C1", "C2"]
ENG_BONUS  = {l: b for l, b in zip(ENG_LEVELS, [0, 5_000, 16_000, 32_000, 48_000])}

stack_names  = list(STACKS.keys())
city_names   = list(CITIES.keys())
edu_names    = list(EDU_BONUS.keys())
format_names = list(FORMAT_BONUS.keys())

# ── Генерация строк ───────────────────────────────────────────────────────

stacks    = np.random.choice(stack_names,  N, p=[0.18, 0.18, 0.17, 0.14, 0.11, 0.09, 0.08, 0.05])
cities    = np.random.choice(city_names,   N, p=[0.38, 0.18, 0.09, 0.08, 0.07, 0.07, 0.13])
edus      = np.random.choice(edu_names,    N, p=[0.45, 0.30, 0.18, 0.07])
formats   = np.random.choice(format_names, N, p=[0.42, 0.33, 0.25])
eng       = np.random.choice(ENG_LEVELS,   N, p=[0.15, 0.30, 0.30, 0.18, 0.07])
exp_years = np.random.exponential(scale=3.0, size=N).clip(0, 20).astype(int)

salaries = []
for i in range(N):
    s     = STACKS[stacks[i]]
    base  = s["base"] * CITIES[cities[i]]
    edu_b = EDU_BONUS[edus[i]]
    fmt_b = FORMAT_BONUS[formats[i]]
    eng_b = ENG_BONUS[eng[i]]
    exp_b = np.log1p(exp_years[i]) * 29_000
    noise = np.random.normal(0, s["std"] * 0.3)
    sal   = base + edu_b + fmt_b + eng_b + exp_b + noise
    sal   = max(sal, 25_000)
    salaries.append(round(sal / 1000) * 1000)

df = pd.DataFrame({
    "stack":     stacks,
    "city":      cities,
    "education": edus,
    "work_format": formats,
    "english_level": eng,
    "experience_years": exp_years,
    "salary":    salaries,
})

out = "data/vacancies.csv"
df.to_csv(out, index=False, encoding="utf-8-sig")
print(f"Датасет сохранён: {out} ({len(df)} строк)")
print(df.describe())
