"""
Streamlit-приложение для предсказания зарплатных ожиданий соискателей.
Запуск: streamlit run app/app.py
"""

import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# ── Конфигурация страницы ─────────────────────────────────────────────────────
st.set_page_config(
    page_title="Salary Estimator",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Стили ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background: #0f1117; }
    [data-testid="stSidebar"] { background: #1a1a2e; }
    .metric-card {
        background: #1e1e30;
        border: 1px solid #2e2e48;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
    }
    .salary-big {
        font-size: 2.4rem;
        font-weight: 700;
        color: #e8e8f0;
        letter-spacing: -1px;
        margin: 4px 0;
    }
    .salary-label {
        font-size: 0.8rem;
        color: #8888aa;
        text-transform: uppercase;
        letter-spacing: .06em;
    }
    .salary-range {
        font-size: 0.9rem;
        color: #6c8ef5;
        margin-top: 4px;
    }
    h1 { color: #e8e8f0 !important; }
    .stSlider [data-baseweb="slider"] { margin-top: 8px; }
</style>
""", unsafe_allow_html=True)


# ── Загрузка модели ───────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("models/salary_model.pkl")


@st.cache_data
def load_categories():
    with open("models/categories.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_metrics():
    with open("models/metrics.json", encoding="utf-8") as f:
        return json.load(f)


model      = load_model()
categories = load_categories()
metrics    = load_metrics()


# ── Сайдбар: параметры соискателя ─────────────────────────────────────────────
st.sidebar.title("💼 Salary Estimator")
st.sidebar.caption("Параметры соискателя")
st.sidebar.markdown("---")

exp = st.sidebar.slider(
    "Опыт работы (лет)",
    min_value=0, max_value=15, value=2, step=1,
    format="%d лет",
)

stack = st.sidebar.selectbox(
    "Специализация / стек",
    options=categories["stack"],
)

city = st.sidebar.selectbox(
    "Город",
    options=categories["city"],
)

education = st.sidebar.radio(
    "Образование",
    options=categories["education"],
    index=0,
)

work_format = st.sidebar.radio(
    "Формат работы",
    options=categories["work_format"],
    horizontal=True,
)

eng_idx = st.sidebar.select_slider(
    "Уровень английского",
    options=categories["english_level"],
    value="B1",
)

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Модель: **{metrics['best_model'].replace('Regressor', '')}**  \n"
    f"R² = **{metrics['r2']:.3f}**  |  "
    f"MAE = **{int(metrics['mae'] / 1000)}К ₽**"
)


# ── Предсказание ──────────────────────────────────────────────────────────────
def predict(exp, stack, city, education, work_format, eng):
    X = pd.DataFrame([{
        "stack":            stack,
        "city":             city,
        "education":        education,
        "work_format":      work_format,
        "english_level":    eng,
        "experience_years": exp,
    }])
    log_sal = model.predict(X)[0]
    return int(np.expm1(log_sal) / 1000) * 1000


salary = predict(exp, stack, city, education, work_format, eng_idx)
lo     = int(salary * 0.84 / 1000) * 1000
hi     = int(salary * 1.18 / 1000) * 1000


# ── Эталонные зарплаты для сравнения ──────────────────────────────────────────
junior_sal = predict(1,  stack, city, "Бакалавр",  "Офис",    "A2")
senior_sal = predict(7,  stack, city, "Магистр",   "Гибрид",  "C1")
remote_sal = predict(exp, stack, city, education, "Удалёнка", eng_idx)


# ── Основная область ──────────────────────────────────────────────────────────
st.title("Прогноз зарплатных ожиданий")

col1, col2 = st.columns([1.1, 1.8], gap="large")

# ── Левая колонка: результат ──────────────────────────────────────────────────
with col1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="salary-label">Прогнозируемая зарплата</div>
        <div class="salary-big">{salary:,} ₽</div>
        <div class="salary-range">Диапазон: {lo:,} — {hi:,} ₽</div>
    </div>
    """, unsafe_allow_html=True)

    # Метрики влияния
    st.markdown("**Факторы влияния**")
    factors = {
        "🏙️ Город (Москва = 100%)":   f"{int(salary / predict(exp, stack, 'Москва', education, work_format, eng_idx) * 100)}%",
        "📚 Образование":              education,
        "🌐 Английский":               eng_idx,
        "🏠 Формат":                   work_format,
        "📅 Опыт":                     f"{exp} {'год' if exp == 1 else 'лет' if exp in (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15) else 'года'}",
    }
    for k, v in factors.items():
        c1, c2 = st.columns([2, 1])
        c1.caption(k)
        c2.caption(f"**{v}**")

# ── Правая колонка: график ────────────────────────────────────────────────────
with col2:
    st.markdown("**Сравнение с рынком**")

    labels = ["Junior\n(ваш стек)", "Senior\n(ваш стек)", "Удалёнка\n(аналог)", "Ваш\nпрогноз"]
    values = [junior_sal, senior_sal, remote_sal, salary]
    colors = ["#4a7cf7", "#7c5cf7", "#2db8a0", "#22c89a"]
    highlight = [False, False, False, True]

    fig, ax = plt.subplots(figsize=(7, 4))
    fig.patch.set_facecolor("#1e1e30")
    ax.set_facecolor("#1e1e30")

    bars = ax.bar(labels, values, color=colors, width=0.55,
                  edgecolor="#1e1e30", linewidth=1.5)

    # Значения над столбцами
    for bar, val, is_hi in zip(bars, values, highlight):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.015,
            f"{val:,} ₽",
            ha="center", va="bottom",
            fontsize=9, fontweight="bold" if is_hi else "normal",
            color="#22c89a" if is_hi else "#b0b0cc",
        )
        if is_hi:
            bar.set_edgecolor("#22c89a")
            bar.set_linewidth(2)

    ax.set_ylim(0, max(values) * 1.22)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda x, _: f"{int(x/1000)}К")
    )
    ax.tick_params(colors="#8888aa", labelsize=9)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#2e2e48")
    ax.yaxis.label.set_color("#8888aa")
    ax.set_ylabel("₽ / мес.", color="#8888aa", fontsize=9)

    for tick in ax.get_xticklabels():
        tick.set_color("#b0b0cc")

    ax.yaxis.set_tick_params(color="#2e2e48")
    ax.grid(axis="y", color="#2e2e48", linewidth=0.6)

    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close()


# ── Нижний блок: таблица сравнения ────────────────────────────────────────────
st.markdown("---")
st.markdown("**Динамика зарплаты по опыту** *(текущий стек и город)*")

exp_range  = range(0, 16)
sal_series = [predict(e, stack, city, education, work_format, eng_idx) for e in exp_range]

fig2, ax2 = plt.subplots(figsize=(10, 3))
fig2.patch.set_facecolor("#1e1e30")
ax2.set_facecolor("#1e1e30")

ax2.plot(list(exp_range), sal_series, color="#6c8ef5", lw=2.5)
ax2.fill_between(list(exp_range), sal_series,
                  alpha=0.15, color="#6c8ef5")
ax2.axvline(exp, color="#22c89a", lw=1.5, linestyle="--", alpha=0.8)
ax2.scatter([exp], [salary], color="#22c89a", s=70, zorder=5)

ax2.set_xlabel("Опыт (лет)", color="#8888aa", fontsize=9)
ax2.set_ylabel("₽ / мес.", color="#8888aa", fontsize=9)
ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}К"))
ax2.tick_params(colors="#8888aa", labelsize=9)
ax2.spines[["top", "right"]].set_visible(False)
ax2.spines[["left", "bottom"]].set_color("#2e2e48")
ax2.grid(color="#2e2e48", linewidth=0.5)

plt.tight_layout()
st.pyplot(fig2, use_container_width=True)
plt.close()
