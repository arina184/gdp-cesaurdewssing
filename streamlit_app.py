import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="Соус «Цезарь» Clean Label — дашборд",
    page_icon="🥗",
    layout="wide",
)

# ----------------------------- ДАННЫЕ ---------------------------------
# Для нашего соуса:
# Б = 4,6 г; Ж = 29,6 г; усвояемые углеводы = 2,2 г;
# пищевые волокна = 1,6 г; общие углеводы с учётом волокон = 3,8 г.
# Энергия = 4*4,6 + 9*29,6 + 4*2,2 + 2*1,6 = 296,8 ккал.
# Округлённо: 297 ккал / 1243 кДж на 100 г.

OUR = {
    "protein": 4.6,
    "fat": 29.6,
    "available_carbs": 2.2,
    "fiber": 1.6,
    "carbs_total": 3.8,
    "kcal": 296.8,
    "kj": 296.8 * 4.1868,
}

# Аналоги: БЖУ и калорийность взяты из ранее собранных карточек товаров.
# Пищевые волокна, pH, цена, срок хранения и экспертные оценки аналогов
# не следует считать подтверждёнными, поэтому не используются как факты.
ANALOGS = {
    "Наш «Цезарь» Clean Label": {
        "protein": 4.6, "fat": 29.6, "carbs": 3.8, "kcal": 297.0,
        "fiber": 1.6, "source": "Расчёт по рецептуре; волокна по принятой спецификации сырья",
    },
    "ВкусВилл / ВАЛІТМО": {
        "protein": 2.2, "fat": 55.0, "carbs": 3.8, "kcal": 519.0,
        "fiber": np.nan, "source": "Карточка товара; клетчатка не указана",
    },
    "Kühne American Caesar": {
        "protein": 1.2, "fat": 9.9, "carbs": 8.9, "kcal": 132.0,
        "fiber": np.nan, "source": "Карточка товара; клетчатка не указана",
    },
}

DEFAULT_GROUP_WEIGHTS = {
    "Органолептика": 0.30,
    "Пищевая ценность": 0.20,
    "Технологичность": 0.15,
    "Экономика": 0.15,
    "Дополнительные свойства": 0.20,
}

# Демонстрационные оценки. Обязательно заменить результатами дегустации,
# лабораторных испытаний и калькуляции себестоимости.
DEFAULT_EXPERT = {
    "taste": 4.5,
    "texture": 4.5,
    "appearance": 5.0,
    "color": 4.5,
    "emulsion_stability": 4.0,
    "uniformity": 5.0,
    "cost_per_kg": 350.0,
    "shelf_days_scenario": 30.0,
    "clean_label_score": 5.0,
}

# ----------------------------- ФУНКЦИИ --------------------------------
def clamp01(value):
    return float(np.clip(value, 0.0, 1.0))


def q_positive(value, target):
    """Чем больше показатель, тем выше оценка; нормировка к целевому уровню."""
    if target <= 0:
        return 0.0
    return clamp01(value / target)


def q_negative(value, reference):
    """Чем меньше показатель, тем выше оценка относительно выбранного ориентира."""
    if value <= 0:
        return 1.0
    return clamp01(reference / value)


def q_optimum(value, optimum, tolerance):
    if tolerance <= 0:
        return 1.0 if value == optimum else 0.0
    return clamp01(1.0 - abs(value - optimum) / tolerance)


def normalized_weights(raw_weights):
    total = sum(max(0.0, float(v)) for v in raw_weights.values())
    if total <= 0:
        n = len(raw_weights)
        return {k: 1.0 / n for k in raw_weights}
    return {k: max(0.0, float(v)) / total for k, v in raw_weights.items()}


def build_quality_model(expert, weights):
    """Упрощённая учебная модель; значения q являются нормированными оценками."""
    rows = [
        ("Органолептика", "Вкус и аромат", expert["taste"] / 5.0, 0.40),
        ("Органолептика", "Консистенция", expert["texture"] / 5.0, 0.30),
        ("Органолептика", "Внешний вид", expert["appearance"] / 5.0, 0.20),
        ("Органолептика", "Цвет", expert["color"] / 5.0, 0.10),
        ("Пищевая ценность", "Белок", q_positive(OUR["protein"], 5.0), 0.35),
        ("Пищевая ценность", "Жир (ориентир 30 г/100 г)", q_optimum(OUR["fat"], 30.0, 30.0), 0.25),
        ("Пищевая ценность", "Энергетическая ценность", q_negative(OUR["kcal"], 350.0), 0.20),
        ("Пищевая ценность", "Пищевые волокна", q_positive(OUR["fiber"], 2.0), 0.20),
        ("Технологичность", "Стабильность эмульсии", expert["emulsion_stability"] / 5.0, 0.60),
        ("Технологичность", "Однородность", expert["uniformity"] / 5.0, 0.40),
        ("Экономика", "Себестоимость", q_negative(expert["cost_per_kg"], 400.0), 1.00),
        ("Дополнительные свойства", "Clean Label-профиль", expert["clean_label_score"] / 5.0, 1.00),
    ]
    df = pd.DataFrame(rows, columns=["Группа", "Показатель", "q", "Вес внутри группы"])
    df["q"] = df["q"].clip(0, 1)
    group_scores = {}
    for group, part in df.groupby("Группа", sort=False):
        w = part["Вес внутри группы"].to_numpy(dtype=float)
        w = w / w.sum()
        group_scores[group] = float(np.sum(w * part["q"].to_numpy(dtype=float)))
    q_total = sum(weights[g] * group_scores[g] for g in weights)
    return df, group_scores, float(q_total)


def energy_kcal(protein, fat, available_carbs, fiber):
    return 4 * protein + 9 * fat + 4 * available_carbs + 2 * fiber


# ----------------------------- SIDEBAR --------------------------------
st.sidebar.header("Настройки модели")
st.sidebar.caption("Изменяйте веса групп и экспертные/измеренные показатели.")

raw_weights = {}
for group, default in DEFAULT_GROUP_WEIGHTS.items():
    raw_weights[group] = st.sidebar.slider(
        f"Вес: {group}", 0.0, 0.6, float(default), 0.01,
        key=f"weight_{group}",
    )
GROUP_WEIGHTS = normalized_weights(raw_weights)

st.sidebar.markdown("**Нормированные веса**")
st.sidebar.dataframe(
    pd.DataFrame({"Группа": list(GROUP_WEIGHTS), "Вес": list(GROUP_WEIGHTS.values())}),
    hide_index=True,
    use_container_width=True,
)

st.sidebar.divider()
st.sidebar.subheader("Показатели для модели")
st.sidebar.caption("Пока нет результатов испытаний, оставьте демонстрационные значения.")
expert = {
    "taste": st.sidebar.slider("Вкус и аромат, баллы", 1.0, 5.0, 4.5, 0.1),
    "texture": st.sidebar.slider("Консистенция, баллы", 1.0, 5.0, 4.5, 0.1),
    "appearance": st.sidebar.slider("Внешний вид, баллы", 1.0, 5.0, 5.0, 0.1),
    "color": st.sidebar.slider("Цвет, баллы", 1.0, 5.0, 4.5, 0.1),
    "emulsion_stability": st.sidebar.slider("Стабильность эмульсии, баллы", 1.0, 5.0, 4.0, 0.1),
    "uniformity": st.sidebar.slider("Однородность, баллы", 1.0, 5.0, 5.0, 0.1),
    "cost_per_kg": st.sidebar.number_input("Расчётная себестоимость, руб./кг", 1.0, 10000.0, 350.0, 10.0),
    "shelf_days_scenario": st.sidebar.number_input("Сценарный срок, суток", 1.0, 365.0, 30.0, 1.0),
    "clean_label_score": 5.0,
}

# ----------------------------- HEADER ---------------------------------
st.title("🥗 Интерактивный дашборд соуса «Цезарь» Clean Label")
st.caption(
    "КБЖУ · квалиметрическая модель · сравнение с аналогами · "
    "чувствительность рецептуры · сценарная оценка хранения"
)

st.warning(
    "Расчётный учебный прототип. КБЖУ разработанного соуса рассчитаны по рецептуре. "
    "Экспертные оценки, сценарная себестоимость и прогноз хранения не являются "
    "результатами лабораторных испытаний или подтверждённым сроком годности."
)

tabs = st.tabs([
    "КБЖУ",
    "Квалиметрическая модель",
    "Сравнение с аналогами",
    "Влияние рецептуры",
    "Сценарий хранения",
    "Чувствительность",
    "Исходные данные",
])

# ----------------------------- TAB 1 ----------------------------------
with tabs[0]:
    st.subheader("Пищевая и энергетическая ценность")
    a, b, c, d = st.columns(4)
    a.metric("Белки", "4,6 г", "на 100 г")
    b.metric("Жиры", "29,6 г", "на 100 г")
    c.metric("Углеводы всего", "3,8 г", "на 100 г")
    d.metric("Энергетическая ценность", "297 ккал", "≈ 1243 кДж")

    st.caption(
        "В составе 3,8 г углеводов учтены 2,2 г усвояемых углеводов и "
        "1,6 г пищевых волокон. В энергетическом расчёте пищевые волокна "
        "учтены отдельно по коэффициенту 2 ккал/г."
    )

    portion = st.slider("Масса порции, г", 10, 200, 30, 5, key="portion")
    factor = portion / 100
    portion_df = pd.DataFrame({
        "Показатель": ["Белки", "Жиры", "Усвояемые углеводы", "Пищевые волокна", "Углеводы всего", "Энергия"],
        f"На {portion} г": [
            OUR["protein"] * factor,
            OUR["fat"] * factor,
            OUR["available_carbs"] * factor,
            OUR["fiber"] * factor,
            OUR["carbs_total"] * factor,
            OUR["kcal"] * factor,
        ],
        "Единица": ["г", "г", "г", "г", "г", "ккал"],
    })
    st.dataframe(portion_df.round(2), hide_index=True, use_container_width=True)

    energy_parts = pd.DataFrame({
        "Компонент": ["Белки", "Жиры", "Усвояемые углеводы", "Пищевые волокна"],
        "Энергия, ккал": [
            4 * OUR["protein"],
            9 * OUR["fat"],
            4 * OUR["available_carbs"],
            2 * OUR["fiber"],
        ],
    })
    fig = px.pie(
        energy_parts, names="Компонент", values="Энергия, ккал", hole=0.48,
        title="Вклад компонентов в энергетическую ценность",
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Расчёт энергетической ценности**")
    st.latex(r"E = 4Б + 9Ж + 4У_{\mathrm{усв.}} + 2ПВ")
    st.write("E = 4 × 4,6 + 9 × 29,6 + 4 × 2,2 + 2 × 1,6 = 296,8 ≈ 297 ккал.")

# ----------------------------- TAB 2 ----------------------------------
with tabs[1]:
    st.subheader("Квалиметрическая модель")
    dfq, group_scores, Q = build_quality_model(expert, GROUP_WEIGHTS)
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("**Единичные показатели и нормированные оценки q**")
        st.dataframe(dfq.round(3), hide_index=True, use_container_width=True)
    with right:
        gsdf = pd.DataFrame({"Группа": list(group_scores), "Оценка": list(group_scores.values())})
        fig = px.bar(
            gsdf, x="Группа", y="Оценка", color="Оценка",
            color_continuous_scale="RdYlGn", range_y=[0, 1],
            title="Комплексные оценки по группам",
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.metric("Интегральный показатель Q (учебная модель)", f"{Q:.3f}")
    st.caption(
        "Q — условная сводная оценка по выбранным весам и шкалам. "
        "Она не подтверждает безопасность продукта и не заменяет критерии допуска партии."
    )

    st.subheader("Отдельный барьер безопасности")
    measured_ph = st.number_input("Измеренный pH готового соуса", min_value=2.0, max_value=7.0, value=4.4, step=0.01)
    micro_pass = st.checkbox("Микробиологические испытания партии соответствуют установленным критериям", value=False)
    ph_pass = measured_ph <= 4.4
    if ph_pass and micro_pass:
        st.success("По двум введённым признакам партия проходит предварительный экран. Это не заменяет полный план HACCP.")
    else:
        st.error(
            "Партия не должна считаться допущенной автоматически: "
            + ("pH выше целевого значения 4,4. " if not ph_pass else "")
            + ("Нет подтверждения соответствия микробиологических испытаний. " if not micro_pass else "")
        )
    st.caption(
        "pH ≤ 4,4 — проектная целевая характеристика рецептуры, которую необходимо подтвердить. "
        "Кислотность сама по себе не доказывает уничтожение патогенов."
    )

# ----------------------------- TAB 3 ----------------------------------
with tabs[2]:
    st.subheader("Сравнение пищевого профиля с рыночными аналогами")
    comp = pd.DataFrame([
        {"Продукт": name, "Белки, г": v["protein"], "Жиры, г": v["fat"],
         "Углеводы, г": v["carbs"], "Ккал": v["kcal"], "Источник": v["source"]}
        for name, v in ANALOGS.items()
    ])
    st.dataframe(comp, hide_index=True, use_container_width=True)

    metric = st.selectbox("Показатель для диаграммы", ["Белки, г", "Жиры, г", "Углеводы, г", "Ккал"])
    fig = px.bar(comp, x="Продукт", y=metric, color="Продукт", text_auto=".1f",
                 title=f"{metric} на 100 г продукта")
    fig.update_layout(height=430, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Сравнение отражает только опубликованные показатели пищевой ценности. "
        "Нельзя делать вывод, что продукт в целом лучше по качеству: рецептуры, "
        "назначение и сенсорные свойства отличаются. Неуказанные показатели клетчатки "
        "у аналогов не подменяются вымышленными значениями."
    )

# ----------------------------- TAB 4 ----------------------------------
with tabs[3]:
    st.subheader("Влияние дозировки масла на пищевую ценность")
    st.write(
        "Сценарный материальный баланс: при изменении масла количество воды "
        "корректируется так, чтобы масса рецептуры оставалась 1000 г. "
        "Для ориентировочного расчёта принято, что остальные ингредиенты дают "
        "около 46 г жира на 1 кг; это допущение нужно уточнить по спецификациям сырья."
    )
    oil_values = np.arange(200, 301, 10)
    fat_values = (oil_values + 46) / 10
    kcal_values = [
        energy_kcal(OUR["protein"], f, OUR["available_carbs"], OUR["fiber"])
        for f in fat_values
    ]
    water_values = 706 - oil_values
    sens = pd.DataFrame({
        "Масло, г/кг": oil_values,
        "Вода, г/кг": water_values,
        "Жиры, г/100 г": fat_values,
        "Энергия, ккал/100 г": kcal_values,
    })
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=sens["Масло, г/кг"], y=sens["Жиры, г/100 г"],
                             mode="lines+markers", name="Жиры, г/100 г"), secondary_y=False)
    fig.add_trace(go.Scatter(x=sens["Масло, г/кг"], y=sens["Энергия, ккал/100 г"],
                             mode="lines+markers", name="Ккал/100 г"), secondary_y=True)
    fig.add_vline(x=250, line_dash="dash", line_color="red", annotation_text="Текущая рецептура")
    fig.update_yaxes(title_text="Жиры, г/100 г", secondary_y=False)
    fig.update_yaxes(title_text="Энергия, ккал/100 г", secondary_y=True)
    fig.update_xaxes(title_text="Растительное масло, г на 1 кг")
    fig.update_layout(height=480, title="Расчётный сценарий при компенсации масла водой")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(sens.round(1), hide_index=True, use_container_width=True)

    st.subheader("Текущая рецептура")
    recipe = pd.DataFrame([
        ("Масло растительное рафинированное", 250.0),
        ("Вода питьевая", 456.0),
        ("Яичный желток пастеризованный", 90.0),
        ("Сыр Пармезан", 80.0),
        ("Лимонный сок", 30.0),
        ("Горчица готовая", 30.0),
        ("Клетчатка цитрусовая", 20.0),
        ("Сахар-песок", 10.0),
        ("Соль поваренная", 12.0),
        ("Уксус столовый 9%", 10.0),
        ("Чеснок свежий", 10.0),
        ("Перец чёрный молотый", 2.0),
    ], columns=["Компонент", "г на 1 кг"])
    st.dataframe(recipe, hide_index=True, use_container_width=True)
    st.caption("Сумма рецептуры — 1000 г готового продукта. Загрузка при потерях 3% — 1030,93 г.")

    st.subheader("Другие факторы рецептуры")
    st.write(
        "Влияние количества желтка, цитрусовой клетчатки и воды на стабильность "
        "и консистенцию не моделируется численно без экспериментальных точек. "
        "Для построения регрессий нужно провести серию опытов, измерив расслоение, "
        "вязкость и консистенцию для каждого варианта рецептуры."
    )

# ----------------------------- TAB 5 ----------------------------------
with tabs[4]:
    st.subheader("Сценарная модель температурного влияния (Q10)")
    st.warning(
        "Это иллюстрация температурной зависимости скорости изменения выбранного "
        "показателя качества. Она не устанавливает срок годности и не заменяет "
        "ускоренные и реальные испытания стабильности и микробиологической безопасности."
    )
    col1, col2, col3 = st.columns(3)
    t_ref = col1.slider("Температура базового сценария, °C", 0, 10, 4)
    days_ref = col2.slider("Условное время до предельного изменения при базовой температуре, сут", 5, 90, 30)
    q10 = col3.slider("Коэффициент Q10", 1.5, 4.0, 2.5, 0.1)

    q_threshold = 0.8
    k_ref = -np.log(q_threshold) / days_ref

    def k_at_temp(temp):
        return k_ref * q10 ** ((temp - t_ref) / 10.0)

    times = np.linspace(0, 90, 300)
    fig = go.Figure()
    for temp in [2, 4, 10, 20, 25]:
        fig.add_trace(go.Scatter(
            x=times, y=np.exp(-k_at_temp(temp) * times),
            mode="lines", name=f"{temp} °C",
        ))
    fig.add_hline(y=q_threshold, line_dash="dash", line_color="red",
                  annotation_text="Условный порог q = 0,8")
    fig.update_layout(
        xaxis_title="Время, сутки", yaxis_title="Относительный показатель качества q(t)",
        title="Иллюстративные кривые при разных температурах", height=470,
    )
    st.plotly_chart(fig, use_container_width=True)

    scenario = pd.DataFrame([
        {"Температура, °C": temp,
         "Условное время до q=0,8, сут": round(-np.log(q_threshold) / k_at_temp(temp), 1)}
        for temp in [2, 4, 10, 20, 25]
    ])
    st.dataframe(scenario, hide_index=True, use_container_width=True)
    st.caption(
        "Числа зависят от выбранных пользователем условных параметров Q10 и базового времени. "
        "Не указывайте их на этикетке как срок годности."
    )

# ----------------------------- TAB 6 ----------------------------------
with tabs[5]:
    st.subheader("Анализ чувствительности интегрального показателя Q")
    _, _, base_q = build_quality_model(expert, GROUP_WEIGHTS)
    sensitivity_rows = []
    for group, weight in GROUP_WEIGHTS.items():
        for label, multiplier in [("+30%", 1.3), ("−30%", 0.7)]:
            changed = dict(GROUP_WEIGHTS)
            changed[group] = max(0.000001, weight * multiplier)
            changed = normalized_weights(changed)
            _, _, q_changed = build_quality_model(expert, changed)
            sensitivity_rows.append({
                "Группа": group,
                "Изменение веса": label,
                "Изменение Q": q_changed - base_q,
            })
    sens_df = pd.DataFrame(sensitivity_rows)
    fig = px.bar(
        sens_df, x="Изменение Q", y="Группа", color="Изменение веса",
        orientation="h", barmode="group",
        title=f"Изменение Q при изменении одного веса на ±30% (база Q={base_q:.3f})",
    )
    fig.update_layout(height=470)
    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Анализ показывает чувствительность именно математической модели к выбранным весам. "
        "Он не доказывает физическое влияние ингредиентов на качество."
    )

# ----------------------------- TAB 7 ----------------------------------
with tabs[6]:
    st.subheader("Исходные данные и ограничения")
    st.markdown("**Расчётные показатели разработанного соуса на 100 г**")
    st.dataframe(pd.DataFrame([
        ("Белки", OUR["protein"], "г"),
        ("Жиры", OUR["fat"], "г"),
        ("Усвояемые углеводы", OUR["available_carbs"], "г"),
        ("Пищевые волокна", OUR["fiber"], "г"),
        ("Углеводы всего", OUR["carbs_total"], "г"),
        ("Энергия", OUR["kcal"], "ккал"),
        ("Энергия", OUR["kj"], "кДж"),
    ], columns=["Показатель", "Значение", "Единица"]).round(2),
    hide_index=True, use_container_width=True)

    st.markdown("**Что необходимо подтвердить экспериментально**")
    for item in [
        "Фактические КБЖУ — по спецификациям сырья и/или лабораторному анализу.",
        "Содержание пищевых волокон — по спецификации конкретной цитрусовой клетчатки.",
        "pH готового соуса и его изменение в течение хранения.",
        "Стабильность эмульсии, вязкость и отсутствие синерезиса.",
        "Микробиологические показатели и безопасность продукта.",
        "Срок годности в выбранной пластиковой чашечке при заданной температуре.",
        "Органолептические оценки — по результатам дегустационной комиссии.",
        "Себестоимость — по актуальным закупочным ценам и производственным затратам.",
    ]:
        st.markdown(f"- {item}")

    st.markdown("**Формулы модели**")
    st.latex(r"q_{+} = \\min\\left(1,\\frac{P}{P_{\\mathrm{цель}}}\\right)")
    st.latex(r"q_{-} = \\min\\left(1,\\frac{P_{\\mathrm{ориентир}}}{P}\\right)")
    st.latex(r"Q = \\sum_i W_i Q_i,\\qquad \\sum_i W_i=1")

st.divider()
st.caption(
    "Учебный прототип для проекта соуса «Цезарь» Clean Label. "
    "Перед использованием результатов в технологическом регламенте или маркировке "
    "необходимы подтверждающие испытания."
)
# -*- coding: utf-8 -*-
"""
Интерактивный дашборд качества соуса «Цезарь» Clean Label.

Установка:
pip install streamlit plotly pandas numpy

Запуск:
streamlit run streamlit_app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


st.set_page_config(
    page_title="Соус «Цезарь» Clean Label — дашборд",
    page_icon="🥗",
    layout="wide",
)
# -*- coding: utf-8 -*-
"""
Интерактивный дашборд качества соуса «Цезарь» Clean Label.

Установка:
pip install streamlit plotly pandas numpy

Запуск:
streamlit run streamlit_app.py
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


st.set_page_config(
    page_title="Соус «Цезарь» Clean Label — дашборд",
    page_icon="🥗",
    layout="wide",
)


# ============================================================
# 1. ИСХОДНЫЕ ДАННЫЕ
# ============================================================

OUR = {
    "protein": 4.6,
    "fat": 29.6,
    "available_carbs": 2.2,
    "fiber": 1.6,
    "carbs_total": 3.8,
    "kcal": 296.8,
    "kj": 296.8 * 4.1868,
}


# Данные пищевой ценности аналогов на 100 г.
# Значения необходимо сверять с актуальными карточками продуктов.

ANALOGS = {
    "Наш «Цезарь» Clean Label": {
        "protein": 4.6,
        "fat": 29.6,
        "carbs": 3.8,
        "kcal": 297.0,
        "fiber": 1.6,
        "source": "Расчёт по рецептуре",
    },

    "ВкусВилл": {
        "protein": 2.2,
        "fat": 55.0,
        "carbs": 3.8,
        "kcal": 519.0,
        "fiber": np.nan,
        "source": "Карточка товара",
    },

    "Kühne American Caesar": {
        "protein": 1.2,
        "fat": 9.9,
        "carbs": 8.9,
        "kcal": 132.0,
        "fiber": np.nan,
        "source": "Карточка товара",
    },
}


DEFAULT_GROUP_WEIGHTS = {
    "Органолептика": 0.30,
    "Пищевая ценность": 0.20,
    "Технологичность": 0.15,
    "Экономика": 0.15,
    "Дополнительные свойства": 0.20,
}


# ============================================================
# 2. ФУНКЦИИ РАСЧЁТА
# ============================================================

def clamp01(value):
    return float(np.clip(value, 0.0, 1.0))


def q_positive(value, target):
    if target <= 0:
        return 0.0
    return clamp01(value / target)


def q_negative(value, reference):
    if value <= 0:
        return 1.0
    return clamp01(reference / value)


def q_optimum(value, optimum, tolerance):
    if tolerance <= 0:
        return 1.0 if value == optimum else 0.0
    return clamp01(1.0 - abs(value - optimum) / tolerance)


def normalized_weights(raw_weights):
    total = sum(max(0.0, float(v)) for v in raw_weights.values())

    if total <= 0:
        n = len(raw_weights)
        return {k: 1.0 / n for k in raw_weights}

    return {
        k: max(0.0, float(v)) / total
        for k, v in raw_weights.items()
    }


def energy_kcal(protein, fat, available_carbs, fiber):
    return (
        4 * protein
        + 9 * fat
        + 4 * available_carbs
        + 2 * fiber
    )


def build_quality_model(expert, weights):

    rows = [
        ("Органолептика", "Вкус и аромат",
         expert["taste"] / 5.0, 0.40),

        ("Органолептика", "Консистенция",
         expert["texture"] / 5.0, 0.30),

        ("Органолептика", "Внешний вид",
         expert["appearance"] / 5.0, 0.20),

        ("Органолептика", "Цвет",
         expert["color"] / 5.0, 0.10),

        ("Пищевая ценность", "Белок",
         q_positive(OUR["protein"], 5.0), 0.35),

        ("Пищевая ценность", "Жир",
         q_optimum(OUR["fat"], 30.0, 30.0), 0.25),

        ("Пищевая ценность", "Энергетическая ценность",
         q_negative(OUR["kcal"], 350.0), 0.20),

        ("Пищевая ценность", "Пищевые волокна",
         q_positive(OUR["fiber"], 2.0), 0.20),

        ("Технологичность", "Стабильность эмульсии",
         expert["emulsion_stability"] / 5.0, 0.60),

        ("Технологичность", "Однородность",
         expert["uniformity"] / 5.0, 0.40),

        ("Экономика", "Себестоимость",
         q_negative(expert["cost_per_kg"], 400.0), 1.00),

        ("Дополнительные свойства", "Clean Label-профиль",
         expert["clean_label_score"] / 5.0, 1.00),
    ]

    df = pd.DataFrame(
        rows,
        columns=["Группа", "Показатель", "q", "Вес внутри группы"]
    )

    df["q"] = df["q"].clip(0, 1)

    group_scores = {}

    for group, part in df.groupby("Группа", sort=False):
        w = part["Вес внутри группы"].to_numpy(dtype=float)
        w = w / w.sum()

        group_scores[group] = float(
            np.sum(w * part["q"].to_numpy(dtype=float))
        )

    q_total = sum(
        weights[g] * group_scores[g]
        for g in weights
    )

    return df, group_scores, float(q_total)


# ============================================================
# 3. БОКОВАЯ ПАНЕЛЬ
# ============================================================

st.sidebar.header("Настройки модели")

st.sidebar.caption(
    "Изменяйте веса групп и экспертные показатели."
)

raw_weights = {}

for group, default in DEFAULT_GROUP_WEIGHTS.items():

    raw_weights[group] = st.sidebar.slider(
        f"Вес: {group}",
        0.0,
        0.6,
        float(default),
        0.01,
        key=f"weight_{group}",
    )


GROUP_WEIGHTS = normalized_weights(raw_weights)

st.sidebar.markdown("**Нормированные веса**")

st.sidebar.dataframe(
    pd.DataFrame({
        "Группа": list(GROUP_WEIGHTS),
        "Вес": list(GROUP_WEIGHTS.values())
    }),
    hide_index=True,
    use_container_width=True,
)


st.sidebar.divider()

st.sidebar.subheader("Показатели для модели")

st.sidebar.caption(
    "Если лабораторные испытания ещё не проведены, "
    "оставьте демонстрационные значения."
)

expert = {
    "taste": st.sidebar.slider(
        "Вкус и аромат, баллы", 1.0, 5.0, 4.5, 0.1
    ),

    "texture": st.sidebar.slider(
        "Консистенция, баллы", 1.0, 5.0, 4.5, 0.1
    ),

    "appearance": st.sidebar.slider(
        "Внешний вид, баллы", 1.0, 5.0, 5.0, 0.1
    ),

    "color": st.sidebar.slider(
        "Цвет, баллы", 1.0, 5.0, 4.5, 0.1
    ),

    "emulsion_stability": st.sidebar.slider(
        "Стабильность эмульсии, баллы",
        1.0, 5.0, 4.0, 0.1
    ),

    "uniformity": st.sidebar.slider(
        "Однородность, баллы",
        1.0, 5.0, 5.0, 0.1
    ),

    "cost_per_kg": st.sidebar.number_input(
        "Расчётная себестоимость, руб./кг",
        1.0, 10000.0, 350.0, 10.0
    ),

    "shelf_days_scenario": st.sidebar.number_input(
        "Сценарный срок, суток",
        1.0, 365.0, 30.0, 1.0
    ),

    "clean_label_score": 5.0,
}


# ============================================================
# 4. ЗАГОЛОВОК И ВКЛАДКИ
# ============================================================

st.title("🥗 Интерактивный дашборд соуса «Цезарь» Clean Label")

st.caption(
    "КБЖУ · квалиметрическая модель · сравнение с аналогами · "
    "корректировка рецептуры · сценарная оценка хранения"
)

st.warning(
    "Это расчётный учебный прототип. КБЖУ разработанного соуса "
    "рассчитаны по рецептуре. Экспертные оценки и прогноз хранения "
    "не являются результатами лабораторных испытаний."
)


tabs = st.tabs([
    "КБЖУ",
    "Квалиметрическая модель",
    "Сравнение с аналогами",
    "Влияние рецептуры",
    "Корректировка консистенции",
    "Сценарий хранения",
    "Чувствительность",
    "Исходные данные",
])


# ============================================================
# 5. ВКЛАДКА КБЖУ
# ============================================================

with tabs[0]:

    st.subheader("Пищевая и энергетическая ценность")

    a, b, c, d = st.columns(4)

    a.metric("Белки", "4,6 г", "на 100 г")
    b.metric("Жиры", "29,6 г", "на 100 г")
    c.metric("Углеводы всего", "3,8 г", "на 100 г")
    d.metric("Энергетическая ценность", "297 ккал", "≈ 1243 кДж")

    st.caption(
        "В составе 3,8 г углеводов учтены 2,2 г усвояемых "
        "углеводов и 1,6 г пищевых волокон. "
        "Пищевые волокна учитываются отдельно при расчёте энергии."
    )

    portion = st.slider(
        "Масса порции, г",
        10, 200, 30, 5,
        key="portion"
    )

    factor = portion / 100

    portion_df = pd.DataFrame({
        "Показатель": [
            "Белки",
            "Жиры",
            "Усвояемые углеводы",
            "Пищевые волокна",
            "Углеводы всего",
            "Энергия"
        ],

        f"На {portion} г": [
            OUR["protein"] * factor,
            OUR["fat"] * factor,
            OUR["available_carbs"] * factor,
            OUR["fiber"] * factor,
            OUR["carbs_total"] * factor,
            OUR["kcal"] * factor,
        ],

        "Единица": [
            "г", "г", "г", "г", "г", "ккал"
        ]
    })

    st.dataframe(
        portion_df.round(2),
        hide_index=True,
        use_container_width=True
    )

    energy_parts = pd.DataFrame({
        "Компонент": [
            "Белки",
            "Жиры",
            "Усвояемые углеводы",
            "Пищевые волокна"
        ],

        "Энергия, ккал": [
            4 * OUR["protein"],
            9 * OUR["fat"],
            4 * OUR["available_carbs"],
            2 * OUR["fiber"],
        ]
    })

    fig = px.pie(
        energy_parts,
        names="Компонент",
        values="Энергия, ккал",
        hole=0.48,
        title="Вклад компонентов в энергетическую ценность"
    )

    fig.update_layout(height=420)

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Расчёт энергетической ценности**")

    st.latex(
        r"E = 4Б + 9Ж + 4У_{\mathrm{усв.}} + 2ПВ"
    )

    st.write(
        "E = 4 × 4,6 + 9 × 29,6 + 4 × 2,2 + "
        "2 × 1,6 = 296,8 ≈ 297 ккал."
    )


# ============================================================
# 6. КВАЛИМЕТРИЧЕСКАЯ МОДЕЛЬ
# ============================================================

with tabs[1]:

    st.subheader("Квалиметрическая модель")

    dfq, group_scores, Q = build_quality_model(
        expert,
        GROUP_WEIGHTS
    )

    left, right = st.columns([1.2, 1])

    with left:

        st.markdown(
            "**Единичные показатели и нормированные оценки q**"
        )

        st.dataframe(
            dfq.round(3),
            hide_index=True,
            use_container_width=True
        )

    with right:

        gsdf = pd.DataFrame({
            "Группа": list(group_scores),
            "Оценка": list(group_scores.values())
        })

        fig = px.bar(
            gsdf,
            x="Группа",
            y="Оценка",
            color="Оценка",
            color_continuous_scale="RdYlGn",
            range_y=[0, 1],
            title="Комплексные оценки по группам"
        )

        fig.update_layout(
            height=400,
            showlegend=False
        )

        st.plotly_chart(fig, use_container_width=True)

    st.metric(
        "Интегральный показатель Q (учебная модель)",
        f"{Q:.3f}"
    )

    st.caption(
        "Q — условная сводная оценка по выбранным весам и шкалам. "
        "Она не подтверждает безопасность продукта."
    )

    st.subheader("Отдельный барьер безопасности")

    measured_ph = st.number_input(
        "Измеренный pH готового соуса",
        min_value=2.0,
        max_value=7.0,
        value=4.4,
        step=0.01
    )

    micro_pass = st.checkbox(
        "Микробиологические испытания партии соответствуют критериям",
        value=False
    )

    ph_pass = measured_ph <= 4.4

    if ph_pass and micro_pass:

        st.success(
            "По двум введённым признакам партия проходит "
            "предварительный экран. Это не заменяет полный план HACCP."
        )

    else:

        st.error(
            "Партия не должна считаться допущенной автоматически: "
            + ("pH выше целевого значения 4,4. " if not ph_pass else "")
            + (
                "Нет подтверждения соответствия микробиологических испытаний."
                if not micro_pass else ""
            )
        )

    st.caption(
        "pH ≤ 4,4 — проектная целевая характеристика. "
        "Кислотность сама по себе не доказывает уничтожение патогенов."
    )


# ============================================================
# 7. СРАВНЕНИЕ С АНАЛОГАМИ
# ============================================================

with tabs[2]:

    st.subheader(
        "Сравнение пищевого профиля с рыночными аналогами"
    )

    comp = pd.DataFrame([
        {
            "Продукт": name,
            "Белки, г": v["protein"],
            "Жиры, г": v["fat"],
            "Углеводы, г": v["carbs"],
            "Ккал": v["kcal"],
            "Источник": v["source"]
        }

        for name, v in ANALOGS.items()
    ])

    st.dataframe(
        comp,
        hide_index=True,
        use_container_width=True
    )

    metric = st.selectbox(
        "Показатель для диаграммы",
        ["Белки, г", "Жиры, г", "Углеводы, г", "Ккал"]
    )

    fig = px.bar(
        comp,
        x="Продукт",
        y=metric,
        color="Продукт",
        text_auto=".1f",
        title=f"{metric} на 100 г продукта"
    )

    fig.update_layout(
        height=430,
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Сравнение отражает только опубликованные показатели "
        "пищевой ценности. Рецептуры, назначение и сенсорные "
        "свойства продуктов отличаются."
    )


# ============================================================
# 8. ВЛИЯНИЕ РЕЦЕПТУРЫ
# ============================================================

with tabs[3]:

    st.subheader(
        "Влияние дозировки масла на пищевую ценность"
    )

    st.write(
        "При изменении количества масла вода корректируется так, "
        "чтобы масса рецептуры оставалась 1000 г. "
        "Для ориентировочного расчёта принято, что остальные "
        "ингредиенты дают около 46 г жира на 1 кг."
    )

    oil_values = np.arange(200, 301, 10)

    fat_values = (oil_values + 46) / 10

    kcal_values = [
        energy_kcal(
            OUR["protein"],
            f,
            OUR["available_carbs"],
            OUR["fiber"]
        )
        for f in fat_values
    ]

    water_values = 706 - oil_values

    sens = pd.DataFrame({
        "Масло, г/кг": oil_values,
        "Вода, г/кг": water_values,
        "Жиры, г/100 г": fat_values,
        "Энергия, ккал/100 г": kcal_values
    })

    fig = make_subplots(
        specs=[[{"secondary_y": True}]]
    )

    fig.add_trace(
        go.Scatter(
            x=sens["Масло, г/кг"],
            y=sens["Жиры, г/100 г"],
            mode="lines+markers",
            name="Жиры, г/100 г"
        ),
        secondary_y=False
    )

    fig.add_trace(
        go.Scatter(
            x=sens["Масло, г/кг"],
            y=sens["Энергия, ккал/100 г"],
            mode="lines+markers",
            name="Ккал/100 г"
        ),
        secondary_y=True
    )

    fig.add_vline(
        x=250,
        line_dash="dash",
        line_color="red",
        annotation_text="Текущая рецептура"
    )

    fig.update_yaxes(
        title_text="Жиры, г/100 г",
        secondary_y=False
    )

    fig.update_yaxes(
        title_text="Энергия, ккал/100 г",
        secondary_y=True
    )

    fig.update_xaxes(
        title_text="Растительное масло, г на 1 кг"
    )

    fig.update_layout(
        height=480,
        title="Расчётный сценарий при компенсации масла водой"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        sens.round(1),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Текущая рецептура")

    recipe = pd.DataFrame([
        ("Масло растительное рафинированное", 250.0),
        ("Вода питьевая", 456.0),
        ("Яичный желток пастеризованный", 90.0),
        ("Сыр Пармезан", 80.0),
        ("Лимонный сок", 30.0),
        ("Горчица готовая", 30.0),
        ("Клетчатка цитрусовая", 20.0),
        ("Сахар-песок", 10.0),
        ("Соль поваренная", 12.0),
        ("Уксус столовый 9%", 10.0),
        ("Чеснок свежий", 10.0),
        ("Перец чёрный молотый", 2.0),
    ], columns=["Компонент", "г на 1 кг"])

    st.dataframe(
        recipe,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Сумма рецептуры — 1000 г. "
        "Загрузка при потерях 3% — 1030,93 г."
    )

    st.subheader("Другие факторы рецептуры")

    st.write(
        "Влияние количества желтка, цитрусовой клетчатки и воды "
        "на стабильность и консистенцию необходимо подтверждать "
        "экспериментально. Для построения регрессий нужно провести "
        "серию опытов и измерить вязкость и расслоение."
    )


# ============================================================
# 9. КОРРЕКТИРОВКА КОНСИСТЕНЦИИ И РЕЦЕПТУРЫ
# ============================================================

with tabs[4]:

    st.subheader(
        "Корректировка консистенции и состава рецептуры"
    )

    st.write(
        "Выберите наблюдаемую проблему. Дашборд предложит "
        "пробный вариант изменения дозировок и автоматически "
        "пересчитает рецептуру на 1 кг."
    )

    base_recipe = {
        "Масло растительное рафинированное": 250.0,
        "Вода питьевая": 456.0,
        "Яичный желток пастеризованный": 90.0,
        "Сыр Пармезан": 80.0,
        "Лимонный сок": 30.0,
        "Горчица готовая": 30.0,
        "Клетчатка цитрусовая": 20.0,
        "Сахар-песок": 10.0,
        "Соль поваренная": 12.0,
        "Уксус столовый 9%": 10.0,
        "Чеснок свежий": 10.0,
        "Перец чёрный молотый": 2.0,
    }

    problem = st.selectbox(
        "Какую проблему консистенции вы наблюдаете?",
        [
            "Соус слишком густой",
            "Соус слишком жидкий",
            "Недостаточная вязкость / плохо держит форму",
            "Недостаточная устойчивость эмульсии",
            "Наблюдается расслоение",
            "Хочу вручную изменить ингредиенты"
        ],
        key="texture_problem"
    )

    severity = st.slider(
        "Степень выраженности проблемы",
        1, 3, 1,
        help="1 — небольшая корректировка; 3 — более заметная пробная корректировка.",
        key="texture_severity"
    )

    delta = {
        name: 0.0
        for name in base_recipe
    }

    explanation = ""
    process_note = ""

    # СЛУЧАЙ 1. СЛИШКОМ ГУСТОЙ СОУС

    if problem == "Соус слишком густой":

        step = 1.0 * severity

        delta["Клетчатка цитрусовая"] = -step
        delta["Вода питьевая"] = step

        explanation = (
            f"Снизить количество цитрусовой клетчатки "
            f"на {step:.1f} г и компенсировать массу водой."
        )

        process_note = (
            "Проверьте также время гидратации клетчатки: "
            "чрезмерная гидратация может усиливать загущение."
        )

    # СЛУЧАЙ 2. СЛИШКОМ ЖИДКИЙ СОУС

    elif problem == "Соус слишком жидкий":

        step = 1.0 * severity

        delta["Клетчатка цитрусовая"] = step
        delta["Вода питьевая"] = -step

        explanation = (
            f"Увеличить цитрусовую клетчатку на {step:.1f} г, "
            f"уменьшив воду на ту же массу."
        )

        process_note = (
            "Клетчатку предварительно диспергировать и гидратировать. "
            "Оценивать вязкость после выдержки."
        )

    # СЛУЧАЙ 3. НЕДОСТАТОЧНАЯ ВЯЗКОСТЬ

    elif problem == "Недостаточная вязкость / плохо держит форму":

        step = 1.5 * severity

        delta["Клетчатка цитрусовая"] = step
        delta["Вода питьевая"] = -step

        explanation = (
            f"Провести пробу с увеличением цитрусовой клетчатки "
            f"на {step:.1f} г/кг."
        )

        process_note = (
            "Сравнить образцы после одинакового времени гидратации "
            "и охлаждения. Не увеличивать клетчатку резко: "
            "возможна пастообразная текстура."
        )

    # СЛУЧАЙ 4. НЕДОСТАТОЧНАЯ УСТОЙЧИВОСТЬ ЭМУЛЬСИИ

    elif problem == "Недостаточная устойчивость эмульсии":

        step = 3.0 * severity

        delta["Яичный желток пастеризованный"] = step
        delta["Вода питьевая"] = -step

        explanation = (
            f"Проверить увеличение пастеризованного желтка "
            f"на {step:.1f} г/кг за счёт уменьшения воды."
        )

        process_note = (
            "Дополнительно проверьте скорость ввода масла, "
            "интенсивность перемешивания, температуру эмульгирования "
            "и порядок внесения фаз."
        )

    # СЛУЧАЙ 5. РАССЛОЕНИЕ

    elif problem == "Наблюдается расслоение":

        yolk_step = 2.0 * severity
        fiber_step = 0.5 * severity

        water_step = -(yolk_step + fiber_step)

        delta["Яичный желток пастеризованный"] = yolk_step
        delta["Клетчатка цитрусовая"] = fiber_step
        delta["Вода питьевая"] = water_step

        explanation = (
            f"Пробный вариант: желток +{yolk_step:.1f} г, "
            f"цитрусовая клетчатка +{fiber_step:.1f} г, "
            f"вода {water_step:.1f} г на 1 кг."
        )

        process_note = (
            "Расслоение может быть связано не только с рецептурой, "
            "но и с нарушением эмульгирования, температурой "
            "или условиями хранения."
        )

    # СЛУЧАЙ 6. РУЧНАЯ КОРРЕКТИРОВКА

    else:

        st.info(
            "Выберите компонент и величину изменения. "
            "Масса автоматически компенсируется водой."
        )

        manual_ingredient = st.selectbox(
            "Ингредиент для изменения",
            [
                "Масло растительное рафинированное",
                "Яичный желток пастеризованный",
                "Сыр Пармезан",
                "Лимонный сок",
                "Горчица готовая",
                "Клетчатка цитрусовая",
                "Сахар-песок",
                "Соль поваренная",
                "Уксус столовый 9%",
                "Чеснок свежий",
                "Перец чёрный молотый"
            ],
            key="manual_ingredient"
        )

        manual_delta = st.slider(
            "Изменение выбранного ингредиента, г/кг",
            -10.0,
            10.0,
            1.0,
            0.5,
            key="manual_delta"
        )

        delta[manual_ingredient] = manual_delta

        delta["Вода питьевая"] = -manual_delta

        explanation = (
            f"Изменить «{manual_ingredient}» на "
            f"{manual_delta:+.1f} г/кг. "
            f"Воду скорректировать на {-manual_delta:+.1f} г/кг."
        )

        process_note = (
            "Проверьте, что итоговое количество каждого компонента "
            "остаётся технологически допустимым."
        )

    # ПЕРЕСЧЁТ РЕЦЕПТУРЫ

    new_recipe = {
        name: base_recipe[name] + delta[name]
        for name in base_recipe
    }

    valid = all(
        value >= 0
        for value in new_recipe.values()
    )

    total_new = sum(new_recipe.values())

    st.markdown("**Предлагаемая корректировка**")

    st.write(explanation)

    st.caption(process_note)

    if not valid:

        st.error(
            "Получилось отрицательное количество ингредиента. "
            "Уменьшите величину изменения."
        )

    else:

        recipe_rows = []

        for name, old_value in base_recipe.items():

            new_value = new_recipe[name]

            recipe_rows.append({
                "Компонент": name,
                "Исходно, г/кг": old_value,
                "Изменение, г": delta[name],
                "Новая дозировка, г/кг": new_value,
                "Загрузка при потерях 3%, г": new_value / 0.97
            })

        result_recipe = pd.DataFrame(recipe_rows)

        st.dataframe(
            result_recipe.round(2),
            hide_index=True,
            use_container_width=True
        )

        x1, x2, x3 = st.columns(3)

        x1.metric(
            "Масса новой рецептуры",
            f"{total_new:.1f} г"
        )

        x2.metric(
            "Сумма изменений",
            f"{sum(delta.values()):+.1f} г"
        )

        x3.metric(
            "Загрузка с потерями 3%",
            f"{total_new / 0.97:.2f} г"
        )

        if abs(total_new - 1000.0) < 0.001:

            st.success(
                "Материальный баланс соблюдён: "
                "новая рецептура составляет 1000 г."
            )

        else:

            st.error(
                "Сумма рецептуры отличается от 1000 г. "
                "Проверьте корректировку."
            )

        changed = result_recipe[
            result_recipe["Изменение, г"].abs() > 0.0001
        ][
            [
                "Компонент",
                "Исходно, г/кг",
                "Изменение, г",
                "Новая дозировка, г/кг"
            ]
        ]

        st.markdown("**Только изменившиеся ингредиенты**")

        st.dataframe(
            changed.round(2),
            hide_index=True,
            use_container_width=True
        )

        csv = result_recipe.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "Скачать скорректированную рецептуру CSV",
            data=csv,
            file_name="caesar_recipe_adjusted.csv",
            mime="text/csv"
        )

    st.warning(
        "Предлагаемые изменения — стартовые уровни для опытных образцов, "
        "а не установленные технологические зависимости. "
        "Для выбора оптимума приготовьте контрольный и опытные образцы, "
        "затем сравните вязкость, стабильность эмульсии, расслоение "
        "и органолептику при одинаковых условиях."
    )


# ============================================================
# 10. СЦЕНАРИЙ ХРАНЕНИЯ Q10
# ============================================================

with tabs[5]:

    st.subheader(
        "Сценарная модель температурного влияния (Q10)"
    )

    st.warning(
        "Это иллюстрация температурной зависимости скорости "
        "изменения показателя качества. Она не устанавливает "
        "срок годности и не заменяет реальные испытания."
    )

    col1, col2, col3 = st.columns(3)

    t_ref = col1.slider(
        "Температура базового сценария, °C",
        0, 10, 4
    )

    days_ref = col2.slider(
        "Условное время до предельного изменения, суток",
        5, 90, 30
    )

    q10 = col3.slider(
        "Коэффициент Q10",
        1.5, 4.0, 2.5, 0.1
    )

    q_threshold = 0.8

    k_ref = -np.log(q_threshold) / days_ref

    def k_at_temp(temp):

        return (
            k_ref
            * q10 ** ((temp - t_ref) / 10.0)
        )

    times = np.linspace(0, 90, 300)

    fig = go.Figure()

    for temp in [2, 4, 10, 20, 25]:

        fig.add_trace(
            go.Scatter(
                x=times,
                y=np.exp(-k_at_temp(temp) * times),
                mode="lines",
                name=f"{temp} °C"
            )
        )

    fig.add_hline(
        y=q_threshold,
        line_dash="dash",
        line_color="red",
        annotation_text="Условный порог q = 0,8"
    )

    fig.update_layout(
        xaxis_title="Время, сутки",
        yaxis_title="Относительный показатель качества q(t)",
        title="Иллюстративные кривые при разных температурах",
        height=470
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    scenario = pd.DataFrame([
        {
            "Температура, °C": temp,
            "Условное время до q=0,8, сут":
                round(-np.log(q_threshold) / k_at_temp(temp), 1)
        }

        for temp in [2, 4, 10, 20, 25]
    ])

    st.dataframe(
        scenario,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Числа зависят от выбранных условных параметров Q10 "
        "и базового времени. Не указывайте их на этикетке "
        "как подтверждённый срок годности."
    )


# ============================================================
# 11. АНАЛИЗ ЧУВСТВИТЕЛЬНОСТИ
# ============================================================

with tabs[6]:

    st.subheader(
        "Анализ чувствительности интегрального показателя Q"
    )

    _, _, base_q = build_quality_model(
        expert,
        GROUP_WEIGHTS
    )

    sensitivity_rows = []

    for group, weight in GROUP_WEIGHTS.items():

        for label, multiplier in [
            ("+30%", 1.3),
            ("−30%", 0.7)
        ]:

            changed = dict(GROUP_WEIGHTS)

            changed[group] = max(
                0.000001,
                weight * multiplier
            )

            changed = normalized_weights(changed)

            _, _, q_changed = build_quality_model(
                expert,
                changed
            )

            sensitivity_rows.append({
                "Группа": group,
                "Изменение веса": label,
                "Изменение Q": q_changed - base_q
            })

    sens_df = pd.DataFrame(sensitivity_rows)

    fig = px.bar(
        sens_df,
        x="Изменение Q",
        y="Группа",
        color="Изменение веса",
        orientation="h",
        barmode="group",
        title=(
            f"Изменение Q при изменении одного веса на ±30% "
            f"(база Q={base_q:.3f})"
        )
    )

    fig.update_layout(height=470)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Анализ показывает чувствительность математической модели "
        "к выбранным весам. Он не доказывает физическое влияние "
        "ингредиентов на качество."
    )


# ============================================================
# 12. ИСХОДНЫЕ ДАННЫЕ
# ============================================================

with tabs[7]:

    st.subheader("Исходные данные и ограничения")

    st.markdown(
        "**Расчётные показатели разработанного соуса на 100 г**"
    )

    st.dataframe(
        pd.DataFrame([
            ("Белки", OUR["protein"], "г"),
            ("Жиры", OUR["fat"], "г"),
            ("Усвояемые углеводы", OUR["available_carbs"], "г"),
            ("Пищевые волокна", OUR["fiber"], "г"),
            ("Углеводы всего", OUR["carbs_total"], "г"),
            ("Энергия", OUR["kcal"], "ккал"),
            ("Энергия", OUR["kj"], "кДж"),
        ], columns=["Показатель", "Значение", "Единица"]).round(2),
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        "**Что необходимо подтвердить экспериментально**"
    )

    for item in [
        "Фактические КБЖУ — по спецификациям сырья и/или лабораторному анализу.",
        "Содержание пищевых волокон — по спецификации цитрусовой клетчатки.",
        "pH готового соуса и его изменение в течение хранения.",
        "Стабильность эмульсии, вязкость и отсутствие синерезиса.",
        "Микробиологические показатели и безопасность продукта.",
        "Срок годности в выбранной упаковке при заданной температуре.",
        "Органолептические оценки — по результатам дегустационной комиссии.",
        "Себестоимость — по актуальным закупочным ценам."
    ]:

        st.markdown(f"- {item}")

    st.markdown("**Формулы модели**")

    st.latex(
        r"q_{+} = \min\left(1,\frac{P}{P_{\mathrm{цель}}}\right)"
    )

    st.latex(
        r"q_{-} = \min\left(1,\frac{P_{\mathrm{ориентир}}}{P}\right)"
    )

    st.latex(
        r"Q = \sum_i W_i Q_i,\qquad \sum_i W_i=1"
    )


# ============================================================
# 13. ЗАВЕРШЕНИЕ
# ============================================================

st.divider()

st.caption(
    "Учебный прототип для проекта соуса «Цезарь» Clean Label. "
    "Перед использованием результатов в технологическом регламенте "
    "или маркировке необходимы подтверждающие испытания."
)
