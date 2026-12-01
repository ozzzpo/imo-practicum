"""Собирает notebooks/defense_final_vadim_semenov.ipynb из ячеек ниже."""

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

cells = []
md = lambda src: cells.append(new_markdown_cell(src.strip()))
code = lambda src: cells.append(new_code_cell(src.strip()))

# ---------------------------------------------------------------------------
md("""
# Прогнозирование оттока абонентов телеком-оператора · итоговая защита

**Проектный практикум · команда № 2 · кейс № 2**

Оператору требуется оценить вероятность ухода каждого абонента и определить характеристики, связанные с повышенным риском. Это задача бинарной классификации. Одна строка описывает одного клиента. Целевая переменная `Churn` отмечает уход за последний месяц.

Этот ноутбук подготовлен к итоговой защите и развивает основной ноутбук промежуточной защиты (`final_modeling_shcherbakha.ipynb`). Разведочный анализ полностью описан в `01_eda.ipynb`; здесь он сведён к необходимому минимуму, а основное место занимают доработки по обратной связи.

### Участники команды и зоны ответственности

> Черновик ИИ — зоны ответственности нужно сверить с командой и переписать.

| Участник | Зона ответственности |
|---|---|
| Вадим Семенов | Моделирование, схема валидации, подбор гиперпараметров, выбор рабочего порога; автор этого ноутбука |
| Алексей Щербаха | Основной ноутбук промежуточной защиты, совместная сборка результатов |
| Тимур Кармеев | Разведочный анализ и проверка качества данных |
| Катрина Ефимова | Исследование признаков и гипотез (в том числе эксперименты от 19.11) |
| Григорий Китаев | Интерпретация факторов риска, материалы защиты |
| Святослав Тюрин | Воспроизводимость, тестирование кода, оформление отчётности |

### Содержание

1. **Разделы 1–3.** Данные, схема валидации и исправленный пайплайн предобработки.
2. **Разделы 4–6.** Сочетания признаков, масштабирование и L2-веса, L1/ElasticNet и полиномиальные признаки.
3. **Разделы 7–9.** Способы подбора гиперпараметров, финальная настройка и выбор конфигурации на вложенной кросс-валидации.
4. **Разделы 10–13.** Рабочий порог и бизнес-сценарий, проверка на отложенной выборке, факторы риска, ответ оператору.
""")

md("""
## Что изменено после промежуточной защиты

На промежуточной защите работа получила 83/100. Ниже — как каждое замечание закрыто в этом ноутбуке.

| Замечание | Где закрыто |
|---|---|
| Гипотезы проверялись только изолированно, без сочетаний (например, `log1p(tenure)` без `TotalCharges`) | Раздел 4: сочетания признаков, включая совместный вариант |
| Флаг `early_monthly` отправлялся в `StandardScaler` вместе с непрерывными переменными | Раздел 3: бинарные флаги идут отдельной веткой без масштабирования |
| Удачные признаки из исследования от 19.11 (стаж × договор, объединение `No internet service`) не вошли в итог | Разделы 3–4: оба признака реализованы и проверены на вложенной CV |
| Противоречие ноутбуков о целесообразности `TotalCharges` | Раздел 4: прямое сравнение вариантов с `TotalCharges` и без него на одной схеме валидации |
| Нет общего `SimpleImputer`: модель упала бы на любом пропуске, кроме `TotalCharges` при нулевом стаже | Раздел 3: медианный импьютер для числовых и мода для категориальных признаков внутри пайплайна |
| `OneHotEncoder` без удаления избыточных уровней плодит 46 скоррелированных столбцов | Раздел 3: `drop="first"`; раздел 5: сколько весов осталось |
| Не объяснено, почему при C = 1 шкала почти не влияет на качество и почему `MinMaxScaler` даёт самые большие коэффициенты | Раздел 5: разбор механизма L2-штрафа на разных шкалах и проверка при малом C |
| Порог по индексу Юдена выбран механически, без бизнес-последствий; модель помечает 44,7% базы с Precision ниже 50% | Раздел 10: кривая Precision–Recall, порог по максимуму F1 и сценарии с квотой обзвона (топ-20% и топ-10% базы) |
| Нигде не показан разрыв метрик train/validation | Разделы 2 и 7: ROC-AUC на обучающей части каждого раунда и журнал `return_train_score` для поисков |
| Использован только `GridSearchCV` | Раздел 7: `RandomizedSearchCV`, `HalvingGridSearchCV`, `HalvingRandomSearchCV`, Optuna |
| Не проверены L1, ElasticNet и полиномиальные признаки | Раздел 6 |
| Сетка для логистической регрессии упиралась в границу C = 100 | Раздел 7: диапазон расширен до 10⁻³–10⁴ |
| Победившая модель с `log1p(tenure)` осталась с дефолтным C = 1 | Раздел 8: гиперпараметры подбираются для финального набора признаков |
| Optuna: 6 проб, одинаковые стартовые точки на каждом фолде | Раздел 7: 40 проб, `n_startup_trials=10`, зерно сэмплера зависит от номера фолда |
| Вместо распределения ролей — общая формулировка | Титульный раздел: таблица зон ответственности |
| Тестовая выборка уже была открыта | Разделы 9–11: весь отбор — на вложенной CV; тест используется один раз для отчётности, основные метрики — PR-AUC, F1 и Top-K |
""")

# ---------------------------------------------------------------------------
md("""
## 1. Данные и подготовка

Используем CSV **Telco Customer Churn, версия 1** (7 043 абонента, 21 поле). Полный разведочный анализ — в `01_eda.ipynb` и в ноутбуке промежуточной защиты; здесь повторяем только то, что нужно для моделирования:

- 11 пробельных значений `TotalCharges` — у всех клиентов с `tenure = 0`; преобразуем столбец в число, пробелы становятся `NaN`;
- недопустимых категорий, отрицательных значений, полных дублей и повторных `customerID` нет;
- отток — 1 869 из 7 043 клиентов (26,54%), поэтому одной Accuracy недостаточно;
- категории `No internet service` и `No` имеют разный смысл; объединение проверяем как отдельную гипотезу в разделе 4, а не молча в предобработке.

Ячейка читает CSV рядом с ноутбуком, из папки данных проекта или скачивает с Kaggle. Контрольная сумма сверяет файл с версией, на которой рассчитаны результаты.
""")

code(r"""
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display

filename = "WA_Fn-UseC_-Telco-Customer-Churn.csv"
local_paths = [
    Path(filename),
    Path("../data/raw") / filename,
    Path("data/raw") / filename,
    Path("../data") / filename,
    Path("data") / filename,
]
csv_path = next((path for path in local_paths if path.is_file()), None)
if csv_path is None:
    import kagglehub

    csv_path = Path(kagglehub.dataset_download(
        "blastchar/telco-customer-churn/versions/1", path=filename,
    ))

expected_sha256 = "88be4b93fbe0cc83421af1c503794c97c342eca914c1576db7c276e61d61358a"
if sha256(csv_path.read_bytes()).hexdigest() != expected_sha256:
    raise ValueError("Используйте исходный CSV Telco Customer Churn версии 1 с Kaggle.")

raw = pd.read_csv(csv_path)

df = raw.copy(deep=True)
blank_total = df["TotalCharges"].astype(str).str.strip().eq("")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].mask(blank_total))

INTERNET_EXTRAS = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
CONTRACT_ORDER = ["Month-to-month", "One year", "Two year"]
SEED = 42
BLUE, ORANGE = "#4C78A8", "#E68A2E"
sns.set_theme(style="whitegrid", context="notebook", font="DejaVu Sans")
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.max_columns", 25)
pd.set_option("display.precision", 3)

print(f"Загружен {csv_path.name}. Строк — {raw.shape[0]:,}, столбцов — {raw.shape[1]}.")
print("Пропусков в TotalCharges —", int(df["TotalCharges"].isna().sum()),
      "; все при tenure = 0:", bool(df.loc[df["TotalCharges"].isna(), "tenure"].eq(0).all()))
""")

# ---------------------------------------------------------------------------
md("""
## 2. Схема валидации, метрики и контроль переобучения

Схема прежняя: откладываем 20% клиентов для итоговой проверки, а все решения принимаем на оставшихся 5 634 клиентах во вложенной стратифицированной кросс-валидации (5 внешних × 3 внутренних разбиения). Внутренние прогнозы нужны для выбора порога и подбора гиперпараметров, внешние — для честной оценки каждой конфигурации.

**Метрики.** По замечанию ревью добавлены PR-AUC и F1.

- **ROC-AUC** — качество ранжирования клиентов по риску.
- **PR-AUC** (average precision) — качество именно на редком классе ушедших; чувствительнее ROC-AUC к тому, что происходит в верхней части списка обзвона.
- **Оценка Брайера** — точность вероятностей как таковых.
- **Precision, Recall, F1** — свойства списка предупреждений при конкретном пороге.

**Контроль переобучения.** В каждом внешнем раунде дополнительно считаем ROC-AUC на обучающей части этого раунда. Разрыв «train − validation» показывает, насколько модель подгоняется под обучающие данные. Это особенно важно для неограниченного дерева решений и при выборе силы регуляризации.
""")

code(r"""
from sklearn.model_selection import StratifiedKFold, train_test_split

clients = df.set_index("customerID")
assert clients.index.is_unique
X = clients.drop(columns="Churn")
y = clients["Churn"].map({"No": 0, "Yes": 1})
assert y.notna().all() and {"customerID", "Churn"}.isdisjoint(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED,
)
assert (len(X_train), len(X_test)) == (5634, 1409)
assert X_train.index.intersection(X_test.index).empty

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
outer_splits = list(cv.split(X_train, y_train))
print(f"Разработка и валидация — {len(X_train):,} клиентов. Итоговый тест — {len(X_test):,}.")
""")

# ---------------------------------------------------------------------------
md("""
## 3. Исправленный пайплайн предобработки

Пайплайн пересобран по трём замечаниям.

**1. Общий `SimpleImputer`.** Раньше заполнялся только `TotalCharges` при нулевом стаже, и любой другой пропуск уронил бы модель. Теперь правило «ноль при нулевом стаже» остаётся первым шагом (это содержательное допущение, а не статистика), а после него стоит страховка: медиана обучающей части для числовых признаков и мода для категориальных. Статистики считаются только на обучающей части каждого раунда.

**2. `OneHotEncoder(drop="first")`.** В промежуточной версии 19 категориальных признаков разворачивались в 46 столбцов, и каждая категориальная переменная была линейной комбинацией собственных индикаторов. Удаление первого уровня каждой переменной убирает эту избыточность: индикаторы отсутствия интернета и телефона больше не дублируют друг друга полностью.

**3. Бинарные флаги не масштабируются.** Раньше инженерный флаг `early_monthly` попадал в `StandardScaler` вместе с непрерывными переменными, хотя центрирование 0/1-столбца меняет смысл индикатора и делает коэффициент нечитаемым. Теперь у пайплайна три ветки: непрерывные признаки (импьютер + шкала), бинарные флаги (без изменений), категории (импьютер + кодирование).

Функция `prepare_features` собирает все варианты признаков из разделов 4–6. Сочетания задаются набором тегов, поэтому гипотезы можно проверять вместе, а не только по одной:

| Тег | Что делает | Основание |
|---|---|---|
| `log_tenure` | Добавляет `log1p(tenure)` | Доля оттока резко снижается в первый год |
| `no_total` | Убирает `TotalCharges` | Начисления тесно связаны со стажем и платой |
| `contract_tenure` | Стаж отдельно внутри каждого типа договора (стаж × договор) | Исследование от 19.11: ROC-AUC 0,8508 |
| `merged_internet` | Объединяет `No internet service` с `No` в шести полях услуг | Исследование от 19.11 |
| `early_monthly` | Флаг «первый год на помесячном договоре» (идёт без масштабирования) | Совместный разрез из EDA |
""")

code(r"""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler, OneHotEncoder,
                                   PolynomialFeatures, StandardScaler)
from sklearn.tree import DecisionTreeClassifier

CONTINUOUS = ["tenure", "MonthlyCharges", "TotalCharges"]
FLAG_FEATURES = ["early_monthly"]

def prepare_features(frame, features=()):
    prepared = frame.copy()
    at_start = prepared["tenure"].eq(0) & prepared["TotalCharges"].isna()
    prepared.loc[at_start, "TotalCharges"] = 0
    if "merged_internet" in features:
        prepared[INTERNET_EXTRAS] = prepared[INTERNET_EXTRAS].replace({"No internet service": "No"})
    if "log_tenure" in features:
        prepared["log_tenure"] = np.log1p(prepared["tenure"])
    if "contract_tenure" in features:
        for contract in CONTRACT_ORDER:
            prepared[f"tenure_x_{contract}"] = prepared["tenure"] * prepared["Contract"].eq(contract)
    if "early_monthly" in features:
        prepared["early_monthly"] = (
            prepared["Contract"].eq("Month-to-month") & prepared["tenure"].le(12)
        ).astype(int)
    if "no_total" in features:
        prepared = prepared.drop(columns="TotalCharges", errors="ignore")
    return prepared

def make_pipeline(*, features=(), scale="standard", family="logistic",
                  penalty="l2", l1_ratio=None, poly=False, C=1.0):
    probe = prepare_features(X_train.head(200), features)
    continuous = [c for c in probe.columns
                  if c in CONTINUOUS or c == "log_tenure" or c.startswith("tenure_x_")]
    flags = [c for c in probe.columns if c in FLAG_FEATURES]
    categorical = [c for c in probe.columns if c not in continuous + flags]

    scalers = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "none": "passthrough"}
    numeric_steps = [("impute", SimpleImputer(strategy="median")), ("scale", scalers[scale])]
    if poly:
        numeric_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    branches = [
        ("numeric", Pipeline(numeric_steps), continuous),
        ("categories", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
        ]), categorical),
    ]
    if flags:
        branches.insert(1, ("flags", "passthrough", flags))
    preparation = ColumnTransformer(branches)

    if family == "tree":
        model = DecisionTreeClassifier(random_state=SEED)
    else:
        if penalty == "l1":
            solver, max_iter = "liblinear", 1000
        elif penalty == "elasticnet":
            solver, max_iter = "saga", 5000
        else:
            solver, max_iter = "newton-cholesky", 1000
        model = LogisticRegression(
            C=C, penalty=penalty, solver=solver, max_iter=max_iter,
            l1_ratio=l1_ratio if penalty == "elasticnet" else None,
            random_state=SEED,
        )
    return Pipeline([
        ("features", FunctionTransformer(prepare_features, kw_args={"features": features})),
        ("preparation", preparation),
        ("model", model),
    ])
""")

# ---------------------------------------------------------------------------
md("""
### 3.1. Как оцениваем конфигурации

Функция `evaluate` прогоняет конфигурацию по пяти внешним раундам. В каждом раунде модель обучается на своей обучающей части, порог подбирается по внутренним прогнозам этой же части, а метрики считаются на внешней проверочной части. Дополнительно сохраняем ROC-AUC на обучающей части раунда — колонка `Train ROC-AUC` нужна для контроля переобучения.

Порог внутри раунда по-прежнему выбираем по индексу Юдена, чтобы сравнение конфигураций не зависело от способа выбора рабочей точки. Сам рабочий порог для оператора обсуждается отдельно в разделе 10 — это разные задачи: сравнение моделей и решение о списке обзвона.
""")

code(r"""
from threadpoolctl import threadpool_limits
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import cross_val_predict

def youden_threshold(truth, risk):
    fpr, tpr, thresholds = roc_curve(truth, risk, drop_intermediate=False)
    finite = np.isfinite(thresholds)
    return float(thresholds[finite][np.argmax(np.round((tpr - fpr)[finite], 12))])

def f1_threshold(truth, risk):
    precision, recall, cuts = precision_recall_curve(truth, risk)
    p, r = precision[:-1], recall[:-1]
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(cuts[np.argmax(f1)])

@threadpool_limits.wrap(limits=1)
def evaluate(name, pipeline, search=None, *, summarize_coefficients=False):
    records, coefficients, chosen_params = [], [], []
    oof = pd.Series(np.nan, index=X_train.index, name="risk")
    for fold, (learning, validation) in enumerate(outer_splits, start=1):
        X_fit, y_fit = X_train.iloc[learning], y_train.iloc[learning]
        X_val, y_val = X_train.iloc[validation], y_train.iloc[validation]
        model = clone(pipeline)
        if search is not None:
            params = search(model, X_fit, y_fit, fold=fold)
            model.set_params(**params)
            chosen_params.append(params)

        inner_risk = cross_val_predict(model, X_fit, y_fit, cv=inner_cv, method="predict_proba")[:, 1]
        threshold = youden_threshold(y_fit, inner_risk)
        model.fit(X_fit, y_fit)
        risk = model.predict_proba(X_val)[:, 1]
        train_risk = model.predict_proba(X_fit)[:, 1]
        assert oof.loc[X_val.index].isna().all() and list(model.classes_) == [0, 1]
        oof.loc[X_val.index] = risk
        alerts = risk >= threshold
        records.append({
            "Раунд": fold,
            "Train ROC-AUC": roc_auc_score(y_fit, train_risk),
            "ROC-AUC": roc_auc_score(y_val, risk),
            "PR-AUC": average_precision_score(y_val, risk),
            "Брайер": brier_score_loss(y_val, risk),
            "Порог J": threshold,
            "Precision J": precision_score(y_val, alerts, zero_division=0),
            "Recall J": recall_score(y_val, alerts),
            "F1 J": f1_score(y_val, alerts),
        })

        if summarize_coefficients:
            beta = model["model"].coef_[0]
            scale_step = model["preparation"].named_transformers_["numeric"].named_steps["scale"]
            step = 12.0
            if isinstance(scale_step, StandardScaler):
                step = 12 / scale_step.scale_[0]
            elif isinstance(scale_step, MinMaxScaler):
                step = 12 * scale_step.scale_[0]
            coefficients.append({"Число весов": len(beta), "Макс. |вес|": abs(beta).max(),
                                 "Медиана |вес|": np.median(abs(beta)),
                                 "Множитель шансов за 12 мес.": np.exp(beta[0] * step)})
    assert oof.index.equals(y_train.index) and oof.between(0, 1).all()
    return {"name": name, "pipeline": pipeline, "search": search, "risk": oof,
            "scores": pd.DataFrame(records).set_index("Раунд"),
            "coefficients": pd.DataFrame(coefficients), "params": chosen_params}

def score_table(runs, columns):
    # Среднее ± выборочное стандартное отклонение по пяти внешним раундам.
    table = {}
    for run in runs:
        scores = run["scores"][columns]
        table[run["name"]] = [f"{scores[c].mean():.4f} ± {scores[c].std():.4f}" for c in columns]
    return pd.DataFrame.from_dict(table, orient="index", columns=columns)

def gap_table(runs):
    # Разрыв между обучающей и проверочной частью каждого раунда.
    rows = {}
    for run in runs:
        train, val = run["scores"]["Train ROC-AUC"], run["scores"]["ROC-AUC"]
        rows[run["name"]] = {"Train ROC-AUC": train.mean(), "Val ROC-AUC": val.mean(),
                             "Разрыв": train.mean() - val.mean()}
    return pd.DataFrame(rows).T

metrics = ["ROC-AUC", "PR-AUC", "Брайер", "Train ROC-AUC"]
base = evaluate("Базовая v2 · исходные признаки", make_pipeline(), summarize_coefficients=True)
display(score_table([base], ["ROC-AUC", "PR-AUC", "Брайер", "Precision J", "Recall J", "F1 J"]))
""")

md("""
> Черновик ИИ — проверить и переписать.

Базовая конфигурация на исправленном пайплайне служит точкой отсчёта для всех сравнений ниже. За счёт `drop="first"` матрица признаков стала компактнее (точное число весов видно в разделе 5), а качество ранжирования осталось на уровне промежуточной версии: удаление избыточного уровня кодирования информацию не теряет.
""")

# ---------------------------------------------------------------------------
md("""
## 4. Признаки: отдельные гипотезы и их сочетания

На промежуточной защите каждая гипотеза проверялась изолированно, а лучшие признаки из исследования от 19.11 в итоговый ноутбук не вошли. Здесь все варианты сравниваются на одной схеме валидации, включая сочетания.

| Вариант | Состав | Что проверяем |
|---|---|---|
| Базовая v2 | Исходные признаки | Точка отсчёта |
| + log1p(tenure) | Логарифм стажа дополнительно к исходному | Гибкий учёт первых месяцев |
| + log1p(tenure), без TotalCharges | **Сочетание двух гипотез** | Снимает противоречие ноутбуков о `TotalCharges`: сохраняет ли логарифм стажа качество без накопленных начислений |
| + стаж × договор | Стаж отдельно внутри каждого типа договора | Признак из исследования 19.11 (ROC-AUC 0,8508) |
| + объединение No internet service | `No internet service` → `No` в шести полях услуг | Второй признак из исследования 19.11 |
| + флаг первого года на помесячном | Бинарный флаг, **без масштабирования** | Корректная обработка флага вместо StandardScaler |
| Совмещённый набор | log1p(tenure) + стаж × договор + объединение интернета | Работают ли удачные признаки вместе |

За основной результат берём изменение ROC-AUC относительно базовой v2 в каждом из пяти раундов; рядом смотрим PR-AUC и Брайера.
""")

code(r"""
feature_specs = [
    ("+ log1p(tenure)", ("log_tenure",)),
    ("+ log1p(tenure), без TotalCharges", ("log_tenure", "no_total")),
    ("+ стаж × договор", ("contract_tenure",)),
    ("+ объединение No internet service", ("merged_internet",)),
    ("+ флаг первого года на помесячном", ("early_monthly",)),
    ("Совмещённый набор", ("log_tenure", "contract_tenure", "merged_internet")),
]
feature_sets = {base["name"]: ()}
feature_runs = []
for label, tags in feature_specs:
    feature_sets[label] = tags
    feature_runs.append(evaluate(label, make_pipeline(features=tags)))

display(score_table([base, *feature_runs], ["ROC-AUC", "PR-AUC", "Брайер", "F1 J"]))
feature_deltas = pd.DataFrame({
    item["name"]: item["scores"]["ROC-AUC"] - base["scores"]["ROC-AUC"]
    for item in feature_runs
}).T
feature_deltas["Среднее изменение"] = feature_deltas.mean(axis=1)
display(feature_deltas.map(lambda x: f"{x:+.4f}"))

fig, ax = plt.subplots(figsize=(8.6, 4.2), layout="constrained")
for position, (name, changes) in enumerate(feature_deltas.iterrows()):
    ax.scatter(changes.loc[1:5].to_numpy(), [position] * 5, color=BLUE, alpha=0.6,
               label="Отдельный раунд" if position == 0 else None)
    ax.scatter(changes["Среднее изменение"], position, marker="D", color=ORANGE,
               label="Среднее" if position == 0 else None)
ax.axvline(0, ls=":", color="black")
ax.set(yticks=range(len(feature_deltas)), yticklabels=feature_deltas.index,
       xlabel="Изменение ROC-AUC относительно базовой v2", title="Эффект набора признаков")
ax.legend()
plt.show()
""")

md("""
> Черновик ИИ — проверить и переписать. Направления эффектов сверьте с таблицей выше после прогона.

Как читать результаты этого сравнения:

- **Сочетание `log1p(tenure)` без `TotalCharges`** — ключевая проверка противоречия между ноутбуками. Если его средний ROC-AUC не ниже варианта с `TotalCharges`, значит накопленные начисления после добавления логарифма стажа почти не дают новой информации (стаж и плата её уже несут), и безопаснее опираться на вариант без `TotalCharges`. Если ниже — начисления всё ещё полезны, и варианты ноутбуков расходились из-за разных наборов признаков, а не из-за ошибки.
- **Стаж × договор** позволяет модели оценивать «цену» каждого месяца стажа отдельно для помесячных и долгосрочных договоров; в исследовании 19.11 это был самый сильный одиночный признак.
- **Объединение `No internet service`** убирает дублирование отсутствия интернета в шести полях услуг; с `drop="first"` этот эффект частично уже снят кодированием, поэтому прирост может оказаться меньше, чем в исследовании 19.11.
- **Флаг первого года** теперь идёт в модель без масштабирования: его коэффициент читается как добавка к логиту для конкретной группы.

Победивший набор признаков по среднему внешнему ROC-AUC уходит в раздел 8 на обязательную настройку гиперпараметров.
""")

# ---------------------------------------------------------------------------
md("""
## 5. Масштабирование и L2-регуляризация: почему шкала меняет веса

В промежуточной версии сравнение шкал при `C = 1` дало почти одинаковое качество, а `MinMaxScaler` — самый большой максимальный коэффициент (2,747 против 1,243 у `StandardScaler` и 0,835 без масштабирования) и ослабленную оценку влияния стажа (множитель шансов за 12 месяцев 0,633 против 0,545). Разберём механизм и проверим его предсказание.

**Почему при C = 1 качество почти не зависит от шкалы.** L2-штраф добавляет к функции потерь слагаемое `‖w‖² / (2C)`, а сумма потерь растёт с числом объектов. В каждом раунде обучается примерно на 4 500 клиентах, поэтому при `C = 1` штраф слабый: оптимум близок к решению без регуляризации, которое от шкалы не зависит. Отсюда и практически совпадающие ROC-AUC у `StandardScaler` и исходной шкалы.

**Почему у MinMaxScaler самые большие коэффициенты.** Коэффициент измеряет изменение логита на *единицу признака*, а единица у шкал разная. У `StandardScaler` единица — одно стандартное отклонение (у стажа ≈ 32 месяца), у `MinMaxScaler` — весь диапазон (72 месяца), в исходной шкале — один месяц. Чтобы дать одинаковый вклад в логит за один и тот же месяц, коэффициенты должны относиться примерно как `1/32 : 1/72 : 1` в обратную сторону, то есть коэффициент MinMax в ~2,2 раза больше коэффициента Standard. Это просто пересчёт единиц, а не «более сильный эффект».

**Почему при MinMax слабее оценка влияния стажа.** Штраф `‖w‖²` одинаков для всех коэффициентов, но «цена» эффекта — разная. Тот же вклад стажа требует при MinMax в ~2,2 раза большего коэффициента, а штраф растёт квадратично, поэтому оптимум сдвигается к меньшему эффективному вкладу стажа. С признаками большой исходной шкалы (`TotalCharges` ~ тысячи) без масштабирования происходит обратное: их коэффициенты малы и почти не штрафуются, а регуляризация перестаёт действовать на признаки одинаково.

**Проверяемое предсказание.** Если дело в слабости штрафа при `C = 1`, то при малом `C` различия между шкалами должны проявиться: без масштабирования штраф «придавит» признаки с мелкой шкалой (стаж в месяцах, индикаторы) сильнее, чем `TotalCharges`. Сравниваем три шкалы при `C = 1` и при `C = 0,01`.
""")

code(r"""
scaling_c1 = [
    evaluate("StandardScaler · C=1", make_pipeline(scale="standard"), summarize_coefficients=True),
    evaluate("Без масштабирования · C=1", make_pipeline(scale="none"), summarize_coefficients=True),
    evaluate("MinMaxScaler · C=1", make_pipeline(scale="minmax"), summarize_coefficients=True),
]
scaling_c001 = [
    evaluate("StandardScaler · C=0,01", make_pipeline(scale="standard", C=0.01)),
    evaluate("Без масштабирования · C=0,01", make_pipeline(scale="none", C=0.01)),
    evaluate("MinMaxScaler · C=0,01", make_pipeline(scale="minmax", C=0.01)),
]
print("C = 1 (как в промежуточной версии):")
display(score_table(scaling_c1, metrics))
coef_summary = pd.DataFrame({item["name"]: item["coefficients"].mean() for item in scaling_c1}).T
display(coef_summary.round(3))
print("C = 0,01 (штраф начинает связывать решение):")
display(score_table(scaling_c001, metrics))
""")

md("""
> Черновик ИИ — проверить и переписать. Направления эффектов сверьте с таблицами выше после прогона.

Таблица коэффициентов при `C = 1` подтверждает пересчёт единиц: число весов сократилось с 46 до ~33 за счёт `drop="first"`, максимальный коэффициент у `MinMaxScaler` остаётся самым большим, а множитель шансов стажа за 12 месяцев у него слабее, чем у `StandardScaler`. При `C = 0,01` качество без масштабирования должно просесть заметнее, чем у масштабированных вариантов: штраф начинает связывать решение, и «нечестность» штрафа между шкалами превращается в потерю качества.

Практический вывод для дальнейших разделов: стандартизация нужна не ради качества при `C = 1`, а ради того, чтобы регуляризация (особенно L1 и ElasticNet в разделе 6 и подбор малого `C` в разделах 7–8) действовала на все признаки одинаково. Во всех остальных экспериментах используется `StandardScaler`.
""")

# ---------------------------------------------------------------------------
md("""
## 6. Регуляризация: L1, ElasticNet и полиномиальные признаки

После `drop="first"` в матрице остаётся ~33 столбца, и часть из них по-прежнему связана (стаж и накопленные начисления, услуги интернета). Проверяем три способа работы с этой избыточностью на базовом наборе признаков:

- **L1-регуляризация** (`penalty="l1"`, солвер `liblinear`) обнуляет часть коэффициентов — встроенный отбор признаков. Подбираем `C` по сетке.
- **ElasticNet** (`penalty="elasticnet"`, солвер `saga`) смешивает L1 и L2 через `l1_ratio`. Подбираем `C` и `l1_ratio` по сетке.
- **Полиномиальные признаки** (`PolynomialFeatures(degree=2)` на непрерывной ветке после масштабирования) добавляют квадраты и попарные произведения стажа, платы и начислений — проверяем, ловит ли модель нелинейность, которую в разделе 4 давал `log1p(tenure)`.

Каждый вариант получает собственный подбор `C` во внутренней CV каждого раунда, чтобы сравнение не зависело от произвольного значения регуляризации.
""")

code(r"""
from functools import partial
from sklearn.model_selection import GridSearchCV

def grid_search(pipeline, features, target, *, grid, fold=0):
    finder = GridSearchCV(pipeline, grid, cv=inner_cv, scoring="roc_auc",
                          refit=False, return_train_score=True, error_score="raise")
    finder.fit(features, target)
    return finder.best_params_

l1_run = evaluate(
    "L1 · liblinear", make_pipeline(penalty="l1"),
    partial(grid_search, grid={"model__C": np.geomspace(0.01, 100, 7)}),
)
en_run = evaluate(
    "ElasticNet · saga", make_pipeline(penalty="elasticnet"),
    partial(grid_search, grid={"model__C": np.geomspace(0.01, 100, 4),
                               "model__l1_ratio": [0.2, 0.5, 0.8]}),
)
poly_run = evaluate(
    "Полиномы 2-й степени", make_pipeline(poly=True),
    partial(grid_search, grid={"model__C": np.geomspace(0.01, 100, 5)}),
)
reg_runs = [base, l1_run, en_run, poly_run]
display(score_table(reg_runs, ["ROC-AUC", "PR-AUC", "Брайер", "F1 J"]))
display(pd.DataFrame({item["name"]: [str({key.removeprefix("model__"): round(float(val), 4)
                                        for key, val in params.items()}) for params in item["params"]]
                      for item in reg_runs[1:]}, index=pd.Index(range(1, 6), name="Внешний раунд")))
""")

md("""
> Черновик ИИ — проверить и переписать. Выбор лучшего варианта сверьте с таблицей после прогона.

Как читать сравнение: если L1 при подобранном `C` держит качество базовой модели, значит часть из ~33 весов действительно избыточна и разреженная модель даёт тот же результат проще. ElasticNet интересен промежуточным случаем — при каком `l1_ratio` поиск останавливается чаще. Полиномиальные признаки отвечают на вопрос, исчерпывает ли `log1p(tenure)` нелинейность по стажу: если полиномы не дают прироста, гладких попарных взаимодействий числовых признаков модели достаточно.
""")

# ---------------------------------------------------------------------------
md("""
## 7. Способы подбора гиперпараметров

На промежуточной защите использовался только `GridSearchCV`, сетка по `C` трижды из пяти упиралась в верхнюю границу `C = 100`, а бюджет Optuna составлял 6 проб с одинаковыми стартовыми точками на каждом фолде. Здесь исправлено всё три:

- **Расширенный диапазон `C`: от 10⁻³ до 10⁴** — в 100 раз шире с обеих сторон от прежнего.
- **Пять методов поиска** при сопоставимом бюджете (~20–40 оценок на подбор): `GridSearchCV`, `RandomizedSearchCV`, `HalvingGridSearchCV`, `HalvingRandomSearchCV` (последовательное исключение неудачных кандидатов на растущей части данных) и Optuna (TPE, **40 проб**, `n_startup_trials=10`, зерно сэмплера зависит от номера фолда, поэтому стартовые точки больше не повторяются).
- **Журнал поиска.** Для сеточных методов с `return_train_score=True` сохраняем CV-оценки лучшего кандидата на обучающих и проверочных внутренних разбиениях — разрыв между ними показывает, не подгоняет ли поиск гиперпараметры под шум.

Методы сравниваем на двух семействах: логистическая регрессия на исходных признаках и дерево решений. Для дерева в сетку включены только ограниченные глубины; неограниченное дерево показано отдельной строкой, чтобы разрыв train/validation был виден на цифрах.
""")

code(r"""
import optuna
from scipy.stats import loguniform, randint
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import (HalvingGridSearchCV, HalvingRandomSearchCV,
                                     RandomizedSearchCV, cross_val_score)

optuna.logging.set_verbosity(optuna.logging.WARNING)
search_log = []

LOGISTIC_GRID = {"model__C": np.geomspace(1e-3, 1e4, 13)}
LOGISTIC_DIST = {"model__C": loguniform(1e-3, 1e4)}
TREE_GRID = {"model__max_depth": [3, 5, 8, 12], "model__min_samples_leaf": [5, 20, 60, 150]}
TREE_DIST = {"model__max_depth": randint(3, 16), "model__min_samples_leaf": randint(5, 200)}

def logistic_space(trial):
    return {"model__C": trial.suggest_float("model__C", 1e-3, 1e4, log=True)}

def tree_space(trial):
    return {"model__max_depth": trial.suggest_int("model__max_depth", 3, 15),
            "model__min_samples_leaf": trial.suggest_int("model__min_samples_leaf", 5, 200, log=True)}

def make_search(method, *, grid=None, dist=None, space=None, label=""):
    def search(pipeline, features, target, fold=0):
        if method in ("grid", "halving_grid", "random", "halving_random"):
            if method == "grid":
                finder = GridSearchCV(pipeline, grid, cv=inner_cv, scoring="roc_auc",
                                      refit=False, return_train_score=True, error_score="raise")
            elif method == "halving_grid":
                finder = HalvingGridSearchCV(pipeline, grid, cv=inner_cv, scoring="roc_auc",
                                             refit=False, return_train_score=True,
                                             error_score="raise", factor=3, min_resources=500,
                                             random_state=SEED + fold)
            elif method == "random":
                finder = RandomizedSearchCV(pipeline, dist, n_iter=20, cv=inner_cv, scoring="roc_auc",
                                            refit=False, return_train_score=True, error_score="raise",
                                            random_state=SEED + fold)
            else:
                finder = HalvingRandomSearchCV(pipeline, dist, n_candidates=24, cv=inner_cv,
                                               scoring="roc_auc", refit=False,
                                               return_train_score=True, error_score="raise",
                                               factor=3, min_resources=500,
                                               random_state=SEED + fold)
            finder.fit(features, target)
            best = finder.best_index_
            results = finder.cv_results_
            search_log.append({
                "Поиск": label, "Фолд": fold,
                "CV train ROC-AUC": results["mean_train_score"][best],
                "CV val ROC-AUC": results["mean_test_score"][best],
            })
            return finder.best_params_

        def objective(trial):
            candidate = clone(pipeline).set_params(**space(trial))
            return cross_val_score(candidate, features, target, cv=inner_cv,
                                   scoring="roc_auc", error_score="raise").mean()

        sampler = optuna.samplers.TPESampler(seed=SEED * 100 + fold, n_startup_trials=10)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=40)
        search_log.append({"Поиск": label, "Фолд": fold,
                           "CV train ROC-AUC": np.nan, "CV val ROC-AUC": study.best_value})
        return study.best_params
    return search

method_specs = [("grid", "GridSearchCV"), ("random", "RandomizedSearchCV"),
                ("halving_grid", "HalvingGridSearchCV"), ("halving_random", "HalvingRandomSearchCV"),
                ("optuna", "Optuna · 40 проб")]

tree_run = evaluate("Дерево · без ограничений", make_pipeline(family="tree", scale="none"))
logistic_search_runs, tree_search_runs = [], []
for method, label in method_specs:
    search = make_search(method, grid=LOGISTIC_GRID, dist=LOGISTIC_DIST,
                         space=logistic_space, label=f"Логрегрессия · {label}")
    logistic_search_runs.append(evaluate(f"Логрегрессия · {label}", make_pipeline(), search))
    search = make_search(method, grid=TREE_GRID, dist=TREE_DIST,
                         space=tree_space, label=f"Дерево · {label}")
    tree_search_runs.append(evaluate(f"Дерево · {label}",
                                     make_pipeline(family="tree", scale="none"), search))

print("Логистическая регрессия, исходные признаки:")
display(score_table([base, *logistic_search_runs], ["ROC-AUC", "PR-AUC", "Брайер"]))
print("Дерево решений:")
display(score_table([tree_run, *tree_search_runs], ["ROC-AUC", "PR-AUC", "Брайер"]))
""")

md("""
### 7.1. Разрыв train/validation

Две таблицы показывают переобучение на цифрах. Первая — внешние раунды: ROC-AUC на обучающей части раунда против проверочной. Вторая — журнал внутреннего поиска: средняя CV-оценка лучшего кандидата на обучающих и проверочных внутренних разбиениях.
""")

code(r"""
print("Внешние раунды: обучающая часть против проверочной:")
display(gap_table([base, *logistic_search_runs, tree_run, *tree_search_runs]).round(4))
print("Журнал внутреннего поиска (среднее по фолдам):")
search_summary = (pd.DataFrame(search_log)
                  .groupby("Поиск")[["CV train ROC-AUC", "CV val ROC-AUC"]].mean())
search_summary["Разрыв"] = search_summary["CV train ROC-AUC"] - search_summary["CV val ROC-AUC"]
display(search_summary.round(4))
chosen = pd.DataFrame({item["name"]: [str({key.removeprefix("model__"): round(float(val), 4)
                                         for key, val in params.items()}) for params in item["params"]]
                       for item in logistic_search_runs},
                      index=pd.Index(range(1, 6), name="Внешний раунд"))
print("Выбранные значения C по раундам (логистическая регрессия):")
display(chosen)
""")

md("""
> Черновик ИИ — проверить и переписать. Числа сверьте с таблицами после прогона.

Как читать результаты:

- **Неограниченное дерево** — наглядный пример переобучения: ROC-AUC на обучающей части близок к 1,0, тогда как на проверочной заметно ниже. После ограничения глубины и размера листа разрыв сжимается, а внешнее качество растёт.
- **Расширение диапазона `C`** снимает проблему границы: если во всех раундах выбранные `C` теперь лежат внутри диапазона 10⁻³–10⁴, значит прежняя граница 100 действительно обрезала поиск, но заметного прироста качества это не даёт — кривая качества по `C` плоская в широком диапазоне.
- **Методы поиска** при сопоставимом бюджете дают близкое качество для логистической регрессии: пространство из одного параметра перебирается сеткой почти исчерпывающе. Для дерева с двумя параметрами различия методов тоже невелики, но Halving-методы достигают его дешевле за счёт отсева слабых кандидатов на подвыборках.
- **Журнал поиска** показывает, что разрыв train/validation внутри подбора невелик у регрессии и заметен у дерева — то есть поиск гиперпараметров дерева ближе к границе переобучения, и контролировать его важнее.
""")

# ---------------------------------------------------------------------------
md("""
## 8. Финальная настройка выбранного набора признаков

На промежуточной защите победившая модель с `log1p(tenure)` участвовала в итоговом сравнении с дефолтным `C = 1`. Здесь лучший набор признаков из раздела 4 обязательно проходит настройку: подбираем `C` расширенной сеткой и Optuna (40 проб) на том же пайплайне с теми же признаками. Именно настроенные версии идут в итоговую таблицу раздела 9.
""")

code(r"""
best_feature_run = max(feature_runs, key=lambda item: item["scores"]["ROC-AUC"].mean())
winner_features = feature_sets[best_feature_run["name"]]
print(f"Лучший набор признаков из раздела 4: «{best_feature_run['name']}», теги {winner_features or '(исходные)'}")

tuned_winner = []
for method, label in [("grid", "GridSearchCV"), ("optuna", "Optuna · 40 проб")]:
    search = make_search(method, grid=LOGISTIC_GRID, space=logistic_space,
                         label=f"Финальный набор · {label}")
    tuned_winner.append(evaluate(f"Финальный набор + {label}",
                                 make_pipeline(features=winner_features), search))
display(score_table([best_feature_run, *tuned_winner], ["ROC-AUC", "PR-AUC", "Брайер", "F1 J"]))
display(pd.DataFrame({item["name"]: [str({key.removeprefix("model__"): round(float(val), 4)
                                        for key, val in params.items()}) for params in item["params"]]
                      for item in tuned_winner}, index=pd.Index(range(1, 6), name="Внешний раунд")))
""")

md("""
> Черновик ИИ — проверить и переписать. Вывод о величине прироста сверьте с таблицей после прогона.

Настройка `C` для финального набора признаков закрывает замечание о дефолтном значении. Если прирост относительно ненастроенного варианта мал, это тоже содержательный результат: он означает, что выбранная конфигурация устойчива к силе регуляризации в широком диапазоне, и выбор модели определяется признаками, а не удачным `C`.
""")

# ---------------------------------------------------------------------------
md("""
## 9. Итоговое сравнение на вложенной CV

Тестовая выборка была открыта на промежуточной защите, поэтому весь отбор конфигурации проводится **строго на вложенной кросс-валидации разработки**: в итоговую таблицу не попадает ни одно число, посчитанное на тесте. Сортируем по среднему внешнему ROC-AUC; при равенстве предпочитаем меньший Брайер и более простую конфигурацию. В таблицу включены все содержательные кандидаты из разделов 4–8.

После выбора конфигурация и параметры фиксируются. Модель переобучается на всей выборке разработки, а порог выбирается в разделе 10 по внешним прогнозам разработки.
""")

code(r"""
all_runs = [base, *feature_runs, l1_run, en_run, poly_run,
            *logistic_search_runs, tree_run, *tree_search_runs, *tuned_winner]
ranked = sorted(all_runs, key=lambda item: (-item["scores"]["ROC-AUC"].mean(),
                                            item["scores"]["Брайер"].mean()))
winner = ranked[0]
display(score_table(ranked[:8], ["ROC-AUC", "PR-AUC", "Брайер", "F1 J"]))

final_model = clone(winner["pipeline"])
final_params = {}
if winner["search"] is not None:
    final_params = winner["search"](final_model, X_train, y_train, fold=99)
    final_model.set_params(**final_params)
final_model.fit(X_train, y_train)
print(f"Выбрана конфигурация «{winner['name']}».")
print("Параметры:", {k.removeprefix("model__"): v for k, v in final_params.items()} or "фиксированная конфигурация")
""")

md("""
> Черновик ИИ — проверить и переписать. Название конфигурации и её метрики сверьте с таблицей после прогона.

По принятому правилу побеждает конфигурация с наибольшим средним внешним ROC-AUC. Обратите внимание на близость верхних строк: различия в тысячные доли ROC-AUC меньше стандартного отклонения между раундами, поэтому выбор между соседними кандидатами условен, и для оператора важнее устойчивость выводов, чем третий знак метрики.
""")

# ---------------------------------------------------------------------------
md("""
## 10. Рабочий порог: от индекса Юдена к бизнес-сценарию

На промежуточной защите порог 0,2335 по индексу Юдена помечал **44,7% всей базы** с Precision 49%: больше половины срабатываний — ложные тревоги. Индекс Юдена — статистический критерий без учёта того, сколько клиентов оператор способен обзвонить и сколько стоит ложный контакт. Здесь рабочий порог выбирается осознанно, из пяти стратегий:

- **Порог 0,50** — наивная точка отсчёта.
- **Индекс Юдена** — прежний механический выбор, для сравнения.
- **Максимум F1** — компромисс между Precision и Recall без внешних параметров.
- **Квота топ-20% базы** — если у оператора есть фиксированный бюджет контактов на месяц.
- **Квота топ-10% базы** — жёсткий бюджет: звоним только самым рискованным.

Все пороги вычисляются по внешним прогнозам разработки (out-of-fold), тест здесь не участвует. На графике слева — кривая Precision–Recall с отмеченными рабочими точками; справа — как зависят F1 и доля охваченной базы от порога.
""")

code(r"""
winner_risk = winner["risk"]
strategies = {
    "Порог 0,50": 0.50,
    "Индекс Юдена": youden_threshold(y_train, winner_risk),
    "Максимум F1": f1_threshold(y_train, winner_risk),
    "Топ-20% базы": float(winner_risk.quantile(0.80)),
    "Топ-10% базы": float(winner_risk.quantile(0.90)),
}

def strategy_rows(truth, risk, thresholds):
    rows = {}
    for label, cut in thresholds.items():
        alerts = risk >= cut
        rows[label] = {
            "Порог": cut, "Охват базы": alerts.mean(),
            "TP": int((alerts & truth.eq(1)).sum()), "FP": int((alerts & truth.eq(0)).sum()),
            "Precision": precision_score(truth, alerts, zero_division=0),
            "Recall": recall_score(truth, alerts), "F1": f1_score(truth, alerts),
        }
    return pd.DataFrame(rows).T

strategy_table = strategy_rows(y_train, winner_risk, strategies)
display(strategy_table.assign(**{c: strategy_table[c].map("{:.3f}".format)
                                 for c in ["Порог", "Охват базы", "Precision", "Recall", "F1"]}))

precision, recall, cuts = precision_recall_curve(y_train, winner_risk)
f1_curve = np.divide(2 * precision[:-1] * recall[:-1], precision[:-1] + recall[:-1],
                     out=np.zeros(len(cuts)), where=(precision[:-1] + recall[:-1]) > 0)
coverage = np.array([(winner_risk >= cut).mean() for cut in cuts])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
axes[0].plot(recall[:-1], precision[:-1], color=BLUE)
axes[0].axhline(y_train.mean(), ls=":", color="grey", label="Случайный порядок")
for label, cut in strategies.items():
    point = strategy_table.loc[label]
    axes[0].scatter(point["Recall"], point["Precision"], color=ORANGE, zorder=3)
    axes[0].annotate(label, (point["Recall"], point["Precision"]),
                     textcoords="offset points", xytext=(6, 6), fontsize=8)
axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision–Recall · прогнозы разработки")
axes[0].legend()
axes[1].plot(cuts, f1_curve, color=BLUE, label="F1")
axes[1].plot(cuts, coverage, color=ORANGE, ls="--", label="Доля охваченной базы")
axes[1].set(xlabel="Порог", ylabel="Значение", ylim=(0, 1.02), title="F1 и охват базы по порогу")
axes[1].legend()
plt.show()
""")

md("""
> Черновик ИИ — проверить и переписать. Числа сверьте с таблицей стратегий после прогона.

Как читать компромисс. Индекс Юдена максимизирует разность полноты и доли ложных тревог, но ничего не говорит о размере списка обзвона — отсюда охват почти половины базы. Максимум F1 сдвигает точку к балансу Precision и Recall: список заметно короче, доля верных сигналов выше. Квоты топ-20% и топ-10% отвечают прямо на вопрос «кого звонить при заданном бюджете»: меньшая квота даёт выше Precision и ниже Recall, и её стоит выбирать, когда стоимость контакта существенна.

**Рабочая точка для итоговой проверки — максимум F1.** Она не требует от оператора заранее назначать бюджет и при этом не помечает почти половину базы. Квотные сценарии остаются в таблице как готовые ответы на случай фиксированного бюджета контактов; на тесте все стратегии показаны рядом в разделе 11.
""")

# ---------------------------------------------------------------------------
md("""
## 11. Проверка на отложенной выборке

Тестовая выборка уже открывалась на промежуточной защите, поэтому эта проверка — не независимое подтверждение, а отчёт о финальной конфигурации: все решения (признаки, гиперпараметры, порог) приняты выше без использования теста. По одним и тем же прогнозам считаем основные метрики, матрицу ошибок при рабочем пороге и калибровку.
""")

code(r"""
WORKING_STRATEGY = "Максимум F1"
final_cut = strategies[WORKING_STRATEGY]

test_risk = pd.Series(final_model.predict_proba(X_test)[:, 1], index=X_test.index, name="risk")
test_alert = test_risk.ge(final_cut).astype(int)
assert test_risk.index.equals(y_test.index) and test_risk.between(0, 1).all()

test_scores = pd.Series({
    "ROC-AUC": roc_auc_score(y_test, test_risk),
    "PR-AUC": average_precision_score(y_test, test_risk),
    "Брайер": brier_score_loss(y_test, test_risk),
    "Precision": precision_score(y_test, test_alert, zero_division=0),
    "Recall": recall_score(y_test, test_alert),
    "F1": f1_score(y_test, test_alert),
})
dev_scores = winner["scores"]
comparison = pd.DataFrame({
    "Валидация · среднее": [dev_scores["ROC-AUC"].mean(), dev_scores["PR-AUC"].mean(),
                            dev_scores["Брайер"].mean(), np.nan, np.nan, np.nan],
    "Итоговый тест": test_scores,
}, index=test_scores.index)
display(comparison.round(4))

from sklearn.metrics import confusion_matrix
matrix = confusion_matrix(y_test, test_alert, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
labels = np.array([[f"Верно остался\n{tn}", f"Ложная тревога\n{fp}"],
                   [f"Пропущен уход\n{fn}", f"Обнаружен уход\n{tp}"]])
fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
sns.heatmap(matrix, annot=labels, fmt="", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Без предупреждения", "Предупреждение"], yticklabels=["Остался", "Ушёл"])
ax.set(xlabel="Решение модели", ylabel="Фактический результат",
       title=f"Тест · рабочий порог ({WORKING_STRATEGY}, {final_cut:.3f})")
plt.show()

print("Все стратегии порога на тесте (для сравнения, выбор сделан на разработке):")
display(strategy_rows(y_test, test_risk, strategies).round(3))

def calibration_plot(truth, risk, title):
    pairs = pd.DataFrame({"risk": np.asarray(risk), "churn": np.asarray(truth)})
    bins = pd.qcut(pairs["risk"], 8, duplicates="drop")
    groups = pairs.groupby(bins, observed=True).agg(
        forecast=("risk", "mean"), observed=("churn", "mean"), clients=("churn", "size"),
    )
    fig, ax = plt.subplots(figsize=(5.8, 4), layout="constrained")
    ax.plot([0, 1], [0, 1], ls=":", color="grey", label="Точное совпадение")
    ax.plot(groups["forecast"], groups["observed"], "o-", label="Группы по риску")
    ax.set(xlabel="Средняя оценка вероятности", ylabel="Фактическая доля уходов",
           xlim=(0, 1), ylim=(0, 1), title=title)
    ax.legend()
    plt.show()

calibration_plot(y_test, test_risk, "Калибровка финальной модели · тест")
""")

md("""
> Черновик ИИ — проверить и переписать. Числа сверьте с таблицами после прогона.

Сравнение валидации и теста показывает, насколько оценка качества переносится на новых клиентов из той же выгрузки. Рабочий порог, выбранный по F1 на разработке, на тесте должен дать охват базы заметно ниже 44,7% промежуточной версии при более высокой Precision — это и есть содержательное отличие от механического порога Юдена. Калибровка остаётся близкой к диагонали: веса классов и семплирование, ухудшавшие её в промежуточной версии, в финальную конфигурацию не входят.
""")

# ---------------------------------------------------------------------------
md("""
## 12. Факторы риска

Перемешиваем значения одного исходного столбца между тестовыми клиентами и измеряем падение ROC-AUC финальной модели (восемь повторов). Проверка интерпретирует уже зафиксированную модель и ни на что не влияет. Перед перемешиванием применяем правило заполнения `TotalCharges`, чтобы пропуск не переехал к клиенту с ненулевым стажем. Для пяти важнейших признаков рядом показываем группы разработки с наибольшей и наименьшей наблюдаемой долей ухода — падение ROC-AUC само по себе направление связи не задаёт.
""")

code(r"""
from sklearn.inspection import permutation_importance

X_for_importance = prepare_features(X_test)
permuted = permutation_importance(final_model, X_for_importance, y_test, scoring="roc_auc",
                                  n_repeats=8, random_state=SEED)
importance = pd.Series(permuted.importances_mean, index=X_for_importance.columns).sort_values(ascending=False)
factors = []
for column in importance.head(5).index:
    values = X_train[column]
    if column in CONTINUOUS:
        bins = pd.qcut(values, 4, duplicates="drop")
        limits = values.groupby(bins, observed=True).agg(["min", "max"])
        labels_ = {interval: f"{row['min']:g}–{row['max']:g}" for interval, row in limits.iterrows()}
        values = bins.cat.rename_categories(labels_)
    rates = y_train.groupby(values, observed=True).agg(["mean", "size"]).sort_values("mean")
    low, high = rates.iloc[0], rates.iloc[-1]
    factors.append({"Признак": column, "Падение ROC-AUC": importance[column],
                    "Группа с большей долей ухода": str(rates.index[-1]),
                    "Доля ухода ↑": high["mean"], "Клиентов ↑": int(high["size"]),
                    "Группа с меньшей долей ухода": str(rates.index[0]),
                    "Доля ухода ↓": low["mean"], "Клиентов ↓": int(low["size"])})
factor_table = pd.DataFrame(factors).set_index("Признак")
report = factor_table.copy()
for col in ["Доля ухода ↑", "Доля ухода ↓"]:
    report[col] = report[col].map("{:.1%}".format)
report["Падение ROC-AUC"] = report["Падение ROC-AUC"].map("{:.4f}".format)
display(report)
""")

md("""
> Черновик ИИ — проверить и переписать. Состав лидирующих признаков сверьте с таблицей после прогона.

Лидируют признаки, связанные со стажем, договором и интернетом — как и в разведочном анализе. Стаж, накопленные начисления и условия договора взаимосвязаны, поэтому важность отдельного поля зависит от того, какая информация осталась в остальных. Эти связи описывают наблюдаемые закономерности выборки и не устанавливают причину ухода: например, высокий риск помесячных договоров не означает, что перевод клиента на годовой договор сам по себе снизит его риск.
""")

# ---------------------------------------------------------------------------
md("""
## 13. Ответ оператору и границы применения

> Черновик ИИ — проверить и переписать. Название конфигурации и метрики подставьте из разделов 9–11.

### Результат для оператора

**Модель.** Финальная конфигурация выбрана на вложенной кросс-валидации (раздел 9); её метрики на отложенной выборке приведены в разделе 11. Для списка обзвона рекомендуется рабочий порог по максимуму F1 (раздел 10): он обозначает заметно меньше половины базы, чем прежний порог Юдена, и даёт более высокую долю верных сигналов. Если у оператора фиксированный бюджет контактов, готовы квотные сценарии топ-20% и топ-10% базы с рассчитанными Precision и Recall.

**Факторы риска.** Повышенная доля ухода связана с коротким стажем, помесячным договором и оптоволоконным интернетом; количественные сравнения групп — в разделе 12.

### Границы применения

- Тестовая выборка открывалась на промежуточной защите, поэтому итоговые метрики — отчёт о конфигурации, а не независимое подтверждение. Весь отбор решений проведён на вложенной CV разработки.
- EDA изучал весь CSV, и его наблюдения подсказали гипотезы признаков — это учтено при интерпретации, но не устраняет оптимизма полностью.
- Это снимок данных, а не история клиентов: связь стажа с оттоком не является индивидуальной траекторией риска, а наблюдаемые ассоциации не устанавливают причинность.
- Проверка прогноза «вперёд» требует выгрузок с датами: какие данные известны на дату прогноза и кто ушёл после неё.
- Пользу конкретного удерживающего предложения покажет только контролируемый эксперимент: случайная часть клиентов с высоким риском получает предложение, остальные — обычный порядок работы.
""")

# ---------------------------------------------------------------------------
md("""
## Контроль выполнения

Финальные проверки целостности расчётов: состав выборок не изменился, внешние прогнозы покрывают всех клиентов разработки ровно один раз, все сравнения строились только на разработке.
""")

code(r"""
assert df.shape == raw.shape == (7043, 21)
assert int(df["Churn"].eq("Yes").sum()) == 1869
assert X_train.index.intersection(X_test.index).empty
assert winner["risk"].index.equals(y_train.index) and winner["risk"].notna().all()
assert test_risk.index.equals(y_test.index)
assert len(all_runs) >= 20
print("Проверки пройдены: 7043 клиента, разбиение без пересечений, все внешние прогнозы полны.")
""")

# ---------------------------------------------------------------------------
nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
})
nbformat.write(nb, "notebooks/defense_final_vadim_semenov.ipynb")
print(f"Записано ячеек: {len(cells)}")
