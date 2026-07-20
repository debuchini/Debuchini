#!/usr/bin/env python3
"""
core.py — ML-логика Value Betting MVP.

v2.1 — исправлены баги из предыдущих версий:
  1. Кодировка CSV: читаем сырые байты (io.BytesIO), пробуем utf-8,
     откатываемся на cp1252 при UnicodeDecodeError. (Раньше `resp.text`
     заранее декодировал байты сам requests, из-за чего откат на другую
     кодировку внутри pandas никогда не срабатывал; в другой версии вместо
     этого использовался несуществующий kwarg `errors=` у read_csv, что
     всегда падало с TypeError.)
  2. Один HTTP-запрос на сезон, а не два (не гоняем сеть дважды в
     генераторном выражении `[... for s in seasons if not download(s).empty]`).
  3. Форма команды считается по ЕДИНОЙ хронологии домашних+гостевых матчей
     (long-format таблица `_build_team_long`), а не по прямому rename-свопу
     колонок. Прямой свои колонок вида
     `rename(columns={'GoalsScored': 'tmp', 'GoalsConceded': 'GoalsScored',
     'tmp': 'GoalsConceded'})`, повторённый три раза подряд с одним и тем же
     именем 'tmp' для разных групп статистики, на практике перекрёстно
     затирает данные между группами (Shots/ShotsOnTarget получают в итоге
     данные от Goals) — потому что rename применяется последовательно
     между вызовами, а не одновременно. Здесь колонки строятся напрямую
     (`for`/`against` из явных исходных столбцов), без переименований.
  4. Пропуски в статистике (углы, фолы, карточки часто отсутствуют в старых
     сезонах/младших лигах) не приводят к потере строк: сырые столбцы
     заполняются нулями до расчёта скользящих средних; `dropna` применяется
     только к самим признакам формы (первые матчи команды в выборке, где
     истории ещё нет).
  5. Явная проверка обязательных колонок в `clean_data` — понятная ошибка
     вместо KeyError где-то в середине построения признаков.
"""

import io
import warnings

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, log_loss

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# КОНФИГУРАЦИЯ ПО УМОЛЧАНИЮ
# ─────────────────────────────────────────────
DEFAULT_CONFIG = {
    "train_seasons": ["1819", "1920", "2021", "2122", "2223"],
    "test_season": "2324",
    "league_code": "E0",
    "value_threshold": 0.05,
    "min_matches_rolling": 5,
    "random_state": 42,
}

BASE_URL = "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv"

# stat_name -> (домашняя колонка, гостевая колонка) в сыром CSV
RAW_FEATURES = {
    "goals": ("FTHG", "FTAG"),
    "shots": ("HS", "AS"),
    "shots_on": ("HST", "AST"),
    "corners": ("HC", "AC"),
    "fouls": ("HF", "AF"),
    "yellows": ("HY", "AY"),
    "reds": ("HR", "AR"),
}

ODDS_COLS = ["B365H", "B365D", "B365A"]
RESULT_COL = "FTR"
REQUIRED_COLS = ["Date", "HomeTeam", "AwayTeam", RESULT_COL] + ODDS_COLS


# ─────────────────────────────────────────────
# ЗАГРУЗКА ДАННЫХ
# ─────────────────────────────────────────────
def download_season(season: str, league: str) -> pd.DataFrame:
    url = BASE_URL.format(season=season, league=league)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    raw = resp.content
    try:
        df = pd.read_csv(io.BytesIO(raw), encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(io.BytesIO(raw), encoding="cp1252")

    df["Season"] = season
    return df


def load_all_data(train_seasons: list, test_season: str, league_code: str,
                   log_fn=print) -> pd.DataFrame:
    all_seasons = train_seasons + [test_season]
    frames = []
    for s in all_seasons:
        log_fn(f"⬇  Скачиваю сезон {s}...")
        try:
            df = download_season(s, league_code)
        except Exception as e:
            log_fn(f"⚠  Пропуск сезона {s}: {e}")
            continue
        if not df.empty:
            frames.append(df)

    if not frames:
        raise RuntimeError("Не удалось скачать ни одного сезона!")

    data = pd.concat(frames, ignore_index=True)
    log_fn(f"✅ Загружено {len(data)} матчей из {len(frames)} сезонов.")
    return data


# ─────────────────────────────────────────────
# ПРЕПРОЦЕССИНГ
# ─────────────────────────────────────────────
def clean_data(df: pd.DataFrame, log_fn=print) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"В данных отсутствуют обязательные колонки: {missing}")

    before = len(df)
    df = df.dropna(subset=ODDS_COLS + [RESULT_COL]).copy()
    log_fn(f"🧹 Удалено {before - len(df)} строк с пропусками в коэффициентах/результате.")

    df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed")
    df = df.sort_values("Date").reset_index(drop=True)

    df["target"] = df[RESULT_COL].map({"H": 0, "D": 1, "A": 2})
    df = df.dropna(subset=["target"]).copy()
    df["target"] = df["target"].astype(int)
    return df


# ─────────────────────────────────────────────
# ПРИЗНАКИ (форма команды — единая хронология дом+гости)
# ─────────────────────────────────────────────
def _build_team_long(df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Одна строка на (команда, матч), с симметричными *_for/*_against
    колонками. Построение напрямую из исходных столбцов — без
    переименований, поэтому не может перепутать статистику между
    группами (голы/удары/угловые и т.д.)."""

    def side_frame(team_col: str, is_home: bool) -> pd.DataFrame:
        data = {"Date": df["Date"], "Team": df[team_col]}
        for stat_name, (home_col, away_col) in RAW_FEATURES.items():
            own_col, opp_col = (home_col, away_col) if is_home else (away_col, home_col)
            own = pd.to_numeric(df[own_col], errors="coerce") if own_col in df.columns else pd.Series(np.nan, index=df.index)
            opp = pd.to_numeric(df[opp_col], errors="coerce") if opp_col in df.columns else pd.Series(np.nan, index=df.index)
            data[f"{stat_name}_for"] = own.fillna(0)
            data[f"{stat_name}_against"] = opp.fillna(0)

        if is_home:
            data["points"] = np.select(
                [df[RESULT_COL] == "H", df[RESULT_COL] == "D"], [3, 1], default=0
            )
        else:
            data["points"] = np.select(
                [df[RESULT_COL] == "A", df[RESULT_COL] == "D"], [3, 1], default=0
            )
        return pd.DataFrame(data)

    long_df = pd.concat(
        [side_frame("HomeTeam", True), side_frame("AwayTeam", False)],
        ignore_index=True,
    )
    long_df = long_df.sort_values(["Team", "Date"]).reset_index(drop=True)

    roll_cols = [f"{s}_for" for s in RAW_FEATURES] + [f"{s}_against" for s in RAW_FEATURES] + ["points"]
    for col in roll_cols:
        long_df[f"{col}_avg"] = (
            long_df.groupby("Team")[col]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
    return long_df


def build_features(df: pd.DataFrame, min_matches: int = 5) -> pd.DataFrame:
    df = df.copy()
    long_df = _build_team_long(df, min_matches)

    avg_cols = [c for c in long_df.columns if c.endswith("_avg")]
    merge_cols = ["Date", "Team"] + avg_cols

    home_merge = long_df[merge_cols].rename(columns={c: f"home_{c}" for c in avg_cols})
    away_merge = long_df[merge_cols].rename(columns={c: f"away_{c}" for c in avg_cols})

    df = df.merge(home_merge, left_on=["Date", "HomeTeam"], right_on=["Date", "Team"], how="left")
    df = df.drop(columns=["Team"])
    df = df.merge(away_merge, left_on=["Date", "AwayTeam"], right_on=["Date", "Team"], how="left")
    df = df.drop(columns=["Team"])

    for stat_name in RAW_FEATURES:
        h_for = f"home_{stat_name}_for_avg"
        a_for = f"away_{stat_name}_for_avg"
        if h_for in df.columns and a_for in df.columns:
            df[f"diff_{stat_name}"] = df[h_for] - df[a_for]

    df["diff_points"] = df["home_points_avg"] - df["away_points_avg"]

    for col, label in zip(ODDS_COLS, ["H", "D", "A"]):
        df[f"impl_prob_{label}"] = 1.0 / df[col]

    impl_sum = df["impl_prob_H"] + df["impl_prob_D"] + df["impl_prob_A"]
    for label in ["H", "D", "A"]:
        df[f"fair_prob_{label}"] = df[f"impl_prob_{label}"] / impl_sum

    # Отбрасываем только строки без истории формы (первые матчи команды в выборке)
    df = df.dropna(subset=["home_points_avg", "away_points_avg"]).reset_index(drop=True)
    return df


def get_feature_cols(df: pd.DataFrame) -> list:
    cols = []
    for stat_name in RAW_FEATURES:
        for prefix in ["home", "away"]:
            for suffix in ["for_avg", "against_avg"]:
                c = f"{prefix}_{stat_name}_{suffix}"
                if c in df.columns:
                    cols.append(c)
        c = f"diff_{stat_name}"
        if c in df.columns:
            cols.append(c)

    for prefix in ["home", "away"]:
        c = f"{prefix}_points_avg"
        if c in df.columns:
            cols.append(c)
    if "diff_points" in df.columns:
        cols.append("diff_points")

    for label in ["H", "D", "A"]:
        cols.append(f"impl_prob_{label}")
        cols.append(f"fair_prob_{label}")
    return cols


# ─────────────────────────────────────────────
# ОБУЧЕНИЕ
# ─────────────────────────────────────────────
def train_model(df_train: pd.DataFrame, random_state: int = 42, log_fn=print):
    feat_cols = get_feature_cols(df_train)
    X = df_train[feat_cols].values
    y = df_train["target"].values

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=random_state,
        verbosity=0,
        n_jobs=-1,
    )
    log_fn(f"🤖 Обучение модели на {len(X)} матчах...")
    model.fit(X, y)
    log_fn(f"✅ Модель обучена. Признаков: {len(feat_cols)}")
    return model, feat_cols


# ─────────────────────────────────────────────
# БЭКТЕСТ
# ─────────────────────────────────────────────
def backtest(model, df_test: pd.DataFrame, feat_cols: list,
             value_threshold: float = 0.05, log_fn=print) -> dict:
    X_test = df_test[feat_cols].values
    y_test = df_test["target"].values
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    ll = log_loss(y_test, y_proba)

    report = classification_report(
        y_test, y_pred,
        target_names=["Home", "Draw", "Away"],
        zero_division=0,
        output_dict=True,
    )

    label_map = {0: "H", 1: "D", 2: "A"}
    odds_map = {0: "B365H", 1: "B365D", 2: "B365A"}
    total_bets = 0
    total_stake = 0.0
    total_return = 0.0
    bets_list = []

    for i in range(len(y_test)):
        for cls_idx in range(3):
            model_prob = float(y_proba[i, cls_idx])
            fair_prob = float(df_test.iloc[i][f"fair_prob_{label_map[cls_idx]}"])
            edge = model_prob - fair_prob
            if edge > value_threshold:
                total_bets += 1
                stake = 1.0
                total_stake += stake
                odds = float(df_test.iloc[i][odds_map[cls_idx]])
                won = int(y_test[i]) == cls_idx
                if won:
                    total_return += stake * odds
                bets_list.append({
                    "date": df_test.iloc[i]["Date"].strftime("%Y-%m-%d"),
                    "home": df_test.iloc[i]["HomeTeam"],
                    "away": df_test.iloc[i]["AwayTeam"],
                    "outcome": ["Home", "Draw", "Away"][cls_idx],
                    "model_prob": round(model_prob, 4),
                    "fair_prob": round(fair_prob, 4),
                    "edge": round(edge, 4),
                    "odds": round(odds, 2),
                    "won": won,
                })

    roi = (total_return - total_stake) / total_stake * 100 if total_stake > 0 else 0
    profit = total_return - total_stake

    log_fn(f"💰 Value Bets: {total_bets}, ROI: {roi:+.1f}%")

    return {
        "n_matches": len(y_test),
        "accuracy": round(acc, 4),
        "log_loss": round(ll, 4),
        "classification_report": report,
        "total_bets": total_bets,
        "total_stake": round(total_stake, 2),
        "total_return": round(total_return, 2),
        "profit": round(profit, 2),
        "roi": round(roi, 2),
        "bets": bets_list,
    }


# ─────────────────────────────────────────────
# ПОИСК VALUE BETS (на самых свежих матчах в выборке)
# ─────────────────────────────────────────────
def find_value_bets(model, df: pd.DataFrame, feat_cols: list,
                     value_threshold: float = 0.05, n_last: int = 15) -> list:
    recent = df.tail(n_last).copy()
    X = recent[feat_cols].values
    proba = model.predict_proba(X)

    label_map = {0: "Home", 1: "Draw", 2: "Away"}
    odds_map = {0: "B365H", 1: "B365D", 2: "B365A"}
    fair_map = {0: "fair_prob_H", 1: "fair_prob_D", 2: "fair_prob_A"}

    bets = []
    for i in range(len(recent)):
        row = recent.iloc[i]
        for cls_idx in range(3):
            model_prob = float(proba[i, cls_idx])
            fair_prob = float(row[fair_map[cls_idx]])
            edge = model_prob - fair_prob
            if edge > value_threshold:
                bets.append({
                    "date": row["Date"].strftime("%Y-%m-%d"),
                    "home": row["HomeTeam"],
                    "away": row["AwayTeam"],
                    "outcome": label_map[cls_idx],
                    "model_prob": round(model_prob, 4),
                    "fair_prob": round(fair_prob, 4),
                    "edge": round(edge, 4),
                    "odds": round(float(row[odds_map[cls_idx]]), 2),
                })
    return sorted(bets, key=lambda x: x["edge"], reverse=True)


# ─────────────────────────────────────────────
# ГЛАВНАЯ ФУНКЦИЯ (ОРКЕСТРАТОР)
# ─────────────────────────────────────────────
def run_pipeline(config: dict = None, log_fn=print) -> dict:
    """Запускает весь пайплайн. Возвращает dict с результатами.
    config — опциональные параметры (переопределяют DEFAULT_CONFIG)."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    np.random.seed(cfg["random_state"])

    log_fn("=" * 55)
    log_fn(f"  ⚽  VALUE BETTING — Лига: {cfg['league_code']}")
    log_fn("=" * 55)

    raw = load_all_data(
        cfg["train_seasons"], cfg["test_season"], cfg["league_code"], log_fn
    )

    log_fn("🧹 Очистка данных...")
    df = clean_data(raw, log_fn)

    log_fn("📐 Генерация признаков...")
    df = build_features(df, cfg["min_matches_rolling"])

    df_train = df[df["Season"].isin(cfg["train_seasons"])].copy()
    df_test = df[df["Season"] == cfg["test_season"]].copy()
    log_fn(f"📅 Train: {len(df_train)} | Test: {len(df_test)}")

    if df_train.empty or df_test.empty:
        raise RuntimeError("Недостаточно данных для train/test.")

    model, feat_cols = train_model(df_train, cfg["random_state"], log_fn)

    log_fn("📊 Бэктест...")
    bt_results = backtest(model, df_test, feat_cols, cfg["value_threshold"], log_fn)

    log_fn("🔎 Поиск value bets...")
    value_bets = find_value_bets(model, df, feat_cols, cfg["value_threshold"])

    return {
        "config": cfg,
        "n_train": len(df_train),
        "n_test": len(df_test),
        "n_features": len(feat_cols),
        "backtest": bt_results,
        "value_bets": value_bets,
    }
