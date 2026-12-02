"""Local ML models (scikit-learn only): fair-price regressor, fake-discount classifier, IsolationForest.

train.py fits and saves them into models/; engine.py loads them here if present. The app works without them.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

MODELS_DIR = C.BASE_DIR / "models"

FAIR_FEATURES = ["log_cost", "category_code", "own_past_markup", "biz_markup", "log_market_vs_cost",
                 "days_since_cost_change"]

EP_FEATURES = [
    "old_vs_min30",          # shown old price / lowest price of the previous 30 days
    "sale_vs_min30",         # sale price / lowest price of the previous 30 days
    "coverage_days",         # days with sales in the 30-day window
    "old_margin_ratio",      # old-price margin over cost / normal margin
    "sale_margin_ratio",
    "old_vs_fair",           # old price / predicted fair price
    "old_vs_market",         # old price / other retailers' median price
    "pump_ratio",            # price just before the sale / own history
    "pump_excess",           # pump raise minus max(market raise, cost raise)
    "market_raise",          # other retailers' price move over the same windows
    "cost_raise",
    "days",                  # promotion duration
    "label_gap",             # stated % minus real % (vs shown old price)
    "old_charged_share90",   # share of the last 90 sale days at the old price
    "real_pct_vs_old",
    "is_agri",
]


def encode_category(s: pd.Series, cats: list[str]) -> pd.Series:
    return s.map({c: i for i, c in enumerate(cats)}).astype(float)


def load_models(path: Path = MODELS_DIR) -> dict | None:
    meta_path = path / "meta.json"
    if not meta_path.exists():
        return None
    import joblib
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    out = dict(meta)
    for key in ("fair", "clf", "iso"):
        f = path / f"{key}.joblib"
        if f.exists():
            out[key] = joblib.load(f)
    return out


def fair_X(feats: pd.DataFrame, cats: list[str]) -> pd.DataFrame:
    X = feats.reindex(columns=FAIR_FEATURES).copy()
    X["category_code"] = encode_category(feats["category"], cats)
    return X.astype(float)


def predict_fair_markup(models: dict, feats: pd.DataFrame) -> np.ndarray:
    """Predicted normal markup (price without VAT / cost)."""
    return np.exp(models["fair"].predict(fair_X(feats, models["categories"])))


def ep_X(df: pd.DataFrame) -> pd.DataFrame:
    return df.reindex(columns=EP_FEATURES).astype(float)


def predict_proba(models: dict, df: pd.DataFrame) -> np.ndarray:
    return models["clf"].predict_proba(ep_X(df))[:, 1]


def anomaly(models: dict, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = ep_X(df).fillna(pd.Series(models["iso_fill"])).fillna(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s = -models["iso"].score_samples(X)
    return s, s >= models["iso_threshold"]


def is_soft(flag: dict, soft_max_excess: float | None = None) -> bool:
    """Soft = could be produced by ordinary price noise. old_above_min30 is soft only for a small excess."""
    if flag["kind"] not in C.SOFT_FLAGS:
        return False
    if flag["kind"] == "old_above_min30":
        sme = C.SOFT_MAX_EXCESS if soft_max_excess is None else soft_max_excess
        return flag["numbers"].get("excess_pct", 0.0) <= sme * 100
    return True


def combine(rule_score: float, p: float | None, anomalous: bool, flags: list | None = None,
            clear_p: float | None = None, soft_max_excess: float | None = None) -> int:
    """Final risk = max(rule part, 100*p if p >= MODEL_MIN_P) + anomaly bonus, capped at 100.

    Rule part = rule score, except when every fired flag is SOFT (see is_soft) and the model is clearly
    negative (p < clear_p): then they count only MODEL_DAMP of their points. Hard flags (old price never
    charged, impossible markup, pump, endless sale, label gap, old price far above the 30-day minimum)
    are never damped, so the model cannot hide them.
    """
    has_p = p is not None and not np.isnan(p)
    flags = flags or []
    clear_p = C.MODEL_CLEAR_P if clear_p is None else clear_p
    rule_part = float(rule_score)
    if has_p and flags and p < clear_p and all(is_soft(f, soft_max_excess) for f in flags):
        rule_part *= C.MODEL_DAMP
    model_pts = 100 * p if has_p and p >= C.MODEL_MIN_P else 0.0
    bonus = C.ANOMALY_BONUS if anomalous else 0.0
    return int(round(min(100.0, max(rule_part, model_pts) + bonus)))


def combine_max(rule_score: float, p: float | None, anomalous: bool) -> int:
    """The simple variant: max(rule score, 100*p if p >= MODEL_MIN_P) + bonus (kept for comparison)."""
    model_pts = 100 * p if p is not None and not np.isnan(p) and p >= C.MODEL_MIN_P else 0.0
    return int(round(min(100.0, max(float(rule_score), model_pts) + (C.ANOMALY_BONUS if anomalous else 0.0))))


def confidence(p: float | None) -> str | None:
    if p is None or np.isnan(p):
        return None
    for threshold, name in C.CONFIDENCE_LEVELS:
        if p >= threshold:
            return name
    return C.CONFIDENCE_LEVELS[-1][1]
