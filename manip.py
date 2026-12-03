"""Price-manipulation model (v2): LightGBM on one row per promotion, with SHAP reasons.

The legal check stays deterministic (engine.py, legal_status). This model estimates how likely a promotion is
PRICE MANIPULATION (pump before the sale, raise held 31-60 days, old price never/long ago charged, old price
not the lowest, endless sale) from the receipt + e-invoice history, also when the history has gaps. It never
decides guilt: its probability and reasons go to the inspector.

  features(res, data)        -> one row per promotion (res = engine.analyze(..., models=None))
  load() / predict(model, X) -> probability + top SHAP reasons per promotion
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from engine import DAY, build_chain

MODEL_DIR = C.BASE_DIR / "models" / "v2"
MANIP_SCENARIOS = {"pump_then_discount", "raise_31_60_loophole", "inflated_old_price", "stale_old_price",
                   "old_not_lowest", "endless_sale", "organizers_example", "inflated_subtle", "pump_short",
                   "pump_long", "pump_subtle"}

# features already computed by engine.analyze (columns f_<name>)
ENGINE_FEATURES = ["old_vs_min30", "sale_vs_min30", "coverage_days", "days", "real_pct_vs_old", "label_gap",
                   "old_charged_share90", "old_margin_ratio", "sale_margin_ratio", "old_vs_market", "pump_ratio",
                   "pump_excess", "market_raise", "cost_raise", "is_agri"]
NEW_FEATURES = ["old_charged_days90", "old_units90", "old_vs_max90", "old_vs_base150", "sale_vs_base150",
                "cost_ratio150", "base_excess150", "rise_31_60", "margin_jump", "sale_vs_market",
                "history_days150", "promos_per_year_shop", "promos_pair", "days_since_prev_promo_pair"]
FEATURES = ENGINE_FEATURES + NEW_FEATURES
FEATURE_TEXT = {  # short English names for SHAP reasons (the UI translates via i18n in step 5)
    "old_vs_min30": "old price vs 30-day lowest", "sale_vs_min30": "sale price vs 30-day lowest",
    "coverage_days": "days with receipts in the 30 days", "days": "promotion length",
    "real_pct_vs_old": "discount vs old price", "label_gap": "stated vs real %",
    "old_charged_share90": "share of 90 days at the old price", "old_margin_ratio": "old price margin vs normal",
    "sale_margin_ratio": "sale price margin vs normal", "old_vs_market": "old price vs other shops",
    "pump_ratio": "price rise in the 14 days before", "pump_excess": "rise not explained by cost/market",
    "market_raise": "market price change", "cost_raise": "purchase cost change", "is_agri": "agricultural product",
    "old_charged_days90": "days the old price was charged (90 d)", "old_units90": "units sold at the old price (90 d)",
    "old_vs_max90": "old price vs highest price (90 d)", "old_vs_base150": "old price vs price 61-150 days before",
    "sale_vs_base150": "sale price vs price 61-150 days before", "cost_ratio150": "purchase cost vs 61-150 days before",
    "base_excess150": "price rise above cost rise (61-150 d)", "rise_31_60": "price rise 31-60 days before",
    "margin_jump": "margin jump before the promotion", "sale_vs_market": "sale price vs other shops",
    "history_days150": "days with receipts (150 d)", "promos_per_year_shop": "shop's promotions per year",
    "promos_pair": "promotions on this product", "days_since_prev_promo_pair": "days since previous promotion",
}


def _med(s: pd.Series) -> float:
    return float(s.median()) if len(s) else np.nan


def features(res: pd.DataFrame, data: dict, chain: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per promotion in res (same index): engine features + history features below."""
    chain = build_chain(data["receipts"], data["einvoices"], data["products"]) if chain is None else chain
    pos = chain.groupby(["retailer_stir", "mxik"]).indices
    mkt = chain[~chain.is_promo].groupby(["mxik", "date"]).price_paid.median()
    span = (chain.date.max() - chain.date.min()).days + 1
    per_shop = res.groupby("retailer_stir").size() * 365 / max(span, 1)
    starts = pd.to_datetime(res.start)
    rows = []
    for i, x in res.iterrows():
        g = chain.iloc[pos[x.retailer_stir, x.mxik]]
        s, old, paid = starts[i], float(x.old_price), float(x.sale_price)
        before = g[g.date < s]
        nb = before[~before.is_promo]
        w90 = before[before.date >= s - 90 * DAY]
        at_old = w90[(w90.price_paid - old).abs() <= old * C.TOLERANCE]
        base = nb[(nb.date >= s - 150 * DAY) & (nb.date < s - 60 * DAY)]
        mid = nb[(nb.date >= s - 60 * DAY) & (nb.date < s - 30 * DAY)]
        pre = nb[nb.date >= s - 30 * DAY]
        b_p, b_c = _med(base.price_paid), _med(base.cost)
        pre_c = _med(pre.cost) if len(pre) else _med(mid.cost)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            m_pre, m_base = _med(pre.markup), _med(base.markup)
            mk = mkt.get(x.mxik)
            mk_now = float(mk[(mk.index < s) & (mk.index >= s - 14 * DAY)].median()) if mk is not None else np.nan
        prev = res[(res.retailer_stir == x.retailer_stir) & (res.mxik == x.mxik) & (starts < s)]
        rows.append({
            "old_charged_days90": at_old.date.nunique(), "old_units90": float(at_old.quantity.sum()),
            "old_vs_max90": old / w90.price_paid.max() if len(w90) else np.nan,
            "old_vs_base150": old / b_p, "sale_vs_base150": paid / b_p, "cost_ratio150": pre_c / b_c,
            "base_excess150": old / b_p - pre_c / b_c, "rise_31_60": _med(mid.price_paid) / b_p - 1,
            "margin_jump": m_pre / m_base - 1, "sale_vs_market": paid / mk_now,
            "history_days150": before[before.date >= s - 150 * DAY].date.nunique(),
            "promos_per_year_shop": float(per_shop.get(x.retailer_stir, 0)), "promos_pair": len(prev) + 1,
            "days_since_prev_promo_pair": float((s - pd.to_datetime(prev.end).max()).days) if len(prev) else np.nan,
        })
    f = pd.DataFrame(rows, index=res.index)
    eng = res[[f"f_{k}" for k in ENGINE_FEATURES]].rename(columns=lambda c: c[2:])
    return pd.concat([eng, f], axis=1)[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan)


# ---------------------------------------------------------------- inference
def load(model_dir: Path = MODEL_DIR) -> dict | None:
    p = model_dir / "manip_lgbm.txt"
    if not p.exists():
        return None
    import lightgbm as lgb
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    return {"booster": lgb.Booster(model_file=str(p)), **meta}


def predict(model: dict, X: pd.DataFrame, top: int = 3) -> pd.DataFrame:
    """p (probability of price manipulation) + top SHAP reasons (feature, value, contribution in log-odds)."""
    b = model["booster"]
    X = X[model["features"]]
    p = b.predict(X)
    contrib = b.predict(X, pred_contrib=True)[:, :-1]          # exact TreeSHAP; last column = bias
    reasons = []
    for row, vals in zip(contrib, X.to_numpy()):
        order = np.argsort(-row)[:top]                           # features pushing towards "manipulation"
        reasons.append([{"feature": model["features"][j], "text": FEATURE_TEXT.get(model["features"][j], ""),
                         "value": None if np.isnan(vals[j]) else round(float(vals[j]), 3),
                         "shap": round(float(row[j]), 3)} for j in order if row[j] > 0])
    return pd.DataFrame({"manip_p": p.round(4), "manip_reasons": reasons}, index=X.index)
