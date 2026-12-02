"""Detection engine: rules + (optional) local models.

1. Chain: every retail receipt row gets the retailer's latest purchase cost (e-invoice, net of VAT) on or
   before that date, and its markup = price_paid without VAT / cost.
   Normal markup = median markup on non-promo days, per business and per category.
2. Promo episodes: runs of receipt days with old_price_shown > price_paid.
3. Rule flags per episode (each: kind, numbers, evidence) -> rule score 0-100.
4. If models/ exists (train.py): fair price + above_fair_price flag, model probability p, IsolationForest
   "unusual" score; final score = max(rule score, 100*p if p >= MODEL_MIN_P) + small anomaly bonus.
   The explanation always comes from the rules; the model adds "model confidence p".

Thresholds come from config.py. Results are "signs of a violation", never proof.
Run:  python engine.py [data_dir]
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import ml

DAY = pd.Timedelta(days=1)


# ---------------------------------------------------------------- loading
def load(data_dir: Path | str | None = None) -> dict[str, pd.DataFrame]:
    d = Path(data_dir) if data_dir else C.DATA_DIR
    ids = {"retailer_stir": str, "seller_stir": str, "buyer_stir": str, "mxik": str, "stir": str}
    return {
        "receipts": pd.read_csv(d / C.RECEIPTS_CSV.name, dtype=ids, parse_dates=["date"]),
        "einvoices": pd.read_csv(d / C.EINVOICES_CSV.name, dtype=ids, parse_dates=["date"]),
        "products": pd.read_csv(d / C.PRODUCTS_CSV.name, dtype=ids),
        "businesses": pd.read_csv(d / C.BUSINESSES_CSV.name, dtype=ids),
    }


# ---------------------------------------------------------------- chain
def build_chain(receipts: pd.DataFrame, einv: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    purchases = (einv.rename(columns={"buyer_stir": "retailer_stir", "date": "inv_date", "unit_price": "cost"})
                 [["inv_date", "retailer_stir", "mxik", "cost", "invoice_id"]]
                 .sort_values(["retailer_stir", "mxik", "inv_date"]))
    prev = purchases.groupby(["retailer_stir", "mxik"]).cost.shift()
    changes = purchases[prev.isna() | ((purchases.cost / prev - 1).abs() > C.TOLERANCE)]
    changes = changes[["inv_date", "retailer_stir", "mxik"]].rename(columns={"inv_date": "cost_change_date"})
    r = receipts.sort_values("date")
    chain = pd.merge_asof(r, purchases.sort_values("inv_date"), left_on="date", right_on="inv_date",
                          by=["retailer_stir", "mxik"], direction="backward")
    chain = pd.merge_asof(chain.sort_values("date"), changes.sort_values("cost_change_date"), left_on="date",
                          right_on="cost_change_date", by=["retailer_stir", "mxik"], direction="backward")
    chain["days_since_cost_change"] = (chain.date - chain.cost_change_date).dt.days
    chain["category"] = chain.mxik.map(dict(zip(products.mxik, products.category)))
    chain["is_promo"] = chain.old_price_shown.notna() & (chain.old_price_shown > chain.price_paid)
    chain["markup"] = chain.price_paid / (1 + C.VAT_RATE) / chain.cost
    return chain.sort_values(["retailer_stir", "mxik", "date"]).reset_index(drop=True)


def normal_markups(chain: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base = chain[~chain.is_promo & chain.cost.notna()]
    return base.groupby("retailer_stir").markup.median(), base.groupby("category").markup.median()


class Market:
    """Other retailers' regular (non-promo) price per product and day, last known value carried forward."""

    def __init__(self, chain: pd.DataFrame):
        self.dates = pd.date_range(chain.date.min(), chain.date.max())
        self.panels = {}
        for m, g in chain[~chain.is_promo].groupby("mxik"):
            piv = g.pivot_table(index="date", columns="retailer_stir", values="price_paid", aggfunc="median")
            self.panels[m] = piv.reindex(self.dates).ffill()

    def others(self, m: str, r: str) -> np.ndarray:
        piv = self.panels.get(m)
        if piv is None:
            return np.full(len(self.dates), np.nan)
        V = piv.drop(columns=[r], errors="ignore").to_numpy()
        if V.shape[1] == 0:
            return np.full(len(self.dates), np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            return np.nanmedian(V, axis=1)

    def idx(self, ts) -> int:
        return int((pd.Timestamp(ts) - self.dates[0]).days)


def price_features(chain: pd.DataFrame, market: Market) -> pd.DataFrame:
    """Row-level features for the fair-price model (aligned with chain.index)."""
    f = pd.DataFrame(index=chain.index)
    f["category"] = chain.category
    f["log_cost"] = np.log(chain.cost)
    mk = np.full(len(chain), np.nan)
    for (m, r), g in chain.groupby(["mxik", "retailer_stir"]):
        mk[g.index.to_numpy()] = market.others(m, r)[(g.date - market.dates[0]).dt.days.to_numpy()]
    f["market_ref"] = mk
    f["log_market_vs_cost"] = np.log(mk / (1 + C.VAT_RATE) / chain.cost)
    base = chain[~chain.is_promo & chain.cost.notna()]
    f["biz_markup"] = chain.retailer_stir.map(base.groupby("retailer_stir").markup.median())
    # own past markup on this product: median of non-promo days ~[-90, -31] (a pump in the last 30 days
    # does not leak into it); NaN for the first month of history
    own = np.full(len(chain), np.nan)
    lag = pd.Timedelta(days=C.WINDOW_DAYS + 1)
    base_by_pair = {k: g for k, g in base.groupby(["retailer_stir", "mxik"])}
    for key, g in chain.groupby(["retailer_stir", "mxik"]):
        b = base_by_pair.get(key)
        if b is None or b.empty:
            continue
        s = b.set_index("date").markup.sort_index()
        rm = s.rolling(f"{C.PUMP_BASE_FROM - C.WINDOW_DAYS}D").median()
        pos = np.searchsorted(rm.index.values, (g.date - lag).values, side="right") - 1
        vals = np.where(pos >= 0, rm.to_numpy()[np.clip(pos, 0, None)], np.nan)
        own[g.index.to_numpy()] = vals
    f["own_past_markup"] = own
    f["days_since_cost_change"] = chain.days_since_cost_change
    f["y_log_markup"] = np.log(chain.markup)
    return f


# ---------------------------------------------------------------- episodes
def find_episodes(chain: pd.DataFrame) -> list[dict]:
    episodes = []
    for (r, m), g in chain.groupby(["retailer_stir", "mxik"], sort=True):
        cur, prev = None, None
        for row in g.itertuples():
            if not row.is_promo:
                cur = None
                continue
            if cur is None or (row.date - prev).days > C.EPISODE_MAX_GAP_DAYS:
                cur = []
                episodes.append({"retailer_stir": r, "mxik": m, "rows": cur})
            cur.append(row)
            prev = row.date
    for ep in episodes:
        rows = ep.pop("rows")
        labels = pd.Series([x.discount_label for x in rows]).dropna()
        ep.update(start=rows[0].date, end=rows[-1].date, sale_days=len(rows), first_index=rows[0].Index,
                  old_price=float(np.median([x.old_price_shown for x in rows])),
                  sale_price=float(np.median([x.price_paid for x in rows])),
                  label=labels.mode().iloc[0] if not labels.empty else "")
        ep["days"] = (ep["end"] - ep["start"]).days + 1
    return episodes


def parse_pct(label: str) -> float | None:
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*%", str(label or ""))
    return float(m.group(1).replace(",", ".")) if m else None


def _d(ts) -> str:
    return pd.Timestamp(ts).date().isoformat()


def _flag(kind: str, numbers: dict, receipt_dates=(), einvoice_ids=()) -> dict:
    nums = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in numbers.items()}
    return {"kind": kind, "numbers": nums,
            "evidence": {"receipt_dates": sorted({_d(x) for x in receipt_dates if x is not None and pd.notna(x)}),
                         "einvoice_ids": list(dict.fromkeys(x for x in einvoice_ids if pd.notna(x)))}}


def flag_points(flag: dict) -> float:
    pts = C.FLAG_WEIGHTS[flag["kind"]]
    if flag["kind"] == "label_gap":
        gap = abs(flag["numbers"]["stated_pct"] - flag["numbers"]["real_pct"]) / 100
        pts += min(C.LABEL_GAP_MAX_EXTRA, gap * C.LABEL_GAP_SCALE)
    return round(pts, 1)


def _median(s) -> float:
    return float(np.median(s)) if len(s) else np.nan


# ---------------------------------------------------------------- analysis
def analyze(data: dict[str, pd.DataFrame] | None = None, models: dict | str | None = "auto",
            data_dir: Path | str | None = None) -> pd.DataFrame:
    """models: "auto" = load models/ if present, None = rules only, or a dict (train.py passes partial ones)."""
    data = data or load(data_dir)
    if models == "auto":
        models = ml.load_models()
    models = models or {}
    products, biz, einv = data["products"], data["businesses"], data["einvoices"]
    chain = build_chain(data["receipts"], einv, products)
    norm_biz, norm_cat = normal_markups(chain)
    market = Market(chain)
    pf = price_features(chain, market) if "fair" in models else None
    fair_x = models.get("fair_threshold") if "fair" in models else None
    agri = {c.lower() for c in C.AGRI_CATEGORIES}
    pname = dict(zip(products.mxik, products.name))
    bname = dict(zip(biz.stir, biz.name))
    data_end = chain.date.max()
    by_pair = {k: g for k, g in chain.groupby(["retailer_stir", "mxik"])}
    inv_by_pair = {k: g.sort_values("date") for k, g in einv.groupby(["buyer_stir", "mxik"])}
    others_cache: dict[tuple, np.ndarray] = {}

    def others(m, r):
        if (m, r) not in others_cache:
            others_cache[m, r] = market.others(m, r)
        return others_cache[m, r]

    out = []
    episodes = find_episodes(chain)
    fair_markups = {}
    if pf is not None and episodes:
        idx = [ep["first_index"] for ep in episodes]
        fm = ml.predict_fair_markup(models, pf.loc[idx])
        fair_markups = dict(zip(idx, fm))

    for ep in episodes:
        r, m, start, old, paid = ep["retailer_stir"], ep["mxik"], ep["start"], ep["old_price"], ep["sale_price"]
        g = by_pair[r, m]
        cat = g.category.iloc[0]
        is_agri = str(cat).lower() in agri
        before = g[g.date < start]
        w30 = before[before.date >= start - C.WINDOW_DAYS * DAY]
        coverage = w30.date.nunique()
        min30 = float(w30.price_paid.min()) if coverage else np.nan
        min30_date = w30.loc[w30.price_paid.idxmin(), "date"] if coverage else None
        checkable = coverage >= C.MIN_WINDOW_COVERAGE
        stated = parse_pct(ep["label"])
        real_old = (old - paid) / old * 100
        real_min30 = (min30 - paid) / min30 * 100 if coverage else np.nan
        feat = {"old_vs_min30": old / min30 if coverage else np.nan,
                "sale_vs_min30": paid / min30 if coverage else np.nan,
                "coverage_days": coverage, "days": ep["days"], "real_pct_vs_old": real_old,
                "label_gap": (stated - real_old) if stated is not None else np.nan, "is_agri": float(is_agri)}
        flags = []

        # 1. old price above the lowest price of the previous 30 days (agri exempt)
        if checkable and not is_agri and old > min30 * (1 + C.TOLERANCE):
            flags.append(_flag("old_above_min30",
                               {"old_price": old, "min30": min30, "min30_date": _d(min30_date),
                                "excess_pct": (old / min30 - 1) * 100, "coverage_days": coverage},
                               receipt_dates=[min30_date, start]))

        # 2. old price never actually charged in the last 90 days
        w90 = before[before.date >= start - C.NEVER_CHARGED_DAYS * DAY]
        charged90 = w90[(w90.price_paid - old).abs() <= old * C.TOLERANCE]
        n90 = w90.date.nunique()
        feat["old_charged_share90"] = charged90.date.nunique() / n90 if n90 else np.nan
        if n90 >= C.MIN_WINDOW_COVERAGE and charged90.empty:
            flags.append(_flag("old_never_charged",
                               {"old_price": old, "max_paid_90d": float(w90.price_paid.max()),
                                "days_checked": int(n90), "from": _d(w90.date.min()), "to": _d(w90.date.max())},
                               receipt_dates=[w90.date.min(), w90.date.max(), start]))

        # 3. old price impossible given the purchase cost (highest cost of the last 90 days)
        nb, nc = norm_biz.get(r, np.nan), norm_cat.get(cat, np.nan)
        normal = np.nanmax([nb, nc, 1.0])
        feat["old_margin_ratio"] = feat["sale_margin_ratio"] = np.nan
        inv = inv_by_pair.get((r, m))
        if inv is not None:
            inv_win = inv[(inv.date <= start) & (inv.date >= start - C.NEVER_CHARGED_DAYS * DAY)]
            if inv_win.empty:
                inv_win = inv[inv.date <= start].tail(1)
            if not inv_win.empty:
                ref = inv_win.loc[inv_win.unit_price.idxmax()]
                latest = inv_win.iloc[-1]
                old_markup = old / (1 + C.VAT_RATE) / ref.unit_price
                sale_markup = paid / (1 + C.VAT_RATE) / latest.unit_price
                if normal > 1:
                    feat["old_margin_ratio"] = (old_markup - 1) / (normal - 1)
                    feat["sale_margin_ratio"] = (sale_markup - 1) / (normal - 1)
                if normal > 1 and old_markup - 1 > C.IMPOSSIBLE_MARKUP_FACTOR * (normal - 1):
                    flags.append(_flag("impossible_markup",
                                       {"old_price": old, "sale_price": paid, "cost": float(ref.unit_price),
                                        "cost_date": _d(ref.date), "old_markup": old_markup,
                                        "sale_markup": sale_markup,
                                        "normal_markup_business": nb, "normal_markup_category": nc},
                                       einvoice_ids=[ref.invoice_id, latest.invoice_id]))

        # 4. pump: price raised before the sale vs own history, not explained by market or cost
        np_before = before[~before.is_promo]
        pre = np_before[np_before.date >= start - C.PUMP_PRE_DAYS * DAY]
        hist = np_before[(np_before.date >= start - C.PUMP_BASE_FROM * DAY)
                         & (np_before.date < start - C.PUMP_BASE_TO * DAY)]
        oth = others(m, r)
        i0 = market.idx(start)
        mk_now = oth[i0 - 1] if i0 >= 1 else np.nan
        feat["old_vs_market"] = old / mk_now if mk_now and not np.isnan(mk_now) else np.nan
        feat["pump_ratio"] = feat["pump_excess"] = feat["market_raise"] = feat["cost_raise"] = np.nan
        if len(pre) and len(hist):
            pre_p, base_p = pre.price_paid.median(), hist.price_paid.median()
            raise_pct = pre_p / base_p - 1
            lo_pre, lo_hist = market.idx(start - C.PUMP_PRE_DAYS * DAY), market.idx(start - C.PUMP_BASE_FROM * DAY)
            hi_hist = market.idx(start - C.PUMP_BASE_TO * DAY)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                mp = np.nanmedian(oth[max(0, lo_pre):max(0, i0)]) if i0 > 0 else np.nan
                mh = np.nanmedian(oth[max(0, lo_hist):max(0, hi_hist)]) if hi_hist > 0 else np.nan
            market_raise = mp / mh - 1 if mh and not np.isnan(mh) else np.nan
            cost_raise = pre.cost.median() / hist.cost.median() - 1
            explained = np.nanmax([market_raise, cost_raise, -1.0])
            feat.update(pump_ratio=pre_p / base_p, pump_excess=raise_pct - explained,
                        market_raise=market_raise, cost_raise=cost_raise)
            if (raise_pct >= C.PUMP_MIN_RAISE and paid >= C.PUMP_SALE_VS_BASE * base_p
                    and raise_pct - explained >= C.PUMP_MARKET_GAP):
                raised = np_before[np_before.price_paid >= base_p * (1 + C.PUMP_MIN_RAISE)]
                flags.append(_flag("pump",
                                   {"base_price": base_p, "pre_sale_price": pre_p, "raise_pct": raise_pct * 100,
                                    "sale_price": paid, "raised_from": _d(raised.date.min()),
                                    "market_raise_pct": None if np.isnan(market_raise) else market_raise * 100,
                                    "cost_raise_pct": cost_raise * 100},
                                   receipt_dates=[hist.date.max(), raised.date.min(), start],
                                   einvoice_ids=[hist.invoice_id.iloc[-1], pre.invoice_id.iloc[-1]]))

        # 5. endless sale: running >= 45 days while the old price was charged <= 3 days
        if ep["days"] >= C.ENDLESS_DAYS:
            span = g[(g.date >= start - C.NEVER_CHARGED_DAYS * DAY) & (g.date <= ep["end"])]
            charged = span[(span.price_paid - old).abs() <= old * C.TOLERANCE]
            if charged.date.nunique() <= C.ENDLESS_MAX_OLD_DAYS:
                flags.append(_flag("endless",
                                   {"promo_days": ep["days"], "sale_days": ep["sale_days"],
                                    "old_charged_days": int(charged.date.nunique()),
                                    "ongoing": bool(ep["end"] >= data_end)},
                                   receipt_dates=[start, ep["end"], *charged.date]))

        # 6. stated discount differs from the real one (vs the shown old price)
        if stated is not None and abs(stated - real_old) > C.LABEL_GAP * 100:
            flags.append(_flag("label_gap", {"stated_pct": stated, "real_pct": real_old,
                                             "old_price": old, "sale_price": paid},
                               receipt_dates=[start]))

        # 7. no real saving vs the 30-day minimum (agri exempt)
        if checkable and not is_agri and paid >= min30 * (1 - C.NO_SAVING_PCT):
            flags.append(_flag("no_saving", {"sale_price": paid, "min30": min30,
                                             "real_saving_pct": real_min30, "coverage_days": coverage},
                               receipt_dates=[min30_date, start]))

        # 8. (model) old price above the predicted fair price
        fair_price = np.nan
        if ep["first_index"] in fair_markups:
            cost_now = chain.at[ep["first_index"], "cost"]
            fair_price = float(fair_markups[ep["first_index"]] * cost_now * (1 + C.VAT_RATE))
            feat["old_vs_fair"] = old / fair_price
            if fair_x is not None and old > fair_price * (1 + fair_x):
                flags.append(_flag("above_fair_price",
                                   {"old_price": old, "fair_price": fair_price, "excess_pct": (old / fair_price - 1) * 100,
                                    "threshold_pct": fair_x * 100, "cost": float(cost_now)},
                                   receipt_dates=[start],
                                   einvoice_ids=[chain.at[ep["first_index"], "invoice_id"]]))
        else:
            feat["old_vs_fair"] = np.nan

        for f in flags:
            f["points"] = flag_points(f)
        score = int(round(min(100, sum(f["points"] for f in flags))))
        out.append({
            "promotion_id": f"{r}-{m}-{start:%Y%m%d}",    # seller-mxik-start: unique and stable across runs
            "retailer_stir": r, "retailer_name": bname.get(r, ""), "mxik": m, "product_name": pname.get(m, ""),
            "category": cat, "start": start.date(), "end": ep["end"].date(), "days": ep["days"],
            "sale_days": ep["sale_days"], "old_price": old, "sale_price": paid, "label": ep["label"],
            "stated_pct": stated, "real_pct_vs_old": round(real_old, 1), "min30": min30,
            "real_pct_vs_min30": round(real_min30, 1) if coverage else np.nan, "coverage_days": coverage,
            "checkable_30d": checkable, "agri_exempt": is_agri, "fair_price": fair_price,
            "flag_kinds": ",".join(f["kind"] for f in flags), "flags": flags,
            "rule_score": score, "rule_level": C.risk_level(score),
            **{f"f_{k}": v for k, v in feat.items()},
        })
    res = pd.DataFrame(out)
    if res.empty:
        return res
    feats = res[[f"f_{k}" for k in ml.EP_FEATURES]].rename(columns=lambda c: c[2:])
    if "clf" in models:
        res["model_p"] = ml.predict_proba(models, feats).round(3)
    else:
        res["model_p"] = np.nan
    if "iso" in models:
        s, unusual = ml.anomaly(models, feats)
        res["anomaly_score"], res["unusual"] = s.round(3), unusual
    else:
        res["anomaly_score"], res["unusual"] = np.nan, False
    res["confidence"] = [ml.confidence(p) for p in res.model_p]
    clear_p, sme = models.get("clear_p"), models.get("soft_max_excess")
    res["score"] = [ml.combine(rs, p, u, fl, clear_p, sme)
                    for rs, p, u, fl in zip(res.rule_score, res.model_p, res.unusual, res["flags"])]
    res["level"] = res.score.map(C.risk_level)
    return res.sort_values(["score", "rule_score"], ascending=False).reset_index(drop=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    res = analyze(data_dir=sys.argv[1] if len(sys.argv) > 1 else None)
    cols = ["score", "level", "rule_score", "model_p", "unusual", "retailer_name", "product_name", "start", "days",
            "old_price", "sale_price", "label", "flag_kinds"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 60, "display.max_rows", 60):
        print(res[cols].head(40).to_string(index=False))
    print("\nlevels:", res.level.value_counts().to_dict())
    top = res.iloc[0]
    print(f"\nflags for top episode ({top.retailer_name}, {top.product_name}), model p={top.model_p}:")
    for f in top["flags"]:
        print(" ", f["kind"], f["points"], f["numbers"], f["evidence"])


if __name__ == "__main__":
    main()
