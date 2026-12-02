"""Step 4: detection engine.

1. Chain: every retail receipt row gets the retailer's latest purchase cost (e-invoice, net of VAT) on or
   before that date, and its markup = price_paid without VAT / cost.
   Normal markup = median markup on non-promo days, per business and per category.
2. Promo episodes: runs of receipt days with old_price_shown > price_paid.
3. Flags per episode (each: kind, numbers, evidence), risk score 0-100 and level.

Thresholds come from config.py. Results are "signs of a violation", never proof.
Run:  python engine.py
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

import config as C

DAY = pd.Timedelta(days=1)


# ---------------------------------------------------------------- loading
def load() -> dict[str, pd.DataFrame]:
    ids = {"retailer_stir": str, "seller_stir": str, "buyer_stir": str, "mxik": str, "stir": str}
    receipts = pd.read_csv(C.RECEIPTS_CSV, dtype=ids, parse_dates=["date"])
    einv = pd.read_csv(C.EINVOICES_CSV, dtype=ids, parse_dates=["date"])
    products = pd.read_csv(C.PRODUCTS_CSV, dtype=ids)
    businesses = pd.read_csv(C.BUSINESSES_CSV, dtype=ids)
    return {"receipts": receipts, "einvoices": einv, "products": products, "businesses": businesses}


# ---------------------------------------------------------------- chain
def build_chain(receipts: pd.DataFrame, einv: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    purchases = (einv.rename(columns={"buyer_stir": "retailer_stir", "date": "inv_date", "unit_price": "cost"})
                 [["inv_date", "retailer_stir", "mxik", "cost", "invoice_id"]].sort_values("inv_date"))
    chain = pd.merge_asof(receipts.sort_values("date"), purchases, left_on="date", right_on="inv_date",
                          by=["retailer_stir", "mxik"], direction="backward")
    chain["category"] = chain.mxik.map(dict(zip(products.mxik, products.category)))
    chain["is_promo"] = chain.old_price_shown.notna() & (chain.old_price_shown > chain.price_paid)
    chain["markup"] = chain.price_paid / (1 + C.VAT_RATE) / chain.cost
    return chain.sort_values(["retailer_stir", "mxik", "date"]).reset_index(drop=True)


def normal_markups(chain: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    base = chain[~chain.is_promo & chain.cost.notna()]
    return base.groupby("retailer_stir").markup.median(), base.groupby("category").markup.median()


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
        ep.update(start=rows[0].date, end=rows[-1].date, sale_days=len(rows),
                  old_price=float(np.median([x.old_price_shown for x in rows])),
                  sale_price=float(np.median([x.price_paid for x in rows])),
                  label=labels.mode().iloc[0] if not labels.empty else "",
                  promo_dates=[x.date for x in rows])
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
            "evidence": {"receipt_dates": sorted({_d(x) for x in receipt_dates}),
                         "einvoice_ids": list(dict.fromkeys(einvoice_ids))}}


def flag_points(flag: dict) -> float:
    pts = C.FLAG_WEIGHTS[flag["kind"]]
    if flag["kind"] == "label_gap":
        gap = abs(flag["numbers"]["stated_pct"] - flag["numbers"]["real_pct"]) / 100
        pts += min(C.LABEL_GAP_MAX_EXTRA, gap * C.LABEL_GAP_SCALE)
    return round(pts, 1)


# ---------------------------------------------------------------- analysis
def analyze(data: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    data = data or load()
    products, biz, einv = data["products"], data["businesses"], data["einvoices"]
    chain = build_chain(data["receipts"], einv, products)
    norm_biz, norm_cat = normal_markups(chain)
    agri = {c.lower() for c in C.AGRI_CATEGORIES}
    pname = dict(zip(products.mxik, products.name))
    bname = dict(zip(biz.stir, biz.name))
    data_end = chain.date.max()
    by_pair = {k: g for k, g in chain.groupby(["retailer_stir", "mxik"])}
    by_mxik = {k: g for k, g in chain[~chain.is_promo].groupby("mxik")}
    inv_by_pair = {k: g.sort_values("date") for k, g in einv.groupby(["buyer_stir", "mxik"])}

    out = []
    for ep in find_episodes(chain):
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
        if w90.date.nunique() >= C.MIN_WINDOW_COVERAGE and charged90.empty:
            flags.append(_flag("old_never_charged",
                               {"old_price": old, "max_paid_90d": float(w90.price_paid.max()),
                                "days_checked": int(w90.date.nunique()),
                                "from": _d(w90.date.min()), "to": _d(w90.date.max())},
                               receipt_dates=[w90.date.min(), w90.date.max(), start]))

        # 3. old price impossible given the purchase cost (highest cost of the last 90 days)
        inv = inv_by_pair.get((r, m))
        if inv is not None:
            inv_win = inv[(inv.date <= start) & (inv.date >= start - C.NEVER_CHARGED_DAYS * DAY)]
            if inv_win.empty:
                inv_win = inv[inv.date <= start].tail(1)
            if not inv_win.empty:
                ref = inv_win.loc[inv_win.unit_price.idxmax()]
                latest = inv_win.iloc[-1]
                old_markup = old / (1 + C.VAT_RATE) / ref.unit_price
                nb, nc = norm_biz.get(r, np.nan), norm_cat.get(cat, np.nan)
                normal = np.nanmax([nb, nc])
                if normal > 1 and old_markup - 1 > C.IMPOSSIBLE_MARKUP_FACTOR * (normal - 1):
                    flags.append(_flag("impossible_markup",
                                       {"old_price": old, "sale_price": paid, "cost": float(ref.unit_price),
                                        "cost_date": _d(ref.date), "old_markup": old_markup,
                                        "sale_markup": paid / (1 + C.VAT_RATE) / latest.unit_price,
                                        "normal_markup_business": nb, "normal_markup_category": nc},
                                       einvoice_ids=[ref.invoice_id, latest.invoice_id]))

        # 4. pump: price raised before the sale vs own history, not explained by market or cost
        np_before = before[~before.is_promo]
        pre = np_before[np_before.date >= start - C.PUMP_PRE_DAYS * DAY]
        hist = np_before[(np_before.date >= start - C.PUMP_BASE_FROM * DAY)
                         & (np_before.date < start - C.PUMP_BASE_TO * DAY)]
        if len(pre) and len(hist):
            pre_p, base_p = pre.price_paid.median(), hist.price_paid.median()
            raise_pct = pre_p / base_p - 1
            if raise_pct >= C.PUMP_MIN_RAISE and paid >= C.PUMP_SALE_VS_BASE * base_p:
                mk = by_mxik.get(m, pd.DataFrame(columns=chain.columns))
                mk = mk[mk.retailer_stir != r]
                rises = []
                for _, og in mk.groupby("retailer_stir"):
                    op = og[(og.date >= start - C.PUMP_PRE_DAYS * DAY) & (og.date < start)].price_paid
                    oh = og[(og.date >= start - C.PUMP_BASE_FROM * DAY)
                            & (og.date < start - C.PUMP_BASE_TO * DAY)].price_paid
                    if len(op) and len(oh):
                        rises.append(op.median() / oh.median() - 1)
                market = float(np.median(rises)) if rises else np.nan
                cost_raise = pre.cost.median() / hist.cost.median() - 1
                explained = np.nanmax([market, cost_raise, -1.0])
                if raise_pct - explained >= C.PUMP_MARKET_GAP:
                    raised = np_before[np_before.price_paid >= base_p * (1 + C.PUMP_MIN_RAISE)]
                    ev_inv = [x for x in (hist.invoice_id.iloc[-1], pre.invoice_id.iloc[-1]) if pd.notna(x)]
                    flags.append(_flag("pump",
                                       {"base_price": base_p, "pre_sale_price": pre_p, "raise_pct": raise_pct * 100,
                                        "sale_price": paid, "raised_from": _d(raised.date.min()),
                                        "market_raise_pct": market * 100 if rises else None,
                                        "other_retailers": len(rises), "cost_raise_pct": cost_raise * 100},
                                       receipt_dates=[hist.date.max(), raised.date.min(), start],
                                       einvoice_ids=ev_inv))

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

        for f in flags:
            f["points"] = flag_points(f)
        score = int(round(min(100, sum(f["points"] for f in flags))))
        out.append({
            "retailer_stir": r, "retailer_name": bname.get(r, ""), "mxik": m, "product_name": pname.get(m, ""),
            "category": cat, "start": start.date(), "end": ep["end"].date(), "days": ep["days"],
            "sale_days": ep["sale_days"], "old_price": old, "sale_price": paid, "label": ep["label"],
            "stated_pct": stated, "real_pct_vs_old": round(real_old, 1), "min30": min30,
            "real_pct_vs_min30": round(real_min30, 1) if coverage else np.nan, "coverage_days": coverage,
            "checkable_30d": checkable, "agri_exempt": is_agri,
            "flag_kinds": ",".join(f["kind"] for f in flags), "flags": flags,
            "score": score, "level": C.risk_level(score),
        })
    return pd.DataFrame(out).sort_values("score", ascending=False).reset_index(drop=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    res = analyze()
    cols = ["score", "level", "retailer_name", "product_name", "start", "days", "old_price", "sale_price",
            "label", "real_pct_vs_min30", "flag_kinds"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(res[cols].to_string(index=False))
    print("\nlevels:", res.level.value_counts().to_dict())
    top = res.iloc[0]
    print(f"\nexample flags for top episode ({top.retailer_name}, {top.product_name}):")
    for f in top["flags"]:
        print(" ", f["kind"], f["numbers"], f["evidence"])


if __name__ == "__main__":
    main()
