"""Measure how REAL prices and discounts behave; the synthetic generator copies these numbers.

Inputs: data/real/shop_prices.parquet (python unify.py), data/raw/open_prices/prices_slim.parquet
Outputs:
  data/real/calibration.json   discount share/depth, price-change frequency and size, rule-check rates on real data
  data/real/catalog.csv        real products (name, category mapped to generator groups, median price) for the generator
  data/real/real_cases.csv     real promotions whose old price is above the shop's own lowest observed price
                               of the previous 30 days ("rule-confirmed, pending inspector check", never "proven")

  python calibrate.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
REAL = ROOT / "data" / "real"
OPEN_PRICES = ROOT / "data" / "raw" / "open_prices" / "prices_slim.parquet"

# real shop category text (ru/uz) -> generator category
CAT_RULES = [
    ("elektronika", r"смартфон|телефон|smartfon|telefon|планшет|planshet|ноутбук|noutbuk|телевизор|televizor|монитор|"
                    r"monitor|наушник|quloqchin|гаджет|gadjet|компьют|kompyuter|aksessuar|аксессуар|фото|audio|аудио|"
                    r"игров|o'yin|o‘yin|смарт-час|soat"),
    ("maishiy texnika", r"бытов|maishiy|техника для|texnika|холодил|sovutgich|muzlatgich|стирал|kir yuv|пылесос|"
                        r"changyutgich|кондиц|konditsioner|микроволн|mikroto|плит|чайник|choynak|утюг|dazmol|"
                        r"кухонн|oshxona|климат|iqlim|водонагрев|духов|кофе"),
    ("kiyim", r"одежд|kiyim|обув|poyabzal|сумк|sumka|аксессуары для|часы|ювелир"),
    ("gigiena", r"красот|go'zallik|go‘zallik|гигиен|gigiyena|уход|parvarish|бытовая химия|kimyo|космет|parfum|парфюм"),
    ("oziq-ovqat", r"продукт|oziq|напит|ichimlik|бакале|сладост|чай|кофе в зернах|детское питание"),
]


def map_cat(c: str) -> str | None:
    c = "" if pd.isna(c) else str(c).lower()
    for g, rx in CAT_RULES:
        if re.search(rx, c):
            return g
    return None


def q(s: pd.Series, qs=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)) -> dict:
    s = pd.Series(s).dropna()
    return {str(k): round(float(s.quantile(k)), 4) for k in qs} if len(s) else {}


def shop_stats(df: pd.DataFrame) -> dict:
    out = {}
    last = df.sort_values("date").groupby(["shop", "sku_id"]).tail(1)
    for shop, g in last.groupby("shop"):
        d = g.dropna(subset=["old_price_uzs"])
        ratio = d.old_price_uzs / d.price_uzs
        out[shop] = dict(products=int(len(g)), share_with_old_price=round(float(len(d) / max(1, len(g))), 4),
                         discount_pct=q(d.discount_pct), old_over_price=q(ratio),
                         price_uzs=q(g.price_uzs))
    return out


def series_stats(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """Price dynamics from products observed on 2+ dates (Wayback + daily live runs)."""
    df = df.sort_values(["shop", "sku_id", "date"])
    g = df.groupby(["shop", "sku_id"])
    df = df.assign(prev_price=g.price_uzs.shift(), prev_date=g.date.shift())
    ch = df.dropna(subset=["prev_price"]).copy()
    ch["gap_days"] = (ch.date - ch.prev_date).dt.days
    ch["rel"] = ch.price_uzs / ch.prev_price - 1
    changed = ch[ch.rel.abs() > 0.005]
    per30 = (len(changed) / max(1, ch.gap_days.sum())) * 30
    stats = dict(pairs=int(len(ch)), products=int(ch.groupby(["shop", "sku_id"]).ngroups),
                 median_gap_days=float(ch.gap_days.median()) if len(ch) else None,
                 changes_per_30_days=round(per30, 4),
                 share_rises=round(float((changed.rel > 0).mean()), 4) if len(changed) else None,
                 rise_size=q(changed.rel[changed.rel > 0]), fall_size=q(-changed.rel[changed.rel < 0]))

    # rule check on real data: old price vs the lowest price this shop showed in the previous 30 days
    cases = []
    for (shop, sku), s in df.groupby(["shop", "sku_id"]):
        if len(s) < 2 or s.old_price_uzs.notna().sum() == 0:
            continue
        s = s.reset_index(drop=True)
        for i in s.index[s.old_price_uzs.notna()]:
            win = s[(s.date < s.date[i]) & (s.date >= s.date[i] - pd.Timedelta(days=30))]
            if win.empty:
                continue
            low = win.price_uzs.min()
            cases.append(dict(shop=shop, sku_id=sku, name=s.name[i], date=s.date[i].date(),
                              price=s.price_uzs[i], old_price=s.old_price_uzs[i], claimed_pct=s.discount_pct[i],
                              min30_observed=low, min30_date=win.loc[win.price_uzs.idxmin(), "date"].date(),
                              obs_in_window=len(win), url=s.url[i],
                              old_above_min30_pct=round(100 * (s.old_price_uzs[i] / low - 1), 1),
                              real_change_vs_min30_pct=round(100 * (s.price_uzs[i] / low - 1), 1)))
    cases = pd.DataFrame(cases)
    if len(cases):
        bad = cases.old_above_min30_pct > 1
        stats["rule_check"] = dict(promos_with_history=int(len(cases)), old_above_min30=int(bad.sum()),
                                   share_old_above_min30=round(float(bad.mean()), 4),
                                   sale_price_not_below_min30=int((cases.real_change_vs_min30_pct >= 0).sum()))
    return stats, cases


def open_prices_stats() -> dict:
    if not OPEN_PRICES.exists():
        return {}
    op = pd.read_parquet(OPEN_PRICES, columns=["product_code", "location_id", "date", "price", "price_is_discounted",
                                               "price_without_discount", "currency"])
    for c in ("price", "price_without_discount"):
        op[c] = pd.to_numeric(op[c].astype("string"), errors="coerce")
    op = op.dropna(subset=["product_code", "location_id", "date", "price"])
    op = op[op.price > 0]
    op["date"] = pd.to_datetime(op.date, errors="coerce")
    op = op.dropna(subset=["date"]).sort_values("date")
    disc = op[op.price_is_discounted.fillna(False) & op.price_without_discount.notna()].copy()
    disc["ratio"] = disc.price_without_discount / disc.price
    # same product + same shop: lowest price seen in the 30 days before the discount observation
    key = ["product_code", "location_id"]
    hist = op[~op.price_is_discounted.fillna(False)][key + ["date", "price"]]
    m = disc[key + ["date", "price", "price_without_discount"]].reset_index().merge(hist, on=key, suffixes=("", "_h"))
    m = m[(m.date_h < m.date) & (m.date_h >= m.date - pd.Timedelta(days=30))]
    low = m.groupby("index").price_h.min()
    chk = disc.loc[low.index].assign(min30=low)
    above = chk.price_without_discount > chk.min30 * 1.01
    return dict(rows=int(len(op)), discounted_rows=int(len(disc)),
                share_discounted=round(float(op.price_is_discounted.fillna(False).mean()), 4),
                old_over_price=q(disc.ratio[(disc.ratio > 1) & (disc.ratio < 5)]),
                checkable_with_30d_history=int(len(chk)), old_above_own_min30=int(above.sum()),
                share_old_above_own_min30=round(float(above.mean()), 4) if len(chk) else None)


def catalog(df: pd.DataFrame) -> pd.DataFrame:
    last = df.sort_values("date").groupby(["shop", "sku_id"]).agg(
        name=("name", "last"), category=("category", "last"), price=("price_uzs", "median"),
        has_old=("old_price_uzs", lambda s: s.notna().any())).reset_index()
    last["group"] = last.category.map(map_cat)
    last = last.dropna(subset=["group", "name"])
    last = last[last.name.str.len().between(5, 120)]
    last["name"] = last.name.str.replace(r"\s+", " ", regex=True).str.strip()
    return last.drop_duplicates("name")[["shop", "sku_id", "name", "category", "group", "price", "has_old"]]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    df = pd.read_parquet(REAL / "shop_prices.parquet")
    cal = dict(sources=df.groupby("source").size().to_dict(), shops=shop_stats(df))
    cal["dynamics"], cases = series_stats(df)
    cal["open_prices"] = open_prices_stats()
    cat = catalog(df)
    cal["catalog"] = cat.group.value_counts().to_dict()
    (REAL / "calibration.json").write_text(json.dumps(cal, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    cat.to_csv(REAL / "catalog.csv", index=False)
    if len(cases):
        cases.sort_values("old_above_min30_pct", ascending=False).to_csv(REAL / "real_cases.csv", index=False)
    print(json.dumps(cal, ensure_ascii=False, indent=1, default=str))
    print(f"\ncatalog: {len(cat)} products; real rule cases: {len(cases)}")


if __name__ == "__main__":
    main()
