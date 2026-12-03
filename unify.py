"""Merge all REAL shop price observations into one table.

Inputs (whatever exists):
  data/raw/live_shops/price_obs.csv      daily live snapshots (collect/live_shops.py)
  data/raw/wayback_shops/price_obs.csv   archived snapshots (collect/wayback_shops.py)
  data/raw/more_shops/price_obs.csv      other shops (Mac collector, same columns)
  --extra FILE ...                       any prices CSV in the project format or with uz/ru/en column aliases
                                         (e.g. the Mac team's hackathon-data/prices/data/prices.csv)
Output:
  data/real/shop_prices.parquet   source, shop, sku_id, name, category, seller, date, price_uzs, old_price_uzs,
                                  discount_pct, in_stock, url, discount_start, discount_end
                                  (one row per shop x sku x date; the latest snapshot of the day wins)

  python unify.py [--extra path/to/prices.csv ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "real" / "shop_prices.parquet"
COLS = ["source", "shop", "sku_id", "name", "category", "seller", "date", "price_uzs", "old_price_uzs",
        "discount_pct", "in_stock", "url", "discount_start", "discount_end", "snapshot_ts"]

ALIASES = {  # canonical <- aliases (uz / ru / en)
    "date": ["sana", "дата", "day"], "shop": ["dokon", "do'kon", "магазин", "store"],
    "seller": ["sotuvchi", "продавец", "merchant"], "sku_id": ["sku", "product_id", "id", "artikul", "артикул"],
    "name": ["product_name", "nomi", "mahsulot", "название", "товар", "title"],
    "category": ["kategoriya", "категория"], "price_uzs": ["price", "narx", "цена", "sale_price"],
    "old_price_uzs": ["old_price", "eski_narx", "старая_цена", "crossed_price", "compare_price"],
    "discount_pct": ["chegirma", "скидка", "discount"], "url": ["link", "havola", "ссылка"],
}


def num(s: pd.Series) -> pd.Series:
    if s.dtype.kind in "if":
        return s.astype(float)
    t = s.astype(str).str.replace(r"[\s ]", "", regex=True).str.replace(",", "", regex=False)
    return pd.to_numeric(t.str.extract(r"(-?[\d.]+)")[0], errors="coerce")


def normalise(df: pd.DataFrame, source_default: str) -> pd.DataFrame:
    low = {c.lower().strip(): c for c in df.columns}
    ren = {}
    for canon, al in ALIASES.items():
        if canon in df.columns:
            continue
        for a in al:
            if a in low and low[a] not in ren:
                ren[low[a]] = canon
                break
    df = df.rename(columns=ren)
    for c in COLS:
        if c not in df.columns:
            df[c] = pd.NA
    df["source"] = df["source"].fillna(source_default)
    df["price_uzs"], df["old_price_uzs"] = num(df["price_uzs"]), num(df["old_price_uzs"])
    df["discount_pct"] = num(df["discount_pct"]).abs()
    d = df["date"].astype(str).str.strip()
    df["date"] = pd.to_datetime(d, format="%Y-%m-%d", errors="coerce").fillna(
        pd.to_datetime(d, format="%d.%m.%Y", errors="coerce")).dt.date
    df.loc[df.old_price_uzs <= df.price_uzs, "old_price_uzs"] = pd.NA
    calc = (100 * (1 - df.price_uzs / df.old_price_uzs)).round(1)
    df["discount_pct"] = df["discount_pct"].where(df.old_price_uzs.notna(), pd.NA).fillna(calc)
    for c in ("shop", "sku_id", "name", "category", "seller", "url"):
        df[c] = df[c].astype("string")
    return df[COLS]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[])
    a = ap.parse_args()
    parts = []
    for sub, src in [("live_shops", "live"), ("wayback_shops", "wayback"), ("more_shops", "live")]:
        f = RAW / sub / "price_obs.csv"
        if f.exists():
            df = pd.read_csv(f, dtype=str, on_bad_lines="skip")
            parts.append(normalise(df, src))
            print(f"{f.relative_to(ROOT)}: {len(df)} rows")
    for x in a.extra:
        df = pd.read_csv(x, dtype=str, on_bad_lines="skip")
        parts.append(normalise(df, "live"))
        print(f"{x}: {len(df)} rows")
    if not parts:
        print("no inputs"); return
    df = pd.concat(parts, ignore_index=True)
    df = df.dropna(subset=["date", "price_uzs", "sku_id"])
    df = df[(df.price_uzs > 100) & (df.price_uzs < 5e9)]
    df = (df.sort_values(["shop", "sku_id", "date", "snapshot_ts"], na_position="first")
            .drop_duplicates(["shop", "sku_id", "date"], keep="last"))
    # fill a missing name/category from other observations of the same product
    for c in ("name", "category", "seller"):
        df[c] = df[c].replace("", pd.NA)
        df[c] = df.groupby(["shop", "sku_id"])[c].transform(lambda s: s.ffill().bfill())
    df["date"] = pd.to_datetime(df["date"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["snapshot_ts"]).to_parquet(OUT, index=False, compression="zstd")

    print(f"\n-> {OUT.relative_to(ROOT)}: {len(df):,} rows, {df.groupby(['shop', 'sku_id']).ngroups:,} products")
    g = df.groupby(["shop", "source"]).agg(rows=("price_uzs", "size"), products=("sku_id", "nunique"),
                                           with_old=("old_price_uzs", "count"),
                                           first=("date", "min"), last=("date", "max"))
    g["with_old_%"] = (100 * g.with_old / g.rows).round(1)
    print(g.to_string())
    days = df.groupby(["shop", "sku_id"]).date.nunique()
    print("products with 2+ dates:", int((days >= 2).sum()), " 5+ dates:", int((days >= 5).sum()))


if __name__ == "__main__":
    main()
