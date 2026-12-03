"""Write data/raw/README.md from what is on disk (re-run any time): sources, method, counts, caveats.

  python collect/summary.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, REAL, SYNTH = ROOT / "data" / "raw", ROOT / "data" / "real", ROOT / "data" / "synth"


def obs(path):
    if not path.exists():
        return "not collected yet"
    d = pd.read_csv(path, dtype=str)
    d["has_old"] = d.old_price_uzs.fillna("").str.len() > 0
    g = d.groupby("shop").agg(rows=("sku_id", "size"), products=("sku_id", "nunique"), with_old=("has_old", "sum"),
                              first=("date", "min"), last=("date", "max"))
    days = d.groupby(["shop", "sku_id"]).date.nunique()
    return (g.to_markdown() + f"\n\nProducts observed on 2+ dates: {int((days >= 2).sum())}; 5+ dates: {int((days >= 5).sum())}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    md = ["# Real data (step 1)", "",
          "All sources are public. Collectors obey robots.txt, send `User-Agent: research-collector/1.0`, wait "
          "2–3 s between requests to one host, never log in or bypass bot checks, and store no personal data "
          "(phone numbers in posts are replaced with `[phone]`; Open Prices user names are dropped). "
          "Shops named here are real retailers whose **public** prices were observed; any rule check on them is "
          "\"signs of a violation, pending inspector review\", never proof.", ""]

    md += ["## 1. Live shop prices — `data/raw/live_shops/price_obs.csv`",
           "`python collect/live_shops.py` — Alif Shop (`alifshop.uz/ru/moderated-offer/*`, price and crossed-out "
           "price from the page's Nuxt data, JSON-LD for name/seller/category) and OpenShop "
           "(`openshop.uz/shop/product/*`, `price.total`, `old_price`, `discount_started_at/ended_at`). "
           "URLs from each shop's sitemap; priority categories first. Idempotent per day: **run it daily** to build "
           "real 30-day histories.", "", obs(RAW / "live_shops" / "price_obs.csv"), ""]

    md += ["## 2. Archived price history — `data/raw/wayback_shops/price_obs.csv`",
           "`python collect/wayback_shops.py` — Internet Archive CDX listing of both shops' product pages, then raw "
           "copies (`/web/<ts>id_/<url>`), one per product per day, products with most distinct dates first, "
           "1 request / 2.5 s. Only archive copies are fetched.", ""]
    for f in sorted((RAW / "wayback_shops").glob("cdx_*.txt")):
        n = sum(1 for _ in open(f, encoding="utf-8"))
        md.append(f"- `{f.name}`: {n:,} captures")
    md += ["", obs(RAW / "wayback_shops" / "price_obs.csv"), ""]

    md += ["## 3. Telegram shop channels — `data/raw/telegram_shops/`",
           "`python collect/telegram_shops.py` — public web preview `t.me/s/<channel>`, text only, up to 300 recent "
           "posts per channel, phones scrubbed; promo posts flagged by regex (chegirma, aksiya, скидк, -NN%, ...) "
           "with a first-pass list of money amounts. `examples_for_labeling.jsonl`: 30 posts labelled by hand "
           "(`python collect/label_examples.py`) — the seed TEST set for the discount-claim reader.", ""]
    ch = RAW / "telegram_shops" / "channels.csv"
    if ch.exists():
        c = pd.read_csv(ch)
        md += [c[["username", "title", "category", "posts", "promo_posts", "first_date", "last_date"]].to_markdown(index=False),
               "", f"Total: {int(c.posts.sum())} posts, {int(c.promo_posts.sum())} promo posts. "
               "Excluded after checking: `alifshop` (Alif Shop Tajikistan), `terranova_uz` (news), `rich_uz` (info centre).", ""]

    md += ["## 4. Legal corpus — `data/raw/laws/`",
           "`python collect/laws.py` — lex.uz consolidated texts (lex.uz has no robots.txt), Uzbek Latin; "
           "`chunks.jsonl` = one chunk per point/article with chapter path and URL (for the RAG explainer).", ""]
    cj = RAW / "laws" / "chunks.jsonl"
    if cj.exists():
        ch = pd.DataFrame([json.loads(l) for l in open(cj, encoding="utf-8")])
        md += [ch.groupby(["doc_slug", "doc_number", "doc_date", "lang"]).size().rename("chunks").reset_index()
               .to_markdown(index=False), ""]
        for u in ("187-22", "187-23", "187-25"):
            r = ch[(ch.doc_slug == "retail_rules_res75") & (ch.unit_id == u)]
            if len(r):
                md += [f"**Res. 75, point {u}:**", "", "> " + r.iloc[0].text.replace("\n", "\n> "), ""]

    md += ["## 5. Open Prices — `data/raw/open_prices/prices_slim.parquet`",
           "Open Food Facts *Open Prices* (ODbL), downloaded from Hugging Face `openfoodfacts/open-prices`; "
           "crowdsourced price tags/receipts with `price_is_discounted` and `price_without_discount` (mostly "
           "France/US/Nordics, EUR). Used only to calibrate how real discount claims compare with the same shop's "
           "own earlier prices. User names dropped.", ""]
    op = RAW / "open_prices" / "prices_slim.parquet"
    if op.exists():
        d = pd.read_parquet(op, columns=["price_is_discounted", "price_without_discount"])
        md += [f"{len(d):,} rows; {int(d.price_is_discounted.fillna(False).sum()):,} discounted; "
               f"{int(d.price_without_discount.notna().sum()):,} with a pre-discount price.", ""]

    md += ["## 6. Earlier open data — `data/open/`", "Committee / data.egov.uz open data (see `data/open/README.md`).", ""]

    cal = REAL / "calibration.json"
    if cal.exists():
        c = json.loads(cal.read_text(encoding="utf-8"))
        md += ["## Merged + measured — `data/real/`",
               "`python unify.py` → `shop_prices.parquet` (one row per shop × product × date); "
               "`python calibrate.py` → `calibration.json` (numbers the synthetic generator copies), "
               "`catalog.csv` (real products for the generator), `real_cases.csv` (real promotions whose old price "
               "is above the shop's own lowest observed price in the previous 30 days — *pending inspector check*).", "",
               "```json", json.dumps({k: c[k] for k in ("shops", "dynamics", "open_prices") if k in c},
                                     ensure_ascii=False, indent=1)[:6000], "```", ""]
    md += ["## Caveats",
           "- Live data starts on the day collection started; a real 30-day check needs ~30 daily runs.",
           "- Wayback copies are irregular (days to months apart): a gap can hide a lower price, so real-data "
           "checks give *lower bounds* on violations.",
           "- Alif Shop is a marketplace: `seller` is the partner shop; OpenShop sells its own stock.",
           "- Telegram texts are marketing copy; amounts can be monthly instalments, not prices (see labelled examples).",
           "- Laws: current consolidated text as of the download date; check lex.uz before citing in letters."]
    (RAW / "README.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("wrote", RAW / "README.md")


if __name__ == "__main__":
    main()
