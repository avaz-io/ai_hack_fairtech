"""Real price HISTORY from Internet Archive (Wayback) copies of Alif Shop / OpenShop product pages.

CDX listing -> pick snapshots (products with 2+ snapshots first, spread over time) -> fetch raw copy
(web.archive.org/web/<ts>id_/<url>, 1 request / 2.5 s) -> parse price + crossed-out price ->
data/raw/wayback_shops/price_obs.csv (incremental; re-running skips snapshots already done).
Only the Wayback copies are fetched, never the shops themselves.

  python collect/wayback_shops.py [--max-fetch 3000] [--minutes 150]
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, Polite, Blocked, append_rows, utf8_stdout, disk_free_mb  # noqa: E402
from live_shops import parse_alif, parse_openshop, _ldjson, _product, _breadcrumb  # noqa: E402

OUT_DIR = RAW / "wayback_shops"
OUT = OUT_DIR / "price_obs.csv"
CDX = "https://web.archive.org/cdx/search/cdx?url={q}&matchType=prefix&fl=timestamp,original,statuscode,digest&filter=statuscode:200&limit=50000"
QUERIES = {"alifshop": ["alifshop.uz/ru/moderated-offer/", "alifshop.uz/moderated-offer/", "alifshop.uz/uz/moderated-offer/"],
           "openshop": ["openshop.uz/shop/product/"]}


def norm_url(u: str) -> str:
    u = re.sub(r"^https?://(www\.)?", "https://", u.split("#")[0])
    u = re.sub(r":80(?=/)", "", u)
    return u


def product_key(shop, u):
    if shop == "openshop":
        m = re.search(r"/product/(\d+)", u)
        return f"openshop-{m.group(1)}" if m else None
    m = re.search(r"moderated-offer/[^?]*?-(\d{6,})(?:[/?]|$)", u)
    return f"alif-{m.group(1)}" if m else None


def generic(h: str, shop: str, url: str):
    """Fallback for older page layouts: JSON-LD price + any old/crossed-out price field."""
    lds = _ldjson(h)
    prod = _product(lds)
    offer = prod.get("offers") or {}
    if isinstance(offer, list):
        offer = offer[0] if offer else {}
    price = offer.get("price") or offer.get("lowPrice")
    t = h.replace('\\"', '"')
    if not price:
        m = re.search(r'"(?:price|sale_price|current_price)"\s*:\s*"?([\d.]+)', t)
        price = m.group(1) if m else None
    if not price:
        return None
    m = re.search(r'"(?:old_price|oldPrice|price_old|compare_price|crossed_price)"\s*:\s*"?([\d.]+)', t)
    old = float(m.group(1)) if m else None
    price = float(price)
    if old and old > 50 * price:
        old /= 100
    if old is not None and old <= price:
        old = None
    return dict(shop=shop, sku_id=product_key(shop, url) or url, name=prod.get("name", ""), category=_breadcrumb(lds),
                price_uzs=price, old_price_uzs=old, discount_pct=round(100 * (1 - price / old), 1) if old else None,
                in_stock=int("InStock" in str(offer.get("availability", "InStock"))),
                seller="OpenShop" if shop == "openshop" else ((offer.get("seller") or {}).get("name", "") if isinstance(offer.get("seller"), dict) else ""),
                discount_start="", discount_end="")


def list_cdx(http: Polite):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    caps = []
    for shop, qs in QUERIES.items():
        for q in qs:
            f = OUT_DIR / f"cdx_{q.replace('/', '_').replace('.', '_').strip('_')}.txt"
            if not f.exists() or f.stat().st_size < 100:
                r = http.get(CDX.format(q=q), timeout=180)
                if r is None or r.status_code != 200 or r.text.lstrip().startswith("<"):
                    print("CDX failed", q, r.status_code if r is not None else None)
                    continue
                f.write_text(r.text, encoding="utf-8")
            for line in f.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) >= 4 and p[2] == "200":
                    k = product_key(shop, p[1])
                    if k:
                        caps.append(dict(shop=shop, ts=p[0], url=p[1], digest=p[3], key=k))
            print(f"CDX {q}: {f.stat().st_size // 1000} KB", flush=True)
    return caps


def choose(caps, max_fetch, done_ts, live_keys):
    by = defaultdict(list)
    for c in caps:
        by[c["key"]].append(c)
    picked = []
    rnd = random.Random(7)
    for k, cs in by.items():
        # one snapshot per product per day, distinct content only
        seen, uniq = set(), []
        for c in sorted(cs, key=lambda c: c["ts"]):
            d = (c["ts"][:8], c["digest"])
            if c["ts"][:8] in {x[0] for x in seen} or c["digest"] in {x[1] for x in seen}:
                continue
            seen.add(d); uniq.append(c)
        by[k] = uniq
    # priority: products with most distinct days, then those also tracked live
    keys = sorted(by, key=lambda k: (-min(len(by[k]), 12), k not in live_keys, rnd.random()))
    for k in keys:
        cs = by[k]
        if len(cs) > 12:  # spread over time
            idx = sorted({round(i * (len(cs) - 1) / 11) for i in range(12)})
            cs = [cs[i] for i in idx]
        for c in cs:
            if c["ts"] + c["url"] not in done_ts:
                picked.append(c)
    return picked[:max_fetch], by


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-fetch", type=int, default=3000)
    ap.add_argument("--minutes", type=float, default=150)
    a = ap.parse_args()
    http = Polite(min_interval=2.5, timeout=90)
    try:
        caps = list_cdx(http)
    except Blocked:
        print("archive.org blocking; stop"); return
    done = set()
    if OUT.exists():
        with open(OUT, encoding="utf-8") as f:
            done = {r["snapshot_ts"] + r["url"] for r in csv.DictReader(f)}
    fails_f = OUT_DIR / "failed.txt"
    if fails_f.exists():
        done |= set(fails_f.read_text(encoding="utf-8").split())
    live_keys = set()
    lf = RAW / "live_shops" / "price_obs.csv"
    if lf.exists():
        with open(lf, encoding="utf-8") as f:
            live_keys = {r["sku_id"] for r in csv.DictReader(f)}
    todo, by = choose(caps, a.max_fetch, done, live_keys)
    multi = sum(1 for v in by.values() if len(v) >= 2)
    print(f"captures {len(caps)}, products {len(by)}, with 2+ distinct days {multi}, to fetch {len(todo)}", flush=True)
    deadline = time.time() + a.minutes * 60
    ok = fail = promo = 0
    buf = []
    for i, c in enumerate(todo, 1):
        if time.time() > deadline or disk_free_mb() < 400:
            print("stopping: time or disk"); break
        try:
            r = http.get(f"https://web.archive.org/web/{c['ts']}id_/{c['url']}")
        except Blocked:
            print("archive.org persistently throttling; stop"); break
        row = None
        if r is not None and r.status_code == 200:
            try:
                fn = parse_alif if c["shop"] == "alifshop" else parse_openshop
                row = fn(r.text, c["url"]) or generic(r.text, c["shop"], c["url"])
            except Exception:
                row = None
        if row and row.get("price_uzs"):
            row["sku_id"] = c["key"]
            row.update(source="wayback", observed_via="wayback", url=c["url"], snapshot_ts=c["ts"],
                       date=f"{c['ts'][:4]}-{c['ts'][4:6]}-{c['ts'][6:8]}")
            buf.append(row); ok += 1; promo += int(bool(row["old_price_uzs"]))
        else:
            fail += 1
            with open(fails_f, "a", encoding="utf-8") as f:
                f.write(c["ts"] + c["url"] + "\n")
        if len(buf) >= 20:
            append_rows(OUT, buf); buf = []
        if i % 50 == 0:
            print(f"{datetime.now():%H:%M} {i}/{len(todo)} ok={ok} with_old={promo} fail={fail}", flush=True)
    append_rows(OUT, buf)
    print(f"DONE ok={ok} with_old={promo} fail={fail}")


if __name__ == "__main__":
    main()
