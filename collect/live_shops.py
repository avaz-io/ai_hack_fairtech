"""Live price collector for Alif Shop and OpenShop (robots.txt allows product pages).

Walks each shop's sitemap, fetches product pages (1 request / 2 s per host, both shops in
parallel threads), parses current price + crossed-out price, appends to
data/raw/live_shops/price_obs.csv. Idempotent per date: a product already recorded today is skipped,
so it can be re-run daily (python collect/live_shops.py) to build real 30-day histories.

  python collect/live_shops.py [--max-per-shop N] [--minutes M] [--test]
"""
from __future__ import annotations

import argparse
import csv
import html as htmllib
import json
import random
import re
import sys
import threading
import time
from datetime import datetime, date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, Polite, Blocked, append_rows, utf8_stdout, disk_free_mb  # noqa: E402

OUT_DIR = RAW / "live_shops"
OUT = OUT_DIR / "price_obs.csv"
URLS_CACHE = OUT_DIR / "urls_{shop}.txt"

# Categories first (by URL keyword): the ones the hackathon cares about most.
PRIORITY = ["smartfon", "telefon", "televizor", "noutbuk", "kholodil", "xolodil", "muzlatgich", "stiral",
            "kir-yuv", "kondits", "konditsioner", "pylesos", "pilesos", "changyutgich", "planshet",
            "naushnik", "quloqchin", "mikrovoln", "pech", "plita", "monitor", "kofe", "chaynik", "utyug",
            "smartfony", "iphone", "samsung", "redmi", "xiaomi", "tecno", "artel"]
lock = threading.Lock()


# ---------- parsing ----------
def _ldjson(h: str) -> list:
    out = []
    for m in re.finditer(r'<script type="application/ld\+json"[^>]*>(.*?)</script>', h, re.S):
        try:
            out.append(json.loads(m.group(1)))
        except Exception:
            pass
    return out


def _breadcrumb(lds: list) -> str:
    for d in lds:
        if isinstance(d, dict) and d.get("@type") == "BreadcrumbList":
            names = [i.get("name", "") for i in d.get("itemListElement", [])]
            names = [n for n in names if n and n.lower() not in ("главная", "bosh sahifa", "home", "asosiy")]
            return " > ".join(names[:-1] if len(names) > 1 else names)
    return ""


def _product(lds: list) -> dict:
    for d in lds:
        if isinstance(d, dict) and d.get("@type") == "Product":
            return d
    return {}


def _devalue(arr: list, idx, depth=0):
    """Resolve Nuxt 3 'devalue' payload (values are indices into one flat array)."""
    if depth > 6:
        return None
    if not isinstance(idx, int) or idx < 0 or idx >= len(arr):
        return idx
    v = arr[idx]
    if isinstance(v, dict):
        return {k: _devalue(arr, i, depth + 1) for k, i in v.items()}
    if isinstance(v, list):
        if v and isinstance(v[0], str) and v[0] in ("Reactive", "ShallowReactive", "Ref", "ShallowRef"):
            return _devalue(arr, v[1], depth + 1)
        return [_devalue(arr, i, depth + 1) for i in v[:50]]
    return v


def parse_alif(h: str, url: str) -> dict | None:
    lds = _ldjson(h)
    prod = _product(lds)
    offer = prod.get("offers") or {}
    if isinstance(offer, list):
        offer = offer[0] if offer else {}
    slug = url.rstrip("/").split("/")[-1].split("?")[0]
    price = offer.get("price")
    old = None
    oid = None
    m = re.search(r'<script type="application/json"[^>]*id="__NUXT_DATA__"[^>]*>(.*?)</script>', h, re.S)
    if m:
        try:
            arr = json.loads(m.group(1))
            for i, v in enumerate(arr):
                if isinstance(v, dict) and "raw_old_price" in v and "price" in v and "slug" in v:
                    d = {k: _devalue(arr, v[k]) for k in ("id", "slug", "price", "old_price", "raw_old_price", "is_available")}
                    if d.get("slug") == slug or oid is None:
                        oid, price = d.get("id"), d.get("price") or price
                        old = d.get("old_price") or d.get("raw_old_price")
                        avail = d.get("is_available")
                        if d.get("slug") == slug:
                            break
        except Exception:
            pass
    if price in (None, ""):
        return None
    try:
        price = float(price)
        old = float(old) if old not in (None, "", 0, "0") else None
    except (TypeError, ValueError):
        return None
    ld_price = float(offer["price"]) if offer.get("price") not in (None, "") else None
    if ld_price and price > 50 * ld_price:          # Nuxt payload is in tiyin (x100)
        price, old = price / 100, (old / 100 if old else None)
    if old is not None and old <= price:
        old = None
    seller = (offer.get("seller") or {}).get("name", "") if isinstance(offer.get("seller"), dict) else ""
    num = re.search(r"-(\d{6,})$", slug)
    return dict(shop="alifshop", sku_id=f"alif-{num.group(1) if num else (oid or slug)}",
                name=htmllib.unescape(prod.get("name", "")), category=_breadcrumb(lds),
                price_uzs=price, old_price_uzs=old,
                discount_pct=round(100 * (1 - price / old), 1) if old else None,
                in_stock=int("InStock" in str(offer.get("availability", ""))), seller=seller,
                discount_start="", discount_end="")


def parse_openshop(h: str, url: str) -> dict | None:
    lds = _ldjson(h)
    prod = _product(lds)
    t = h.replace('\\"', '"')
    m = re.search(r'"price":\{"total":([\d.]+)[^{}]*?"old_price":([\d.]+)', t)
    if not m:
        offer = prod.get("offers") or {}
        if isinstance(offer, list):
            offer = offer[0] if offer else {}
        if not offer.get("price"):
            return None
        price, old = float(offer["price"]), None
    else:
        price, old = float(m.group(1)), float(m.group(2))
    if old is not None and old <= price:
        old = None
    ds = re.search(r'"discount_started_at":("?[^,"]*"?)', t)
    de = re.search(r'"discount_ended_at":("?[^,"]*"?)', t)
    clean = lambda x: "" if not x or x.group(1) in ("null", '""') else x.group(1).strip('"')
    pid = re.search(r"/product/(\d+)", url)
    offer = prod.get("offers") or {}
    if isinstance(offer, list):
        offer = offer[0] if offer else {}
    return dict(shop="openshop", sku_id=f"openshop-{pid.group(1) if pid else url}",
                name=htmllib.unescape(prod.get("name", "")), category=_breadcrumb(lds),
                price_uzs=price, old_price_uzs=old,
                discount_pct=round(100 * (1 - price / old), 1) if old else None,
                in_stock=int("InStock" in str(offer.get("availability", "InStock"))), seller="OpenShop",
                discount_start=clean(ds), discount_end=clean(de))


# ---------- URL discovery ----------
def sitemap_urls(http: Polite, shop: str) -> list[str]:
    cache = Path(str(URLS_CACHE).format(shop=shop))
    if cache.exists() and time.time() - cache.stat().st_mtime < 3 * 86400:
        return cache.read_text(encoding="utf-8").split()
    index = {"alifshop": "https://alifshop.uz/sitemap_index.xml", "openshop": "https://openshop.uz/sitemap.xml"}[shop]
    r = http.get(index)
    maps = re.findall(r"<loc>([^<]+)</loc>", r.text if r else "")
    if shop == "openshop":
        maps = [m for m in maps if "/product" in m]
    urls = []
    for sm in maps:
        r = http.get(sm)
        if not r:
            continue
        for u in re.findall(r"<loc>([^<]+)</loc>", r.text):
            u = htmllib.unescape(u)
            if shop == "alifshop" and "/ru/moderated-offer/" in u:
                urls.append(u)
            elif shop == "openshop" and "/shop/product/" in u and "lang=ru" in u:
                urls.append(u)
        print(f"[{shop}] sitemap {sm.split('/')[-1]}: total {len(urls)}", flush=True)
    urls = list(dict.fromkeys(urls))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(urls), encoding="utf-8")
    return urls


def prioritise(urls: list[str], seen_skus: set, shop: str) -> list[str]:
    rnd = random.Random(42)
    rnd.shuffle(urls)
    def key(u):
        s = u.lower()
        return 0 if any(p in s for p in PRIORITY) else 1
    return sorted(urls, key=key)


def done_today(today: str) -> set:
    if not OUT.exists():
        return set()
    with open(OUT, encoding="utf-8") as f:
        return {r["url"] for r in csv.DictReader(f) if r["date"] == today}


def run_shop(shop: str, max_n: int, deadline: float, today: str, skip: set, stats: dict):
    http = Polite(min_interval=2.0)
    parse = parse_alif if shop == "alifshop" else parse_openshop
    try:
        urls = sitemap_urls(http, shop)
    except Blocked as e:
        print(f"[{shop}] blocked on sitemap: {e}", flush=True)
        return
    todo = [u for u in prioritise(urls, set(), shop) if u not in skip][:max_n]
    print(f"[{shop}] {len(urls)} product URLs, {len(todo)} to fetch now", flush=True)
    buf = []
    for i, u in enumerate(todo, 1):
        if time.time() > deadline or disk_free_mb() < 400:
            print(f"[{shop}] stopping (time or disk)", flush=True)
            break
        try:
            r = http.get(u)
        except Blocked as e:
            print(f"[{shop}] persistently blocked by {e}; stopping this shop", flush=True)
            break
        row = None
        if r is not None and r.status_code == 200:
            try:
                row = parse(r.text, u)
            except Exception as e:
                print(f"  parse error {u}: {e}", flush=True)
        if row:
            row.update(source="live", observed_via="live", date=today, url=u,
                       snapshot_ts=datetime.now().isoformat(timespec="seconds"))
            buf.append(row)
            stats[shop]["ok"] += 1
            stats[shop]["promo"] += int(bool(row["old_price_uzs"]))
        else:
            stats[shop]["fail"] += 1
        if len(buf) >= 25:
            with lock:
                append_rows(OUT, buf)
            buf = []
        if i % 100 == 0:
            s = stats[shop]
            print(f"[{shop}] {i}/{len(todo)} ok={s['ok']} with_old_price={s['promo']} fail={s['fail']}", flush=True)
    with lock:
        append_rows(OUT, buf)


def selftest(probe_dir: Path):
    for f, fn, u in [("alif_prod.html", parse_alif, "https://alifshop.uz/ru/moderated-offer/kreslo-ergo-kenzo-hb-seriy-1771836868"),
                     ("os_prod.html", parse_openshop, "https://openshop.uz/shop/product/564-sichqoncha-cougar-surpassion-rx-pushti?lang=uz")]:
        print(f, fn(open(probe_dir / f, encoding="utf-8").read(), u))


def main():
    utf8_stdout()
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-shop", type=int, default=12000)
    ap.add_argument("--minutes", type=float, default=420)
    ap.add_argument("--shops", default="alifshop,openshop")
    ap.add_argument("--test", help="directory with saved alif_prod.html / os_prod.html")
    a = ap.parse_args()
    if a.test:
        return selftest(Path(a.test))
    today = date.today().isoformat()
    skip = done_today(today)
    deadline = time.time() + a.minutes * 60
    stats = {s: {"ok": 0, "promo": 0, "fail": 0} for s in a.shops.split(",")}
    ths = [threading.Thread(target=run_shop, args=(s, a.max_per_shop, deadline, today, skip, stats)) for s in stats]
    [t.start() for t in ths]
    [t.join() for t in ths]
    print("DONE", stats, flush=True)


if __name__ == "__main__":
    main()
