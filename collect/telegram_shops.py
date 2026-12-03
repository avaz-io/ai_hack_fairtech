"""Public Telegram channel posts of Uzbek retailers (web preview t.me/s/<name>, text only).

1 request / 2 s. Phones scrubbed. No comments, no authors, no media.
Outputs data/raw/telegram_shops/: channels.csv, posts.jsonl, promo_posts.csv
  python collect/telegram_shops.py [--per-channel 300]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, Polite, Blocked, scrub_phones, utf8_stdout  # noqa: E402

OUT = RAW / "telegram_shops"
# candidate usernames (category); only those whose public preview shows posts are kept
CANDIDATES = {
    "electronics": ["texnomart_uz", "texnomartuz", "mediapark_uz", "mediaparkuz", "idea_uz", "ideauz", "goodzone_uz",
                    "goodzoneuz", "elmakonuz", "elmakon_uz", "artel_uz", "artelelectronics", "imacuz", "imac_uz",
                    "openshopuz", "openshop_uz", "alifshop_uz", "alifshopuz", "alifshop", "asaxiyuz", "asaxiy_uz",
                    "olchauz", "olcha_uz", "glotr_uz", "glotruz", "samsunguzbekistan", "brandstore_uz",
                    "techno_uz", "texnomart", "mediapark", "uzummarket", "uzum_market", "zoodmall_uz",
                    "sellouz", "maxcom_uz", "infinixuzb", "tecno_uzbekistan", "xiaomi_uzbekistan", "store_mi_uz"],
    "grocery": ["korzinkauz", "korzinka_uz", "makromarket", "makro_uz", "havasuz", "havas_uz", "carrefouruz",
                "baraka_market", "agromarketuz"],
    "furniture_home": ["hoffuz", "hoff_uz", "ikea_uz", "lazurit_uz", "mebelux"],
    "clothing": ["lcwaikikiuz", "defactouz", "terranova_uz", "ozbegimuz", "zoruz", "rich_uz"],
    "pharmacy": ["grandpharm_uz", "dorixonauz", "oxymed_uz"],
}
# verified but not Uzbek retail: Alif Shop Tajikistan, a news channel reusing a shop-like name, a business-news channel
EXCLUDE = {"alifshop", "terranova_uz", "rich_uz"}
PROMO = re.compile(r"chegirm|aksiya|aktsiya|skidk|скидк|акци|распрод|\bsale\b|черная пятница|чёрная пятница|"
                   r"black\s*friday|11\.11|eski narx|старая цена|арзон|chegirma|chegirma|чегирма|-\s?\d{1,2}\s?%|\d{1,2}\s?%",
                   re.I)
MONEY = re.compile(r"(\$\s?\d[\d\s.,]*|\d[\d\s.,]*\d\s?(?:so['ʻ’`]?m|сўм|сум|sum|uzs|у\.?е\.?|\$|y\.e\.))", re.I)


def money(text):
    out = []
    for m in MONEY.finditer(text):
        s = m.group(1)
        cur = "USD" if ("$" in s or "у.е" in s.lower() or "y.e" in s.lower()) else "UZS"
        num = re.sub(r"[^\d]", "", re.sub(r"[.,]\d{1,2}(?!\d)", "", s))
        if num and 2 <= len(num) <= 11:
            out.append([int(num), cur])
    return out


def parse_page(html, username):
    s = BeautifulSoup(html, "lxml")
    title_el = s.select_one(".tgme_channel_info_header_title")
    title = title_el.get_text(" ", strip=True) if title_el else ""
    posts = []
    for w in s.select(".tgme_widget_message"):
        dp = w.get("data-post", "")
        if "/" not in dp:
            continue
        pid = int(dp.split("/")[1])
        te = w.select_one(".tgme_widget_message_text")
        text = scrub_phones(te.get_text("\n", strip=True)) if te else ""
        t = w.select_one("time")
        views = w.select_one(".tgme_widget_message_views")
        posts.append(dict(channel=username, channel_title=title, post_id=pid,
                          date=t.get("datetime", "") if t else "", text=text,
                          views=views.get_text(strip=True) if views else "",
                          url=f"https://t.me/{username}/{pid}"))
    return title, posts


def drop_excluded():
    """Remove EXCLUDE channels from existing outputs without re-fetching."""
    import pandas as pd
    posts = [json.loads(l) for l in open(OUT / "posts.jsonl", encoding="utf-8")]
    posts = [p for p in posts if p["channel"] not in EXCLUDE]
    with open(OUT / "posts.jsonl", "w", encoding="utf-8") as f:
        for p in posts:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    for name in ("channels.csv", "promo_posts.csv"):
        df = pd.read_csv(OUT / name, dtype=str)
        col = "username" if name == "channels.csv" else "channel"
        df[~df[col].isin(EXCLUDE)].to_csv(OUT / name, index=False)
    print("kept posts", len(posts), "promo", sum(p["has_promo"] for p in posts))


def main():
    utf8_stdout()
    if "--drop-excluded" in sys.argv:
        return drop_excluded()
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-channel", type=int, default=300)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    http = Polite(min_interval=2.0, timeout=40)
    chans, allposts = [], []
    seen_titles = set()
    for cat, names in CANDIDATES.items():
        for u in names:
            if u in EXCLUDE:
                continue
            try:
                r = http.get(f"https://t.me/s/{u}")
            except Blocked:
                print("blocked by t.me, stopping"); break
            if r is None or r.status_code != 200 or "tgme_widget_message" not in r.text:
                print(f"  - {u}: no public posts")
                continue
            title, posts = parse_page(r.text, u)
            if not posts or title in seen_titles:
                continue
            seen_titles.add(title)
            got = {p["post_id"]: p for p in posts}
            while len(got) < a.per_channel:
                before = min(got)
                if before <= 1:
                    break
                r = http.get(f"https://t.me/s/{u}?before={before}")
                if r is None or r.status_code != 200:
                    break
                _, more = parse_page(r.text, u)
                new = [p for p in more if p["post_id"] not in got]
                if not new:
                    break
                got.update({p["post_id"]: p for p in new})
            ps = sorted(got.values(), key=lambda p: -p["post_id"])[: a.per_channel]
            for p in ps:
                p["has_promo"] = bool(PROMO.search(p["text"]))
                p["prices_found"] = money(p["text"]) if p["has_promo"] else []
            allposts += ps
            npromo = sum(p["has_promo"] for p in ps)
            chans.append(dict(username=u, title=title, category=cat, how_found="candidate list, verified via t.me/s",
                              posts=len(ps), promo_posts=npromo,
                              first_date=min((p["date"] for p in ps if p["date"]), default=""),
                              last_date=max((p["date"] for p in ps if p["date"]), default="")))
            print(f"+ {u} [{title}] posts={len(ps)} promo={npromo}", flush=True)
            # save incrementally
            with open(OUT / "posts.jsonl", "w", encoding="utf-8") as f:
                for p in allposts:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            with open(OUT / "channels.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(chans[0]))
                w.writeheader(); w.writerows(chans)
    with open(OUT / "promo_posts.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["channel", "post_id", "date", "text", "prices_found", "url"])
        w.writeheader()
        for p in allposts:
            if p["has_promo"] and p["text"]:
                w.writerow({k: (json.dumps(p[k]) if k == "prices_found" else p[k]) for k in w.fieldnames})
    print("DONE channels", len(chans), "posts", len(allposts), "promo", sum(p["has_promo"] for p in allposts))


if __name__ == "__main__":
    main()
