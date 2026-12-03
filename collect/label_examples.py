"""30 hand-labelled real Telegram promo posts -> data/raw/telegram_shops/examples_for_labeling.jsonl

Seed TEST set for the claim reader (Model 2). Labels were made by reading each post; for posts listing several
products, the FIRST product is labelled. Fields:
  product, old_price, new_price, discount_pct, discount_upto (True for "X% gacha / до X%"), discount_amount,
  currency, start_date, end_date (ISO, null if not stated or not resolvable), note
Hard cases are deliberate: instalment amounts that look like prices, cashback/gifts that are not discounts.

  python collect/label_examples.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "telegram_shops"


def L(product=None, old=None, new=None, pct=None, upto=False, amount=None, cur="UZS", start=None, end=None, note=""):
    return dict(product=product, old_price=old, new_price=new, discount_pct=pct, discount_upto=upto,
                discount_amount=amount, currency=cur, start_date=start, end_date=end, note=note)


LABELS = {
    "openshop_uz/9731": L("Motoskuter Drongo TK", 13_163_000, 11_699_000, note="'Eski narx / Yangi narx' list"),
    "openshop_uz/9687": L("iPhone 17 Pro Max 256GB Deep Blue", 17_969_000, 16_599_000, amount=1_370_000,
                          note="'old ➜ new (−amount)' format"),
    "openshop_uz/9693": L("Noutbuk HP 15-FC1002NQ R3-7320U 8/512GB", None, 8_630_000,
                          note="0-0-12 instalment offer, not a discount; 719 166 x 12 is a monthly payment"),
    "asaxiyuz/13335": L("Corona Oxxo Lux qora yig'ma kiyim quritgich", None, 349_000, 30, upto=True,
                        note="'20–30% gacha'; only sale prices shown, 3 days"),
    "asaxiyuz/13333": L("KEETAB PKSU6 Intel Core i5-1235U", 5_499_000, 4_999_000, note="'new - old' order"),
    "asaxiyuz/13155": L("Xiaomi 17 Ultra 16/512 GB", None, 16_399_000, note="'Chegirmadagi narx' without old price"),
    "asaxiyuz/13069": L("Apple iPad Pro 11", 14_259_000, 11_339_000, note="'Avvalgi narx'"),
    "asaxiyuz/12972": L("Samsung Galaxy S26 Ultra 12/256 GB Violet", None, 15_099_000,
                        note="'48 soat' promo, 4 units left (limited quantity)"),
    "asaxiyuz/12579": L("Samsung Galaxy A56", 4_549_000, 4_099_000, note="'Avvalgi narx / BOOM narxda'"),
    "asaxiyuz/13332": L(None, None, None, None, start="2026-11-10", end="2026-11-12",
                        note="general 11.11 announcement, no product"),
    "texnomart/18261": L("Samsung VC15K4136HB/EV changyutgich", 2_399_000, 479_000, 80,
                         start="2026-11-26", end="2026-11-26", note="'old → new (-80%)'; valid only 26 Nov"),
    "texnomart/18201": L("Tefal TE693110 toster", None, 499_000, 70, upto=True, start="2026-11-22", end="2026-11-22",
                         note="'70% gacha'; 'faqat yakshanba' = Sunday 22 Nov 2026"),
    "texnomart/18180": L("Philips STH7060/80 qo'l bug'lagichi", None, 699_000, 70, upto=True,
                         start="2026-11-21", end="2026-11-21", note="'faqat shanba kuni' within 20–23 Nov"),
    "texnomart/17545": L("Ferre isitgichi", None, 559_000, start="2026-10-06", end="2026-10-08"),
    "texnomart/18367": L(None, None, None, 5, start="2026-12-01", end="2026-12-31",
                         note="5% CASHBACK with a bank card, not a price discount"),
    "uzum_market/2851": L("Li-Ning erkaklar krossovkalari", None, None, 55, start="2026-11-27", end="2026-11-27",
                          note="'ertaga' (post 26 Nov); nasiya amounts are monthly, not prices"),
    "uzum_market/2797": L("Instax printeri", None, None, None, amount=100_000, note="promo-code discount of 100 000 so'm"),
    "uzum_market/2785": L("SOKOLOV taqinchoqlari", None, None, 40, note="promo code BEZAK40"),
    "uzum_market/2778": L("Russell Hobbs maishiy texnikasi", None, None, 10, note="promo code; 'hafta oxirigacha'"),
    "korzinkauz/28707": L("Gran Olivo Extra Virgin 500 мл", 95_990, 65_990, 31, note="Russian: 'сум (было ...), -31%'"),
    "korzinkauz/28871": L("говяжье ребро", None, None, 20, start="2026-11-30", end="2026-12-13",
                          note="loyalty-card only; the rib is discounted on 2 Dec within the period"),
    "korzinkauz/28011": L("сливочное масло President 82% 400 г", None, None, None, start="2026-09-16", end="2026-09-27",
                          note="gift with purchase, NOT a discount; the sums are purchase thresholds"),
    "havasuz/12081": L("\"Оливьез\" mayonezi", None, None, 20, end="2026-10-30"),
    "havasuz/11496": L("Bahroma moxito qulupnay muzqaymog'i", None, 7_200, 50,
                       note="'7, 8 va 9 kunlari' — month not stated"),
    "olchauz/4408": L("erkaklar hamyonlari", None, None, 43),
    "olchauz/4646": L("Lenovo HR 17 Full HD videoregistratori", None, 470_000,
                      note="56 000 is a monthly payment, not the price"),
    "olchauz/4420": L("avtomobil akkumulyatorlari", None, None, 25, upto=True, note="'-6% dan -25% gacha'"),
    "alifshopuz/3347": L("Dreame G30 Lite vertikal changyutgichi", None, None, start=None, end=None,
                         note="'109 000 sömdan' are 'from' amounts (monthly payments), not prices; 1 day only"),
    "sellouz/1607": L("go'zallik mahsulotlari", None, None, 50, upto=True, end="2024-05-31", note="'May oyining oxirigacha'"),
    "baraka_market/8": L("Ортопедик чехоллар", None, 220_000, note="Uzbek Cyrillic; 'Ҳозирда Акция', no old price"),
}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    posts = {}
    for line in open(OUT / "posts.jsonl", encoding="utf-8"):
        p = json.loads(line)
        posts[f"{p['channel']}/{p['post_id']}"] = p
    n = 0
    with open(OUT / "examples_for_labeling.jsonl", "w", encoding="utf-8") as f:
        for key, lab in LABELS.items():
            p = posts.get(key)
            if not p:
                print("missing", key); continue
            f.write(json.dumps(dict(text=p["text"], url=p["url"], channel=p["channel"], date=p["date"], label=lab),
                               ensure_ascii=False) + "\n")
            n += 1
    df = pd.DataFrame(LABELS.values())
    print(f"{n} labelled examples; with old price {df.old_price.notna().sum()}, with new price {df.new_price.notna().sum()}, "
          f"with % {df.discount_pct.notna().sum()}, with dates {df.start_date.notna().sum() + df.end_date.notna().sum()}")


if __name__ == "__main__":
    main()
