"""Step 3: generate SIMULATED demo data (seed 2026). All businesses are fictional "... (demo)".

Outputs (150 days ending 2026-12-01):
  data/businesses.csv  stir, name, role, region
  data/products.csv    mxik, name, category, unit, base_cost, cost_source
  data/einvoices.csv   manufacturer -> wholesaler -> retailer purchases (prices net of VAT)
  data/receipts.csv    daily aggregated retail sales per retailer x product (prices incl. VAT)
  data/demo_truth.csv  injected scenarios: retailer_stir, mxik, start, end, scenario, is_fake

Price chain: manufacturer cost -> wholesaler +10-30% -> retailer +12% VAT +10-30%.
Retail shelf prices are sticky: they only follow cost changes of more than 5%.
"""
from __future__ import annotations

import re
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config as C

SEED = 2026
END = date(2026, 12, 1)
N_DAYS = 150
START = END - timedelta(days=N_DAYS - 1)
DATES = [START + timedelta(days=i) for i in range(N_DAYS)]
SHOCK_DAY = 80            # market-wide manufacturer cost increase (sugar, sunflower oil)
SHOCK_PCT = 0.20
STICKY = 0.05
AGRI_SEASON_DAY = 60      # potato cost falls ~23% for everyone after this day
AGRI_SEASON_MULT = 1.30
MARKUP = 1.20 * (1 + C.VAT_RATE) * 1.20   # typical manufacturer cost -> shelf price ratio

rng = np.random.default_rng(SEED)


def d(i: int) -> str:
    return DATES[i].isoformat()


def rnd(x: float) -> int:
    """Round to a 'shelf' price step."""
    step = 100 if x < 10_000 else 500 if x < 100_000 else 1_000 if x < 1_000_000 else 10_000
    return int(round(x / step) * step)


# ---------------------------------------------------------------- businesses
def make_stirs(n: int) -> list[str]:
    out: set[str] = set()
    while len(out) < n:
        out.add("9" + "".join(str(x) for x in rng.integers(0, 10, 8)))
    return sorted(out)


REGIONS = ["Toshkent shahri", "Samarqand viloyati", "Farg'ona viloyati", "Buxoro viloyati", "Andijon viloyati"]
MANUFACTURERS = [  # key, name, categories made
    ("M1", "Dala Non Zavodi (demo)", {"oziq-ovqat", "meva-sabzavot"}),
    ("M2", "Toza Kimyo Ishlab Chiqarish (demo)", {"gigiena", "kiyim"}),
    ("M3", "Volt Texnika Zavodi (demo)", {"maishiy texnika", "elektronika"}),
]
WHOLESALERS = [("W1", "Ulgurji Markaz Sharq (demo)"), ("W2", "Ulgurji Markaz G'arb (demo)"),
               ("W3", "Ulgurji Markaz Janub (demo)")]
RETAILERS = [  # key, name, personality, wholesaler
    ("R1", "Lola Market (demo)", "honest", "W1"),
    ("R2", "Bahor Savdo (demo)", "honest", "W1"),
    ("R3", "Sadaf Do'koni (demo)", "honest", "W1"),
    ("R4", "Kamalak Market (demo)", "inflates_old_prices", "W2"),
    ("R5", "Quyosh Savdo (demo)", "inflates_old_prices", "W2"),
    ("R6", "Marvarid Market (demo)", "pumps_before_sales", "W3"),
    ("R7", "Zumrad Do'koni (demo)", "pumps_before_sales", "W3"),
    ("R8", "Yashil Bozorcha (demo)", "endless_sales", "W3"),
]

# ---------------------------------------------------------------- products
# key, name, category, unit, open-data column (retail price used for calibration), fallback shelf price
PRODUCTS = [
    ("sugar", "Shakar", "oziq-ovqat", "kg", "Shakar (kg)", 12_000),
    ("oil", "Kungaboqar yog'i", "oziq-ovqat", "litr", "Kungaboqar yogʼi, import (litr)", 24_000),
    ("flour", "Un 1-nav", "oziq-ovqat", "kg", "Un 1-nav, import (kg)", 7_500),
    ("rice", "Guruch", "oziq-ovqat", "kg", "Guruch (aliga) (kg)", 14_000),
    ("pasta", "Makaron (qadoqlangan)", "oziq-ovqat", "kg", "Makaron (qadoqlangan) (kg)", 13_000),
    ("milk", "Sut (qadoqlangan)", "oziq-ovqat", "litr", "Sut (qadoqlangan, mahalliy) (litr)", 13_000),
    ("eggs", "Tuxum", "oziq-ovqat", "dona", "Tuxum (dona)", 1_100),
    ("butter", "Sariyog' 72%", "oziq-ovqat", "kg", "Sariyogʻ 72% (kg)", 55_000),
    ("buckwheat", "Grechka", "oziq-ovqat", "kg", "Grechka", 14_000),
    ("beef", "Mol go'shti (suyaksiz)", "oziq-ovqat", "kg", "Mol goʼshti (lahm, suyaksiz) (kg)", 150_000),
    ("chicken", "Tovuq go'shti", "oziq-ovqat", "kg", "Tovuq gʻoʻshti (butun tovuq) (kg)", 35_000),
    ("potato", "Kartoshka", "meva-sabzavot", "kg", "Kartoshka (kg)", 6_500),
    ("onion", "Piyoz", "meva-sabzavot", "kg", "Piyoz (kg)", 3_000),
    ("carrot", "Sabzi", "meva-sabzavot", "kg", "Sabzi (kg)", 3_000),
    ("toothpaste", "Tish pastasi", "gigiena", "dona", "Tish pastasi (dona)", 15_000),
    ("soap", "Atir sovun", "gigiena", "dona", "Atir sovun (dona)", 7_500),
    ("powder", "Kir yuvish kukuni", "gigiena", "dona", "Kir uvish kukuni (dona)", 90_000),
    ("kettle", "Elektr choynak 1.7 L", "maishiy texnika", "dona", None, 140_000),
    ("hairdryer", "Soch quritgich (fen)", "maishiy texnika", "dona", None, 220_000),
    ("iron", "Dazmol", "maishiy texnika", "dona", None, 320_000),
    ("vacuum", "Changyutgich", "maishiy texnika", "dona", None, 1_100_000),
    ("microwave", "Mikroto'lqinli pech", "maishiy texnika", "dona", None, 1_400_000),
    ("washer", "Kir yuvish mashinasi 7 kg", "maishiy texnika", "dona", None, 4_800_000),
    ("phone", "Smartfon 128 GB", "elektronika", "dona", None, 3_200_000),
    ("tv", "Televizor 43\"", "elektronika", "dona", None, 4_200_000),
    ("sneakers", "Krossovka", "kiyim", "dona", None, 450_000),
    ("jacket", "Qishki kurtka", "kiyim", "dona", None, 750_000),
]
FOOD_CORE = ["sugar", "oil", "flour", "milk", "eggs"]   # every retailer sells these
NONFOOD = [p[0] for p in PRODUCTS if p[2] in {"maishiy texnika", "elektronika", "kiyim"}]
OTHER = [p[0] for p in PRODUCTS if p[0] not in FOOD_CORE and p[0] not in NONFOOD]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def open_data_prices() -> dict[str, float]:
    path = C.OPEN_DATA_DIR / "avg_prices_basic_goods.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    row = df.iloc[0]
    out = {}
    for col in df.columns:
        try:
            out[_norm(col)] = float(str(row[col]).replace(" ", "").replace(",", ""))
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------- scenarios
# Each: retailer, product, scenario, is_fake, start_day, end_day, params
SCENARIOS = [
    # the organizers' example, exactly: e-invoice 100 000 -> shows old 200 000 -> sells 150 000
    ("R4", "kettle", "organizers_example", True, 100, 121, dict(old=200_000, paid=150_000)),
    ("R1", "tv", "honest_discount", False, 60, 74, dict(pct=0.15)),
    ("R1", "sugar", "honest_discount", False, 135, 144, dict(pct=0.10)),   # after the market increase
    ("R2", "sneakers", "honest_discount", False, 50, 63, dict(pct=0.20)),
    ("R2", "vacuum", "honest_discount", False, 100, 113, dict(pct=0.12)),
    ("R3", "hairdryer", "honest_discount", False, 70, 79, dict(pct=0.10)),
    ("R3", "phone", "honest_discount", False, 110, 123, dict(pct=0.08)),
    ("R4", "milk", "honest_discount", False, 40, 46, dict(pct=0.10)),
    ("R6", "toothpaste", "honest_discount", False, 40, 50, dict(pct=0.15)),
    # 30-day rule breaks
    ("R4", "microwave", "inflated_old_price", True, 60, 80, dict(old_mult=1.35, paid_mult=0.98)),
    ("R5", "washer", "stale_old_price", True, 90, 110, dict(high_mult=1.15, high_until=49)),
    # pump and dump
    ("R6", "phone", "pump_short", True, 70, 100, dict(pump_mult=1.30, promo_from=84)),
    ("R7", "tv", "pump_long", True, 40, 95, dict(pump_mult=1.25, promo_from=76)),
    # endless sales (old price charged 0-2 days)
    ("R8", "jacket", "endless_sale", True, 28, 149, dict(old_mult=1.5, charged_days=2)),
    ("R8", "hairdryer", "endless_sale", True, 20, 149, dict(old_mult=1.6, charged_days=0)),
    # stated % larger than real
    ("R5", "iron", "exaggerated_percent", True, 120, 133, dict(real=0.15, label=40)),
    ("R7", "sneakers", "exaggerated_percent", True, 110, 123, dict(real=0.10, label=30)),
    # agricultural: shows the pre-harvest price (>30 days old) as "old" -- exempt from the 30-day rule
    ("R5", "potato", "agri_exempt", False, 95, 110, {}),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    C.DATA_DIR.mkdir(exist_ok=True)

    # ---- businesses
    keys = [m[0] for m in MANUFACTURERS] + [w[0] for w in WHOLESALERS] + [r[0] for r in RETAILERS]
    stir = dict(zip(keys, rng.permutation(make_stirs(len(keys)))))
    biz = []
    for i, (k, name, _) in enumerate(MANUFACTURERS):
        biz.append((stir[k], name, "manufacturer", REGIONS[i % len(REGIONS)]))
    for i, (k, name) in enumerate(WHOLESALERS):
        biz.append((stir[k], name, "wholesaler", REGIONS[(i + 1) % len(REGIONS)]))
    for i, (k, name, _, _) in enumerate(RETAILERS):
        biz.append((stir[k], name, "retailer", REGIONS[i % len(REGIONS)]))
    businesses = pd.DataFrame(biz, columns=["stir", "name", "role", "region"])

    # ---- products
    od = open_data_prices()
    mxik_nums = rng.choice(10**8, size=len(PRODUCTS), replace=False)
    prod, base_cost, cat = [], {}, {}
    mxik = {}
    for (k, name, category, unit, col, fallback), num in zip(PRODUCTS, mxik_nums):
        shelf, src = fallback, "assumed"
        if col and _norm(col) in od:
            shelf, src = od[_norm(col)], "open_data:avg_prices_basic_goods 2026-02-12"
        cost = round(shelf / MARKUP / 10) * 10
        if k == "kettle":   # chosen so the wholesale price is ~100 000 net
            cost = 83_000
        base_cost[k], cat[k] = cost, category
        mxik[k] = f"999{num:08d}{rng.integers(0, 10**6):06d}"
        prod.append((mxik[k], name, category, unit, cost, src))
    products = pd.DataFrame(prod, columns=["mxik", "name", "category", "unit", "base_cost", "cost_source"])
    name_of = {p[0]: p[1] for p in PRODUCTS}
    mfr_of = {k: next(m[0] for m in MANUFACTURERS if cat[k] in m[2]) for k in base_cost}

    def mfr_cost(k: str, day: int) -> float:
        if k == "potato" and day < AGRI_SEASON_DAY:   # pre-harvest prices, then the harvest drop
            return base_cost[k] * AGRI_SEASON_MULT
        return base_cost[k] * (1 + SHOCK_PCT if k in ("sugar", "oil") and day >= SHOCK_DAY else 1)

    # ---- assortment: core food + random others + scenario products; every non-food item at >=3 shops
    assort = {}
    for r, *_ in RETAILERS:
        s = set(FOOD_CORE) | set(rng.choice(OTHER, 6, replace=False)) | set(rng.choice(NONFOOD, 5, replace=False))
        assort[r] = s
    for r, p, *_ in SCENARIOS:
        assort[r].add(p)
    for p in NONFOOD:
        while sum(p in a for a in assort.values()) < 3:
            assort[RETAILERS[rng.integers(len(RETAILERS))][0]].add(p)

    wh_of = {r: w for r, _, _, w in RETAILERS}
    m1 = {(w, p): rng.uniform(0.10, 0.30) for w, _ in WHOLESALERS for p in base_cost}
    m2 = {(r, p): rng.uniform(0.10, 0.30) for r in assort for p in sorted(assort[r])}

    def lam(p: str, price: float) -> float:
        return float(np.clip(400_000 / price, 0.9, 60))

    # ---- e-invoices wholesaler -> retailer, and sticky regular shelf prices
    inv = []
    inv_no = 0

    def add_inv(day, seller, buyer, p, qty, net):
        nonlocal inv_no
        inv_no += 1
        total_net = qty * net
        vat = round(total_net * C.VAT_RATE)
        inv.append((f"EF-2026-{inv_no:06d}", d(day), stir[seller], stir[buyer], mxik[p], name_of[p],
                    qty, net, int(C.VAT_RATE * 100), vat, total_net + vat))

    regular = {}
    wr_rows = []   # (day, w, r, p, qty, net) collected, then mfr->w derived
    for r in assort:
        w = wh_of[r]
        for p in sorted(assort[r]):
            reg = np.zeros(N_DAYS)
            cur, day = None, 0
            inv_days = []
            while day < N_DAYS:
                inv_days.append(day)
                day += int(rng.integers(7, 22))
            for j, day in enumerate(inv_days):
                nxt = inv_days[j + 1] if j + 1 < len(inv_days) else N_DAYS
                net = int(round(mfr_cost(p, day) * (1 + m1[w, p]) * (1 + rng.uniform(-0.01, 0.01)), -1))
                if r == "R4" and p == "kettle":
                    net = 100_000
                cand = rnd(net * (1 + C.VAT_RATE) * (1 + m2[r, p]))
                if cur is None or abs(cand / cur - 1) > STICKY:
                    cur = cand
                reg[day:nxt] = cur
                qty = int(rng.poisson(lam(p, cur) * (nxt - day) * 1.1)) + 1
                wr_rows.append((day, w, r, p, qty, net))
            regular[r, p] = reg

    # manufacturer -> wholesaler: every 1-3 weeks, covering what the wholesaler resells
    for w, _ in WHOLESALERS:
        sold = {}
        for day, ww, r, p, qty, net in wr_rows:
            if ww == w:
                sold.setdefault(p, []).append((day, qty))
        for p, items in sold.items():
            day = 0
            while day < N_DAYS:
                nxt = min(N_DAYS, day + int(rng.integers(7, 22)))
                need = sum(q for dd, q in items if day <= dd < nxt + 21)
                net = int(round(mfr_cost(p, day) * (1 + rng.uniform(-0.005, 0.005)), -1))
                add_inv(day, mfr_of[p], w, p, max(need, 1), net)
                day = nxt
    for day, w, r, p, qty, net in wr_rows:
        add_inv(day, w, r, p, qty, net)
    einvoices = pd.DataFrame(inv, columns=["invoice_id", "date", "seller_stir", "buyer_stir", "mxik",
                                           "product_name", "quantity", "unit_price", "vat_rate",
                                           "vat_amount", "total_with_vat"])
    einvoices = einvoices.sort_values(["date", "invoice_id"]).reset_index(drop=True)

    # ---- daily shelf state, then scenario overrides
    paid = {k: v.copy() for k, v in regular.items()}
    old = {k: np.full(N_DAYS, np.nan) for k in regular}
    label = {k: np.array([""] * N_DAYS, dtype=object) for k in regular}
    truth = []

    def promo(k, a, b, old_p, paid_p, lbl=None):
        for i in range(a, b + 1):
            old[k][i], paid[k][i] = old_p, paid_p
            label[k][i] = f"-{lbl if lbl is not None else round((old_p - paid_p) / old_p * 100)}%"

    for r, p, scen, fake, a, b, prm in SCENARIOS:
        k = (r, p)
        base = regular[k]
        if scen == "organizers_example":
            base[:] = prm["paid"]        # its regular shelf price is 150 000 all along
            paid[k][:] = prm["paid"]
            promo(k, a, b, prm["old"], prm["paid"])
        elif scen == "honest_discount":
            ref = base[a - 1]
            promo(k, a, b, ref, rnd(ref * (1 - prm["pct"])))
        elif scen == "inflated_old_price":
            ref = base[a - 1]
            promo(k, a, b, rnd(ref * prm["old_mult"]), rnd(ref * prm["paid_mult"]))
        elif scen == "agri_exempt":
            promo(k, a, b, base[0], base[a])
        elif scen == "stale_old_price":
            hi = rnd(base[0] * prm["high_mult"])
            paid[k][: prm["high_until"] + 1] = hi
            promo(k, a, b, hi, base[a])
        elif scen.startswith("pump"):
            pa = prm["promo_from"]
            pumped = rnd(base[a] * prm["pump_mult"])
            paid[k][a:pa] = pumped
            promo(k, pa, b, pumped, rnd(base[pa] * 0.99))
        elif scen == "endless_sale":
            o = rnd(base[a] * prm["old_mult"])
            cd = prm["charged_days"]
            paid[k][a - cd:a] = o
            promo(k, a, b, o, base[a])
        elif scen == "exaggerated_percent":
            ref = base[a - 1]
            promo(k, a, b, ref, rnd(ref * (1 - prm["real"])), lbl=prm["label"])
        truth.append((stir[r], mxik[p], d(a), d(b), scen, fake))
    for r in assort:
        for p in ("sugar", "oil"):
            if p in assort[r]:
                truth.append((stir[r], mxik[p], d(SHOCK_DAY), d(N_DAYS - 1), "market_cost_increase", False))
    demo_truth = pd.DataFrame(truth, columns=["retailer_stir", "mxik", "start", "end", "scenario", "is_fake"])

    # ---- receipts (daily aggregate per retailer x product)
    rec = []
    for (r, p), pr in paid.items():
        base = regular[r, p]
        for i in range(N_DAYS):
            price = float(pr[i])
            mult = 1.2 if DATES[i].weekday() >= 5 else 1.0
            mult *= min(1.0, (base[i] / price) ** 2)          # higher price -> fewer sales
            if not np.isnan(old[r, p][i]):
                mult *= 1.15 + 3 * max(0.0, (base[i] - price) / base[i])
            q = int(rng.poisson(lam(p, price) * mult))
            if q == 0:
                continue
            n_rec = q if price >= 50_000 else max(1, int(round(q / rng.uniform(1.3, 2.0))))
            total = int(q * price)
            o = old[r, p][i]
            rec.append((d(i), stir[r], mxik[p], n_rec, q, int(price),
                        "" if np.isnan(o) else int(o), "" if np.isnan(o) else int(o - price),
                        label[r, p][i], total, round(total * C.VAT_RATE / (1 + C.VAT_RATE))))
    receipts = pd.DataFrame(rec, columns=["date", "retailer_stir", "mxik", "receipts_count", "quantity",
                                          "price_paid", "old_price_shown", "discount_amount",
                                          "discount_label", "total_paid", "vat_amount"])

    # ---- write + report
    for df, path in [(businesses, C.BUSINESSES_CSV), (products, C.PRODUCTS_CSV), (einvoices, C.EINVOICES_CSV),
                     (receipts, C.RECEIPTS_CSV), (demo_truth, C.DEMO_TRUTH_CSV)]:
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"{path.relative_to(C.BASE_DIR)}: {len(df):,} rows")
    print(f"\nperiod {START} .. {END} ({N_DAYS} days), market cost increase on {d(SHOCK_DAY)}")
    print("roles:", businesses.role.value_counts().to_dict())
    print("cost calibrated from open data:", (products.cost_source != "assumed").sum(), "of", len(products))
    print("receipts on promo days:", (receipts.old_price_shown != "").sum())
    print("\nretailer personalities (generator only, not written to data):")
    for r, name, pers, w in RETAILERS:
        print(f"  {stir[r]}  {name:<26} {pers:<20} buys from {dict(WHOLESALERS)[w]}")
    print("\nscenarios:")
    print(demo_truth.groupby("scenario").agg(rows=("is_fake", "size"), fake=("is_fake", "sum")).to_string())

    # organizers' example check
    k_st, k_mx = stir["R4"], mxik["kettle"]
    ex_inv = einvoices[(einvoices.buyer_stir == k_st) & (einvoices.mxik == k_mx)]
    ex_rec = receipts[(receipts.retailer_stir == k_st) & (receipts.mxik == k_mx) & (receipts.old_price_shown != "")]
    print(f"\norganizers' example ({name_of['kettle']}, {dict((x[0], x[1]) for x in RETAILERS)['R4']}):")
    print("  e-invoice unit prices:", sorted(ex_inv.unit_price.unique()))
    print("  promo receipts:", ex_rec[["price_paid", "old_price_shown", "discount_label"]]
          .drop_duplicates().to_dict("records"), f"on {len(ex_rec)} days")


if __name__ == "__main__":
    main()
