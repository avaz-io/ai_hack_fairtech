"""Generate SIMULATED retail data. Every business is fictional and named "... (demo)".

  python generate_demo_data.py                                       # demo set -> data/ (seed 2026, hand-made scenarios)
  python generate_demo_data.py --seed 1 --scale 5 --out data/train   # procedural TRAIN set (~40 retailers, ~60 products)
  python generate_demo_data.py --seed 2 --scale 5 --out data/test    # procedural TEST set (different businesses)
  python generate_demo_data.py --seed 3 --scale 12 --catalog real --out data/synth   # large set calibrated on REAL data
      (needs data/real/catalog.csv + calibration.json from `python unify.py && python calibrate.py`: real product
       names / price levels from Alif Shop + OpenShop, real discount depths; shops stay fictional "(demo)")

Outputs (150 days ending 2026-12-01) in the output folder:
  businesses.csv  stir, name, role, region
  products.csv    mxik, name, category, unit, base_cost, cost_source
  einvoices.csv   manufacturer -> wholesaler -> retailer purchases (prices net of VAT)
  receipts.csv    daily aggregated retail sales per retailer x product (prices incl. VAT)
  demo_truth.csv  retailer_stir, mxik, start, end, scenario, is_fake (+ is_fake_clean when label noise is used)

Price chain: manufacturer cost -> wholesaler +10-30% -> retailer +12% VAT +10-30%; shelf prices are sticky
(they follow cost changes of more than 5%). Procedural sets add realism: occasional repricing, day-to-day price
noise, "...900" rounding at some shops, honest promotions close to the rule thresholds (still within them), and ~3% label noise.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

END = date(2026, 12, 1)
N_DAYS = 150
START = END - timedelta(days=N_DAYS - 1)
DATES = [START + timedelta(days=i) for i in range(N_DAYS)]
STICKY = 0.05
MARKUP = 1.20 * (1 + C.VAT_RATE) * 1.20   # typical manufacturer cost -> shelf price ratio


def iso(i: int) -> str:
    return DATES[i].isoformat()


def rnd(x: float) -> int:
    """Round to a 'shelf' price step."""
    step = 100 if x < 10_000 else 500 if x < 100_000 else 1_000 if x < 1_000_000 else 10_000
    return int(round(x / step) * step)


def rnd99(x: float) -> int:
    """'...900' style shelf price used by some shops (14 900, 1 249 000)."""
    if x < 10_000:
        return rnd(x)
    step = 1_000 if x < 1_000_000 else 10_000
    return int(math.ceil(x / step) * step - step // 10)


REGIONS = ["Toshkent shahri", "Samarqand viloyati", "Farg'ona viloyati", "Buxoro viloyati", "Andijon viloyati",
           "Namangan viloyati", "Qashqadaryo viloyati", "Xorazm viloyati"]
GROUPS = {"food": {"oziq-ovqat", "meva-sabzavot"}, "home": {"gigiena", "kiyim"},
          "tech": {"maishiy texnika", "elektronika"}}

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
FOOD_CORE = ["sugar", "oil", "flour", "milk", "eggs"]
VARIANTS = ["ekonom", "premium", "katta qadoq", "kichik qadoq", "oilaviy", "mini", "maxi", "pro", "lite",
            "plus", "klassik", "yangi model"]

# ---------------------------------------------------------------- demo world (hand-made)
DEMO_MANUFACTURERS = [("M1", "Dala Non Zavodi (demo)", "food"), ("M2", "Toza Kimyo Ishlab Chiqarish (demo)", "home"),
                      ("M3", "Volt Texnika Zavodi (demo)", "tech")]
DEMO_WHOLESALERS = [("W1", "Ulgurji Markaz Sharq (demo)"), ("W2", "Ulgurji Markaz G'arb (demo)"),
                    ("W3", "Ulgurji Markaz Janub (demo)")]
DEMO_RETAILERS = [  # key, name, personality, wholesaler
    ("R1", "Lola Market (demo)", "honest", "W1"),
    ("R2", "Bahor Savdo (demo)", "honest", "W1"),
    ("R3", "Sadaf Do'koni (demo)", "honest", "W1"),
    ("R4", "Kamalak Market (demo)", "inflates_old_prices", "W2"),
    ("R5", "Quyosh Savdo (demo)", "inflates_old_prices", "W2"),
    ("R6", "Marvarid Market (demo)", "pumps_before_sales", "W3"),
    ("R7", "Zumrad Do'koni (demo)", "pumps_before_sales", "W3"),
    ("R8", "Yashil Bozorcha (demo)", "endless_sales", "W3"),
]
DEMO_SHOCKS = [("sugar", 80, 0.20), ("oil", 80, 0.20)]     # market-wide manufacturer cost increase
DEMO_SEASON = {"potato": (60, 1.30)}                       # pre-harvest cost multiplier until that day
# retailer, product, scenario, is_fake, first day, last day, params
DEMO_SCENARIOS = [
    ("R4", "kettle", "organizers_example", True, 100, 121, dict(old=200_000, paid=150_000)),
    ("R1", "tv", "honest_discount", False, 60, 74, dict(pct=0.15)),
    ("R1", "sugar", "honest_discount", False, 135, 144, dict(pct=0.10)),
    ("R2", "sneakers", "honest_discount", False, 50, 63, dict(pct=0.20)),
    ("R2", "vacuum", "honest_discount", False, 100, 113, dict(pct=0.12)),
    ("R3", "hairdryer", "honest_discount", False, 70, 79, dict(pct=0.10)),
    ("R3", "phone", "honest_discount", False, 110, 123, dict(pct=0.08)),
    ("R4", "milk", "honest_discount", False, 40, 46, dict(pct=0.10)),
    ("R6", "toothpaste", "honest_discount", False, 40, 50, dict(pct=0.15)),
    ("R4", "microwave", "inflated_old_price", True, 60, 80, dict(old_mult=1.35, paid_mult=0.98)),
    ("R5", "washer", "stale_old_price", True, 90, 110, dict(high_mult=1.15, high_from=0, high_until=49)),
    ("R6", "phone", "pump_short", True, 70, 100, dict(pump_mult=1.30, promo_from=84)),
    ("R7", "tv", "pump_long", True, 40, 95, dict(pump_mult=1.25, promo_from=76)),
    ("R8", "jacket", "endless_sale", True, 28, 149, dict(old_mult=1.5, charged_days=2)),
    ("R8", "hairdryer", "endless_sale", True, 20, 149, dict(old_mult=1.6, charged_days=0)),
    ("R5", "iron", "exaggerated_percent", True, 120, 133, dict(real=0.15, label=40)),
    ("R7", "sneakers", "exaggerated_percent", True, 110, 123, dict(real=0.10, label=30)),
    ("R5", "potato", "agri_exempt", False, 95, 110, dict(old_day=0)),
]

# ---------------------------------------------------------------- procedural world
NAME_A = ["Lola", "Bahor", "Sadaf", "Kamalak", "Quyosh", "Marvarid", "Zumrad", "Yashil", "Nur", "Oydin", "Gulshan",
          "Mezon", "Shams", "Durdona", "Anor", "Bodom", "Chinor", "Lochin", "Tulpor", "Sarvar", "Nilufar", "Olma"]
NAME_B = ["Market", "Savdo", "Do'koni", "Bozorcha", "Supermarket", "Savdo Uyi", "Minimarket"]
PERSONALITIES = [("honest", 0.50), ("inflates_old_prices", 0.15), ("pumps_before_sales", 0.15),
                 ("endless_sales", 0.10), ("exaggerates", 0.10)]
HONEST_TYPES = [("honest_discount", 0.50), ("honest_long", 0.15), ("honest_label_rounding", 0.15),
                ("honest_small_saving", 0.10), ("honest_after_raise", 0.10)]
FAKE_TYPES = {
    "inflates_old_prices": [("inflated_old_price", 0.4), ("inflated_subtle", 0.3), ("stale_old_price", 0.3)],
    "pumps_before_sales": [("pump_short", 0.4), ("pump_long", 0.35), ("pump_subtle", 0.25)],
    "endless_sales": [("endless_sale", 1.0)],
    "exaggerates": [("exaggerated_percent", 1.0)],
}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def open_data_prices() -> dict[str, float]:
    path = C.OPEN_DATA_DIR / "avg_prices_basic_goods.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    out = {}
    for col in df.columns:
        try:
            out[_norm(col)] = float(str(df.iloc[0][col]).replace(" ", "").replace(",", ""))
        except ValueError:
            pass
    return out


REAL_DIR = C.DATA_DIR / "real"


def load_real() -> dict | None:
    """Real catalog + calibration (data/real/, made by unify.py + calibrate.py)."""
    import json
    cat, cal = REAL_DIR / "catalog.csv", REAL_DIR / "calibration.json"
    if not (cat.exists() and cal.exists()):
        return None
    c = pd.read_csv(cat)
    c = c[c.price.between(20_000, 60_000_000)]
    cal = json.loads(cal.read_text(encoding="utf-8"))
    shops = cal.get("shops", {})
    best = max(shops.values(), key=lambda v: v.get("products", 0) * v.get("share_with_old_price", 0)) if shops else {}
    return dict(catalog=c, discount_pct=best.get("discount_pct", {}), old_over_price=best.get("old_over_price", {}),
                calibration=cal)


def pick(rng, items):
    names, probs = zip(*items)
    return names[rng.choice(len(names), p=np.array(probs) / sum(probs))]


class Gen:
    def __init__(self, seed: int, scale: int, procedural: bool, label_noise: float, real: dict | None = None):
        self.rng = np.random.default_rng(seed)
        self.seed, self.scale, self.proc, self.label_noise = seed, scale, procedural, label_noise
        self.real = real if procedural else None

    def emp(self, quantiles: dict, lo: float, hi: float, scale: float = 1.0) -> float:
        """Sample from a real distribution given by its quantiles, clipped to the scenario's valid range
        (so labels stay correct); uniform(lo, hi) when no real data."""
        if not self.real or not quantiles:
            return float(self.rng.uniform(lo, hi))
        qs = sorted((float(k), float(v) * scale) for k, v in quantiles.items())
        x = float(np.interp(self.rng.uniform(qs[0][0], qs[-1][0]), [q for q, _ in qs], [v for _, v in qs]))
        return x if lo <= x <= hi else float(self.rng.uniform(lo, hi))

    # ------------------------------------------------------------ world
    def stirs(self, n: int) -> list[str]:
        out: set[str] = set()
        prefix = f"9{self.seed % 10}" if self.proc else "9"
        while len(out) < n:
            out.add(prefix + "".join(str(x) for x in self.rng.integers(0, 10, 9 - len(prefix))))
        return list(self.rng.permutation(sorted(out)))

    def build_world(self) -> None:
        rng = self.rng
        if self.proc:
            n_m, n_w, n_r = 3 * max(1, math.ceil(self.scale / 2)), max(3, 2 * self.scale), 8 * self.scale
            groups = list(GROUPS)
            self.manufacturers = [(f"M{i + 1}", f"{NAME_A[(i * 7 + self.seed) % len(NAME_A)]} Ishlab Chiqarish "
                                   f"{self.seed}-{i + 1:02d} (demo)", groups[i % 3]) for i in range(n_m)]
            self.wholesalers = [(f"W{i + 1}", f"Ulgurji Markaz {self.seed}-{i + 1:02d} (demo)") for i in range(n_w)]
            quota = [p for p, share in PERSONALITIES for _ in range(int(round(share * n_r)))]
            quota = (quota + ["honest"] * n_r)[:n_r]
            pers = rng.permutation(quota)
            self.retailers = []
            for i in range(n_r):
                name = f"{NAME_A[rng.integers(len(NAME_A))]} {NAME_B[rng.integers(len(NAME_B))]} {self.seed}-{i + 1:02d} (demo)"
                self.retailers.append((f"R{i + 1}", name, str(pers[i]), f"W{rng.integers(n_w) + 1}"))
        else:
            self.manufacturers, self.wholesalers, self.retailers = DEMO_MANUFACTURERS, DEMO_WHOLESALERS, DEMO_RETAILERS
        keys = [m[0] for m in self.manufacturers] + [w[0] for w in self.wholesalers] + [r[0] for r in self.retailers]
        self.stir = dict(zip(keys, self.stirs(len(keys))))
        self.round_style = {r[0]: ("99" if self.proc and rng.random() < 0.3 else "step") for r in self.retailers}

        # products
        od = open_data_prices()
        prods = []
        for k, name, cat, unit, col, fallback in PRODUCTS:
            shelf, src = fallback, "assumed"
            if col and _norm(col) in od:
                shelf, src = od[_norm(col)], "open_data:avg_prices_basic_goods 2026-02-12"
            prods.append((k, name, cat, unit, shelf / MARKUP, src))
        if self.proc:
            if self.real:          # real products (names, categories, price levels) from Alif Shop / OpenShop
                c = self.real["catalog"]
                n_real = min(len(c), 12 * self.scale)
                take = c.sample(n=n_real, random_state=self.seed, weights=np.where(c.has_old, 2.0, 1.0))
                for i, row in enumerate(take.itertuples()):
                    prods.append((f"real{i}", str(row.name)[:90], row.group, "dona", float(row.price) / MARKUP,
                                  f"real: {row.shop} {row.sku_id}"))
            n_p = len(prods) + (4 if self.real else 8) * (self.scale - 1)
            used = set()
            while len(prods) < n_p:
                t = PRODUCTS[rng.integers(len(PRODUCTS))]
                v = VARIANTS[rng.integers(len(VARIANTS))]
                if (t[0], v) in used:
                    continue
                used.add((t[0], v))
                base = next(p for p in prods if p[0] == t[0])
                prods.append((f"{t[0]}_{_norm(v)}", f"{t[1]} ({v})", t[2], t[3],
                              base[4] * rng.uniform(0.6, 1.6), "assumed (variant)"))
        self.base_cost, self.cat, self.name_of, self.mxik, rows = {}, {}, {}, {}, []
        nums = self.rng.choice(10**8, size=len(prods), replace=False)
        for (k, name, cat, unit, cost, src), num in zip(prods, nums):
            cost = 83_000 if (k == "kettle" and not self.proc) else round(cost / 10) * 10
            self.base_cost[k], self.cat[k], self.name_of[k] = cost, cat, name
            self.mxik[k] = f"999{num:08d}{rng.integers(0, 10**6):06d}"
            rows.append((self.mxik[k], name, cat, unit, cost, src))
        self.products = pd.DataFrame(rows, columns=["mxik", "name", "category", "unit", "base_cost", "cost_source"])
        self.keys = [p[0] for p in prods]
        group_of_cat = {c: g for g, cs in GROUPS.items() for c in cs}
        by_group = {g: [m[0] for m in self.manufacturers if m[2] == g] for g in GROUPS}
        self.mfr_of = {k: by_group[group_of_cat[self.cat[k]]][rng.integers(len(by_group[group_of_cat[self.cat[k]]]))]
                       for k in self.keys}

        # market events
        agri = [k for k in self.keys if self.cat[k] == "meva-sabzavot"]
        if self.proc:
            nonagri = [k for k in self.keys if k not in agri]
            n_sh = max(2, self.scale)
            self.shocks = [(k, int(rng.integers(40, 121)), float(rng.uniform(0.10, 0.25)))
                           for k in rng.choice(nonagri, n_sh, replace=False)]
            self.season = {k: (int(rng.integers(45, 76)), float(rng.uniform(1.15, 1.35))) for k in agri}
        else:
            self.shocks, self.season = DEMO_SHOCKS, DEMO_SEASON

        # assortment
        nonfood = [k for k in self.keys if self.cat[k] in GROUPS["tech"] | {"kiyim"}]
        other = [k for k in self.keys if k not in FOOD_CORE and k not in nonfood]
        self.assort = {}
        for r, *_ in self.retailers:
            if self.proc:
                s = set(FOOD_CORE) | {k for k in self.keys if k not in FOOD_CORE and rng.random() < 0.35}
            else:
                s = set(FOOD_CORE) | set(rng.choice(other, 6, replace=False)) | set(rng.choice(nonfood, 5, replace=False))
            self.assort[r] = s
        if not self.proc:
            for r, p, *_ in DEMO_SCENARIOS:
                self.assort[r].add(p)
        for k in (self.keys if self.proc else nonfood):
            while sum(k in a for a in self.assort.values()) < 3:
                self.assort[self.retailers[rng.integers(len(self.retailers))][0]].add(k)

    def mfr_cost(self, k: str, day: int) -> float:
        c = self.base_cost[k]
        if k in self.season and day < self.season[k][0]:
            c *= self.season[k][1]
        for sk, sd, pct in self.shocks:
            if sk == k and day >= sd:
                c *= 1 + pct
        return c

    # ------------------------------------------------------------ invoices + sticky prices
    def build_prices(self) -> None:
        rng = self.rng
        wh_of = {r: w for r, _, _, w in self.retailers}
        m1 = {(w, p): rng.uniform(0.10, 0.30) for w, _ in self.wholesalers for p in self.keys}
        m2 = {(r, p): rng.uniform(0.10, 0.30) for r in self.assort for p in sorted(self.assort[r])}
        self.regular, self.wr_rows = {}, []
        for r in self.assort:
            w, style = wh_of[r], self.round_style[r]
            shelf = rnd99 if style == "99" else rnd
            for p in sorted(self.assort[r]):
                reg = np.zeros(N_DAYS)
                cur, day, inv_days = None, 0, []
                while day < N_DAYS:
                    inv_days.append(day)
                    day += int(rng.integers(7, 22))
                for j, day in enumerate(inv_days):
                    nxt = inv_days[j + 1] if j + 1 < len(inv_days) else N_DAYS
                    net = int(round(self.mfr_cost(p, day) * (1 + m1[w, p]) * (1 + rng.uniform(-0.01, 0.01)), -1))
                    if not self.proc and r == "R4" and p == "kettle":
                        net = 100_000
                    cand = shelf(net * (1 + C.VAT_RATE) * (1 + m2[r, p]))
                    if cur is None or abs(cand / cur - 1) > STICKY:
                        cur = cand
                    elif self.proc and rng.random() < 0.05:          # occasional repricing
                        cur = shelf(cur * rng.uniform(0.94, 1.07))
                    reg[day:nxt] = cur
                    qty = int(rng.poisson(self.lam(cur) * (nxt - day) * 1.1)) + 1
                    self.wr_rows.append((day, w, r, p, qty, net))
                self.regular[r, p] = reg

    @staticmethod
    def lam(price: float) -> float:
        return float(np.clip(400_000 / price, 0.9, 60))

    def build_invoices(self) -> pd.DataFrame:
        rng, inv = self.rng, []

        def add(day, seller, buyer, p, qty, net):
            total_net = qty * net
            vat = round(total_net * C.VAT_RATE)
            inv.append([iso(day), self.stir[seller], self.stir[buyer], self.mxik[p], self.name_of[p],
                        qty, net, int(C.VAT_RATE * 100), vat, total_net + vat])

        for w, _ in self.wholesalers:
            sold: dict[str, list] = {}
            for day, ww, r, p, qty, net in self.wr_rows:
                if ww == w:
                    sold.setdefault(p, []).append((day, qty))
            for p in sorted(sold):
                day = 0
                while day < N_DAYS:
                    nxt = min(N_DAYS, day + int(rng.integers(7, 22)))
                    need = sum(q for dd, q in sold[p] if day <= dd < nxt + 21)
                    net = int(round(self.mfr_cost(p, day) * (1 + rng.uniform(-0.005, 0.005)), -1))
                    add(day, self.mfr_of[p], w, p, max(need, 1), net)
                    day = nxt
        for day, w, r, p, qty, net in self.wr_rows:
            add(day, w, r, p, qty, net)
        df = pd.DataFrame(inv, columns=["date", "seller_stir", "buyer_stir", "mxik", "product_name", "quantity",
                                        "unit_price", "vat_rate", "vat_amount", "total_with_vat"])
        df = df.sort_values(["date", "seller_stir", "buyer_stir", "mxik"], kind="stable").reset_index(drop=True)
        df.insert(0, "invoice_id", [f"EF-2026-{i + 1:06d}" for i in range(len(df))])
        return df

    # ------------------------------------------------------------ scenarios
    def sample_scenarios(self) -> list[tuple]:
        rng, out = self.rng, []
        occupied: dict[tuple, list] = {}
        for r, _, pers, _ in self.retailers:
            prods = sorted(self.assort[r])
            agri = [p for p in prods if self.cat[p] == "meva-sabzavot" and p in self.season]
            nonagri = [p for p in prods if self.cat[p] != "meva-sabzavot"]
            for _ in range(int(rng.integers(3, 8))):
                for _try in range(25):
                    if agri and rng.random() < 0.08:
                        scen = "agri_exempt"
                    elif pers == "honest" or rng.random() < 0.5:
                        scen = pick(rng, HONEST_TYPES)
                    else:
                        scen = pick(rng, FAKE_TYPES[pers])
                    pool = agri if scen == "agri_exempt" else nonagri
                    p = pool[rng.integers(len(pool))]
                    s = self.make_scenario(scen, p)
                    if s is None:
                        continue
                    a, b, prm = s
                    lo, hi = a - 40, b + 35
                    if any(lo <= y and x <= hi for x, y in occupied.get((r, p), [])):
                        continue
                    occupied.setdefault((r, p), []).append((a, b))
                    fake = not (scen.startswith("honest") or scen == "agri_exempt")
                    out.append((r, p, scen, fake, a, b, prm))
                    break
        return out

    def make_scenario(self, scen: str, p: str):
        rng = self.rng

        def ri(lo, hi):
            return int(rng.integers(lo, hi + 1))

        if scen in ("honest_discount", "honest_label_rounding", "honest_small_saving", "inflated_old_price",
                    "inflated_subtle", "exaggerated_percent", "honest_long"):
            dur = ri(30, 44) if scen == "honest_long" else ri(5, 20)
            a = ri(35, N_DAYS - dur - 1)
            dp = self.real["discount_pct"] if self.real else {}
            op = self.real["old_over_price"] if self.real else {}
            prm = {"honest_discount": lambda: dict(pct=self.emp(dp, 0.05, 0.30, 0.01)),
                   "honest_long": lambda: dict(pct=self.emp(dp, 0.05, 0.20, 0.01)),
                   "honest_label_rounding": lambda: dict(pct=rng.uniform(0.08, 0.30),
                                                         label_off=ri(1, 2) * int(rng.choice([-1, 1]))),
                   "honest_small_saving": lambda: dict(pct=rng.uniform(0.03, 0.05)),
                   "inflated_old_price": lambda: dict(old_mult=self.emp(op, 1.2, 1.6), paid_mult=rng.uniform(0.95, 1.02)),
                   "inflated_subtle": lambda: dict(old_mult=rng.uniform(1.05, 1.12), paid_mult=rng.uniform(0.97, 1.0)),
                   "exaggerated_percent": lambda: dict(real=rng.uniform(0.05, 0.20), extra=rng.uniform(6, 30)),
                   }[scen]()
            return a, a + dur - 1, prm
        if scen == "honest_after_raise":
            raise_len, dur = ri(31, 45), ri(5, 15)
            a = ri(5, N_DAYS - raise_len - dur - 1)
            return a, a + raise_len + dur - 1, dict(raise_=rng.uniform(0.05, 0.09), promo_from=a + raise_len,
                                                    pct=rng.uniform(0.08, 0.20))
        if scen == "agri_exempt":
            sd = self.season[p][0]
            dur = ri(7, 15)
            if sd + 35 > N_DAYS - dur - 1:
                return None
            a = ri(sd + 35, N_DAYS - dur - 1)
            return a, a + dur - 1, dict(old_day=max(0, sd - 5))
        if scen == "stale_old_price":
            dur = ri(7, 20)
            a = ri(70, N_DAYS - dur - 1)
            hf, hu = max(0, a - 90), a - 35 - ri(0, 10)
            if hu - hf < 10:
                return None
            return a, a + dur - 1, dict(high_mult=rng.uniform(1.10, 1.30), high_from=hf, high_until=hu)
        if scen.startswith("pump"):
            plen = {"pump_short": ri(10, 25), "pump_long": ri(31, 45), "pump_subtle": ri(31, 40)}[scen]
            mult = rng.uniform(1.10, 1.15) if scen == "pump_subtle" else rng.uniform(1.15, 1.40)
            dur = ri(7, 20)
            lo = max(30, 60 - plen if scen == "pump_short" else 35)
            if lo > N_DAYS - plen - dur - 1:
                return None
            a = ri(lo, N_DAYS - plen - dur - 1)
            return a, a + plen + dur - 1, dict(pump_mult=mult, promo_from=a + plen)
        if scen == "endless_sale":
            dur = ri(45, 125)
            a = ri(10, max(10, N_DAYS - dur))
            return a, min(N_DAYS - 1, a + dur - 1), dict(old_mult=rng.uniform(1.3, 1.7), charged_days=ri(0, 3))
        raise ValueError(scen)

    def apply_scenarios(self, scenarios) -> pd.DataFrame:
        self.paid = {k: v.copy() for k, v in self.regular.items()}
        self.old = {k: np.full(N_DAYS, np.nan) for k in self.regular}
        self.label = {k: np.array([""] * N_DAYS, dtype=object) for k in self.regular}
        truth = []

        def promo(k, a, b, old_p, paid_p, lbl=None):
            old_p, paid_p = int(old_p), int(paid_p)
            if old_p <= paid_p:                     # rounding ate the discount: cut the sale price by one
                step = 100 if old_p < 100_000 else 1_000 if old_p < 1_000_000 else 10_000   # step, never
                paid_p = old_p - step                                                       # invent an old price
            real = round((old_p - paid_p) / old_p * 100)
            for i in range(a, b + 1):
                self.old[k][i], self.paid[k][i] = old_p, paid_p
                self.label[k][i] = f"-{real if lbl is None else max(1, int(round(lbl)))}%"

        for r, p, scen, fake, a, b, prm in scenarios:
            k = (r, p)
            base = self.regular[k]
            if scen == "organizers_example":
                base[:] = prm["paid"]
                self.paid[k][:] = prm["paid"]
                promo(k, a, b, prm["old"], prm["paid"])
            elif scen in ("honest_discount", "honest_long", "honest_small_saving", "honest_label_rounding"):
                ref = base[max(0, a - C.WINDOW_DAYS):a].min()
                paid = rnd(ref * (1 - prm["pct"]))
                lbl = None
                if scen == "honest_label_rounding":
                    lbl = (ref - paid) / ref * 100 + prm["label_off"]
                promo(k, a, b, ref, paid, lbl)
            elif scen == "honest_after_raise":
                pf = prm["promo_from"]
                raised = rnd(base[a] * (1 + prm["raise_"]))
                self.paid[k][a:pf] = raised
                promo(k, pf, b, raised, rnd(raised * (1 - prm["pct"])))
            elif scen in ("inflated_old_price", "inflated_subtle"):
                ref = base[a - 1]
                promo(k, a, b, rnd(ref * prm["old_mult"]), rnd(ref * prm["paid_mult"]))
            elif scen == "stale_old_price":
                hi = rnd(base[prm["high_from"]] * prm["high_mult"])
                self.paid[k][prm["high_from"]:prm["high_until"] + 1] = hi
                promo(k, a, b, hi, base[a])
            elif scen == "agri_exempt":
                promo(k, a, b, base[prm["old_day"]], base[a])
            elif scen.startswith("pump"):
                pf = prm["promo_from"]
                pumped = rnd(base[a] * prm["pump_mult"])
                self.paid[k][a:pf] = pumped
                promo(k, pf, b, pumped, rnd(base[pf] * 0.99))
            elif scen == "endless_sale":
                o = rnd(base[a] * prm["old_mult"])
                cd = prm["charged_days"]
                self.paid[k][max(0, a - cd):a] = o
                promo(k, a, b, o, base[a])
            elif scen == "exaggerated_percent":
                ref = base[a - 1]
                paid = rnd(ref * (1 - prm["real"]))
                lbl = prm.get("label")
                if lbl is None:
                    lbl = (ref - paid) / ref * 100 + prm["extra"]
                promo(k, a, b, ref, paid, lbl)
            else:
                raise ValueError(scen)
            truth.append((self.stir[r], self.mxik[p], iso(a), iso(b), scen, fake))
        for r in self.assort:
            for sk, sd, _ in self.shocks:
                if sk in self.assort[r]:
                    truth.append((self.stir[r], self.mxik[sk], iso(sd), iso(N_DAYS - 1), "market_cost_increase", False))
        t = pd.DataFrame(truth, columns=["retailer_stir", "mxik", "start", "end", "scenario", "is_fake"])
        if self.label_noise > 0:
            t["is_fake_clean"] = t.is_fake
            promo_idx = t.index[t.scenario != "market_cost_increase"]
            n = int(round(self.label_noise * len(promo_idx)))
            flip = self.rng.choice(promo_idx, n, replace=False)
            t.loc[flip, "is_fake"] = ~t.loc[flip, "is_fake"]
        return t

    # ------------------------------------------------------------ receipts
    def build_receipts(self) -> pd.DataFrame:
        rng, rec = self.rng, []
        for (r, p), pr in self.paid.items():
            base, old, lab = self.regular[r, p], self.old[r, p], self.label[r, p]
            for i in range(N_DAYS):
                price = float(pr[i])
                promo = not np.isnan(old[i])
                if self.proc and not promo and rng.random() < 0.04:     # day-to-day price noise
                    price = float(rnd(price * (1 + rng.normal(0, 0.015))))
                mult = 1.2 if DATES[i].weekday() >= 5 else 1.0
                mult *= min(1.0, (base[i] / price) ** 2)
                if promo:
                    mult *= 1.15 + 3 * max(0.0, (base[i] - price) / base[i])
                q = int(rng.poisson(self.lam(price) * mult))
                if q == 0:
                    continue
                n_rec = q if price >= 50_000 else max(1, int(round(q / rng.uniform(1.3, 2.0))))
                total = int(q * price)
                rec.append((iso(i), self.stir[r], self.mxik[p], n_rec, q, int(price),
                            int(old[i]) if promo else "", int(old[i] - price) if promo else "",
                            lab[i], total, round(total * C.VAT_RATE / (1 + C.VAT_RATE))))
        return pd.DataFrame(rec, columns=["date", "retailer_stir", "mxik", "receipts_count", "quantity",
                                          "price_paid", "old_price_shown", "discount_amount", "discount_label",
                                          "total_paid", "vat_amount"])

    def businesses(self) -> pd.DataFrame:
        rows = []
        for i, (k, name, _) in enumerate(self.manufacturers):
            rows.append((self.stir[k], name, "manufacturer", REGIONS[i % len(REGIONS)]))
        for i, (k, name) in enumerate(self.wholesalers):
            rows.append((self.stir[k], name, "wholesaler", REGIONS[(i + 1) % len(REGIONS)]))
        for i, (k, name, _, _) in enumerate(self.retailers):
            rows.append((self.stir[k], name, "retailer", REGIONS[i % len(REGIONS)]))
        return pd.DataFrame(rows, columns=["stir", "name", "role", "region"])


def generate(seed: int, scale: int, out: Path, procedural: bool, label_noise: float, quiet: bool = False,
             real: dict | None = None) -> dict:
    g = Gen(seed, scale, procedural, label_noise, real)
    g.build_world()
    g.build_prices()
    einvoices = g.build_invoices()
    scenarios = g.sample_scenarios() if procedural else DEMO_SCENARIOS
    truth = g.apply_scenarios(scenarios)
    receipts = g.build_receipts()
    businesses = g.businesses()
    out.mkdir(parents=True, exist_ok=True)
    files = {"businesses.csv": businesses, "products.csv": g.products, "einvoices.csv": einvoices,
             "receipts.csv": receipts, "demo_truth.csv": truth}
    for name, df in files.items():
        df.to_csv(out / name, index=False, encoding="utf-8")
    if not quiet:
        report(g, files, out)
    return files


def report(g: Gen, files: dict, out: Path) -> None:
    for name, df in files.items():
        print(f"{out / name}: {len(df):,} rows")
    b, t, r = files["businesses.csv"], files["demo_truth.csv"], files["receipts.csv"]
    print(f"\nperiod {START} .. {END} ({N_DAYS} days); roles {b.role.value_counts().to_dict()}; "
          f"products {len(files['products.csv'])}")
    print("market cost increases:", [(g.name_of[k], iso(d), f"+{p:.0%}") for k, d, p in g.shocks][:10])
    print("receipts on promo days:", (r.old_price_shown != "").sum())
    print("personalities:", pd.Series([x[2] for x in g.retailers]).value_counts().to_dict())
    if not g.proc:
        for k, name, pers, w in g.retailers:
            print(f"  {g.stir[k]}  {name:<26} {pers}")
    agg = t.groupby("scenario").agg(rows=("is_fake", "size"), fake=("is_fake", "sum"))
    if "is_fake_clean" in t:
        agg["fake_clean"] = t.groupby("scenario").is_fake_clean.sum()
        print(f"label noise: {(t.is_fake != t.is_fake_clean).sum()} flipped labels")
    print(agg.to_string())
    if not g.proc:
        e, rr = files["einvoices.csv"], files["receipts.csv"]
        st, mx = g.stir["R4"], g.mxik["kettle"]
        ex_r = rr[(rr.retailer_stir == st) & (rr.mxik == mx) & (rr.old_price_shown != "")]
        print("\norganizers' example: e-invoice unit prices",
              sorted(e[(e.buyer_stir == st) & (e.mxik == mx)].unit_price.unique().tolist()),
              "| promo receipts", ex_r[["price_paid", "old_price_shown", "discount_label"]].drop_duplicates()
              .to_dict("records"), f"on {len(ex_r)} days")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--scale", type=int, default=1, help="1 = hand-made demo set; >1 = procedural (8*scale retailers)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--label-noise", type=float, default=None, help="share of flipped labels (procedural default 0.03)")
    ap.add_argument("--catalog", choices=["builtin", "real"], default="builtin",
                    help="real = add real products + real discount depths from data/real/ (procedural only)")
    a = ap.parse_args()
    procedural = a.scale > 1
    noise = a.label_noise if a.label_noise is not None else (0.03 if procedural else 0.0)
    real = None
    if a.catalog == "real":
        real = load_real()
        if real is None:
            sys.exit("data/real/catalog.csv or calibration.json missing: run python unify.py && python calibrate.py")
        print(f"real catalog: {len(real['catalog'])} products; discount quantiles {real['discount_pct']}")
    generate(a.seed, a.scale, a.out or C.DATA_DIR, procedural, noise, real=real)


if __name__ == "__main__":
    main()
