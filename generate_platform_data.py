"""Platform data generator (v2): one SIMULATED year of tax data with planted cases whose answers are known.
Every business is fictional and named "... (demo)"; STIRs are fake and start with 9. No personal data.

  py generate_platform_data.py                                   # full set -> data/platform  (~2.5M receipt-days)
  py generate_platform_data.py --small --out data/platform_small # quick set for tests
  py generate_platform_data.py --seed 8 --out data/platform_test # another world (different businesses)

Needs data/real/catalog.csv + calibration.json (python unify.py && python calibrate.py): real product names and
price levels from Alif Shop / OpenShop and real discount depths. Shops stay fictional.

Outputs (365 days ending 2026-12-01), see data/SCHEMA.md:
  businesses.csv          stir, name, role, region, size, shop_type, branches, has_business_account
  products.csv            mxik, name, category, unit, base_cost, cost_source, perishable, restricted
  einvoices.parquet       B2B e-invoices manufacturer -> wholesaler -> retailer (prices net of VAT)
  receipts.parquet        B2C fiscal receipts aggregated per retailer x product x day (prices incl. VAT 12%)
  promotions.csv          discount announcements: channel, text (uz/ru), claimed old/new price, %, currency, period
  demo_truth.csv          one row per planted case: scenario, label_class, legal_basis, is_fake (+ is_fake_clean)
  demo_truth_businesses.csv  hidden personality of each retailer (for checking ratings, never shown in the app)

label_class: violation (a rule of VM-75 / the Advertising Law is broken), suspected (187-22 3rd para: artificial
raise, legal under the 30-day rule; the inspector decides), clean, insufficient_data (receipts missing in the
30 days before: the 30-day rule cannot be checked; underlying_class keeps the planted answer).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from generate_demo_data import MARKUP, NAME_A, NAME_B, PRODUCTS, REGIONS, STICKY, VARIANTS, load_real, pick, rnd, rnd99

END = date(2026, 12, 1)
N_DAYS = 365
START = END - timedelta(days=N_DAYS - 1)
DATES = np.array([(START + timedelta(days=i)).isoformat() for i in range(N_DAYS)])
WEEKEND = np.array([1.2 if (START + timedelta(days=i)).weekday() >= 5 else 1.0 for i in range(N_DAYS)])
USD_UZS = 12_700          # assumed exchange rate for "$" announcements (only used to write the $ text)

TECH = {"elektronika", "maishiy texnika"}
GROCERY = {"oziq-ovqat", "meva-sabzavot", "gigiena", "alkogol", "tamaki"}
SELLS = {"electronics": TECH, "grocery": GROCERY, "hyper": TECH | GROCERY | {"kiyim"}}
EXTRA_PRODUCTS = [  # key, name, category, unit, shelf price (assumed), perishable, restricted
    ("bread", "Non (oq)", "oziq-ovqat", "dona", 4_000, True, ""),
    ("yogurt", "Qatiq 1 L", "oziq-ovqat", "dona", 12_000, True, ""),
    ("cheese", "Pishloq (qattiq)", "oziq-ovqat", "kg", 95_000, True, ""),
    ("tomato", "Pomidor", "meva-sabzavot", "kg", 12_000, True, ""),
    ("cucumber", "Bodring", "meva-sabzavot", "kg", 9_000, True, ""),
    ("apple", "Olma", "meva-sabzavot", "kg", 14_000, True, ""),
    ("beer", "Pivo 0.5 L", "alkogol", "dona", 11_000, False, "alcohol"),
    ("wine", "Vino quruq 0.75 L", "alkogol", "dona", 75_000, False, "alcohol"),
    ("vodka", "Aroq 0.5 L", "alkogol", "dona", 48_000, False, "alcohol"),
    ("cigarettes", "Sigaret (quti)", "tamaki", "dona", 18_000, False, "tobacco"),
    ("vape", "Elektron sigaret", "tamaki", "dona", 140_000, False, "tobacco"),
]
PERISHABLE = {"milk", "eggs", "butter", "beef", "chicken", "bread", "yogurt", "cheese", "tomato", "cucumber", "apple"}

SIZES = [("small", 0.55, (18, 32), (2, 5)), ("medium", 0.33, (45, 75), (4, 10)), ("chain", 0.12, (120, 180), (12, 30))]
PERSONALITIES = [("honest", 0.53), ("inflates_old_prices", 0.11), ("pumps_before_sales", 0.10),
                 ("endless_sales", 0.06), ("exaggerates", 0.07), ("usd_pricer", 0.05), ("restricted_goods", 0.08)]
CLEAN_TYPES = [("honest_discount", 0.42), ("honest_long", 0.09), ("honest_label_rounding", 0.09),
               ("honest_small_saving", 0.08), ("honest_after_raise", 0.07), ("cost_justified_raise", 0.08),
               ("expiring_clearance", 0.17)]
FAKE_TYPES = {
    "inflates_old_prices": [("inflated_old_price", 0.3), ("stale_old_price", 0.25), ("old_not_lowest", 0.45)],
    "pumps_before_sales": [("pump_then_discount", 0.55), ("raise_31_60_loophole", 0.45)],
    "endless_sales": [("endless_sale", 1.0)],
    "exaggerates": [("wrong_percent", 1.0)],
    "usd_pricer": [("usd_price", 1.0)],
    "restricted_goods": [("restricted_goods_promo", 1.0)],
}
CLASS = {s: "clean" for s, _ in CLEAN_TYPES} | {"agri_exempt": "clean", "raise_31_60_loophole": "suspected"}
LEGAL_BASIS = {
    "pump_then_discount": "VM-75 187-22 (2nd, 3rd para)", "raise_31_60_loophole": "VM-75 187-22 (3rd para)",
    "inflated_old_price": "VM-75 187-22 (2nd para), 187-25", "stale_old_price": "VM-75 187-22 (2nd para)",
    "old_not_lowest": "VM-75 187-22 (2nd para)", "endless_sale": "VM-75 187-22 (2nd para)",
    "wrong_percent": "VM-75 187-25", "usd_price": "Advertising Law OʻRQ-776 art. 16",
    "restricted_goods_promo": "VM-75 187-22 (1st para), 60-3 / 60-4 / 20-6",
    "agri_exempt": "VM-75 187-22 (2nd para): agricultural products exempt",
}
CHANNELS = [("website", 0.35), ("telegram", 0.30), ("price_tag", 0.25), ("pre_registration", 0.10)]
OFFENDER_PROMO_MULT = 1.6
GAPPY_SHARE = 0.04       # planted promotions whose 30 days before have (almost) no receipts


def rnd_vec(x: np.ndarray) -> np.ndarray:
    step = np.select([x < 10_000, x < 100_000, x < 1_000_000], [100, 500, 1_000], 10_000)
    return np.round(x / step) * step


def money(x: float) -> str:
    return f"{int(round(x)):,}".replace(",", " ")


class World:
    def __init__(self, seed: int, small: bool, real: dict, label_noise: float = 0.03, retailers: int | None = None):
        self.rng = np.random.default_rng(seed)
        self.seed, self.small, self.real, self.label_noise = seed, small, real, label_noise
        self.n_retail = retailers or (30 if small else 150)
        self.n_real = 100 if small else min(520, 40 + self.n_retail * 3)

    def emp(self, quantiles: dict, lo: float, hi: float, scale: float = 1.0) -> float:
        """Sample a real distribution (given by quantiles), clipped to the scenario's valid range."""
        if not quantiles:
            return float(self.rng.uniform(lo, hi))
        qs = sorted((float(k), float(v) * scale) for k, v in quantiles.items())
        x = float(np.interp(self.rng.uniform(qs[0][0], qs[-1][0]), [q for q, _ in qs], [v for _, v in qs]))
        return x if lo <= x <= hi else float(self.rng.uniform(lo, hi))

    def ri(self, lo: int, hi: int) -> int:
        return int(self.rng.integers(lo, hi + 1))

    # ------------------------------------------------------------ businesses + products
    def build(self) -> None:
        rng = self.rng
        n_m, n_w = (6, 6) if self.small else (18, 25)
        groups = ["food", "home", "tech"]
        self.manufacturers = [(f"M{i}", f"{NAME_A[(i * 5 + 3) % len(NAME_A)]} Ishlab Chiqarish {i + 1:02d} (demo)",
                               groups[i % 3]) for i in range(n_m)]
        self.wholesalers = [(f"W{i}", f"Ulgurji Markaz {i + 1:02d} (demo)") for i in range(n_w)]
        quota = [p for p, s in PERSONALITIES for _ in range(int(round(s * self.n_retail)))]
        pers = list(rng.permutation((quota + ["honest"] * self.n_retail)[:self.n_retail]))
        self.retailers = []
        for i in range(self.n_retail):
            size = pick(rng, [(s, sh) for s, sh, _, _ in SIZES])
            stype = ("hyper" if rng.random() < 0.6 else pick(rng, [("electronics", 0.5), ("grocery", 0.5)])) \
                if size == "chain" else pick(rng, [("electronics", 0.5), ("grocery", 0.5)])
            p = str(pers[i])
            if p == "restricted_goods" and stype == "electronics":
                stype = "grocery"
            if p == "usd_pricer" and stype == "grocery":
                stype = "electronics"
            a = NAME_A[rng.integers(len(NAME_A))]
            name = f"{a} Savdo Tarmog'i {i + 1:03d} (demo)" if size == "chain" else \
                f"{a} {NAME_B[rng.integers(len(NAME_B))]} {i + 1:03d} (demo)"
            branches = self.ri(5, 40) if size == "chain" else self.ri(2, 4) if size == "medium" else 1
            self.retailers.append(dict(key=f"R{i}", name=name, size=size, type=stype, pers=p, branches=branches,
                                       wh=f"W{rng.integers(n_w)}", account=bool(rng.random() < 0.3),
                                       region=REGIONS[rng.integers(len(REGIONS))]))
        keys = [m[0] for m in self.manufacturers] + [w[0] for w in self.wholesalers] + [r["key"] for r in self.retailers]
        stirs: set[str] = set()
        while len(stirs) < len(keys):
            stirs.add("9" + "".join(str(x) for x in rng.integers(0, 10, 8)))
        self.stir = dict(zip(keys, rng.permutation(sorted(stirs))))

        # products: real catalog (tech) + built-in groceries (+ variants) + alcohol / tobacco
        prods = []      # key, name, category, unit, cost, source, perishable, restricted
        c = self.real["catalog"]
        c = c[c.group.isin(TECH)]
        take = c.sample(n=min(len(c), self.n_real), random_state=self.seed, weights=np.where(c.has_old, 2.0, 1.0))
        for i, row in enumerate(take.itertuples()):
            prods.append((f"real{i}", str(row.name)[:90], row.group, "dona", float(row.price) / MARKUP,
                          f"real: {row.shop} {row.sku_id}", False, ""))
        builtin = [p for p in PRODUCTS if p[2] not in TECH]
        for k, name, cat, unit, _col, shelf in builtin:
            prods.append((k, name, cat, unit, shelf / MARKUP, "assumed", k in PERISHABLE, ""))
        for k, name, cat, unit, shelf, per, restr in EXTRA_PRODUCTS:
            prods.append((k, name, cat, unit, shelf / MARKUP, "assumed", per, restr))
        n_var = 12 if self.small else 45
        used = set()
        while n_var > 0:
            t = builtin[rng.integers(len(builtin))]
            v = VARIANTS[rng.integers(len(VARIANTS))]
            if (t[0], v) in used:
                continue
            used.add((t[0], v))
            prods.append((f"{t[0]}_{v.replace(' ', '')}", f"{t[1]} ({v})", t[2], t[3],
                          t[5] / MARKUP * rng.uniform(0.6, 1.6), "assumed (variant)", t[0] in PERISHABLE, ""))
            n_var -= 1
        nums = rng.choice(10**8, size=len(prods), replace=False)
        self.keys, self.cat, self.name_of, self.mxik, self.perish, self.restr, rows = [], {}, {}, {}, {}, {}, []
        self.base_cost = {}
        for (k, name, cat, unit, cost, src, per, restr), num in zip(prods, nums):
            cost = round(cost / 10) * 10
            self.keys.append(k)
            self.cat[k], self.name_of[k], self.perish[k], self.restr[k], self.base_cost[k] = cat, name, per, restr, cost
            self.mxik[k] = f"999{num:08d}{rng.integers(0, 10**6):06d}"
            rows.append((self.mxik[k], name, cat, unit, cost, src, per, restr))
        self.products = pd.DataFrame(rows, columns=["mxik", "name", "category", "unit", "base_cost", "cost_source",
                                                    "perishable", "restricted"])
        grp = {c: ("tech" if c in TECH else "home" if c in {"gigiena", "kiyim"} else "food") for c in self.cat.values()}
        by_g = {g: [m[0] for m in self.manufacturers if m[2] == g] for g in groups}
        self.mfr_of = {k: by_g[grp[self.cat[k]]][rng.integers(len(by_g[grp[self.cat[k]]]))] for k in self.keys}

        # manufacturer cost curves: market-wide cost increases, harvest season for agricultural products
        self.curve = {k: np.full(N_DAYS, float(self.base_cost[k])) for k in self.keys}
        agri = [k for k in self.keys if self.cat[k] == "meva-sabzavot"]
        nonagri = [k for k in self.keys if k not in agri]
        self.shocks = [(k, self.ri(40, 330), float(rng.uniform(0.10, 0.25)))
                       for k in rng.choice(nonagri, max(4, len(nonagri) // 12), replace=False)]
        for k, d, pct in self.shocks:
            self.curve[k][d:] *= 1 + pct
        self.season = {k: (self.ri(150, 230), float(rng.uniform(1.15, 1.35))) for k in agri}
        for k, (h, m) in self.season.items():
            self.curve[k][:h] *= m

        # assortment by shop type and size; every product sold by >= 3 retailers
        size_n = {s: rng_range for s, _, rng_range, _ in SIZES}
        self.assort = {}
        for r in self.retailers:
            pool = [k for k in self.keys if self.cat[k] in SELLS[r["type"]]]
            lo, hi = size_n[r["size"]]
            n = min(len(pool), self.ri(lo, hi))
            core = [k for k in ("sugar", "oil", "flour", "milk", "eggs", "bread") if k in pool]
            rest = [k for k in pool if k not in core]
            self.assort[r["key"]] = set(core) | set(rng.choice(rest, max(0, n - len(core)), replace=False))
        sellers = {k: [r["key"] for r in self.retailers if self.cat[k] in SELLS[r["type"]]] for k in self.keys}
        for k in self.keys:
            while sum(k in a for a in self.assort.values()) < min(3, len(sellers[k])):
                self.assort[sellers[k][rng.integers(len(sellers[k]))]].add(k)
        self.pairs = [(r["key"], p) for r in self.retailers for p in sorted(self.assort[r["key"]])]

    # ------------------------------------------------------------ planted cases (timing + parameters only)
    def sample_scenarios(self) -> None:
        rng, out = self.rng, []
        occupied: dict[tuple, list] = {}
        self.cost_raise = {}        # (r, p) -> (day, mult): purchase cost raised for this retailer (e-invoices)
        for r in self.retailers:
            prods = sorted(self.assort[r["key"]])
            n_promos = self.ri(*next(n for s, _, _, n in SIZES if s == r["size"]))
            if r["pers"] != "honest":                  # offenders run more promotions
                n_promos = int(n_promos * OFFENDER_PROMO_MULT) + 1
            for _ in range(n_promos):
                for _try in range(30):
                    pool = prods
                    if r["pers"] == "honest" or rng.random() < 0.45:
                        scen = pick(rng, CLEAN_TYPES)
                    else:
                        scen = pick(rng, FAKE_TYPES[r["pers"]])
                    agri = [p for p in prods if p in self.season]
                    if agri and rng.random() < 0.06:
                        scen = "agri_exempt"
                    if scen == "agri_exempt":
                        pool = agri
                    elif scen == "expiring_clearance":
                        pool = [p for p in prods if self.perish[p]]
                    elif scen == "restricted_goods_promo":
                        pool = [p for p in prods if self.restr[p]]
                    else:
                        pool = [p for p in prods if not self.restr[p] and p not in self.season]
                    if not pool:
                        continue
                    p = pool[rng.integers(len(pool))]
                    s = self.make(scen, p)
                    if s is None:
                        continue
                    a, b, prm = s
                    if any(a - 45 <= y and x <= b + 35 for x, y in occupied.get((r["key"], p), [])):
                        continue
                    occupied.setdefault((r["key"], p), []).append((a, b))
                    if scen == "cost_justified_raise":
                        self.cost_raise[r["key"], p] = (a, prm["cost_mult"])
                    out.append(dict(r=r["key"], p=p, scen=scen, a=a, b=b, prm=prm,
                                    gappy=bool(rng.random() < GAPPY_SHARE and scen != "endless_sale")))
                    break
        self.scenarios = out

    def make(self, scen: str, p: str):
        rng, ri = self.rng, self.ri
        dp, op = self.real.get("discount_pct", {}), self.real.get("old_over_price", {})
        if scen in ("honest_discount", "honest_long", "honest_label_rounding", "honest_small_saving",
                    "inflated_old_price", "wrong_percent", "usd_price", "restricted_goods_promo", "old_not_lowest"):
            dur = ri(30, 44) if scen == "honest_long" else ri(5, 20)
            a = ri(95, N_DAYS - dur - 1)
            prm = {
                "honest_discount": lambda: dict(pct=self.emp(dp, 0.05, 0.40, 0.01)),
                "usd_price": lambda: dict(pct=self.emp(dp, 0.05, 0.40, 0.01)),
                "restricted_goods_promo": lambda: dict(pct=rng.uniform(0.05, 0.25)),
                "honest_long": lambda: dict(pct=self.emp(dp, 0.05, 0.20, 0.01)),
                "honest_label_rounding": lambda: dict(pct=rng.uniform(0.08, 0.30), label_off=ri(1, 2) * int(rng.choice([-1, 1]))),
                "honest_small_saving": lambda: dict(pct=rng.uniform(0.03, 0.05)),
                "inflated_old_price": lambda: dict(old_mult=self.emp(op, 1.2, 1.7), paid_mult=rng.uniform(0.95, 1.02)),
                "wrong_percent": lambda: dict(real=rng.uniform(0.05, 0.20), extra=rng.uniform(6, 30)),
                "old_not_lowest": lambda: dict(dip=rng.uniform(0.85, 0.95), dip_len=ri(3, 10), gap=ri(3, 15),
                                               pct=rng.uniform(0.05, 0.15)),
            }[scen]()
            return a, a + dur - 1, prm
        if scen == "expiring_clearance":
            dur = ri(1, 3)
            a = ri(95, N_DAYS - dur - 1)
            return a, a + dur - 1, dict(pct=rng.uniform(0.30, 0.60))
        if scen == "honest_after_raise":           # small raise (no cost change), later a deeper cut: real saving
            L, dur = ri(31, 45), ri(5, 15)
            a = ri(60, N_DAYS - L - dur - 1)
            return a, a + L + dur - 1, dict(raise_=rng.uniform(0.05, 0.09), promo_from=a + L, pct=rng.uniform(0.12, 0.25))
        if scen == "cost_justified_raise":         # purchase cost rises (e-invoices), shelf follows, later small cut
            L, dur = ri(31, 60), ri(5, 15)
            a = ri(60, N_DAYS - L - dur - 1)
            return a, a + L + dur - 1, dict(cost_mult=rng.uniform(1.12, 1.25), promo_from=a + L, pct=rng.uniform(0.04, 0.09))
        if scen == "raise_31_60_loophole":         # raise without cost change held 31-60 days, cut back to ~old level
            L, dur = ri(31, 60), ri(5, 20)
            a = ri(60, N_DAYS - L - dur - 1)
            return a, a + L + dur - 1, dict(mult=rng.uniform(1.15, 1.40), promo_from=a + L, back=rng.uniform(0.97, 1.03))
        if scen == "pump_then_discount":           # Ishonch-style: 20 -> 30, then "-20%" = 24 (a 20% rise)
            L, dur = ri(7, 25), ri(7, 20)
            a = ri(70, N_DAYS - L - dur - 1)
            exact = rng.random() < 0.25
            return a, a + L + dur - 1, dict(mult=1.5 if exact else rng.uniform(1.3, 1.6), promo_from=a + L,
                                            pct=0.20 if exact else rng.uniform(0.15, 0.25))
        if scen == "stale_old_price":
            dur = ri(7, 20)
            a = ri(130, N_DAYS - dur - 1)
            return a, a + dur - 1, dict(high_mult=rng.uniform(1.10, 1.30), high_from=a - ri(70, 90), high_until=a - ri(35, 45))
        if scen == "endless_sale":
            dur = ri(45, 150)
            a = ri(60, N_DAYS - dur)
            return a, min(N_DAYS - 1, a + dur - 1), dict(old_mult=rng.uniform(1.3, 1.7), charged_days=ri(0, 3))
        if scen == "agri_exempt":
            h = self.season[p][0]
            dur = ri(7, 15)
            if h + 35 > N_DAYS - dur - 1:
                return None
            a = ri(h + 35, min(N_DAYS - dur - 1, h + 120))
            return a, a + dur - 1, dict(old_day=max(0, h - 5))
        raise ValueError(scen)

    # ------------------------------------------------------------ prices + purchases
    def build_prices(self) -> None:
        rng = self.rng
        wh = {r["key"]: r["wh"] for r in self.retailers}
        style = {r["key"]: ("99" if rng.random() < 0.3 else "step") for r in self.retailers}
        self.regular, wr = {}, []
        m1 = {}
        for r, p in self.pairs:
            w = wh[r]
            if (w, p) not in m1:
                m1[w, p] = rng.uniform(0.10, 0.30)
            m2 = rng.uniform(0.10, 0.30)
            shelf = rnd99 if style[r] == "99" else rnd
            cr = self.cost_raise.get((r, p))
            days, d = [], int(rng.integers(0, 7))
            days.append(0)
            while True:
                d += int(rng.integers(7, 22))
                if d >= N_DAYS:
                    break
                days.append(d)
            if cr and cr[0] not in days:               # a purchase on the day the cost goes up
                days = sorted(days + [cr[0]])
            reg, cur = np.zeros(N_DAYS), None
            for j, day in enumerate(days):
                nxt = days[j + 1] if j + 1 < len(days) else N_DAYS
                net = self.curve[p][day] * (1 + m1[w, p]) * (1 + rng.uniform(-0.01, 0.01))
                if cr and day >= cr[0]:
                    net *= cr[1]
                net = int(round(net, -1))
                cand = shelf(net * (1 + C.VAT_RATE) * (1 + m2))
                if cur is None or abs(cand / cur - 1) > STICKY:
                    cur = cand
                elif rng.random() < 0.05:
                    cur = shelf(cur * rng.uniform(0.94, 1.07))
                reg[day:nxt] = cur
                qty = int(rng.poisson(lam(cur) * (nxt - day) * 1.1)) + 1
                wr.append((day, w, r, p, qty, net))
            self.regular[r, p] = reg
        self.wr = pd.DataFrame(wr, columns=["day", "w", "r", "p", "qty", "net"])

    def build_invoices(self) -> pd.DataFrame:
        rng = self.rng
        wr = self.wr
        # wholesalers buy from manufacturers every 14 days what they sell in that period (+ stock)
        wm = wr.assign(period=wr.day // 14).groupby(["w", "p", "period"], as_index=False).qty.sum()
        wm["day"] = wm.period * 14
        wm["net"] = [int(round(self.curve[p][d] * (1 + rng.uniform(-0.005, 0.005)), -1)) for p, d in zip(wm.p, wm.day)]
        wm["seller"], wm["buyer"] = wm.p.map(self.mfr_of), wm.w
        rr = wr.assign(seller=wr.w, buyer=wr.r)
        inv = pd.concat([wm[["day", "seller", "buyer", "p", "qty", "net"]], rr[["day", "seller", "buyer", "p", "qty", "net"]]])
        total = inv.qty * inv.net
        vat = (total * C.VAT_RATE).round().astype(int)
        df = pd.DataFrame({"date": DATES[inv.day.to_numpy()], "seller_stir": inv.seller.map(self.stir).to_numpy(),
                           "buyer_stir": inv.buyer.map(self.stir).to_numpy(), "mxik": inv.p.map(self.mxik).to_numpy(),
                           "product_name": inv.p.map(self.name_of).to_numpy(), "quantity": inv.qty.to_numpy(),
                           "unit_price": inv.net.to_numpy(), "vat_rate": int(C.VAT_RATE * 100),
                           "vat_amount": vat.to_numpy(), "total_with_vat": (total + vat).to_numpy()})
        df = df.sort_values(["date", "seller_stir", "buyer_stir", "mxik"], kind="stable").reset_index(drop=True)
        df.insert(0, "invoice_id", [f"EF-{d[:4]}-{i + 1:07d}" for i, d in enumerate(df.date)])
        return df

    # ------------------------------------------------------------ apply planted cases
    def apply(self) -> pd.DataFrame:
        rng = self.rng
        self.paid = {k: v.copy() for k, v in self.regular.items()}
        self.old = {k: np.full(N_DAYS, np.nan) for k in self.regular}
        self.label = {k: np.full(N_DAYS, None, dtype=object) for k in self.regular}
        self.gap_windows, self.announced, truth = {}, [], []

        def promo(k, a, b, old_p, paid_p, lbl=None):
            old_p, paid_p = int(old_p), int(paid_p)
            if old_p <= paid_p:
                paid_p = old_p - (100 if old_p < 100_000 else 1_000 if old_p < 1_000_000 else 10_000)
            real = (old_p - paid_p) / old_p * 100
            shown = max(1, int(round(real if lbl is None else lbl)))
            self.old[k][a:b + 1], self.paid[k][a:b + 1] = old_p, paid_p
            self.label[k][a:b + 1] = f"-{shown}%"
            return old_p, paid_p, shown

        def min30(k, a):
            return self.paid[k][max(0, a - C.WINDOW_DAYS):a].min()

        for s in self.scenarios:
            r, p, scen, a, b, prm = s["r"], s["p"], s["scen"], s["a"], s["b"], s["prm"]
            k, base = (r, p), self.regular[r, p]
            pa = a
            if scen in ("honest_discount", "honest_long", "honest_small_saving", "honest_label_rounding",
                        "usd_price", "restricted_goods_promo", "expiring_clearance"):
                ref = min30(k, a)
                paid = rnd(ref * (1 - prm["pct"]))
                lbl = None
                if scen == "honest_label_rounding":
                    lbl = (ref - paid) / ref * 100 + prm["label_off"]
                res = promo(k, a, b, ref, paid, lbl)
            elif scen == "honest_after_raise":
                pa = prm["promo_from"]
                raised = rnd(base[a] * (1 + prm["raise_"]))
                self.paid[k][a:pa] = raised
                res = promo(k, pa, b, raised, rnd(base[a] * (1 + prm["raise_"]) * (1 - prm["pct"])))
            elif scen == "cost_justified_raise":
                pa = prm["promo_from"]
                ref = min30(k, pa)
                res = promo(k, pa, b, ref, rnd(ref * (1 - prm["pct"])))
            elif scen == "raise_31_60_loophole":
                pa = prm["promo_from"]
                raised = rnd(base[a] * prm["mult"])
                self.paid[k][a:pa] = raised
                res = promo(k, pa, b, raised, rnd(base[pa] * prm["back"]))
            elif scen == "pump_then_discount":
                pa = prm["promo_from"]
                raised = rnd(base[a] * prm["mult"])
                self.paid[k][a:pa] = raised
                res = promo(k, pa, b, raised, rnd(raised * (1 - prm["pct"])))
            elif scen == "inflated_old_price":
                ref = base[a - 1]
                res = promo(k, a, b, rnd(ref * prm["old_mult"]), rnd(ref * prm["paid_mult"]))
            elif scen == "stale_old_price":
                hi = rnd(base[prm["high_from"]] * prm["high_mult"])
                self.paid[k][prm["high_from"]:prm["high_until"] + 1] = hi
                res = promo(k, a, b, hi, base[a])
            elif scen == "old_not_lowest":
                d1 = a - prm["gap"]
                d0 = d1 - prm["dip_len"]
                self.paid[k][d0:d1] = rnd(base[d0] * prm["dip"])
                ref = base[a - 1]
                res = promo(k, a, b, ref, rnd(ref * (1 - prm["pct"])))
            elif scen == "wrong_percent":
                ref = min30(k, a)
                paid = rnd(ref * (1 - prm["real"]))
                res = promo(k, a, b, ref, paid, (ref - paid) / ref * 100 + prm["extra"])
            elif scen == "endless_sale":
                o = rnd(base[a] * prm["old_mult"])
                self.paid[k][max(0, a - prm["charged_days"]):a] = o
                res = promo(k, a, b, o, base[a])
            elif scen == "agri_exempt":
                res = promo(k, a, b, base[prm["old_day"]], base[a])
            else:
                raise ValueError(scen)
            cls = CLASS.get(scen, "violation")
            if s["gappy"]:
                self.gap_windows[k] = self.gap_windows.get(k, []) + [(max(0, pa - C.WINDOW_DAYS), pa)]
            pid = f"P-{len(truth) + 1:06d}"
            truth.append(dict(promo_id=pid, retailer_stir=self.stir[r], mxik=self.mxik[p], start=DATES[a], end=DATES[b],
                              promo_start=DATES[pa], scenario=scen,
                              label_class="insufficient_data" if s["gappy"] else cls, underlying_class=cls,
                              legal_basis=LEGAL_BASIS.get(scen, ""), gappy=s["gappy"],
                              is_fake=cls != "clean"))
            self.announced.append(dict(promo_id=pid, r=r, p=p, scen=scen, start=pa, end=b, old=res[0], new=res[1], pct=res[2]))
        for r in self.retailers:
            for sk, sd, _ in self.shocks:
                if sk in self.assort[r["key"]]:
                    truth.append(dict(promo_id="", retailer_stir=self.stir[r["key"]], mxik=self.mxik[sk], start=DATES[sd],
                                      end=DATES[-1], promo_start="", scenario="market_cost_increase", label_class="clean",
                                      underlying_class="clean", legal_basis="", gappy=False, is_fake=False))
        t = pd.DataFrame(truth)
        t["is_fake_clean"] = t.is_fake
        idx = t.index[t.scenario != "market_cost_increase"]
        flip = rng.choice(idx, int(round(self.label_noise * len(idx))), replace=False)
        t.loc[flip, "is_fake"] = ~t.loc[flip, "is_fake"]     # simulated inspector mistakes (training labels only)
        return t

    # ------------------------------------------------------------ receipts (vectorized per pair)
    def build_receipts(self) -> pd.DataFrame:
        rng = self.rng
        cols = {c: [] for c in ("day", "r", "p", "n_rec", "q", "price", "old", "label")}
        ridx = {r["key"]: i for i, r in enumerate(self.retailers)}
        pidx = {p: i for i, p in enumerate(self.keys)}
        for (r, p), paid in self.paid.items():
            base, old = self.regular[r, p], self.old[r, p]
            price = paid.astype(float).copy()
            promo = ~np.isnan(old)
            noise = ~promo & (rng.random(N_DAYS) < 0.04)
            if noise.any():
                price[noise] = rnd_vec(price[noise] * (1 + rng.normal(0, 0.015, noise.sum())))
            mult = WEEKEND * np.minimum(1.0, (base / price) ** 2)
            mult[promo] *= 1.15 + 3 * np.maximum(0.0, (base[promo] - price[promo]) / base[promo])
            q = rng.poisson(np.clip(400_000 / price, 0.9, 60) * mult)
            keep = q > 0
            for d0, d1 in self.gap_windows.get((r, p), []):     # POS not reporting: keep at most 4 days
                win = np.flatnonzero(keep[d0:d1]) + d0
                if len(win) > 4:
                    keep[rng.choice(win, len(win) - 4, replace=False)] = False
            d = np.flatnonzero(keep)
            qd, pd_ = q[d], price[d]
            n_rec = np.where(pd_ >= 50_000, qd, np.maximum(1, np.round(qd / rng.uniform(1.3, 2.0, len(d))))).astype(int)
            cols["day"].append(d)
            cols["r"].append(np.full(len(d), ridx[r]))
            cols["p"].append(np.full(len(d), pidx[p]))
            cols["n_rec"].append(n_rec)
            cols["q"].append(qd)
            cols["price"].append(pd_.astype(np.int64))
            cols["old"].append(old[d])
            cols["label"].append(self.label[r, p][d])
        a = {k: np.concatenate(v) for k, v in cols.items()}
        del cols
        # categorical text columns: millions of rows, few distinct values (keeps peak memory low)
        stirs = [self.stir[r["key"]] for r in self.retailers]
        mx = [self.mxik[p] for p in self.keys]
        total = a["q"] * a["price"]
        df = pd.DataFrame({"date": pd.Categorical.from_codes(a["day"], DATES),
                           "retailer_stir": pd.Categorical.from_codes(a["r"], stirs),
                           "mxik": pd.Categorical.from_codes(a["p"], mx),
                           "receipts_count": a["n_rec"], "quantity": a["q"], "price_paid": a["price"],
                           "old_price_shown": a["old"], "discount_amount": a["old"] - a["price"],
                           "discount_label": pd.Categorical(a["label"]), "total_paid": total,
                           "vat_amount": np.round(total * C.VAT_RATE / (1 + C.VAT_RATE)).astype(np.int64)})
        return df.sort_values(["date", "retailer_stir", "mxik"], kind="stable").reset_index(drop=True)

    # ------------------------------------------------------------ announcements
    def promotions(self) -> pd.DataFrame:
        rng, rows = self.rng, []
        for x in self.announced:
            r = next(rr for rr in self.retailers if rr["key"] == x["r"])
            ch = pick(rng, CHANNELS)
            lang = "ru" if rng.random() < 0.35 else "uz"
            name = self.name_of[x["p"]]
            s, e = START + timedelta(days=int(x["start"])), START + timedelta(days=int(x["end"]))
            cur = "USD" if x["scen"] == "usd_price" else "UZS"
            old, new = (round(x["old"] / USD_UZS), round(x["new"] / USD_UZS)) if cur == "USD" else (x["old"], x["new"])
            o, n = (f"${old}", f"${new}") if cur == "USD" else (f"{money(old)} so'm" if lang == "uz" else f"{money(old)} сум",
                                                               f"{money(new)} so'm" if lang == "uz" else f"{money(new)} сум")
            reason = "expiring" if x["scen"] == "expiring_clearance" else ""
            text = announcement(rng, ch, lang, name, o, n, x["pct"], s, e, reason)
            reg = ch == "pre_registration" or (r["size"] == "chain" and rng.random() < 0.3)
            rows.append(dict(promo_id=x["promo_id"], retailer_stir=self.stir[x["r"]], mxik=self.mxik[x["p"]],
                             product_name=name, channel=ch, lang=lang, text=text, claimed_old_price=old,
                             claimed_new_price=new, claimed_pct=x["pct"], currency=cur, start=s.isoformat(),
                             end=e.isoformat(), reason=reason, pre_registered=reg,
                             registered_on=(s - timedelta(days=self.ri(10, 20))).isoformat() if reg else ""))
        return pd.DataFrame(rows)

    def businesses(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        rows = [(self.stir[k], n, "manufacturer", REGIONS[i % len(REGIONS)], "", "", 1, False)
                for i, (k, n, _) in enumerate(self.manufacturers)]
        rows += [(self.stir[k], n, "wholesaler", REGIONS[(i + 3) % len(REGIONS)], "", "", 1, False)
                 for i, (k, n) in enumerate(self.wholesalers)]
        rows += [(self.stir[r["key"]], r["name"], "retailer", r["region"], r["size"], r["type"], r["branches"], r["account"])
                 for r in self.retailers]
        b = pd.DataFrame(rows, columns=["stir", "name", "role", "region", "size", "shop_type", "branches",
                                        "has_business_account"])
        hidden = pd.DataFrame([(self.stir[r["key"]], r["pers"]) for r in self.retailers], columns=["stir", "personality"])
        return b, hidden


def lam(price: float) -> float:
    return float(np.clip(400_000 / price, 0.9, 60))


def announcement(rng, channel, lang, name, old, new, pct, s, e, reason) -> str:
    """Announcement text in the styles seen in real shop posts (data/raw/telegram_shops)."""
    ds, de = s.strftime("%d.%m"), e.strftime("%d.%m.%Y")
    if channel == "price_tag":
        return f"{name}\n{old} → {new}  -{pct}%"
    if reason == "expiring":
        return (f"Yaroqlilik muddati yaqin! {name}: -{pct}%, endi {new}. Faqat {ds}–{de}." if lang == "uz" else
                f"Срок годности подходит к концу! {name}: -{pct}%, теперь {new}. Только {ds}–{de}.")
    uz = [f"🔥 {name}\nEski narx: {old}\nYangi narx: {new}\nAksiya {ds} dan {de} gacha",
          f"{name} — {pct}% CHEGIRMA! Endi atigi {new} (avval {old}). Aksiya {de} gacha amal qiladi.",
          f"⚡️ Super chegirma -{pct}%\n{name}\n{old} ➝ {new}\nMuddat: {ds}–{de}"]
    ru = [f"🔥 {name}\nСтарая цена: {old}\nНовая цена: {new}\nАкция с {ds} по {de}",
          f"Скидка -{pct}% на {name}! Было {old}, стало {new}. Акция до {de}.",
          f"⚡️ Суперскидка -{pct}%\n{name}\n{old} ➝ {new}\nСрок: {ds}–{de}"]
    t = (uz if lang == "uz" else ru)[rng.integers(3)]
    if channel == "pre_registration":
        t = ("[Aksiya oldindan ro'yxatdan o'tkazildi] " if lang == "uz" else "[Акция предварительно зарегистрирована] ") + t
    return t


def generate(seed: int, small: bool, out: Path, quiet: bool = False, retailers: int | None = None) -> dict:
    real = load_real()
    if real is None:
        sys.exit("data/real/catalog.csv or calibration.json missing: run py unify.py && py calibrate.py")
    w = World(seed, small, real, retailers=retailers)
    w.build()
    w.sample_scenarios()
    w.build_prices()
    einv = w.build_invoices()
    truth = w.apply()
    receipts = w.build_receipts()
    promos = w.promotions()
    biz, hidden = w.businesses()
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("receipts.csv", "einvoices.csv"):      # parquet wins in engine.read_table; drop old csv copies
        (out / stale).unlink(missing_ok=True)
    receipts.to_parquet(out / "receipts.parquet", index=False, compression="zstd")
    einv.to_parquet(out / "einvoices.parquet", index=False, compression="zstd")
    for name, df in {"businesses.csv": biz, "products.csv": w.products, "promotions.csv": promos,
                     "demo_truth.csv": truth, "demo_truth_businesses.csv": hidden}.items():
        df.to_csv(out / name, index=False, encoding="utf-8")
    meta = dict(generator="generate_platform_data.py", seed=seed, small=small, start=str(START), end=str(END),
                days=N_DAYS, simulated=True, rows={"receipts": len(receipts), "einvoices": len(einv),
                                                    "promotions": len(promos), "truth": len(truth)})
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    files = dict(receipts=receipts, einvoices=einv, promotions=promos, truth=truth, businesses=biz, products=w.products)
    if not quiet:
        report(w, files, out)
    return files


def report(w: World, f: dict, out: Path) -> None:
    sizes = {p.name: p.stat().st_size for p in out.iterdir() if p.is_file()}
    print(f"period {START} .. {END} ({N_DAYS} days) -> {out}  ({sum(sizes.values()) / 1e6:.1f} MB on disk)")
    for k, df in f.items():
        print(f"  {k:<11} {len(df):>10,} rows")
    b = f["businesses"]
    r = b[b.role == "retailer"]
    print("retailers by size:", r["size"].value_counts().to_dict(), "| by type:", r.shop_type.value_counts().to_dict())
    print("products by category:", w.products.category.value_counts().to_dict())
    print("shop x product pairs:", len(w.pairs), "| receipt-days on promotion:", int(f["receipts"].old_price_shown.notna().sum()))
    t = f["truth"]
    agg = t.groupby("scenario").agg(n=("scenario", "size"), label_class=("underlying_class", "first"),
                                    gappy=("gappy", "sum"), noisy_labels=("is_fake", lambda s: int((s != t.loc[s.index, "is_fake_clean"]).sum())))
    print(agg.sort_values("n", ascending=False).to_string())
    print("label_class:", t.label_class.value_counts().to_dict())
    print("channels:", f["promotions"].channel.value_counts().to_dict(), "| currency:", f["promotions"].currency.value_counts().to_dict())


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--small", action="store_true", help="30 retailers, ~170 products (for tests)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--retailers", type=int, default=None, help="number of retailers (default 150; --small 30)")
    a = ap.parse_args()
    generate(a.seed, a.small, a.out or (C.DATA_DIR / ("platform_small" if a.small else "platform")), retailers=a.retailers)


if __name__ == "__main__":
    main()
