"""Automated checks of the platform parts (no pytest needed):  py test_platform.py

Uses data/platform_small (py generate_platform_data.py --small) and models/v2 (py train_manip.py).
"""
from __future__ import annotations

import sys
import time
import traceback

import pandas as pd

import config as C

SMALL = C.DATA_DIR / "platform_small"
RESULTS: list[tuple[str, bool, str]] = []


def check(name: str):
    def deco(fn):
        t = time.time()
        try:
            detail = fn() or ""
            RESULTS.append((name, True, f"{detail} ({time.time() - t:.1f}s)"))
        except Exception as e:  # noqa: BLE001 - report every failing check
            RESULTS.append((name, False, f"{type(e).__name__}: {e}"))
            traceback.print_exc()
        return fn
    return deco


_res = {}


def analyzed():
    if not _res:
        from engine import analyze
        from evaluate import match_truth
        res = analyze(data_dir=SMALL, models=None)
        t = pd.read_csv(SMALL / "demo_truth.csv", dtype={"retailer_stir": str, "mxik": str}, parse_dates=["start", "end"])
        res["ti"] = match_truth(res, t)
        res = res[res.ti.notna()].reset_index(drop=True)
        res["scenario"] = t.loc[res.ti.astype(int), "scenario"].values
        res["label_class"] = t.loc[res.ti.astype(int), "label_class"].values
        _res["r"] = res
    return _res["r"]


@check("legal: planted violations get status 'violation' (>= 95%)")
def _():
    r = analyzed()
    v = r[r.label_class == "violation"]
    share = (v.legal_status == "violation").mean()
    assert share >= 0.95, share
    return f"{share:.2f} of {len(v)}"


@check("legal: agricultural products never get 'violation' from the 30-day rule")
def _():
    a = analyzed()
    a = a[a.scenario == "agri_exempt"]
    assert len(a) and not a.flag_kinds.str.contains("old_above_min30|old_never_charged").any()
    return f"{len(a)} cases"


@check("legal: $ announcements -> foreign_currency, alcohol/tobacco -> restricted_goods")
def _():
    r = analyzed()
    assert r[r.scenario == "usd_price"].flag_kinds.str.contains("foreign_currency").all()
    assert r[r.scenario == "restricted_goods_promo"].flag_kinds.str.contains("restricted_goods").all()
    assert not r[r.scenario == "honest_discount"].flag_kinds.str.contains("foreign_currency|restricted_goods").any()


@check("legal: every flag carries a legal role and basis; violations cite a point")
def _():
    for fl in analyzed()["flags"]:
        for f in fl:
            role, cites, basis = C.FLAG_LEGAL[f["kind"]]
            assert f["legal_role"] == role and f["legal_basis"] == basis
            assert role != "violation" or cites


@check("legal: gappy history -> insufficient_data (>= 70%)")
def _():
    r = analyzed()
    g = r[r.label_class == "insufficient_data"]
    share = (g.legal_status.isin(["insufficient_data", "suspected", "violation"])).mean()
    ins = (g.legal_status == "insufficient_data").mean()
    assert ins >= 0.7 or len(g) < 5, ins
    return f"insufficient {ins:.2f}, any status {share:.2f} of {len(g)}"


@check("model: loads, p in [0,1], SHAP reasons, beats rules on precision")
def _():
    import manip
    from engine import load
    m = manip.load()
    assert m is not None, "train first: py train_manip.py"
    r = analyzed()
    p = manip.predict(m, manip.features(r, load(SMALL)))
    assert p.manip_p.between(0, 1).all() and p.manip_reasons.map(lambda x: isinstance(x, list)).all()
    truth = r.scenario.isin(manip.MANIP_SCENARIOS)
    flag = p.manip_p >= m["threshold"]
    prec_m = (flag & truth).sum() / max(1, flag.sum())
    prec_r = ((r.rule_score >= 40) & truth).sum() / max(1, (r.rule_score >= 40).sum())
    assert prec_m > prec_r, (prec_m, prec_r)
    return f"precision model {prec_m:.2f} vs rules {prec_r:.2f}"


@check("reader (rules): typical posts and traps")
def _():
    from reader import read_rules
    a = read_rules("🔥 Samsung Galaxy A56 8/256\nEski narx: 5 499 000 so'm\nYangi narx: 4 699 000 so'm\n30.11 gacha", "2026-11-20")
    assert (a["old_price"], a["new_price"], a["currency"], a["end_date"]) == (5499000, 4699000, "UZS", "2026-11-30"), a
    b = read_rules("Barcha changyutgichlarga 40% gacha chegirma! Oyiga 199 000 so'mdan nasiyaga.", "2026-11-14")
    assert b["discount_pct"] == 40 and b["discount_upto"] and b["new_price"] is None, b
    c = read_rules("iPhone 16 128GB\n$999 → $849  -15%", "2026-10-01")
    assert c["currency"] == "USD" and c["new_price"] == 849, c


@check("rag: verbatim quote passes, invented quote is blocked, template letters pass the guard")
def _():
    import legal_rag as L
    ch = [c for c in L.chunks() if c["unit_id"] == "187-22" and c["doc_slug"] == "retail_rules_res75"]
    good = [{"doc_slug": "retail_rules_res75", "unit_id": "187-22", "quote": L.sentence(ch[0], "oxirgi 30 kundagi eng past narx")}]
    assert not L.check_citations(good, ch)
    assert L.check_citations([{"doc_slug": "retail_rules_res75", "unit_id": "187-22",
                               "quote": "Narx bir oy davomida o'zgarmasligi shart va bu qat'iy talab."}], ch)
    n = 0
    for fl in analyzed()["flags"]:
        if any(f["legal_role"] == "violation" for f in fl):
            d = L.draft_letter({"business": "X (demo)", "product": "Y", "start": "2026-01-01", "legal_status": "violation",
                                "flags": fl}, "ru", use_llm=False)
            assert d["guard"] == "passed" and d["citations"], d
            n += 1
            if n >= 20:
                break
    return f"{n} letters"


@check("matching: product names map back to their MXIK")
def _():
    from matching import Matcher
    p = pd.read_csv(SMALL / "products.csv", dtype={"mxik": str})
    m = Matcher(p)
    hits = sum(m.match(n, 1)[0][0] == x for n, x in zip(p.name, p.mxik))
    assert hits / len(p) >= 0.97, hits / len(p)
    return f"{hits}/{len(p)}"


@check("soliq mock: deterministic receipts, quantities add up to the daily totals, pagination")
def _():
    from soliq_mock import SoliqMock
    s = SoliqMock(SMALL)
    tin = pd.read_csv(SMALL / "businesses.csv", dtype=str).query("role == 'retailer'").stir.iloc[0]
    a, b = s.receipts(tin, "2026-11-01", "2026-11-03", 1, 500), s.receipts(tin, "2026-11-01", "2026-11-03", 1, 500)
    assert a == b and a["total"] > 0
    days = s.day_totals(tin, "2026-11-01", "2026-11-03")
    assert sum(it["quantity"] for r in s.expand(days) for it in r["items"]) == int(days.quantity.sum())
    p2 = s.receipts(tin, "2026-11-01", "2026-11-03", 2, 5)
    assert p2["page"] == 2 and len(p2["items"]) <= 5 and p2["total"] == a["total"]
    assert all(r["consumer_id"].startswith("C-") and r["seller_tin"].startswith("9") for r in a["items"])
    return f"{a['total']} receipts"


@check("i18n: every text in uz / ru / en")
def _():
    import i18n
    assert not i18n.check(), i18n.check()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print()
    for name, ok, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    fails = sum(not ok for _, ok, _ in RESULTS)
    print(f"\n{len(RESULTS) - fails}/{len(RESULTS)} checks passed")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
