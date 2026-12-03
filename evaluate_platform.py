"""Step-3 evaluation of the platform on the TEST world (businesses never seen in training) + real cases.

  py evaluate_platform.py                         # data/platform_test -> TESTING_RESULTS.md (+ printed)

1. Legal layer (deterministic): legal_status vs the planted label_class, per case type.
2. Manipulation model vs rule-only baseline: precision / recall per case type with Wilson 95% intervals.
3. Inspector queue: precision@top-50 / top-100 of the combined ranking.
4. Robustness: share of receipt days missing 0 .. 80% -> recall / precision of model and rules.
5. Real cases (data/real/real_cases.csv): what the platform says on sparse real observations.
All results are on SIMULATED data except part 5; they are signs for an inspector, never proof.
"""
from __future__ import annotations

import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import manip
from engine import analyze, load
from evaluate import match_truth

OK_STATUS = {"violation": {"violation"}, "suspected": {"suspected"},
             "clean": {"no_violation_found", "minor_deviation"}, "insufficient_data": {"insufficient_data"}}


def wilson(k: int, n: int) -> str:
    if n == 0:
        return "–"
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{p:.2f} [{max(0, c - h):.2f}–{min(1, c + h):.2f}]"


def run(d: Path, drop: float = 0.0, seed: int = 0) -> pd.DataFrame:
    data = load(d)
    if drop:
        rng = np.random.default_rng(seed)
        data["receipts"] = data["receipts"][rng.random(len(data["receipts"])) >= drop].reset_index(drop=True)
    res = analyze(data, models=None)
    truth = pd.read_csv(d / "demo_truth.csv", dtype={"retailer_stir": str, "mxik": str}, parse_dates=["start", "end"])
    res["ti"] = match_truth(res, truth)
    res = res[res.ti.notna()].reset_index(drop=True)
    tr = truth.loc[res.ti.astype(int)].reset_index(drop=True)
    model = manip.load()
    pr = manip.predict(model, manip.features(res, data))
    res = pd.concat([res, pr.reset_index(drop=True)], axis=1)
    res["scenario"], res["label_class"], res["underlying"] = tr.scenario, tr.label_class, tr.underlying_class
    res["manip_truth"] = tr.scenario.isin(manip.MANIP_SCENARIOS)
    res["model_flag"] = res.manip_p >= model["threshold"]
    res["rules_flag"] = res.rule_score >= 40
    res["legal_violation"] = res.legal_status == "violation"
    # inspector queue: a legal violation keeps its rule score; otherwise the model probability counts
    res["queue_score"] = np.maximum(np.where(res.legal_violation, res.rule_score, 0), 100 * res.manip_p)
    return res


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else C.DATA_DIR / "platform_test"
    t0 = time.time()
    res = run(d)
    md = [f"# Test results — `{d.name}` (SIMULATED, businesses not seen in training) + real cases", "",
          f"{len(res)} promotions with a planted answer. Model: `models/v2` (threshold {manip.load()['threshold']}). "
          "Intervals: Wilson 95%.", ""]

    # 1. legal layer
    ct = pd.crosstab(res.label_class, res.legal_status)
    per = []
    for sc, g in res.groupby("scenario"):
        cls = g.label_class.iloc[0] if g.label_class.nunique() == 1 else g.underlying.iloc[0]
        ok = g.apply(lambda r: r.legal_status in OK_STATUS[r.label_class], axis=1)
        per.append((sc, g.underlying.iloc[0], len(g), wilson(int(ok.sum()), len(g)),
                    ", ".join(f"{k} {v}" for k, v in g.legal_status.value_counts().items())))
    per = pd.DataFrame(per, columns=["scenario", "class", "cases", "legal status as expected", "statuses"]).set_index("scenario")
    v = res[res.label_class != "insufficient_data"]
    tp = int((v.legal_violation & (v.label_class == "violation")).sum())
    md += ["## 1. Legal layer (deterministic rules, cited points)", "",
           "Expected: violation → `violation`; suspected (31–60-day raise) → `suspected`; clean → `no_violation_found` or "
           "`minor_deviation` (old price ≤ 5% above the 30-day lowest: a short price dip, legally still a deviation); "
           "gappy history → `insufficient_data` (ask for the 30-day record, 187-23).", "",
           ct.to_markdown(), "",
           f"Legal `violation` status: precision {wilson(tp, int(v.legal_violation.sum()))}, "
           f"recall {wilson(tp, int((v.label_class == 'violation').sum()))}.", "", per.sort_values("class").to_markdown()]

    # 2. model vs rules per case type
    rows = []
    for sc, g in res.groupby("scenario"):
        pos = bool(g.manip_truth.iloc[0])
        k_m, k_r = int(g.model_flag.sum()), int(g.rules_flag.sum())
        rows.append((sc, "manipulation" if pos else "not manipulation", len(g),
                     wilson(k_m if pos else len(g) - k_m, len(g)), wilson(k_r if pos else len(g) - k_r, len(g))))
    pm = pd.DataFrame(rows, columns=["scenario", "truth", "cases", "model correct", "rules (score≥40) correct"]).set_index("scenario")
    def prf(flag):
        tp_ = int((res[flag] & res.manip_truth).sum())
        return (f"precision {wilson(tp_, int(res[flag].sum()))}, recall {wilson(tp_, int(res.manip_truth.sum()))}")
    md += ["", "## 2. Price-manipulation model vs rule-only baseline", "",
           f"- model: {prf('model_flag')}", f"- rules only (score ≥ 40): {prf('rules_flag')}", "",
           "Per case type (share handled correctly: flagged if manipulation, not flagged otherwise):", "",
           pm.sort_values("truth").to_markdown()]

    # 3. inspector queue
    tgt = res.underlying != "clean"
    q = []
    for name, col in [("combined (legal violation score, else model)", "queue_score"), ("model p", "manip_p"),
                      ("rule score", "rule_score")]:
        o = res.sort_values(col, ascending=False)
        q.append((name, round(tgt[o.index[:50]].mean(), 3), round(tgt[o.index[:100]].mean(), 3)))
    md += ["", "## 3. Inspector queue (top of the ranked list is a real case?)", "",
           "Target: any planted non-clean case (violation or suspected).", "",
           pd.DataFrame(q, columns=["ranking", "precision@50", "precision@100"]).set_index("ranking").to_markdown()]

    # 4. robustness to missing receipt days
    rob = []
    for drop in (0.0, 0.2, 0.4, 0.6, 0.8):
        r = res if drop == 0 else run(d, drop, seed=int(drop * 10))
        for name, col in (("model", "model_flag"), ("rules", "rules_flag")):
            tp_ = int((r[col] & r.manip_truth).sum())
            rob.append((f"{int(drop * 100)}%", name, round(tp_ / max(1, r.manip_truth.sum()), 3),
                        round(tp_ / max(1, r[col].sum()), 3),
                        round(float((r.legal_status == "insufficient_data").mean()), 3)))
        print(f"  robustness: {int(drop * 100)}% of receipt days dropped done", flush=True)
    rob = pd.DataFrame(rob, columns=["receipt days missing", "method", "recall", "precision", "share insufficient_data"])
    md += ["", "## 4. Robustness: receipt days missing at random", "",
           rob.pivot(index="receipt days missing", columns="method", values=["recall", "precision"]).to_markdown(), "",
           "Share of promotions the legal layer marks `insufficient_data`: " +
           ", ".join(f"{a} → {b}" for a, b in rob[rob.method == "model"][["receipt days missing", "share insufficient_data"]].values)]

    # 5. real cases
    real = pd.read_csv(C.DATA_DIR / "real" / "real_cases.csv")
    X = pd.DataFrame(np.nan, index=real.index, columns=manip.FEATURES)
    X["old_vs_min30"], X["sale_vs_min30"] = real.old_price / real.min30_observed, real.price / real.min30_observed
    X["coverage_days"], X["days"], X["is_agri"] = real.obs_in_window, 1, 0
    X["real_pct_vs_old"] = (real.old_price - real.price) / real.old_price * 100
    X["label_gap"] = real.claimed_pct - X.real_pct_vs_old
    p = manip.predict(manip.load(), X)
    status = np.where(real.obs_in_window >= C.MIN_WINDOW_COVERAGE, "check 30-day rule", "insufficient_data → request 187-23 record")
    out = real[["shop", "name", "date", "price", "old_price", "obs_in_window", "old_above_min30_pct"]].assign(
        platform_status=status, model_p=p.manip_p.round(2),
        top_reason=[r[0]["text"] if r else "" for r in p.manip_reasons])
    out["name"] = out.name.str[:45]
    md += ["", "## 5. Real cases (public prices of real shops — signs pending inspector check, NOT violations)", "",
           f"{len(real)} real promotions whose shown old price is above the lowest price we observed in the 30 days "
           "before (`calibrate.py`). Our observations are sparse (median 1 day per product), so:", "",
           out.to_markdown(index=False), "",
           "Reading: with fewer than 7 observed days the platform does not apply the 30-day rule; it asks the seller "
           "for the 30-day price record (187-23). The model sees only 4 of 29 features here, so its probability is "
           "weak evidence. Real receipts from soliq.uz would give the full 365-day history used in parts 1–4."]
    md += ["", f"_Evaluated in {time.time() - t0:.0f}s._"]
    (C.BASE_DIR / "TESTING_RESULTS.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
