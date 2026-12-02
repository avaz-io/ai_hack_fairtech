"""Step 5: business trust score (0-100) from the final combined risk of its promotions.

  python trust.py [data_dir]     # businesses ranked by trust (lowest first) + check vs demo_truth.csv if present

trust = 100 x prod(1 - score/100) over the business's promotions with signs of a violation:
- score = the final combined risk from engine.analyze (rules + model; without models/ it equals the rule score);
- "signs" = level != ok and, with C.TRUST_NEEDS_RULE_FLAG, at least one rule fired. A risk from the model alone
  has no evidence the business could see or answer, so it is reported as model_only and not counted.
No counted promotion -> 100; one at risk s -> 100 - s; two at 45 -> 30 (each takes its risk share of what is left).
Promotions without signs change nothing, so honest promotions cannot dilute a fake one. The trust level mirrors
the risk level of 100 - trust (C.trust_level). Businesses without promotions in the data are "not assessed".
Results are signs of a violation, never proof. Demo businesses are fictional.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
import i18n
from engine import analyze, load

COUNTED_LEVELS = ("critical", "serious", "warning")


def counted_mask(res: pd.DataFrame, score_col: str = "score", need_rule: bool | None = None) -> pd.Series:
    """Promotions that lower their business's trust score (aligned with res.index)."""
    need_rule = C.TRUST_NEEDS_RULE_FLAG if need_rule is None else need_rule
    signs = res[score_col].map(C.risk_level) != "ok"
    return signs & (res.flag_kinds != "") if need_rule else signs


def trust_scores(res: pd.DataFrame, businesses: pd.DataFrame, score_col: str = "score",
                 need_rule: bool | None = None) -> pd.DataFrame:
    """One row per business (businesses.csv plus any unknown seller in res), lowest trust first.

    res = engine.analyze(...). counted_promotions lists what lowered the score, highest risk first; the points
    lost (100 - trust) are split between them in proportion to their risk (trust_points).
    """
    info = businesses.drop_duplicates("stir").set_index("stir")
    groups = {k: g for k, g in res.groupby("retailer_stir")} if len(res) else {}
    rows = []
    for stir in dict.fromkeys([*businesses.stir, *groups]):
        g = groups.get(stir)
        row = {"stir": stir, **{c: info.at[stir, c] if stir in info.index and c in info else ""
                                for c in ("name", "role", "region")},
               "trust_score": np.nan, "trust_level": C.trust_level(None),
               "promotions": 0 if g is None else len(g), "counted": 0, **dict.fromkeys(COUNTED_LEVELS, 0),
               "model_only": 0, "worst_score": 0, "counted_promotions": []}
        if g is not None and len(g):
            signs = g[score_col].map(C.risk_level) != "ok"
            counted = counted_mask(g, score_col, need_rule)
            cg = g[counted].sort_values(score_col, ascending=False, kind="stable")
            s = cg[score_col].to_numpy(float)
            trust = int(round(100 * float(np.prod(1 - s / 100))))
            lost = (100 - trust) * s / s.sum() if len(s) else s    # split the shown loss, so the shares add up
            items = [{"mxik": e.mxik, "product_name": e.product_name, "start": str(e.start), "end": str(e.end),
                      "score": int(round(si)), "level": C.risk_level(si), "flag_kinds": e.flag_kinds,
                      "trust_points": round(float(p), 1)} for e, si, p in zip(cg.itertuples(), s, lost)]
            row.update(trust_score=trust, counted=len(items), model_only=int((signs & ~counted).sum()),
                       worst_score=max((x["score"] for x in items), default=0), counted_promotions=items,
                       **{lv: sum(x["level"] == lv for x in items) for lv in COUNTED_LEVELS})
            row["trust_level"] = C.trust_level(row["trust_score"])
        rows.append(row)
    out = pd.DataFrame(rows)
    return out.sort_values(["trust_score", "counted", "worst_score"], ascending=[True, False, False],
                           na_position="last", kind="stable").reset_index(drop=True)


def check(tr: pd.DataFrame, truth: pd.DataFrame) -> dict:
    """Business-level check: a shop is dishonest if it has >= 1 fake promotion in truth (clean labels if present)."""
    from sklearn.metrics import roc_auc_score
    lab = "is_fake_clean" if "is_fake_clean" in truth else "is_fake"
    bad = set(truth.loc[truth[lab].astype(bool), "retailer_stir"])
    a = tr[tr.promotions > 0]
    y = a.stir.isin(bad).to_numpy()
    hon, dis = a.trust_score[~y], a.trust_score[y]
    return {"shops": len(a), "dishonest": int(y.sum()),
            "auc": float(roc_auc_score(y, -a.trust_score)) if 0 < y.sum() < len(a) else float("nan"),
            "honest_lowered": int((hon < 100).sum()), "honest_min": hon.min(),
            "dishonest_low": int(dis.map(C.trust_level).isin(["low", "very_low"]).sum()), "dishonest_max": dis.max()}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else C.DATA_DIR
    data = load(d)
    res = analyze(data)
    tr = trust_scores(res, data["businesses"])
    cols = ["trust_score", "trust_level", "promotions", "counted", *COUNTED_LEVELS, "model_only", "worst_score",
            "name", "role"]
    print(tr[cols].head(40).to_string(index=False, na_rep="-", float_format=lambda v: f"{v:.0f}"))
    print("\ntrust levels:", tr.trust_level.value_counts().to_dict())

    low = tr.iloc[0]
    print(f"\nlowest trust: {low['name']} ({low.stir}), trust {low.trust_score:.0f}; what lowered it:")
    for x in low.counted_promotions:
        print(f"  {x['product_name']:<26} {x['start']}..{x['end']}  risk {x['score']:>3} {x['level']:<8} "
              f"{-x['trust_points']:>6.1f} pts  {x['flag_kinds']}")
    for lang in i18n.LANGS:
        print(f"  [{lang}]", " | ".join(i18n.explain_trust(low, lang)))

    if (d / C.DEMO_TRUTH_CSV.name).exists():
        from evaluate import load_truth
        truth = load_truth(d)
        name = lambda need: "final score, " + ("rule flag required" if need else "model-only counted too")  # noqa: E731
        variants = [(name(C.TRUST_NEEDS_RULE_FLAG) + " (used)", tr),
                    (name(not C.TRUST_NEEDS_RULE_FLAG), trust_scores(res, data["businesses"],
                                                                     need_rule=not C.TRUST_NEEDS_RULE_FLAG))]
        if res.model_p.notna().any():
            variants.append(("rules only (no models)", trust_scores(analyze(data, models=None), data["businesses"])))
        print("\ncheck vs demo_truth.csv (a shop is dishonest if it has >= 1 fake promotion):")
        for label, t in variants:
            m = check(t, truth)
            print(f"  {label:<46} AUC {m['auc']:.3f} | honest shops {m['shops'] - m['dishonest']}: "
                  f"trust lowered {m['honest_lowered']} (min {m['honest_min']:.0f}) | dishonest {m['dishonest']}: "
                  f"low/very low {m['dishonest_low']} (max {m['dishonest_max']:.0f})")


if __name__ == "__main__":
    main()
