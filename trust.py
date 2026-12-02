"""Step 5: business trust score (0-100) from the final combined risk of its promotions, with time decay.

  python trust.py [data_dir]     # ranking before / after time decay + check vs demo_truth.csv if present

trust = 100 x prod(1 - w * score/100) over the business's promotions with signs of a violation:
- score = the final combined risk from engine.analyze (rules + model; without models/ it equals the rule score);
- "signs" = level != ok and, with C.TRUST_NEEDS_RULE_FLAG, at least one rule fired. A risk from the model alone
  has no evidence the business could see or answer, so it is reported as model_only and not counted;
- w = time decay by the violation's age (days from the promotion's last day to as_of): 1 for
  C.TRUST_DECAY_FULL_DAYS, then linearly down to C.TRUST_DECAY_MIN_WEIGHT at C.TRUST_DECAY_END_DAYS, then flat.
No counted promotion -> 100; one recent at risk s -> 100 - s; two at 45 -> 30 (each takes its risk share of what
is left). Promotions without signs change nothing, so honest promotions cannot dilute a fake one. The trust level
mirrors the risk level of 100 - trust (C.trust_level). Businesses without promotions in the data are "not assessed".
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


def decay_weight(age_days) -> np.ndarray:
    """Weight of a violation by its age in days (C.TRUST_DECAY_*); ongoing promotions (age 0) count in full."""
    full, end, low = C.TRUST_DECAY_FULL_DAYS, C.TRUST_DECAY_END_DAYS, C.TRUST_DECAY_MIN_WEIGHT
    frac = np.clip((np.asarray(age_days, float) - full) / max(end - full, 1e-9), 0.0, 1.0)
    return 1.0 - (1.0 - low) * frac


def trust_scores(res: pd.DataFrame, businesses: pd.DataFrame, score_col: str = "score",
                 need_rule: bool | None = None, as_of=None, decay: bool = True) -> pd.DataFrame:
    """One row per business (businesses.csv plus any unknown seller in res), lowest trust first.

    res = engine.analyze(...). as_of = the analysis date, normally the data's last day (default: the latest
    promotion end in res). trust_score uses time decay unless decay=False; trust_no_decay never does.
    counted_promotions lists what lowered the score, largest effect first, with its age, decay weight, effective
    risk (weight x risk) and its share of the points lost (trust_points; they add up to 100 - trust_score).
    """
    as_of = pd.Timestamp(as_of) if as_of is not None else (pd.to_datetime(res.end).max() if len(res) else pd.NaT)
    info = businesses.drop_duplicates("stir").set_index("stir")
    groups = {k: g for k, g in res.groupby("retailer_stir")} if len(res) else {}
    rows = []
    for stir in dict.fromkeys([*businesses.stir, *groups]):
        g = groups.get(stir)
        row = {"stir": stir, **{c: info.at[stir, c] if stir in info.index and c in info else ""
                                for c in ("name", "role", "region")},
               "trust_score": np.nan, "trust_no_decay": np.nan, "trust_level": C.trust_level(None),
               "promotions": 0 if g is None else len(g), "counted": 0, **dict.fromkeys(COUNTED_LEVELS, 0),
               "model_only": 0, "worst_score": 0, "counted_promotions": []}
        if g is not None and len(g):
            signs = g[score_col].map(C.risk_level) != "ok"
            counted = counted_mask(g, score_col, need_rule)
            cg = list(g[counted].itertuples())
            s = np.array([getattr(e, score_col) for e in cg], float)
            age = np.array([(as_of - pd.Timestamp(e.end)).days for e in cg], float)
            w = decay_weight(age) if decay else np.ones(len(cg))
            eff = w * s
            trust = int(round(100 * float(np.prod(1 - eff / 100))))
            lost = (100 - trust) * eff / eff.sum() if eff.sum() > 0 else np.zeros(len(cg))  # shares add up
            items = []
            for i in np.lexsort((-s, -eff)):                 # largest effective risk first, then raw risk
                e = cg[i]
                items.append({"promotion_id": e.promotion_id, "mxik": e.mxik, "product_name": e.product_name,
                              "start": str(e.start), "end": str(e.end), "score": int(round(s[i])),
                              "level": C.risk_level(s[i]), "flag_kinds": e.flag_kinds, "age_days": int(age[i]),
                              "weight": round(float(w[i]), 3), "effective_score": round(float(eff[i]), 1),
                              "trust_points": round(float(lost[i]), 1)})
            row.update(trust_score=trust, trust_no_decay=int(round(100 * float(np.prod(1 - s / 100)))),
                       counted=len(items), model_only=int((signs & ~counted).sum()),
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


def print_counted(row) -> None:
    for x in row["counted_promotions"]:
        print(f"  {x['product_name']:<26} {x['start']}..{x['end']}  age {x['age_days']:>3} d  weight {x['weight']:.2f}"
              f"  risk {x['score']:>3} -> {x['effective_score']:>5.1f}  {-x['trust_points']:>6.1f} pts  {x['flag_kinds']}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else C.DATA_DIR
    data = load(d)
    biz, res, as_of = data["businesses"], analyze(data), data["receipts"].date.max()
    tr = trust_scores(res, biz, as_of=as_of)
    tr0 = trust_scores(res, biz, as_of=as_of, decay=False)
    print(f"trust as of {as_of.date()}; time decay: full weight for {C.TRUST_DECAY_FULL_DAYS} days after a promotion "
          f"ends, then linearly to {C.TRUST_DECAY_MIN_WEIGHT:.0%} at {C.TRUST_DECAY_END_DAYS} days\n")
    a = tr[tr.promotions > 0].copy()
    a["rank_after"] = np.arange(1, len(a) + 1)
    a["rank_before"] = a.stir.map({s: i + 1 for i, s in enumerate(tr0.stir)})
    a = a.rename(columns={"trust_no_decay": "trust_before", "trust_score": "trust_after", "trust_level": "level_after"})
    show = a[(a.trust_before < 100) | (a.trust_after < 100)]
    print(show[["rank_before", "rank_after", "trust_before", "trust_after", "level_after", "counted", "model_only",
                "worst_score", "name"]].to_string(index=False, float_format=lambda v: f"{v:.0f}"))
    print(f"+ {len(a) - len(show)} businesses at 100 before and after; "
          f"{int((tr.promotions == 0).sum())} not assessed (no promotions in the data)")
    print("trust levels before decay:", tr0.trust_level.value_counts().to_dict())
    print("trust levels after decay: ", tr.trust_level.value_counts().to_dict())

    low = tr.iloc[0]
    print(f"\nlowest trust: {low['name']} ({low.stir}), trust {low.trust_score:.0f}; what lowered it:")
    print_counted(low)
    for lang in i18n.LANGS:
        print(f"  [{lang}]", " | ".join(i18n.explain_trust(low, lang)))
    gain = a.trust_after - a.trust_before
    if (gain > 0).any():
        big = a.loc[gain.idxmax()]
        print(f"\nlargest change from decay: {big['name']}, trust {big.trust_before:.0f} -> {big.trust_after:.0f}:")
        print_counted(big)

    if (d / C.DEMO_TRUTH_CSV.name).exists():
        from evaluate import load_truth
        truth = load_truth(d)
        need = C.TRUST_NEEDS_RULE_FLAG
        name = lambda nr: "final score, " + ("rule flag required" if nr else "model-only counted too")  # noqa: E731
        variants = [(name(need) + ", decay (used)", tr), (name(need) + ", no decay", tr0),
                    (name(not need) + ", decay", trust_scores(res, biz, need_rule=not need, as_of=as_of))]
        if res.model_p.notna().any():
            variants.append(("rules only (no models), decay", trust_scores(analyze(data, models=None), biz,
                                                                           as_of=as_of)))
        print("\ncheck vs demo_truth.csv (a shop is dishonest if it has >= 1 fake promotion):")
        for label, t in variants:
            m = check(t, truth)
            print(f"  {label:<50} AUC {m['auc']:.3f} | honest shops {m['shops'] - m['dishonest']}: "
                  f"trust lowered {m['honest_lowered']} (min {m['honest_min']:.0f}) | dishonest {m['dishonest']}: "
                  f"low/very low {m['dishonest_low']} (max {m['dishonest_max']:.0f})")


if __name__ == "__main__":
    main()
