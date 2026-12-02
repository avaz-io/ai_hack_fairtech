"""Step 4: evaluate engine.py against data/demo_truth.csv.

Unit = one truth row (retailer x product x scenario window).
- A truth row with a promo is "flagged" if an episode overlapping its window has level != ok.
- Each episode is matched to one overlapping truth row; a promo scenario wins over market_cost_increase,
  so a market_cost_increase row counts as flagged only if a flagged episode has no other explanation.
Episodes with no truth row are reported separately.
Run:  python evaluate.py
"""
from __future__ import annotations

import sys

import pandas as pd

import config as C
from engine import analyze


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    res = analyze()
    truth = pd.read_csv(C.DEMO_TRUTH_CSV, dtype={"retailer_stir": str, "mxik": str}, parse_dates=["start", "end"])
    res["start"], res["end"] = pd.to_datetime(res.start), pd.to_datetime(res.end)
    res["flagged"] = res.level != "ok"

    # match each episode to its best truth row (a promo scenario beats market_cost_increase)
    res["truth_idx"] = None
    for i, ep in res.iterrows():
        cand = truth[(truth.retailer_stir == ep.retailer_stir) & (truth.mxik == ep.mxik)
                     & (truth.start <= ep.end) & (truth.end >= ep.start)]
        if not cand.empty:
            cand = cand.assign(pri=(cand.scenario == "market_cost_increase").astype(int)).sort_values("pri")
            res.at[i, "truth_idx"] = cand.index[0]

    rows = []
    for ti, t in truth.iterrows():
        eps = res[res.truth_idx == ti]
        rows.append({**t.to_dict(), "episodes": len(eps), "flagged": bool(eps.flagged.any()),
                     "score": int(eps.score.max()) if len(eps) else 0,
                     "flag_kinds": ",".join(sorted({k for s in eps.flag_kinds for k in s.split(",") if k}))})
    ev = pd.DataFrame(rows)

    tp = int((ev.is_fake & ev.flagged).sum())
    fp = int((~ev.is_fake & ev.flagged).sum())
    fn = int((ev.is_fake & ~ev.flagged).sum())
    tn = int((~ev.is_fake & ~ev.flagged).sum())
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    print(f"truth rows: {len(ev)}  (fake {int(ev.is_fake.sum())}, not fake {int((~ev.is_fake).sum())})")
    print(f"episodes found: {len(res)}  flagged: {int(res.flagged.sum())}")
    print(f"TP {tp}  FP {fp}  FN {fn}  TN {tn}   precision {prec:.2f}  recall {rec:.2f}\n")

    per = ev.groupby("scenario").agg(rows=("is_fake", "size"), fake=("is_fake", "sum"),
                                     flagged=("flagged", "sum"), max_score=("score", "max"))
    per["correct"] = ev.assign(ok=ev.flagged == ev.is_fake).groupby("scenario").ok.sum()
    print(per.to_string(), "\n")

    print("flags per scenario:")
    for _, x in ev[ev.episodes > 0].iterrows():
        print(f"  {x.scenario:<20} fake={x.is_fake!s:<5} score={x.score:>3}  {x.flag_kinds or '-'}")

    misses = ev[ev.is_fake & ~ev.flagged]
    false_alarms = ev[~ev.is_fake & ev.flagged]
    orphans = res[res.truth_idx.isna()]
    print(f"\nmisses: {len(misses)}")
    for _, x in misses.iterrows():
        print(f"  {x.scenario} {x.retailer_stir} {x.mxik} {x.start.date()}..{x.end.date()} episodes={x.episodes}")
    print(f"false alarms: {len(false_alarms)}")
    for _, x in false_alarms.iterrows():
        print(f"  {x.scenario} {x.retailer_stir} {x.mxik} score={x.score} flags={x.flag_kinds}")
    print(f"episodes without a truth row: {len(orphans)}")
    for _, x in orphans.iterrows():
        print(f"  {x.retailer_name} {x.product_name} {x.start.date()} score={x.score} {x.flag_kinds}")
    fake_without_ep = ev[ev.is_fake & (ev.episodes == 0)]
    if len(fake_without_ep):
        print(f"fake truth rows with no promo episode found: {len(fake_without_ep)}")


if __name__ == "__main__":
    main()
