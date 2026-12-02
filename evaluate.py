"""Evaluate engine.py against demo_truth.csv.

  python evaluate.py                  # demo data in data/, rules + models (if models/ exists)
  python evaluate.py data/test        # another data folder
  python evaluate.py data/test --rules-only

Unit = one truth row (retailer x product x scenario window).
- A truth row with a promo is "flagged" if an episode overlapping its window has level != ok.
- Each episode is matched to one overlapping truth row; a promo scenario wins over market_cost_increase,
  so a market_cost_increase row counts as flagged only if a flagged episode has no other explanation.
Episodes with no truth row are reported separately.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

import config as C
from engine import analyze


def load_truth(data_dir: Path | str | None = None) -> pd.DataFrame:
    d = Path(data_dir) if data_dir else C.DATA_DIR
    return pd.read_csv(d / C.DEMO_TRUTH_CSV.name, dtype={"retailer_stir": str, "mxik": str},
                       parse_dates=["start", "end"])


def match_truth(res: pd.DataFrame, truth: pd.DataFrame) -> pd.Series:
    """Index of the best overlapping truth row for each episode (None if none)."""
    start, end = pd.to_datetime(res.start), pd.to_datetime(res.end)
    out = []
    for i, ep in res.iterrows():
        cand = truth[(truth.retailer_stir == ep.retailer_stir) & (truth.mxik == ep.mxik)
                     & (truth.start <= end[i]) & (truth.end >= start[i])]
        if cand.empty:
            out.append(None)
            continue
        cand = cand.assign(pri=(cand.scenario == "market_cost_increase").astype(int)).sort_values("pri")
        out.append(cand.index[0])
    return pd.Series(out, index=res.index, dtype=object)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_dir = args[0] if args else None
    res = analyze(data_dir=data_dir, models=None if "--rules-only" in sys.argv else "auto")
    truth = load_truth(data_dir)
    res["flagged"] = res.level != "ok"
    res["truth_idx"] = match_truth(res, truth)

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

    if len(ev) <= 60:
        print("flags per scenario:")
        for _, x in ev[ev.episodes > 0].iterrows():
            print(f"  {x.scenario:<20} fake={x.is_fake!s:<5} score={x.score:>3}  {x.flag_kinds or '-'}")

    misses = ev[ev.is_fake & ~ev.flagged]
    false_alarms = ev[~ev.is_fake & ev.flagged]
    orphans = res[res.truth_idx.isna()]
    print(f"\nmisses: {len(misses)}")
    for _, x in misses.head(20).iterrows():
        print(f"  {x.scenario} {x.retailer_stir} {x.mxik} {x.start.date()}..{x.end.date()} episodes={x.episodes}")
    print(f"false alarms: {len(false_alarms)}")
    for _, x in false_alarms.head(20).iterrows():
        print(f"  {x.scenario} {x.retailer_stir} {x.mxik} score={x.score} flags={x.flag_kinds}")
    print(f"episodes without a truth row: {len(orphans)}")
    for _, x in orphans.head(20).iterrows():
        print(f"  {x.retailer_name} {x.product_name} {x.start} score={x.score} {x.flag_kinds}")


if __name__ == "__main__":
    main()
