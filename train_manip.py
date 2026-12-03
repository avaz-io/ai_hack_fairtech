"""Train the price-manipulation model (manip.py) and monitor training.

  py train_manip.py                                  # train on data/platform, test on data/platform_test
  py train_manip.py --train data/platform --test data/platform_test --degraded 2

Rows: one per promotion found by the engine, labelled by the planted answer (demo_truth.csv) on the FULL
history. The training world is used three times: full history + `--degraded` copies with gaps (random receipt
days missing), so the model also works on gappy histories. Training labels include the ~3% simulated
inspector mistakes (is_fake vs is_fake_clean); evaluation always uses the clean answers. Inspector decisions in
data/labels/inspector_decisions.csv (promotion_id, decision approve|reject) override labels when present.

CV: GroupKFold by business (5 folds), early stopping; every iteration's train/valid log-loss and AUC are
written to models/v2/training_log.csv and drawn in models/v2/training_curves.svg. Outputs in models/v2/:
manip_lgbm.txt, meta.json, training_log.csv, training_curves.svg, shap_importance.csv, report.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import config as C
import manip
from engine import analyze, load
from evaluate import match_truth

PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=20, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=7)
MAX_ROUNDS, EARLY_STOP = 3000, 150
DECISIONS = C.DATA_DIR / "labels" / "inspector_decisions.csv"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def degrade(receipts: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Gappy history: in 60% of shop x product pairs drop 20-70% of the receipt days."""
    rng = np.random.default_rng(seed)
    pair = receipts.retailer_stir.astype(str) + "|" + receipts.mxik.astype(str)
    codes, uniq = pd.factorize(pair)
    rate = np.where(rng.random(len(uniq)) < 0.6, rng.uniform(0.2, 0.7, len(uniq)), 0.0)
    return receipts[rng.random(len(receipts)) >= rate[codes]].reset_index(drop=True)


def dataset(d: Path, copy: str, seed: int | None = None) -> pd.DataFrame:
    t0 = time.time()
    data = load(d)
    if seed is not None:
        data["receipts"] = degrade(data["receipts"], seed)
    res = analyze(data, models=None)
    truth = pd.read_csv(d / "demo_truth.csv", dtype={"retailer_stir": str, "mxik": str}, parse_dates=["start", "end"])
    res["ti"] = match_truth(res, truth)
    res = res[res.ti.notna()].copy()
    tr = truth.loc[res.ti.astype(int)].reset_index(drop=True)
    res = res.reset_index(drop=True)
    X = manip.features(res, data)
    y = tr.scenario.isin(manip.MANIP_SCENARIOS).to_numpy()
    flipped = (tr.is_fake != tr.is_fake_clean).to_numpy() if "is_fake_clean" in tr else np.zeros(len(tr), bool)
    out = X.assign(y=y.astype(int), y_train=(y ^ flipped).astype(int), scenario=tr.scenario.values,
                   label_class=tr.label_class.values, gappy=tr.gappy.values if "gappy" in tr else False,
                   group=res.retailer_stir.values, promotion_id=res.promotion_id.values, copy=copy,
                   rule_score=res.rule_score.values, legal_status=res.legal_status.values)
    if DECISIONS.exists():
        dec = pd.read_csv(DECISIONS, dtype=str).set_index("promotion_id").decision
        hit = out.promotion_id.map(dec)
        out.loc[hit == "approve", "y_train"], out.loc[hit == "reject", "y_train"] = 1, 0
        log(f"  inspector decisions applied: {int(hit.notna().sum())}")
    log(f"{d.name} [{copy}]: {len(out)} promotions, {int(out.y.sum())} manipulation, "
        f"receipt rows {len(data['receipts']):,} ({time.time() - t0:.0f}s)")
    return out


def svg_curves(logdf: pd.DataFrame, path: Path) -> None:
    """Inline SVG: mean train / valid log-loss per iteration over the CV folds (no plotting libraries)."""
    m = logdf.groupby("iteration")[["train_logloss", "valid_logloss", "valid_auc"]].mean()
    W, H, P = 640, 300, 40
    x = lambda i: P + (W - 2 * P) * i / max(1, m.index.max())  # noqa: E731
    lo, hi = float(m[["train_logloss", "valid_logloss"]].min().min()), float(m[["train_logloss", "valid_logloss"]].max().max())
    y = lambda v: H - P - (H - 2 * P) * (v - lo) / max(1e-9, hi - lo)  # noqa: E731
    line = lambda col, color: '<polyline fill="none" stroke="%s" stroke-width="2" points="%s"/>' % (  # noqa: E731
        color, " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in m[col].items()))
    best = int(logdf.groupby("fold").best_iteration.first().mean())
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" font-family="sans-serif" font-size="12">',
           f'<rect width="{W}" height="{H}" fill="white"/>', line("train_logloss", "#2563eb"), line("valid_logloss", "#dc2626"),
           f'<line x1="{x(best):.1f}" x2="{x(best):.1f}" y1="{P}" y2="{H - P}" stroke="#6b7280" stroke-dasharray="4"/>',
           f'<text x="{P}" y="20">Training curves (mean of 5 folds): log-loss per iteration</text>',
           f'<text x="{W - 230}" y="40" fill="#2563eb">train</text><text x="{W - 180}" y="40" fill="#dc2626">valid</text>',
           f'<text x="{x(best) + 4:.1f}" y="{H - P - 6}" fill="#6b7280">mean best iteration {best}</text>',
           f'<text x="{P}" y="{H - 10}">iteration 0 … {m.index.max()}   ·   log-loss {lo:.3f} … {hi:.3f}   ·   '
           f'valid AUC at best ≈ {m.valid_auc.iloc[min(best, len(m) - 1)]:.3f}</text>', "</svg>"]
    path.write_text("\n".join(svg), encoding="utf-8")


def metrics(y, p, thr) -> dict:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    return {"auc": round(roc_auc_score(y, p), 3), "avg_precision": round(average_precision_score(y, p), 3),
            "precision": round(tp / max(1, pred.sum()), 3), "recall": round(tp / max(1, (y == 1).sum()), 3),
            "f1": round(f1_score(y, pred), 3), "flagged": int(pred.sum()), "positives": int((y == 1).sum())}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=C.DATA_DIR / "platform")
    ap.add_argument("--test", type=Path, default=C.DATA_DIR / "platform_test")
    ap.add_argument("--degraded", type=int, default=2)
    a = ap.parse_args()
    out = manip.MODEL_DIR
    out.mkdir(parents=True, exist_ok=True)

    log("building TRAIN rows (full history + degraded copies)")
    tr = pd.concat([dataset(a.train, "full")] + [dataset(a.train, f"degraded{s}", seed=s) for s in range(1, a.degraded + 1)],
                   ignore_index=True)
    X, y, yt, groups = tr[manip.FEATURES], tr.y.to_numpy(), tr.y_train.to_numpy(), tr.group.to_numpy()

    log(f"CV: GroupKFold(5) by business on {len(tr)} rows ({tr.group.nunique()} businesses)")
    oof, logs, best = np.zeros(len(tr)), [], []
    for k, (i_tr, i_va) in enumerate(GroupKFold(5).split(X, yt, groups)):
        rec = {}
        dtr, dva = lgb.Dataset(X.iloc[i_tr], yt[i_tr]), lgb.Dataset(X.iloc[i_va], yt[i_va])
        b = lgb.train({**PARAMS, "metric": ["binary_logloss", "auc"]}, dtr, MAX_ROUNDS, valid_sets=[dtr, dva],
                      valid_names=["train", "valid"],
                      callbacks=[lgb.record_evaluation(rec), lgb.early_stopping(EARLY_STOP, first_metric_only=True, verbose=False),
                                 lgb.log_evaluation(0)])
        oof[i_va] = b.predict(X.iloc[i_va], num_iteration=b.best_iteration)
        best.append(b.best_iteration)
        n = len(rec["train"]["binary_logloss"])
        logs.append(pd.DataFrame({"fold": k, "iteration": np.arange(1, n + 1), "best_iteration": b.best_iteration,
                                  "train_logloss": rec["train"]["binary_logloss"], "valid_logloss": rec["valid"]["binary_logloss"],
                                  "train_auc": rec["train"]["auc"], "valid_auc": rec["valid"]["auc"]}))
        log(f"  fold {k}: best iteration {b.best_iteration}, valid log-loss {rec['valid']['binary_logloss'][b.best_iteration - 1]:.4f}, "
            f"valid AUC {rec['valid']['auc'][b.best_iteration - 1]:.3f}")
    logdf = pd.concat(logs, ignore_index=True)
    logdf.to_csv(out / "training_log.csv", index=False)
    svg_curves(logdf, out / "training_curves.svg")

    full = (tr["copy"] == "full").to_numpy()
    grid = np.round(np.arange(0.10, 0.91, 0.01), 2)
    f1s = [f1_score(y[full], oof[full] >= g) for g in grid]
    thr = float(grid[int(np.argmax(f1s))])
    cv = {"model (OOF, clean labels, full history)": metrics(y[full], oof[full], thr),
          "model (OOF, degraded copies)": metrics(y[~full], oof[~full], thr),
          "rules only: rule_score >= 40 (full history)": metrics(y[full], tr.rule_score.to_numpy()[full] / 100, 0.40)}
    log(f"threshold (max F1 on OOF, full history): {thr}")

    n_rounds = int(np.mean(best))
    log(f"final model on all TRAIN rows, {n_rounds} rounds")
    booster = lgb.train(PARAMS, lgb.Dataset(X, yt), n_rounds)
    booster.save_model(str(out / "manip_lgbm.txt"))
    contrib = booster.predict(X, pred_contrib=True)[:, :-1]
    shap = pd.DataFrame({"feature": manip.FEATURES, "mean_abs_shap": np.abs(contrib).mean(0).round(4),
                         "text": [manip.FEATURE_TEXT[f] for f in manip.FEATURES]}).sort_values("mean_abs_shap", ascending=False)
    shap.to_csv(out / "shap_importance.csv", index=False)

    log("TEST world (different businesses): full history + one degraded copy")
    te = pd.concat([dataset(a.test, "full"), dataset(a.test, "degraded9", seed=9)], ignore_index=True)
    model = {"booster": booster, "features": manip.FEATURES}
    te["p"] = manip.predict(model, te[manip.FEATURES]).manip_p.to_numpy()
    test = {}
    for name, m in [("full history", te["copy"] == "full"), ("degraded history", te["copy"] != "full")]:
        s = te[m]
        top = s.sort_values("p", ascending=False).head(50)
        top_r = s.sort_values("rule_score", ascending=False).head(50)
        test[f"model, {name}"] = {**metrics(s.y.to_numpy(), s.p.to_numpy(), thr), "precision@50": round(top.y.mean(), 3)}
        test[f"rules only (score >= 40), {name}"] = {**metrics(s.y.to_numpy(), s.rule_score.to_numpy() / 100, 0.40),
                                                     "precision@50": round(top_r.y.mean(), 3)}
    per = te[te["copy"] == "full"].assign(model=lambda d: d.p >= thr, rules=lambda d: d.rule_score >= 40) \
        .groupby("scenario").agg(cases=("y", "size"), manipulation=("y", "max"), model_flagged=("model", "mean"),
                                 rules_flagged=("rules", "mean")).round(2).sort_values(["manipulation", "cases"], ascending=False)
    gp = te[(te["copy"] == "full") & te.gappy.astype(bool)]
    gappy = {"cases": len(gp), "manipulation": int(gp.y.sum()),
             "model recall": round(float((gp.p[gp.y == 1] >= thr).mean()), 3) if gp.y.sum() else None,
             "rules recall": round(float((gp.rule_score[gp.y == 1] >= 40).mean()), 3) if gp.y.sum() else None}

    meta = {"features": manip.FEATURES, "threshold": thr, "rounds": n_rounds, "params": PARAMS,
            "trained": date.today().isoformat(), "train": str(a.train), "test": str(a.test), "degraded_copies": a.degraded,
            "train_rows": len(tr), "cv": cv, "test": test, "gappy_test": gappy, "simulated": True}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=float), encoding="utf-8")
    rep = ["# Price-manipulation model (LightGBM) — SIMULATED data", "",
           f"Trained {meta['trained']} on `{a.train}` (+{a.degraded} degraded copies), {len(tr)} rows; tested on `{a.test}` "
           "(different businesses). Target: price manipulation (pump, 31–60-day raise, inflated / stale / not-lowest old "
           "price, endless sale). Results are signs for the inspector, never proof.", "",
           f"Threshold {thr} (max F1 on out-of-fold predictions). Learning curves: `training_curves.svg`.", "",
           "## Cross-validation on TRAIN (grouped by business)", "", pd.DataFrame(cv).T.to_markdown(), "",
           "## TEST world", "", pd.DataFrame(test).T.to_markdown(), "", "Per scenario (full history):", "", per.to_markdown(),
           "", f"Gappy histories (planted insufficient_data): {gappy}", "", "## SHAP importance (mean |contribution|)", "",
           shap.head(15).set_index("feature").to_markdown()]
    (out / "report.md").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
