"""Step 6: train local models (scikit-learn only, no external APIs) and write models/report.md.

  python train.py            # generates data/train (seed 1) and data/test (seed 2) if missing, then trains

1. Fair-price model   HistGradientBoostingRegressor: normal non-promo markup (price w/o VAT / cost) from
                      purchase cost, category, business's markup on its other products, other retailers'
                      median price, days since the last cost change. -> fair price; flag above_fair_price.
2. Fake-discount clf  HistGradientBoostingClassifier on per-promotion features (ml.EP_FEATURES);
                      GroupKFold by business on TRAIN, final metrics on TEST.
3. IsolationForest    unsupervised "unusual promotion" score.
4. Final risk         max(rule score, 100*p if p >= MODEL_MIN_P) + anomaly bonus (ml.combine).
All data is SIMULATED.
"""
from __future__ import annotations

import json
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

import config as C
import ml
from engine import Market, analyze, build_chain, load, price_features
from evaluate import load_truth, match_truth
from generate_demo_data import generate

TRAIN_DIR, TEST_DIR = C.DATA_DIR / "train", C.DATA_DIR / "test"
TRAIN_SEED, TEST_SEED, SCALE = 1, 2, 5
FEATS = [f"f_{k}" for k in ml.EP_FEATURES]
CLF_CONFIGS = {
    "default": dict(learning_rate=0.05, max_iter=300, min_samples_leaf=10, l2_regularization=1.0),
    "shallow": dict(learning_rate=0.05, max_iter=200, max_depth=3, min_samples_leaf=8, l2_regularization=1.0),
    "balanced": dict(learning_rate=0.05, max_iter=300, min_samples_leaf=10, l2_regularization=1.0,
                     class_weight="balanced"),
}


def ensure_data() -> None:
    for d, seed in ((TRAIN_DIR, TRAIN_SEED), (TEST_DIR, TEST_SEED)):
        if not (d / "receipts.csv").exists():
            print(f"generating {d} (seed {seed}, scale {SCALE})")
            generate(seed, SCALE, d, procedural=True, label_noise=0.03, quiet=True)


def metrics(y, pred, score=None) -> dict:
    y, pred = np.asarray(y, bool), np.asarray(pred, bool)
    out = {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0), "cm": confusion_matrix(y, pred, labels=[False, True]).tolist()}
    out["roc_auc"] = roc_auc_score(y, score) if score is not None and len(set(y)) == 2 else float("nan")
    return out


def labelled(res: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    res = res.copy()
    idx = match_truth(res, truth)
    keep = idx.notna() & idx.map(lambda i: i is not None and truth.at[i, "scenario"] != "market_cost_increase")
    res = res[keep].copy()
    res["truth_idx"] = idx[keep].astype(int)
    res["y"] = truth.loc[res.truth_idx, "is_fake"].to_numpy().astype(bool)
    clean = "is_fake_clean" if "is_fake_clean" in truth else "is_fake"
    res["y_clean"] = truth.loc[res.truth_idx, clean].to_numpy().astype(bool)
    res["scenario"] = truth.loc[res.truth_idx, "scenario"].to_numpy()
    return res


def fmt(m: dict) -> str:
    return f"P {m['precision']:.2f}  R {m['recall']:.2f}  F1 {m['f1']:.2f}  AUC {m['roc_auc']:.3f}  CM {m['cm']}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    ensure_data()
    tr_data, te_data = load(TRAIN_DIR), load(TEST_DIR)
    tr_truth, te_truth = load_truth(TRAIN_DIR), load_truth(TEST_DIR)
    C.BASE_DIR.joinpath("models").mkdir(exist_ok=True)

    # ------------------------------------------------ 1. fair-price model
    def fair_rows(data):
        chain = build_chain(data["receipts"], data["einvoices"], data["products"])
        pf = price_features(chain, Market(chain))
        ok = ~chain.is_promo & chain.cost.notna() & np.isfinite(pf.y_log_markup)
        return chain[ok], pf[ok]

    ch_tr, pf_tr = fair_rows(tr_data)
    ch_te, pf_te = fair_rows(te_data)
    cats = sorted(pf_tr.category.dropna().unique().tolist())
    # one training row per retailer x product x purchase (consecutive days are near-duplicates)
    first = ~(ch_tr.retailer_stir + "|" + ch_tr.mxik + "|" + ch_tr.invoice_id.astype(str)).duplicated()
    fair = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=200, max_depth=4, min_samples_leaf=40,
                                         l2_regularization=5.0, categorical_features=[1], random_state=0)
    fair.fit(ml.fair_X(pf_tr[first], cats), pf_tr.y_log_markup[first])
    cat_med = ch_tr.groupby("category").markup.median()

    def fair_eval(ch, pf):
        k = ch.cost * (1 + C.VAT_RATE)
        pred = np.exp(fair.predict(ml.fair_X(pf, cats))) * k
        ape = lambda p: ((p - ch.price_paid).abs() / ch.price_paid) * 100  # noqa: E731
        own = pf.own_past_markup * k
        return {"rows": int(len(ch)), "mae": float((pred - ch.price_paid).abs().mean()), "mape": float(ape(pred).mean()),
                "median_ape": float(ape(pred).median()),
                "baseline_mape": float(ape(ch.category.map(cat_med) * k).mean()),
                "own_mape": float(ape(own.fillna(ch.category.map(cat_med) * k)).mean())}

    fair_tr, fair_te = fair_eval(ch_tr, pf_tr), fair_eval(ch_te, pf_te)
    print(f"fair price  TRAIN MAPE {fair_tr['mape']:.2f}%   TEST MAE {fair_te['mae']:,.0f} so'm  "
          f"MAPE {fair_te['mape']:.2f}% (baselines: category median {fair_te['baseline_mape']:.2f}%, "
          f"own past markup {fair_te['own_mape']:.2f}%)")

    # ------------------------------------------------ 2. tune above_fair_price X on TRAIN
    partial = {"fair": fair, "categories": cats}
    res_tr0 = labelled(analyze(tr_data, models=partial), tr_truth)
    # objective: F1 of the RULE decision (rule score incl. the new flag >= warning), not of the flag alone
    excess = res_tr0.f_old_vs_fair - 1
    grid = np.round(np.arange(0.0, 0.61, 0.01), 2)
    warn = C.LEVELS[2][0]
    f1s = [f1_score(res_tr0.y, res_tr0.rule_score + C.FLAG_WEIGHTS["above_fair_price"] * (excess > x) >= warn,
                    zero_division=0) for x in grid]
    best_f1 = max(f1s)
    # the most sensitive X that still reaches the best rules F1
    fair_x = float(grid[[i for i, v in enumerate(f1s) if v >= best_f1 - 1e-9][0]])
    flag_only_f1 = f1_score(res_tr0.y, excess > fair_x, zero_division=0)
    no_flag_f1 = f1_score(res_tr0.y, res_tr0.rule_score >= warn, zero_division=0)
    print(f"above_fair_price threshold X = {fair_x:.2f} (TRAIN rules F1 with flag {best_f1:.3f}, "
          f"without {no_flag_f1:.3f}, flag alone {flag_only_f1:.3f})")
    f1s = (best_f1, flag_only_f1, no_flag_f1)
    partial["fair_threshold"] = fair_x

    # ------------------------------------------------ 3. classifier, GroupKFold by business on TRAIN
    res_tr = labelled(analyze(tr_data, models=partial), tr_truth)
    X_tr, y_tr, groups = res_tr[FEATS].astype(float), res_tr.y.to_numpy(), res_tr.retailer_stir.to_numpy()
    X_tr.columns = ml.EP_FEATURES
    gkf = GroupKFold(n_splits=5)
    cv = {}
    for name, cfg in CLF_CONFIGS.items():
        oof = np.zeros(len(y_tr))
        for tr_i, va_i in gkf.split(X_tr, y_tr, groups):
            m = HistGradientBoostingClassifier(random_state=0, **cfg).fit(X_tr.iloc[tr_i], y_tr[tr_i])
            oof[va_i] = m.predict_proba(X_tr.iloc[va_i])[:, 1]
        cv[name] = {"model": metrics(y_tr, oof >= 0.5, oof), "oof": oof}
        print(f"CV {name:<9} {fmt(cv[name]['model'])}")
    best = max(cv, key=lambda k: (cv[k]["model"]["f1"], cv[k]["model"]["roc_auc"]))
    oof = cv[best]["oof"]
    cv_rules = metrics(y_tr, res_tr.rule_level != "ok", res_tr.rule_score)
    # tune (clear_p, soft_max_excess) on out-of-fold p: when may the model damp soft-only rule hits?
    # ties -> the smaller values (less power for the model over the rules)
    combos = {}
    for cp in (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50):
        for sme in (0.03, 0.05, 0.08, 0.12, 1.0):
            sc = [ml.combine(r, p, False, fl, cp, sme) for r, p, fl in zip(res_tr.rule_score, oof, res_tr["flags"])]
            combos[cp, sme] = metrics(y_tr, np.array(sc) >= warn, sc)
    clear_p, soft_max_excess = max(combos, key=lambda k: (round(combos[k]["f1"], 6), -k[0], -k[1]))
    cv_comb = combos[clear_p, soft_max_excess]
    cv_max_score = [ml.combine_max(r, p, False) for r, p in zip(res_tr.rule_score, oof)]
    cv_max = metrics(y_tr, np.array(cv_max_score) >= warn, cv_max_score)
    print(f"CV combined: best F1 {cv_comb['f1']:.3f} at clear_p {clear_p}, soft_max_excess {soft_max_excess}")
    # what the rule false alarms look like on TRAIN (for the report)
    fa = res_tr[(res_tr.rule_level != "ok") & ~res_tr.y]
    soft_fa = fa["flags"].map(lambda fl: all(ml.is_soft(f, soft_max_excess) for f in fl))
    fa_stats = {"n": int(len(fa)), "soft": int(soft_fa.sum()),
                "p_med": float(np.median(oof[np.flatnonzero(res_tr.index.isin(fa[soft_fa].index))]))
                if soft_fa.any() else float("nan")}
    clf = HistGradientBoostingClassifier(random_state=0, **CLF_CONFIGS[best]).fit(X_tr, y_tr)
    print(f"chosen classifier config: {best}")

    # ------------------------------------------------ 4. IsolationForest
    fill = X_tr.median().fillna(0.0)
    iso = IsolationForest(n_estimators=300, contamination=C.ANOMALY_CONTAMINATION, random_state=0)
    iso.fit(X_tr.fillna(fill))
    iso_thr = float(np.quantile(-iso.score_samples(X_tr.fillna(fill)), 1 - C.ANOMALY_CONTAMINATION))

    models = {**partial, "clf": clf, "iso": iso, "iso_fill": fill.to_dict(), "iso_threshold": iso_thr,
              "clear_p": clear_p, "soft_max_excess": soft_max_excess}

    # ------------------------------------------------ 5. TEST: rules vs model vs combined
    res_te = labelled(analyze(te_data, models=models), te_truth)
    res_te_rules = labelled(analyze(te_data, models=None), te_truth)
    assert len(res_te) == len(res_te_rules)
    res_te = res_te.merge(res_te_rules[["retailer_stir", "mxik", "start", "rule_score", "rule_level"]]
                          .rename(columns={"rule_score": "pure_rule_score", "rule_level": "pure_rule_level"}),
                          on=["retailer_stir", "mxik", "start"])
    res_te["score_max"] = [ml.combine_max(r, p, u) for r, p, u in zip(res_te.rule_score, res_te.model_p, res_te.unusual)]
    results = {}
    for lab in ("y", "y_clean"):
        y = res_te[lab]
        results[lab] = {
            "rules": metrics(y, res_te.pure_rule_level != "ok", res_te.pure_rule_score),
            "rules+fair": metrics(y, res_te.rule_level != "ok", res_te.rule_score),
            "model": metrics(y, res_te.model_p >= 0.5, res_te.model_p),
            "combined_max": metrics(y, res_te.score_max >= warn, res_te.score_max),
            "combined": metrics(y, res_te.level != "ok", res_te.score),
        }
    for lab, rs in results.items():
        print(f"\nTEST ({'labels as given, ~3% noise' if lab == 'y' else 'clean labels'})")
        for k, m in rs.items():
            print(f"  {k:<11} {fmt(m)}")

    X_te = res_te[FEATS].astype(float)
    X_te.columns = ml.EP_FEATURES
    pi = permutation_importance(clf, X_te, res_te.y, scoring="roc_auc", n_repeats=30, random_state=0)
    imp = (pd.DataFrame({"feature": ml.EP_FEATURES, "importance_mean": pi.importances_mean,
                         "importance_std": pi.importances_std})
           .sort_values("importance_mean", ascending=False))
    imp.to_csv(ml.MODELS_DIR / "feature_importance.csv", index=False)

    per_scen = (res_te.assign(rules=res_te.pure_rule_level != "ok", model=res_te.model_p >= 0.5,
                              combined=res_te.level != "ok")
                .groupby("scenario").agg(n=("y", "size"), fake=("y_clean", "sum"), rules=("rules", "sum"),
                                         model=("model", "sum"), combined=("combined", "sum")))
    unusual = res_te.groupby("y_clean").unusual.mean()

    # demo (hand-made) set with the final models
    demo = labelled(analyze(load(), models=models), load_truth())
    demo_m = {"rules": metrics(demo.y, demo.rule_level != "ok", demo.rule_score),
              "combined": metrics(demo.y, demo.level != "ok", demo.score)}

    # ------------------------------------------------ 6. save
    joblib.dump(fair, ml.MODELS_DIR / "fair.joblib")
    joblib.dump(clf, ml.MODELS_DIR / "clf.joblib")
    joblib.dump(iso, ml.MODELS_DIR / "iso.joblib")
    meta = {"categories": cats, "fair_threshold": fair_x, "iso_fill": fill.to_dict(), "iso_threshold": iso_thr,
            "clear_p": clear_p, "soft_max_excess": soft_max_excess, "clf_config": best, "fair_features": ml.FAIR_FEATURES, "episode_features": ml.EP_FEATURES,
            "trained_on": f"simulated data/train seed {TRAIN_SEED} scale {SCALE}", "trained": date.today().isoformat()}
    (ml.MODELS_DIR / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    write_report(fair_tr, fair_te, fair_x, f1s, cv, best, cv_rules, cv_comb, cv_max, combos,
                 (clear_p, soft_max_excess), fa_stats, results, imp, per_scen, unusual, demo_m, res_tr, res_te)
    print(f"\nsaved models/ and models/report.md in {time.time() - t0:.0f}s")


def write_report(fair_tr, fair_te, fair_x, f1s, cv, best, cv_rules, cv_comb, cv_max, combos, tuned, fa_stats,
                 results, imp, per_scen, unusual, demo_m, res_tr, res_te) -> None:
    clear_p, sme = tuned
    def row(name, m):
        (tn, fp), (fn, tp) = m["cm"]
        return (f"| {name} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} | {m['roc_auc']:.3f} "
                f"| {tp} | {fp} | {fn} | {tn} |")

    head = "| | precision | recall | F1 | ROC-AUC | TP | FP | FN | TN |\n|---|---|---|---|---|---|---|---|---|"
    L = [
        "# Model report — Chegirma Detektor",
        "",
        "> **All numbers below are measured on SIMULATED data** produced by `generate_demo_data.py`.",
        "> They show that the models learn the injected patterns, not how they perform on real retail data.",
        "> Results are \"signs of a violation\", never proof.",
        "",
        f"Generated by `python train.py` on {date.today().isoformat()}. scikit-learn only, no external APIs.",
        "",
        "## Data",
        "",
        f"- TRAIN: seed {TRAIN_SEED}, scale {SCALE} (40 retailers, 59 products, 150 days) — "
        f"{len(res_tr)} labelled promotions, {int(res_tr.y.sum())} fake.",
        f"- TEST: seed {TEST_SEED}, scale {SCALE}, **different businesses** — {len(res_te)} labelled promotions, "
        f"{int(res_te.y.sum())} fake ({int(res_te.y_clean.sum())} with clean labels).",
        "- Realism: occasional repricing, day-to-day price noise (4% of days, ±1.5%), \"...900\" rounding at ~30% of "
        "shops, honest promotions close to the thresholds but within them (long but < 45 days, label ±1–2 p.p., 3–5% savings, "
        "small raises held > 30 days), subtle fakes (old price +5–12%, pumps of 10–15%), and ~3% flipped labels.",
        "- Unit of evaluation: one promotion episode found by the engine, labelled by its overlapping truth row.",
        "",
        "## 1. Fair-price model (HistGradientBoostingRegressor)",
        "",
        "Predicts a retailer's normal non-promo markup (price without VAT / purchase cost) from: log purchase cost, "
        "category, the business's own past markup on this product (median of days −90…−31, so a pump in the last "
        "30 days does not leak in), the business's overall median markup, other retailers' median price for the "
        "product, days since the last cost change. Fair price = cost × predicted markup × 1.12. Trained on one row "
        "per retailer × product × purchase (consecutive days are near-duplicates).",
        "",
        "| set | rows | MAE (so'm) | MAPE | median APE | baseline: category median markup | baseline: own past markup |",
        "|---|---|---|---|---|---|---|",
        *[f"| {n} | {d['rows']:,} | {d['mae']:,.0f} | {d['mape']:.2f}% | {d['median_ape']:.2f}% "
          f"| {d['baseline_mape']:.2f}% | {d['own_mape']:.2f}% |" for n, d in (("TRAIN", fair_tr), ("TEST", fair_te))],
        "",
        "Without the business's own history the error cannot go much below ~4%: in the simulation each shop's "
        "markup on each product is drawn at random (10–30%), so cost, category and market alone cannot reveal it.",
        "",
        f"**Honest conclusion:** with its own history the model reaches {fair_te['mape']:.2f}% on TEST, but the "
        f"simple \"own past markup\" baseline gets {fair_te['own_mape']:.2f}% — the model does not beat it; it mainly "
        "re-learns the shop's own history and falls back on cost/category/market when that history is missing "
        "(first month, new products). Its value here is as a feature (`old_vs_fair`) and as that fallback.",
        "",
        f"New flag **above_fair_price**: old price > fair price × (1 + X), weight {C.FLAG_WEIGHTS['above_fair_price']} "
        f"points. X is tuned on TRAIN over a 0–60% grid for the F1 of the *rule decision* (rule score with the flag "
        f"≥ 20), not of the flag alone (tuning the flag alone picked X = 0.05 and flooded the rules with false alarms): "
        f"**X = {fair_x:.2f}**. TRAIN rules F1: {f1s[2]:.3f} without the flag, {f1s[0]:.3f} with it "
        f"(the flag alone: {f1s[1]:.3f}). On TEST it adds "
        f"{results['y_clean']['rules+fair']['cm'][0][1] - results['y_clean']['rules']['cm'][0][1]} false alarms "
        f"to the rules-only decision and catches "
        f"{results['y_clean']['rules+fair']['cm'][1][1] - results['y_clean']['rules']['cm'][1][1]} extra fakes "
        "(clean labels), so as a stand-alone rule it does not pay off on this "
        "data; it is treated as a soft flag (the model can damp it) and its main value is the `old_vs_fair` feature.",
        "",
        "## 2. Fake-discount classifier (HistGradientBoostingClassifier)",
        "",
        "Features per promotion: " + ", ".join(f"`{f}`" for f in ml.EP_FEATURES) + ".",
        "",
        "### GroupKFold (5 folds, grouped by business) on TRAIN",
        "",
        head,
        *[row(f"model `{k}`" + (" ← chosen" if k == best else ""), v["model"]) for k, v in cv.items()],
        row("rules only (incl. above_fair_price)", cv_rules),
        row("combined, simple max(rule, 100·p)", cv_max),
        row(f"combined, soft-flag damping (clear_p {clear_p}, soft ≤ {sme:.0%} excess)", cv_comb),
        "",
        "`clear_p` × `soft_max_excess` grid on TRAIN out-of-fold p (F1 of the combined decision; ties → smaller):",
        "",
        "| clear_p \\ soft_max_excess | " + " | ".join(f"{x:.0%}" for x in sorted({k[1] for k in combos})) + " |",
        "|---|" + "---|" * len({k[1] for k in combos}),
        *[f"| {cp} | " + " | ".join(f"{combos[cp, x]['f1']:.3f}" for x in sorted({k[1] for k in combos})) + " |"
          for cp in sorted({k[0] for k in combos})],
        "",
        f"Chosen: **clear_p = {clear_p}, soft_max_excess = {sme:.0%}**."
        + (f" clear_p = {clear_p} is the top of the grid and equals MODEL_MIN_P: soft-only hits with a small excess "
           "are then decided by the model alone (p ≥ 0.5 keeps them via the model points). Going higher would let "
           "the model overrule cases it itself considers likely fake, so the grid stops there."
           if clear_p >= C.MODEL_MIN_P else ""),
        "",
        "Caveat: the fair-price model inside `old_vs_fair` was fitted on all of TRAIN, so the CV numbers are "
        "slightly optimistic; TEST (different businesses, never seen) is the number to trust.",
        "",
        "### TEST — rules vs model vs combined",
        "",
        "Labels as given (with ~3% noise):",
        "",
        head,
        row("rules only", results["y"]["rules"]),
        row("rules + above_fair_price", results["y"]["rules+fair"]),
        row("model only (p ≥ 0.5)", results["y"]["model"]),
        row("combined, simple max(rule, 100·p)", results["y"]["combined_max"]),
        row("**combined** (final risk ≥ 20)", results["y"]["combined"]),
        "",
        "Clean labels (noise removed; for reference only — real labels will be noisy too):",
        "",
        head,
        row("rules only", results["y_clean"]["rules"]),
        row("rules + above_fair_price", results["y_clean"]["rules+fair"]),
        row("model only (p ≥ 0.5)", results["y_clean"]["model"]),
        row("combined, simple max(rule, 100·p)", results["y_clean"]["combined_max"]),
        row("**combined** (final risk ≥ 20)", results["y_clean"]["combined"]),
        "",
        "ROC-AUC uses the rule score, model p, or final score as the ranking. Confusion matrix columns: TP, FP, FN, TN.",
        "",
        "### Detections per scenario on TEST",
        "",
        "| scenario | promotions | fake (clean) | rules | model | combined |",
        "|---|---|---|---|---|---|",
        *[f"| {s} | {r.n} | {r.fake} | {r.rules} | {r.model} | {r.combined} |" for s, r in per_scen.iterrows()],
        "",
        "### Permutation importance (TEST, ROC-AUC drop, 30 repeats)",
        "",
        "Several features measure the same thing (e.g. `old_vs_min30`, `old_vs_fair`, `old_margin_ratio`, "
        "`old_charged_share90`), so permuting one of them alone barely hurts — small or negative values here mean "
        "\"redundant\", not \"useless\".",
        "",
        "| feature | mean | std |",
        "|---|---|---|",
        *[f"| `{r.feature}` | {r.importance_mean:.4f} | {r.importance_std:.4f} |" for r in imp.itertuples()],
        "",
        "## 3. IsolationForest (unsupervised \"unusual\" score)",
        "",
        f"Fitted on TRAIN promotion features (contamination {C.ANOMALY_CONTAMINATION}). On TEST, marked unusual: "
        f"{unusual.get(True, float('nan')):.0%} of fake vs {unusual.get(False, float('nan')):.0%} of honest promotions "
        f"(clean labels). It only adds a +{C.ANOMALY_BONUS} bonus to the final risk.",
        "",
        "## 4. Final risk",
        "",
        f"`final = min(100, max(rule_part, 100·p if p ≥ {C.MODEL_MIN_P} else 0) + {C.ANOMALY_BONUS} if unusual)`.",
        "",
        f"`rule_part` = the rule score, except when **every** fired flag is soft — `no_saving`, `above_fair_price`, "
        f"or `old_above_min30` with the old price at most {sme:.0%} above the 30-day minimum — and the model is "
        f"clearly negative (p < {clear_p}): then those points count × {C.MODEL_DAMP}. Hard flags (old price never "
        "charged, impossible markup, pump, endless sale, label gap, old price far above the 30-day minimum) are "
        "never damped, so the model cannot hide them; the damped flags still appear in the explanation.",
        "",
        f"Why not the simple `max(rule_score, 100·p)`: on TRAIN, {fa_stats['soft']} of the {fa_stats['n']} rule false "
        "alarms are soft-only — typically the old price a few percent above a one-day price dip (price noise). "
        f"`max()` keeps every one of them, so it can never be more precise than the rules; the model gives them a "
        f"median out-of-fold p of {fa_stats['p_med']:.3f}. Damping only soft-only hits keeps nearly all of the "
        "rules' recall and gains most of the model's precision. Both variants are in the tables above.",
        "",
        "Levels use the same cut-offs (critical ≥ 70, serious ≥ 40, warning ≥ 20). The explanation shown to the user "
        "always comes from the rule flags; the model adds \"model confidence p\" (high ≥ 0.8, medium ≥ 0.5, low).",
        "",
        "## 5. Hand-made demo set (data/) with the final models",
        "",
        head,
        row("rules (incl. above_fair_price)", demo_m["rules"]),
        row("combined", demo_m["combined"]),
        "",
    ]
    (ml.MODELS_DIR / "report.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()
