# Price-manipulation model (LightGBM) — SIMULATED data

Trained 2026-12-03 on `C:\Users\acer\Desktop\ai_hack_fairtech_copy\data\platform` (+2 degraded copies), 3682 rows; tested on `C:\Users\acer\Desktop\ai_hack_fairtech_copy\data\platform_test` (different businesses). Target: price manipulation (pump, 31–60-day raise, inflated / stale / not-lowest old price, endless sale). Results are signs for the inspector, never proof.

Threshold 0.46 (max F1 on out-of-fold predictions). Learning curves: `training_curves.svg`.

## Cross-validation on TRAIN (grouped by business)

|                                             |   auc |   avg_precision |   precision |   recall |    f1 |   flagged |   positives |
|:--------------------------------------------|------:|----------------:|------------:|---------:|------:|----------:|------------:|
| model (OOF, clean labels, full history)     | 0.994 |           0.992 |       0.978 |    0.978 | 0.978 |       226 |         226 |
| model (OOF, degraded copies)                | 0.984 |           0.982 |       0.978 |    0.965 | 0.971 |       448 |         454 |
| rules only: rule_score >= 40 (full history) | 0.962 |           0.882 |       0.443 |    0.973 | 0.609 |       497 |         226 |

## TEST world

|                                            |   auc |   avg_precision |   precision |   recall |    f1 |   flagged |   positives |   precision@50 |
|:-------------------------------------------|------:|----------------:|------------:|---------:|------:|----------:|------------:|---------------:|
| model, full history                        | 0.997 |           0.997 |       0.996 |    0.996 | 0.996 |       225 |         225 |           1    |
| rules only (score >= 40), full history     | 0.955 |           0.862 |       0.444 |    0.964 | 0.608 |       489 |         225 |           1    |
| model, degraded history                    | 0.992 |           0.987 |       0.991 |    0.978 | 0.985 |       228 |         231 |           1    |
| rules only (score >= 40), degraded history | 0.941 |           0.851 |       0.48  |    0.922 | 0.631 |       444 |         231 |           0.98 |

Per scenario (full history):

| scenario               |   cases |   manipulation |   model_flagged |   rules_flagged |
|:-----------------------|--------:|---------------:|----------------:|----------------:|
| pump_then_discount     |      54 |              1 |            1    |            1    |
| raise_31_60_loophole   |      44 |              1 |            1    |            0.84 |
| endless_sale           |      41 |              1 |            1    |            1    |
| old_not_lowest         |      39 |              1 |            0.97 |            0.97 |
| inflated_old_price     |      25 |              1 |            1    |            1    |
| stale_old_price        |      22 |              1 |            1    |            1    |
| honest_discount        |     365 |              0 |            0    |            0.17 |
| honest_after_raise     |      72 |              0 |            0.01 |            0.24 |
| expiring_clearance     |      69 |              0 |            0    |            0.16 |
| honest_long            |      68 |              0 |            0    |            0.19 |
| honest_small_saving    |      68 |              0 |            0    |            0.21 |
| cost_justified_raise   |      67 |              0 |            0    |            0.18 |
| honest_label_rounding  |      64 |              0 |            0    |            0.17 |
| usd_price              |      54 |              0 |            0    |            1    |
| restricted_goods_promo |      45 |              0 |            0    |            1    |
| agri_exempt            |      36 |              0 |            0    |            0    |
| wrong_percent          |      34 |              0 |            0    |            1    |

Gappy histories (planted insufficient_data): {'cases': 45, 'manipulation': 7, 'model recall': 1.0, 'rules recall': 1.0}

## SHAP importance (mean |contribution|)

| feature           |   mean_abs_shap | text                                   |
|:------------------|----------------:|:---------------------------------------|
| old_vs_min30      |          0.8029 | old price vs 30-day lowest             |
| base_excess150    |          0.3744 | price rise above cost rise (61-150 d)  |
| old_margin_ratio  |          0.3321 | old price margin vs normal             |
| old_vs_base150    |          0.1955 | old price vs price 61-150 days before  |
| is_agri           |          0.1703 | agricultural product                   |
| sale_vs_base150   |          0.1385 | sale price vs price 61-150 days before |
| sale_vs_min30     |          0.1222 | sale price vs 30-day lowest            |
| old_vs_max90      |          0.0693 | old price vs highest price (90 d)      |
| sale_margin_ratio |          0.0549 | sale price margin vs normal            |
| cost_raise        |          0.0517 | purchase cost change                   |
| cost_ratio150     |          0.0494 | purchase cost vs 61-150 days before    |
| sale_vs_market    |          0.0472 | sale price vs other shops              |
| label_gap         |          0.0463 | stated vs real %                       |
| pump_excess       |          0.0461 | rise not explained by cost/market      |
| margin_jump       |          0.0453 | margin jump before the promotion       |
