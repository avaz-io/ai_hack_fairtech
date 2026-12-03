# Test results — `platform_test` (SIMULATED, businesses not seen in training) + real cases

1167 promotions with a planted answer. Model: `models/v2` (threshold 0.46). Intervals: Wilson 95%.

## 1. Legal layer (deterministic rules, cited points)

Expected: violation → `violation`; suspected (31–60-day raise) → `suspected`; clean → `no_violation_found` or `minor_deviation` (old price ≤ 5% above the 30-day lowest: a short price dip, legally still a deviation); gappy history → `insufficient_data` (ask for the 30-day record, 187-23).

| label_class       |   insufficient_data |   minor_deviation |   no_violation_found |   suspected |   violation |
|:------------------|--------------------:|------------------:|---------------------:|------------:|------------:|
| clean             |                   0 |               134 |                  634 |           5 |           0 |
| insufficient_data |                  34 |                 0 |                    3 |           6 |           2 |
| suspected         |                   0 |                 6 |                    7 |          29 |           0 |
| violation         |                   0 |                 0 |                    1 |           0 |         306 |

Legal `violation` status: precision 1.00 [0.99–1.00], recall 1.00 [0.98–1.00].

| scenario               | class     |   cases | legal status as expected   | statuses                                                                    |
|:-----------------------|:----------|--------:|:---------------------------|:----------------------------------------------------------------------------|
| agri_exempt            | clean     |      36 | 0.92 [0.78–0.97]           | no_violation_found 36                                                       |
| honest_long            | clean     |      68 | 1.00 [0.95–1.00]           | no_violation_found 51, minor_deviation 13, insufficient_data 4              |
| honest_label_rounding  | clean     |      64 | 1.00 [0.94–1.00]           | no_violation_found 51, minor_deviation 11, insufficient_data 2              |
| honest_discount        | clean     |     365 | 1.00 [0.99–1.00]           | no_violation_found 287, minor_deviation 61, insufficient_data 17            |
| honest_small_saving    | clean     |      68 | 1.00 [0.95–1.00]           | no_violation_found 50, minor_deviation 14, insufficient_data 4              |
| expiring_clearance     | clean     |      69 | 1.00 [0.95–1.00]           | no_violation_found 54, minor_deviation 11, insufficient_data 4              |
| cost_justified_raise   | clean     |      67 | 0.94 [0.86–0.98]           | no_violation_found 54, minor_deviation 8, suspected 4, insufficient_data 1  |
| honest_after_raise     | clean     |      72 | 0.99 [0.93–1.00]           | no_violation_found 54, minor_deviation 16, suspected 1, insufficient_data 1 |
| raise_31_60_loophole   | suspected |      44 | 0.66 [0.51–0.78]           | suspected 31, no_violation_found 7, minor_deviation 6                       |
| endless_sale           | violation |      41 | 1.00 [0.91–1.00]           | violation 41                                                                |
| usd_price              | violation |      54 | 0.98 [0.90–1.00]           | violation 54                                                                |
| inflated_old_price     | violation |      25 | 1.00 [0.87–1.00]           | violation 25                                                                |
| old_not_lowest         | violation |      39 | 0.97 [0.87–1.00]           | violation 38, no_violation_found 1                                          |
| pump_then_discount     | violation |      54 | 0.93 [0.82–0.97]           | violation 49, suspected 4, insufficient_data 1                              |
| restricted_goods_promo | violation |      45 | 0.98 [0.88–1.00]           | violation 45                                                                |
| stale_old_price        | violation |      22 | 1.00 [0.85–1.00]           | violation 22                                                                |
| wrong_percent          | violation |      34 | 1.00 [0.90–1.00]           | violation 34                                                                |

## 2. Price-manipulation model vs rule-only baseline

- model: precision 1.00 [0.98–1.00], recall 1.00 [0.98–1.00]
- rules only (score ≥ 40): precision 0.44 [0.40–0.49], recall 0.96 [0.93–0.98]

Per case type (share handled correctly: flagged if manipulation, not flagged otherwise):

| scenario               | truth            |   cases | model correct    | rules (score≥40) correct   |
|:-----------------------|:-----------------|--------:|:-----------------|:---------------------------|
| stale_old_price        | manipulation     |      22 | 1.00 [0.85–1.00] | 1.00 [0.85–1.00]           |
| endless_sale           | manipulation     |      41 | 1.00 [0.91–1.00] | 1.00 [0.91–1.00]           |
| raise_31_60_loophole   | manipulation     |      44 | 1.00 [0.92–1.00] | 0.84 [0.71–0.92]           |
| pump_then_discount     | manipulation     |      54 | 1.00 [0.93–1.00] | 1.00 [0.93–1.00]           |
| old_not_lowest         | manipulation     |      39 | 0.97 [0.87–1.00] | 0.97 [0.87–1.00]           |
| inflated_old_price     | manipulation     |      25 | 1.00 [0.87–1.00] | 1.00 [0.87–1.00]           |
| agri_exempt            | not manipulation |      36 | 1.00 [0.90–1.00] | 1.00 [0.90–1.00]           |
| restricted_goods_promo | not manipulation |      45 | 1.00 [0.92–1.00] | 0.00 [0.00–0.08]           |
| honest_small_saving    | not manipulation |      68 | 1.00 [0.95–1.00] | 0.79 [0.68–0.87]           |
| honest_long            | not manipulation |      68 | 1.00 [0.95–1.00] | 0.81 [0.70–0.88]           |
| honest_label_rounding  | not manipulation |      64 | 1.00 [0.94–1.00] | 0.83 [0.72–0.90]           |
| honest_discount        | not manipulation |     365 | 1.00 [0.99–1.00] | 0.83 [0.79–0.87]           |
| honest_after_raise     | not manipulation |      72 | 0.99 [0.93–1.00] | 0.76 [0.65–0.85]           |
| expiring_clearance     | not manipulation |      69 | 1.00 [0.95–1.00] | 0.84 [0.74–0.91]           |
| cost_justified_raise   | not manipulation |      67 | 1.00 [0.95–1.00] | 0.82 [0.71–0.89]           |
| usd_price              | not manipulation |      54 | 1.00 [0.93–1.00] | 0.00 [0.00–0.07]           |
| wrong_percent          | not manipulation |      34 | 1.00 [0.90–1.00] | 0.00 [0.00–0.10]           |

## 3. Inspector queue (top of the ranked list is a real case?)

Target: any planted non-clean case (violation or suspected).

| ranking                                      |   precision@50 |   precision@100 |
|:---------------------------------------------|---------------:|----------------:|
| combined (legal violation score, else model) |              1 |            1    |
| model p                                      |              1 |            1    |
| rule score                                   |              1 |            0.99 |

## 4. Robustness: receipt days missing at random

| receipt days missing   |   ('recall', 'model') |   ('recall', 'rules') |   ('precision', 'model') |   ('precision', 'rules') |
|:-----------------------|----------------------:|----------------------:|-------------------------:|-------------------------:|
| 0%                     |                 0.996 |                 0.964 |                    0.996 |                    0.444 |
| 20%                    |                 0.987 |                 0.951 |                    0.996 |                    0.469 |
| 40%                    |                 0.986 |                 0.941 |                    0.995 |                    0.491 |
| 60%                    |                 0.974 |                 0.85  |                    0.991 |                    0.512 |
| 80%                    |                 0.938 |                 0.65  |                    0.922 |                    0.542 |

Share of promotions the legal layer marks `insufficient_data`: 0% → 0.029, 20% → 0.034, 40% → 0.059, 60% → 0.254, 80% → 0.684

## 5. Real cases (public prices of real shops — signs pending inspector check, NOT violations)

11 real promotions whose shown old price is above the lowest price we observed in the 30 days before (`calibrate.py`). Our observations are sparse (median 1 day per product), so:

| shop     | name                                          | date       |           price |       old_price |   obs_in_window |   old_above_min30_pct | platform_status                           |   model_p | top_reason                            |
|:---------|:----------------------------------------------|:-----------|----------------:|----------------:|----------------:|----------------------:|:------------------------------------------|----------:|:--------------------------------------|
| openshop | Беспроводные наушники Blackview AirBuds 1, Че | 2026-12-03 | 149000          | 200000          |               1 |                  34.2 | insufficient_data → request 187-23 record |      0.62 | old price vs 30-day lowest            |
| openshop | Aqlli soat Blackview X5 47mm 6931548307167    | 2026-03-10 | 299000          | 391000          |               1 |                  30.8 | insufficient_data → request 187-23 record |      0.62 | old price vs 30-day lowest            |
| openshop | Наушник Sony WI - C310, Черный                | 2026-01-24 | 428000          | 487000          |               1 |                  13.8 | insufficient_data → request 187-23 record |      0.68 | old price vs 30-day lowest            |
| openshop | Quloqchin Sony WI - C310, Qora                | 2026-02-06 | 428000          | 487000          |               2 |                  13.8 | insufficient_data → request 187-23 record |      0.68 | old price vs 30-day lowest            |
| openshop | Earphone Sony WI - C100, White                | 2025-10-12 | 348000          | 373000          |               1 |                   7.2 | insufficient_data → request 187-23 record |      0.68 | old price vs 30-day lowest            |
| openshop | Quloqchin Sony WI - C100, Qora                | 2026-04-13 | 348000          | 373000          |               1 |                   7.2 | insufficient_data → request 187-23 record |      0.68 | old price vs 30-day lowest            |
| openshop | Quloqchin Sony WI - C100, Oq                  | 2025-12-11 | 348000          | 373000          |               1 |                   7.2 | insufficient_data → request 187-23 record |      0.68 | old price vs 30-day lowest            |
| openshop | Sovutgich LG GL-G372RQBB, Oq                  | 2026-01-25 |      6.476e+06  |      6.845e+06  |               1 |                   5.7 | insufficient_data → request 187-23 record |      0.59 | old price vs 30-day lowest            |
| openshop | Холодильник LG GC-F689BLCM                    | 2026-01-25 |      1.075e+07  |      1.1365e+07 |               1 |                   5.7 | insufficient_data → request 187-23 record |      0.59 | old price vs 30-day lowest            |
| openshop | Fridge LG GC-B414ELFM Silver                  | 2026-05-11 |      1.1825e+07 |      1.2075e+07 |               1 |                   2.1 | insufficient_data → request 187-23 record |      0.15 | old price vs price 61-150 days before |
| openshop | Quloqchinlar Blackview TWS BT AirBuds 1 Qora  | 2025-12-11 | 139000          | 198000          |               1 |                   0   | insufficient_data → request 187-23 record |      0.18 | old price vs price 61-150 days before |

Reading: with fewer than 7 observed days the platform does not apply the 30-day rule; it asks the seller for the 30-day price record (187-23). The model sees only 4 of 29 features here, so its probability is weak evidence. Real receipts from soliq.uz would give the full 365-day history used in parts 1–4.

_Evaluated in 187s._
