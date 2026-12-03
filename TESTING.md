# Testing — Chegirma Detektor platform

How to reproduce:

```
py generate_platform_data.py                                   # train world  -> data/platform
py generate_platform_data.py --seed 8 --out data/platform_test  # test world (no shared businesses)
py generate_platform_data.py --small                           # small world for the automated checks
py train_manip.py                                              # model -> models/v2 (report.md, training_curves.svg)
py evaluate_platform.py                                        # -> TESTING_RESULTS.md (full tables)
py test_platform.py                                            # 11 automated checks
py test_app.py                                                 # existing API checks
py reader.py                                                   # announcement reader on 30 real posts
py matching.py ; py legal_rag.py                               # product matching, legal RAG self-test
```

## Summary (test world: 1,167 promotions, businesses never seen in training; Wilson 95% intervals)

| What | Result |
|---|---|
| Legal layer: `violation` status | precision 1.00 [0.99–1.00], recall 1.00 [0.98–1.00] |
| Legal layer: per violation type | 0.93–1.00 (pump: 4 of 54 marked `suspected` instead) |
| Legal layer: honest cases | 0 marked `violation`; 134 of 773 `minor_deviation` (old price ≤ 5% above a one-day dip) |
| 31–60-day loophole (legal under the 30-day rule) | legal layer `suspected` 0.66; model catches 1.00 [0.92–1.00] |
| Manipulation model vs rules (score ≥ 40) | precision 1.00 vs 0.44, recall 1.00 vs 0.96 |
| Inspector queue precision@50 / @100 | 1.00 / 1.00 |
| 60% of receipt days missing | model recall 0.97, rules 0.85; 80% missing: 0.94 vs 0.65 |
| Announcement reader (rules) on 30 real posts | mean field accuracy 0.745 (empty answers 0.448); product name 0.17 |
| Product matching | announcement-style names → MXIK 0.987; real cross-shop pairs 0.833 (18 pairs) |
| Legal RAG | guard blocks invented quotes; template letters pass the guard; retrieval hit@5 5/6 |
| Automated checks | `test_platform.py` 11/11, `test_app.py` all passed |

## Real cases (`data/real/real_cases.csv`, 11 promotions of a real shop)

All 11 come out as **insufficient data → request the 30-day price record (187-23)**: we observed each product on
1–2 days, below the 7 days the 30-day rule needs. The model, seeing 4 of its 29 features, gives 0.59–0.68 for the
9 cases whose old price is 6–34% above our lowest observation and 0.15–0.18 for the 2 cases with ≤ 2%. These are
signs for an inspector, never a finding against the shop.

## Limitations (read before quoting any number)

1. **Simulated data.** Parts 1–4 measure how well the platform finds patterns we planted. The planted cases are
   separable by construction, so 0.99–1.00 says the pipeline works, not how it performs on real tax data.
   Real fiscal receipts and e-invoices (soliq.uz) are needed for a real measurement.
2. **Same generator for train and test.** Different businesses and seed, but the same rules of the world. A real
   shop can manipulate prices in ways the generator does not contain.
3. **Real test sets are small.** 30 labelled posts (one post = 3.3 points), 18 real matching pairs, 11 real
   promotions with sparse history and no ground truth.
4. **Minor deviations.** One-day price dips make the old price up to 5% above the 30-day lowest; literally this
   breaks 187-22, so the platform reports `minor_deviation` instead of hiding it. The inspector decides.
5. **Not tested here:** the Claude reader / letter drafting (no API key or `anthropic` package on this machine;
   the template and rules fallbacks are tested) and the QLoRA reader (runs on Kaggle; the notebook reports its own
   before/after numbers on the same 30 real posts).
6. **Promotions must be reported 10 days ahead** (tax authorities): not checkable from prices; only the
   `pre_registered` field of announcements is simulated.
