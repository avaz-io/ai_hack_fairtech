# Chegirma Detektor — finding fake discounts in tax data

**AI-12 "Soxta chegirmalarni aniqlash", Raqobat qo'mitasi hackathon**

A shop puts "−25%" on a kettle, but the crossed-out 200 000 so'm was never charged: customers paid 150 000 the
month before, and they still pay 150 000. Since 21.10.2025 the retail trade rules say the "price before discount"
must be the **lowest price of the previous 30 days**. Chegirma Detektor checks every promotion against data the
state already collects. **Fiscal receipts** show what customers actually paid and which old price was printed.
**E-invoices** show what the shop paid its supplier. For each promotion it reports **signs of a violation** with
the evidence and the legal basis. Each business gets a **trust score (0–100)**, and alerts go to both the
Competition Committee and the business, which can respond. A customer can check a receipt by its ID and see the
real discount. Everything runs locally with scikit-learn. No API key or internet connection is needed.

> **All data in this repository is SIMULATED.** Businesses named "… (demo)" are fictional, and their STIRs start
> with 9. No real company is linked to any simulated violation. Results are "signs of a violation", never proof.

## Run it (Windows / PowerShell, Python 3.11+)

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app
```

Open **http://127.0.0.1:8000**. The demo data (`data/`) and the trained models (`models/`) are committed, so nothing
needs to be generated first. Use the language buttons in the header for uz / ru / en. API docs are at `/docs`.
For a 2-minute walkthrough, see **[DEMO.md](DEMO.md)**.

## How it works

### 1. Supply chain from tax documents

| source | fields used | what it gives us |
|---|---|---|
| E-invoices (B2B) | date, seller STIR, buyer STIR, MXIK, qty, unit price (excl. VAT), VAT | manufacturer → wholesaler → retailer chain; the retailer's **real purchase cost** per product |
| Fiscal receipts (B2C, QR) | receipt id, date, seller STIR, MXIK, price paid, old price shown, discount amount, VAT | the price **actually charged** every day; the crossed-out price and the stated discount |

Consecutive promotion receipts of one shop × product are grouped into a **promotion episode**. A gap of more than
14 days starts a new episode. Every episode is checked against the shop's own receipts before it and against its
purchase cost from the e-invoices.

### 2. Rules with their legal basis

Legal basis: Retail trade rules, Cabinet of Ministers resolution No.75 of 13.02.2003, as amended 21.10.2025
([lex.uz/docs/-243235](https://lex.uz/docs/-243235)). Thresholds are in `config.py`. All texts are in `i18n.py`
(uz / ru / en).

| sign | what is checked | points | basis |
|---|---|---|---|
| Old price above the 30-day lowest price | crossed-out price > lowest price charged in the 30 days before the promotion (≥ 7 observed days, 1% rounding slack) | 40 | "price before discount" = lowest price of the previous 30 days |
| Old price was never charged | the crossed-out price does not appear in any receipt of the previous 90 days | 30 | same rule: the reference price never existed |
| Price pumped before the sale | price raised ≥ 10% shortly before the promotion, ≥ 5 p.p. more than the market, and the "sale" price is ≥ 97% of the price before the raise | 40 | ban on raising a price artificially and then presenting the cut as a discount |
| Endless sale | promotion running ≥ 45 days while the old price was charged on ≤ 3 days | 35 | the crossed-out price is not a real previous price |
| Stated discount does not match the prices | the % on the tag differs from the real % by > 3 p.p. | 40–55 | the discount must be stated exactly (% or amount) |
| No real saving | sale price < 2% below the 30-day lowest price | 25 | the "discount" gives the customer nothing |
| Old price far above the purchase cost | the old price's markup over the e-invoice cost is > 2× the business's normal markup | 25 | supporting evidence that the old price is artificial |
| Old price above the fair price *(model)* | old price > model fair price × 1.31 | 25 | soft sign, shown to the Committee only |

Agricultural products are exempt from the 30-day rule, so the two signs based on the 30-day lowest price are not
applied to them. The other signs still are. Two more rules can't be checked from
prices. Sellers must keep 30-day price records, and the receipts are those records: the customer view shows the
30-day lowest price. Promotions must also be reported to the tax authorities 10 days ahead, which would need the
notification data.

Rule score = sum of points, capped at 100. Levels: **critical ≥ 70, serious ≥ 40, warning ≥ 20**.

### 3. Three local models (scikit-learn, `train.py`)

1. **Fair-price model** (HistGradientBoostingRegressor). It predicts a shop's normal markup over purchase cost
   from cost, category, the shop's own past markup, its overall markup and the market price. It feeds the
   `old_vs_fair` feature and the soft "above fair price" sign.
2. **Fake-discount classifier** (HistGradientBoostingClassifier). It uses 16 features per promotion: old/sale price
   vs the 30-day lowest, margins over cost, price raise before the sale, market moves, label gap, how often the old
   price was really charged, and more. Output: probability *p*.
3. **IsolationForest**. An unsupervised "unusual promotion" score that adds 5 points.

### 4. Combined score

`final = min(100, max(rule_part, 100·p if p ≥ 0.5) + 5 if unusual)`

Some signs are "soft" because they depend on noisy price history: no real saving, above the fair price, or an old
price at most 5% above the 30-day lowest. If only soft signs fired and the model is clearly negative (p < 0.5),
their points count × 0.25. Hard signs are **never** damped by the model: never charged, impossible markup, pump,
endless sale, label gap. The explanation always comes from the rule signs, and the model adds a confidence (high /
medium / low).

### 5. Trust score per business (0–100)

`trust = 100 × Π (1 − final_score / 100)` over the business's promotions with rule-based signs. One promotion at
risk 45 gives 55, and a second takes 45% of what is left. Older violations count less: full weight for 30 days
after the promotion ends, then down to 25% at 180 days. A promotion flagged by the model alone does **not** lower
the score, because there is no evidence the business could see or answer.

### 6. Alerts for the Committee and the business

- **Promotion alerts** (rule-based signs) go to both sides. The Committee can *send* an alert to the business,
  which then has **10 days** to *respond* with price history, documents or an explanation. After that the alert
  shows "deadline passed". The Committee then *closes* or *escalates* it, and every step is kept in the history.
- **Trust alerts** fire when a business falls below 70 (warning), 50 (inspection) or 30 (serious case).
- **Model-only review items** (the model is confident, but no rule fired) are shown to the Committee only.

Who sees what:

| view | sees |
|---|---|
| **Committee** | everything: ranked promotions, evidence, price chart, supply chain, model scores, CSV export |
| **Business** | its trust score, what lowered it, alerts sent to it, a response form; rule signs including purchase-cost signs from its own e-invoices; no model-only signs |
| **Customer** | receipt id → stated vs real discount, which signs fired, what to do; no tax-document details |

## Results — SIMULATED data

The numbers below come from [`models/report.md`](models/report.md). They are measured on data generated by
`train.py`. TRAIN and TEST use different seeds and **different businesses**. The data includes price noise, "…900"
rounding, honest promotions close to the thresholds, subtle fakes and about 3% flipped labels. The numbers show
that the method finds the injected patterns. **They are not a measurement on real retail data.**

TEST set: 203 promotions, 48 labelled fake (labels as given, with noise).

| | precision | recall | F1 | ROC-AUC |
|---|---|---|---|---|
| rules only | 0.60 | 0.92 | 0.73 | 0.938 |
| model only (p ≥ 0.5) | 0.93 | 0.77 | 0.84 | 0.949 |
| simple max(rule, 100·p) | 0.55 | 0.94 | 0.69 | 0.949 |
| **combined (final score ≥ 20)** | **0.93** | **0.88** | **0.90** | **0.953** |

With the label noise removed, the combined score gets F1 0.94 (precision 0.91, recall 0.98). Rules alone catch
almost every fake, but their false alarms are mostly old prices a few percent above a one-day price dip. The model
removes most of those false alarms without hiding any hard sign. On the hand-made demo set in `data/` (18
promotions), rules and combined are both 9/9 with no false alarms. Limitations of the models themselves: the
fair-price model does **not** beat the simple "shop's own past markup" baseline (1.99% vs 1.93% MAPE). On this
data the "above fair price" sign alone adds false alarms. Both are reported as is in `models/report.md`.

## Open data used

From data.egov.uz (Competition Committee), in `data/open/`, downloaded by `fetch_open_data.py`. Details are in
[`data/open/README.md`](data/open/README.md).

- **Average prices of basic goods** (35 products, one date) and **food prices by region** (undated). These are
  market-level price benchmarks only.
- **Consumer complaints by sector**: trade and catering is the 2nd-largest sector (6,246 complaints).
- **Register of violators**: shows how the Committee records a violation (legal basis, content, date). These are
  real companies, so they are **not** used in the demo data.
- **Test purchase results** (452 quality tests): evidence that the Committee already runs test purchases.

None of these open datasets has per-shop daily prices or crossed-out prices. That is why the detector needs receipt
and e-invoice data, and simulates it for the demo.

## Limitations and the real Soliq data needed

- **Everything is measured on simulated data.** Real precision and recall are unknown until we test on real
  receipts and on cases the Committee has already decided. The thresholds and models must then be re-tuned.
- **Data needed from the Tax Committee (Soliq):**
  - Fiscal receipt lines (OFD): MXIK, price paid, the old price / discount fields where the cash register records
    them, and the fiscal sign / QR id.
  - E-invoices (ESF): seller and buyer STIR, MXIK, qty, unit price, VAT.
  - The taxpayer register: STIR → name, region, activity.
  - Promotion notifications, to check the "report 10 days ahead" rule.
- Receipt ids here use a demo format (`R-<STIR>-<yyyymmdd>-<MXIK>`). A real system would read the fiscal QR code.
- If cash registers do not print the crossed-out price, the old price has to come from somewhere else: shelf-tag
  photos, online shop pages, or test purchases.
- Purchase cost is the latest e-invoice unit price. It ignores supplier bonuses, returns and logistics, so the
  purchase-cost sign is supporting evidence only.
- Days without sales reduce coverage. A promotion with fewer than 7 observed days in the 30-day window is not
  judged on the 30-day rule.
- Login is a demo switch with no authentication. A real deployment needs OneID or e-signature, and Committee roles.
- Planned, not built yet: Claude API features for reading price-tag photos, plain-language explanations and drafts
  of complaints and case reports. `ANTHROPIC_API_KEY` in `.env` is read by `config.py`, and the app works without
  it.

## For developers

```powershell
python generate_demo_data.py      # hand-made demo set -> data/ (seed 2026)
python engine.py                  # rules (+ local models if models/ exists), ranked promotions
python evaluate.py                # precision / recall against data/demo_truth.csv
python trust.py                   # business trust scores (0-100), ranking before/after time decay
python alerts.py                  # alerts for the Committee and the businesses -> data/alerts.json
python alerts.py send promo-0001                  # Committee -> business
python alerts.py respond promo-0001 "answer"      # the business answers
python alerts.py close promo-0001 "note"          # or: escalate promo-0001 "note"
python train.py                   # generates data/train + data/test, trains local models -> models/
uvicorn app:app --reload          # web app + API on http://127.0.0.1:8000 (interactive docs: /docs)
python app.py data/test           # the same on the TEST set (after train.py)
python test_app.py                # every API endpoint through FastAPI's TestClient
```

Demo login (no real authentication): header `X-Role: committee`, or `X-Role: business` + `X-Stir: <STIR>`
(or `?role=committee`, `?role=business&stir=917954603`). Texts: `?lang=uz|ru|en`. A customer checks a receipt
without a login: `/api/receipt/R-917954603-20261013-99973006443474239`.

- `config.py`: paths, thresholds, flag weights
- `i18n.py`: all user-facing texts (uz / ru / en)
- `generate_demo_data.py`: simulated businesses, e-invoices, receipts and ground truth
- `engine.py`: purchase-cost chain, promotion episodes, rule flags with evidence, combined score
- `ml.py`, `train.py`: local models and their metrics → `models/report.md`
- `trust.py`: per-business trust score with time decay
- `alerts.py`: `data/alerts.json`, alert workflow and response deadline
- `evaluate.py`: comparison with `demo_truth.csv`
- `app.py`: FastAPI endpoints for the Committee, the business and the customer. `test_app.py` checks every endpoint
- `static/index.html`: the whole frontend (vanilla JS, inline SVG charts, no CDN)
- `fetch_open_data.py`, `data/open/`: open data from data.egov.uz

## Team

| name | role | contact |
|---|---|---|
| _[Name]_ | _[role]_ | _[contact]_ |
| _[Name]_ | _[role]_ | _[contact]_ |
| _[Name]_ | _[role]_ | _[contact]_ |

## Platform (v2): full workflow app

`platform_app.py` + `static/platform.html` — the whole platform on SIMULATED tax data (fictional "(demo)" shops):
mock soliq.uz connector, mock OneID login (inspector / supervisor / business / consumer), deterministic legal
rules with lex.uz citations, LightGBM manipulation model with SHAP reasons, inspector approval workflow
(approve / reject → training labels, warning letter with verbatim citations, deadline, correction, escalation),
notifications (in-app + mock e-mail/SMS), company colour rating (confirmed violations per 100 promotions over 12
months, plus the count rule), price monitoring charts, announcement reader, consumer receipt check and moderated
reports, business pre-registration check, 30-day price-record upload, read-only API connection. uz / ru / en.

```
py generate_platform_data.py --retailers 60 --seed 11 --out data/platform_demo   # demo world (app default)
py train_manip.py                                                                 # model -> models/v2
py -m uvicorn platform_app:app --port 8010                                        # http://127.0.0.1:8010
py test_platform_app.py ; py test_platform.py                                     # 10 + 11 checks
```
Click path: `DEMO_PLATFORM.md`. Data schema: `data/SCHEMA.md`. Test results and limitations: `TESTING.md`.
