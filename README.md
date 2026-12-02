# Chegirma Detektor

Detects signs of fake discounts in Uzbekistan retail prices (AI-12, Raqobat qo'mitasi hackathon).
Checks promotions against the retail trade rules (VM No.75, amended 21.10.2025): the "price before
discount" must be the lowest price of the previous 30 days, and pumping a price before a "sale" is prohibited.

Demo data is simulated; shops named "... (demo)" are fictional.

## Setup (Windows / PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env   # optional: add ANTHROPIC_API_KEY for photo reading and AI explanations
```

The app works fully without an API key.

## Run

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
uvicorn app:app --reload          # web API on http://127.0.0.1:8000 (interactive docs: /docs)
python app.py data/test           # the same on the TEST set
python test_app.py                # every API endpoint through FastAPI's TestClient, with sample JSON
```

Demo login (no real authentication): header `X-Role: committee`, or `X-Role: business` + `X-Stir: <STIR>`
(or `?role=committee`, `?role=business&stir=917954603`). Texts: `?lang=uz|ru|en`. A customer checks a receipt
without a login: `/api/receipt/R-917954603-20261013-99973006443474239` (demo receipt id =
`R-<seller STIR>-<yyyymmdd>-<MXIK>`, one per shop × product × day).

## Layout

- `config.py` — paths, model, thresholds, flag weights
- `i18n.py` — all user-facing texts (uz / ru / en)
- `generate_demo_data.py` — simulated businesses, e-invoices, receipts and ground truth
- `engine.py` — purchase-cost chain, promotion episodes, rule flags with evidence, risk score
- `trust.py` — per-business trust score (0–100) from the final combined risk (rules + model) of its promotions,
  with time decay (full weight for 30 days, then down to 25% at 180 days)
- `alerts.py` — `data/alerts.json`: one alert per rule-backed promotion (Committee + business), trust-threshold
  alerts and model-only review items (Committee only); status workflow with checks; an alert unanswered
  `BUSINESS_RESPONSE_DAYS` (10) days after sending shows "deadline passed" and may be escalated
- `ml.py`, `train.py` — local scikit-learn models (fair price, fake-discount classifier, IsolationForest);
  metrics in `models/report.md` (simulated data)
- `evaluate.py` — comparison with `demo_truth.csv`
- `app.py` — FastAPI: Committee (overview, trust ranking, business, alerts + actions, promotion with chart series,
  e-invoice chain, model metrics, CSV export), business (`/api/me`, its alerts, respond), customer (receipt verdict;
  only receipt-based signs, no tax-document details); `test_app.py` checks every endpoint
- `data/` — demo data (`businesses`, `products`, `einvoices`, `receipts`, `demo_truth`), `open/` real open data
- `static/` — frontend (`index.html`)
