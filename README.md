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
python trust.py                   # business trust scores (0-100), lowest first (+ check vs demo_truth.csv)
python train.py                   # generates data/train + data/test, trains local models -> models/
```

## Layout

- `config.py` — paths, model, thresholds, flag weights
- `i18n.py` — all user-facing texts (uz / ru / en)
- `generate_demo_data.py` — simulated businesses, e-invoices, receipts and ground truth
- `engine.py` — purchase-cost chain, promotion episodes, rule flags with evidence, risk score
- `trust.py` — per-business trust score (0–100) from the final combined risk (rules + model) of its promotions
- `ml.py`, `train.py` — local scikit-learn models (fair price, fake-discount classifier, IsolationForest);
  metrics in `models/report.md` (simulated data)
- `evaluate.py` — comparison with `demo_truth.csv`
- `data/` — demo data (`businesses`, `products`, `einvoices`, `receipts`, `demo_truth`), `open/` real open data
- `static/` — frontend (`index.html`)
