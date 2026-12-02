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

## Layout

- `config.py` — paths, model, thresholds
- `data/` — `prices.csv` (seller x product x day), `demo_truth.csv`
- `static/` — frontend (`index.html`)
