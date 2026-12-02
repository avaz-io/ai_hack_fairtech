# Chegirma Detektor — AI-12 "Soxta chegirmalarni aniqlash" (Raqobat qo'mitasi hackathon)

## Goal
Detect fake discounts in Uzbekistan retail prices and explain them. Two users:
1. Consumer: checks a product+shop (or a price-tag photo) -> "this -40% is really -3%" + what to do.
2. Committee inspector: dashboard of all promotions ranked by risk, evidence, CSV export, case report.

## Legal rules we check (Chakana savdo qoidalari, VM 13.02.2003 No.75, amended 21.10.2025, https://lex.uz/docs/-243235)
- "Price before discount" must be the LOWEST price of the 30 days before the discount (agricultural products exempt).
- Artificially raising a price, then presenting the cut as a discount, is prohibited.
- Seller must keep 30-day price records and show them to a consumer on request.
- The discount must be stated exactly (% or amount).
- Promotions must be reported to the tax authorities 10 days ahead (not checkable from prices; pitch only).

## Stack
- Python 3.11+, FastAPI + uvicorn, pandas, numpy, scikit-learn
- Frontend: one static/index.html, vanilla JS, charts as inline SVG, no CDN
- Claude API (anthropic SDK, model claude-sonnet-5-5) ONLY for: reading price-tag photos, plain-language
  explanations, complaint/case-report drafts. The app must fully work without an API key.
- Dev machine: Windows + VS Code + PowerShell (py, .venv\Scripts\activate)

## Data format: data/prices.csv (one row per seller x product x day)
date, seller, product_id, product_name, category, price, old_price (crossed-out price, empty if no promo),
discount_label (e.g. "-30%", empty if none), url (optional)
The loader must accept uz/ru/en column aliases (sana, sotuvchi, narx, eski_narx, chegirma, цена, старая_цена...),
prices like "2 450 000" or "2,450,000", dates ISO or dd.mm.yyyy.

## Working rules
- Small steps. After each step: run the code, show the output, `git commit -m "step N: ..."`.
- Demo data is SIMULATED with fictional shops named "... (demo)". Never use real shop names for violations.
- Never commit .env or API keys.
- Thresholds live in config.py; all user-facing texts in i18n.py (uz / ru / en).
- Wording: "signs of a violation", never "proven".

- Commit messages: plain message only. Do NOT add "Co-Authored-By: Claude" or "Generated with Claude Code" lines.
- Commit locally after each step, but NEVER run `git push` unless I explicitly say "push now".
- Commit messages: plain message only, no "Co-Authored-By: Claude" or "Generated with Claude Code" lines.
- Open data from raqobat.gov.uz (data.egov.uz) lives in data/open/. Simulated shops are only for demonstrating detection.
## Updated scope (from the organizers)
Track products through the supply chain with tax documents:
- e-invoices (B2B): date, seller_stir, buyer_stir, mxik, product, qty, unit_price, vat
- fiscal receipts (B2C, QR): receipt_id, datetime, seller_stir, mxik, qty, price_paid, old_price_shown, discount_amount, vat
A fake discount = an "old price" that was never really charged, breaks the 30-day rule, or implies an impossible
markup over the seller's real purchase cost. Each business gets a trust score (0-100); violations create alerts
for BOTH the Committee (admin) and the business itself, which can respond.
Demo businesses are fictional ("... (demo)", fake STIRs starting with 9). Never attach simulated violations to real companies.