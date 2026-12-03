# Data schema (platform data, v2)

All data in `data/platform*/` is **SIMULATED** by `generate_platform_data.py`. Businesses are fictional
"... (demo)", STIRs are fake and start with 9, MXIK codes are fake and start with 999. Product names and
price levels of electronics / appliances are real public listings (Alif Shop, OpenShop: `data/real/catalog.csv`);
the shops that "sell" them here are fictional. No personal data: `consumer_id` is a random code per receipt.

Big tables are parquet (zstd); the loaders (`engine.read_table`, `soliq_mock.SoliqMock`) read
`<name>.parquet` if present, else `<name>.csv`. Period: 365 days, 2025-12-02 .. 2026-12-01.

## Tax data (what soliq.uz holds) — served by `soliq_mock.py`

### receipts.parquet — fiscal receipts (B2C), daily totals per retailer x product x day
| column | meaning |
|---|---|
| date | ISO date |
| retailer_stir | seller TIN (fake, 9...) |
| mxik | product code (MXIK / IKPU, fake) |
| receipts_count | receipts with this product that day |
| quantity | units sold |
| price_paid | price per unit paid, so'm, incl. VAT 12% |
| old_price_shown | crossed-out "old" price printed on the receipt; empty if no discount |
| discount_amount | old_price_shown − price_paid |
| discount_label | discount as shown, e.g. `-20%` |
| total_paid, vat_amount | so'm; VAT = total × 12/112 |

`soliq_mock.SoliqMock.receipts()` expands each day into individual receipts (deterministic): `receipt_id`,
`terminal_id`, `seller_tin`, `datetime`, `consumer_id` (random), and items with `transaction_id`, `mxik`, `name`,
`quantity`, `price`, `old_price_shown`, `discount_amount`, `discount_label`, `vat_rate`, `vat_amount`, `total`.
`transactions()` adds `purchase_price` (latest e-invoice, net of VAT), `purchase_invoice_id`, `margin_pct`,
`profit`. A 2-day example of this flat table: `transactions_sample.parquet`.

### einvoices.parquet — e-invoices (B2B): manufacturer → wholesaler → retailer
`invoice_id, date, seller_stir, buyer_stir, mxik, product_name, quantity, unit_price (net of VAT), vat_rate,
vat_amount, total_with_vat`.

## Reference data
- **businesses.csv** — `stir, name, role (manufacturer|wholesaler|retailer), region, size (small|medium|chain),
  shop_type (electronics|grocery|hyper), branches, has_business_account` (optional account that uploads a
  30-day price log).
- **products.csv** — `mxik, name, category, unit, base_cost, cost_source (real: shop sku | assumed),
  perishable, restricted (alcohol|tobacco|"")`. Categories: elektronika, maishiy texnika, oziq-ovqat,
  meva-sabzavot (agricultural, exempt from the 30-day rule), gigiena, kiyim, alkogol, tamaki.

## Discount announcements — promotions.csv
One row per planted promotion: `promo_id, retailer_stir, mxik, product_name, channel (website | telegram |
price_tag | pre_registration), lang (uz|ru), text, claimed_old_price, claimed_new_price, claimed_pct,
currency (UZS|USD; USD amounts are in dollars as announced), start, end, reason (expiring|""),
pre_registered, registered_on`.

## Answers (never shown to the app's users) — demo_truth.csv, demo_truth_businesses.csv
`promo_id, retailer_stir, mxik, start, end, promo_start, scenario, label_class, underlying_class, legal_basis,
gappy, is_fake, is_fake_clean`.

- **label_class**: `violation` (a rule is broken) · `suspected` (VM-75 187-22 3rd para, artificial raise:
  legal under the 30-day rule, the inspector decides) · `clean` · `insufficient_data` (receipts missing in the
  30 days before the promotion: the 30-day rule cannot be checked; `underlying_class` keeps the planted answer).
- **is_fake** = underlying class ≠ clean, with ~3% flipped (simulated inspector mistakes, for training only);
  **is_fake_clean** is the unflipped answer. Evaluate on `label_class` / `is_fake_clean`.
- `market_cost_increase` rows: price rises explained by purchase cost (no promotion) — must not be flagged.

| scenario | class | what happens | legal basis |
|---|---|---|---|
| honest_discount, honest_long, honest_small_saving, honest_label_rounding (±1–2 p.p.) | clean | old price = lowest of 30 days | — |
| honest_after_raise | clean | small raise held 31–45 days, then a deeper cut (real saving) | — |
| cost_justified_raise | clean | purchase cost +12–25% (e-invoices), shelf follows, 31–60 days later a small cut | — |
| expiring_clearance | clean | perishable goods, 1–3 days, −30…60% | — |
| agri_exempt | clean | agricultural product, old price = pre-harvest price | 187-22 2nd para (exempt) |
| pump_then_discount | violation | "Ishonch pattern": raise +30…60% for 7–25 days, then "−15…25%" (e.g. 20 → 30 → 24) | 187-22 2nd + 3rd para |
| raise_31_60_loophole | suspected | raise +15…40% without cost change held 31–60 days, then cut back to the old level | 187-22 3rd para |
| inflated_old_price | violation | old price 1.2–1.7× never charged | 187-22 2nd para, 187-25 |
| stale_old_price | violation | old price last charged 35–90 days before | 187-22 2nd para |
| old_not_lowest | violation | a lower price within the 30 days; discount counted from the higher regular price | 187-22 2nd para |
| endless_sale | violation | old price charged ≤ 3 days, sale runs 45–150 days | 187-22 2nd para |
| wrong_percent | violation | stated % exceeds the real % by 6–30 p.p. | 187-25 |
| usd_price | violation | announcement / price tag in US dollars | Advertising Law OʻRQ-776 art. 16 |
| restricted_goods_promo | violation | discount on alcohol or tobacco | 187-22 1st para; 60-3, 60-4, 20-6 |
| *any of the above* + gappy | insufficient_data | ≤ 4 receipt days in the 30 days before | 187-23 (30-day record on request) |
