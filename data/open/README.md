# Open data from data.egov.uz (Competition Committee)

Downloaded by `fetch_open_data.py` on 2026-12-02 (CSV export, `fileType=4`). All files were UTF-8 (with BOM);
they are saved here as plain UTF-8. Column names and values are in Uzbek (Latin). Prices are in so'm.

Rerun: `python fetch_open_data.py --force` (re-download) or `--inspect` (only print summaries).

> Note: what the files contain does not always match the dataset titles on the portal. The descriptions
> below are based only on the downloaded files.

## 1. `avg_prices_basic_goods.csv` — id `610b8b101a64fdd0373a8f5c`

- **Contents:** 1 row × 37 columns. The columns are `№`, `Sana` (date) and 35 product columns. Each product
  column holds one price, e.g. `Qolipli non (600 gr)` 3500, `Shakar (kg)` 12000, `Tuxum (dona)` 1100,
  `Mol goʼshti (lahm, suyaksiz) (kg)` 150000.
- **Date:** a single day, `2026-02-12`. There is no time series.
- **Products:** food (bread, flour, oils, sugar, milk, eggs, rice, pasta, meat, potato, onion, carrot,
  butter, buckwheat, baby food) and hygiene goods (masks, antiseptic, wipes, diapers, toilet paper, chlorine,
  toothpaste, soap, ethyl alcohol, washing powder).
- **Missing:** region, store and source/method.
- **Use:** a coarse nationwide reference price for one date. It could serve as a sanity check on the "market price"
  (e.g. a crossed-out price far above this level). It can't be used for 30-day history.

## 2. `food_price_dynamics.csv` — id `610b8ba01a64fdd0373a8f5e`

- **Contents:** 35 rows (products) × 19 columns. The columns are `№`, `ID`, `Mahsulot nomi` (product),
  `O‘lchov birligi` (unit: dona/kg/litr), `Respublika bo‘yicha. O‘rtacha` (national average), and one column
  each for Tashkent city, Karakalpakstan and the 12 regions.
- **Not dynamics:** despite the portal title, the file has **no date column and no years**. It is one
  cross-section of prices by region.
- **Products:** the same 35 products as dataset 1, but the numbers differ (e.g. sugar 15000 here vs 12000 in
  dataset 1; beef boneless 80000 vs 150000). So it is a different, undated survey.
- **Questionable values:** some region values look odd and should be treated with caution. For example,
  `Kir yuvish kukuni` is 15875 nationally but 3000 in Tashkent city, and `Xojatxona qog‘ozi` is 4275 vs 750.
- **Use:** regional price-level benchmarks (e.g. "this shop's price vs the regional average"), but only as
  rough context because the survey date is unknown. It does not support any check of price changes over time.

## 3. `consumer_complaints_by_sector.csv` — id `610b90491a64fdd0373a8f7a`

- **Contents:** 1 row × 5 columns. These are complaint counts by sector:
  - `Uy joy kommunal, transport` (housing/utilities, transport): 13035
  - `Savdo va umumiy ovqatlanish` (trade and catering): 6246
  - `Aloqa va ijtimoiy xizmatlar` (communications and social services): 616
  - `Reklama va boshqa sohalar` (advertising and other): 56
- **Missing:** period, region and complaint type.
- **Use:** pitch context only, e.g. "trade and catering is the 2nd-largest complaint sector (6,246)".
  The file has no breakdown by complaint type, so it doesn't show how many complaints concern discounts.

## 4. `violators_register.csv` — id `610b90b31a64fdd0373a8f7e`

- **Contents:** 7 rows × 6 columns. The columns are `№`, `ID`, `Xo‘jalik yurituvchi sub’ekt nomi` (company
  name; the header has a trailing tab), `Qonunbuzilish tarkibi` (legal basis), `Huquqbuzarlik mazmuni`
  (violation) and `Qonunbuzilishi holati aniqlangan vaqt` (date found).
- **Violations:** all 7 are breaches of the **Law on Advertising, articles 16 and/or 35**, with content
  "Noto'g'ri reklama berganlik" (improper advertising). None mention discounts or retail price rules.
- **Dates:** 2025-01-31 .. 2025-12-02.
- **Use:** an example of how the Committee records a violation (legal basis + content + date). It could inform
  the structure of our case report. These are **real companies**, so they must not appear in demo data or be
  linked to any simulated discount violation.

## 5. `test_purchase_results.csv` — id `610b91051a64fdd0373a8f80`

- **Contents:** 452 rows × 9 columns. The columns are `№`, `ID`, `Mahsulot nomi` (product), `Savdo nomlari`
  (brand), `Ishlab chiqaruvchi` (producer; `-` or empty in 35 rows), `O‘tkazilgan nazorat xaridlari`
  (test-purchase date), `Sinovga topshirilgan vaqti` (sent to lab), `Sinovning tugash vaqti` (test finished)
  and `Sinov natijalari` (result).
- **Dates:**
  - Purchase and lab dates run 2024-01-23 .. 2025-06-30.
  - The finish date runs 2025-01-10 .. 2025-06-30 where filled.
  - The finish date is not a date in 139 rows: `-` (74), `jarayonda` (in progress, 60) and a few result words
    (`Mos kelmaydi`, `muvofiq`), which look like shifted cells.
- **Results:** `Muvofiq` (compliant) 239 + `muvofiq` 10, `Muvofiq emas` (non-compliant) 86, `jarayonda`
  (in progress) 117.
- **Products:** free text with inconsistent spelling. The most frequent are medicines (`dori vositasi`/
  `dori vositalari`/`dori`), cement, table salt (`osh tuzi`/`tuz`), petrol (`benzin`, `bezin (yoqilg‘i) 92-ai`),
  sausage and dairy.
- **Use:** these are product **quality/conformity** tests, not price or discount checks. The file is useful
  only as evidence that the Committee already runs test purchases. A "test purchase" mode in our tool
  (record shelf price and crossed-out price) would fit that workflow.

## Summary for Chegirma Detektor

- **No discount data:** none of these datasets contain per-shop, per-day prices or old/crossed-out prices, so
  none of them can feed the 30-day lowest-price check directly. Our detector still needs `data/prices.csv`
  (simulated demo data, or data scraped and collected later).
- **What is usable:**
  - Datasets 1 and 2 give market-level price benchmarks for ~35 basic goods (one national snapshot dated
    2026-02-12, and one undated regional snapshot).
  - Datasets 3–5 are pitch and process context.
