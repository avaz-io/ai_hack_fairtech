# Real data (step 1)

All sources are public. Collectors obey robots.txt, send `User-Agent: research-collector/1.0`, wait 2–3 s between requests to one host, never log in or bypass bot checks, and store no personal data (phone numbers in posts are replaced with `[phone]`; Open Prices user names are dropped). Shops named here are real retailers whose **public** prices were observed; any rule check on them is "signs of a violation, pending inspector review", never proof.

## 1. Live shop prices — `data/raw/live_shops/price_obs.csv`
`python collect/live_shops.py` — Alif Shop (`alifshop.uz/ru/moderated-offer/*`, price and crossed-out price from the page's Nuxt data, JSON-LD for name/seller/category) and OpenShop (`openshop.uz/shop/product/*`, `price.total`, `old_price`, `discount_started_at/ended_at`). URLs from each shop's sitemap; priority categories first. Idempotent per day: **run it daily** to build real 30-day histories.

| shop     |   rows |   products |   with_old | first      | last       |
|:---------|-------:|-----------:|-----------:|:-----------|:-----------|
| alifshop |   1205 |       1203 |        488 | 2026-12-03 | 2026-12-03 |
| openshop |   1215 |       1215 |         43 | 2026-12-03 | 2026-12-03 |

Products observed on 2+ dates: 0; 5+ dates: 0

## 2. Archived price history — `data/raw/wayback_shops/price_obs.csv`
`python collect/wayback_shops.py` — Internet Archive CDX listing of both shops' product pages, then raw copies (`/web/<ts>id_/<url>`), one per product per day, products with most distinct dates first, 1 request / 2.5 s. Only archive copies are fetched.

- `cdx_alifshop_uz_moderated-offer.txt`: 3,296 captures
- `cdx_alifshop_uz_ru_moderated-offer.txt`: 3,397 captures
- `cdx_alifshop_uz_uz_moderated-offer.txt`: 1,739 captures
- `cdx_openshop_uz_shop_product.txt`: 15,095 captures

| shop     |   rows |   products |   with_old | first      | last       |
|:---------|-------:|-----------:|-----------:|:-----------|:-----------|
| alifshop |     17 |          2 |         11 | 2025-03-20 | 2026-06-08 |
| openshop |    581 |         68 |         42 | 2022-05-19 | 2026-11-11 |

Products observed on 2+ dates: 70; 5+ dates: 69

## 3. Telegram shop channels — `data/raw/telegram_shops/`
`python collect/telegram_shops.py` — public web preview `t.me/s/<channel>`, text only, up to 300 recent posts per channel, phones scrubbed; promo posts flagged by regex (chegirma, aksiya, скидк, -NN%, ...) with a first-pass list of money amounts. `examples_for_labeling.jsonl`: 30 posts labelled by hand (`python collect/label_examples.py`) — the seed TEST set for the discount-claim reader.

| username          | title                | category       |   posts |   promo_posts | first_date                | last_date                 |
|:------------------|:---------------------|:---------------|--------:|--------------:|:--------------------------|:--------------------------|
| artelelectronics  | Artel                | electronics    |     300 |            33 | 2024-07-10T11:50:24+00:00 | 2026-11-19T12:59:12+00:00 |
| openshop_uz       | OPENSHOP.UZ          | electronics    |     300 |            26 | 2026-09-20T11:38:16+00:00 | 2026-12-01T17:13:41+00:00 |
| alifshopuz        | Alif Shop Uzbekistan | electronics    |     300 |            28 | 2026-03-18T10:19:42+00:00 | 2026-12-01T14:04:29+00:00 |
| asaxiyuz          | Asaxiy Market        | electronics    |     300 |           112 | 2025-12-17T12:00:45+00:00 | 2026-11-28T12:56:38+00:00 |
| olchauz           | Olcha Market         | electronics    |     300 |            74 | 2024-01-30T06:03:20+00:00 | 2026-07-14T11:52:34+00:00 |
| samsunguzbekistan | Samsung Uzbekistan   | electronics    |     300 |            19 | 2025-06-12T13:31:38+00:00 | 2026-11-29T10:05:04+00:00 |
| texnomart         | texnomart            | electronics    |     300 |           192 | 2026-09-16T10:14:37+00:00 | 2026-12-02T07:54:14+00:00 |
| uzum_market       | Uzum Market          | electronics    |     300 |            71 | 2026-01-23T13:23:14+00:00 | 2026-12-02T07:34:59+00:00 |
| zoodmall_uz       | Zoodmall.uz          | electronics    |      66 |             2 | 2018-09-23T07:24:51+00:00 | 2023-10-30T21:15:52+00:00 |
| sellouz           | Sello_uz             | electronics    |     300 |            42 | 2024-04-24T07:56:59+00:00 | 2025-12-02T12:40:56+00:00 |
| infinixuzb        | Infinix Uzbekistan   | electronics    |      18 |             0 | 2021-10-19T18:50:19+00:00 | 2021-10-20T05:30:35+00:00 |
| xiaomi_uzbekistan | Xiaomi Uzbekistan    | electronics    |      13 |             0 | 2017-08-25T11:21:00+00:00 | 2017-08-26T17:28:53+00:00 |
| korzinkauz        | korzinka.uz          | grocery        |     300 |           202 | 2026-08-29T05:01:24+00:00 | 2026-12-02T14:02:43+00:00 |
| havasuz           | HAVAS                | grocery        |     300 |            39 | 2026-08-03T11:19:18+00:00 | 2026-12-02T07:20:07+00:00 |
| baraka_market     | Baraka_market        | grocery        |       9 |             2 | 2022-06-17T18:24:30+00:00 | 2022-06-20T16:42:43+00:00 |
| hoffuz            | HOFF uz              | furniture_home |      25 |             2 | 2020-11-26T19:01:32+00:00 | 2024-02-08T09:31:14+00:00 |

Total: 3431 posts, 844 promo posts. Excluded after checking: `alifshop` (Alif Shop Tajikistan), `terranova_uz` (news), `rich_uz` (info centre).

## 4. Legal corpus — `data/raw/laws/`
`python collect/laws.py` — lex.uz consolidated texts (lex.uz has no robots.txt), Uzbek Latin; `chunks.jsonl` = one chunk per point/article with chapter path and URL (for the RAG explainer).

| doc_slug                   | doc_number   | doc_date   | lang   |   chunks |
|:---------------------------|:-------------|:-----------|:-------|---------:|
| admin_code_excerpts        | MJtK         | 1994-09-22 | ru     |        4 |
| advertising_law            | OʻRQ-776     | 2022-06-07 | uz     |       53 |
| ai_amendments_zru1115      | OʻRQ-1115    | 2026-01-21 | ru     |        5 |
| competition_law            | OʻRQ-850     | 2023-07-03 | uz     |       52 |
| consumer_rights_law        | 221-I        | 1996-04-26 | uz     |       30 |
| res662_discount_amendments | VMQ-662      | 2025-10-21 | uz     |      142 |
| retail_rules_res75         | VMQ-75       | 2003-02-13 | uz     |      302 |

**Res. 75, point 187-22:**

> 187-22. Sotuvchi isteʼmolchilarning qiziqishini oshirish, sotuvni koʻpaytirish yoki boshqa maqsadlarda oʻzi realizatsiya qilayotgan tovarlarga nisbatan ragʻbatlantiruvchi aksiya yoki chegirmalar qoʻllashi mumkin, mazkur qoidalarning 20 6 , 60 3 va 60 4 -bandlarida keltirilgan holatlar bundan mustasno.
> Bunda sotuvchi tovarning chegirma narxgacha boʻlgan narxini koʻrsatgan taqdirda, chegirma hisoblanadi, aks holda chegirma hisoblanmaydi va tovar narxini arzonlashtirish sifatida baholanadi. Chegirmada koʻrsatilgan chegirma narxgacha boʻlgan narx chegirma eʼlon qilingunga qadar oxirgi 30 kundagi eng past narx boʻlishi lozim (qishloq xoʻjaligi mahsulotlari bundan mustasno).
> Sotuvchi sunʼiy ravishda narxlarni oshirib, keyinchalik arzonlashtirilgan narxlarni chegirma sifatida koʻrsatish orqali isteʼmolchilarni chalgʻitishi taqiqlanadi.
> Tovarlarga nisbatan ragʻbatlantiruvchi aksiya yoki chegirmalar qoʻllash holati ommaviy tadbir doirasida oʻtkazilsa, Vazirlar Mahkamasining “Ommaviy tadbirlarni tashkil etish va oʻtkazish tartibini yanada takomillashtirish chora-tadbirlari toʻgʻrisida” 2014-yil 29-iyuldagi 205-son qarori talablari qoʻllaniladi.

**Res. 75, point 187-23:**

> 187-23. Sotuvchi oʻz tovarlariga nisbatan chegirmalarni eʼlon qilishda tovarlar va narxlar hisobini yuritishga, tovarning oxirgi 30 kunda amalda boʻlgan narxlarini qayd etish hamda isteʼmolchining talabiga koʻra, mazkur maʼlumotlarni taqdim etishga majbur (qishloq xoʻjaligi mahsulotlari bundan mustasno).

**Res. 75, point 187-25:**

> 187-25. Sotuvchi tovarlar narxiga nisbatan chegirma qoʻllashda:
> chegirmani aniq foiz yoki summa shaklida belgilashi hamda tovar narxi oson aniqlanishi va aniq oʻqilishini taʼminlashi;
> isteʼmolchining talabiga koʻra, har bir tovar uchun chegirma narxgacha boʻlgan narx toʻgʻrisida aniq maʼlumot taqdim etishi;
> sotuvchi tovarning chegirma eʼlon qilingunga qadar oxirgi 30 kundagi eng past narxini tasdiqlovchi hujjatlar (dalillar) bilan asoslashi (qishloq xoʻjaligi mahsulotlari bundan mustasno);
> agarda chegirma narxda sotilishi nazarda tutilgan tovar soni cheklangan yoki mavsumiy yoxud mahsulotlarining holatiga bogʻliq boʻlsa (xizmat qilish muddati yoki yaroqlilik muddati yaqinlashgan, but boʻlmagan, mavsumiy sotish, eski zaxiralarni tugatish, qadoqlashning shikastlanishi va/yoki boshqa sabablar), bu haqida sotuvchi chegirma toʻgʻrisidagi maʼlumotda isteʼmolchilarni xabardor qilishi;
> chegirma narxning amal qilish muddati (boshlanish va tugash sanasi) aniq koʻrsatilishi, agar chegirma narx faqatgina muayyan sharoitlarda qoʻllanilsa, bu sharoitlar oldindan maʼlum qilinishi;
> agar chegirmani taqdim etish isteʼmolchidan shaxsga doir maʼlumotlarni berish yoki roʻyxatdan oʻtkazishni talab qilsa, sotuvchi shaxsga doir maʼlumotlar toʻgʻrisidagi qonunchilikka rioya etishi va isteʼmolchilarni ularning maʼlumotlarini qayta ishlash maqsadlari va shartlari toʻgʻrisida xabardor qilishi shart.

## 5. Open Prices — `data/raw/open_prices/prices_slim.parquet`
Open Food Facts *Open Prices* (ODbL), downloaded from Hugging Face `openfoodfacts/open-prices`; crowdsourced price tags/receipts with `price_is_discounted` and `price_without_discount` (mostly France/US/Nordics, EUR). Used only to calibrate how real discount claims compare with the same shop's own earlier prices. User names dropped.

352,443 rows; 35,675 discounted; 32,081 with a pre-discount price.

## 6. Earlier open data — `data/open/`
Committee / data.egov.uz open data (see `data/open/README.md`).

## Merged + measured — `data/real/`
`python unify.py` → `shop_prices.parquet` (one row per shop × product × date); `python calibrate.py` → `calibration.json` (numbers the synthetic generator copies), `catalog.csv` (real products for the generator), `real_cases.csv` (real promotions whose old price is above the shop's own lowest observed price in the previous 30 days — *pending inspector check*).

```json
{
 "shops": {
  "alifshop": {
   "products": 903,
   "share_with_old_price": 0.3976,
   "discount_pct": {
    "0.05": 3.49,
    "0.1": 5.08,
    "0.25": 10.0,
    "0.5": 18.3,
    "0.75": 27.4,
    "0.9": 34.04,
    "0.95": 40.83
   },
   "old_over_price": {
    "0.05": 1.0362,
    "0.1": 1.0533,
    "0.25": 1.1111,
    "0.5": 1.2245,
    "0.75": 1.3773,
    "0.9": 1.5159,
    "0.95": 1.691
   },
   "price_uzs": {
    "0.05": 399000.0,
    "0.1": 791192.0,
    "0.25": 1704500.0,
    "0.5": 3699000.0,
    "0.75": 7257000.0,
    "0.9": 15671000.0,
    "0.95": 21678650.0
   }
  },
  "openshop": {
   "products": 947,
   "share_with_old_price": 0.0391,
   "discount_pct": {
    "0.05": 2.16,
    "0.1": 2.86,
    "0.25": 4.6,
    "0.5": 10.4,
    "0.75": 16.0,
    "0.9": 25.94,
    "0.95": 28.88
   },
   "old_over_price": {
    "0.05": 1.0219,
    "0.1": 1.0292,
    "0.25": 1.0484,
    "0.5": 1.1158,
    "0.75": 1.1905,
    "0.9": 1.3506,
    "0.95": 1.4065
   },
   "price_uzs": {
    "0.05": 249000.0,
    "0.1": 348000.0,
    "0.25": 799000.0,
    "0.5": 2660000.0,
    "0.75": 7759500.0,
    "0.9": 18259200.0,
    "0.95": 25113700.0
   }
  }
 },
 "dynamics": {
  "pairs": 274,
  "products": 33,
  "median_gap_days": 34.0,
  "changes_per_30_days": 0.1575,
  "share_rises": 0.3265,
  "rise_size": {
   "0.05": 0.011,
   "0.1": 0.0134,
   "0.25": 0.0162,
   "0.5": 0.0216,
   "0.75": 0.0577,
   "0.9": 0.1752,
   "0.95": 0.4962
  },
  "fall_size": {
   "0.05": 0.0138,
   "0.1": 0.0158,
   "0.25": 0.0163,
   "0.5": 0.0312,
   "0.75": 0.0795,
   "0.9": 0.2162,
   "0.95": 0.299
  },
  "rule_check": {
   "promos_with_history": 11,
   "old_above_min30": 10,
   "share_old_above_min30": 0.9091,
   "sale_price_not_below_min30": 10
  }
 },
 "open_prices": {
  "rows": 341428,
  "discounted_rows": 31767,
  "share_discounted": 0.1025,
  "old_over_price": {
   "0.05": 1.0727,
   "0.1": 1.1111,
   "0.25": 1.1782,
   "0.5": 1.3063,
   "0.75": 1.5013,
   "0.9": 1.8624,
   "0.95": 2.0029
  },
  "checkable_with_30d_history": 728,
  "old_above_own_min30": 87,
  "share_old_above_own_min30": 0.1195
 }
}
```

## Caveats
- Live data starts on the day collection started; a real 30-day check needs ~30 daily runs.
- Wayback copies are irregular (days to months apart): a gap can hide a lower price, so real-data checks give *lower bounds* on violations.
- Alif Shop is a marketplace: `seller` is the partner shop; OpenShop sells its own stock.
- Telegram texts are marketing copy; amounts can be monthly instalments, not prices (see labelled examples).
- Laws: current consolidated text as of the download date; check lex.uz before citing in letters.
