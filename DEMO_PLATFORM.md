# Platform demo (5 minutes)

All businesses are fictional "(demo)" and all data is SIMULATED. Login is a MOCK of OneID (same steps as the
real one: choose account → consent → code → token). The AI never decides: an inspector approves every case
(Law on Informatization art. 7-1, added by ZRU-1115).

**Start**

```
py -m uvicorn platform_app:app --port 8010     # open http://127.0.0.1:8010 , pick UZ / RU / EN in the header
py platform_app.py --reset                     # after a rehearsal: forget all clicks, recreate the simulated history
```
First start analyses the year of receipts (~2 min, then cached). Data: `data/platform_demo` (60 shops, 365 days);
for the full 150-shop world set `CHEGIRMA_PLATFORM_DATA=data/platform` (needs ~3 GB free RAM).

### 1. Consumer, no login (30 s)
*Check a receipt* → click an example receipt. The verdict shows "−25% on the receipt, real discount: 0%", the
30-day lowest price, a price chart and what to do (ask for the 30-day record, 187-23). QR links
(`https://ofd.soliq.uz/check?...R-…`) work too.

### 2. Inspector (2 min)
*Log in* → OneID (MOCK) → **Inspektor 1** → *Allow*.
- **Dashboard**: promotions analysed, new cases, confirmed in 12 months, correction rate and days, charts by month,
  by violation type, company colours.
- **Case queue** (status *New*, priority *High*) → open a case:
  legal status with the cited point (VM-75 187-22 …), every sign with its evidence (receipt dates, e-invoice
  numbers), the **AI estimate** with SHAP reasons (marked "AI does not decide"), the announcement text, and the
  price chart (shop price, shown old price, 30-day lowest, other shops, purchase cost).
- **Approve & send warning** → the letter opens: editable, with lex.uz quotes checked word for word → *Approve
  and send*. Status becomes *Warning sent*, deadline +10 days; the business gets an in-app + e-mail/SMS (mock)
  notification; the decision is saved as a training label (`data/labels/inspector_decisions.csv`).
- **Reject** needs a note (e.g. "short price dip") — also saved as a label.
- **Company ratings**: colour by confirmed violations per 100 promotions (12 months), the count rule next to it,
  days to correct, repeat offenders → company page with price monitoring per product.
- **Announcements**: paste a Telegram post → reader extracts product / prices / % / dates and matches the MXIK.
- **Integration (soliq.uz)**: the mock API returns paginated fiscal receipts and e-invoices for a TIN.

### 3. Business (1 min)
Log out → OneID → a **business** account.
- **My business**: colour rating, the Committee's warning with the same rule evidence (no AI estimate), letter,
  deadline → write an answer → *Send answer* (the inspector is notified; *Confirm correction* closes the loop).
- **Pre-register a promotion**: enter old / new price, %, dates → instant checks: reported 10 days ahead, old
  price ≤ 30-day lowest of its own receipts (187-22), exact % (187-25), not alcohol/tobacco, price in so'm,
  period stated.
- **30-day price record**: download the template (pre-filled from receipts) → upload → match with fiscal receipts.
- **API connection**: read-only key (stored only as a hash; mock, no request is sent).

### 4. Consumer report + moderation (1 min)
Log in as **Iste'molchi 1** → *Report a problem* (receipt number + text + photo) → status *Pending*.
Log in as an inspector → *Report moderation* → *Publish* → the report appears on the shop's public rating and
both the consumer and the business are notified.

### 5. Supervisor (30 s)
**Nazoratchi** → *Escalations* (deadline passed) → *Refer for an administrative case*; *Team*: workload,
approval rate and days to decision per inspector; *Reset the demo*.
