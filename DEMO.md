# 2-minute demo

One fake discount, followed from the customer's receipt to the Committee, through the supply chain, to the
business's answer. All shops are fictional "(demo)" businesses on **simulated** data.

**Before you start:** `uvicorn app:app`, open http://127.0.0.1:8000 and pick **EN** (or UZ / RU) in the header.

---

### 0:00 — Customer: "Is this −25% real?" (30 s)

1. Click **Customer** in the header.
2. Under *Examples*, click **`R-917954603-20261013-99973006443474239`**. You can also paste it and click **Check**.
3. Show the result:
   - Kamalak Market (demo), *Elektr choynak 1.7 L*. Receipt: old price **200 000**, paid **150 000**, **−25%**.
   - Headline: **"−25% on the tag, real discount: 0%"**. The lowest price in the 30 days before was 150 000 so'm
     (2026-09-13).
   - Signs: old price above the 30-day lowest price; old price never charged (not in 84 days of receipts); no real
     saving. Then *What you can do*.

> Say: *"The customer only needs the receipt QR. The receipts the shop already reports are its 30-day price
> record."*

### 0:30 — Committee: the alert (30 s)

4. Click **Committee**. Point at the key figures and the **Trust ranking**: Kamalak Market (demo) is among the
   lowest, at **0/100, very low trust**.
5. In **Alerts**, find the **critical** alert for Kamalak Market (demo), *Elektr choynak 1.7 L* (status *New*).
   Click the product name.
6. On the promotion page show:
   - **Rule score 100**, **model probability 0.98 (high)**, **final score 100**.
   - The **price chart**: the price was 150 000 for months, and the "old" 200 000 appears only on promotion days.
   - The list of signs with evidence (receipt dates, e-invoice numbers) and the **legal basis** (VM No.75, as
     amended 21.10.2025).

### 1:00 — Supply chain: what did the shop pay? (30 s)

7. Click **⛓ Supply chain**. The chain is Volt Texnika Zavodi (demo) (manufacturer) → wholesaler → Kamalak Market
   (demo), built from e-invoices, with the markup at each step.
8. Go **Back** to the promotion. Show the sign **"Old price far above the purchase cost"**. The shop bought at
   **100 000 so'm** (excl. VAT, e-invoices EF-2026-000349 / EF-2026-001531). The "old price" would be a **79%**
   markup, while this shop normally works at about **21%**.

> Say: *"The rules show the discount is fake. The e-invoices show the old price was never a real price for this
> shop."*

### 1:30 — Business responds (30 s)

9. In the **Alert** box on the promotion page, click **Send to the business**. The status changes to *Sent to the
   business*, and the business has 10 days.
10. Click **Business**. In *Demo login*, choose **Kamalak Market (demo)**.
11. Show **Your trust score** and **What lowered your score**. The business sees the same rule-based evidence,
    including its own purchase cost, but no model-only signs.
12. Under **Alerts from the Committee**, type a response (e.g. *"The 200 000 price was the manufacturer's
    recommended price; we will correct the tags."*) and click **Respond**.
13. Click **Committee**, open the same alert, read the **Business's response**, and click **Close** or
    **Escalate** with a note. The **History** keeps every step.

> Close with: *"One receipt, one alert, one answer, all from tax data the state already has."*

---

**After a rehearsal:** the clicks above change `data/alerts.json`. To reset, stop the server and run
`git checkout -- data/alerts.json`.

**Backup links** (if a click goes wrong):
- Customer: `http://127.0.0.1:8000/#/customer/R-917954603-20261013-99973006443474239`
- Promotion: `http://127.0.0.1:8000/#/committee/promotion/917954603-99973006443474239-20261013`
- Supply chain: `http://127.0.0.1:8000/#/committee/chain/99973006443474239?r=917954603`
- Business: `http://127.0.0.1:8000/#/business/917954603`
