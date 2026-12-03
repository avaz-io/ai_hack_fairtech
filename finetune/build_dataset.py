"""Build the QLoRA dataset for the announcement reader (text + post date -> fixed JSON).

  py finetune/build_dataset.py            # -> finetune/data/{train,val,test}.jsonl

train / val: SYNTHETIC posts with exact labels, written in the styles of real Uzbek shop posts (Uzbek Latin,
Russian, emojis, lists of several products, "N% gacha", sale-only prices, "new - old" order, arrows with a
discount amount, relative dates) plus the traps seen in real posts (monthly installments, cashback, gifts with
purchase thresholds, promo codes, store-wide events without a product). Product names: real public catalog
(data/real/catalog.csv) + basic groceries. Shops are never named.
test: the 30 hand-labelled REAL posts (data/raw/telegram_shops/examples_for_labeling.jsonl) - never trained on.
Each line: {"messages": [system, user, assistant]} in chat format (works with TRL SFTTrainer).
"""
from __future__ import annotations

import json
import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd  # noqa: E402

import config as C  # noqa: E402
from reader import FIELDS, INSTRUCTIONS, load_labelled  # noqa: E402

OUT = Path(__file__).resolve().parent / "data"
N_TRAIN, N_VAL = 2400, 240
GROCERY = ["Shakar 1 kg", "Kungaboqar yog'i 1 L", "Guruch lazer 1 kg", "Sut 2.5% 1 L", "Sariyog' 82% 200 g",
           "Tuxum 10 dona", "Makaron spagetti 400 g", "Choy qora 100 g", "Kofe Jacobs Monarch 95 g",
           "Сливочное масло 82% 400 г", "Майонез Провансаль 400 г", "Курица охлаждённая 1 кг", "Pishloq gollandskiy"]
EMOJI = ["🔥", "⚡️", "💥", "✨", "🎉", "🛍", "📢", "💰", "🏷", "👉", "✅", "❗️"]
WEEKDAYS_UZ = ["dushanba", "seshanba", "chorshanba", "payshanba", "juma", "shanba", "yakshanba"]
WEEKDAYS_RU = ["понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье"]
MONTHS_UZ = ["yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avgust", "sentyabr", "oktyabr", "noyabr", "dekabr"]
MONTHS_RU = ["января", "февраля", "марта", "апреля", "мая", "июня", "июля", "августа", "сентября", "октября", "ноября", "декабря"]


def money(x: int, rng) -> str:
    s = f"{x:,}"
    return s.replace(",", rng.choice([" ", " ", " ", ".", ","]))


def som(rng, lang) -> str:
    return rng.choice(["so'm", "so‘m", "сум", "sum", "so'm"]) if lang == "uz" else rng.choice(["сум", "сум", "so'm"])


def label(**kw) -> dict:
    base = dict(product=None, old_price=None, new_price=None, discount_pct=None, discount_upto=False,
                discount_amount=None, currency="UZS", start_date=None, end_date=None)
    base.update(kw)
    return {k: base[k] for k in FIELDS}


def period(rng, post: date, lang: str):
    """Offer period text + (start, end) ISO dates, or no period."""
    kind = rng.choice(["none", "none", "until", "range", "tomorrow", "today", "weekday", "month_end", "1111"])
    nxt = lambda wd: post + timedelta(days=(wd - post.weekday()) % 7)  # noqa: E731
    if kind == "until":
        e = post + timedelta(days=rng.randint(3, 25))
        t = (rng.choice([f"{e:%d.%m} gacha", f"{e.day}-{MONTHS_UZ[e.month - 1]}gacha", f"Aksiya {e:%d.%m.%Y} gacha amal qiladi"])
             if lang == "uz" else rng.choice([f"до {e:%d.%m}", f"Акция до {e.day} {MONTHS_RU[e.month - 1]}", f"по {e:%d.%m.%Y}"]))
        return t, None, e.isoformat()
    if kind == "range":
        s = post + timedelta(days=rng.randint(0, 3))
        e = s + timedelta(days=rng.randint(2, 14))
        t = (rng.choice([f"{s:%d.%m} – {e:%d.%m}", f"{s.day}-{MONTHS_UZ[s.month - 1]}dan {e.day}-{MONTHS_UZ[e.month - 1]}gacha",
                         f"Muddat: {s:%d.%m.%Y} – {e:%d.%m.%Y}"])
             if lang == "uz" else rng.choice([f"с {s:%d.%m} по {e:%d.%m}", f"с {s.day} по {e.day} {MONTHS_RU[e.month - 1]}"]))
        return t, s.isoformat(), e.isoformat()
    if kind == "tomorrow":
        d = post + timedelta(days=1)
        return ("Faqat ertaga!" if lang == "uz" else "Только завтра!"), d.isoformat(), d.isoformat()
    if kind == "today":
        return ("Faqat bugun!" if lang == "uz" else "Только сегодня!"), post.isoformat(), post.isoformat()
    if kind == "weekday":
        wd = rng.choice([5, 6])
        d = nxt(wd)
        return (f"Faqat {WEEKDAYS_UZ[wd]} kuni!" if lang == "uz" else f"Только в {WEEKDAYS_RU[wd]}!"), d.isoformat(), d.isoformat()
    if kind == "month_end":
        e = (post.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        return ("Oyning oxirigacha!" if lang == "uz" else "До конца месяца!"), None, e.isoformat()
    if kind == "1111" and post.month == 11 and post.day <= 11:
        s = date(post.year, 11, 11)
        e = s + timedelta(days=rng.randint(0, 2))
        return ("11.11 — katta chegirmalar kuni!" if lang == "uz" else "11.11 — день больших скидок!"), s.isoformat(), e.isoformat()
    return "", None, None


def example(rng, names: list[str], post: date) -> tuple[str, dict]:
    lang = "ru" if rng.random() < 0.35 else "uz"
    name = rng.choice(names)
    price = int(rng.choice([rng.randint(30, 900) * 1000, rng.randint(1, 40) * 100_000 + rng.choice([0, 99_000, 49_000])]))
    pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 35, 40, 50, 60, 70])
    old, new = price, int(round(price * (1 - pct / 100), -3))
    S, e1, e2 = som(rng, lang), rng.choice(EMOJI), rng.choice(EMOJI)
    ptxt, ps, pe = period(rng, post, lang)
    fluff = rng.choice(["", "Shoshiling, mahsulot soni cheklangan!" if lang == "uz" else "Количество ограничено!",
                        "Batafsil: havola bio'da" if lang == "uz" else "Подробнее по ссылке в профиле",
                        "Yetkazib berish bepul 🚚" if lang == "uz" else "Бесплатная доставка 🚚"])
    style = rng.choices(["old_new", "pct_new", "sale_only", "new_old", "arrow_amount", "upto", "list", "nasiya",
                         "cashback", "gift", "promo_code", "store_event", "usd"],
                        weights=[16, 12, 9, 7, 7, 10, 9, 7, 4, 4, 4, 6, 5])[0]
    lab = label(start_date=ps, end_date=pe)
    if style == "old_new":
        t = (f"{e1} {name}\nEski narx: {money(old, rng)} {S}\nYangi narx: {money(new, rng)} {S}" if lang == "uz"
             else f"{e1} {name}\nСтарая цена: {money(old, rng)} {S}\nНовая цена: {money(new, rng)} {S}")
        lab.update(product=name, old_price=old, new_price=new)
    elif style == "pct_new":
        t = (f"{name} — {pct}% CHEGIRMA! {e1}\nEndi atigi {money(new, rng)} {S}" if lang == "uz"
             else f"Скидка -{pct}% на {name}! {e1}\nТеперь всего {money(new, rng)} {S}")
        lab.update(product=name, new_price=new, discount_pct=pct)
    elif style == "sale_only":
        t = (f"{e1} {name}\nChegirmadagi narx: {money(new, rng)} {S}" if lang == "uz"
             else f"{e1} {name}\nЦена по акции: {money(new, rng)} {S}")
        lab.update(product=name, new_price=new)
    elif style == "new_old":
        t = f"{e1} {name}\n💸 {money(new, rng)} {S} - {money(old, rng)} {S}"
        lab.update(product=name, old_price=old, new_price=new)
    elif style == "arrow_amount":
        t = f"{e1} {name}\n{money(old, rng)} ➜ {money(new, rng)} {S} (−{money(old - new, rng)} {S})"
        lab.update(product=name, old_price=old, new_price=new, discount_amount=old - new)
    elif style == "upto":
        lo = rng.choice([5, 10, 15, 20])
        hi = max(lo + 5, pct)
        t = (rng.choice([f"{e1} {name} va boshqa mahsulotlarga {hi}% gacha chegirma!", f"{e1} {lo}–{hi}% gacha chegirmalar: {name}"])
             if lang == "uz" else rng.choice([f"{e1} Скидки до {hi}% на {name}!", f"{e1} Скидки от {lo}% до {hi}%: {name}"]))
        if rng.random() < 0.5:
            t += f"\n💰 {money(new, rng)} {S}"
            lab.update(new_price=new)
        lab.update(product=name, discount_pct=hi, discount_upto=True)
    elif style == "list":
        others = rng.sample(names, 2)
        rows = [(name, old, new)] + [(o, (p := int(rng.randint(5, 300) * 10_000))) and (o, p, int(round(p * 0.8, -3)))
                                     for o in others]
        rows = [(r[0], r[1], r[2]) if len(r) == 3 else r for r in rows]
        lines = [f"{i + 1}️⃣ {n}\n{money(o, rng)} → {money(nw, rng)} {S}" for i, (n, o, nw) in enumerate(rows)]
        head = "Siz uchun 3 ta foydali taklif:" if lang == "uz" else "3 выгодных предложения:"
        t = f"{e1} {head}\n" + "\n".join(lines)
        lab.update(product=name, old_price=old, new_price=new)
    elif style == "nasiya":
        monthly = int(round(new / rng.choice([6, 12, 24]), -3))
        t = (f"{e1} {name}\nNarxi: {money(new, rng)} {S}\nNasiyaga oyiga {money(monthly, rng)} {S}dan!" if lang == "uz"
             else f"{e1} {name}\nЦена: {money(new, rng)} {S}\nВ рассрочку от {money(monthly, rng)} {S} в месяц!")
        lab.update(product=name, new_price=new)
    elif style == "cashback":
        cb = rng.choice([3, 5, 7, 10])
        t = (f"{e1} Bank kartasi bilan to'lovda {cb}% cashback!" if lang == "uz" else f"{e1} {cb}% кешбэк при оплате картой!")
        lab.update(discount_pct=cb)
    elif style == "gift":
        thr = rng.choice([200_000, 300_000, 500_000])
        t = (f"{e1} {money(thr, rng)} {S}dan ortiq xarid qilganda {name} sovg'a!" if lang == "uz"
             else f"{e1} При покупке от {money(thr, rng)} {S} — {name} в подарок!")
        lab.update(product=name)
    elif style == "promo_code":
        amt = rng.choice([50_000, 100_000, 150_000, 200_000])
        code = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) + str(rng.randint(10, 99))
        t = (f"{e1} {name} uchun promokod {code} — {money(amt, rng)} {S} chegirma!" if lang == "uz"
             else f"{e1} Промокод {code} на {name} — скидка {money(amt, rng)} {S}!")
        lab.update(product=name, discount_amount=amt)
    elif style == "store_event":
        t = (f"{e1} Barcha mahsulotlarga katta chegirmalar! Do'konlarimizga tashrif buyuring." if lang == "uz"
             else f"{e1} Большие скидки на весь ассортимент! Ждём вас в магазинах.")
        if rng.random() < 0.5:
            t = t.replace("katta", f"{pct}% gacha" if lang == "uz" else f"до {pct}%").replace("Большие", f"Скидки до {pct}%,")
            lab.update(discount_pct=pct, discount_upto=True)
    else:  # usd
        uo, un = max(20, old // 12_700), max(10, new // 12_700)
        t = f"{e1} {name}\n${uo} → ${un}  -{pct}%"
        lab.update(product=name, old_price=uo, new_price=un, discount_pct=pct, currency="USD")
    parts = [t] + ([ptxt] if ptxt else []) + ([fluff] if fluff else []) + ([f"{e2} #chegirma #aksiya"] if rng.random() < 0.3 else [])
    if ptxt == "" and style in ("store_event", "cashback"):
        lab.update(start_date=None, end_date=None)
    return "\n".join(parts), lab


def chat(text: str, post: str, lab: dict) -> dict:
    return {"messages": [{"role": "system", "content": INSTRUCTIONS},
                         {"role": "user", "content": f"Post date: {post or 'unknown'}\n\n{text}"},
                         {"role": "assistant", "content": json.dumps(lab, ensure_ascii=False)}]}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(42)
    cat = pd.read_csv(C.DATA_DIR / "real" / "catalog.csv")
    names = [str(n)[:70] for n in cat.name.dropna().unique()] + GROCERY * 20
    OUT.mkdir(parents=True, exist_ok=True)
    real = load_labelled()
    real_texts = {r["text"].strip() for r in real}
    rows = []
    for i in range(N_TRAIN + N_VAL):
        post = date(2026, 1, 1) + timedelta(days=rng.randint(0, 340))
        text, lab = example(rng, names, post)
        assert text.strip() not in real_texts
        rows.append(chat(text, post.isoformat(), lab))
    for name, part in (("train", rows[:N_TRAIN]), ("val", rows[N_TRAIN:])):
        (OUT / f"{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in part) + "\n", encoding="utf-8")
    test = [chat(r["text"], (r.get("date") or "")[:10], r["label"]) for r in real]
    (OUT / "test.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in test) + "\n", encoding="utf-8")
    print(f"train {N_TRAIN}, val {N_VAL} (synthetic), test {len(test)} (real, hand-labelled) -> {OUT}")
    ex = rows[3]["messages"]
    print("\nexample input:\n" + ex[1]["content"] + "\n\nexample output:\n" + ex[2]["content"])


if __name__ == "__main__":
    main()
