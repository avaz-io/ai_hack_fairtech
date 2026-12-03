"""Discount-announcement reader: post text (+ post date) -> fixed JSON.

  read(text, post_date)            Claude (claude-sonnet-5-5, JSON schema) if a key is configured, else rules
  read_rules(text, post_date)      regex / rules reader (no API, always available)
  py reader.py                     per-field accuracy on data/raw/telegram_shops/examples_for_labeling.jsonl
  py reader.py --llm               the same with Claude (needs ANTHROPIC_API_KEY or an `ant auth login` profile)

Output fields (FIELDS): product, old_price, new_price, discount_pct, discount_upto, discount_amount, currency,
start_date, end_date. Prices are per unit in the announced currency; dates ISO; null when not stated. Monthly
installments (nasiya / рассрочка), cashback, gifts and purchase thresholds are NOT prices or discounts.
The LLM only reads announcements; it never decides whether a discount is legal.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import config as C

FIELDS = ["product", "old_price", "new_price", "discount_pct", "discount_upto", "discount_amount", "currency",
          "start_date", "end_date"]
LABELLED = C.DATA_DIR / "raw" / "telegram_shops" / "examples_for_labeling.jsonl"
LLM_MODEL = "claude-sonnet-5-5"

SCHEMA = {
    "type": "object",
    "properties": {
        "product": {"type": ["string", "null"]},
        "old_price": {"type": ["integer", "null"]},
        "new_price": {"type": ["integer", "null"]},
        "discount_pct": {"type": ["number", "null"]},
        "discount_upto": {"type": "boolean"},
        "discount_amount": {"type": ["integer", "null"]},
        "currency": {"type": "string", "enum": ["UZS", "USD", "EUR", "RUB"]},
        "start_date": {"type": ["string", "null"]},
        "end_date": {"type": ["string", "null"]},
    },
    "required": FIELDS,
    "additionalProperties": False,
}

INSTRUCTIONS = """You read discount announcements of shops in Uzbekistan (Uzbek Latin/Cyrillic, Russian).
Return the FIRST advertised product's offer as JSON with exactly these fields:
- product: product name as written (brand + model), null if the post is about a whole store/category event
- old_price / new_price: price per unit before / after the discount, integers in the announced currency, null if absent
- discount_pct: the stated percent (number); for "up to N%" / "N% gacha" / "до N%" give N and set discount_upto true
- discount_amount: a stated discount sum (e.g. "-1 370 000 so'm", promo code worth 100 000), else null
- currency: UZS for so'm/сум/sum, USD for $ or "dollar", etc.
- start_date / end_date: ISO dates of the offer period; resolve relative dates ("ertaga", "faqat shanba", "11.11",
  "до конца месяца") using the post date; null if not stated
Not prices: monthly installment amounts (nasiya, oyiga, в рассрочку, /oy), cashback, gifts, purchase thresholds.
Do not guess: use null when the text does not state a value."""

UZ_MONTHS = {"yanvar": 1, "fevral": 2, "mart": 3, "aprel": 4, "may": 5, "iyun": 6, "iyul": 7, "avgust": 8,
             "sentyabr": 9, "oktyabr": 10, "noyabr": 11, "dekabr": 12, "январ": 1, "феврал": 2, "март": 3,
             "апрел": 4, "ма": 5, "июн": 6, "июл": 7, "август": 8, "сентябр": 9, "октябр": 10, "ноябр": 11, "декабр": 12}


# ---------------------------------------------------------------- rules reader
NUM = r"(\d{1,3}(?:[   .,]\d{3})+|\d{4,})"
CUR = r"(so['ʻ‘’`]?m|сум|sum|uzs|сўм)"
MONTHLY = re.compile(r"(oyiga|/\s*oy|nasiya|муддатли|в\s*рассрочку|рассрочк|в\s*месяц|/\s*мес|x\s*\d+\s*oy|kunlik)", re.I)


def _int(s: str) -> int:
    return int(re.sub(r"\D", "", s))


def _prices(text: str) -> list[tuple[int, int, str]]:
    """(position, amount, line) of so'm amounts that are not monthly installments or thresholds."""
    out = []
    for m in re.finditer(NUM + r"\s*" + CUR, text, re.I):
        line_start = text.rfind("\n", 0, m.start()) + 1
        line_end = text.find("\n", m.end())
        line = text[line_start:line_end if line_end >= 0 else None]
        ctx = text[max(0, m.start() - 40):m.end() + 25]
        if MONTHLY.search(ctx) or re.search(r"(dan ortiq|dan yuqori|от\s*$|свыше|xarid qilganda)", ctx, re.I):
            continue
        out.append((m.start(), _int(m.group(1)), line))
    return out


def _date(day: int, month: int, year: int | None, post: date) -> str | None:
    try:
        d = date(year or post.year, month, day)
    except ValueError:
        return None
    if year is None and d < post - timedelta(days=180):
        d = date(d.year + 1, month, day)
    return d.isoformat()


def _dates(text: str, post: date) -> tuple[str | None, str | None]:
    found = []
    for m in re.finditer(r"\b(\d{1,2})[./](\d{1,2})(?:[./](\d{2,4}))?\b", text):
        d, mo, y = int(m.group(1)), int(m.group(2)), m.group(3)
        if 1 <= d <= 31 and 1 <= mo <= 12:
            yy = int(y) + (2000 if y and len(y) == 2 else 0) if y else None
            if (x := _date(d, mo, yy, post)):
                found.append((m.start(), x))
    for m in re.finditer(r"\b(\d{1,2})[- ]?(?:dan\s+|gacha\s+)?([a-zа-яё]+)", text, re.I):
        word = m.group(2).lower()
        mo = next((v for k, v in UZ_MONTHS.items() if word.startswith(k) and len(k) >= 3), None)
        if mo and 1 <= int(m.group(1)) <= 31 and (x := _date(int(m.group(1)), mo, None, post)):
            found.append((m.start(), x))
    low = text.lower()
    if re.search(r"\bertaga\b|\bзавтра\b", low):
        found.append((low.find("ertaga") if "ertaga" in low else low.find("завтра"), (post + timedelta(days=1)).isoformat()))
    if re.search(r"\bbugun\b|\bсегодня\b|faqat bugun", low):
        found.append((0, post.isoformat()))
    ds = sorted(x for _, x in sorted(found))
    if not ds:
        return None, None
    if re.search(r"gacha|до\s+\d|по\s+\d", low) and len(ds) == 1:
        return None, ds[0]
    return ds[0], ds[-1]


def _product(text: str) -> str | None:
    skip = re.compile(r"(chegirma|aksiya|скидк|акци|narx|цена|so['ʻ‘’]?m|сум|%|http|@|#|yangi|faqat|только|"
                      r"xarid|sotuv|магазин|do['ʻ‘’]?kon|buyurtma|подробнее|batafsil|\?|!$)", re.I)
    for raw in text.split("\n"):
        line = re.sub(r"[^\w\s\"'ʻ‘’/().,+-]", " ", raw).strip(" -–—:|.")
        line = re.sub(r"\s+", " ", line)
        if len(line) < 4 or len(line) > 90 or skip.search(line):
            continue
        if re.search(r"[A-Za-z]{2,}.*\d|[A-Z][a-z]+ [A-Z0-9]", line) or re.search(r"\b[A-Z]{2,}\b", line):
            return line
    return None


def read_rules(text: str, post_date: str | date) -> dict:
    post = date.fromisoformat(str(post_date)[:10]) if str(post_date or "")[:10] else date.today()
    t = text.replace(" ", " ")
    res = dict.fromkeys(FIELDS)
    res["discount_upto"] = False
    res["currency"] = "USD" if re.search(r"\$\s*\d|\d\s*\$|\bdollar|\bдоллар|\busd\b", t, re.I) and not re.search(CUR, t, re.I) else "UZS"
    pct = re.findall(r"(?:-|–|−)?\s?(\d{1,2})\s?%(\s*gacha|\s*гача)?|до\s*(?:-|–)?\s?(\d{1,2})\s?%", t, re.I)
    if pct:
        p, upto, p_do = pct[0]
        res["discount_pct"] = float(p or p_do)
        allp = [int(a or c) for a, _, c in pct]
        if upto or p_do or re.search(r"\d\s*%?\s*[-–]\s*\d{1,2}\s*%", t):
            res["discount_upto"], res["discount_pct"] = True, float(max(allp))
    if re.search(r"cashback|кешбэк|кэшбек|keshbek", t, re.I):
        res["discount_pct"] = res["discount_pct"]       # cashback keeps the % (as labelled) but no prices
    usd = [(m.start(), float(m.group(1))) for m in re.finditer(r"\$\s?(\d+(?:[.,]\d+)?)", t)]
    prices = [(p, a) for p, a, _ in _prices(t)] if res["currency"] == "UZS" else usd
    old_kw = re.search(r"(eski narx|avvalgi narx|odatiy narx|старая цена|было|обычная цена)[^\d]{0,30}" + NUM, t, re.I)
    new_kw = re.search(r"(yangi narx|chegirmadagi narx|aksiya narxi|новая цена|стало|цена по акции|endi atigi|endi)[^\d]{0,30}" + NUM, t, re.I)
    amt = re.search(r"(?:-|–|−)\s?" + NUM + r"\s*" + CUR, t, re.I) or \
        re.search(NUM + r"\s*" + CUR + r"\s*(?:chegirma|скидк)", t, re.I)
    if old_kw:
        res["old_price"] = _int(old_kw.group(2))
    if new_kw:
        res["new_price"] = _int(new_kw.group(2))
    if amt and res["discount_pct"] is None:
        res["discount_amount"] = _int(amt.group(1))
    if res["old_price"] is None and res["new_price"] is None and prices:
        arrow = re.search(NUM + r"\s*" + CUR + r"?\s*(?:→|➝|➜|->|=>)\s*" + NUM, t, re.I)
        if arrow:
            res["old_price"], res["new_price"] = _int(arrow.group(1)), _int(arrow.group(3))
        elif len(prices) >= 2 and prices[0][1] != prices[1][1] and abs(prices[1][0] - prices[0][0]) < 60:
            a, b = prices[0][1], prices[1][1]
            res["old_price"], res["new_price"] = max(a, b), min(a, b)
        else:
            res["new_price"] = int(prices[0][1])
    if res["currency"] == "USD" and usd and res["new_price"] is None:
        res["old_price"], res["new_price"] = (int(max(usd[0][1], usd[1][1])), int(min(usd[0][1], usd[1][1]))) \
            if len(usd) >= 2 else (None, int(usd[0][1]))
    if res["discount_amount"] and res["old_price"] and res["discount_amount"] in (res["old_price"], res["new_price"]):
        res["discount_amount"] = None
    res["start_date"], res["end_date"] = _dates(t, post)
    res["product"] = _product(t)
    return res


# ---------------------------------------------------------------- Claude reader
_client = None


def _few_shot() -> str:
    ex = [("2026-11-20", "🔥 Samsung Galaxy A56 8/256\nEski narx: 5 499 000 so'm\nYangi narx: 4 699 000 so'm\nAksiya 30.11 gacha!",
           {"product": "Samsung Galaxy A56 8/256", "old_price": 5499000, "new_price": 4699000, "discount_pct": None,
            "discount_upto": False, "discount_amount": None, "currency": "UZS", "start_date": None, "end_date": "2026-11-30"}),
          ("2026-11-14", "Faqat ertaga! Barcha changyutgichlarga 40% gacha chegirma. Oyiga 199 000 so'mdan nasiyaga.",
           {"product": None, "old_price": None, "new_price": None, "discount_pct": 40, "discount_upto": True,
            "discount_amount": None, "currency": "UZS", "start_date": "2026-11-15", "end_date": "2026-11-15"})]
    return "\n\n".join(f"Example (post date {d}):\n{t}\nJSON: {json.dumps(j, ensure_ascii=False)}" for d, t, j in ex)


def read_llm(text: str, post_date: str | date) -> dict | None:
    """Claude with a fixed JSON schema; None if the SDK or credentials are missing or the call fails."""
    global _client
    try:
        import anthropic
    except ImportError:
        return None
    try:
        if _client is None:
            _client = anthropic.Anthropic()
        resp = _client.beta.messages.create(
            model=LLM_MODEL, max_tokens=1024,
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",   # re-run on a fallback model if declined
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            system=[{"type": "text", "text": INSTRUCTIONS + "\n\n" + _few_shot(), "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": f"Post date: {str(post_date)[:10]}\n\n{text}"}],
        )
        if resp.stop_reason == "refusal":
            return None
        return json.loads(next(b.text for b in resp.content if b.type == "text"))
    except (anthropic.APIError, anthropic.AuthenticationError, json.JSONDecodeError, StopIteration, TypeError):
        return None


def read_image(data: bytes, media_type: str, post_date: str | date) -> dict | None:
    """Price-tag / poster photo -> the same JSON (Claude vision). None without the SDK / credentials."""
    global _client
    try:
        import base64

        import anthropic
    except ImportError:
        return None
    if media_type not in ("image/jpeg", "image/png", "image/gif", "image/webp"):
        return None
    try:
        if _client is None:
            _client = anthropic.Anthropic()
        resp = _client.beta.messages.create(
            model=LLM_MODEL, max_tokens=1024, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
            system=INSTRUCTIONS + "\nThe input is a photo of a price tag or a shop poster.",
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": media_type,
                                             "data": base64.standard_b64encode(data).decode()}},
                {"type": "text", "text": f"Post date: {str(post_date)[:10]}"}]}])
        if resp.stop_reason == "refusal":
            return None
        return json.loads(next(b.text for b in resp.content if b.type == "text"))
    except (anthropic.APIError, json.JSONDecodeError, StopIteration, TypeError):
        return None


def read(text: str, post_date: str | date) -> dict:
    """Claude if available, otherwise the rules reader. 'source' tells which one answered."""
    r = read_llm(text, post_date)
    return {**r, "source": "llm"} if r else {**read_rules(text, post_date), "source": "rules"}


# ---------------------------------------------------------------- scoring (also used by the Kaggle notebook)
def _tokens(s) -> set[str]:
    return set(re.findall(r"[a-zа-яё0-9]+", str(s or "").lower().replace("ʻ", "'")))


def field_ok(field: str, pred, gold) -> bool:
    if gold is None or gold == "":
        return pred in (None, "", False) if field != "discount_upto" else not pred
    if pred is None:
        return False
    if field == "product":
        g, p = _tokens(gold), _tokens(pred)
        return len(g & p) / max(1, len(g)) >= 0.5
    if field in ("old_price", "new_price", "discount_amount"):
        try:
            return abs(float(pred) - float(gold)) <= 0.01 * float(gold)
        except (TypeError, ValueError):
            return False
    if field == "discount_pct":
        try:
            return abs(float(pred) - float(gold)) < 0.51
        except (TypeError, ValueError):
            return False
    if field == "discount_upto":
        return bool(pred) == bool(gold)
    return str(pred).upper() == str(gold).upper() if field == "currency" else str(pred)[:10] == str(gold)[:10]


def score(preds: list[dict], golds: list[dict]) -> dict:
    acc = {f: round(sum(field_ok(f, p.get(f), g.get(f)) for p, g in zip(preds, golds)) / len(golds), 3) for f in FIELDS}
    acc["all_fields_exact"] = round(sum(all(field_ok(f, p.get(f), g.get(f)) for f in FIELDS)
                                        for p, g in zip(preds, golds)) / len(golds), 3)
    acc["mean_field_accuracy"] = round(sum(acc[f] for f in FIELDS) / len(FIELDS), 3)
    return acc


def load_labelled(path: Path = LABELLED) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ex = load_labelled()
    golds = [e["label"] for e in ex]
    out = {"rules": score([read_rules(e["text"], e["date"]) for e in ex], golds)}
    if "--llm" in sys.argv:
        preds = [read_llm(e["text"], e["date"]) for e in ex]
        if all(p is None for p in preds):
            print("LLM reader unavailable (no anthropic SDK / credentials): skipped")
        else:
            out["llm"] = score([p or {} for p in preds], golds)
    import pandas as pd
    print(f"Per-field accuracy on {len(ex)} hand-labelled real posts ({LABELLED.name}):\n")
    print(pd.DataFrame(out).to_markdown())


if __name__ == "__main__":
    main()
