"""Legal RAG: retrieve lex.uz text for a case, then draft the explanation / warning letter with verbatim citations.

  retrieve(query, k)              TF-IDF (char n-grams) over data/raw/laws/chunks.jsonl
  cited_chunks(flags)             the exact points cited by the flags (config.FLAG_LEGAL)
  draft_letter(case, lang)        Claude draft if available, else template; every quote checked verbatim
  check_citations(quotes, chunks) the guard: a quote that is not word-for-word in a retrieved chunk blocks the draft
  py legal_rag.py                 retrieval + guard self-test

The LLM never decides guilt: it only writes up a case an inspector has approved, from the retrieved text.
"""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache

import config as C
import i18n

CHUNKS = C.DATA_DIR / "raw" / "laws" / "chunks.jsonl"
LLM_MODEL = "claude-sonnet-5-5"
# sentence of each cited point that a letter quotes (picked by keyword, quoted verbatim from the chunk)
QUOTE_KEYS = {
    ("retail_rules_res75", "187-22"): {"old_above_min30": "oxirgi 30 kundagi eng past narx", "endless": "oxirgi 30 kundagi eng past narx",
                                       "pump": "sunʼiy ravishda", "no_saving": "sunʼiy ravishda",
                                       "old_never_charged": "oxirgi 30 kundagi eng past narx", "restricted_goods": "bundan mustasno"},
    ("retail_rules_res75", "187-25"): {"label_gap": "aniq foiz yoki summa"},
    ("retail_rules_res75", "187-23"): {"_records": "30 kunda amalda"},
    ("retail_rules_res75", "60-3"): {"restricted_goods": "ragʻbatlantiruvchi aksiyalarni"},
    ("retail_rules_res75", "60-4"): {"restricted_goods": "chegirmalar qoʻllash"},
    ("advertising_law", "16"): {"foreign_currency": "chet el valyutasida"},
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("’", "ʼ").replace("'", "ʼ")).strip().lower()


@lru_cache(maxsize=1)
def chunks() -> list[dict]:
    return [json.loads(x) for x in CHUNKS.read_text(encoding="utf-8").splitlines() if x.strip()]


@lru_cache(maxsize=1)
def _index():
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    mat = vec.fit_transform([f"{c['unit_id']} {c['text']}" for c in chunks()])
    return vec, mat


def retrieve(query: str, k: int = 5) -> list[dict]:
    vec, mat = _index()
    sims = (mat @ vec.transform([query]).T).toarray().ravel()
    return [dict(chunks()[i], score=round(float(sims[i]), 3)) for i in sims.argsort()[::-1][:k]]


def cited_chunks(flags: list[dict]) -> list[dict]:
    want = {cite for f in flags if f.get("legal_role") == "violation" or f["kind"] in ("pump", "old_never_charged")
            for cite in C.FLAG_LEGAL[f["kind"]][1]}
    return [c for c in chunks() if (c["doc_slug"], c["unit_id"]) in want]


def sentence(chunk: dict, key: str) -> str | None:
    """The sentence of a chunk that contains key (verbatim, as in the chunk)."""
    for s in re.split(r"(?<=[.;:])\s+|\n", chunk["text"]):
        if _norm(key) in _norm(s):
            return s.strip()
    return None


def check_citations(quotes: list[dict], retrieved: list[dict]) -> list[str]:
    """Problems with the quotes; empty list = every quote is word-for-word in a retrieved chunk of that point."""
    problems = []
    by_unit = {(c["doc_slug"], c["unit_id"]): _norm(c["text"]) for c in retrieved}
    for q in quotes:
        key = (q.get("doc_slug"), q.get("unit_id"))
        text = _norm(q.get("quote", ""))
        if key not in by_unit:
            problems.append(f"{key}: not among the retrieved points")
        elif len(text) < 20 or text not in by_unit[key]:
            problems.append(f"{key}: quote is not verbatim in the law text")
    return problems


def template_quotes(flags: list[dict], retrieved: list[dict]) -> list[dict]:
    kinds = {f["kind"] for f in flags} or {"_records"}
    out = []
    for c in retrieved:
        for kind, key in QUOTE_KEYS.get((c["doc_slug"], c["unit_id"]), {}).items():
            if kind in kinds and (s := sentence(c, key)) and all(s != q["quote"] for q in out):
                out.append({"doc_slug": c["doc_slug"], "unit_id": c["unit_id"], "quote": s, "url": c["url"]})
    return out


def _llm_letter(case: dict, retrieved: list[dict], lang: str) -> dict | None:
    try:
        import anthropic
    except ImportError:
        return None
    law = "\n\n".join(f"[{c['doc_slug']} {c['unit_id']}] {c['text']}" for c in retrieved)
    schema = {"type": "object", "additionalProperties": False, "required": ["letter", "citations"],
              "properties": {"letter": {"type": "string"},
                             "citations": {"type": "array", "items": {
                                 "type": "object", "additionalProperties": False, "required": ["doc_slug", "unit_id", "quote"],
                                 "properties": {"doc_slug": {"type": "string"}, "unit_id": {"type": "string"},
                                                "quote": {"type": "string"}}}}}}
    system = ("You draft official warning letters of the Competition Committee of Uzbekistan about SIGNS of a "
              "violation in a discount. An inspector has already approved the case; you do not judge guilt and never "
              "say a violation is proven. Use only the law text provided. Every legal statement must cite a point and "
              "quote it WORD FOR WORD from the provided text (no paraphrase inside quotes). Write in language: " + lang)
    try:
        resp = anthropic.Anthropic().beta.messages.create(
            model=LLM_MODEL, max_tokens=4000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
            system=system,
            messages=[{"role": "user", "content": f"LAW TEXT:\n{law}\n\nCASE (JSON):\n{json.dumps(case, ensure_ascii=False, default=str)}"}])
        if resp.stop_reason == "refusal":
            return None
        return json.loads(next(b.text for b in resp.content if b.type == "text"))
    except (anthropic.APIError, json.JSONDecodeError, StopIteration, TypeError):
        return None


def draft_letter(case: dict, lang: str = "uz", use_llm: bool = True) -> dict:
    """case: business, product, start, legal_status, flags (engine flags), deadline_days.
    Returns letter, citations, source (llm | template) and guard result."""
    flags = case.get("flags", [])
    retrieved = cited_chunks(flags)
    if case.get("legal_status") == "insufficient_data":
        retrieved += [c for c in chunks() if (c["doc_slug"], c["unit_id"]) in C.RECORDS_REQUEST_BASIS]
    query = " ".join(i18n.explain_flag(f, "uz")[0] for f in flags) or "30 kunlik narxlar yozuvi"
    seen = {(c["doc_slug"], c["unit_id"]) for c in retrieved}
    retrieved += [c for c in retrieve(query, 3) if (c["doc_slug"], c["unit_id"]) not in seen]
    if use_llm and (d := _llm_letter(case, retrieved, lang)):
        problems = check_citations(d["citations"], retrieved)
        if not problems:
            return {**d, "source": "llm", "guard": "passed"}
        blocked = problems
    else:
        blocked = None
    quotes = template_quotes(flags, retrieved)
    reasons = "\n".join(f"- {i18n.explain_flag(f, lang)[0]}: {i18n.explain_flag(f, lang)[1]}" for f in flags
                        if f.get("legal_role") == "violation" or f["kind"] == "pump")
    cites = "\n".join(f"«{q['quote']}» ({q['doc_slug']}, {q['unit_id']})" for q in quotes)
    letter = i18n.t("letter.warning", lang, business=case.get("business", ""), product=case.get("product", ""),
                    start=case.get("start", ""), status=i18n.t(f"legal_status.{case.get('legal_status', 'violation')}", lang),
                    reasons=reasons or "-", citations=cites or "-", days=case.get("deadline_days", C.BUSINESS_RESPONSE_DAYS))
    return {"letter": letter, "citations": quotes, "source": "template",
            "guard": "passed" if not check_citations(quotes, retrieved) else "failed",
            **({"llm_blocked": blocked} if blocked else {})}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    tests = {"old_above_min30": "eski narx oxirgi 30 kundagi eng past narxdan yuqori",
             "pump": "narxlarni sun'iy oshirib keyin chegirma sifatida ko'rsatish",
             "label_gap": "chegirma aniq foiz yoki summa shaklida", "foreign_currency": "narx chet el valyutasida reklama",
             "restricted_goods": "alkogol mahsulotlari rag'batlantiruvchi aksiya", "_records": "oxirgi 30 kunda amalda bo'lgan narxlarni qayd etish"}
    expect = {"old_above_min30": ("retail_rules_res75", "187-22"), "pump": ("retail_rules_res75", "187-22"),
              "label_gap": ("retail_rules_res75", "187-25"), "foreign_currency": ("advertising_law", "16"),
              "restricted_goods": ("retail_rules_res75", "60-3"), "_records": ("retail_rules_res75", "187-23")}
    hits = 0
    print("Retrieval (free-text query -> is the right point in the top 5?)")
    for k, q in tests.items():
        top = [(c["doc_slug"], c["unit_id"]) for c in retrieve(q, 5)]
        ok = expect[k] in top
        hits += ok
        print(f"  {'OK ' if ok else 'MISS'} {k:<17} -> {expect[k][1]:<7} top5: {[u for _, u in top]}")
    print(f"retrieval hit@5: {hits}/{len(tests)}")
    ret = [c for c in chunks() if (c["doc_slug"], c["unit_id"]) == ("retail_rules_res75", "187-22")]
    good = [{"doc_slug": "retail_rules_res75", "unit_id": "187-22", "quote": sentence(ret[0], "oxirgi 30 kundagi eng past narx")}]
    bad = [{"doc_slug": "retail_rules_res75", "unit_id": "187-22", "quote": "Chegirma narxi doimo bir oy oʻzgarmasligi shart."}]
    print("guard: verbatim quote ->", check_citations(good, ret) or "passed", "| invented quote ->", check_citations(bad, ret))
    case = {"business": "Kamalak Market (demo)", "product": "Elektr choynak 1.7 L", "start": "2026-10-13",
            "legal_status": "violation", "deadline_days": 10,
            "flags": [{"kind": "old_above_min30", "legal_role": "violation",
                       "numbers": {"old_price": 200000, "min30": 150000, "min30_date": "2026-09-13", "excess_pct": 33.3,
                                   "coverage_days": 30}},
                      {"kind": "pump", "legal_role": "evidence",
                       "numbers": {"base_price": 150000, "pre_sale_price": 200000, "raise_pct": 33.3, "sale_price": 150000,
                                   "raised_from": "2026-10-01", "market_raise_pct": 0.0, "cost_raise_pct": 0.0}}]}
    d = draft_letter(case, "uz", use_llm="--llm" in sys.argv)
    print(f"\nletter ({d['source']}, guard {d['guard']}):\n{d['letter']}")


if __name__ == "__main__":
    main()
