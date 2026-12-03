"""Legal corpus for the RAG explainer: lex.uz consolidated texts -> data/raw/laws/.

lex.uz has no robots.txt (404). 1 request / 3 s. Output:
  data/raw/laws/<slug>.<lang>.txt   clean text, numbering kept
  data/raw/laws/chunks.jsonl        one chunk per point/article: doc_slug, doc_title, doc_number, doc_date,
                                    lang, chapter, unit_id, text, url
  python collect/laws.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, Polite, utf8_stdout  # noqa: E402

OUT = RAW / "laws"
MENU = re.compile(r"Ҳужжатга таклиф юбориш|Аудиони тинглаш|Ҳужжат элементидан ҳавола олиш|"
                  r"Предложени[ея] (?:к|по) документу|Прослушать аудио|Получить ссылку (?:на элемент|из элемента) документа|"
                  r"Hujjatga taklif yuborish|Audioni tinglash|Hujjat elementidan havola olish")

# slug, lex id (uz-latin uses the '-' prefix), number, date, filter (None = keep whole doc)
DOCS = [
    ("retail_rules_res75", "243235", "VMQ-75", "2003-02-13", None),
    ("res662_discount_amendments", "7782935", "VMQ-662", "2025-10-21", None),
    ("consumer_rights_law", "4704", "221-I", "1996-04-26", None),
    ("advertising_law", "6052631", "OʻRQ-776", "2022-06-07", None),
    ("competition_law", "6518381", "OʻRQ-850", "2023-07-03", None),
    # AI amendments (art. 7-1: decisions prepared by AI are confirmed by a responsible person)
    ("ai_amendments_zru1115", "8011377", "OʻRQ-1115", "2026-01-21", None),
    # Administrative code: only articles about consumers, trade rules, prices, advertising
    ("admin_code_excerpts", "97661", "MJtK", "1994-09-22",
     re.compile(r"правил торговли|потребител|о рекламе|конкуренц|ценообразован|цен|скидк", re.I)),
]
RU_ONLY = {"admin_code_excerpts", "ai_amendments_zru1115"}   # lex.uz serves these in Russian only
LANGS = {"uz": "https://lex.uz/docs/-{id}", "ru": "https://lex.uz/ru/docs/{id}"}


def el_text(e) -> str:
    for x in e.select("script, style, button, .lx_elem_menu"):
        x.decompose()
    t = MENU.sub(" ", e.get_text(" "))
    t = re.sub(r"\s+", " ", t).strip()
    # superscript point numbers come out as "187 22 ." -> "187-22."
    t = re.sub(r"^(\d+)\s+(\d+)\s*\.", r"\1-\2.", t)
    t = re.sub(r"^(\d+)\s*\.", r"\1.", t)
    t = re.sub(r"^Статья\s+(\d+)\s+(\d+)\s*\.", r"Статья \1-\2.", t)
    return t


UNIT_RE = [
    re.compile(r"^(\d+(?:-\d+)?)\.\s"),                                   # point 187-22.
    re.compile(r"^(\d+(?:-\d+)?)\s*-\s*modda\b", re.I),                   # 12-modda
    re.compile(r"^Статья\s+(\d+(?:-\d+)?)", re.I),                         # Статья 12
    re.compile(r"^(\d+(?:-\d+)?)\s*-?\s*моддa?|^(\d+(?:-\d+)?)\s*-\s*модда", re.I),
]


def unit_of(t: str):
    for r in UNIT_RE:
        m = r.match(t)
        if m:
            return next(g for g in m.groups() if g)
    return None


def parse_doc(html: str):
    s = BeautifulSoup(html, "lxml")
    title = re.sub(r"\s+", " ", (s.title.get_text() if s.title else "")).strip()
    elems = []
    for e in s.select("div.lx_elem"):
        if e.find_parent("div", class_="lx_elem"):
            continue
        cls = e.get("class", [""])[0]
        t = el_text(e)
        if t:
            elems.append((cls, t))
    return title, elems


def chunk(slug, number, date, lang, url, title, elems, keep=None):
    chunks, chapter, cur = [], [], None
    def flush():
        if cur and (keep is None or keep.search(cur["text"][:160])):
            chunks.append(cur)
    for cls, t in elems:
        if cls in ("TEXT_HEADER_DEFAULT", "ACT_TITLE_APPL") or re.match(r"^([IVXLC]+|\d+)\s*(-?\s*bob|-?\s*боб|\.\s*Глава|Глава)", t):
            flush(); cur = None
            if cls == "TEXT_HEADER_DEFAULT" or "bob" in t.lower() or "глава" in t.lower():
                chapter = [t[:160]]
            continue
        u = unit_of(t)
        if u:
            flush()
            cur = dict(doc_slug=slug, doc_title=title, doc_number=number, doc_date=date, lang=lang,
                       chapter=" / ".join(chapter), unit_id=u, text=t, url=url)
        elif cur is not None:
            cur["text"] += "\n" + t
        elif cls == "ACT_TEXT":
            cur = dict(doc_slug=slug, doc_title=title, doc_number=number, doc_date=date, lang=lang,
                       chapter=" / ".join(chapter), unit_id="preamble", text=t, url=url)
    flush()
    return chunks


def main():
    utf8_stdout()
    OUT.mkdir(parents=True, exist_ok=True)
    http = Polite(min_interval=3.0, timeout=120)
    all_chunks, report = [], []
    for slug, lid, number, date, keep in DOCS:
        langs = {"ru": LANGS["ru"]} if slug in RU_ONLY else {"uz": LANGS["uz"]}
        for lang, pat in langs.items():
            url = pat.format(id=lid)
            r = http.get(url)
            if r is not None and r.status_code == 404 and "/-" in url:   # newer acts: no "-" before the id
                url = url.replace("/-", "/")
                r = http.get(url)
            if r is None or r.status_code != 200:
                print(f"FAIL {slug}.{lang} {url} {r.status_code if r is not None else ''}")
                report.append((slug, lang, url, 0, 0))
                continue
            title, elems = parse_doc(r.text)
            if len(elems) < 3:
                print(f"EMPTY {slug}.{lang} {url}")
                report.append((slug, lang, url, 0, 0))
                continue
            text = "\n".join(t for _, t in elems)
            if keep is None:
                (OUT / f"{slug}.{lang}.txt").write_text(title + "\n\n" + text, encoding="utf-8")
            ch = chunk(slug, number, date, lang, url, title, elems, keep)
            if keep is not None:
                (OUT / f"{slug}.{lang}.txt").write_text(
                    title + "\n\n" + "\n\n".join(c["text"] for c in ch), encoding="utf-8")
            all_chunks += ch
            report.append((slug, lang, url, len(elems), len(ch)))
            print(f"ok {slug}.{lang}: {len(elems)} elements, {len(ch)} chunks  [{title[:70]}]", flush=True)
    with open(OUT / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("chunks total", len(all_chunks))
    for c in all_chunks:
        if c["doc_slug"] == "retail_rules_res75" and c["unit_id"] in ("187-22", "187-23", "187-25"):
            print(f"\n[{c['lang']} {c['unit_id']}] {c['text'][:600]}")


if __name__ == "__main__":
    main()
