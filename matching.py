"""Product matching: a product name (announcement, another shop's listing) -> MXIK in products.csv.

Character n-gram TF-IDF (Latin / Cyrillic, word order and spelling variants) + rules: the same model code
(e.g. VC15K4136HB), memory (8/256, 128GB) and brand must agree. No embedding model download (disk / no GPU);
a sentence-embedding model can replace the TF-IDF part later with the same interface.

  Matcher(products).match(name, k) -> [(mxik, name, score)]
  py matching.py                     accuracy on perturbed names + real cross-shop pairs (Alif Shop vs OpenShop)
"""
from __future__ import annotations

import random
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import config as C

TRANSLIT = str.maketrans({"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "yo", "ж": "j", "з": "z",
                          "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
                          "с": "s", "т": "t", "у": "u", "ф": "f", "х": "x", "ц": "s", "ч": "ch", "ш": "sh", "щ": "sh",
                          "ъ": "", "ы": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya", "ў": "o", "қ": "q", "ғ": "g", "ҳ": "h"})
COLORS = r"(черн\w*|бел\w*|сер\w*|серебрист\w*|син\w*|зел[её]н\w*|красн\w*|qora|oq|kulrang|kumush\w*|ko'k|black|white|silver|gray|grey|blue|green)"


def norm(s: str) -> str:
    s = str(s).lower().replace("ʻ", "'").replace("‘", "'").translate(TRANSLIT)
    return re.sub(r"\s+", " ", re.sub(r"[^\w/+. ]", " ", s)).strip()


def codes(s: str) -> set[str]:
    """Model codes: tokens with letters and digits, >= 4 chars (VC15K4136HB, 43PRM770, A56)."""
    return {t for t in re.findall(r"[a-z0-9-]+", norm(s).replace("/", " ")) if len(t) >= 4
            and re.search(r"\d", t) and re.search(r"[a-z]", t) and not CPU.match(t)}


CPU = re.compile(r"^(i[3579]-?\d{4,5}\w*|r[3579]-?\d{4}\w*|\d{4,5}[hupkx]{1,2}|m[1-4]\w*|ultra\d?-?\d+\w*|n\d{3,4}|"
                 r"\d+gb|\d+tb|\d+mah|\d+hz|\d+w)$")   # processors, memory, battery, refresh rate: shared by many models


def memory(s: str) -> set[str]:
    n = norm(s)
    out = {f"{a}/{b}" for a, b in re.findall(r"\b(\d{1,2})\s*/\s*(\d{2,4})\b", n)}
    return out | {m for m in re.findall(r"\b(\d{2,4})\s*(?:gb|gb|tb|гб|тб)\b", n)}


class Matcher:
    def __init__(self, products: pd.DataFrame):
        self.p = products.reset_index(drop=True)
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.mat = self.vec.fit_transform(self.p.name.map(norm))
        self.codes = self.p.name.map(codes).tolist()
        self.mem = self.p.name.map(memory).tolist()
        self.brand = self.p.name.map(lambda s: next(iter(re.findall(r"[a-z]{3,}", norm(s).split(" ", 1)[-1])), "")).tolist()

    def match(self, name: str, k: int = 3) -> list[tuple[str, str, float]]:
        sims = (self.mat @ self.vec.transform([norm(name)]).T).toarray().ravel()
        cand = sims.argsort()[::-1][:25]
        qc, qm = codes(name), memory(name)
        out = []
        for i in cand:
            s = 0.6 * sims[i]
            if qc and self.codes[i]:
                s += 0.3 if qc & self.codes[i] else -0.2      # different model codes: different product
            if qm and self.mem[i]:
                s += 0.1 if qm & self.mem[i] else -0.15      # 128 GB vs 256 GB
            out.append((self.p.mxik[i], self.p.name[i], round(float(s), 3)))
        return sorted(out, key=lambda x: -x[2])[:k]


def perturb(name: str, rng: random.Random) -> str:
    s = re.sub(r",\s*" + COLORS + r".*$", "", name, flags=re.I)                  # drop colour
    if rng.random() < 0.4:
        s = s.translate(TRANSLIT) if re.search(r"[а-я]", s, re.I) else s        # Cyrillic -> Latin
    s = re.sub(r"(?i)смартфон|smartfon", rng.choice(["Smartfon", "Телефон", ""]), s)
    s = re.sub(r"(?i)\bгб\b|\bgb\b", rng.choice(["GB", "Gb", "гб"]), s)
    words = s.split()
    if len(words) > 4 and rng.random() < 0.3:
        words = words[:-1]
    return (rng.choice(["🔥 ", "", "Aksiya: ", "Скидка на "]) + " ".join(words)).strip()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    prods = pd.read_csv(C.DATA_DIR / "platform" / "products.csv", dtype={"mxik": str})
    m = Matcher(prods)
    rng = random.Random(1)
    sample = prods.sample(300, random_state=1)
    hits = sum(m.match(perturb(n, rng), 1)[0][0] == x for n, x in zip(sample.name, sample.mxik))
    print(f"1) announcement-style names -> MXIK: top-1 accuracy {hits / len(sample):.3f} on {len(sample)} products "
          f"(colour dropped, Cyrillic->Latin, prefixes, words cut)")

    cat = pd.read_csv(C.DATA_DIR / "real" / "catalog.csv")
    a, o = cat[cat.shop == "alifshop"], cat[cat.shop == "openshop"]
    oc = {c: n for n in o.name for c in codes(n)}
    pairs = [(na, oc[c]) for na in a.name for c in codes(na) if c in oc and len(c) >= 6][:400]
    pairs = list(dict.fromkeys(pairs))
    mo = Matcher(pd.DataFrame({"mxik": [str(i) for i in range(len(o))], "name": o.name.tolist()}))
    tf_only = sum(o.name.iloc[int(np.argmax((mo.mat @ mo.vec.transform([norm(x)]).T).toarray().ravel()))] == y
                  for x, y in pairs)
    full = sum(mo.match(x, 1)[0][1] == y for x, y in pairs)
    print(f"2) real cross-shop pairs (Alif Shop name -> OpenShop listing, {len(pairs)} pairs sharing a model code): "
          f"TF-IDF only {tf_only / max(1, len(pairs)):.3f}, TF-IDF + rules {full / max(1, len(pairs)):.3f}")
    print("   (pairs are 'silver': found through the shared model code, so the rules part is favoured; "
          "TF-IDF-only shows how names alone match)")
    for x, y in pairs[:3]:
        print(f"   {x[:60]!r} -> {mo.match(x, 1)[0][1][:60]!r}")


if __name__ == "__main__":
    main()
