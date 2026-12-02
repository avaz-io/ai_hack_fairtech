"""Step 2: download Competition Committee open datasets from data.egov.uz and inspect them.

Usage:  python fetch_open_data.py            # download (skips files already present) + inspect
        python fetch_open_data.py --force    # re-download everything
        python fetch_open_data.py --inspect  # only inspect files already in data/open/

If a download fails, the URLs are printed: open them in a browser and save the file as
data/open/<name>.csv (or .json), then run with --inspect.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from config import DATA_DIR

OPEN_DIR = DATA_DIR / "open"
URL = "https://data.egov.uz/apiData/MainData/GetByFile?id={id}&fileType={ft}&tableType=2"
FILE_TYPES = [(4, "csv"), (1, "json")]

DATASETS = {
    "avg_prices_basic_goods": "610b8b101a64fdd0373a8f5c",
    "food_price_dynamics": "610b8ba01a64fdd0373a8f5e",
    "consumer_complaints_by_sector": "610b90491a64fdd0373a8f7a",
    "violators_register": "610b90b31a64fdd0373a8f7e",
    "test_purchase_results": "610b91051a64fdd0373a8f80",
}

ENCODINGS = ("utf-8-sig", "utf-8", "cp1251")


def url_for(ds_id: str, ft: int) -> str:
    return URL.format(id=ds_id, ft=ft)


def decode(raw: bytes) -> tuple[str, str]:
    for enc in ENCODINGS:
        try:
            return raw.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace"), "utf-8 (lossy)"


def looks_like_error(text: str) -> bool:
    head = text.lstrip()[:200].lower()
    return not head or head.startswith("<!doctype") or head.startswith("<html")


def download(name: str, ds_id: str) -> Path | None:
    for ft, ext in FILE_TYPES:
        url = url_for(ds_id, ft)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (open-data-fetch)"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"  [{ext}] failed: {exc}")
            continue
        text, enc = decode(raw)
        if looks_like_error(text):
            print(f"  [{ext}] got empty/HTML response, skipping")
            continue
        out = OPEN_DIR / f"{name}.{ext}"
        out.write_text(text, encoding="utf-8")  # normalise everything to utf-8
        print(f"  [{ext}] saved {out.name} ({len(raw):,} bytes, source encoding {enc})")
        return out
    return None


def read_table(path: Path) -> pd.DataFrame:
    text, _ = decode(path.read_bytes())
    if path.suffix == ".json":
        data = json.loads(text)
        if isinstance(data, dict):  # unwrap {"data": [...]}-style payloads
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if lists else [data]
        return pd.json_normalize(data)
    first = text.splitlines()[0] if text else ""
    sep = max([",", ";", "\t", "|"], key=first.count)
    return pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)


def date_range(df: pd.DataFrame) -> list[str]:
    out = []
    for col in df.columns:
        s = df[col].astype(str).str.strip()
        s = s[s != ""]
        if s.empty or not s.str.contains(r"\d{1,4}[./-]\d{1,2}[./-]\d{1,4}").mean() > 0.8:
            continue
        iso = s.str.match(r"^\d{4}-").mean() > 0.5
        d = pd.to_datetime(s, errors="coerce", dayfirst=not iso)
        if d.notna().mean() > 0.8:
            out.append(f"{col}: {d.min().date()} .. {d.max().date()}")
    return out


def inspect(path: Path) -> None:
    print(f"\n=== {path.name} ===")
    try:
        df = read_table(path)
    except Exception as exc:  # noqa: BLE001 - report and move on
        print(f"  could not parse: {exc}")
        return
    print(f"rows: {len(df):,}   columns: {len(df.columns)}")
    for c in df.columns:
        print(f"  - {c}")
    with pd.option_context("display.max_columns", None, "display.width", 200, "display.max_colwidth", 40):
        print(df.head(5).to_string())
    dr = date_range(df)
    print("date range:", "; ".join(dr) if dr else "none detected")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OPEN_DIR.mkdir(parents=True, exist_ok=True)
    force = "--force" in sys.argv
    failed = []
    if "--inspect" not in sys.argv:
        for name, ds_id in DATASETS.items():
            existing = [p for p in (OPEN_DIR / f"{name}.csv", OPEN_DIR / f"{name}.json") if p.exists()]
            if existing and not force:
                print(f"{name}: already have {existing[0].name}")
                continue
            print(f"{name}: downloading")
            if download(name, ds_id) is None:
                failed.append(name)
    for name in DATASETS:
        for ext in ("csv", "json"):
            p = OPEN_DIR / f"{name}.{ext}"
            if p.exists():
                inspect(p)
                break
        else:
            print(f"\n=== {name}: no file ===")
    if failed:
        print("\nDownload failed for these. Open in a browser, save into data/open/ as shown, rerun with --inspect:")
        for name in failed:
            print(f"  {name}.csv  <-  {url_for(DATASETS[name], 4)}")


if __name__ == "__main__":
    main()
