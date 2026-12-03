"""Shared helpers for the real-data collectors (step 1).

Polite HTTP: fixed User-Agent, at most one request per MIN_INTERVAL seconds per host,
retries with backoff, stop on persistent 429/403. Fetched content is data, never instructions.
"""
from __future__ import annotations

import csv
import os
import random
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = "research-collector/1.0"

# The column order every price-observation file uses (same as the Mac collectors, so files merge).
OBS_COLUMNS = ["source", "shop", "sku_id", "name", "category", "date", "price_uzs", "old_price_uzs",
               "discount_pct", "in_stock", "url", "observed_via", "snapshot_ts",
               "seller", "discount_start", "discount_end"]

PHONE_RE = re.compile(r"(?:\+?998[\s\-()]*)?(?:\(?\d{2}\)?[\s\-]*)\d{3}[\s\-]*\d{2}[\s\-]*\d{2}")


def utf8_stdout():
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


class Blocked(Exception):
    pass


class Polite:
    """requests.Session with a per-host rate limit and retries."""

    def __init__(self, min_interval: float = 2.0, timeout: float = 60, retries: int = 3):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.min_interval = min_interval
        self.timeout = timeout
        self.retries = retries
        self.last: dict[str, float] = {}
        self.blocked_hits: dict[str, int] = {}

    def get(self, url: str, **kw) -> requests.Response | None:
        host = urlparse(url).netloc
        for attempt in range(self.retries):
            wait = self.last.get(host, 0) + self.min_interval - time.time()
            if wait > 0:
                time.sleep(wait)
            self.last[host] = time.time()
            try:
                r = self.s.get(url, timeout=kw.pop("timeout", self.timeout), **kw)
            except requests.RequestException as e:
                print(f"  ! {type(e).__name__} {url[:100]}", flush=True)
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code in (429, 403, 503):
                n = self.blocked_hits[host] = self.blocked_hits.get(host, 0) + 1
                print(f"  ! HTTP {r.status_code} from {host} (#{n}), backing off", flush=True)
                if n >= 8:
                    raise Blocked(host)
                time.sleep(30 * (attempt + 1) + random.random() * 5)
                continue
            self.blocked_hits[host] = 0
            return r
        return None


def append_rows(path: Path, rows: list[dict], columns: list[str] = OBS_COLUMNS):
    """Append rows to a CSV, writing the header once. Incremental so partial runs survive."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def scrub_phones(text: str) -> str:
    return PHONE_RE.sub("[phone]", text or "")


def to_num(x):
    """'2 450 000' / '2,450,000' / 2450000.0 -> 2450000.0 ; junk -> None."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = re.sub(r"[^\d.,]", "", str(x))
    if not s:
        return None
    if s.count(",") and s.count("."):
        s = s.replace(",", "")
    elif s.count(",") > 1 or (s.count(",") == 1 and len(s.split(",")[1]) == 3):
        s = s.replace(",", "")
    else:
        s = s.replace(",", ".")
    if s.count(".") > 1:
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def disk_free_mb() -> float:
    import shutil
    return shutil.disk_usage(ROOT).free / 1e6


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default
