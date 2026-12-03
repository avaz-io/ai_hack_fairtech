"""MOCK soliq.uz connector: serves the SIMULATED tax data in the shape of a paginated tax API.

Real access needs an agreement with the Tax Committee. This mock keeps the same calls (fiscal receipts B2C,
e-invoices B2B, pagination by page/page_size, filters by TIN and dates) so a real client can replace it
(class SoliqClient below). Field names follow the public OFD receipt / e-invoice (faktura) layout and must be
aligned with the official specification when it is available.

Receipts are stored as daily totals per retailer x product (receipts.parquet); this connector expands them into
individual receipts on request, deterministically: the same day always gives the same receipt ids, times and
quantities. consumer_id is a random code per receipt (never a person, never linkable across receipts).

  py soliq_mock.py receipts  --tin 9xxxxxxxx --from 2026-11-01 --to 2026-11-02 [--page 1 --page-size 5]
  py soliq_mock.py einvoices --tin 9xxxxxxxx --role buyer --from 2026-10-01 --to 2026-11-30
  py soliq_mock.py transactions --days 7 --out data/platform/transactions_sample.parquet   # flat table, all fields
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from engine import table_path

DEFAULT_DIR = C.DATA_DIR / "platform"


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def _page(items: list, page: int, page_size: int) -> dict:
    page, page_size = max(1, page), max(1, min(500, page_size))
    lo = (page - 1) * page_size
    return {"page": page, "page_size": page_size, "total": len(items), "pages": -(-len(items) // page_size),
            "items": items[lo:lo + page_size], "source": "MOCK soliq.uz (simulated data)"}


class SoliqClient:
    """Interface of the tax-data connector. The real one would call the Tax Committee API over HTTPS."""

    def receipts(self, tin: str, date_from: str, date_to: str, page: int = 1, page_size: int = 100) -> dict:
        raise NotImplementedError("real soliq.uz access needs a government data-sharing agreement")

    def einvoices(self, tin: str, role: str, date_from: str, date_to: str, page: int = 1, page_size: int = 100) -> dict:
        raise NotImplementedError("real soliq.uz access needs a government data-sharing agreement")


class SoliqMock(SoliqClient):
    def __init__(self, data_dir: Path | str | None = None):
        self.d = Path(data_dir) if data_dir else DEFAULT_DIR
        self.products = pd.read_csv(self.d / "products.csv", dtype={"mxik": str}).set_index("mxik")

    # ------------------------------------------------------------ raw tables, filtered while reading
    def _read(self, csv_name: str, filters: list) -> pd.DataFrame:
        p = table_path(self.d, csv_name)
        if p is None:
            raise FileNotFoundError(self.d / csv_name)
        if p.suffix == ".parquet":
            df = pd.read_parquet(p, filters=filters or None)
            for c in df.columns[df.dtypes.astype(str) == "category"]:
                df[c] = df[c].astype(object).where(df[c].notna(), None)
            return df
        df = pd.read_csv(p, dtype=str)
        for col, op, val in filters:
            df = df[{"==": df[col] == val, ">=": df[col] >= val, "<=": df[col] <= val}[op]]
        return df

    def day_totals(self, tin: str | None, date_from: str, date_to: str) -> pd.DataFrame:
        f = [("date", ">=", date_from), ("date", "<=", date_to)] + ([("retailer_stir", "==", tin)] if tin else [])
        return self._read(C.RECEIPTS_CSV.name, f)

    def purchases(self, tin: str | None = None) -> pd.DataFrame:
        return self._read(C.EINVOICES_CSV.name, [("buyer_stir", "==", tin)] if tin else [])

    # ------------------------------------------------------------ API: fiscal receipts (B2C)
    def receipts(self, tin, date_from, date_to, page=1, page_size=100):
        items = sorted(self.expand(self.day_totals(tin, date_from, date_to)), key=lambda r: (r["datetime"], r["receipt_id"]))
        return _page(items, page, page_size)

    def expand(self, days: pd.DataFrame) -> list[dict]:
        out = []
        for x in days.sort_values(["date", "mxik"]).itertuples(index=False):
            n, q = int(x.receipts_count), int(x.quantity)
            rng = np.random.default_rng(_seed(x.retailer_stir, x.date, x.mxik))
            split = np.ones(n, dtype=int) + (rng.multinomial(q - n, np.ones(n) / n) if q > n else 0)
            secs = np.sort(rng.integers(9 * 3600, 22 * 3600, n))
            old = None if pd.isna(x.old_price_shown) else int(x.old_price_shown)
            name = self.products.name.get(x.mxik, "")
            ymd = str(x.date).replace("-", "")
            for i, (qq, s) in enumerate(zip(split, secs)):
                total = int(qq) * int(x.price_paid)
                out.append({
                    "receipt_id": f"R-{x.retailer_stir}-{ymd}-{x.mxik[-6:]}-{i + 1:04d}",
                    "terminal_id": f"UZ{_seed(x.retailer_stir) % 10**10:010d}",
                    "seller_tin": x.retailer_stir,
                    "datetime": f"{x.date}T{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}",
                    "consumer_id": f"C-{rng.integers(16**12):012x}",          # random, not a person
                    "items": [{"transaction_id": f"T-{x.retailer_stir}-{ymd}-{x.mxik[-6:]}-{i + 1:04d}-1",
                               "mxik": x.mxik, "name": name, "quantity": int(qq), "price": int(x.price_paid),
                               "old_price_shown": old, "discount_amount": None if old is None else old - int(x.price_paid),
                               "discount_label": x.discount_label, "vat_rate": int(C.VAT_RATE * 100),
                               "vat_amount": round(total * C.VAT_RATE / (1 + C.VAT_RATE)), "total": total}],
                    "total": total,
                })
        return out

    # ------------------------------------------------------------ API: e-invoices (B2B)
    def einvoices(self, tin, role, date_from, date_to, page=1, page_size=100):
        col = {"seller": "seller_stir", "buyer": "buyer_stir"}[role]
        df = self._read(C.EINVOICES_CSV.name, [(col, "==", tin), ("date", ">=", date_from), ("date", "<=", date_to)])
        items = [{"invoice_id": r.invoice_id, "invoice_date": r.date, "seller_tin": r.seller_stir, "buyer_tin": r.buyer_stir,
                  "products": [{"mxik": r.mxik, "name": r.product_name, "quantity": int(r.quantity),
                                "unit_price": int(r.unit_price), "vat_rate": int(r.vat_rate),
                                "vat_amount": int(r.vat_amount), "total_with_vat": int(r.total_with_vat)}]}
                 for r in df.sort_values(["date", "invoice_id"]).itertuples(index=False)]
        return _page(items, page, page_size)

    # ------------------------------------------------------------ analysis view: one row per receipt item
    def transactions(self, date_from: str, date_to: str, tin: str | None = None) -> pd.DataFrame:
        """Flat table with every field: receipt item + purchase price (latest e-invoice) + margin."""
        rows = [dict(r, **it) for r in self.expand(self.day_totals(tin, date_from, date_to)) for it in r.pop("items")]
        t = pd.DataFrame(rows).drop(columns=["total"], errors="ignore")
        if t.empty:
            return t
        inv = self.purchases(tin)[["date", "buyer_stir", "mxik", "unit_price", "invoice_id"]]
        inv = inv.rename(columns={"buyer_stir": "seller_tin", "unit_price": "purchase_price", "date": "inv_date",
                                  "invoice_id": "purchase_invoice_id"})
        inv["inv_date"] = pd.to_datetime(inv.inv_date)
        t["day"] = pd.to_datetime(t.datetime.str[:10])
        t = pd.merge_asof(t.sort_values("day"), inv.sort_values("inv_date"), left_on="day", right_on="inv_date",
                          by=["seller_tin", "mxik"], direction="backward").drop(columns=["day", "inv_date"])
        net = t.price / (1 + C.VAT_RATE)
        t["margin_pct"] = ((net - t.purchase_price) / t.purchase_price * 100).round(1)
        t["profit"] = ((net - t.purchase_price) * t.quantity).round()
        return t.sort_values(["datetime", "receipt_id"]).reset_index(drop=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["receipts", "einvoices", "transactions"])
    ap.add_argument("--data", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--tin")
    ap.add_argument("--role", default="buyer", choices=["seller", "buyer"])
    ap.add_argument("--from", dest="date_from", default="2026-11-01")
    ap.add_argument("--to", dest="date_to", default="2026-11-01")
    ap.add_argument("--page", type=int, default=1)
    ap.add_argument("--page-size", type=int, default=3)
    ap.add_argument("--days", type=int, default=7, help="transactions: last N days of the data")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    s = SoliqMock(a.data)
    if a.what == "receipts":
        print(json.dumps(s.receipts(a.tin, a.date_from, a.date_to, a.page, a.page_size), ensure_ascii=False, indent=1))
    elif a.what == "einvoices":
        print(json.dumps(s.einvoices(a.tin, a.role, a.date_from, a.date_to, a.page, a.page_size), ensure_ascii=False, indent=1))
    else:
        end = json.loads((a.data / "meta.json").read_text(encoding="utf-8"))["end"]
        start = (pd.Timestamp(end) - pd.Timedelta(days=a.days - 1)).date().isoformat()
        t = s.transactions(start, end, a.tin)
        print(f"{len(t):,} receipt items {start} .. {end}; columns: {list(t.columns)}")
        print(t.head(3).to_string())
        if a.out:
            t.to_parquet(a.out, index=False, compression="zstd")
            print(f"-> {a.out} ({a.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
