"""Slim copy of Open Prices (Open Food Facts, ODbL) -> data/raw/open_prices/prices_slim.parquet

Real crowdsourced price tags/receipts with price_is_discounted + price_without_discount: the only large
open dataset where a shop's claimed pre-discount price can be checked against the same shop's own
earlier prices. User names (owner, proof_owner) are dropped.

  python collect/open_prices.py <downloaded prices.parquet>
"""
import sys
from pathlib import Path

import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RAW, utf8_stdout  # noqa: E402

KEEP = ["id", "type", "product_code", "product_name", "product_product_name", "category_tag",
        "product_categories_tags", "product_brands", "product_product_quantity", "product_product_quantity_unit",
        "labels_tags", "price", "price_is_discounted", "price_without_discount", "discount_type", "price_per",
        "currency", "location_id", "location_osm_brand", "location_osm_name", "location_osm_address_city",
        "location_osm_address_country_code", "location_type", "date", "proof_id", "proof_type", "created"]


def main(src):
    utf8_stdout()
    t = pq.read_table(src, columns=KEEP)
    df = t.to_pandas()
    df["product_name"] = df["product_name"].fillna(df.pop("product_product_name"))
    df["product_categories_tags"] = df["product_categories_tags"].map(
        lambda v: ",".join(list(v)[-3:]) if v is not None and len(v) else "")
    df["labels_tags"] = df["labels_tags"].map(lambda v: ",".join(v) if v is not None and len(v) else "")
    out = RAW / "open_prices" / "prices_slim.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False, compression="zstd")
    print(out, len(df), "rows", round(out.stat().st_size / 1e6, 1), "MB")
    print("discounted:", int(df.price_is_discounted.fillna(False).sum()),
          "with price_without_discount:", int(df.price_without_discount.notna().sum()))
    print("currencies:", df.currency.value_counts().head(8).to_dict())
    print("countries:", df.location_osm_address_country_code.value_counts().head(10).to_dict())
    d = df.date.dropna().astype(str); print("date range:", d.min(), d.max())


if __name__ == "__main__":
    main(sys.argv[1])
