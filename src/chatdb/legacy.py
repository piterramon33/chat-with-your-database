"""A messy "legacy ERP" version of the sample store.

It holds the same orders, customers and products as the clean ``store`` database (it is generated
from the same seeded rows), stored the way an old ERP keeps them:

* cryptic names: ``so_hdr``, ``so_ln``, ``itm_mst``, ``cust_mst``, ``sts``, ``chnl``, ``ctry_cd``
* codes instead of values: order status letters, numeric channels, ISO country codes, B2B/B2C
* mixed units: prices in US cents, discounts in percent points, unit costs in dollars
* dates as integers (20250314)
* traps: soft-deleted internal test accounts with large orders, a header total nobody maintains,
  and distractor tables (warehouses, an audit log, a 2023 import staging table)
* one table the clean store does not have: monthly currency rates

Because the business facts match, most questions have the same answer on both databases, which
the tests use to check the gold answers written for this one.
"""

from __future__ import annotations

import math
import random
from datetime import date
from pathlib import Path

from sqlalchemy import BigInteger, Column, Engine, Float, ForeignKey, Integer, MetaData, String, Table, create_engine

from . import seed

DATA_START = "2024-01-01"
DATA_END = "2025-12-31"

DIALECT_NOTES = (
    "The database is SQLite. Read each column's description for its type, units and codes. Integer "
    "division truncates, so multiply by 1.0 or 100.0 before dividing when you need a ratio or percentage."
)

metadata = MetaData()

cust_mst = Table(
    "cust_mst",
    metadata,
    Column("cust_no", Integer, primary_key=True, comment="Customer number."),
    Column("cust_nm", String(120), nullable=False, comment="Customer or company name."),
    Column("eml", String(200), comment="Email."),
    Column("cty", String(80), comment="City."),
    Column("ctry_cd", String(2), comment="Country, ISO 3166 alpha-2 code (US, MX, ES, ...)."),
    Column("seg_cd", String(3), comment="Segment: B2B = business customer, B2C = consumer."),
    Column("crt_dt", Integer, comment="Account creation date, integer YYYYMMDD."),
    Column("del_flg", String(1), nullable=False, comment="Deleted flag, 'Y' or 'N'."),
    comment=(
        "Customer master, one row per customer account. del_flg = 'Y' marks deleted accounts and "
        "internal test accounts; they are excluded from all reporting."
    ),
    info={
        "rules": (
            "Accounts with del_flg = 'Y' are deleted or internal test accounts. Leave them out of every "
            "count, total, average and ranking, including questions about orders, order lines, sales or "
            "units that do not mention customers: join so_hdr to cust_mst and keep only del_flg = 'N'.",
        )
    },
)

vnd_mst = Table(
    "vnd_mst",
    metadata,
    Column("vnd_no", Integer, primary_key=True, comment="Vendor number."),
    Column("vnd_nm", String(120), nullable=False, comment="Vendor name."),
    Column("ctry_cd", String(2), comment="Vendor country, ISO 3166 alpha-2 code."),
    comment="Vendors (suppliers) that items are bought from.",
)

prd_grp = Table(
    "prd_grp",
    metadata,
    Column("grp_cd", String(3), primary_key=True, comment="Item group code."),
    Column("grp_desc", String(60), nullable=False, comment="Item group name, e.g. Camping, Footwear."),
    comment="Item groups (product categories).",
)

itm_mst = Table(
    "itm_mst",
    metadata,
    Column("itm_no", Integer, primary_key=True, comment="Item number."),
    Column("itm_desc", String(120), nullable=False, comment="Item name."),
    Column("grp_cd", String(3), ForeignKey("prd_grp.grp_cd"), nullable=False, comment="Item group."),
    Column("vnd_no", Integer, ForeignKey("vnd_mst.vnd_no"), nullable=False, comment="Vendor of the item."),
    Column("lst_prc_cents", Integer, nullable=False, comment="Current list price, in US cents."),
    Column("std_cost", Float, nullable=False, comment="Standard unit cost, in US dollars (not cents)."),
    Column("actv_flg", String(1), nullable=False, comment="'Y' = active, 'N' = discontinued."),
    comment="Item master: every product the company sells or has sold.",
)

so_hdr = Table(
    "so_hdr",
    metadata,
    Column("so_no", Integer, primary_key=True, comment="Sales order number."),
    Column("cust_no", Integer, ForeignKey("cust_mst.cust_no"), nullable=False, comment="Customer."),
    Column("so_dt", Integer, nullable=False, comment="Order date, integer YYYYMMDD."),
    Column(
        "sts",
        String(1),
        nullable=False,
        comment=(
            "Status code: C = completed/invoiced, X = cancelled, O = open (not yet fulfilled), "
            "R = returned. Only C counts as a sale."
        ),
    ),
    Column("chnl", Integer, nullable=False, comment="Sales channel: 1 = web, 2 = mobile app, 3 = retail store."),
    Column("shp_dt", Integer, comment="Date the order left the warehouse, integer YYYYMMDD; NULL if not shipped."),
    Column(
        "tot_amt",
        Float,
        comment="Header total in USD before line discounts. Legacy field, only filled before 2024-07.",
    ),
    comment="Sales order headers, one row per order.",
    # Any question about orders must leave out the soft-deleted test accounts, and that rule lives
    # in cust_mst, so retrieval always sends the customer table along with the order headers.
    info={"companions": ("cust_mst",)},
)

so_ln = Table(
    "so_ln",
    metadata,
    Column("so_no", Integer, ForeignKey("so_hdr.so_no"), primary_key=True, comment="Sales order number."),
    Column("ln_no", Integer, primary_key=True, comment="Line number within the order."),
    Column("itm_no", Integer, ForeignKey("itm_mst.itm_no"), nullable=False, comment="Item sold."),
    Column("qty", Integer, nullable=False, comment="Units."),
    Column("prc_cents", Integer, nullable=False, comment="Unit price charged on this order, in US cents, before discount."),
    Column(
        "disc_pct",
        Integer,
        nullable=False,
        comment=(
            "Line discount in percent points, 0 to 30. "
            "Net line amount in USD = qty * prc_cents / 100 * (1 - disc_pct / 100)."
        ),
    ),
    comment="Sales order lines. Net sales are summed from these lines, for orders with sts = 'C'.",
    info={"companions": ("so_hdr",)},
)

itm_rvw = Table(
    "itm_rvw",
    metadata,
    Column("rvw_id", Integer, primary_key=True, comment="Review id."),
    Column("itm_no", Integer, ForeignKey("itm_mst.itm_no"), nullable=False, comment="Item reviewed."),
    Column("cust_no", Integer, ForeignKey("cust_mst.cust_no"), nullable=False, comment="Reviewer."),
    Column("stars", Integer, nullable=False, comment="Rating, 1 to 5 stars."),
    Column("rvw_dt", Integer, nullable=False, comment="Review date, integer YYYYMMDD."),
    comment="Item reviews written by customers.",
)

fx_rt = Table(
    "fx_rt",
    metadata,
    Column("ccy", String(3), primary_key=True, comment="ISO currency code: EUR, GBP or MXN."),
    Column("eff_dt", Integer, primary_key=True, comment="First day of the month the rate applies to, integer YYYYMMDD."),
    Column("usd_per_unit", Float, nullable=False, comment="Value of one unit of the currency, in US dollars."),
    comment="Monthly currency exchange rates.",
)

whs_loc = Table(
    "whs_loc",
    metadata,
    Column("whs_cd", String(4), primary_key=True, comment="Warehouse code."),
    Column("whs_nm", String(80), nullable=False, comment="Warehouse name."),
    Column("cty", String(80), comment="City."),
    Column("ctry_cd", String(2), comment="Country, ISO 3166 alpha-2 code."),
    comment="Warehouse locations.",
)

aud_log = Table(
    "aud_log",
    metadata,
    Column("log_id", Integer, primary_key=True, comment="Log entry id."),
    Column("tbl_nm", String(30), nullable=False, comment="Table that was changed."),
    Column("rec_id", Integer, nullable=False, comment="Key of the changed record."),
    Column("act_cd", String(1), nullable=False, comment="Action: I = insert, U = update, D = delete."),
    Column("act_ts", BigInteger, nullable=False, comment="Timestamp, integer YYYYMMDDHHMMSS."),
    Column("usr_id", String(20), nullable=False, comment="User who made the change."),
    comment="Audit trail of record changes.",
)

tmp_imp_2023 = Table(
    "tmp_imp_2023",
    metadata,
    Column("imp_id", Integer, primary_key=True, comment="Row id."),
    Column("cust_nm", String(120), comment="Customer name as imported."),
    Column("eml", String(200), comment="Email as imported."),
    Column("ctry_cd", String(2), comment="Country code as imported."),
    Column("imp_dt", Integer, comment="Import date, integer YYYYMMDD."),
    comment="Rows staged during the 2023 CRM import.",
)

STATUS_CODES = {"completed": "C", "cancelled": "X", "pending": "O", "returned": "R"}
CHANNEL_CODES = {"web": 1, "mobile": 2, "store": 3}
SEGMENT_CODES = {"business": "B2B", "consumer": "B2C"}
COUNTRY_CODES = {
    "United States": "US", "Mexico": "MX", "Spain": "ES", "Canada": "CA",
    "Germany": "DE", "United Kingdom": "GB", "Brazil": "BR",
}  # fmt: skip
GROUP_CODES = {
    "Camping": "CMP", "Footwear": "FTW", "Cycling": "CYC",
    "Climbing": "CLB", "Apparel": "APP", "Electronics": "ELC",
}  # fmt: skip

# Internal test accounts: soft-deleted, but with big completed orders that would top every ranking
# (and change every total and rate) if a query forgot to exclude them.
TEST_ACCOUNTS = 6
TEST_ORDER_DATES = (date(2024, 9, 15), date(2024, 11, 20), date(2025, 3, 10), date(2025, 10, 5))
TEST_LINES = (("Four-Season Expedition Tent", 10), ("GPS Sports Watch", 5))
FX_BASE = {"EUR": 1.08, "GBP": 1.27, "MXN": 0.055}


def _ymd(value: date | None) -> int | None:
    return None if value is None else int(value.strftime("%Y%m%d"))


def _months() -> list[date]:
    return [date(year, month, 1) for year in (2024, 2025) for month in range(1, 13)]


def build_rows(seed_value: int = seed.SEED) -> dict[str, list[dict]]:
    store = seed._build_rows(random.Random(seed_value))
    category_names = {c["category_id"]: c["name"] for c in store["categories"]}
    rows: dict[str, list[dict]] = {name: [] for name in metadata.tables}

    rows["prd_grp"] = [{"grp_cd": GROUP_CODES[name], "grp_desc": name} for name in GROUP_CODES]
    rows["vnd_mst"] = [
        {"vnd_no": s["supplier_id"], "vnd_nm": s["name"], "ctry_cd": COUNTRY_CODES[s["country"]]} for s in store["suppliers"]
    ]
    rows["itm_mst"] = [
        {
            "itm_no": p["product_id"],
            "itm_desc": p["name"],
            "grp_cd": GROUP_CODES[category_names[p["category_id"]]],
            "vnd_no": p["supplier_id"],
            "lst_prc_cents": round(p["unit_price"] * 100),
            "std_cost": p["unit_cost"],
            "actv_flg": "N" if p["discontinued"] else "Y",
        }
        for p in store["products"]
    ]
    rows["cust_mst"] = [
        {
            "cust_no": c["customer_id"],
            "cust_nm": c["name"],
            "eml": c["email"],
            "cty": c["city"],
            "ctry_cd": COUNTRY_CODES[c["country"]],
            "seg_cd": SEGMENT_CODES[c["segment"]],
            "crt_dt": _ymd(c["signup_date"]),
            "del_flg": "N",
        }
        for c in store["customers"]
    ]

    lines_by_order: dict[int, list[dict]] = {}
    for item in store["order_items"]:
        lines_by_order.setdefault(item["order_id"], []).append(item)
    for o in store["orders"]:
        lines = lines_by_order.get(o["order_id"], [])
        rows["so_hdr"].append(
            {
                "so_no": o["order_id"],
                "cust_no": o["customer_id"],
                "so_dt": _ymd(o["order_date"]),
                "sts": STATUS_CODES[o["status"]],
                "chnl": CHANNEL_CODES[o["channel"]],
                "shp_dt": _ymd(o["shipped_date"]),
                "tot_amt": round(sum(i["quantity"] * i["unit_price"] for i in lines), 2)
                if o["order_date"] < date(2024, 7, 1)
                else None,
            }
        )
        for number, item in enumerate(lines, start=1):
            rows["so_ln"].append(
                {
                    "so_no": o["order_id"],
                    "ln_no": number,
                    "itm_no": item["product_id"],
                    "qty": item["quantity"],
                    "prc_cents": round(item["unit_price"] * 100),
                    "disc_pct": round(item["discount"] * 100),
                }
            )

    rows["itm_rvw"] = [
        {"rvw_id": r["review_id"], "itm_no": r["product_id"], "cust_no": r["customer_id"], "stars": r["rating"], "rvw_dt": _ymd(r["review_date"])}
        for r in store["reviews"]
    ]

    # Soft-deleted internal test accounts with large completed orders.
    item_by_name = {p["name"]: p for p in store["products"]}
    next_order = max(o["order_id"] for o in store["orders"]) + 1
    for number in range(1, TEST_ACCOUNTS + 1):
        cust_no = 9000 + number
        rows["cust_mst"].append(
            {
                "cust_no": cust_no, "cust_nm": f"ZZ TEST ACCOUNT {number}", "eml": f"qa{number}@internal.test",
                "cty": "Denver", "ctry_cd": "US", "seg_cd": "B2B", "crt_dt": 20240105, "del_flg": "Y",
            }
        )  # fmt: skip
        for order_date in TEST_ORDER_DATES:
            rows["so_hdr"].append(
                {
                    "so_no": next_order, "cust_no": cust_no, "so_dt": _ymd(order_date), "sts": "C", "chnl": 1,
                    "shp_dt": _ymd(order_date) + 1, "tot_amt": None,
                }
            )  # fmt: skip
            for line, (name, qty) in enumerate(TEST_LINES, start=1):
                product = item_by_name[name]
                rows["so_ln"].append(
                    {
                        "so_no": next_order, "ln_no": line, "itm_no": product["product_id"], "qty": qty,
                        "prc_cents": round(product["unit_price"] * 100), "disc_pct": 0,
                    }
                )  # fmt: skip
            next_order += 1

    for k, month in enumerate(_months()):
        for currency, base in FX_BASE.items():
            rate = base * (1 + 0.03 * math.sin(k / 2 + len(currency)))
            rows["fx_rt"].append({"ccy": currency, "eff_dt": _ymd(month), "usd_per_unit": round(rate, 4)})

    rows["whs_loc"] = [
        {"whs_cd": "DEN1", "whs_nm": "Denver Central", "cty": "Denver", "ctry_cd": "US"},
        {"whs_cd": "MAD1", "whs_nm": "Madrid Sur", "cty": "Madrid", "ctry_cd": "ES"},
        {"whs_cd": "GDL1", "whs_nm": "Guadalajara Norte", "cty": "Guadalajara", "ctry_cd": "MX"},
    ]

    rng = random.Random(seed_value + 1)
    tables = ("cust_mst", "itm_mst", "so_hdr", "so_ln")
    for log_id in range(1, 121):
        stamp = date(2024, 1, 1).toordinal() + rng.randint(0, 729)
        rows["aud_log"].append(
            {
                "log_id": log_id, "tbl_nm": rng.choice(tables), "rec_id": rng.randint(1, 2000),
                "act_cd": rng.choice("IUD"), "act_ts": _ymd(date.fromordinal(stamp)) * 1_000_000 + rng.randint(0, 235959),
                "usr_id": rng.choice(["etl_job", "mlopez", "jsmith", "admin"]),
            }
        )  # fmt: skip
    for imp_id in range(1, 41):
        customer = store["customers"][rng.randrange(len(store["customers"]))]
        rows["tmp_imp_2023"].append(
            {
                "imp_id": imp_id, "cust_nm": customer["name"].upper(), "eml": customer["email"],
                "ctry_cd": COUNTRY_CODES[customer["country"]], "imp_dt": 20231115,
            }
        )  # fmt: skip
    return rows


def build_sqlite(path: str | Path, seed_value: int = seed.SEED) -> dict[str, int]:
    """Create (or overwrite) the legacy sample database at ``path``. Returns row counts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    try:
        return populate(engine, seed_value)
    finally:
        engine.dispose()


def populate(engine: Engine, seed_value: int = seed.SEED) -> dict[str, int]:
    """Drop and recreate the legacy tables in any database, then insert the rows. Returns row counts."""
    rows = build_rows(seed_value)
    metadata.drop_all(engine)
    metadata.create_all(engine)
    with engine.begin() as conn:
        for table in metadata.sorted_tables:
            if rows[table.name]:
                conn.execute(table.insert(), rows[table.name])
    return {name: len(r) for name, r in rows.items()}
