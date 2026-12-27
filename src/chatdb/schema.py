"""Sample database schema with table and column descriptions.

The descriptions live on the SQLAlchemy objects as ``comment=`` so there is a
single source of truth: the same text is embedded for retrieval, shown to the
model in the prompt, and (on PostgreSQL) stored as real ``COMMENT`` metadata.

Business definitions that change what a "correct" answer is (what counts as
revenue, which statuses exist) are written into the column descriptions on
purpose. Without them the model has to guess, and so does whoever grades it.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Date,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
)

DATA_START = "2024-01-01"
DATA_END = "2025-12-31"

metadata = MetaData()

customers = Table(
    "customers",
    metadata,
    Column("customer_id", Integer, primary_key=True, comment="Unique customer identifier."),
    Column("name", String(120), nullable=False, comment="Customer's full name, or the company name for business customers."),
    Column("email", String(200), nullable=False, comment="Contact email address."),
    Column("city", String(80), nullable=False, comment="City the customer is based in."),
    Column("country", String(60), nullable=False, comment="Country the customer is based in, in English, e.g. 'Mexico', 'Spain', 'United States'."),
    Column(
        "segment",
        String(20),
        nullable=False,
        comment="Customer type: 'consumer' (an individual) or 'business' (a company buying for work).",
    ),
    Column("signup_date", Date, nullable=False, comment="Date the customer created their account (YYYY-MM-DD)."),
    CheckConstraint("segment IN ('consumer', 'business')", name="ck_customers_segment"),
    comment=(
        "People and companies who have an account with the store. One row per customer. "
        "A customer can exist without ever placing an order."
    ),
)

suppliers = Table(
    "suppliers",
    metadata,
    Column("supplier_id", Integer, primary_key=True, comment="Unique supplier identifier."),
    Column("name", String(120), nullable=False, comment="Supplier company name."),
    Column("country", String(60), nullable=False, comment="Country the supplier ships from, in English."),
    comment="Companies the store buys its products from (vendors, manufacturers). One row per supplier.",
)

categories = Table(
    "categories",
    metadata,
    Column("category_id", Integer, primary_key=True, comment="Unique category identifier."),
    Column("name", String(60), nullable=False, comment="Category name, e.g. 'Camping', 'Footwear', 'Cycling'."),
    comment="Product categories (departments) used to group the catalogue. One row per category.",
)

products = Table(
    "products",
    metadata,
    Column("product_id", Integer, primary_key=True, comment="Unique product identifier."),
    Column("name", String(120), nullable=False, comment="Product name as shown in the catalogue."),
    Column("category_id", Integer, ForeignKey("categories.category_id"), nullable=False, comment="Category the product belongs to."),
    Column("supplier_id", Integer, ForeignKey("suppliers.supplier_id"), nullable=False, comment="Supplier the product is bought from."),
    Column(
        "unit_price",
        Float,
        nullable=False,
        comment="Current list price per unit in USD. The price actually charged on an order is order_items.unit_price.",
    ),
    Column("unit_cost", Float, nullable=False, comment="What the store pays the supplier per unit, in USD. Used for margin and profit."),
    Column(
        "discontinued",
        Boolean,
        nullable=False,
        comment="1 if the product is no longer sold, 0 if it is still active.",
    ),
    comment=(
        "The product catalogue: every item the store sells or has sold, with its list price, cost, "
        "category and supplier. One row per product."
    ),
)

orders = Table(
    "orders",
    metadata,
    Column("order_id", Integer, primary_key=True, comment="Unique order identifier."),
    Column("customer_id", Integer, ForeignKey("customers.customer_id"), nullable=False, comment="Customer who placed the order."),
    Column("order_date", Date, nullable=False, comment="Date the order was placed (YYYY-MM-DD)."),
    Column(
        "status",
        String(20),
        nullable=False,
        comment=(
            "Order status: 'completed', 'pending', 'cancelled' or 'returned'. "
            "Only 'completed' orders count as sales or revenue."
        ),
    ),
    Column("channel", String(20), nullable=False, comment="Where the order was placed: 'web', 'mobile' or 'store'."),
    Column(
        "shipped_date",
        Date,
        nullable=True,
        comment="Date the order left the warehouse (YYYY-MM-DD). NULL for pending and cancelled orders.",
    ),
    CheckConstraint("status IN ('completed', 'pending', 'cancelled', 'returned')", name="ck_orders_status"),
    CheckConstraint("channel IN ('web', 'mobile', 'store')", name="ck_orders_channel"),
    comment=(
        "Order headers: one row per order (purchase), with who placed it, when, through which sales "
        "channel and its status. The products and amounts are in order_items."
    ),
)

order_items = Table(
    "order_items",
    metadata,
    Column("order_item_id", Integer, primary_key=True, comment="Unique line identifier."),
    Column("order_id", Integer, ForeignKey("orders.order_id"), nullable=False, comment="Order this line belongs to."),
    Column("product_id", Integer, ForeignKey("products.product_id"), nullable=False, comment="Product sold on this line."),
    Column("quantity", Integer, nullable=False, comment="Number of units sold on this line."),
    Column("unit_price", Float, nullable=False, comment="Price charged per unit on this order, in USD, before discount."),
    Column(
        "discount",
        Float,
        nullable=False,
        comment=(
            "Discount on this line as a fraction from 0 to 0.3 (0.1 means 10% off). "
            "Line revenue = quantity * unit_price * (1 - discount)."
        ),
    ),
    comment=(
        "Order lines: one row per product on an order, with quantity, price and discount. "
        "Revenue, sales amount, units sold and margin are calculated from this table, "
        "joined to orders to keep only completed orders."
    ),
    # Lines mean little without their order header (status, date, customer), so retrieval
    # always sends the two tables together.
    info={"companions": ("orders",)},
)

reviews = Table(
    "reviews",
    metadata,
    Column("review_id", Integer, primary_key=True, comment="Unique review identifier."),
    Column("product_id", Integer, ForeignKey("products.product_id"), nullable=False, comment="Product being reviewed."),
    Column("customer_id", Integer, ForeignKey("customers.customer_id"), nullable=False, comment="Customer who wrote the review."),
    Column("rating", Integer, nullable=False, comment="Star rating from 1 (worst) to 5 (best)."),
    Column("review_date", Date, nullable=False, comment="Date the review was posted (YYYY-MM-DD)."),
    CheckConstraint("rating BETWEEN 1 AND 5", name="ck_reviews_rating"),
    comment="Product reviews left by customers: a 1-5 star rating per review. One row per review.",
)

TABLE_NAMES: tuple[str, ...] = tuple(metadata.tables)


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    type: str
    description: str
    primary_key: bool
    references: str | None  # "table.column" when the column is a foreign key


@dataclass(frozen=True)
class TableInfo:
    name: str
    description: str
    columns: tuple[ColumnInfo, ...]
    companions: tuple[str, ...] = ()  # tables that must always be sent to the model with this one
    rules: tuple[str, ...] = ()  # business rules shown to the model in their own block, not only in the description

    @property
    def foreign_tables(self) -> tuple[str, ...]:
        return tuple(sorted({c.references.split(".")[0] for c in self.columns if c.references}))

    def retrieval_text(self) -> str:
        """Plain-language text embedded for retrieval."""
        cols = " ".join(f"{c.name.replace('_', ' ')}: {c.description}" for c in self.columns)
        return f"{self.name.replace('_', ' ')}. {self.description} {cols}"

    def prompt_text(self) -> str:
        """Schema block shown to the model."""
        lines = [f"TABLE {self.name}  -- {self.description}"]
        for c in self.columns:
            tags = []
            if c.primary_key:
                tags.append("PK")
            if c.references:
                tags.append(f"FK -> {c.references}")
            tag = f" [{', '.join(tags)}]" if tags else ""
            lines.append(f"  {c.name} {c.type}{tag}  -- {c.description}")
        return "\n".join(lines)


def _type_name(column: Column) -> str:
    return {
        Integer: "INTEGER",
        Float: "REAL",
        Boolean: "BOOLEAN",
        Date: "DATE",
        String: "TEXT",
    }.get(type(column.type), str(column.type))


def describe(md: MetaData = metadata) -> dict[str, TableInfo]:
    """Table and column descriptions for every table, keyed by table name."""
    out: dict[str, TableInfo] = {}
    for table in md.tables.values():
        columns = []
        for column in table.columns:
            fk = next(iter(column.foreign_keys), None)
            columns.append(
                ColumnInfo(
                    name=column.name,
                    type=_type_name(column),
                    description=column.comment or "",
                    primary_key=column.primary_key,
                    references=fk.target_fullname if fk is not None else None,
                )
            )
        out[table.name] = TableInfo(
            name=table.name,
            description=table.comment or "",
            columns=tuple(columns),
            companions=tuple(table.info.get("companions", ())),
            rules=tuple(table.info.get("rules", ())),
        )
    return out


def one_line_overview(tables: dict[str, TableInfo]) -> str:
    """Every table in one line each, so the model knows what exists beyond the retrieved detail."""
    return "\n".join(f"- {t.name}: {t.description.split('. ')[0].rstrip('.')}." for t in tables.values())
