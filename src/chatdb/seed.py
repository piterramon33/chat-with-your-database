"""Deterministic sample data for the demo store ("Trailhead Outfitters").

Everything is generated from a fixed random seed and fixed calendar dates, so
the database is identical on every machine and the eval set's gold answers are
reproducible. Nothing here reads the clock.

The data is deliberately shaped so that the interesting questions have
non-trivial answers: some customers never order, a few products are never
sold, some products are discontinued, orders can be cancelled or returned, and
a handful of products are poorly reviewed.
"""

from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

from sqlalchemy import Engine, create_engine

from . import schema

SEED = 20240101
START = date.fromisoformat(schema.DATA_START)
END = date.fromisoformat(schema.DATA_END)

CATEGORIES = ["Camping", "Footwear", "Cycling", "Climbing", "Apparel", "Electronics"]

SUPPLIERS = [
    ("Alpine Gear Co", "United States"),
    ("Sierra Madre Textiles", "Mexico"),
    ("Iberia Outdoor", "Spain"),
    ("Nordwand GmbH", "Germany"),
    ("Maple Ridge Supply", "Canada"),
    ("Pacific Trail Imports", "United States"),
    ("Andes Equipamentos", "Brazil"),
    ("Highland Works", "United Kingdom"),
]

# (name, category, list price in USD)
PRODUCTS = [
    ("Two-Person Dome Tent", "Camping", 189.00),
    ("Four-Season Expedition Tent", "Camping", 449.00),
    ("Down Sleeping Bag -10C", "Camping", 259.00),
    ("Inflatable Sleeping Pad", "Camping", 89.00),
    ("Compact Gas Stove", "Camping", 54.00),
    ("Titanium Cook Set", "Camping", 72.00),
    ("LED Camp Lantern", "Camping", 34.00),
    ("Trail Running Shoes", "Footwear", 129.00),
    ("Waterproof Hiking Boots", "Footwear", 179.00),
    ("Approach Shoes", "Footwear", 139.00),
    ("Winter Mountaineering Boots", "Footwear", 389.00),
    ("Recovery Sandals", "Footwear", 49.00),
    ("Merino Hiking Socks 3-Pack", "Footwear", 29.00),
    ("Gaiters", "Footwear", 39.00),
    ("Gravel Bike Helmet", "Cycling", 99.00),
    ("Clipless Pedal Set", "Cycling", 119.00),
    ("Bikepacking Frame Bag", "Cycling", 79.00),
    ("Cycling Bib Shorts", "Cycling", 109.00),
    ("Tubeless Repair Kit", "Cycling", 24.00),
    ("Front Bike Light 800lm", "Cycling", 64.00),
    ("Floor Pump", "Cycling", 45.00),
    ("Dynamic Climbing Rope 60m", "Climbing", 219.00),
    ("Climbing Harness", "Climbing", 74.00),
    ("Locking Carabiner Set", "Climbing", 42.00),
    ("Chalk Bag", "Climbing", 19.00),
    ("Climbing Helmet", "Climbing", 84.00),
    ("Belay Device", "Climbing", 32.00),
    ("Crash Pad", "Climbing", 199.00),
    ("Rain Shell Jacket", "Apparel", 229.00),
    ("Insulated Down Jacket", "Apparel", 279.00),
    ("Softshell Pants", "Apparel", 119.00),
    ("Merino Base Layer", "Apparel", 85.00),
    ("Sun Hoodie", "Apparel", 65.00),
    ("Fleece Beanie", "Apparel", 22.00),
    ("Trekking Gloves", "Apparel", 36.00),
    ("GPS Sports Watch", "Electronics", 349.00),
    ("Rechargeable Headlamp", "Electronics", 59.00),
    ("Solar Power Bank", "Electronics", 79.00),
    ("Satellite Messenger", "Electronics", 299.00),
    ("Action Camera", "Electronics", 329.00),
    ("Handheld GPS Unit", "Electronics", 249.00),
    ("Avalanche Beacon", "Electronics", 379.00),
]

# Products that stay in the catalogue but are never sold or reviewed.
NEVER_ORDERED = {"Crash Pad", "Avalanche Beacon", "Gaiters"}
# Products that were sold in the past and have since been withdrawn.
DISCONTINUED = {"Compact Gas Stove", "Recovery Sandals", "Floor Pump", "Handheld GPS Unit"}
# Products with a quality problem: their reviews skew low.
POORLY_RATED = {"Inflatable Sleeping Pad", "Tubeless Repair Kit", "Solar Power Bank"}

LOCATIONS = {
    "United States": ["Denver", "Seattle", "Austin", "Portland", "Boston"],
    "Mexico": ["Mexico City", "Guadalajara", "Monterrey", "Puebla"],
    "Spain": ["Madrid", "Barcelona", "Valencia", "Bilbao"],
    "Canada": ["Vancouver", "Toronto", "Calgary"],
    "Germany": ["Munich", "Berlin", "Hamburg"],
    "United Kingdom": ["London", "Manchester", "Edinburgh"],
    "Brazil": ["Sao Paulo", "Curitiba", "Belo Horizonte"],
}
COUNTRY_WEIGHTS = [30, 20, 16, 12, 9, 8, 5]

FIRST_NAMES = [
    "Ana", "Luis", "Maria", "Carlos", "Sofia", "Diego", "Lucia", "Javier", "Elena", "Pablo",
    "Emma", "Noah", "Olivia", "Liam", "Ava", "Ethan", "Mia", "Lucas", "Chloe", "Owen",
    "Hannah", "Felix", "Greta", "Jonas", "Clara", "Marta", "Rafael", "Beatriz", "Tomas", "Ines",
]
LAST_NAMES = [
    "Garcia", "Martinez", "Lopez", "Hernandez", "Gonzalez", "Perez", "Sanchez", "Ramirez", "Torres", "Flores",
    "Smith", "Johnson", "Brown", "Wilson", "Taylor", "Clark", "Walker", "Young", "Schmidt", "Weber",
    "Silva", "Costa", "Moreau", "Novak", "Keller", "Campbell", "Reid", "Fraser", "Vargas", "Castillo",
]
COMPANY_STEMS = [
    "Summit", "Ridgeline", "Basecamp", "Northface Guides", "Cordillera", "Blue Peak", "Wayfinder", "Granite",
    "Timberline", "Open Trail", "Red Rock", "Glacier", "Canyon", "Sendero", "Altitude", "Wild Coast",
]
COMPANY_SUFFIXES = ["Adventures", "Expeditions", "Outdoor School", "Tours", "Club", "Rentals"]

CHANNELS = ["web", "mobile", "store"]
CHANNEL_WEIGHTS = [50, 30, 20]
DISCOUNTS = [0.0, 0.0, 0.0, 0.0, 0.05, 0.1, 0.1, 0.15, 0.2, 0.3]

N_CUSTOMERS = 160
N_ORDERS = 1900
PENDING_FROM = date(2025, 12, 12)  # orders this recent may still be pending


def _random_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def _build_rows(rng: random.Random) -> dict[str, list[dict]]:
    category_ids = {name: i for i, name in enumerate(CATEGORIES, start=1)}
    categories = [{"category_id": i, "name": name} for name, i in category_ids.items()]
    suppliers = [{"supplier_id": i, "name": n, "country": c} for i, (n, c) in enumerate(SUPPLIERS, start=1)]

    products = []
    for product_id, (name, category, price) in enumerate(PRODUCTS, start=1):
        products.append(
            {
                "product_id": product_id,
                "name": name,
                "category_id": category_ids[category],
                "supplier_id": rng.randint(1, len(SUPPLIERS)),
                "unit_price": price,
                "unit_cost": round(price * rng.uniform(0.42, 0.68), 2),
                "discontinued": name in DISCONTINUED,
            }
        )

    countries = list(LOCATIONS)
    customers = []
    used_names: set[str] = set()
    for customer_id in range(1, N_CUSTOMERS + 1):
        segment = "business" if rng.random() < 0.25 else "consumer"
        while True:
            if segment == "business":
                name = f"{rng.choice(COMPANY_STEMS)} {rng.choice(COMPANY_SUFFIXES)}"
            else:
                name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            if name not in used_names:
                used_names.add(name)
                break
        country = rng.choices(countries, weights=COUNTRY_WEIGHTS)[0]
        customers.append(
            {
                "customer_id": customer_id,
                "name": name,
                "email": f"{name.lower().replace(' ', '.')}@example.com",
                "city": rng.choice(LOCATIONS[country]),
                "country": country,
                "segment": segment,
                "signup_date": _random_date(rng, date(2023, 7, 1), date(2025, 11, 30)),
            }
        )

    # About one customer in twelve signs up and never buys anything.
    buyers = [c for c in customers if rng.random() > 0.08]
    # A few customers buy far more often than the rest.
    buyer_weight = {c["customer_id"]: (4.0 if c["segment"] == "business" else 1.0) * rng.uniform(0.3, 2.0) for c in buyers}

    sellable = [p for p in products if p["name"] not in NEVER_ORDERED]
    popularity = [rng.uniform(0.4, 2.5) for _ in sellable]
    quality = {
        p["product_id"]: (rng.uniform(1.6, 2.6) if p["name"] in POORLY_RATED else rng.uniform(3.4, 4.8)) for p in sellable
    }

    orders: list[dict] = []
    order_items: list[dict] = []
    purchases: list[tuple[int, int, date]] = []  # (customer_id, product_id, order_date) for completed orders
    total_days = (END - START).days
    while len(orders) < N_ORDERS:
        # Skew towards later dates (the store is growing) with a Q4 holiday bump.
        order_date = START + timedelta(days=int(total_days * rng.random() ** 0.8))
        if order_date.month not in (11, 12) and rng.random() >= 0.85:
            continue
        eligible = [c for c in buyers if c["signup_date"] <= order_date]
        if not eligible:
            continue
        customer = rng.choices(eligible, weights=[buyer_weight[c["customer_id"]] for c in eligible])[0]

        roll = rng.random()
        if order_date >= PENDING_FROM and roll < 0.55:
            status = "pending"
        elif roll < 0.07:
            status = "cancelled"
        elif roll < 0.12:
            status = "returned"
        else:
            status = "completed"
        shipped = order_date + timedelta(days=rng.randint(1, 6)) if status in ("completed", "returned") else None

        order_id = len(orders) + 1
        orders.append(
            {
                "order_id": order_id,
                "customer_id": customer["customer_id"],
                "order_date": order_date,
                "status": status,
                "channel": rng.choices(CHANNELS, weights=CHANNEL_WEIGHTS)[0],
                "shipped_date": shipped,
            }
        )
        n_lines = rng.choices([1, 2, 3, 4, 5], weights=[35, 30, 20, 10, 5])[0]
        for product in _sample_weighted(rng, sellable, popularity, n_lines):
            if product["name"] in DISCONTINUED and order_date >= date(2025, 7, 1):
                continue  # withdrawn products stop selling mid-2025
            order_items.append(
                {
                    "order_item_id": len(order_items) + 1,
                    "order_id": order_id,
                    "product_id": product["product_id"],
                    "quantity": rng.choices([1, 2, 3, 4], weights=[60, 25, 10, 5])[0],
                    # Prices drifted up over time: older orders were charged a little less than list.
                    "unit_price": round(product["unit_price"] * (0.92 if order_date.year == 2024 else 1.0), 2),
                    "discount": rng.choice(DISCOUNTS),
                }
            )
            if status == "completed":
                purchases.append((customer["customer_id"], product["product_id"], order_date))
        if not any(item["order_id"] == order_id for item in order_items[-n_lines:]):
            orders.pop()  # every line was skipped; drop the empty order

    orders.sort(key=lambda o: (o["order_date"], o["order_id"]))
    renumber = {o["order_id"]: i for i, o in enumerate(orders, start=1)}
    for o in orders:
        o["order_id"] = renumber[o["order_id"]]
    for item in order_items:
        item["order_id"] = renumber[item["order_id"]]

    reviews = []
    for customer_id, product_id, order_date in purchases:
        if rng.random() > 0.22:
            continue
        rating = max(1, min(5, round(rng.gauss(quality[product_id], 0.9))))
        reviews.append(
            {
                "review_id": len(reviews) + 1,
                "product_id": product_id,
                "customer_id": customer_id,
                "rating": rating,
                "review_date": min(END, order_date + timedelta(days=rng.randint(5, 40))),
            }
        )

    return {
        "categories": categories,
        "suppliers": suppliers,
        "products": products,
        "customers": customers,
        "orders": orders,
        "order_items": order_items,
        "reviews": reviews,
    }


def _sample_weighted(rng: random.Random, items: list[dict], weights: list[float], k: int) -> list[dict]:
    """k distinct items, chosen with probability proportional to weight."""
    pool = list(zip(items, weights))
    chosen = []
    for _ in range(min(k, len(pool))):
        pick = rng.choices(range(len(pool)), weights=[w for _, w in pool])[0]
        chosen.append(pool.pop(pick)[0])
    return chosen


def populate(engine: Engine, seed: int = SEED) -> dict[str, int]:
    """Drop and recreate every table, then insert the sample rows. Returns row counts."""
    rows = _build_rows(random.Random(seed))
    schema.metadata.drop_all(engine)
    schema.metadata.create_all(engine)
    with engine.begin() as conn:
        for table in schema.metadata.sorted_tables:  # parents before children
            conn.execute(table.insert(), rows[table.name])
    return {name: len(r) for name, r in rows.items()}


def build_sqlite(path: str | Path, seed: int = SEED) -> dict[str, int]:
    """Create (or overwrite) the sample SQLite database at ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path.as_posix()}")
    try:
        return populate(engine, seed)
    finally:
        engine.dispose()


def ensure_sqlite(path: str | Path) -> bool:
    """Create the sample database if it does not exist yet. Returns True if it was created."""
    if Path(path).exists():
        return False
    build_sqlite(path)
    return True
