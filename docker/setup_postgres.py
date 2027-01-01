"""Load both samples into PostgreSQL and give the assistant a role that can only read them.

Run by the ``setup`` service of docker-compose.yml before the app starts. It is safe to run again:
each sample is dropped and reloaded from the same seed, and the grants are applied afresh.

Environment:
    CHATDB_ADMIN_URL        a role that may create databases and roles (the postgres superuser here)
    CHATDB_READER_PASSWORD  password for the chatdb_reader role the app logs in with
"""

from __future__ import annotations

import os
import sys
import time

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

from chatdb.datasets import get_dataset

READER = "chatdb_reader"
DATASETS = ("store", "legacy")


def _engine(admin_url: str, database: str, **kwargs):
    return create_engine(make_url(admin_url).set(database=database), **kwargs)


def _wait_for(admin_url: str, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while True:
        try:
            engine = _engine(admin_url, make_url(admin_url).database or "postgres")
            with engine.connect():
                engine.dispose()
                return
        except OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(2)


def main() -> int:
    admin_url = os.environ["CHATDB_ADMIN_URL"]
    password = os.environ.get("CHATDB_READER_PASSWORD", "")
    if not password or "'" in password:
        print("Set CHATDB_READER_PASSWORD (without single quotes).", file=sys.stderr)
        return 2
    _wait_for(admin_url)

    admin = _engine(admin_url, make_url(admin_url).database or "postgres", isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        existing = {row[0] for row in conn.execute(text("SELECT datname FROM pg_database"))}
        for name in DATASETS:
            if f"chatdb_{name}" not in existing:
                conn.execute(text(f'CREATE DATABASE "chatdb_{name}"'))
        if conn.execute(text("SELECT 1 FROM pg_roles WHERE rolname = :r"), {"r": READER}).first():
            conn.execute(text(f"ALTER ROLE {READER} LOGIN PASSWORD '{password}'"))
        else:
            conn.execute(text(f"CREATE ROLE {READER} LOGIN PASSWORD '{password}'"))
    admin.dispose()

    for name in DATASETS:
        engine = _engine(admin_url, f"chatdb_{name}")
        counts = get_dataset(name).populate(engine)
        with engine.begin() as conn:
            conn.execute(text(f'GRANT CONNECT ON DATABASE "chatdb_{name}" TO {READER}'))
            conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {READER}"))
            conn.execute(text(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {READER}"))
        engine.dispose()
        print(f"chatdb_{name}: {sum(counts.values())} rows in {len(counts)} tables, readable by {READER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
