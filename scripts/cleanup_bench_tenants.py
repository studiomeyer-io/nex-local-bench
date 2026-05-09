"""Drop all nex-bench-* tenant data from matthiasmeyer_db.

Usage:
    python scripts/cleanup_bench_tenants.py            # dry-run
    python scripts/cleanup_bench_tenants.py --execute  # actually delete

Useful as a final cleanup after a long bench run, or to prune leftover
tenants from crashed runs. The adapter already calls close() per question
which deletes its own tenant — this is a sweep-up tool.
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env", override=False)

TABLES = [
    "nex_learnings",
    "nex_entity_observations",  # via FK from nex_entities
    "nex_entity_relations",
    "nex_entities",
    "nex_sessions",
    "nex_decisions",
]


def conn_params() -> dict:
    return dict(
        host=os.environ.get("NEX_BENCH_PG_HOST", "127.0.0.1"),
        port=int(os.environ.get("NEX_BENCH_PG_PORT", "5433")),
        user=os.environ.get("NEX_BENCH_PG_USER", "matthiasmeyer"),
        password=os.environ["NEX_BENCH_PG_PASSWORD"],
        dbname=os.environ.get("NEX_BENCH_PG_DBNAME", "matthiasmeyer_db"),
    )


def count_bench(conn, table: str) -> int:
    if table == "nex_entity_observations":
        sql = (
            "SELECT count(*) FROM nex_entity_observations "
            "WHERE entity_id IN (SELECT id FROM nex_entities WHERE tenant_id LIKE 'nex-bench-%')"
        )
    elif table == "nex_entity_relations":
        sql = (
            "SELECT count(*) FROM nex_entity_relations "
            "WHERE from_entity_id IN (SELECT id FROM nex_entities WHERE tenant_id LIKE 'nex-bench-%') "
            "OR to_entity_id IN (SELECT id FROM nex_entities WHERE tenant_id LIKE 'nex-bench-%')"
        )
    else:
        sql = f"SELECT count(*) FROM {table} WHERE tenant_id LIKE 'nex-bench-%'"
    with conn.cursor() as cur:
        cur.execute(sql)
        return cur.fetchone()[0]


def delete_bench(conn, table: str) -> int:
    if table == "nex_entity_observations":
        sql = (
            "DELETE FROM nex_entity_observations "
            "WHERE entity_id IN (SELECT id FROM nex_entities WHERE tenant_id LIKE 'nex-bench-%')"
        )
    elif table == "nex_entity_relations":
        sql = (
            "DELETE FROM nex_entity_relations "
            "WHERE from_entity_id IN (SELECT id FROM nex_entities WHERE tenant_id LIKE 'nex-bench-%') "
            "OR to_entity_id IN (SELECT id FROM nex_entities WHERE tenant_id LIKE 'nex-bench-%')"
        )
    else:
        sql = f"DELETE FROM {table} WHERE tenant_id LIKE 'nex-bench-%'"
    with conn.cursor() as cur:
        cur.execute(sql)
        return cur.rowcount


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="actually delete (default: dry-run)")
    args = ap.parse_args()

    with psycopg.connect(**conn_params()) as conn:
        before = {t: count_bench(conn, t) for t in TABLES}
        total = sum(before.values())
        print("Bench tenant rows currently in DB:")
        for t, n in before.items():
            print(f"  {t}: {n}")
        print(f"  TOTAL: {total}")

        if not args.execute:
            print("\nDry-run only. Use --execute to delete.")
            return

        if total == 0:
            print("\nNothing to delete.")
            return

        deleted = {t: delete_bench(conn, t) for t in TABLES}
        conn.commit()
        print("\nDeleted:")
        for t, n in deleted.items():
            print(f"  {t}: {n}")


if __name__ == "__main__":
    main()
