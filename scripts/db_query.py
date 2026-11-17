"""Read-only SQL against runs/judgebias.db (used by the bias dashboard's explainer; fine to use by hand too).

    .venv/bin/python scripts/db_query.py "SELECT id, name, status FROM runs WHERE id >= 85"
    .venv/bin/python scripts/db_query.py --limit 20 --full "SELECT user, response FROM calls WHERE key = '...'"
    .venv/bin/python scripts/db_query.py --schema

The database is opened read-only with query_only on, so nothing can be changed through this. It runs exactly one
SELECT / WITH / EXPLAIN statement (or PRAGMA table_info), stops after --timeout seconds, and prints at most --limit
rows. Long text is clipped to 300 characters unless --full is given.
"""
from __future__ import annotations

import argparse
import re
import sqlite3
import sys
import time
from pathlib import Path

DB = Path(__file__).resolve().parent.parent / "runs" / "judgebias.db"
ALLOWED = re.compile(r"^\s*(select|with|explain|pragma\s+table_info)\b", re.IGNORECASE)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sql", nargs="?", help="one SELECT / WITH / EXPLAIN statement")
    ap.add_argument("--limit", type=int, default=200, help="max rows to print (default 200)")
    ap.add_argument("--timeout", type=float, default=60, help="seconds before the query is stopped (default 60)")
    ap.add_argument("--full", action="store_true", help="do not clip long values")
    ap.add_argument("--schema", action="store_true", help="print every table's CREATE statement and row-count hints")
    a = ap.parse_args()

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True, timeout=30)
    conn.execute("PRAGMA query_only = ON")
    if a.schema:
        for name, sql in conn.execute("SELECT name, sql FROM sqlite_master WHERE type IN ('table', 'index') ORDER BY type DESC, name"):
            print(sql + ";\n")
        print("-- runs: one row per run (config/progress/metrics are JSON). evals: one row per verdict, keyed by run_id.\n"
              "-- calls: the global model-call cache, ~13 GB. Look calls up by key (evals.call_key / judge_call_key),\n"
              "-- never scan it without a WHERE on key or a small LIMIT.")
        return 0
    if not a.sql or not ALLOWED.match(a.sql):
        print("error: give exactly one SELECT / WITH / EXPLAIN statement (or PRAGMA table_info(<table>))", file=sys.stderr)
        return 2
    deadline = time.time() + a.timeout
    conn.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    try:
        cur = conn.execute(a.sql)
        rows = cur.fetchmany(a.limit + 1)
    except sqlite3.OperationalError as e:
        msg = "stopped after %.0f s (add a WHERE / LIMIT, or raise --timeout)" % a.timeout if "interrupt" in str(e) else str(e)
        print(f"error: {msg}", file=sys.stderr)
        return 1
    except (sqlite3.Error, sqlite3.Warning) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    head = [d[0] for d in cur.description or []]
    more = len(rows) > a.limit
    rows = rows[:a.limit]

    def cell(v):
        s = "NULL" if v is None else f"{v:.4g}" if isinstance(v, float) else str(v)
        s = s.replace("\n", "\\n")
        return s if a.full or len(s) <= 300 else s[:297] + "..."

    print(" | ".join(head))
    for r in rows:
        print(" | ".join(cell(v) for v in r))
    print(f"({len(rows)} row{'s' if len(rows) != 1 else ''}{', more not shown: raise --limit' if more else ''})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
