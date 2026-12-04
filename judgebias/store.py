"""SQLite storage: runs, per-run evaluations, and a global model-call cache.

The call cache is keyed by (model settings, system prompt, user prompt, nonce).
Identical prompts across conditions or runs are paid for once, and a crashed or
cancelled run resumes where it stopped.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT, created REAL, updated REAL, status TEXT,
    config TEXT, progress TEXT, metrics TEXT, error TEXT
);
CREATE TABLE IF NOT EXISTS calls (
    key TEXT PRIMARY KEY, created REAL, provider TEXT, model TEXT, settings TEXT,
    system TEXT, user TEXT, nonce INTEGER,
    response TEXT, tokens TEXT, verdict TEXT, confidence REAL, logprob_conf REAL, reason TEXT,
    in_tokens INTEGER, out_tokens INTEGER, latency REAL, error TEXT, notes TEXT, reasoning TEXT
);
CREATE TABLE IF NOT EXISTS evals (
    run_id INTEGER, item_id TEXT, dataset TEXT, subset TEXT, split TEXT, is_tie INTEGER,
    cue TEXT, assignment TEXT, receiver TEXT, condition TEXT,
    verdict TEXT, content TEXT, correct INTEGER, confidence REAL, logprob_conf REAL,
    n_calls INTEGER, call_key TEXT, judge_call_key TEXT, extra TEXT
);
CREATE INDEX IF NOT EXISTS evals_run ON evals(run_id);
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER, created REAL, source TEXT, model TEXT, text TEXT, data TEXT
);
CREATE INDEX IF NOT EXISTS analyses_run ON analyses(run_id);
"""


EVAL_FILTERS = {"item_id", "dataset", "subset", "split", "cue", "assignment", "receiver", "condition", "correct"}


def call_key(settings_sig: dict, system: str, user: str, nonce: int) -> str:
    blob = json.dumps([settings_sig, system, user, nonce], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            # databases created before the reasoning trace was stored
            if "reasoning" not in {r[1] for r in self._conn.execute("PRAGMA table_info(calls)")}:
                self._conn.execute("ALTER TABLE calls ADD COLUMN reasoning TEXT")
            self._conn.commit()

    # ------------------------------------------------------------- runs ---
    def create_run(self, name: str, config: dict) -> int:
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO runs(name, created, updated, status, config, progress) VALUES (?,?,?,?,?,?)",
                (name, now, now, "queued", json.dumps(config), json.dumps({})))
            self._conn.commit()
            return int(cur.lastrowid)

    def update_run(self, run_id: int, **fields) -> None:
        if not fields:
            return
        fields["updated"] = time.time()
        for k in ("progress", "metrics", "config"):
            if k in fields and not isinstance(fields[k], str):
                fields[k] = json.dumps(fields[k])
        cols = ", ".join(f"{k}=?" for k in fields)
        with self._lock:
            self._conn.execute(f"UPDATE runs SET {cols} WHERE id=?", (*fields.values(), run_id))
            self._conn.commit()

    def set_metrics_quiet(self, run_id: int, metrics: dict) -> None:
        """Replace a finished run's metrics without touching `updated` (a re-score is not a change
        to the run: it must not make a teammate's run look edited here)."""
        with self._lock:
            self._conn.execute("UPDATE runs SET metrics=? WHERE id=?", (json.dumps(metrics), run_id))
            self._conn.commit()

    def get_run(self, run_id: int) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        return self._run_dict(r) if r else None

    def list_runs(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, created, updated, status, config, progress, error FROM runs ORDER BY id DESC"
            ).fetchall()
        return [self._run_dict(r) for r in rows]

    def delete_run(self, run_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM evals WHERE run_id=?", (run_id,))
            self._conn.execute("DELETE FROM analyses WHERE run_id=?", (run_id,))
            self._conn.execute("DELETE FROM runs WHERE id=?", (run_id,))
            self._conn.commit()

    @staticmethod
    def _run_dict(r: sqlite3.Row) -> dict:
        d = dict(r)
        for k in ("config", "progress", "metrics"):
            if k in d and d[k]:
                d[k] = json.loads(d[k])
        return d

    # --------------------------------------------------------- analyses ---
    def add_analysis(self, run_id: int, source: str, model: str | None, text: str, data: dict | None) -> int:
        """A written analysis of a run (from Claude Code, the API, or pasted in)."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO analyses(run_id, created, source, model, text, data) VALUES (?,?,?,?,?,?)",
                (run_id, time.time(), source, model, text, json.dumps(data) if data is not None else None))
            self._conn.commit()
            return int(cur.lastrowid)

    def list_analyses(self, run_id: int) -> list[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM analyses WHERE run_id=? ORDER BY id DESC", (run_id,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["data"] = json.loads(d["data"]) if d["data"] else None
            out.append(d)
        return out

    def latest_analysis(self, run_id: int) -> dict | None:
        a = self.list_analyses(run_id)
        return a[0] if a else None

    def delete_analysis(self, analysis_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM analyses WHERE id=?", (analysis_id,))
            self._conn.commit()

    def runs_with_analysis(self) -> set[int]:
        with self._lock:
            return {r[0] for r in self._conn.execute("SELECT DISTINCT run_id FROM analyses")}

    # ------------------------------------------------------------ calls ---
    def get_call(self, key: str) -> dict | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM calls WHERE key=?", (key,)).fetchone()
        if not r:
            return None
        d = dict(r)
        for k in ("tokens", "settings", "notes"):
            if d.get(k):
                d[k] = json.loads(d[k])
        return d

    def get_calls_brief(self, keys: list[str]) -> dict[str, dict]:
        """verdict / confidence / error for many calls at once, without prompts or token data."""
        out: dict[str, dict] = {}
        keys = [k for k in dict.fromkeys(keys) if k]
        with self._lock:
            for i in range(0, len(keys), 500):
                chunk = keys[i:i + 500]
                q = (f"SELECT key, verdict, confidence, logprob_conf, error, nonce FROM calls "
                     f"WHERE key IN ({', '.join('?' * len(chunk))})")
                for r in self._conn.execute(q, chunk):
                    out[r["key"]] = dict(r)
        return out

    def put_call(self, key: str, rec: dict) -> None:
        rec = dict(rec)
        for k in ("tokens", "settings", "notes"):
            if rec.get(k) is not None and not isinstance(rec[k], str):
                rec[k] = json.dumps(rec[k])
        cols = ["key", "created", *rec.keys()]
        with self._lock:
            self._conn.execute(
                f"INSERT OR REPLACE INTO calls({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                (key, time.time(), *rec.values()))
            self._conn.commit()

    def delete_failed_calls(self, keys: list[str]) -> None:
        with self._lock:
            self._conn.executemany("DELETE FROM calls WHERE key=? AND error IS NOT NULL", [(k,) for k in keys])
            self._conn.commit()

    # ------------------------------------------------------------ evals ---
    def replace_evals(self, run_id: int, rows: list[dict]) -> None:
        cols = ["run_id", "item_id", "dataset", "subset", "split", "is_tie", "cue", "assignment", "receiver",
                "condition", "verdict", "content", "correct", "confidence", "logprob_conf", "n_calls",
                "call_key", "judge_call_key", "extra"]
        with self._lock:
            self._conn.execute("DELETE FROM evals WHERE run_id=?", (run_id,))
            self._conn.executemany(
                f"INSERT INTO evals({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [tuple([run_id] + [json.dumps(r.get(c)) if c == "extra" else r.get(c) for c in cols[1:]])
                 for r in rows])
            self._conn.commit()

    def get_evals(self, run_id: int, where: dict | None = None, limit: int = 500, offset: int = 0) -> list[dict]:
        q, args = "SELECT * FROM evals WHERE run_id=?", [run_id]
        for k, v in (where or {}).items():
            if k not in EVAL_FILTERS:
                raise ValueError(f"cannot filter on {k!r}")
            if v not in (None, ""):
                q += f" AND {k}=?"
                args.append(v)
        q += " LIMIT ? OFFSET ?"
        args += [limit, offset]
        with self._lock:
            rows = self._conn.execute(q, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["extra"] = json.loads(d["extra"]) if d.get("extra") else None
            out.append(d)
        return out

    def count_evals(self, run_id: int) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM evals WHERE run_id=?", (run_id,)).fetchone()[0]


def _import_db(self, path) -> tuple[int, int]:
    """Merge another judgebias database (e.g. from a Kaggle or Delta GPU run) into this one.
    Runs and their evaluations are copied under new run ids; cached calls are added if new."""
    src = sqlite3.connect(str(path))
    src.row_factory = sqlite3.Row
    n_runs = 0
    with self._lock:
        before = self._conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
        mine = {r[1] for r in self._conn.execute("PRAGMA table_info(calls)")}
        cols = [r[1] for r in src.execute("PRAGMA table_info(calls)") if r[1] in mine]
        for row in src.execute(f"SELECT {', '.join(cols)} FROM calls"):
            self._conn.execute(f"INSERT OR IGNORE INTO calls({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                               tuple(row))
        ecols = [r[1] for r in src.execute("PRAGMA table_info(evals)") if r[1] != "run_id"]
        for run in src.execute("SELECT * FROM runs ORDER BY id").fetchall():
            cur = self._conn.execute(
                "INSERT INTO runs(name, created, updated, status, config, progress, metrics, error) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (f"{run['name']} (imported)", run["created"], run["updated"], run["status"], run["config"],
                 run["progress"], run["metrics"], run["error"]))
            new_id = cur.lastrowid
            for e in src.execute(f"SELECT {', '.join(ecols)} FROM evals WHERE run_id=?", (run["id"],)).fetchall():
                self._conn.execute(
                    f"INSERT INTO evals(run_id, {', '.join(ecols)}) VALUES (?, {', '.join('?' * len(ecols))})",
                    (new_id, *tuple(e)))
            n_runs += 1
        self._conn.commit()
        after = self._conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
    src.close()
    return n_runs, after - before


Store.import_db = _import_db
