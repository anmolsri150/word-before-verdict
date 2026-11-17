"""Runs as plain files in the repo, so they can be committed and shared.

The SQLite database (runs/judgebias.db, git-ignored) stays as each person's local index and
call cache. This module mirrors every run into `results/` and loads other people's runs
back out of it:

    results/<author>/<YYYYMMDD-HHMM>-<model>-<uid8>/
        run.json            who ran it, when, status, full config, progress
        metrics.json        the scored tables, bias profile and notes
        evals.jsonl.gz      one row per verdict (item x cue x assignment x receiver x condition)
        calls-000.jsonl.gz  every model call the run used: exact prompts and replies
        analyses/<uid>.json one file per written analysis

Nothing here can collide between teammates:
  * every run gets a random id the first time it is exported, and that id (not the local
    database row number, which differs per machine) names its folder;
  * folders live under the author's name (git user.name);
  * there is no shared index file to merge; the app just scans the folders;
  * you only ever rewrite your own run folders. If you resume or re-score a run that came
    from someone else, your version is saved as a new run under your name;
  * analyses are one uniquely named file each, so two people can analyze the same run.

All files are written deterministically (sorted, fixed gzip header), so exporting the same
run twice produces identical bytes and no git diff.
"""
from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

CALLS_PER_FILE = 4000
SCHEMA = """
CREATE TABLE IF NOT EXISTS archive_map (
    uid TEXT PRIMARY KEY, run_id INTEGER, author TEXT, path TEXT, theirs INTEGER, synced REAL
);
CREATE TABLE IF NOT EXISTS archive_analyses (uid TEXT PRIMARY KEY, analysis_id INTEGER);
CREATE TABLE IF NOT EXISTS archive_ignored (uid TEXT PRIMARY KEY);
"""
_author_cache: dict[str, str] = {}


def slug(s: str, n: int = 40) -> str:
    return (re.sub(r"[^a-z0-9]+", "-", (s or "").lower()).strip("-") or "x")[:n].strip("-")


def author(root: Path) -> str:
    """Who is exporting: JUDGEBIAS_AUTHOR, else git user.name, else the login name."""
    env = os.environ.get("JUDGEBIAS_AUTHOR")
    if env:
        return slug(env)
    key = str(root)
    if key not in _author_cache:
        name = ""
        try:
            name = subprocess.run(["git", "config", "user.name"], cwd=root if root.exists() else None,
                                  capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:  # noqa: BLE001
            pass
        _author_cache[key] = slug(name or os.environ.get("USER") or os.environ.get("USERNAME") or "unknown")
    return _author_cache[key]


def _init(store) -> None:
    with store._lock:
        store._conn.executescript(SCHEMA)
        store._conn.commit()


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl_gz(path: Path, rows: list[dict]) -> None:
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as f:
        for r in rows:
            f.write((json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def _read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _run_call_keys(store, run: dict, evals: list[dict]) -> list[str]:
    keys = {e[k] for e in evals for k in ("call_key", "judge_call_key") if e.get(k)}
    try:   # probe calls are not stored per run; rebuild their keys from the run's settings
        from . import browse
        from .config import RunConfig
        cfg = RunConfig.from_dict(run["config"])
        for it in browse.run_items(run):
            keys.update(p[4] for p in browse._probe_keys(cfg, it))
    except Exception:  # noqa: BLE001  (data files missing, or a config from an older version)
        pass
    return sorted(keys)


def _map_row(store, run_id: int):
    with store._lock:
        return store._conn.execute("SELECT * FROM archive_map WHERE run_id=?", (run_id,)).fetchone()


def run_authors(store) -> dict[int, dict]:
    _init(store)
    with store._lock:
        return {r["run_id"]: {"author": r["author"], "theirs": bool(r["theirs"]), "path": r["path"]}
                for r in store._conn.execute("SELECT * FROM archive_map")}


def _folder_name(run: dict, uid: str) -> str:
    stamp = time.strftime("%Y%m%d-%H%M", time.gmtime(run.get("created") or 0))
    model = slug(((run.get("config") or {}).get("judge") or {}).get("model") or "run", 32)
    return f"{stamp}-{model}-{uid[:8]}"


def export_run(store, run_id: int, root: Path) -> Path | None:
    """Write (or rewrite) one run's folder. Returns the folder, or None if there was nothing to do."""
    _init(store)
    run = store.get_run(run_id)
    if not run or (run.get("config") or {}).get("combined"):
        return None                           # combined runs are views of runs that are exported themselves
    me = author(root.parent)
    row = _map_row(store, run_id)
    forked_from = None
    if row and row["theirs"]:
        if (run.get("updated") or 0) <= (row["synced"] or 0) + 1e-6:
            return None                       # someone else's run, unchanged here: leave their files alone
        forked_from = row["uid"]              # changed here (resumed / re-scored): save as my own run
        with store._lock:
            store._conn.execute("DELETE FROM archive_map WHERE run_id=?", (run_id,))
            store._conn.commit()
        row = None
    if row:
        uid, folder = row["uid"], root / row["path"]
    else:
        uid = uuid.uuid4().hex
        folder = root / me / _folder_name(run, uid)
    folder.mkdir(parents=True, exist_ok=True)

    evals = store.get_evals(run_id, limit=10_000_000)
    for e in evals:
        e.pop("run_id", None)
    evals.sort(key=lambda e: (e["dataset"], e["item_id"], e["cue"], e["assignment"], e["receiver"], e["condition"]))
    keys = _run_call_keys(store, run, evals)
    calls = []
    for i in range(0, len(keys), 500):
        chunk = keys[i:i + 500]
        q = f"SELECT * FROM calls WHERE key IN ({', '.join('?' * len(chunk))})"
        with store._lock:     # per chunk, so a run starting meanwhile is not held up
            calls += [dict(r) for r in store._conn.execute(q, chunk)]
    # sorted by prompt, so neighbouring lines share text and compress several times better
    calls.sort(key=lambda c: (c.get("system") or "", c.get("user") or "", c.get("nonce") or 0, c["key"]))

    old = {p.name for p in folder.glob("calls-*.jsonl.gz")}
    new = set()
    for n, i in enumerate(range(0, len(calls), CALLS_PER_FILE)):
        name = f"calls-{n:03d}.jsonl.gz"
        _write_jsonl_gz(folder / name, calls[i:i + CALLS_PER_FILE])
        new.add(name)
    for stale in old - new:
        (folder / stale).unlink()
    _write_jsonl_gz(folder / "evals.jsonl.gz", evals)
    _write_json(folder / "metrics.json", run.get("metrics"))
    head = {"uid": uid, "author": me, "name": run.get("name"), "created": run.get("created"),
            "updated": run.get("updated"), "status": run.get("status"), "error": run.get("error"),
            "config": run.get("config"), "progress": run.get("progress"), "format": 1,
            "counts": {"evals": len(evals), "calls": len(calls)}}
    if forked_from:
        head["forked_from"] = forked_from
    else:
        try:
            prev = json.loads((folder / "run.json").read_text())
            if prev.get("forked_from"):
                head["forked_from"] = prev["forked_from"]
        except Exception:  # noqa: BLE001
            pass
    _write_json(folder / "run.json", head)
    with store._lock:
        store._conn.execute("INSERT OR REPLACE INTO archive_map(uid, run_id, author, path, theirs, synced) "
                            "VALUES (?,?,?,?,0,?)",
                            (uid, run_id, me, str(folder.relative_to(root)), run.get("updated") or 0))
        store._conn.commit()
    for a in store.list_analyses(run_id):
        write_analysis(store, run_id, a, root)
    return folder


def write_analysis(store, run_id: int, analysis: dict, root: Path) -> Path | None:
    """One file per analysis, uniquely named, inside the run's folder (whoever owns the run)."""
    _init(store)
    row = _map_row(store, run_id)
    if not row:
        return None
    with store._lock:
        got = store._conn.execute("SELECT uid FROM archive_analyses WHERE analysis_id=?", (analysis["id"],)).fetchone()
    uid = got["uid"] if got else uuid.uuid4().hex
    d = root / row["path"] / "analyses"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{uid}.json"
    who = author(root.parent)
    if path.exists():
        try:
            who = json.loads(path.read_text(encoding="utf-8")).get("author") or who
        except Exception:  # noqa: BLE001
            pass
    _write_json(path, {"uid": uid, "author": who, "created": analysis.get("created"),
                       "source": analysis.get("source"), "model": analysis.get("model"),
                       "text": analysis.get("text"), "data": analysis.get("data")})
    with store._lock:
        store._conn.execute("INSERT OR REPLACE INTO archive_analyses(uid, analysis_id) VALUES (?,?)",
                            (uid, analysis["id"]))
        store._conn.commit()
    return path


def _insert_run_contents(store, run_id: int, folder: Path) -> None:
    with store._lock:
        mine = [r[1] for r in store._conn.execute("PRAGMA table_info(calls)")]
        for part in sorted(folder.glob("calls-*.jsonl.gz")):
            for c in _read_jsonl_gz(part):
                cols = [k for k in mine if k in c]
                store._conn.execute(f"INSERT OR IGNORE INTO calls({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                                    tuple(c[k] for k in cols))
        store._conn.execute("DELETE FROM evals WHERE run_id=?", (run_id,))
        ecols = [r[1] for r in store._conn.execute("PRAGMA table_info(evals)") if r[1] != "run_id"]
        if (folder / "evals.jsonl.gz").exists():
            rows = _read_jsonl_gz(folder / "evals.jsonl.gz")
            store._conn.executemany(
                f"INSERT INTO evals(run_id, {', '.join(ecols)}) VALUES (?, {', '.join('?' * len(ecols))})",
                [(run_id, *[json.dumps(e.get(c)) if c == "extra" else e.get(c) for c in ecols]) for e in rows])
        store._conn.commit()


def _load_analyses(store, run_id: int, folder: Path) -> int:
    n = 0
    for f in sorted((folder / "analyses").glob("*.json")) if (folder / "analyses").is_dir() else []:
        try:
            a = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        with store._lock:
            if store._conn.execute("SELECT 1 FROM archive_analyses WHERE uid=?", (a["uid"],)).fetchone():
                continue
            cur = store._conn.execute(
                "INSERT INTO analyses(run_id, created, source, model, text, data) VALUES (?,?,?,?,?,?)",
                (run_id, a.get("created"), a.get("source"), a.get("model"), a.get("text"),
                 json.dumps(a["data"]) if a.get("data") is not None else None))
            store._conn.execute("INSERT INTO archive_analyses(uid, analysis_id) VALUES (?,?)", (a["uid"], cur.lastrowid))
            store._conn.commit()
        n += 1
    return n


def import_all(store, root: Path) -> dict:
    """Load every run folder this database has not seen, refresh ones their owner has updated,
    and pick up new analyses. Never writes to `results/`."""
    _init(store)
    out = {"runs": 0, "updated": 0, "analyses": 0}
    if not root.is_dir():
        return out
    me = author(root.parent)
    for head_path in sorted(root.glob("*/*/run.json")):
        folder = head_path.parent
        try:
            head = json.loads(head_path.read_text(encoding="utf-8"))
            uid = head["uid"]
        except Exception:  # noqa: BLE001
            continue
        with store._lock:
            if store._conn.execute("SELECT 1 FROM archive_ignored WHERE uid=?", (uid,)).fetchone():
                continue
            row = store._conn.execute("SELECT * FROM archive_map WHERE uid=?", (uid,)).fetchone()
        rel = str(folder.relative_to(root))
        metrics = None
        if (folder / "metrics.json").exists():
            metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        fields = dict(name=head.get("name"), status=head.get("status"), config=head.get("config") or {},
                      progress=head.get("progress") or {}, metrics=metrics, error=head.get("error"))
        if fields["status"] in ("running", "queued", "pausing"):
            fields["status"] = "interrupted"
        if row is None:
            theirs = int(head.get("author") != me)
            with store._lock:
                cur = store._conn.execute(
                    "INSERT INTO runs(name, created, updated, status, config, progress, metrics, error) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (fields["name"], head.get("created"), head.get("updated"), fields["status"],
                     json.dumps(fields["config"]), json.dumps(fields["progress"]),
                     json.dumps(metrics) if metrics is not None else None, fields["error"]))
                run_id = int(cur.lastrowid)
                store._conn.execute("INSERT INTO archive_map(uid, run_id, author, path, theirs, synced) "
                                    "VALUES (?,?,?,?,?,?)",
                                    (uid, run_id, head.get("author"), rel, theirs, head.get("updated") or 0))
                store._conn.commit()
            _insert_run_contents(store, run_id, folder)
            out["runs"] += 1
        else:
            run_id = row["run_id"]
            if not store.get_run(run_id):
                continue
            if row["theirs"] and (head.get("updated") or 0) > (row["synced"] or 0) + 1e-6:
                with store._lock:   # their owner re-exported it: take the new version, keep the file's timestamp
                    store._conn.execute(
                        "UPDATE runs SET name=?, status=?, config=?, progress=?, metrics=?, error=?, updated=? WHERE id=?",
                        (fields["name"], fields["status"], json.dumps(fields["config"]), json.dumps(fields["progress"]),
                         json.dumps(metrics) if metrics is not None else None, fields["error"], head.get("updated"),
                         run_id))
                    store._conn.execute("UPDATE archive_map SET synced=?, path=? WHERE uid=?",
                                        (head.get("updated") or 0, rel, uid))
                    store._conn.commit()
                _insert_run_contents(store, run_id, folder)
                out["updated"] += 1
        out["analyses"] += _load_analyses(store, run_id, folder)
    return out


def export_all(store, root: Path) -> int:
    """Export every local run whose files are missing or older than the database copy."""
    _init(store)
    n = 0
    for r in store.list_runs():
        if r["status"] in ("running", "queued", "pausing"):
            continue
        row = _map_row(store, r["id"])
        fresh = row and (r.get("updated") or 0) <= (row["synced"] or 0) + 1e-6 and (root / row["path"] / "run.json").exists()
        if not fresh and export_run(store, r["id"], root):
            n += 1
    return n


def sync(store, root: Path) -> dict:
    out = import_all(store, root)
    out["exported"] = export_all(store, root)
    return out


def forget_analysis(store, analysis_id: int, root: Path) -> None:
    _init(store)
    with store._lock:
        got = store._conn.execute("SELECT a.uid, m.path FROM archive_analyses a JOIN analyses x ON x.id=a.analysis_id "
                                  "JOIN archive_map m ON m.run_id=x.run_id WHERE a.analysis_id=?", (analysis_id,)).fetchone()
        if got:   # keep the uid on record so a pull that still has the file does not bring it back
            store._conn.execute("UPDATE archive_analyses SET analysis_id=-1 WHERE uid=?", (got["uid"],))
            store._conn.commit()
    if got:
        f = root / got["path"] / "analyses" / f"{got['uid']}.json"
        if f.exists():
            f.unlink()


def autosave(store, run_id: int) -> None:
    """Export after a run is scored, if this store mirrors to files. Never raises."""
    root = getattr(store, "archive_dir", None)
    if not root:
        return
    try:
        export_run(store, run_id, Path(root))
    except Exception as e:  # noqa: BLE001
        print(f"[archive] could not write run {run_id} to {root}: {type(e).__name__}: {e}")


def rescore_all(store, root: Path | None = None, run_ids: list[int] | None = None) -> list[int]:
    """Re-score finished runs scored by an older metrics version, from their stored verdicts
    (no API calls). Your own runs are written back to results/; teammates' runs only change in
    the local database, so their folders are never touched or forked."""
    from .config import RunConfig
    from .metrics import SCORING_VERSION, rescore
    _init(store)
    done = []
    for r in store.list_runs():
        if run_ids is not None and r["id"] not in run_ids:
            continue
        if r["status"] in ("running", "queued", "pausing"):
            continue
        run = store.get_run(r["id"])
        m = run.get("metrics") if run else None
        if not m or not m.get("table") or (run_ids is None and (m.get("scoring") or 1) >= SCORING_VERSION):
            continue
        rows = store.get_evals(r["id"], limit=10_000_000)
        if not rows:
            continue
        try:
            new = rescore(rows, m, RunConfig.from_dict(run["config"]))
        except Exception as e:  # noqa: BLE001
            print(f"[rescore] run {r['id']}: {type(e).__name__}: {e}")
            continue
        store.set_metrics_quiet(r["id"], new)
        row = _map_row(store, r["id"])
        # Only metrics.json changes; rewriting the whole folder (tens of MB of calls) would hold
        # the database for minutes and stall any run started meanwhile.
        if root is not None and row is not None and not row["theirs"]:
            path = root / row["path"] / "metrics.json"
            if path.parent.is_dir():
                try:
                    _write_json(path, new)
                except Exception as e:  # noqa: BLE001
                    print(f"[rescore] could not write {path}: {type(e).__name__}: {e}")
        done.append(r["id"])
    return done


def forget_run(store, run_id: int, root: Path) -> None:
    """Called when a run is deleted locally. Your own run: its folder is removed (commit the
    deletion to remove it for everyone). Someone else's: it is only hidden on this machine."""
    _init(store)
    row = _map_row(store, run_id)
    if not row:
        return
    with store._lock:
        if row["theirs"]:
            store._conn.execute("INSERT OR IGNORE INTO archive_ignored(uid) VALUES (?)", (row["uid"],))
        store._conn.execute("DELETE FROM archive_map WHERE run_id=?", (run_id,))
        store._conn.commit()
    if not row["theirs"]:
        folder = (root / row["path"]).resolve()
        if root.resolve() in folder.parents and folder.is_dir():
            shutil.rmtree(folder, ignore_errors=True)
