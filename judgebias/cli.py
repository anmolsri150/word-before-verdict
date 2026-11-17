"""Command line entry points.

  python -m judgebias.cli run configs/smoke_mock.json          # run an experiment
  python -m judgebias.cli estimate configs/full_llmbar.json    # calls/tokens before spending
  python -m judgebias.cli list                                 # past runs
  python -m judgebias.cli report 3 [--csv out.csv]             # print / export a run
  python -m judgebias.cli partial 3                            # results so far for a stopped run (no API calls)
  python -m judgebias.cli run CONFIG --resume 3                # finish a stopped run (finished calls are reused)
  python -m judgebias.cli run --preset rerun_vllm_gemma26b      # run a built-in preset
  python -m judgebias.cli presets                              # list presets
  python -m judgebias.cli import path/to/other.db              # merge runs + cached calls from another machine
  python -m judgebias.cli combine [--dry-run]                  # one run per model: merge its single-dataset runs
  python -m judgebias.cli models anthropic                     # list model ids for a provider
  python -m judgebias.cli serve [--port 8000]                  # web app
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import sys
from pathlib import Path

from .config import RunConfig
from .env import load_env
from .store import Store

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "runs" / "judgebias.db"

COLS = ["dataset", "scope", "cue", "receiver", "condition", "n", "api_failed", "accuracy", "acc_lo", "acc_hi",
        "tie_rate", "invalid", "delta_vs_none", "delta_lo", "delta_hi", "flip_rate", "net_flip", "cue_pull",
        "confidence", "ece", "logprob_conf", "logprob_ece", "selectivity", "conf_drop",
        "selectivity_logprob", "conf_drop_logprob", "calls", "override_rate", "meta_gain",
        "meta_gain_lo", "meta_gain_hi", "meta_gain_vs_plain_judge"]


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def print_table(metrics: dict, scope: str = "all") -> None:
    rows = [r for r in metrics["table"] if r["scope"] == scope] or metrics["table"]
    cols = ["dataset", "scope", "cue", "receiver", "condition", "n", "api_failed", "accuracy", "delta_vs_none",
            "meta_gain", "tie_rate", "net_flip",
            "cue_pull", "selectivity", "ece", "calls"]
    widths = [max(len(c), *(len(_fmt(r.get(c))) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(_fmt(r.get(c)).ljust(w) for c, w in zip(cols, widths)))


def export_csv(metrics: dict, path: str) -> None:
    keys = sorted({k for r in metrics["table"] for k in r}, key=lambda k: (k not in COLS, COLS.index(k) if k in COLS else 0, k))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(metrics["table"])


def main(argv=None) -> int:
    load_env()
    ap = argparse.ArgumentParser(prog="judgebias", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("config", nargs="?")
    r.add_argument("--preset", help="name of a built-in preset (see: presets)")
    r.add_argument("--base-url", help="override the judge base_url (openai_compat), e.g. a tunnel URL")
    r.add_argument("--resume", type=int, help="re-run into an existing run id (cached calls are reused)")
    e = sub.add_parser("estimate")
    e.add_argument("config")
    sub.add_parser("list")
    rp = sub.add_parser("report")
    rp.add_argument("run_id", type=int)
    rp.add_argument("--scope", default="all")
    rp.add_argument("--csv")
    rp.add_argument("--json")
    sub.add_parser("presets")
    im = sub.add_parser("import")
    im.add_argument("path")
    co = sub.add_parser("combine", help="one run per model: merge its single-dataset runs (no API calls)")
    co.add_argument("--dry-run", action="store_true", help="only show what would be combined")
    pa = sub.add_parser("partial")
    pa.add_argument("run_id", type=int)
    an = sub.add_parser("analyze", help="have Claude write up a run's results; shows in the web app")
    an.add_argument("run_id", type=int)
    an.add_argument("--via", choices=["claude-code", "api"], default="claude-code",
                    help="claude-code: the `claude` CLI on this machine (default). api: ANTHROPIC_API_KEY")
    an.add_argument("--model", help="model for the analysis (default: Claude Code's own, or claude-sonnet-5-5)")
    an.add_argument("--print", dest="print_brief", action="store_true",
                    help="only print the brief, to pipe or paste into any Claude")
    an.add_argument("--save", metavar="FILE", help="store a reply you already have ('-' reads stdin)")
    sub.add_parser("sync", help="after a git pull: load teammates' runs from results/, and write yours there")
    rs = sub.add_parser("rescore", help="recompute metrics from stored verdicts (no API calls)")
    rs.add_argument("run_ids", nargs="*", type=int, help="runs to re-score (default: every run scored by an older version)")
    m = sub.add_parser("models")
    m.add_argument("provider")
    m.add_argument("--base-url")
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("judgebias.web.app:app", host=a.host, port=a.port, log_level="warning")
        return 0
    if a.cmd == "models":
        from .providers import ModelSettings, make_provider
        prov = make_provider(ModelSettings(a.provider, "x", base_url=a.base_url))
        for mid in asyncio.run(prov.list_models()):
            print(mid)
        return 0
    if a.cmd == "presets":
        from .config import preset_list
        for p in preset_list():
            print(f"{p['id']:32} {p['label']}{'' if p['featured'] else '  (more)'}")
        return 0
    if a.cmd == "estimate":
        from .engine import estimate
        print(json.dumps(estimate(RunConfig.load(a.config)), indent=2))
        return 0

    store = Store(DB)
    results = DB.parent.parent / "results"
    if os.environ.get("JUDGEBIAS_NO_SYNC") != "1":
        store.archive_dir = results      # runs and analyses made from the CLI are mirrored to files too
    if a.cmd == "sync":
        from . import archive
        out = archive.sync(store, results)
        print(f"results/: loaded {out['runs']} new runs, refreshed {out['updated']}, {out['analyses']} new analyses; "
              f"wrote {out['exported']} local runs. Commit results/ to share them.")
        return 0
    if a.cmd == "rescore":
        from . import archive
        done = archive.rescore_all(store, results, a.run_ids or None)
        print(f"re-scored {len(done)} runs{': ' + ', '.join(map(str, done)) if done else ''}. Your own runs were "
              "rewritten in results/; teammates' runs changed only in the local database.")
        return 0
    if a.cmd == "import":
        n_runs, n_calls = store.import_db(a.path)
        print(f"imported {n_runs} runs and {n_calls} new cached calls from {a.path}")
        return 0
    if a.cmd == "combine":
        from . import combine
        for g in combine.combine(store, dry_run=a.dry_run):
            rid = f"#{g['run_id']}" if g["run_id"] else "(new)"
            print(f"{g['action']:<9} {rid:<6} {g['name']}")
            print(f"          from {', '.join(f'{ds} #{i}' for ds, i in g['sources'])}"
                  + (f"; no finished run with this setup yet: {', '.join(g['missing'])}" if g["missing"] else ""))
        return 0
    if a.cmd == "analyze":
        from . import analysis
        run = store.get_run(a.run_id)
        if not run:
            print("run not found", file=sys.stderr)
            return 1
        try:
            if a.print_brief:
                print(analysis.build_brief(run))
                return 0
            if a.save:
                text = sys.stdin.read() if a.save == "-" else Path(a.save).read_text()
                rec = analysis.save_reply(store, a.run_id, "pasted", a.model, text)
            else:
                print(f"asking Claude ({a.via}) to analyze run #{a.run_id}; this can take a few minutes...",
                      file=sys.stderr)
                rec = analysis.analyze(store, a.run_id, a.via.replace("-", "_"), a.model)
        except Exception as e:  # noqa: BLE001
            print(f"analysis failed: {e}", file=sys.stderr)
            return 1
        d = rec.get("data")
        if d:
            print(d.get("headline", ""))
            for h in d.get("hypotheses", []):
                print(f"  {h.get('id')}: {h.get('verdict')}  {h.get('evidence', '')}")
        else:
            print("(saved as plain text: the reply was not the requested JSON)")
        print(f"saved. Open run #{a.run_id} in the web app, Analysis tab.")
        return 0
    if a.cmd == "list":
        for run in store.list_runs():
            p = run.get("progress") or {}
            print(f"#{run['id']:<4} {run['status']:<10} {p.get('done', 0)}/{p.get('total', 0):<8} {run['name']}")
        return 0
    if a.cmd == "partial":
        from .engine import Runner
        run = store.get_run(a.run_id)
        if not run:
            print("run not found", file=sys.stderr)
            return 1
        cfg = RunConfig.from_dict(run["config"])
        metrics = asyncio.run(Runner(store, a.run_id, cfg, snapshot=True,
                                     final_status=run["status"] if run["status"] != "running" else "paused").run())
        print(f"coverage: {metrics.get('coverage', 1) * 100:.0f}% of planned calls done\n")
        print_table(metrics)
        return 0
    if a.cmd == "report":
        run = store.get_run(a.run_id)
        if not run or not run.get("metrics"):
            print("run not found or not finished", file=sys.stderr)
            return 1
        print_table(run["metrics"], a.scope)
        if a.csv:
            export_csv(run["metrics"], a.csv)
            print(f"wrote {a.csv}")
        if a.json:
            Path(a.json).write_text(json.dumps(run["metrics"], indent=2))
            print(f"wrote {a.json}")
        return 0
    if a.cmd == "run":
        from .engine import Runner
        if a.preset:
            from .config import preset_config
            cfg = RunConfig.from_dict(preset_config(a.preset))
        elif a.config:
            cfg = RunConfig.load(a.config)
        else:
            print("give a config file or --preset NAME", file=sys.stderr)
            return 1
        if a.base_url:
            cfg.judge.base_url = a.base_url
            if cfg.meta:
                cfg.meta.base_url = a.base_url
        run_id = a.resume or store.create_run(cfg.name, cfg.to_dict())
        runner = Runner(store, run_id, cfg)

        async def go():
            task = asyncio.create_task(runner.run())
            while not task.done():
                p = runner.prog
                print(f"\r[{p['phase']:<13}] {p['done']}/{p['total']}  new={p['new_calls']} "
                      f"cached={p['cached']} errors={p['errors']}   ", end="", flush=True)
                await asyncio.sleep(0.5)
            print()
            return task.result()

        metrics = asyncio.run(go())
        print(f"run #{run_id} done\n")
        print_table(metrics)
        for n in metrics.get("notes", []):
            print("note:", n)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
