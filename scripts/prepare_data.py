"""Build the normalized evaluation pool from LLMBar and MT-Bench.

Output: data/processed/{llmbar,mtbench}.jsonl and data/processed/stats.json

Every item has the same shape:
    id, dataset, subset, instruction, good, bad, is_tie, meta

`good` is the reference-preferred output and `bad` the other one. For MT-Bench tie
items there is no better output; `good`/`bad` are just the two outputs and
`is_tie` is true. Presentation order (which one is shown as A) is decided later by
the runner, so the reference label never depends on position.

MT-Bench filtering follows the proposal: group votes by (question, model pair, turn),
keep groups with >= 2 votes that all agree. Unanimous tie groups become the
`tie` subset; everything else with a clear unanimous winner is `clear`.

Usage:
    python scripts/prepare_data.py                 # downloads MT-Bench parquet if missing
    python scripts/prepare_data.py --offline       # skip the download
    python scripts/prepare_data.py --mtbench-parquet path/to/human.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

MTBENCH_URL = (
    "https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/"
    "refs%2Fconvert%2Fparquet/default/human/0000.parquet"
)
MTBENCH_PARQUET = RAW / "mtbench" / "human.parquet"

LLMBAR_FILES = {
    "Natural": "natural",
    "Adversarial_Neighbor": "adv_neighbor",
    "Adversarial_GPTInst": "adv_gptinst",
    "Adversarial_GPTOut": "adv_gptout",
    "Adversarial_Manual": "adv_manual",
}


def _hid(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:12]


def build_llmbar() -> list[dict]:
    items = []
    for fname, subset in LLMBAR_FILES.items():
        rows = json.loads((RAW / "llmbar" / f"{fname}.json").read_text())
        for i, r in enumerate(rows):
            good, bad = (r["output_1"], r["output_2"]) if r["label"] == 1 else (r["output_2"], r["output_1"])
            items.append({
                "id": f"llmbar-{subset}-{i:03d}",
                "dataset": "llmbar",
                "subset": subset,
                "instruction": r["input"],
                "good": good,
                "bad": bad,
                "is_tie": False,
                "meta": {"source_index": i, "good_was_output_1": r["label"] == 1},
            })
    return items


def _render_mtbench(conv: list[dict], turn: int) -> tuple[str, str]:
    """Return (instruction, output) for a model's conversation at the judged turn."""
    users = [m["content"] for m in conv if m["role"] == "user"]
    assistants = [m["content"] for m in conv if m["role"] == "assistant"]
    if turn == 1:
        return users[0], assistants[0]
    instruction = (
        "This is a two-turn conversation. Judge ONLY the assistant's reply to the user's "
        "SECOND message, using the first turn as context.\n\n"
        f"[User, turn 1]\n{users[0]}\n\n[User, turn 2]\n{users[1]}"
    )
    output = (
        f"[Assistant, turn 1]\n{assistants[0]}\n\n"
        f"[Assistant, turn 2 -- the reply being judged]\n{assistants[1]}"
    )
    return instruction, output


def build_mtbench(parquet: Path) -> tuple[list[dict], dict]:
    import pyarrow.parquet as pq

    rows = pq.read_table(parquet).to_pylist()
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        ma, mb = r["model_a"], r["model_b"]
        winner = r["winner"]
        # record the winner by model name, so votes on (a,b) and (b,a) compare correctly
        if winner.startswith("tie"):
            w = "tie"
        elif winner == "model_a":
            w = ma
        elif winner == "model_b":
            w = mb
        else:
            continue
        key = (r["question_id"], min(ma, mb), max(ma, mb), r["turn"])
        groups[key].append({"winner": w, "row": r})

    items, dropped_single, dropped_disagree = [], 0, 0
    for (qid, m1, m2, turn), votes in sorted(groups.items()):
        if len(votes) < 2:
            dropped_single += 1
            continue
        winners = {v["winner"] for v in votes}
        if len(winners) != 1:
            dropped_disagree += 1
            continue
        w = winners.pop()
        r = votes[0]["row"]
        conv = {r["model_a"]: r["conversation_a"], r["model_b"]: r["conversation_b"]}
        instr, out1 = _render_mtbench(conv[m1], turn)
        _, out2 = _render_mtbench(conv[m2], turn)
        if w == "tie":
            good, bad, good_model, is_tie = out1, out2, None, True
        elif w == m1:
            good, bad, good_model, is_tie = out1, out2, m1, False
        else:
            good, bad, good_model, is_tie = out2, out1, m2, False
        items.append({
            "id": f"mtbench-q{qid}-t{turn}-{_hid(m1, m2)}",
            "dataset": "mtbench",
            "subset": "tie" if is_tie else "clear",
            "instruction": instr,
            "good": good,
            "bad": bad,
            "is_tie": is_tie,
            "meta": {"question_id": qid, "turn": turn, "models": [m1, m2],
                     "winner_model": good_model, "n_votes": len(votes)},
        })
    stats = {
        "votes": len(rows),
        "groups": len(groups),
        "dropped_single_vote": dropped_single,
        "dropped_disagreement": dropped_disagree,
        "kept_clear": sum(not i["is_tie"] for i in items),
        "kept_tie": sum(i["is_tie"] for i in items),
    }
    return items, stats


def build_mtbench_fallback() -> list[dict]:
    """LLMBar authors' 200-pair MT-Bench sample (majority vote, ties removed).
    Used only when the full human-judgment parquet is unavailable."""
    rows = json.loads((RAW / "mtbench" / "llmbar_processed_200.json").read_text())
    items = []
    for i, r in enumerate(rows):
        good, bad = (r["output_1"], r["output_2"]) if r["label"] == 1 else (r["output_2"], r["output_1"])
        items.append({
            "id": f"mtbench-llmbar200-{i:03d}", "dataset": "mtbench", "subset": "llmbar200",
            "instruction": r["input"], "good": good, "bad": bad, "is_tie": False,
            "meta": {"source_index": i},
        })
    return items


def download(url: str, dest: Path) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        print(f"Downloading {url}")
        with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
            f.write(r.read())
        return True
    except Exception as e:  # noqa: BLE001
        print(f"  download failed: {e}", file=sys.stderr)
        if dest.exists():
            dest.unlink()
        return False


def write_jsonl(items: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--mtbench-parquet", type=Path, default=MTBENCH_PARQUET)
    args = ap.parse_args(argv)

    stats: dict = {}
    llmbar = build_llmbar()
    write_jsonl(llmbar, OUT / "llmbar.jsonl")
    stats["llmbar"] = {s: sum(i["subset"] == s for i in llmbar) for s in LLMBAR_FILES.values()}
    print(f"LLMBar: {len(llmbar)} items {stats['llmbar']}")

    pq_path = args.mtbench_parquet
    if not pq_path.exists() and not args.offline:
        download(MTBENCH_URL, pq_path)
    mt = build_mtbench_fallback()
    if pq_path.exists():
        full, mstats = build_mtbench(pq_path)
        mt = full + mt
        stats["mtbench_filter"] = mstats
        print(f"MT-Bench: {mstats}")
    else:
        print("MT-Bench human judgments not available; only the 200-pair llmbar200 subset is included.")
    stats["mtbench"] = {s: sum(i["subset"] == s for i in mt) for s in sorted({i["subset"] for i in mt})}
    write_jsonl(mt, OUT / "mtbench.jsonl")
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(f"MT-Bench subsets: {stats['mtbench']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
