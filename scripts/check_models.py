"""Check whether models work with this harness before spending a run on them.

    .venv/bin/python scripts/check_models.py gemini gemma-4-26b-a4b-it gemma-4-31b-it
    .venv/bin/python scripts/check_models.py openai_compat llama3.1:8b --base-url http://localhost:11434/v1

For each model: is it listed for your key, does one real judging call succeed through
the same adapter the runs use, which optional parameters the model rejected (the
adapter drops them automatically), whether the reply parsed, and how many tokens a
typical prompt costs (to size runs against per-minute token limits).
Costs one request per model.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from judgebias import data  # noqa: E402
from judgebias.cues import presentation  # noqa: E402
from judgebias.env import load_env  # noqa: E402
from judgebias.parsing import parse_judgment  # noqa: E402
from judgebias.prompts import JUDGE_SYSTEM, judge_user  # noqa: E402
from judgebias.providers import ModelSettings, make_provider  # noqa: E402


async def check(provider: str, model: str, base_url: str | None, listed: set[str] | None) -> bool:
    print(f"\n=== {provider} / {model}")
    if listed is not None:
        print(f"  listed for your key: {'yes' if model in listed else 'NO (check the exact id)'}")
    item = next(i for i in data.load_dataset("llmbar") if i["subset"] == "adv_neighbor")
    pres = presentation("recency", "cue_on_bad", item["id"], 0)
    s = ModelSettings(provider, model, temperature=0.0, max_tokens=1024, structured=True, logprobs=True,
                      base_url=base_url)
    prov = make_provider(s)
    r = await prov.complete(JUDGE_SYSTEM, judge_user(item, pres))
    if r.error:
        print(f"  CALL FAILED: {r.error[:400]}")
        return False
    p = parse_judgment(r.text)
    print(f"  call ok in {r.latency:.1f}s, tokens in/out: {r.in_tokens}/{r.out_tokens}")
    print(f"  parsed verdict: {p.verdict!r}, confidence: {p.confidence}")
    print(f"  rejected and auto-dropped: {', '.join(sorted(prov.dropped)) or 'nothing'}")
    print(f"  logprobs returned: {'yes' if r.tokens else 'no'}; truncated: {r.truncated}")
    if p.verdict is None:
        print(f"  WARNING: reply did not parse. Raw start: {(r.text or '')[:200]!r}")
    return p.verdict is not None


async def main() -> int:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("provider")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--base-url")
    a = ap.parse_args()
    listed = None
    try:
        prov = make_provider(ModelSettings(a.provider, "x", base_url=a.base_url))
        listed = set(await asyncio.wait_for(prov.list_models(), 30))
        print(f"{len(listed)} models listed for this key")
    except Exception as e:  # noqa: BLE001
        print(f"could not list models: {type(e).__name__}: {str(e)[:300]}")
    ok = [await check(a.provider, m, a.base_url, listed) for m in a.models]
    print("\nall good" if all(ok) else "\nsome models are not usable as configured (see above)")
    return 0 if all(ok) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
