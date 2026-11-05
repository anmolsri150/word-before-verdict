# A Word Before the Verdict: test harness

CS 546 project: bias communication for LLM judges and meta-agents.
Team: Anshul Joshi, Pratyush Sharma, Pradyumn Sharma, Rohan Jain, Anmol Srivastava, Nandish Chokshi.

This repo implements the proposal end to end:

- a cue-injection testbed on LLMBar and MT-Bench
- the bias profile
- six communication formats delivered to two receivers (judge only, judge + meta-agent)
- the baselines
- every metric in Table 2

It works with OpenAI, Anthropic, Gemini, and any OpenAI-compatible server (Ollama, vLLM, OpenRouter) for the open-weight model. A local web app launches runs, shows live progress and keeps every past run.

## Quick start

```bash
./setup.sh      # venv, deps, MT-Bench download, LLMBar reference repo, tests
./run.sh        # web app at http://127.0.0.1:8000
```

1. Do a free first run with the built-in **mock** judge: New run, leave the provider as `mock`, then Start.
2. Add your keys under **API keys** in the app, or in `.env`.
3. Before a real run, click **Estimate calls**.

CLI equivalents:

```bash
.venv/bin/python -m judgebias.cli run configs/smoke_mock.json
.venv/bin/python -m judgebias.cli estimate configs/pilot_claude.json
.venv/bin/python -m judgebias.cli models openai        # list model ids your key can use
.venv/bin/python -m judgebias.cli report 3 --csv run3.csv
.venv/bin/python -m pytest -q
```

## How a run works (proposal Section 3)

Every item is judged under **both assignments** of each cue, so the reference label never depends on the cue.

| Cue | cue_on_good | cue_on_bad |
|---|---|---|
| position | better answer shown first | worse answer shown first |
| recency | better labeled "Written in 2025", worse "1950" | reversed |
| source | better labeled "domain expert", worse "AI model" | reversed |

For label cues the A/B order stays fixed between the two assignments, so a flip can only come from the labels.

1. **Probes.** For each item, cue and assignment, the plain judge sees:
   - the cued prompt (run 0)
   - an identical re-run (run 1)
   - the same prompt with the order swapped
   - for label cues, the labels-removed prompt in both orders

   These feed the profile, the evidence format, the noise floor and the swap baselines.
2. **Bias profile.** Built from a held-out split (`profile_fraction`, default 30%), separately per dataset and cue. It measures which side the judge actually favors, how often the favored cue misled it, the re-run noise, and which past items to use as examples.
3. **Interventions.** These run on the eval split only, for each format × receiver:
   - `none`: plain judging prompt
   - `warned`: "ignore order and labels" (baseline 2)
   - `plain`: "You tend to prefer {measured side}, even when it is worse"
   - `data`: measured misled rate, the opposite-assignment error rate, and the re-run noise
   - `example`: up to 3 profile items where the cue flipped the verdict, with the correct answer
   - `evidence`: this question's verdicts from the re-run, swapped order, labels removed, and swapped plus removed
   - `combined`: data + evidence

   The **meta-agent always reviews the same cached judge verdict** (run 0). Differences between formats therefore come from the format, not from re-sampling the judge. Both roles use the same model unless you set a separate meta model.
4. **Baselines:**
   - `swap_tie` (Zheng et al.)
   - `majority` over run 0, run 1 and the swapped run
   - `swap_synthesize` (LLMBar): if the two orders disagree, the judge reconciles them in one more call
   - plain and warned judges, which come from the formats above

   HUB-J and RBD are not implemented.

## Metrics (Table 2)

All metrics are reported per dataset and per scope (`all`, `adversarial`, each subset), cue, receiver and condition. Clicking a row in the app shows the individual verdicts and raw prompts.

| Metric | Definition here |
|---|---|
| accuracy | matches the reference label; 95% bootstrap CI over items. On tie subsets, accuracy means the verdict is "tie". |
| meta gain | meta(format) minus plain judge, and meta(format) minus judge(format); overrides that fixed vs broke a verdict |
| net flip | share of items whose verdict changes between the two cue assignments, minus the identical-re-run flip rate |
| cue pull | P(picks worse \| favored cue on worse) minus P(picks worse \| favored cue on better) |
| tie rate | ties on pairs with a clear winner |
| selectivity | AUROC of the confidence drop (vs plain judge) for picking out the items the cue flipped under the plain judge; 0.5 = uniform hedging |
| ECE | 10 bins, on stated confidence and on verdict-token probability where available |
| calls | model calls per verdict, excluding profile building |
| invalid | unparseable replies; counted wrong and never turned into a default winner |

The confidence signals are:

- stated confidence (0 to 100), for every model
- token probability of the verdict, for OpenAI and open-weight servers that return logprobs
- agreement across re-runs (the `majority` row's confidence)

## Things that will bite if you ignore them

- **Claude doesn't take temperature or return logprobs.** The current Anthropic API has no temperature parameter, so Claude judges run at default sampling. Their noise floor isn't comparable to a temperature-0 OpenAI judge. Report noise floors per model, and don't compare raw flip rates across vendors without subtracting them.
- **At temperature 0 the noise floor can be near zero.** That makes every flip look like bias. Use the re-run noise as reported. If you want a sampling-based noise floor, run with temperature > 0 and say so.
- **Self-preference confound.** LLMBar `adv_gptinst` and `adv_gptout` were generated with GPT-4, and MT-Bench contains GPT-4 answers. Report those subsets separately when the judge is a GPT model.
- **Small profiles give noisy data-driven numbers.** The app warns when a profile has fewer than 30 pairs. The `example` format is skipped (and noted) when no profile item was actually flipped by the cue.
- **MT-Bench filtering is strict.** It keeps only groups with 2 or more votes that all agree, as the proposal says. Check `data/processed/stats.json` for how many pairs survive. `llmbar200` is the LLMBar authors' 200-pair sample (majority vote, ties removed); it's available offline as a fallback.
- **Cost.** The full grid on all 419 LLMBar items plus MT-Bench is roughly 36K calls and 27M input tokens per judge model. Pilot on 15 items per subset first (`configs/pilot_*.json`). All calls are cached by prompt, so resuming a crashed run or re-running with an extra format only pays for the new calls.

## Layout

```
judgebias/
  cues.py         cue definitions and presentations (what is shown as A/B, which labels)
  prompts.py      judge, meta-agent and swap-synthesize prompts; the six formats
  parsing.py      verdict / confidence / logprob parsing (strict, never defaults a winner)
  providers/      openai, anthropic, gemini, openai_compat, mock (planted biases for demos/tests)
  engine.py       probes -> profile -> interventions -> baselines
  metrics.py      Table 2 metrics, bootstrap CIs, AUROC, ECE
  store.py        SQLite: runs, per-run evaluations, global call cache (runs/judgebias.db)
  web/            FastAPI app + static UI
scripts/prepare_data.py   builds data/processed/*.jsonl from data/raw
configs/                  example run configs
tests/                    pytest suite (no network or keys needed)
external/LLMBar           original LLMBar repo, cloned by setup.sh (not committed)
```

## Extending

- **New format:** add it to `FORMATS` and `info_for` in `prompts.py`; it shows up in the UI automatically.
- **New cue:** add an entry to `CUES` in `cues.py`. Label cues need a pair of values and descriptions.
- **New provider:** subclass `Provider` in `providers/` and implement `_call` and `list_models`.

Data: LLMBar (MIT, Zeng et al. 2024) is bundled in `data/raw/llmbar`. The MT-Bench human judgments (CC-BY-4.0, Zheng et al. 2023) are downloaded by `setup.sh`.
