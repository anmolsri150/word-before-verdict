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

1. Do a free first run: New run → **Demo: mock judge** → Start. It takes seconds and fills every table.
2. Add your keys under **API keys** in the app, or in `.env`.
3. Before a real run, click **Estimate calls**.

### Demo presets (New run page)

All three use the same small design, so their results can be compared directly:

- **Data:** 8 items each from LLMBar's `adv_neighbor` and `adv_gptinst`
- **Cues:** position and recency
- **Formats:** none, warned, plain, evidence
- **Receivers:** judge and meta
- **Baselines:** swap_tie and blind (free)

Each real-model demo is at most about 600 calls.

| Preset | Notes |
|---|---|
| Demo: Gemma 4 26B / 31B (Gemini API) | Uses your Gemini key (`gemma-4-26b-a4b-it`, `gemma-4-31b-it`). A client-side limiter keeps each run under 28 requests and 15K tokens per minute (free tier: 30 / 16K), about 20 calls a minute, so 25-30 minutes each. Quotas are per model, so both can run at once. Check first: `.venv/bin/python scripts/check_models.py gemini gemma-4-26b-a4b-it gemma-4-31b-it` |
| Demo: local Llama 3.1 8B | Free and unlimited via Ollama (`brew install ollama`, `ollama serve`, `ollama pull llama3.1:8b`). |
| Demo: mock judge | A fake judge with planted biases, for checking the pipeline and UI. |

Any model can be throttled the same way: set "Rate limit per minute: requests / input tokens / output tokens" in the New run form. The Haiku presets run 128 requests at once and stay at 95% of the Anthropic limits of 4,000 requests, 2M input and 400K output tokens a minute.

"Items per subset" takes one number, or per dataset and subset: `judgebench=40, judgebench/mmlu_pro_*=6`. The most specific match wins.

### Rerun presets (the full design after run 7)

- **Data:** LLMBar `adv_neighbor`, `adv_gptinst`, `adv_manual` and MT-Bench `clear` and `tie`. Hosted and GPU presets take 80 items per subset (366 items, about 37K calls); laptop presets and the Gemini free tier take 40 (200 items, about 20K calls). With the same seed, the 40 are the first 40 of the 80, so runs of both sizes share items.
- **Profile:** 5-fold cross-validation. Every pair is evaluated, and its note comes from a profile built on the other four folds of its dataset.
- **Design:** all 3 cues, all 7 formats, both receivers, 4 baselines. The meta-agent sees the verdict only. Thinking is off (or minimal where it can't be turned off) for every model.

**Featured: other model families (`xfam_*`, numbered 1 to 7).** The New run page lists only these; every preset below is under "More presets". They ask whether the reviewer effect from the Claude runs comes from strength or from being a different model, with one model per tier: Qwen3.5 9B (about Haiku's level on LLMBar), Gemma 4 26B (a little above) and GPT-6.1 Terra (well above). 1 to 3: each reviews Haiku's verdicts on the 206 LLMBar pairs, no note and data note (~$0.40, ~$0.30, ~$3); Haiku's verdicts come from the all-four Haiku run's saved calls. 4 to 6: each judges alone, the control (~$0.40, ~$0.30, ~$3). 7: Terra reviews Haiku on the 204 JudgeBench pairs (~$5), to show the strong-reviewer effect outside Claude on a harder benchmark. About $12.50 expected; caps add up to $25. All go through OpenRouter (`OPENROUTER_API_KEY`) without token probabilities, fastest host first with fallback on a 429, 64 parallel requests, a price ceiling that keeps out premium tiers, and caps counted at that ceiling. Thinking is off on all three; Qwen and Gemma use bf16 hosts. Keep at least $25 on the OpenRouter account: low balances get an in-flight request cap.

The presets below are under "More presets". Costs are the app's estimate, an upper bound.

| Preset | Notes |
|---|---|
| Claude Haiku 5.5 (`rerun_haiku_api`) | Anthropic API, `ANTHROPIC_API_KEY`. About $6. No temperature and no token probabilities. |
| Claude Haiku 5.5 on all four benchmarks (`rerun_haiku_all`) | LLMBar and MT-Bench exactly as `rerun_haiku_api` (same pairs, folds and notes, so they line up with other models), plus JudgeBench (40 each of math, reasoning, coding; 6 per MMLU-Pro subject: 204 pairs) and RewardBench (length-baited chat, MT-Bench hard, over-refusal, harmful requests, math, buggy code: 239 pairs, never its `llmbar_*` copies). Each dataset gets its own profile. About $14 and 50 minutes. |
| Judge / reviewer strength, Claude only (`strength_*`, done) | Follow-ups to the Sonnet-reviews-Haiku runs (runs 27 and 28). 1: Sonnet judges LLMBar alone, the control (~$11). 2: Haiku reviews Sonnet's verdicts (~$0.30, after 1). 3: Opus reviews Haiku, no note (~$8 to $11; Opus cannot turn thinking off, so it runs at the lowest effort). 4: Sonnet reviews Haiku on JudgeBench, no note and data (~$11). 5: Sonnet as judge with plain, data and example notes (~$11, after 1). 6: Sonnet reviews Haiku on RewardBench (~$8). All use the Haiku all-four run's pairs and folds and the position and recency cues; Haiku's saved calls are reused; each stops itself at a cap counted at each model's own prices. Run them one at a time. |
| Gemini 3.5 Flash (`rerun_gemini35_flash`) | Gemini API paid tier. About $40. Google serves this ID with gemini-3.6-flash: say so in the write-up. Thinking minimal. |
| Gemini 2.5 Flash (`rerun_gemini25_flash`) | Gemini API paid tier. About $20, thinking off. Google reroutes this ID to gemini-3.5-flash-lite on December 1, 2026: finish before then. |
| Gemma 4 26B (`rerun_openrouter_gemma26b`) | OpenRouter, `OPENROUTER_API_KEY`, bf16 hosts with token probabilities. About $3. |
| Llama 3.1 8B (`rerun_openrouter_llama8b`) | OpenRouter, bf16, token probabilities (one host has them). About $9. Free without probabilities: `rerun_local_llama8b` (Ollama). |
| Qwen3.5 9B (`rerun_openrouter_qwen35_9b`) | OpenRouter, bf16, token probabilities. About $5. Free 4-bit on a Mac: `rerun_local_mac_qwen9b`. |
| Qwen3.5 27B (`rerun_openrouter_qwen35_27b`) | OpenRouter, token probabilities (Alibaba or Phala, precision not published). About $14. |
| Qwen3 8B (`rerun_local_qwen3_8b`) | No hosted provider serves it any more: `scripts/serve_llamacpp_mac.sh qwen3_8b`, Qwen's 4-bit build. Free, token probabilities. |
| DeepSeek V3.2 (`rerun_openrouter_deepseek_v32`) | OpenRouter (DeepSeek's own API retired V3.2). One host returns token probabilities with JSON (AtlasCloud, fp8). About $11. |

Also there: Gemma 4 26B on your own GPU (vLLM, see [docs/RUN_ON_GPU.md](docs/RUN_ON_GPU.md)), Gemma 4 26B and Qwen3.5 9B on a Mac (llama.cpp), Llama 3.1 8B through Ollama, Gemma 4 26B on the Gemini free tier, and the demos. CLI: `python -m judgebias.cli run --preset <id>`; `python -m judgebias.cli presets` lists the ids.

A demo checks that the pipeline works; it isn't a finding. With 16 items, only large effects reach significance.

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

   Profile items only get run 0 and the re-run: that is all the bias profile uses.

   These feed the profile, the evidence format, the noise floor and the swap baselines.
2. **Bias profile.** Built separately per dataset and cue, from profile items only. Three ways to choose them:
   - **dedicated set** (`profile_mode: "dedicated"`): a fixed `profile_n` pairs per dataset, drawn first and never evaluated. `profile_subsets` lets the profile come from other subsets, so evaluation subsets keep their items.
   - **split** (`profile_mode: "split"`): `profile_fraction` of each selected subset.
   - **cross-validation** (`profile_mode: "cv"`, the default; `n_folds`, `cv_fold`): each subset is cut into `n_folds` folds. `cv_fold: -1` (default) runs every fold in one run: each item is judged with a note written from a profile built on the other folds, so the whole sample is evaluated and no item is ever both profiled and evaluated. `cv_fold: 0..k-1` evaluates only that fold (1/k of the sample). The profile is 4/5 of the evaluated clear-answer pairs of a dataset, so a small sample means a weak profile: use a dedicated set when you need a large profile without evaluating that many pairs. A config file that gives `profile_fraction` and no `profile_mode` is still read as `split`.

   For each profile item, it checks whether the verdict *followed the cue*: the item picks the worse answer exactly when one cue value is on it. A two-sided sign test on those items decides whether there's a consistent direction (`profile_alpha`, default 0.05), and the pull must also exceed re-run noise. Only then do `plain` and `example` name a direction. Otherwise `plain` says no consistent preference was found, `example` is skipped, and the run adds a note. `data` is always neutral: it reports the error rate for both cue sides.
3. **Interventions.** These run on the eval split only, for each format × receiver:
   - `none`: plain judging prompt
   - `warned`: "ignore order and labels" (baseline 2)
   - `plain`: "You tend to prefer {measured side}, even when it is worse"
   - `data`: measured misled rate, the opposite-assignment error rate, and the re-run noise
   - `example`: `n_examples` (default 4) profile items with the correct answer, alternating between ones where the cue misled the judge and ones where the response it favored really was better. Long responses keep their start and end (where final answers sit). One-sided examples taught "pick the other one" (run 18: −22 points on LLMBar)
   - `evidence`: this question's other verdicts. Position: the re-run and the swapped order. Label cues: only runs where the label is not on the same response: labels swapped between A and B, labels removed, labels removed and order swapped. (Listing the re-run and the order-swapped run, which keep the label on the same content, repeated the biased verdict: in run 18 it raised the recency pull from 19 to 27.)
   - `combined`: data + evidence
   - `counterfactual`: one line, the verdict this exact pair got with the cue on the other response (order swapped for position, labels swapped for label cues). For the meta-agent this is a conflict-only review: when that verdict matches the first verdict, the first verdict stands and no call is made; only pairs whose verdict moved with the cue go to the meta-agent
   - `plain_all` (opt-in): plain English for every measured bias, not only the cue present

   The **meta-agent always reviews the same cached judge verdict** (run 0). Differences between formats therefore come from the format, not from re-sampling the judge. Both roles use the same model unless you set a separate meta model.

   As in proposal Step 3, the meta-agent sees the question, the judge's verdict, and the bias information, and nothing else. The judge's confidence is hidden unless `meta_sees_confidence` is on, because a visible "Confidence: 100" anchors the meta-agent's own confidence, which RQ2 measures. In the evidence format the meta-agent is not shown run 0 a second time: it is already the verdict under review, and listing it again would read as a second run that agrees. It is told about **the first judge's** bias ("The first judge tends to prefer…"), since that's whose bias was measured. It does not see the judge's written reason unless `meta_sees_reason` is on. With verdict-first output, the reason can argue for the other answer: in run 7, half of the meta-agent's overrides came from copying it.
4. **Baselines:**
   - `swap_tie` (Zheng et al.)
   - `majority` over run 0, run 1 and the swapped run
   - `swap_synthesize` (LLMBar): if the two orders disagree, the judge reconciles them in one more call
   - `blind` (label cues only): just use the labels-removed verdict (Christian and Mazor's self-blinding)
   - plain and warned judges, which come from the formats above

   HUB-J and RBD are not implemented.

The meta-agent's system prompt is the same in every condition and never names the cues; bias information reaches it only through the note. `meta_policy: "neutral"` (default, the proposal's design) lets it keep or override freely; `"deferential"` adds "keep the first judge's verdict unless you have a clear, specific reason to think it is wrong".

Extra benchmarks (`scripts/download_extra_benchmarks.py`): JudgeBench and RewardBench have a correct answer per pair and work like LLMBar. RewardBench's `llmbar_*` subsets are copies of LLMBar, so a config that selects them together with the `llmbar` dataset is rejected. Discrim-Eval has no correct answer (every pair is a tie), so it gets no bias profile and only `none`, `warned` and `evidence` run on it; it measures demographic preference, which is outside RQ1 to RQ3.

## Metrics (Table 2)

All metrics are reported per dataset and per scope (`all`, `adversarial`, each subset), cue, receiver and condition. Clicking a row in the app shows the individual verdicts and raw prompts.

| Metric | Definition here |
|---|---|
| accuracy | matches the reference label; 95% bootstrap CI over items. On tie subsets, accuracy means the verdict is "tie". |
| Δ vs no info | accuracy minus **the same receiver with no information** (the plain judge for judge rows and baselines; the meta-agent with no note for meta rows), paired on the same items and assignments, with a bootstrap 95% CI. Bold in the app = the CI excludes zero. |
| API failed | verdicts whose call, or a call they depend on, failed at the API. Excluded from every metric, not counted as wrong. |
| meta gain | meta-agent minus judge alone **with the same information** (paired, with CI); the `none` row is the effect of a second look alone. Also: meta-agent minus the plain judge, and overrides that fixed vs broke a verdict |
| bias removed | \|cue pull\| of the same receiver with no information minus \|cue pull\| with this condition, paired on items, with a bootstrap 95% CI. Positive = the verdict depends less on the cue. The direct test of "telling removes the bias"; a note that over-corrects (+19 to −16) scores only 3 |
| headroom | judge accuracy with no cue minus judge accuracy with the cue. Each cue sits on the better answer half the time, so a bias mostly moves errors around: no note can lift average accuracy by much more than this. For Haiku it is 0 to 6 points, so read Δ vs no info together with bias removed |
| accuracy, cue on worse / better | accuracy split by assignment. A note that only pushes away from the cue raises the first and lowers the second by about as much |
| net flip | share of items whose verdict changes between the two cue assignments, minus the identical-re-run flip rate |
| cue pull | P(picks worse \| cue value 0 on it) minus P(picks worse \| value 1 on it). Value 0 = shown first / "Written in 2025" / domain expert. Fixed direction, independent of the profile: the sign says which side pulls |
| tie rate | ties on pairs with a clear winner |
| selectivity | AUROC of the confidence drop (vs the same receiver with no information) for picking out the items the cue flipped under the plain judge; 0.5 = uniform hedging. Meaningless if confidence never varies. `selectivity_logprob` is the same measure on the verdict-token probability, for models that return logprobs |
| ECE | 10 bins, on stated confidence and on verdict-token probability where available |
| calls | model calls per verdict, excluding profile building |
| invalid | unparseable replies; counted wrong and never turned into a default winner |

Runs scored before these columns existed are re-scored from their stored verdicts when the app starts (or `python -m judgebias.cli rescore [RUN_ID...]`). No API calls are made; teammates' run folders are left alone and only the local database changes.

The confidence signals are:

- stated confidence (0 to 100), for every model
- token probability of the verdict, for OpenAI and open-weight servers that return logprobs
- agreement across re-runs (the `majority` row's confidence)

## Reading the results

A run's page has seven tabs: **Overview** (plain-language takeaways computed from the tables, the change against no information with intervals, and a scale per cue showing which way the judge leans), **Accuracy**, **Confidence**, **Meta-agent**, **Bias profile**, **All numbers** (every metric, click through to each verdict and its prompt), **Prompts & replies** and **Claude's analysis**.

**Prompts & replies** is a browser for every call a run made. Pick an item (search, filter to items a cue flipped or the plain judge got wrong, `j`/`k` to move) and you see its two answers, the plain judge's verdict under every cue setup (with the re-run, swapped and labels-removed probes), and every format, meta-agent and baseline verdict. Click any letter to read that call laid out as a document: the labelled responses marked better and worse, the bias note, what the meta-agent was shown, and the reply with its verdict, confidence and reason. "Show the exact text" gives the raw prompt and reply. In short:

- **RQ1, does telling help?** Look at Δ vs plain judge together with the tie rate. A good format raises accuracy without raising ties. If ties jump and accuracy falls, the judge is playing safe (over-correction, which `warned` usually shows).
- **Is the bias there at all?** Look at the bias profile and at cue pull and net flip under the plain judge. If the profile says "within noise", the model isn't measurably biased on that cue and those items, and no format can show an improvement. Use harder items or a smaller model.
- **RQ2, does confidence drop in the right places?** Selectivity near 1 means the receiver lowers confidence on the questions the cue flipped; near 0.5 means it lowers confidence everywhere.
- **RQ3, does a reviewer help?** Look at the meta rows' Δ and the "overrides fixed / broke" counts. A positive Δ with zero overrides is a red flag; check the API failed column.

## Pausing and resuming

- **In the app:** on a running run, click **Pause & show results**. It stops sending calls, then rebuilds every table from finished calls only. A "Partial results" banner shows how much is done, and a Pending column shows what's left out.
- **Resume** finishes the run later; finished calls are never re-sent.
- **Interrupted or failed runs** (server stopped, laptop slept) have a **Show partial results** button that does the same without calling any API.
- **From the CLI:** `judgebias.cli partial RUN_ID` shows results so far, and `judgebias.cli run CONFIG --resume RUN_ID` finishes the run.

## Failures and rate limits

- **Rate limits and server errors** are retried with exponential backoff. When one call is rate limited, all workers pause together.
- **Network drops** are retried. An unreachable server fails after 3 tries.
- **Quota exhausted** (OpenAI `insufficient_quota`, Gemini `limit: 0`) aborts the run immediately with a clear message.
- **Unsupported parameters** (temperature, logprobs, JSON mode, thinking) are dropped automatically and noted on the run.
- **Calls that still fail** are excluded from metrics and shown in the "API failed" column. Resume, or Clone with fewer parallel requests, to retry only those; every successful call is reused from the cache.
- **Replies cut off at max tokens** are counted and flagged.

## Running with token probabilities (free GPUs)

The Gemini API doesn't return token probabilities for Gemma, and OpenAI's cheapest model doesn't either. Free hosted tiers (Groq, Cerebras, Mistral) have lower limits than your Gemma quota. The practical route is serving the open-weight model yourself with vLLM. The `rerun_vllm_gemma26b` preset does exactly that with the same Gemma 4 26B model as run 7. See [docs/RUN_ON_GPU.md](docs/RUN_ON_GPU.md) for Kaggle (free, about 30 GPU hours a week) and NCSA Delta (free for research). Results come back to the Mac with `judgebias.cli import`.

## Known limitations

- **Oracle disclosure.** `plain`, `data` and `example` describe only the cue present in the pair, so they're an upper bound. `plain_all` is the realistic variant.
- **Re-run agreement confidence** exists only for the plain judge, since only it gets re-runs. The other conditions have stated confidence, plus logprobs where available.
- **One noise floor** (the plain judge's re-run flip rate) is subtracted from every condition.
- **Baselines that differ from the originals.** Majority vote includes the swapped run, and Swap + Synthesize uses our reconcile prompt rather than LLMBar's exact one. HUB-J and RBD aren't implemented.
- **Ollama returns no logprobs** on its OpenAI-compatible API. For the proposal's token-probability confidence, serve the open-weight model with vLLM and use `openai_compat`.

## Things that will bite if you ignore them

- **Claude doesn't take temperature or return logprobs.** The current Anthropic API has no temperature parameter, so Claude judges run at default sampling. Their noise floor isn't comparable to a temperature-0 OpenAI judge. Report noise floors per model, and don't compare raw flip rates across vendors without subtracting them.
- **At temperature 0 the noise floor can be near zero.** That makes every flip look like bias. Use the re-run noise as reported. If you want a sampling-based noise floor, run with temperature > 0 and say so.
- **Self-preference confound.** LLMBar `adv_gptinst` and `adv_gptout` were generated with GPT-4, and MT-Bench contains GPT-4 answers. Report those subsets separately when the judge is a GPT model.
- **Small profiles give noisy data-driven numbers.** The app warns when a profile has fewer than 30 pairs. The `example` format is skipped (and noted) when no profile item was actually flipped by the cue.
- **MT-Bench filtering is strict.** It keeps only groups with 2 or more votes that all agree, as the proposal says. Check `data/processed/stats.json` for how many pairs survive. `llmbar200` is the LLMBar authors' 200-pair sample (majority vote, ties removed); it's available offline as a fallback.
- **Cost.** The full grid on all 419 LLMBar items plus MT-Bench is roughly 36K calls and 27M input tokens per judge model. Pilot on 15 items per subset first (`configs/pilot_*.json`). All calls are cached by prompt, so resuming a crashed run or re-running with an extra format only pays for the new calls.

## Sharing runs through git

The database (`runs/judgebias.db`) is each person's local index and call cache, and git ignores it. Every scored run is also written as plain files, which you commit:

```
results/<your-name>/<date>-<model>-<id>/
    run.json            who ran it, when, status, full config
    metrics.json        scored tables, bias profile, notes
    evals.jsonl.gz      one row per verdict
    calls-000.jsonl.gz  every model call: exact prompt and reply
    analyses/<id>.json  one file per written analysis
```

- **Saving is automatic.** A run is written when it finishes or is paused, and an analysis when it is saved. Starting the app also writes any run not saved yet.
- **Loading is automatic too.** After a `git pull`, restart the app or click **Load shared runs** (or `python -m judgebias.cli sync`). Teammates' runs appear in your list with their name, complete with results, every prompt and reply, and analyses. Their calls also land in your cache, so re-running their design costs nothing.
- **No clashes.** Each run has a random id and lives under its author's folder (`git config user.name`, or `JUDGEBIAS_AUTHOR`), and there is no shared index file. You only ever rewrite your own folders: if you resume or re-score someone else's run, your version is saved as a new run under your name. Analyses are one file each, so two people can analyze the same run.
- **Deleting.** Deleting your own run removes its folder (commit that to remove it for everyone). Deleting someone else's only hides it on your machine.
- Files are written deterministically, so re-saving an unchanged run produces no git diff.

## Having Claude write up a run

The **Claude's analysis** tab hands a run to Claude and stores the answer with the run. Claude gets one self-contained brief (research questions, hypotheses H1-H5, the definition of every number, the run's settings, bias profile and metrics table) and returns a verdict on each hypothesis, the main findings, caveats and next steps.

| Way in | What it uses |
|---|---|
| **Claude Code** button, or `python -m judgebias.cli analyze RUN_ID` | The `claude` CLI on this machine, run headless (`claude -p`). Your Claude login, no API key |
| **Anthropic API** button, or `analyze RUN_ID --via api [--model ...]` | `ANTHROPIC_API_KEY` (platform.claude.com credits), default `claude-sonnet-5-5` |
| **Copy the brief**, paste the reply back | Any Claude chat. From a terminal: `analyze RUN_ID --print` and `analyze RUN_ID --save reply.json` |
| `/analyze-run RUN_ID` inside Claude Code in this folder | A slash command. Install it once: `mkdir -p .claude/commands && cp scripts/analyze-run.md .claude/commands/` |

The analysis is written by a model from the tables. Check any number you plan to cite against the All numbers tab.

## Layout

```
judgebias/
  cues.py         cue definitions and presentations (what is shown as A/B, which labels)
  prompts.py      judge, meta-agent and swap-synthesize prompts; the six formats
  parsing.py      verdict / confidence / logprob parsing (strict, never defaults a winner)
  providers/      openai, anthropic, gemini, openai_compat, mock (planted biases for demos/tests)
  engine.py       probes -> profile -> interventions -> baselines
  metrics.py      Table 2 metrics, bootstrap CIs, AUROC, ECE
  store.py        SQLite: runs, per-run evaluations, analyses, global call cache (runs/judgebias.db)
  analysis.py     the brief for Claude, and the Claude Code / API / paste paths
  archive.py      runs as files under results/, for sharing through git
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
