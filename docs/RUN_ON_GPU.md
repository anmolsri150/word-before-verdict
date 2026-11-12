# Running the judge yourself (token probabilities, no rate limits)

The Gemini API serves Gemma without token probabilities and caps the free tier at
30 requests and 16K tokens a minute. Serving the same open-weight model yourself with
vLLM gives logprobs (needed for RQ2) and no rate limit. The harness talks to it as an
`openai_compat` provider.

**No GPU and a few dollars?** The `rerun_openrouter_gemma26b` preset runs the same model at full precision on
OpenRouter with token probabilities: about $2-3 for the full design, no daily limit, nothing to install. Add
`OPENROUTER_API_KEY` on the API keys page and start the preset. The rest of this page is for running it free.

The workflow is the same everywhere:

1. Start vLLM on the GPU machine (`scripts/serve_vllm.sh`).
2. Run the harness **on the same machine**, against `http://localhost:8000/v1`.
3. Copy `runs/judgebias.db` back to your Mac and merge it:
   `.venv/bin/python -m judgebias.cli import ~/Downloads/judgebias.db`. The run then shows up
   in the web app with all its results.

Check the model works before a long run:

```bash
python scripts/check_models.py openai_compat gemma-4-26b-a4b-it --base-url http://localhost:8000/v1
```

Look for `logprobs returned: yes` and a parsed verdict.

## Option A: Kaggle (free, about 30 GPU hours a week)

New notebook → Settings → Accelerator: **GPU T4 x2**, Internet: **on**. Then, one cell each:

```bash
!git clone https://github.com/anmolsri150/word-before-verdict.git
%cd word-before-verdict
!pip install -q vllm -r requirements.txt
!python scripts/prepare_data.py
```

```bash
# start vLLM in the background (2 GPUs); takes a few minutes to download and load
!nohup bash scripts/serve_vllm.sh cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit 2 > vllm.log 2>&1 &
!sleep 240; tail -5 vllm.log
```

```bash
!python scripts/check_models.py openai_compat gemma-4-26b-a4b-it --base-url http://localhost:8000/v1
!python -m judgebias.cli run --preset rerun_vllm_gemma26b
```

Then download `runs/judgebias.db` from the notebook's file browser.

Notes:
- **Private repo:** if the repo is private, clone with a GitHub token, or upload a zip of the folder as a Kaggle dataset.
- **Session limit:** Kaggle sessions end after 12 hours. If one stops mid-run, start a new session, copy the old `runs/judgebias.db` back into `runs/`, and run `python -m judgebias.cli run --preset rerun_vllm_gemma26b --resume 1`. Finished calls are reused.
- **If the 26B model won't load on the T4s** (older GPUs, and quantized mixture-of-experts kernels vary), the fallback is `google/gemma-4-12B-it-qat-w4a16-ct` on one GPU. That's a different model, so rename the run and say so in results.

## Option B: NCSA Delta (free for research, A100 / A40 / H200)

UIUC students are eligible. Graduate students can request an ACCESS Explore allocation with a faculty or staff co-PI (for example the course instructor). Smaller requests are processed continuously. Start at https://delta.ncsa.illinois.edu/delta-allocations/.

On a GPU node (interactive job):

```bash
git clone https://github.com/anmolsri150/word-before-verdict.git && cd word-before-verdict
python -m venv .venv && . .venv/bin/activate && pip install vllm -r requirements.txt
python scripts/prepare_data.py
nohup bash scripts/serve_vllm.sh cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit 1 > vllm.log 2>&1 &
python -m judgebias.cli run --preset rerun_vllm_gemma26b
```

An A100 can also serve the unquantized model: `bash scripts/serve_vllm.sh google/gemma-4-26B-A4B-it 1`.

## Option C: your Mac (llama.cpp, Apple silicon)

llama.cpp's server returns token logprobs on `/v1/chat/completions` in the OpenAI format and supports
`json_schema` response formats, so the harness talks to it like vLLM. (Ollama does not return logprobs.)

```bash
brew install llama.cpp
bash scripts/serve_llamacpp_mac.sh          # downloads Google's QAT 4-bit build (14.4 GB) on first run
# in a second terminal:
.venv/bin/python scripts/check_models.py openai_compat gemma-4-26b-a4b-it-qat-q4_0 --base-url http://localhost:8080/v1
.venv/bin/python -m judgebias.cli run --preset rerun_local_mac     # or pick the preset in the web app
```

The run is written straight into your local `runs/judgebias.db`, so there's nothing to import.

**24 GB Macs.** macOS lets the GPU use only part of RAM by default (roughly 16 GB on 24 GB), and the
14.4 GB QAT build plus working memory sits right at that edge. If loading fails or the Mac swaps, run
`sudo sysctl iogpu.wired_limit_mb=19456` (lasts until reboot) and close browsers and other heavy apps. If it
still doesn't fit, `serve_llamacpp_mac.sh small` serves an 11.4 GB IQ3 build; change the preset's model name to
`gemma-4-26b-a4b-it-iq3_xxs` so results are labeled as the lower-quality quantization they are.

**Second model family: Qwen3.5 9B.** `serve_llamacpp_mac.sh qwen9b` serves Qwen3.5 9B at 4-bit (5.7 GB), which fits
any 16 GB+ Mac with room to spare; run it with the `rerun_local_mac_qwen9b` preset. Qwen3.5 thinks by default; the
script's `--reasoning-budget 0` turns that off. Check with `check_models.py openai_compat qwen3.5-9b-q4_k_m
--base-url http://localhost:8080/v1` that replies are plain JSON with no thinking text before a long run.

**Speed.** The model activates about 4B parameters per token, so it's faster than a dense 12B, but this is still
a laptop. Start the full preset, watch the calls-per-minute counter for 10 minutes, and extrapolate (the full design is
up to about 25K calls). A fanless MacBook Air slows down under sustained load. Pause and Resume work as usual,
so it can run over several nights. Keep the Mac plugged in and stop it sleeping (`caffeinate -dims` in a
terminal) while it runs.

**Comparability.** QAT q4_0 is Google's own 4-bit build, trained to hold up under quantization, but it is still not
byte-identical to the model behind the Gemini API (run 7) or the AWQ build on vLLM. Report which build produced
each run.
