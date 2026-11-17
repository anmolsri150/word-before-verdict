#!/usr/bin/env bash
# Start an OpenAI-compatible vLLM server for the judge, with token logprobs.
#
#   scripts/serve_vllm.sh                          # Gemma 4 26B A4B, AWQ 4-bit, 1 GPU
#   scripts/serve_vllm.sh MODEL TP                 # any HF model id, TP = number of GPUs
#
# The served name is always gemma-4-26b-a4b-it, which is what the rerun_vllm_gemma26b
# preset expects. If you serve a different model, change the preset's model id too
# (or pass --served-model-name yourself), so results aren't mislabeled.
#
# Memory: the AWQ 4-bit build is about 15 GB of weights. One 24 GB+ GPU (A10, L4,
# A40, A100) is comfortable; Kaggle's 2x T4 (16 GB each) needs TP=2. The bf16 original
# (google/gemma-4-26B-A4B-it) needs about 52 GB: an A100 80GB or 2x A40.
set -euo pipefail
MODEL="${1:-cyankiwi/gemma-4-26B-A4B-it-AWQ-4bit}"
TP="${2:-1}"
SERVED_NAME="${3:-gemma-4-26b-a4b-it}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-8192}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

exec vllm serve "$MODEL" \
  --served-model-name "$SERVED_NAME" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAX_LEN" \
  --max-logprobs 20 \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.90 \
  --port "$PORT" \
  $EXTRA_ARGS
