#!/usr/bin/env bash
# Serve Gemma 4 26B A4B on an Apple silicon Mac with llama.cpp: OpenAI-compatible API on
# http://localhost:8080/v1, with token logprobs. Matches the rerun_local_mac preset.
#
#   brew install llama.cpp
#   scripts/serve_llamacpp_mac.sh          # Google's 4-bit QAT build, 14.4 GB (first run downloads it)
#   scripts/serve_llamacpp_mac.sh small    # Unsloth IQ3_XXS, 11.4 GB, if the QAT build won't fit
#   scripts/serve_llamacpp_mac.sh qwen9b   # Qwen3.5 9B, Q4_K_M, 5.7 GB (rerun_local_mac_qwen9b preset)
#   scripts/serve_llamacpp_mac.sh qwen3_8b # Qwen3 8B, Q4_K_M, 5.0 GB (rerun_local_qwen3_8b preset)
#
# Memory on a 24 GB Mac: macOS lets the GPU use only part of RAM by default (roughly 16 GB),
# and the QAT build plus its working memory is right at that edge. If loading fails or the
# Mac starts swapping, raise the limit until the next reboot and close other apps:
#   sudo sysctl iogpu.wired_limit_mb=19456
# The `small` build fits under the default limit, but it is a lower-quality quantization:
# change the preset's model name to gemma-4-26b-a4b-it-iq3_xxs so results are labeled right.
set -euo pipefail
PORT="${PORT:-8080}"
SLOTS="${SLOTS:-4}"   # parallel requests; keep the preset's concurrency equal to this

case "${1:-qat}" in
  qat)   REPO=google/gemma-4-26B-A4B-it-qat-q4_0-gguf; FILE=gemma-4-26B_q4_0-it.gguf
         ALIAS=gemma-4-26b-a4b-it-qat-q4_0 ;;
  small) REPO=unsloth/gemma-4-26B-A4B-it-GGUF; FILE=gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf
         ALIAS=gemma-4-26b-a4b-it-iq3_xxs ;;
  qwen9b) REPO=unsloth/Qwen3.5-9B-GGUF; FILE=Qwen3.5-9B-Q4_K_M.gguf     # 5.7 GB, fits easily
         ALIAS=qwen3.5-9b-q4_k_m ;;
  qwen3_8b) REPO=Qwen/Qwen3-8B-GGUF; FILE=Qwen3-8B-Q4_K_M.gguf          # 5.0 GB, Qwen's own build
         ALIAS=qwen3-8b-q4_k_m ;;
  *)     echo "usage: $0 [qat|small|qwen9b|qwen3_8b]" >&2; exit 1 ;;
esac

# --no-mmproj: skip the 1.2 GB vision projector (text only)
# --reasoning-budget 0: no thinking tokens, same as the other presets
# -c: 4K tokens of context per slot, plenty for these prompts
exec llama-server -hf "$REPO" -hff "$FILE" --no-mmproj --alias "$ALIAS" \
  -np "$SLOTS" -c $((SLOTS * 4096)) -fa on --reasoning-budget 0 \
  --host 127.0.0.1 --port "$PORT"
