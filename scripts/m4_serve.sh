#!/usr/bin/env bash
# M4 local worker: Qwen3-4B behind vLLM's OpenAI-compatible server on 127.0.0.1:8000.
# Settings from M4 step 0 (notes/M4.md) for a 12 GB RTX 3060: fp8 KV cache, 16k max length,
# small CUDA graphs, 2k prefill chunks, PyTorch sampler, FlashInfer JIT on CUDA 13.2.
# Sampling defaults come from the model's generation_config (temperature 0.6, top_p 0.95, top_k 20).
# The farm reaches it as a normal provider (kind: openai, base_url http://127.0.0.1:8000/v1);
# arm A/B is set per provider with extra: {chat_template_kwargs: {enable_thinking: ...}}.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_HOME=/usr/local/cuda-13.2
export PATH="/usr/local/cuda-13.2/bin:$PWD/.venv-vllm/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
exec .venv-vllm/bin/vllm serve Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --served-model-name qwen3-4b --host 127.0.0.1 --port "${PORT:-8000}" \
  --dtype bfloat16 --kv-cache-dtype fp8 --max-model-len 16384 \
  --max-num-seqs 8 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.95 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8]}' \
  --reasoning-parser qwen3 --seed 0 "$@"
