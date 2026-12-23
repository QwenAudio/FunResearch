#!/usr/bin/env bash
set -euo pipefail
EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd -- "${EXAMPLE_DIR}/../.." && pwd)"
export PYTHONPATH="${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONDONTWRITEBYTECODE=1
# Match the original search-asr evaluation launcher.
export ENABLE_AUDIO_OUTPUT=0
export USE_AUDIO_IN_VIDEO=1
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_TIMEOUT="${NCCL_TIMEOUT:-3600}"
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_DISABLE=1
export NCCL_P2P_DISABLE=1
export OMP_NUM_THREADS=8
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
: "${MODEL_PATH:?Set MODEL_PATH to the downloaded Search-ASR checkpoint}"
: "${SERPER_API_KEY:?Set your own SERPER_API_KEY}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export TP_SIZE="${TP_SIZE:-2}"
ENFORCE_EAGER="${ENFORCE_EAGER:-true}"
case "${ENFORCE_EAGER}" in
  true|false) ;;
  *) echo 'ENFORCE_EAGER must be true or false' >&2; exit 2;;
esac
MODE="${MODE:-web_only}"
export SEARCH_ASR_RUNTIME="${SEARCH_ASR_RUNTIME:-${REPO_DIR}/runtime}"
mkdir -p "${SEARCH_ASR_RUNTIME}/cache" "${SEARCH_ASR_RUNTIME}/logs"
export SERPER_CACHE_PATH="${SERPER_CACHE_PATH:-${SEARCH_ASR_RUNTIME}/cache/serper.jsonl}"
export RAG_CACHE_PATH="${RAG_CACHE_PATH:-${SEARCH_ASR_RUNTIME}/cache/rag.jsonl}"
export SERPER_MAX_CALLS=3 RAG_MAX_CALLS=3 SERPER_NUM=5 SERPER_OBS_MAX_CHARS=1500
export RAG_HOTWORD_PATH="${RAG_HOTWORD_PATH:-user-lexicon}"
case "${MODE}" in
  web_only) PLUGIN="${EXAMPLE_DIR}/plugins/web_only.py"; SCHEDULER=search_asr_web_only;;
  legacy_empty_rag) PLUGIN="${EXAMPLE_DIR}/plugins/legacy_empty_rag.py"; SCHEDULER=search_asr_legacy_empty_rag;;
  rag_web) PLUGIN="${EXAMPLE_DIR}/plugins/search_scheduler.py"; SCHEDULER=serper_asr_2tool_nativethink_scheduler;;
  *) echo "MODE must be web_only, legacy_empty_rag or rag_web" >&2; exit 2;;
esac
python "${EXAMPLE_DIR}/check_gpu_stack.py"
python "${EXAMPLE_DIR}/preflight.py" --mode "${MODE}"
# Foreground service: do not kill unrelated processes, merge weights or edit model configs.
python -m swift.cli.rollout \
  --model "${MODEL_PATH}" --served_model_name search-asr \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8270}" \
  --vllm_tensor_parallel_size "${TP_SIZE}" \
  --vllm_enforce_eager "${ENFORCE_EAGER}" \
  --vllm_gpu_memory_utilization "${GPU_MEM_UTIL:-0.88}" \
  --vllm_max_num_seqs "${MAX_NUM_SEQS:-8}" --max_length "${MAX_LENGTH:-32768}" \
  --vllm_use_async_engine true --enable_thinking true \
  --external_plugins "${PLUGIN}" --multi_turn_scheduler "${SCHEDULER}" \
  --max_turns 7 2>&1 | tee "${SEARCH_ASR_RUNTIME}/logs/server.$(date +%Y%m%d-%H%M%S).log"

