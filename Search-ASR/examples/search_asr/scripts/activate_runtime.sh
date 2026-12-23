#!/usr/bin/env bash
# Source this file to use the independent migrated runtime in the current shell.
SEARCH_ASR_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
SEARCH_ASR_RUNTIME="${SEARCH_ASR_REPO}/runtime"
SEARCH_ASR_ENV="${SEARCH_ASR_ENV:-${SEARCH_ASR_RUNTIME}/conda_runtime_oss}"
if [[ ! -x "${SEARCH_ASR_ENV}/bin/python" ]]; then
  echo "Missing independent runtime: ${SEARCH_ASR_ENV}" >&2
  return 2 2>/dev/null || exit 2
fi
export SEARCH_ASR_REPO SEARCH_ASR_RUNTIME SEARCH_ASR_ENV
export PATH="${SEARCH_ASR_ENV}/bin:${PATH}"
export PYTHONPATH="${SEARCH_ASR_REPO}"
unset PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="${SEARCH_ASR_RUNTIME}/cache/huggingface"
export MPLCONFIGDIR="${SEARCH_ASR_RUNTIME}/cache/matplotlib"
SEARCH_ASR_IPC_DIR="${SEARCH_ASR_IPC_DIR:-$(mktemp -d /tmp/search-asr.XXXXXX)}"
export SEARCH_ASR_IPC_DIR
export TMPDIR="${SEARCH_ASR_IPC_DIR}"
export VLLM_RPC_BASE_PATH="${TMPDIR}"
export VLLM_CACHE_ROOT="${TMPDIR}/vllm"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR}/inductor"
export TRITON_CACHE_DIR="${TMPDIR}/triton"
export NUMBA_CACHE_DIR="${TMPDIR}/numba"
export XDG_CACHE_HOME="${TMPDIR}/xdg"
export PYTORCH_KERNEL_CACHE_PATH="${TMPDIR}/torch_kernels"
export TORCH_EXTENSIONS_DIR="${TMPDIR}/torch_extensions"
export CUDA_CACHE_PATH="${TMPDIR}/cuda"
export FLASHINFER_WORKSPACE_BASE="${TMPDIR}/flashinfer"
mkdir -p "${HF_HOME}" "${XDG_CACHE_HOME}" "${VLLM_CACHE_ROOT}" \
  "${TORCHINDUCTOR_CACHE_DIR}" "${TRITON_CACHE_DIR}" \
  "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}" "${TMPDIR}" \
  "${PYTORCH_KERNEL_CACHE_PATH}" "${TORCH_EXTENSIONS_DIR}" \
  "${CUDA_CACHE_PATH}" "${FLASHINFER_WORKSPACE_BASE}"
