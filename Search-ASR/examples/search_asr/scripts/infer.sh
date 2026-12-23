#!/usr/bin/env bash
set -euo pipefail
EXAMPLE_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${INPUT_JSONL:?Set INPUT_JSONL}"
: "${OUTPUT_DIR:?Set a NEW OUTPUT_DIR}"
if [[ -e "${OUTPUT_DIR}" ]]; then echo 'Refusing to overwrite existing output directory' >&2; exit 2; fi
MODE="${MODE:-web_only}"
case "${MODE}" in
 web_only) TOOLS="${EXAMPLE_DIR}/configs/tools_web_only.json";;
 legacy_empty_rag|rag_web) TOOLS="${EXAMPLE_DIR}/configs/tools.json";;
 *) echo 'Invalid MODE' >&2; exit 2;;
esac
mkdir -p "${OUTPUT_DIR}"
cp "${EXAMPLE_DIR}/prompts/search_asr.txt" "${OUTPUT_DIR}/system_prompt.used.txt"
cp "${TOOLS}" "${OUTPUT_DIR}/tools.used.json"
python "${EXAMPLE_DIR}/infer.py" --input "${INPUT_JSONL}" --output-dir "${OUTPUT_DIR}" \
 --base-url "${BASE_URL:-http://127.0.0.1:8270}" --concurrency "${CONCURRENCY:-8}" \
 --system-prompt-file "${EXAMPLE_DIR}/prompts/search_asr.txt" --tools-file "${TOOLS}" \
 --temperature 0 --top-p 1 --top-k -1 --max-tokens 4096 \
 --max-turns 7 --max-search-calls 3 --request-timeout 900 2>&1 | tee "${OUTPUT_DIR}/infer.log"
