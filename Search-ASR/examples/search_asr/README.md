# Search-ASR deployment

Run the commands below from `FunResearch/Search-ASR/`.

## Environment

Use your own Linux GPU environment with Torch 2.10.0+cu128, vLLM 0.19.1
and a CUDA 12.8 Torch build. With its Python active (tested with a Python
3.12 conda base), install only the local project in a new overlay:

```bash
python -m venv --system-site-packages .venv
.venv/bin/python examples/search_asr/check_gpu_stack.py
.venv/bin/python -m pip install --no-index --no-build-isolation --no-deps --ignore-installed .
export SEARCH_ASR_ENV="$PWD/.venv"
source examples/search_asr/scripts/activate_runtime.sh
```

A nested venv does not inherit another venv's site-packages. If the GPU
environment is itself a venv, use a separately provisioned compatible
environment instead. Do not proceed if the check fails. The offline install
requires setuptools and wheel already available. Application dependencies
are listed in `requirements.txt` and `examples/search_asr/requirements-runtime.txt`;
check them with `.venv/bin/python -m pip check`. Supply missing dependencies
manually in the overlay; use `--no-deps` to prevent transitive GPU downloads.

The helper selects repository-local imports and local `/tmp` IPC/JIT caches.
Logs, outputs and user search caches remain under `runtime/`.

## Start the server

First follow the [model download instructions](../../README.md#getting-started)
to populate `runtime/search-asr` from `Gatsby1984/Search-ASR`. The model is publicly available on Hugging Face.

```bash
export MODEL_PATH="$PWD/runtime/search-asr"
export SERPER_API_KEY="YOUR_OWN_KEY"
export CUDA_VISIBLE_DEVICES=0,1
export TP_SIZE=2
export MODE=legacy_empty_rag
bash examples/search_asr/scripts/start_server.sh
```

Eager execution is enabled by default. For faster decoding, set
`ENFORCE_EAGER=false` when starting the server; benchmark scores may vary
slightly. No change to the inference client is needed.

`legacy_empty_rag` preserves historical tool exposure: Web is live and RAG
returns `[no rag results]`. `web_only` exposes only Web. `rag_web` requires your
real external RAG service: set `RAG_DAEMON_HOST`, `RAG_DAEMON_PORT`,
`RAG_HOTWORD_PATH` (lexicon cache namespace), and `RAG_PROBE_QUERY` (known term).
See [RAG interface](docs/RAG.md). No internal RAG binary/model/lexicon is included.

Startup makes one real, billable Serper request. Real-RAG mode also checks a
real nonempty RAG response. No credentials are bundled. TP=2, thinking=true,
temperature=0, generation=4096, turns=7 and independent 3-call budgets are
preserved. Logs remain enabled; scripts do not clear GPUs or kill other jobs.

## Batch inference

The messages JSONL schema is unchanged. Bundled audio paths are relative to the
JSONL file's parent; absolute server-local paths still work:

```json
{"messages":[{"role":"user","content":"Speech transcription:<|startofspeech|>!zh/audio/example.wav<|endofspeech|>"}]}
```

```bash
export SEARCH_ASR_ENV="$PWD/.venv"
source examples/search_asr/scripts/activate_runtime.sh
export MODE=legacy_empty_rag
for lang in zh en; do
  INPUT_JSONL="$PWD/runtime/benchmarks/$lang.jsonl" \
  OUTPUT_DIR="$PWD/runtime/results/${lang}_run1" bash examples/search_asr/scripts/infer.sh
done
```

Use new output directories when repeating a run. The client sends only the
ASR instruction and audio path. Gold assistant text is saved as `ground_truth`
for offline evaluation, never sent to the model. The server must be able to read
resolved paths; remote audio upload is not implemented. Full assistant/tool
history is in `messages_final`; no final transcript is replaced with a reference
or draft fallback.

## Evaluation

Create a separate evaluator and install the bundled WeText source. Run both
languages through batch inference first, into `zh_run1` and `en_run1`.

```bash
python3.12 -m venv .venv-itn
.venv-itn/bin/python -m pip install pynini==2.1.7 importlib_resources==7.1.0
.venv-itn/bin/python -m pip install ./runtime/vendor/WeTextProcessing
for lang in zh en; do
  dir="runtime/results/${lang}_run1"
  PYTHONPATH="$PWD/runtime/vendor/WeTextProcessing" .venv-itn/bin/python -B \
    examples/search_asr/evaluation/compute_metrics_official_wetext.py \
    --input "$dir/results.jsonl" --dataset "runtime/benchmarks/$lang.jsonl" \
    --lang "$lang" --cache-root runtime/cache/wetext \
    --summary "$dir/metrics.json" --perline "$dir/metrics_perline.jsonl"
done
.venv-itn/bin/python examples/search_asr/evaluation/english_wer.py \
  runtime/results/en_run1/metrics_perline.jsonl
```

For English, substitute English paths and `--lang en`. This
script reports CER (including English), not WER. `entity_strict_recall` uses
case-insensitive exact substring matching after official WeText ITN, NFKC,
and whitespace/punctuation removal, without fuzzy spelling or semantic matching.
Only this entity recall metric is emitted; its rule matches the former
`entity_loose_recall` used by the paper scorecard, so paper scores are unchanged.
The per-example field `strict_entity_correct_official_wetext` uses the same rule.
Historical outputs must be regenerated before using the updated paper scorer;
their strict field used a different, case-sensitive rule. **It skips failed
rows:** check `n_rows`, `n_scored`, `n_failed` and ITN fallbacks before claiming a
full-set score. Do not silently exclude failures.

The commands above require no Judge API key. For the separate full-set LLM
Judge and combined paper scorecard, see [paper evaluation](evaluation/PAPER_EVAL.md).

## Offline checks

Download the Hugging Face model and retrieve the Git LFS benchmark assets before
running the release check. The standalone packager also requires these assets.

```bash
python -B tools/check_release.py
python -B -m unittest discover -s examples/search_asr/tests -v
```

These checks use no GPUs or external APIs and are not an end-to-end inference
test.

