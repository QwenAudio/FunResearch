# Reproduce the paper evaluation

Eager decoding is enabled by default. For faster decoding, set
`ENFORCE_EAGER=false` on the server; metrics may vary slightly.

The paper uses the final Search-ASR checkpoint, with both tools visible to the
agent. Set `MODE=legacy_empty_rag` **on both the server and the client**:
RAG returns an empty observation and Web uses the real Serper API. The
presentation of only a Web tool is a different experiment. Use a new cache
and output directories, your own Serper key, and the checked-in decoding
defaults. Web results are live and can change even at temperature zero.

For the single-server convenience run, after starting the server as described in the repository README, run from
the `FunResearch/Search-ASR/` directory in the inference environment:

```bash
export MODE=legacy_empty_rag
for lang in zh en; do
  INPUT_JSONL="$PWD/runtime/benchmarks/$lang.jsonl" \
  OUTPUT_DIR="$PWD/results/paper_$lang" bash examples/search_asr/scripts/infer.sh
done
```

### Four independent TP=2 servers (paper layout)

Use eight idle GPUs on one host. From the `FunResearch/Search-ASR/` directory, set
`WORK` to a new absolute output directory, activate the inference environment,
and set your own `SERPER_API_KEY`. Prepare the alternating shards:

```bash
export WORK="$PWD/results/paper_four_run1"
python examples/search_asr/scripts/paper_shards.py prepare "$WORK"
```

In four separate terminals with the inference environment active and the same
`WORK`, run this block with `k=0`, `1`, `2`, and `3`, respectively. Keep
the services running until decoding finishes. Each has its own search cache.

```bash
k=0  # change in each server terminal
export CUDA_VISIBLE_DEVICES="$((2*k)),$((2*k+1))" TP_SIZE=2
export PORT=$((18470+k)) MODE=legacy_empty_rag MODEL_PATH="$PWD/runtime/search-asr"
export SEARCH_ASR_RUNTIME="$WORK/server_$k"
bash examples/search_asr/scripts/start_server.sh
```

Once all four servers are healthy, run the clients concurrently in a fifth
Bash terminal with the inference environment active:

```bash
set -e
names=(zh_0 zh_1 en_0 en_1); pids=()
for k in 0 1 2 3; do
  dir="$WORK/${names[k]}"
  MODE=legacy_empty_rag CONCURRENCY=8 BASE_URL="http://127.0.0.1:$((18470+k))" \
    INPUT_JSONL="$dir/input.jsonl" OUTPUT_DIR="$dir/infer" \
    bash examples/search_asr/scripts/infer.sh &
  pids+=("$!")
done
failed=0; for p in "${pids[@]}"; do wait "$p" || failed=1; done
test "$failed" = 0
python examples/search_asr/scripts/paper_shards.py merge "$WORK"
```

Use `--zh "$WORK/zh.jsonl" --en "$WORK/en.jsonl"` for the scoring command below.

Create a separate WeText environment on Linux. The metrics use the bundled
grammar snapshot, not whichever PyPI release happens to be current:

```bash
python3.12 -m venv .venv-itn
.venv-itn/bin/python -m pip install 'pynini==2.1.7' 'importlib_resources==7.1.0'
.venv-itn/bin/python -m pip install ./runtime/vendor/WeTextProcessing
```

Set `DASHSCOPE_API_KEY` privately in your shell. The Judge sends raw reference
and hypothesis text (not audio) to DashScope and incurs API costs. With the
inference Python active, use a **new** destination:

```bash
python examples/search_asr/evaluation/evaluate_paper.py \
  --zh results/paper_zh/results.jsonl --en results/paper_en/results.jsonl \
  --itn-python "$PWD/.venv-itn/bin/python" --output results/paper_scores
```

The combined entry point checks all 395 Chinese and 498 English indices,
reference text, and successful final answers before scoring. Incomplete
inference or failed Judge calls do not produce a complete paper scorecard.
See the intermediate files for per-example outcomes, retries, invalid Judge
rows, and ITN fallback counts. Raw inference traces should be inspected
separately for tool failures; a final transcript alone does not certify that
retrieval worked.

| Dataset | Error metric after official WeText ITN | Entity recall after ITN | Mean Judge **before** ITN |
|---|---:|---:|---:|
| Chinese (395), original predictions | CER 3.6606% | 64.8101% | 0.5494 |
| English (498), original predictions | WER 2.1483% | 80.1205% | 0.6978 |

`entity_strict_recall` uses case-insensitive exact substring matching after
official WeText ITN, NFKC, and whitespace/punctuation removal, without fuzzy
spelling or semantic matching. The paper scorecard reads this single recall
metric; its matching rule and scores are unchanged from the former loose field.
English WER is corpus word edits divided by reference words (275 / 12,801
on the original predictions), not mean utterance WER. The published Judge
uses `qwen3.6-plus`, temperature zero, thinking disabled, and the exact v2
prompt in this directory. Scores are 0, 0.5 or 1. Repeated API calls need
not produce identical judgments.
