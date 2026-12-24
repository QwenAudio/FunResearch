# Search-ASR: Training Speech Agents to Search for Entity-Aware Speech Recognition

Search-ASR learns to search the Web, verify uncertain entity spellings, and
transcribe emerging and long-tail entities faithfully to the audio.

[arXiv paper](https://arxiv.org/pdf/2612.38649v1) · [Model weights](https://huggingface.co/Gatsby1984/Search-ASR) · [Benchmarks](runtime/benchmarks/) ·
[Deployment](examples/search_asr/README.md) ·
[Paper evaluation](examples/search_asr/evaluation/PAPER_EVAL.md)

## Listen, verify, transcribe

![Figure 1: Direct ASR, hotword retrieval, and Search-ASR](examples/search_asr/docs/assets/figure1.png)

*Figure 1 from the paper. Search-ASR uses acoustic cues and utterance context
to resolve entity spellings beyond a fixed hotword lexicon.*

The paper combines **cold-start SFT → search RL → rejection-sampling SFT →
mixed-data RL** with capability-gap-driven, multi-agent task synthesis. Together,
these stages develop search skills and reduce unnecessary searches and rewriting.

### Inference walkthrough

![Search-ASR: listen, identify uncertainty, search, inspect evidence, and transcribe](examples/search_asr/docs/assets/trajectory-demo.gif)

*Paper trajectory replay: one Web query corrects “Quin 3.8 Max” to “Qwen 3.8-Max”.
Timing is illustrative. [Interactive audio demo and source](examples/search_asr/docs/TRAJECTORY_DEMO.md).*

## Results

Compared with Qwen3-Omni, Search-ASR reduces **English WER by 53.1%** and
**Chinese CER by 25.5%**, outperforming all evaluated open-source baselines
across the six entity-focused metrics.

![Table 1: Entity-focused ASR results reported in the paper](examples/search_asr/docs/assets/table1.png)

*Original Table 1 from the paper. Closed-source systems were evaluated in
September 2026.*

## Released resources

- **Final model:** [Search-ASR weights and inference metadata](https://huggingface.co/Gatsby1984/Search-ASR), hosted on Hugging Face.
- **English benchmark:** 498 utterances, 249 entities, synthesized speech with noise.
- **Chinese benchmark:** 395 utterances, 200 entities, human recordings.
- **Code:** vLLM inference, search plugins, and benchmark evaluation, using the
  bundled ms-swift runtime ([provenance](PROVENANCE.json)).

Private training data, reward plugins, synthesis pipelines, and internal RAG
resources are not included. This release supports final-model evaluation,
rather than reproduction of every training stage and ablation.

## Getting started

Retrieve the benchmark audio through Git LFS and download the model from Hugging Face, then follow the
[environment and inference guide](examples/search_asr/README.md).
The verified Linux GPU stack is Torch 2.10.0+cu128 and vLLM 0.19.1.

```bash
# From the root of a FunResearch checkout
git lfs install --local
git lfs pull --include="Search-ASR/runtime/benchmarks/**"
cd Search-ASR
python -m pip install huggingface_hub
hf download Gatsby1984/Search-ASR \
  --revision 66b1c02dd736952a24ce9fb727c711f2ec2c1024 \
  --local-dir runtime/search-asr
python3.12 -B tools/check_release.py
```

The model is public and can be downloaded without signing in.
Weights are not tracked in this GitHub repository. The revision above pins the
verified release; inference and evaluation settings are unchanged.

For paper reproduction, set **`MODE=legacy_empty_rag` on both server and client**:
both tools are visible, RAG returns empty results, and Web search uses Serper.
The protocol allows 7 turns and up to 3 calls per tool. Supply your own
`SERPER_API_KEY`; startup makes one billable preflight request.

### Start the server

Run from the `FunResearch/Search-ASR/` directory in Bash, after installing the inference environment
as `.venv` using the guide above. Keep this terminal running:

```bash
export SEARCH_ASR_ENV="$PWD/.venv"
source examples/search_asr/scripts/activate_runtime.sh
export MODEL_PATH="$PWD/runtime/search-asr"
export SERPER_API_KEY="YOUR_OWN_KEY"
export CUDA_VISIBLE_DEVICES=0,1 TP_SIZE=2 MODE=legacy_empty_rag
export SEARCH_ASR_RUNTIME="$PWD/results/run1/server"
bash examples/search_asr/scripts/start_server.sh
```

### Run inference

Once the server is ready, open a second Bash terminal at the `FunResearch/Search-ASR/` directory.
Use a new run directory for each experiment, including the server cache above.

```bash
export SEARCH_ASR_ENV="$PWD/.venv"
source examples/search_asr/scripts/activate_runtime.sh
export MODE=legacy_empty_rag BASE_URL=http://127.0.0.1:8270
for lang in zh en; do
  INPUT_JSONL="$PWD/runtime/benchmarks/$lang.jsonl" \
  OUTPUT_DIR="$PWD/results/run1/$lang" \
    bash examples/search_asr/scripts/infer.sh || break
done
```

### Evaluate

In the second terminal, prepare a separate WeText environment once, then score
both completed prediction files. The Judge sends reference and hypothesis text
to DashScope and incurs API costs.

```bash
python3.12 -m venv .venv-itn
.venv-itn/bin/python -m pip install 'pynini==2.1.7' 'importlib_resources==7.1.0'
.venv-itn/bin/python -m pip install ./runtime/vendor/WeTextProcessing

export DASHSCOPE_API_KEY="YOUR_OWN_KEY"
python examples/search_asr/evaluation/evaluate_paper.py \
  --zh results/run1/zh/results.jsonl --en results/run1/en/results.jsonl \
  --itn-python "$PWD/.venv-itn/bin/python" --output results/run1/scores
```

The combined results are written to `results/run1/scores/paper_scores.json`;
the scorer requires complete predictions and a new output directory.
**`entity_strict_recall` means case-insensitive exact substring matching after
normalization**, without fuzzy or semantic matching. Live search results can
change over time. See the [paper evaluation guide](examples/search_asr/evaluation/PAPER_EVAL.md)
for the four-server layout, or [standalone metrics](examples/search_asr/README.md#evaluation)
for evaluation without the Judge API.

## Citation

```bibtex
@misc{peng2026searchasrtrainingspeechagents,
  title         = {{Search-ASR}: Training Speech Agents to Search for Entity-Aware Speech Recognition},
  author        = {Yuezhang Peng and Hao-Xiang Xu and Yuxin Liu and Yunchong Xiao and Jiajun He and Wupeng Wang and Peixin Chen and Zhifu Gao and Xie Chen and Xiangang Li},
  year          = {2026},
  eprint        = {2612.38649},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.38649}
}
```

## License

Code and model weights: [Apache-2.0](LICENSE)
([model license](https://huggingface.co/Gatsby1984/Search-ASR/blob/main/LICENSE)).
Benchmarks: [CC BY 4.0](runtime/benchmarks/LICENSE.md).
Bundled third-party components retain their own licenses.

<!-- Figures rendered from Search_ASR_ICLR_2027_arxiv_v2.pdf:
Figure 1: page 2; Table 1: page 7. PDF hyperlink annotation borders omitted.
-->

