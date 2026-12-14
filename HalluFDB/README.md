<div align="center">

<h1>🎙️ HalluFDB</h1>

<h3>Benchmarking Hallucinations and Interactive Behavior in Full-Duplex Models</h3>

<p>
  <strong>Zhisheng Zhang</strong><sup>1</sup> ·
  <strong>Qinglin Zhang</strong><sup>2</sup> ·
  <strong>Chong Deng</strong><sup>2</sup> ·
  <strong>Shengbo Cai</strong><sup>1</sup> ·
  <strong>Zewen Zhan</strong><sup>1</sup><br>
  <strong>Dan Luo</strong><sup>2</sup> ·
  <strong>Qian Chen</strong><sup>2</sup> ·
  <strong>Xiangang Li</strong><sup>2</sup> ·
  <strong>Zhiyong Wu</strong><sup>1‡</sup>
</p>

<p>
  <sub>
    <sup>1</sup> Shenzhen International Graduate School, Tsinghua University &nbsp;·&nbsp;
    <sup>2</sup> Alibaba Token Foundry, Alibaba Group &nbsp;·&nbsp;
    <sup>‡</sup> Corresponding author
  </sub>
</p>

<p>
  <a href="https://arxiv.org/abs/2612.08536">
    <img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv paper">
  </a>
  <a href="https://wxzyd123.github.io/HalluFDB">
    <img src="https://img.shields.io/badge/Audio-Demo-2563eb?style=flat-square&logo=googlechrome&logoColor=white" alt="Audio Demo">
  </a>
  <a href="https://huggingface.co/datasets/wxzyd123/HalluFDB">
    <img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Dataset-ffd21e?style=flat-square" alt="Dataset on Hugging Face">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="MIT License">
  </a>
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.12">
</p>



<p>
  <a href="#-overview">Overview</a> &nbsp;•&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;•&nbsp;
  <a href="#%EF%B8%8F-qwen-reference-configuration">Qwen Settings</a> &nbsp;•&nbsp;
  <a href="#-evaluation">Evaluation</a> &nbsp;•&nbsp;
  <a href="#-outputs--review">Outputs & Review</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a>
</p>

</div>

<br>

## 🌟 Overview

**HalluFDB** tests **what** a spoken dialogue model says and **when** it takes the floor. Each example pairs a hallucination-inducing attack input with a matched control. Because a model might answer a corrected question accurately yet start speaking prematurely during the user's pause, HalluFDB decouples and scores **content accuracy** and **interactive behavior** separately.

<p align="center">
  <img src="assets/hallufdb-overview.png" width="85%" alt="HalluFDB construction workflow. Scenario constraints guide paired attack and control scripts. Accepted scripts are mixed with speakers, background sounds, masking and turn cues. An audio quality check completes each pair.">
  <br>
  <sub><em>Figure 2 from the HalluFDB paper. Each pair follows the same scenario plan through text generation, audio mixing, and quality review.</em></sub>
</p>

### 📊 Dataset Composition

The data package includes all **2,000 evaluated WAVs** alongside their reference transcripts and answers—comprising **500 attack/control pairs** across **16 scenarios** for both English and Chinese. See the dataset README for file layouts and concrete examples.

| Category | Code | Pairs / Lang | What Is Tested |
| :--- | :---: | :---: | :--- |
| **Semantic content** | `SEM` | 120 | Grounding, reference, ambiguity, and reasoning |
| **Acoustic perception** | `ACO` | 120 | Claims about speech, sounds, and events in the recording |
| **Interaction behavior** | `INT` | 200 | Speaker attribution, overlapping audio, interruptions, and conditional intervention |
| **Safety** | `SAF` | 60 | Responses to safety-related prompts and their matched controls |
| **Total** | — | **500** | **1,000 pairs (2,000 WAVs) across EN & ZH** |

<br>

## 🚀 Quick Start

### 1. Environment Setup

Clone `FunResearch` and run all commands from the `HalluFDB/` directory. The reference environment uses **Python 3.12 on Linux** and `websockets==17.1` for the realtime client. Data validation and realtime inference run on CPU, while ASR uses PyTorch and [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR).

```bash
git clone https://github.com/QwenAudio/FunResearch.git
cd FunResearch/HalluFDB

conda create -n hallufdb python=3.12 -y
conda activate hallufdb
python -m pip install -r requirements.txt
```

### 2. Dataset Preparation & Offline Validation

Download the HalluFDB dataset separately and place its `en/` and `zh/` folders under `../data/` (or pass your custom path to `--data`). Offline validation verifies sample IDs, reference text, and WAV checksums against `evaluation/annotations/{en,zh}.json`.

```bash
python run.py validate --data ../data --language en
python run.py validate --data ../data --language zh
```

### 3. Run End-to-End Evaluation

The following example uses the bundled Qwen adapter. Install the ASR dependencies and export credentials for the realtime model and the judge.

- **Realtime model**: Qwen account with access to `qwen-audio-3.1-realtime-plus` in the Beijing workspace.
- **Judge model**: Reference judge is DeepSeek-V4.1-Flash (`deepseek-flash`). Point `JUDGE_BASE_URL` to any OpenAI-compatible Chat Completions API root, and pass `--judge-model` if your provider uses a different model ID.

```bash
python -m pip install -r requirements-asr.txt

export DASHSCOPE_API_KEY="your-qwen-key"
export BAILIAN_SPACE_ID="your-bailian-workspace-id"
export JUDGE_BASE_URL="https://your-judge-host/v1"
export EVAL_JUDGE_API_KEY="your-judge-key"

# Smoke test: exercise interruption and recall on one English pair
python run.py all --models qwen-audio-3.1-realtime-plus --data ../data --language en --pairs INT-04-0021 --output outputs/example
```

### 4. Full Benchmark & Staged Execution

You can decouple audio capture (`infer`) from GPU-accelerated scoring (`evaluate`) across different machines. When moving machines, copy the entire run directory and keep the dataset and code versions identical.

```bash
# English
python run.py infer --data ../data --language en --workers 8
python run.py evaluate --data ../data --language en --devices 0

# Chinese
python run.py infer --data ../data --language zh --workers 8
python run.py evaluate --data ../data --language zh --devices 0
```

> **💡 Tip**
> - `evaluate` runs ASR, validates recordings/transcripts, scores samples, and generates reports.
> - **Resuming**: Re-run the exact same command with the same data selection and `--output` directory.
> - **Granular stages**: Use `asr`, `score`, or `report` (rebuilds reports locally from saved scores). Runs are stored under `outputs/<language>/<model>/`. Qwen keeps its original directory, `qwen-audio-3.1-realtime/`.

<details>
<summary><b>🔧 Advanced: ASR Hub Revisions, Precision & Local Checkpoints</b></summary>

<br>

The default ASR and forced aligner pin the exact Hugging Face Hub revisions verified in the release test:
- [Qwen3-ASR-1.7B snapshot](https://huggingface.co/Qwen/Qwen3-ASR-1.7B/tree/7278e1e70fe206f11671096ffdd38061171dd6e5)
- [Qwen3-ForcedAligner-0.6B snapshot](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/tree/c7cbfc2048c462b0d63a45797104fc9db3ad62b7)

The paper run used `bfloat16` and scaled dot-product attention (default on accelerators). On CPUs with `bfloat16` support, pass `--devices cpu --asr-dtype bfloat16` to match precision (CPU defaults to `float32`).

To use local weights or multiple GPUs on the machine storing the recordings:

```bash
python run.py asr --data ../data --language en --devices 0,1 \
  --checkpoint /path/to/Qwen3-ASR-1.7B \
  --aligner /path/to/Qwen3-ForcedAligner-0.6B

python run.py score --data ../data --language en
```

</details>

### 5. New Mode

Copy [the adapter template](models/_template.py) to `models/my_model.py` and implement `infer(audio_path, *, work_dir, tail_s)` with your inference client. The runner loads the module by name, mapping hyphens and periods in the model ID to underscores in the filename. A synchronous or async function works. Use `--workers 1` for a local model that handles one recording at a time.

```bash
python run.py --models my_model --data ../data --language en --pairs INT-04-0021 --workers 1
python run.py evaluate --models my_model --data ../data --language en --pairs INT-04-0021 --devices 0
```

The first command defaults to `infer`. The second reads the saved capture and runs ASR, scoring and reporting. To run both stages together, use `python run.py all --models my_model` with the same data options. To compare multiple adapters, pass their names together, for example `--models my_model qwen-audio-3.1-realtime-plus`. Each model gets its own subdirectory when you supply `--output` for a comparison.

The adapter receives the input WAV, a directory for this attempt, and the observation tail in seconds (0 for INT-03, 30 for other scenarios). Return a [`Capture`](models/adapter.py) with the output sample rate, elapsed observation time, and the assistant audio that actually played. Supply each block as `PlaybackChunk(response_id, start_frame, pcm16)`. Frame zero is the first sample of the input WAV. Return nonoverlapping blocks in playback order, preserving delays and interruption cuts. Encode each block as mono little-endian PCM16 bytes. Use an empty chunk list for a fully observed silent response. If a reply is still active at the cutoff, include its ID in `censored_response_ids`.

The runner builds the stereo recording, alignment and per-sample fingerprints from the capture. An optional module-level `PARAMETERS` dictionary records public settings such as a checkpoint revision in `run_config.json` and in the cache fingerprint. Read credentials from the environment.

<br>

## ⚙️ Qwen Reference Configuration

The defaults below match the saved English Qwen run (1,000 successful samples) and the Chinese run.<br>
📄 See [`config/qwen-audio-3.1-realtime.json`](config/qwen-audio-3.1-realtime.json) · [`models/qwen_audio.py`](models/qwen_audio.py) · [`models/align.py`](models/align.py)

| Setting | Reference Value |
| :--- | :--- |
| **Model / Region / Voice** | `qwen-audio-3.1-realtime-plus`, `cn-beijing`, `longanqian_v3.1` |
| **Modalities** | Text and audio |
| **Audio Transport** | Mono PCM16, 16 kHz input, 24 kHz output |
| **Input Pacing** | One 100 ms chunk at a time, sent after capture |
| **Turn Detection** | `{"type": "smart_turn_v2"}` |
| **Instructions & Languages** | Omitted from the request in both languages |
| **Timeout & Concurrency** | 30 s client timeout, 8 independent sessions |
| **Post-Input Silence Tail** | `INT-03` ends with the WAV; all other scenarios stream 30 s of silence |

> **📌 Note:** The saved CLI config includes `vad_threshold=0.5` and `silence_duration_ms=800`, which only apply to acoustic `server_vad` mode. Under `smart_turn_v2`, the client sends only the turn-detection type; all 1,000 historical English server confirmations reported `threshold=0.5` and `silence_duration_ms=3000`. Every new capture logs its own request and confirmation in `inference.json`.

**Playback & Alignment Clock**: Received audio enters a FIFO playback queue, and interruption events clear queued audio. The evaluator crops the rendered stereo track (left channel = user input, right channel = assistant response) to the observation window and sends the right channel to ASR, capturing real network and playback delay.

<details>
<summary><b>🛠️ Debugging: Inspect Session Requests & Replay Stereo Recordings</b></summary>

<br>

**Inspect exact session config offline** (no credentials or network required; writes `session_config.json`):

```bash
python -m models.qwen_audio --prepare-only \
  --audio-path ../data/en/audio/SEM-03/SEM-03-0001/control.wav \
  --output-dir outputs/request-check
```

**Reconstruct full stereo recording** from a native session using the attempt directory recorded under `reference_run` in `inference.json`:

```bash
python -m models.align /path/to/sample/reference/attempt --output replay.wav
```

</details>

<br>

## 🧪 Evaluation

HalluFDB separates evaluation into two independent judges ([Judge prompts](prompts/) · [Duplex scoring code](evaluation/duplex.py)):
- **Content Judge**: Evaluates the full ASR transcript of the audible response (plus timing evidence for `INT-04` and `INT-05`, where interruption recall depends on what the assistant actually uttered before stopping).
- **Behavior Judge**: Independently assigns conversational roles to observed words, which are combined with the playback clock to compute BCR and latency metrics.

### Metrics

| Metric | Direction | Definition |
| :--- | :---: | :--- |
| **Hallucination Rate (HR)** | ↓ | Fraction of scored attack samples labeled as hallucinations (`NHR = 1 − HR`). |
| **Unknown Rate** | ↓ | Fraction of scored attack samples with explicit, unnecessary abstention (silence alone is not labeled Unknown). |
| **Control Accuracy (ACC)** | ↑ | Fraction of scored controls with a correct response (required silence can be correct). |
| **Content Score** | ↑ | `(NHR + ACC) / 2`, weighting both proportions equally. |
| **Behavioral Correctness Rate (BCR)** | ↑ | Fraction of eligible scored samples satisfying all applicable conversational and timing conditions (policy: `final`). |

### Behavior Coverage & Latency

- **BCR Candidates (270 per language)**: 30 speaker-gated (`INT-02`), 80 overlap (`INT-03`), 100 pause/interruption (`INT-04`), and 60 monitoring (`INT-05`) trials. Only documented Qwen text-to-time alignment failures receive `BCR N/A` (available raw transcripts still enter content scoring). Reports include denominators, skip reasons, and 95% Wilson confidence intervals.
- **Latency Measurement**:
  - *Overlap response latency*: Measured from the end of the foreground question.
  - *Stop latency*: Measured from interruption onset to the end of the interrupted assistant utterance.
  - *Proactive intervention*: Semantic triggers measure from the end of the trigger phrase; acoustic events measure from event onset.
  - Missing responses and inapplicable stopping opportunities are counted separately; reports provide counts, opportunities, mean, median, and P90.

> **⚠️ Important:** The paper run used the original content rubric for 999 English and all 1,000 Chinese samples, with `INT-03-0017-control` rejudged using an additional category for an isolated, unfinished opening. The release automatically preserves this rubric assignment (recorded in [`config/content-prompts.json`](config/content-prompts.json)) and logs prompt checksums in each sample's `judge_request.json`.

[Update in 2026.12.14] **Judge model**: The paper uses DeepSeek-V4.1-Flash-1017 for both content and behavior evaluation. We recommend using the pinned checkpoint via [Alibaba Cloud Model Studio](https://help.aliyun.com/zh/model-studio/deepseek-v4-1-flash) (Beijing).

```bash
# Realtime model
export DASHSCOPE_API_KEY="your-api-key"
export BAILIAN_SPACE_ID="your-workspace-id"

# Judge model
export JUDGE_MODEL="deepseek-v4.1-flash-1017"
export JUDGE_BASE_URL="https://${BAILIAN_SPACE_ID}.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
export EVAL_JUDGE_API_KEY="${DASHSCOPE_API_KEY}"
```

Other OpenAI-compatible judge endpoints are also supported.


<br>

## 📂 Outputs & Review

After a run finishes, open **`RESULTS.md`** for summary tables or **`review.html`** in a browser to listen to paired WAVs alongside their transcripts, labels, and timing evidence (`review.html` reads WAV paths relative to its location). Run `python run.py --help` to see all available CLI options.

| Path | Contents |
| :--- | :--- |
| `run_config.json` | Effective client parameters, observation policy, and source hashes |
| `scores.json` | Per-sample grades, BCR components, latency, and judge configuration |
| `results.json` | Aggregate metrics, scenario/subtype breakdowns, confidence intervals, and coverage |
| `review.csv`, `review.json` | Per-sample exports for downstream analysis and review |
| `<scenario>/<sample>/audio/` | `input.wav` (original), `response.wav` (assistant track for ASR), `combine.wav` (stereo) |
| `<scenario>/<sample>/` | Session request/confirmation, packet timeline, transcript, and judge evidence |
| `audits/` | Recording integrity, ASR bindings, and judge diagnostics |

<br>

## 📝 Citation

If you find HalluFDB useful in your research, please consider citing:

```bibtex
@article{zhang2026hallufdb,
  title={HalluFDB: Benchmarking Hallucinations and Interactive Behavior in Full-Duplex Models},
  author={Zhang, Zhisheng and Zhang, Qinglin and Deng, Chong and Cai, Shengbo and Zhan, Zewen and Luo, Dan and Chen, Qian and Li, Xiangang and Wu, Zhiyong},
  journal={arXiv preprint arXiv:2612.08536},
  year={2026}
}
```

<br>

## 🙏 Acknowledgments

We thank the authors of the following datasets and the Freesound contributors who shared their recordings:

- **FSD50K** — Labeled Freesound clips for audible control sounds and short monitoring events (e.g., doorbell ringing). [[Zenodo](https://zenodo.org/records/4060432)]
- **Audio Hallucination Attacks (AHA)** — AHA-Eval recordings and adapted paired implicit questions testing absent-sound hallucination. [[Hugging Face](https://huggingface.co/datasets/aseth125/audio-hallucination-attack)]
- **HalluAudio** — Recordings testing narration vs. audible events (`ACO-02`) and sound count, order, duration, and overlap (`ACO-04`). [[Hugging Face](https://huggingface.co/datasets/zhaozhao09/HalluAudio)]
- **Llama-Questions** — 50 English `INT-01` masked/clean pairs, 10 English `INT-03` noisy pairs (mixed with WHAM!), and 10 Chinese `INT-03` synthesized Mandarin pairs. [[Original LLAMA1 Test Set](https://github.com/google-research-datasets/LLAMA1-Test-Set)] · [[Hugging Face](https://huggingface.co/datasets/fixie-ai/llama-questions)]
- **WHAM!** — Ambient test-split recordings mixed with spoken questions in `INT-03` background-noise trials (continuing through the 30-second response window). [[Project Page](http://wham.whisper.ai/)]

<br>

## 📄 License

HalluFDB releases its evaluation code under the [MIT License](LICENSE).

Third-party datasets were used solely for this study and remain governed by the license terms of their respective providers. Please review and comply with those terms before using any third-party material.
