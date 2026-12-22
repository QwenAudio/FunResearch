<div align="center">

<h1>🎙️ ExpCritic: A Human-Aligned Judge Model for Speech Expressiveness via Bidirectional Synthetic Preference Augmentation</h1>

<p>
  <strong>Runchuan Ye</strong><sup>1*</sup> ·
  <strong>Weiqin Li</strong><sup>2</sup> ·
  <strong>Haoxu Wang</strong><sup>2</sup> ·
  <strong>Bajian Xiang</strong><sup>2</sup> ·
  <strong>Jiawei Jin</strong><sup>2</sup> ·
  <strong>Cheng Wen</strong><sup>2</sup> ·
  <strong>Han Zhao</strong><sup>2</sup> ·
  <strong>Xiangang Li</strong><sup>2</sup> ·
  <strong>Zhiyong Wu</strong><sup>1,‡</sup>
</p>

<p>
  <sub>
    <sup>1</sup> Shenzhen International Graduate School, Tsinghua University &nbsp;·&nbsp;
    <sup>2</sup> Alibaba Token Foundry, Alibaba Group &nbsp;·&nbsp;
    <sup>‡</sup> Corresponding author
    <br>
    <sup>*</sup> Work conducted when the first author was an intern at Alibaba Token Foundry, Alibaba Group.
  </sub>
</p>

<!-- TODO: Fill in the arXiv and Hugging Face model URLs when public -->
<p>
  <a href="">
    <img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv paper">
  </a>
  <a href="https://huggingface.co/expcritic/ExpCritic">
    <img src="https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?style=flat-square&logo=huggingface&logoColor=FFD21E" alt="Hugging Face model">
  </a>
  <a href="https://expcritic.github.io/ExpCritic-demo/">
    <img src="https://img.shields.io/badge/Audio-Demo-2563eb?style=flat-square&logo=googlechrome&logoColor=white" alt="Audio Demo">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-10b981?style=flat-square" alt="MIT License">
  </a>
</p>

<p>
  <a href="#-overview">Overview</a> &nbsp;•&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;•&nbsp;
  <a href="#-usage">Usage</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a> &nbsp;•&nbsp;
  <a href="#-acknowledgments">Acknowledgments</a>
</p>

</div>

<br>

## 🌟 Overview

**ExpCritic** scores the expressiveness of a speech recording for a given target text. Built on `MiMo-Audio-7B-Instruct` with a LoRA adapter and a linear reward head, it is trained via pairwise preference modeling using hybrid supervision that combines human annotations with bidirectionally synthesized preference pairs.

ExpCritic evaluates overall speech expressiveness across two dimensions:
- **Prosodic Richness**: whether changes in pitch, tone, pace, and volume, together with well-placed emphasis and pauses, well convey the speaker's attitude and intent. More vivid and varied expression is better than flat, mechanical delivery.
- **Emotion Engagement**: whether the delivery conveys emotion strongly and clearly enough to engage the listener. More engaging emotional expression is better.

<p align="center">
  <img src="assets/main_fig.png" width="90%" alt="ExpCritic overview diagram showing hybrid preference supervision, pairwise judge training, and CosyVoice 3 GRPO post-training.">
  <br>
  <sub><em>Overview of ExpCritic: (a) hybrid preference supervision combining human-annotated and bidirectional synthetic pairs, (b) pairwise training of the expressiveness judge, and (c) deployment alongside the content reward in CosyVoice 3 GRPO post-training.</em></sub>
</p>

> **📌 Note**
> - A higher raw score indicates stronger expressiveness under this model. Scores are intended for relative comparison, ranking, and RL reward signals.
> - This repository provides inference code; training code is not included.

<br>

## 🚀 Quick Start

### 1. Environment Setup

ExpCritic inference requires **Linux x86_64**, **Python 3.10**, **CUDA 12.4**, and an **NVIDIA GPU with `bfloat16` support**. Create a Conda environment and install the pinned dependencies:

```bash
conda create --override-channels -c conda-forge -n expcritic python=3.10 pip -y
conda activate expcritic
pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl'
pip install --no-build-isolation -r requirements.txt
```

### 2. Download Weights

The required MiMo inference modules are bundled in `third_party/mimo_audio/`. Download the official base model and audio tokenizer checkpoints, followed by the ExpCritic LoRA adapter and reward head, and verify checksums:

```bash
hf download XiaomiMiMo/MiMo-Audio-7B-Instruct \
  --revision c359441c22c2a1c74be5f99a91e83392680e9cc8 \
  --local-dir models/MiMo-Audio-7B-Instruct

hf download XiaomiMiMo/MiMo-Audio-Tokenizer \
  --revision 5df9914f72d3acda1320d7fecde7d91622edb0c1 \
  --local-dir models/MiMo-Audio-Tokenizer

hf download expcritic/ExpCritic --local-dir weights/ExpCritic
cd weights/ExpCritic && sha256sum -c SHA256SUMS && cd ../..
```

| Component | Repository | Default Local Path |
| :--- | :--- | :--- |
| **Base Backbone** | `XiaomiMiMo/MiMo-Audio-7B-Instruct` | `models/MiMo-Audio-7B-Instruct` |
| **Audio Tokenizer** | `XiaomiMiMo/MiMo-Audio-Tokenizer` | `models/MiMo-Audio-Tokenizer` |
| **ExpCritic Adapter & Head** | `expcritic/ExpCritic` | `weights/ExpCritic` |

<br>

## 💻 Usage

### 1. Score a Single Recording (CLI)

```bash
python inference.py \
  --audio path/to/audio.wav \
  --text "The words spoken in the recording."
```

The command prints one raw floating-point score to `stdout`, such as `3.14`.

### 2. Score a Batch (JSONL)

From the repository root, score the three recordings in [assets/examples.jsonl](assets/examples.jsonl) together or one at a time. Each command prints one raw score per line in input order (values may vary slightly with hardware and batch size):

```bash
$ python inference.py --input-jsonl assets/examples.jsonl --batch-size 3
-1.3383229970932007
-0.0895209014415741
4.8480916023254395

$ python inference.py --input-jsonl assets/examples.jsonl --batch-size 1
-1.396072268486023
-0.01513819582760334
4.70888090133667
```
---
For your own recordings, place one `audio` and `text` pair on each line of a JSONL file:

```json
{"audio": "path/to/first.wav", "text": "First target text."}
{"audio": "path/to/second.wav", "text": "Second target text."}
```

Run batch inference:

```bash
python inference.py --input-jsonl examples.jsonl --batch-size 4
```

The model scores up to `--batch-size` recordings in one forward pass. Relative audio paths are resolved from the JSONL file's directory.

### 3. Python API

Reuse a single loaded model instance directly in Python:

```python
from inference import ExpCritic

model = ExpCritic()
one = model.score("audio.wav", "Target text")
many = model.score_batch([
    ("first.wav", "First text"),
    ("second.wav", "Second text"),
])
```

<details>
<summary><b>🔧 CLI Options & Input Notes</b></summary>

<br>

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--audio` | — | Path to a single input audio file (requires `--text`). |
| `--text` | — | Target transcript spoken in `--audio`. |
| `--input-jsonl` | — | Path to a JSONL file of `{"audio": ..., "text": ...}` pairs. |
| `--batch-size` | `4` | Maximum number of recordings per model forward pass. |
| `--base` | `models/MiMo-Audio-7B-Instruct` | Local directory of the MiMo base model. |
| `--tokenizer` | `models/MiMo-Audio-Tokenizer` | Local directory of the MiMo audio tokenizer. |
| `--weights` | `weights/ExpCritic` | Local directory of the ExpCritic LoRA adapter and reward head. |

- **Audio preprocessing**: Input audio may be mono or stereo and is automatically converted to **24 kHz mono** before tokenization.
- **Text input**: Target text should be the transcript paired with the input audio.

</details>

## 📝 Citation

<!-- TODO: Fill in BibTeX after public release -->
```bibtex
Coming soon.
```

<br>

## 🙏 Acknowledgments

- **MiMo-Audio** — ExpCritic is fine-tuned on [XiaomiMiMo/MiMo-Audio](https://github.com/XiaomiMiMo/MiMo-Audio/tree/380cb0379276b2c57f0c4d59d02c7f3e441e417c) under the Apache-2.0 license.
- **FlashAttention** — Provided by [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) under the BSD-3-Clause license.

<br>

## 🔬 Research-Only Use

All resources used in this study, including but not limited to external datasets, pretrained models, evaluation benchmarks, and internal speech collections (such as Emolia and SpeechJudge-BTRM), were employed exclusively for non-commercial research purposes within the scope of this work, spanning preference data construction, model training, reward modeling, and evaluation. Neither these resources nor any derived artifacts produced in our experiments, including synthetic data and model checkpoints, have been used outside this study, such as in commercial product development, production deployment, or commercial services.

## 📄 License

- **ExpCritic's own inference code**: Licensed under the [MIT License](LICENSE).
- **Bundled third-party code (`third_party/mimo_audio/`)**: Remains subject to the [Apache-2.0 License](https://github.com/XiaomiMiMo/MiMo-Audio/tree/380cb0379276b2c57f0c4d59d02c7f3e441e417c).
- **Model weights and audio demos**: Released for non-commercial research purposes only.
