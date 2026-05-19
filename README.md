# nla-knowledge-pricing

Reproduces a small experiment in using Anthropic's
[Natural Language Autoencoders](https://www.anthropic.com/research/natural-language-autoencoders)
(NLA) as a measurement primitive for knowledge-pricing protocols.

Companion code for the post **The Activation Test: How Reading an LLM's Mind Reframed
My Approach to Pricing Knowledge** (see `ARTICLE.md`).

## TL;DR

The natural way to use NLA for "scoring how much real knowledge a document
contains" — reconstruction cosine similarity — turns out to be **inversely**
correlated with specificity: marketing copy reconstructs *better* than
oncology research, because it is in-distribution for the AV's FineWeb-heavy
training data. The actual usable primitive is the *content vocabulary* the AV
emits in its explanations — a model-derived topic fingerprint that separates
expertise from filler cleanly.

This repo reproduces the finding on 2×24 GB consumer GPUs in under 30 minutes.

## What's here

| File | Role |
|---|---|
| `corpus.py` | 24 length-matched documents across 4 categories (specific knowledge / dense technical / marketing filler / plausible waffle) |
| `extract.py` | Sample layer-20 activations from Qwen-2.5-7B over the corpus → `activations.parquet` |
| `roundtrip.py` | Run AV → text → AR → reconstructed vector on each activation → `results.json` |
| `analyze.py` | Text-level fingerprint analysis on the explanations → tables |
| `nla_inference.py` | Vendored from [kitft/natural_language_autoencoders](https://github.com/kitft/natural_language_autoencoders) (Apache-2.0, see `NOTICE.md`) |
| `results/results.json` | My run's output, included for reference |

## Setup

```bash
git clone <this repo>
cd nla-knowledge-pricing

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the three checkpoints (~40 GB total):

```bash
mkdir -p ckpts
export HF_HUB_ENABLE_HF_TRANSFER=1
hf download Qwen/Qwen2.5-7B-Instruct      --local-dir ckpts/qwen-base
hf download kitft/nla-qwen2.5-7b-L20-av   --local-dir ckpts/nla-av
hf download kitft/nla-qwen2.5-7b-L20-ar   --local-dir ckpts/nla-ar
```

## Run

```bash
# 1) Extract layer-20 activations across the 24-item corpus
#    Uses base Qwen on GPU 0, ~5 min, ~15 GB VRAM
python extract.py --base ckpts/qwen-base --layer 20 --out activations.parquet

# 2) Round-trip: AV verbalises each activation, AR reconstructs, score cos
#    AV on GPU 0 (~15 GB), AR on GPU 1 (~11 GB), ~8 min for 144 activations
python roundtrip.py --av ckpts/nla-av --ar ckpts/nla-ar \
    --parquet activations.parquet --out results.json

# 3) Text-level fingerprint analysis on the explanations (CPU, ~1 s)
python analyze.py --results results.json
```

Each step prints a summary table; `roundtrip.py` also writes `results.json`
which `analyze.py` consumes.

## Results from my run

`results/results.json` contains the per-asset and per-category outputs from
the run described in the article. Headline numbers:

| Category | Mean reconstruction cos | Above noise floor (0.36) |
|---|---|---|
| Marketing filler | **0.914** | 0.551 |
| Empty waffle | **0.917** | 0.554 |
| Specific expert claims | 0.869 | 0.506 |
| Dense technical | 0.844 | 0.481 |

Filler reconstructs *better* than specific knowledge, which is the
counterintuitive observation that drives the rest of the analysis. See the
article for the qualitative reading of the explanation content tokens, which
*does* separate the categories cleanly.

## Hardware

Tested on 2× RTX 3090 (48 GB total VRAM, Ubuntu, driver 595/CUDA 13.2).
Works on any 2× 24 GB+ NVIDIA setup. Single-GPU is feasible if you swap the
AV out before loading the AR.

If `flashinfer` or `tvm_ffi` JIT compilation gives you trouble, this script
deliberately uses `model.generate(inputs_embeds=...)` directly and avoids the
SGLang serving path altogether — no `nvcc`, `ninja`, or `CUDA_HOME` setup
required.

## License

This repository is Apache-2.0. `nla_inference.py` is unmodified from the
upstream repo and inherits its Apache-2.0 license; see `NOTICE.md`.
