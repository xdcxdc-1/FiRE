# FiRE · First-Token Residual Expansion

**Unlocking the Power of the First Token: Residual Query Expansion for KV Cache Compression**

FiRE uses the first prediction after prefill to estimate which prompt entries will matter during decoding. A single causal pass computes the first decoding query and 31 additional queries from position-specific residuals. A calibrated ranker selects prompt KV entries per query head. The probe cache is discarded before generation.

## Experiment records

This initial release documents the 32-probe experiments. Training and inference implementations, model weights, raw prompts and per-example predictions are not included.

- [mistral.json](mistral.json) and [llama.json](llama.json) record training settings, the epoch used for evaluation, calibration splits, fitted coefficients and decoding settings.
- [longbench.csv](longbench.csv) reports task scores for all six FiRE runs. Each run covers 3,750 examples. Avg16 is the equally weighted mean of the 16 official task scores.
- [requirements.txt](requirements.txt) lists dependencies recorded on the RTX 5090 D, plus two unpinned imports used by the reference scripts.

| Backbone | B = 128 | B = 256 | B = 512 |
| --- | ---: | ---: | ---: |
| Mistral-7B-Instruct-v0.3 | 45.94 | 46.64 | 47.25 |
| Llama-3.1-8B-Instruct | 38.02 | 38.70 | 39.32 |

B counts prompt positions per query head per layer. The ranker fitted at B = 128 is reused across budgets. The first two ranker features use pooled mean attention, and the next two use pooled first-query attention. The last two encode normalized position and a constant.

## Check the records

From the repository root, run the following with Python 3.10 or later. The check uses the standard library and needs no GPU. It verifies settings and recomputes Avg16 from the included scores. It does not run model inference.

```bash
python3 verify.py
```

## GPU environment

To prepare a fresh Linux environment with a compatible NVIDIA driver and CUDA 12.8 toolkit, install PyTorch before building FlashAttention. These commands describe the intended setup. A clean GPU installation has not been validated with this snapshot.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja psutil
python -m pip install torch==2.7.1+cu128 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
```

The training teacher uses greedy decoding and skips continuations that end before 32 steps. Four epochs were logged. The reported results use the third checkpoint. LongBench uses task-specific generation limits, separate from the training teacher's generation settings.
