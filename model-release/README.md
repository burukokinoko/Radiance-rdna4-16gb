---
license: apache-2.0
base_model:
  - meta-models/Muse-Glimmer-1.5-30B
  - meta-models/Muse-Glimmer-1.5-30B-assistant
base_model_relation: quantized
library_name: radiance
pipeline_tag: image-text-to-text
tags:
  - radiance
  - rdna4
  - amd
  - rocm
  - iqr
  - gptq
  - dflash2
  - quantized
  - 16gb-vram
  - muse-glimmer
---

# Muse Glimmer 1.5 30B — Calibrated IQ4R-S-V4 + 5-bit `lm_head` + DFlash2 (`.rad`)

> **AI-Assisted Development Notice**: The quantization recipe, calibration workflow, engine optimizations, evaluation scripts, and model card for this release were primarily developed using AI coding agents without a comprehensive manual human code audit, and verified through automated tests, benchmarks, and practical testing on AMD RDNA4 hardware.

This repository distributes a single calibrated **Radiance (`.rad`)** container of **Muse Glimmer 1.5 30B** with its **DFlash2** speculative drafter (`Muse-Glimmer-1.5-30B-assistant`) and **int8 vision tower**, specifically tuned to run at **up to 256K–512K context on 16 GB AMD RDNA4 GPUs** (`RX 9060 XT` / `RX 9070` / `RX 9070 XT`) as well as 32 GB RDNA4 GPUs (`Radeon AI PRO R9700`) while keeping output degradation minimal compared to the unquantized BF16 model across our 8K KLD and 18-task benchmarks.

- **Engine repository**: [`radiance-16gb` (`burukokinoko/Radiance-rdna4-16gb`)](https://github.com/burukokinoko/Radiance-rdna4-16gb) (a 16 GB AMD RDNA4-focused fork of [`StillDeadcode/radiance v2.12.1`](https://codeberg.org/StillDeadcode/radiance) with `i6r`/`i4r` rotated KV cache and 16 GB VRAM optimizations).
- **Base models**:
  - Trunk & Vision Tower: [`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0 + Meta `USAGE_POLICY.md`)
  - DFlash2 Drafter: [`meta-models/Muse-Glimmer-1.5-30B-assistant`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) (Apache-2.0 + Meta `USAGE_POLICY.md`)

## Artifact Summary

| Item | Value |
|---|---|
| File | `muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad` |
| Size | `17,358,608,384` bytes (`16.17 GiB`) |
| SHA-256 | `f5c00f49829f1271f71568ba0bc4646c81c59d889b41dc9c5054007661048049` (see `SHA256SUMS`) |
| Trunk Quantization | Calibrated GPTQ + TCQ (`IQ4R-S-V4`, 4-bit attention / 3-bit FFN with FWHT-128, 4-site Hessians across all 52 layers on an 80K-token corpus) |
| `lm_head` (`output.weight`) | 5-bit non-uniform table-coded IQR (`group=128`, `scale=bf16`) |
| Token Embedding | Unquantized BF16 (placed in pinned host RAM, `2.50 GiB`) |
| DFlash2 Drafter | 3-bit TCQ trunk (`u3`) + 2-bit `dflash.draft_head.weight` (`361 MiB`, skippable via `draft-share-head: "on"` on 16 GB GPUs) |
| Vision Tower | `int8` (`group=128`, `scale=bf16`, supports `--vision-tower-placement ram` for 16 GB VRAM) |
| Chat Template | Radiance-compatible fixed Jinja template **already embedded** inside the `.rad` container |

One `.rad` file serves both **16 GB GPUs** (`draft-share-head: "on"`, `vision-tower-placement: ram`, `i6r`/`i4r` KV) and **32 GB GPUs** (`draft-share-head: "off"`, full `i6r` 512K KV).

## Quality Benchmarks (vs. Unquantized 56 GB BF16)

All evaluations and runtime checks were verified only on **Ubuntu 24.04 LTS / ROCm 10.0** with an **AMD Radeon AI PRO R9700 (`gfx1201`)**, using `--gpu-memory-mib` (`14848` / `14336 MiB`) to enforce hard 16 GB VRAM caps for the 16 GB presets.

### 1. 8K Long-Context Distribution Fidelity (14,993 Scored Positions vs. Unquantized BF16, `kld-top=256`)

Evaluated with `format=radiance-kld-top-1` and `kld-top=256` (top-256 tail-lumped KL lower bound; see `radiance/docs/TOOLS.md`) on a fixed 3-document pre-release internal 8K corpus (`corpus_fnv1a64=1374c310bfda9d67`, 14,996 input tokens / 14,993 scored positions: Japanese `4,405` scored positions [`4,406` tok], C++ `3,456` scored positions [`3,457` tok], Mixed `7,132` scored positions [`7,133` tok] — 3.5x beyond the 2,048 sliding window so all 13 full-attention layers exercise KV cache quantization directly). Because that internal pre-release corpus is not redistributed, exact reproduction on the identical input is not possible; use `tools/bench_kld.py --corpus <file.jsonl>` in `radiance-16gb` for fixed-corpus A/B comparisons:

| Configuration | Radiance VRAM | Mean KLD ↓ | P99 KLD ↓ | Top-1 Match ↑ | PPL (Ref `4.9252`) |
|---|---:|---:|---:|---:|---:|
| **Unquantized BF16 (`bf16` KV)** | `30.60 GiB` + RAM | `0.00000` | `0.000` | `100.00%` | `4.9252` (`1.0000`) |
| **This `.rad` + `bf16` KV** *(weights only)* | — | `0.01537` | `0.167` | `95.20%` | `4.9410` (`1.0032`) |
| **This `.rad` + `i6r` KV (`muse-i6r-256k`)** | `13.27 GiB` | **`0.01677`** | **`0.159`** | **`95.05%`** | **`4.9291` (`1.0008`)** |
| **This `.rad` + `i4r` KV (`muse-i4r-256k`)** | **`12.83 GiB`** | **`0.03447`** | **`0.322`** | **`92.99%`** | **`5.0192` (`1.0191`)** |

### 2. Automated 18-Task Practical Benchmark (6 Categories, `temperature=0`, 16 GB Hard Cap)

Every task was graded automatically (real Python unit tests, SQLite3 execution, strict JSON/arithmetic validation, OpenAI `tool_calls`, Japanese 6-constraint & technical translation, and 4K/32K/120K multi-needle retrieval):

| Configuration | Radiance VRAM | Score | 15 Non-Long Tasks Time (`tok/s`) | Notes |
|---|---:|---:|---:|---|
| **`muse-i6r-256k` (`i6r`, cap 14.5G)** | `13.23 GiB` | **18/18 (100%)** | **`72.2 s`** (`170.2 t/s`) | 100% on first pass; byte-identical to BF16 on `json_invoice` & `long_4k` |
| **`muse-i4r-256k` (`i4r`, cap 14.0G)** | **`12.81 GiB`** | **18/18 (100%)** | `73.6 s` (`167.0 t/s`) | 100% on first pass; byte-identical to BF16 on `json_invoice` & `long_4k` |
| **Unquantized BF16** *(4-task spot check)* | `30.60 GiB` + RAM | 4/4 (100%) | `~1.05 t/s` *(offloaded)* | Reference oracle (`json_invoice`, `tool_nested`, `ja_tech_trans`, `long_4k`) |

## VRAM Footprint & Speed on 16 GB RDNA4 (with `radiance-16gb`)

| Preset | Context | KV | DFlash2 | Radiance VRAM | Total GPU (incl. `0.84 GiB` GUI) |
|---|---:|:---:|:---:|---:|---:|
| `muse-i4r-256k` | 256K | `i4r` | ON (`draft-share-head: on`) | **`12.83 GiB`** | **`13.68 GiB`** |
| `muse-i6r-256k` | 256K | `i6r` | ON (`draft-share-head: on`) | **`13.27 GiB`** | **`14.11 GiB`** |
| `muse-i4r-512k` | 512K | `i4r` | ON (`draft-share-head: on`) | **`13.67 GiB`** | **`14.52 GiB`** |
| `muse-i4r-512k-d0` | 512K | `i4r` | OFF | **`12.54 GiB`** | **`13.38 GiB`** |

Measured Prefill & Decode throughput on R9700 (`gfx1201`) under a 16 GB hard VRAM cap (`max-num-batched-tokens: 1024`, `temperature=0`, cold prompt):

| Configuration | Radiance VRAM | Short Decode | 32K (`31,224` tok) Prefill / Decode | 128K (`132,933` tok) Prefill / Decode |
|---|---:|---:|---:|---:|
| `i6r` 256K (`draft-share-head: off`, cap 14.5G) | `13.54 GiB` | `122.0 tok/s` | **`2,162 tok/s`** (`14.44 s`) / **`116.7 tok/s`** | **`1,647 tok/s`** (`80.72 s`) / **`88.7 tok/s`** |
| `i6r` 256K (`draft-share-head: on`, cap 14.0G) | `13.00 GiB` | `102.3 tok/s` | **`2,094 tok/s`** (`14.91 s`) / **`109.6 tok/s`** | **`1,650 tok/s`** (`80.58 s`) / **`89.6 tok/s`** |
| `i4r` 256K (`draft-share-head: on`, cap 14.0G) | **`12.83 GiB`** | `116.0 tok/s` | **`2,108 tok/s`** (`14.81 s`) / **`104.6 tok/s`** | **`1,669 tok/s`** (`79.64 s`) / **`94.7 tok/s`** |

Image input TTFT with `vision-tower-placement: ram` (`int8` vision weights `1.82 GiB` streamed over PCIe, saving `1.84 GiB` VRAM vs. `vram`, steady-state on R9700):
- `512 × 512` (`521` tok): **`452 ms`** (`+87 ms` vs. `vram`)
- `1024 × 1024` (`1,184` tok): **`973 ms`** (`+147 ms` vs. `vram`)
- `1920 × 1080` (`1,168` tok): **`972 ms`** (`+146 ms` vs. `vram`)

## Usage

Requires **[`radiance-16gb` (`burukokinoko/Radiance-rdna4-16gb`)](https://github.com/burukokinoko/Radiance-rdna4-16gb)** (or a Radiance build containing the Muse Glimmer 1.5 `i6r`/`i4r` KV kernels and `draft-share-head` option):

```bash
# Download the .rad model and SHA256SUMS into the default auto-discovery directory
uvx --from huggingface_hub hf download \
  kawa61162240/Muse-Glimmer-1.5-30B-IQ4R-radiance-16gb \
  muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad SHA256SUMS \
  --local-dir ~/.local/share/radiance/rad/muse-glimmer-1.5

# Verify checksum
(cd ~/.local/share/radiance/rad/muse-glimmer-1.5 && sha256sum -c SHA256SUMS)

# Launch with radiance-16gb (native ROCm)
./run.sh muse-i4r-256k
# Or near-BF16 accuracy 256K i6r preset:
./run.sh muse-i6r-256k
```

## Reproducing From Unquantized Weights

The exact quantization recipe is included in `museglimmer-1.5-30b-iq4r-s-v4-lm5-df2.recipe`:

```bash
CALIB=/path/to/calib_grams rad-convert /path/to/Muse-Glimmer-1.5-30B \
  --draft-model /path/to/Muse-Glimmer-1.5-30B-assistant \
  --recipe museglimmer-1.5-30b-iq4r-s-v4-lm5-df2.recipe \
  --set quantization_config.quant_method=compressed-tensors \
  --tokenizer /path/to/Muse-Glimmer-1.5-30B/tokenizer.json \
  --chat-template /path/to/muse-glimmer-1.5-chat-template.jinja \
  --max-ctx 262144 --gpus 0 \
  -o muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad
```

## License & Usage Policy

This quantized derivative is released under the **Apache License 2.0** (`LICENSE`), inheriting the license of `meta-models/Muse-Glimmer-1.5-30B` and `meta-models/Muse-Glimmer-1.5-30B-assistant`. Use of this model is also governed by Meta's **Muse Glimmer Usage Policy** (`USAGE_POLICY.md`).
