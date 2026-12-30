# radiance-16gb

**English** | [日本語](README.ja.md)

A fork of **[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) `v2.12.1`** (`60883f884313`) focused on running large LLMs and VLMs comfortably on **16 GB AMD RDNA4 GPUs** (`RX 9060 XT` `gfx1200` / `RX 9070` & `RX 9070 XT` `gfx1201`) while keeping output degradation minimal.

> **AI-Assisted Development Notice**  
> The HIP/C++ kernel and runtime optimizations, quantization recipes, scripts, benchmark harnesses, and documentation in this repository were primarily developed using **AI coding agents**. They have not undergone a comprehensive manual human code audit; verification relies on automated test suites, benchmarks, and practical testing on AMD RDNA4 hardware.

## Scope & Supported Models

`radiance-16gb` focuses on practical **16 GB VRAM** optimizations for AMD RDNA4 — combining engine-wide VRAM reductions (bounded prefill scratch, RAM placement for cold tables, rotated KV caches) with model-specific presets and verified quantization recipes. Additional 16 GB-tuned models and presets may be added as they are validated.

| Model | Quantization / Features | Context | Radiance VRAM | Status |
|---|---|---:|---:|---|
| **Muse Glimmer 1.5 30B** | `IQ4R-S-V4 + 5-bit IQR lm_head + int8 vision + DFlash2` | 256K–512K | `12.54–13.67 GiB` | **Verified** (`muse-*` presets) |

---

## Quick Start

### 1. Download a Quantized `.rad` Model

For Muse Glimmer 1.5 30B, download `muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad` (`16.17 GiB`) from Hugging Face ([`kawa61162240/Muse-Glimmer-1.5-30B-IQ4R-radiance-16gb`](https://huggingface.co/kawa61162240/Muse-Glimmer-1.5-30B-IQ4R-radiance-16gb)) — or convert it yourself with `radiance/data/recipes/museglimmer-1.5-30b-iq4r-s-v4-lm5-df2.recipe` (see [`model-release/README.md`](model-release/README.md)):

```bash
# Download into the default auto-discovery path (or pass MODEL_PATH=/path/to/file.rad)
SUMS="$PWD/model-release/SHA256SUMS"
uvx --from huggingface_hub hf download \
  kawa61162240/Muse-Glimmer-1.5-30B-IQ4R-radiance-16gb \
  muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad \
  --local-dir ~/.local/share/radiance/rad/muse-glimmer-1.5
(cd ~/.local/share/radiance/rad/muse-glimmer-1.5 && sha256sum -c "$SUMS")
```

### 2. Native ROCm (Default)

**Prerequisites**: Linux with AMD ROCm (RDNA4 support, e.g., ROCm 6.4+ / 7.x; **verified only on Ubuntu 24.04 LTS / ROCm 10.0**), `cmake >= 3.21`, `ninja`, `gcc`/`g++` (C++20), `python3` + `pyyaml`, and optional FFmpeg dev headers (`libavformat-dev libavcodec-dev libswscale-dev libswresample-dev`) for image/video inputs.

```bash
# Static check of scripts and configs
./tools/check.sh

# Configure and build (auto-detects your attached RDNA4 GPU by default)
./tools/build.sh configure
./tools/build.sh

# Or target RX 9060 XT (gfx1200) / both RDNA4 targets explicitly:
# GPU_TARGETS=gfx1200 ./tools/build.sh configure
# GPU_TARGETS="gfx1200;gfx1201" ./tools/build.sh configure

# Run 14 CTest suites (--no-tests=error) + focused r4d_selftest GPU kernel checks
./tools/test.sh
# Run the full ~15-minute r4d_selftest GPU suite as well:
# ./tools/test.sh --full-gpu

# Start the OpenAI-compatible server on http://127.0.0.1:8071/v1
./run.sh muse-i4r-256k          # Desktop-friendly 16 GB preset (12.83 GiB Radiance VRAM)
# ./run.sh muse-i6r-256k        # Near-BF16 accuracy 256K preset (13.27 GiB Radiance VRAM)
# ./run.sh muse-i4r-512k        # 512K long-context preset (13.67 GiB Radiance VRAM)
# ./run.sh muse-i4r-512k-d0     # Minimum VRAM preset, DFlash2 OFF (12.54 GiB Radiance VRAM)

# To use a different port (default: 8071):
# PORT=8080 ./run.sh muse-i4r-256k

# Run the full end-to-end smoke suite (math, 4.7K prefix reuse, tool calling, video)
./tools/smoke.sh muse-i4r-256k
```

Useful environment variables for `./run.sh`:
- `PORT=8080`: Override the listening port (default: `8071`; you can also change `server.port` permanently in `configs/<preset>.yaml`. Supported by both native ROCm / `USE_DOCKER=1` and `./tools/smoke.sh`).
- `MODEL_PATH=/path/to/model.rad`: Override model location directly.
- `RAD_DIR=/path/to/radiance`: Override the default `$HOME/.local/share/radiance` root.
- `VRAM_CAP_MIB=14336`: Enforce a hard VRAM ceiling (useful for simulating 16 GB on 24/32 GB cards).
- `CHECKPOINT_SLOTS=16` (or `auto`): Override prefix-cache sliding-window checkpoint slots in pinned host RAM (~20–41 MiB/slot, 0 VRAM cost; helpful for subagents or alternating multi-session workloads).
- `BACKGROUND=1`: Run native server in background (manage with `./run.sh logs` and `./run.sh stop`).
- `CHECK=1`: Print resolved model/template paths without starting the server.

### 3. Docker (Optional)

#### Option A: Using a ROCm dev image with `USE_DOCKER=1`

If you prefer building and running via a ROCm dev container (e.g. `rocm/dev-ubuntu-24.04` or a custom ROCm image). Native builds use `radiance/build-hip` and `USE_DOCKER=1` builds into `radiance/build-hip-docker` separately so CMake paths never collide (if upgrading from an older Docker build in `radiance/build-hip`, re-run `USE_DOCKER=1 ./tools/build.sh configure` or pass `BUILD_DIR=build-hip`):

```bash
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 GPU_TARGETS="gfx1200;gfx1201" ./tools/build.sh configure
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 JOBS=8 ./tools/build.sh
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 ./tools/test.sh

# Launch detached container & test (add PORT=8080 to change the listening port)
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 ./run.sh muse-i4r-256k
USE_DOCKER=1 ./run.sh logs
USE_DOCKER=1 ./run.sh stop

# End-to-end smoke with VRAM cap simulation (e.g. on R9700)
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 VRAM_CAP_MIB=14336 MAX_VRAM_GIB=14.0 ./tools/smoke.sh muse-i4r-256k
```

#### Option B: Building a standalone runtime image via upstream `radiance/Dockerfile`

```bash
docker buildx build -f radiance/Dockerfile \
  --build-arg GPU_TARGETS="gfx1200;gfx1201" \
  --build-arg JOBS=8 \
  -t radiance-16gb:latest \
  radiance
```

---

## Highlights

- **Minimal diff over upstream Radiance**: Based on **`radiance v2.12.1`**, modifying only the 42 engine files required for 16 GB VRAM reductions, `i6r`/`i4r` rotated KV cache, and Muse Glimmer 1.5 RDNA4 acceleration.
- **`-2.01 GiB` VRAM reduction on Muse Glimmer 1.5 30B** (same quantized `.rad` model, 256K `i4r` KV + DFlash2 ON: Radiance VRAM `14.84 → 12.83 GiB` vs. before the VRAM optimizations, keeping output degradation minimal across our benchmarks):
  - **256K `i4r` + DFlash2 ON + Vision**: **`12.83 GiB`** Radiance VRAM (`13.68 GiB` total GPU incl. `0.84 GiB` desktop GUI — **`2.32 GiB`** free inside 16 GB).
  - **256K `i6r` (near-BF16 accuracy) + DFlash2 ON + Vision**: **`13.27 GiB`** Radiance VRAM (`14.11 GiB` total GPU with desktop GUI — **`1.89 GiB`** free inside 16 GB).
  - **512K `i4r` + DFlash2 ON + Vision**: **`13.67 GiB`** Radiance VRAM (`14.52 GiB` total GPU with desktop GUI — **`1.48 GiB`** free inside 16 GB).
  - **512K `i4r` + DFlash2 OFF + Vision**: **`12.54 GiB`** Radiance VRAM (`13.38 GiB` total GPU with desktop GUI — **`2.62 GiB`** free inside 16 GB).
- **Near-BF16 fidelity verified against the unquantized 56 GB BF16 model**:
  - 8K long-context KLD (14,993 positions vs. true BF16): **`0.01677`** (`i6r`, Top-1 **`95.05%`**, PPL **`+0.08%`**) and **`0.03447`** (`i4r`, Top-1 **`92.99%`**, PPL `+1.91%`).
  - Automated 18-task benchmark (math/logic, real Python execution, SQLite3/JSON, OpenAI tool calling, Japanese translation, 4K/32K/120K multi-needle): **18/18 (100%)** on the first pass for both **`muse-i6r-256k`** (`13.23 GiB`) and **`muse-i4r-256k`** (`12.81 GiB`).
- **Native ROCm by default, Docker optional**: Build, test, and serve directly on native Linux ROCm (`/opt/rocm`), or opt into Docker with `USE_DOCKER=1` / `radiance/Dockerfile`.

> **Verification Environment Note**  
> Runtime checks and all VRAM, speed, and quality measurements below have been verified only on **Ubuntu 24.04 LTS / ROCm 10.0** with an **AMD Radeon AI PRO R9700 (32 GB, `gfx1201`)**, using Radiance's `--gpu-memory-mib` hard cap (`14336` / `14848` / `15360 MiB`) and live `sysfs` VRAM ceiling assertions (`MAX_VRAM_GIB`). Real-hardware reports on **RX 9060 XT 16 GB (`gfx1200`)**, **RX 9070 / 9070 XT (`gfx1201`)**, other ROCm versions, and other Linux distributions are very welcome!

---

## Optimizations Included

### Engine-Wide 16 GB Optimizations
1. **IQR Prefill Scratch 32 MiB Budget N-Chunking (`-225 MiB`)**
   - `radiance/libr4d/r4d_gemm_iqr.hip`, `r4d_gemm_8a8_prefill.h`
   - Splits `tiled_scratch` / `tiled_launch` along output width `N` to a ~32 MiB budget (`257.46 → 32.18 MiB`), fitting inside RDNA4's on-die Infinity Cache with bit-identical outputs.
2. **DFlash2 Selector Codebooks in Pinned RAM (`-197 MiB`)**
   - `radiance/core/place/planner.cpp`
   - Moves `dflash.sel_pred` / `dflash.sel_succ` (`98.66 MiB` each) into `embedding-placement: ram` with zero decode-speed penalty.
3. **Lazy FFN Buffer Support in `GateQuant`**
   - `radiance/arch/common/rad_linear.h`
   - Allows architectures using fused rotated activation quantization to skip allocating an unused BF16 intermediate buffer (`-156 MiB` on Muse Glimmer 1.5).

### Model-Specific Optimizations (Muse Glimmer 1.5 30B)
4. **Rotated `i6r` & `i4r` KV Cache (`head_dim=128, gqa=16, block_size=16`)**
   - Extends `libr4d`'s signed-Hadamard rotated KV kernels (`r4d_qkv_norm_rope.hip`, `r4d_attn_paged_h128_gqa16.hip`, `r4d_attn_paged_h128_gqa16w.hip`, `r4d_kv_i4r.h`) to full and sliding-window layers (prefill, decode, verify, tree decode, and fused `qkv_norm_rope_kv_store`).
   - Cuts 512K KV VRAM by **24%** (`i6r`: `3.48 → 2.64 GiB`) or **49%** (`i4r`: `3.48 → 1.79 GiB`).
5. **Vision Layer-Group Collision Fix + Lazy FFN Buffer + Declaration Order (`-964 MiB` arena, `-174 MiB` weights)**
   - `radiance/arch/museglimmer/museglimmer.cpp`, `rad_block_museglimmer_vision.h`
   - Fixed a layer-group ID collision where Vision blocks `v.blk.0..4` overlapped DFlash2 (`52..56`) and stayed resident in VRAM (`174 MiB`) even with `--vision-tower-placement ram` (moved Vision to group `57+`).
   - Lazily allocates `b_ffn`, declares Vision after DFlash2, enables `shape_probe_ok = 1`, and fixes `v.pos`/`v.vcrd` probe guards — reducing the device arena from `1,190 → 226 MiB` alongside `max-num-batched-tokens: 1024`.
6. **DFlash2 Target `lm_head` Sharing (`draft-share-head: "on"`, `-361 MiB`)**
   - `radiance/arch/museglimmer/museglimmer.cpp`, `radiance/arch/common/rad_block_dflash2.h`
   - Skips loading the separate 2-bit `dflash.draft_head.weight` (`360.7 MiB`) and shares the trunk's 5-bit `output.weight` (~`+2.7 ms/round` at short context; slightly faster at 128K due to higher draft acceptance). Configurable per preset (`"on"` or `"off"`).
7. **Calibrated `IQ4R-S-V4 + 5-bit IQR lm_head + int8 vision` Recipe & Fixed Chat Template**
   - `radiance/data/recipes/museglimmer-1.5-30b-iq4r-s-v4-lm5-df2.recipe`
   - `radiance/deploy/chat-templates/muse-glimmer-1.5-chat-template.jinja`

---

## Muse Glimmer 1.5 30B — Presets & Benchmarks

### Measured VRAM (R9700 with `VRAM_CAP_MIB` Hard Limits)

Measured with a `0.84 GiB` desktop GUI baseline (`Radiance VRAM` = VRAM used by the Radiance process alone, excluding OS/GUI):

| Preset | Context | KV | DFlash2 | `weights` | `arena+scratch` | `vram_kv` | Radiance VRAM | Total GPU (`sysfs`, incl. GUI) | 16 GB Free (incl. GUI) |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| *(Pre-optimization, same `.rad`)* | 256K | `i4r` | ON | `11.97 GiB` | `1.44 GiB` | `920 MiB` | `14.84 GiB` | `15.75 GiB` | `0.25 GiB` |
| `muse-i4r-256k` | 256K (100%) | `i4r` | ON (`share`) | `11.25 GiB` | `258 MiB` | `920 MiB` | **`12.83 GiB`** | **`13.68 GiB`** | **`2.32 GiB`** |
| `muse-i6r-256k` | 256K (100%) | `i6r` | ON (`share`) | `11.25 GiB` | `258 MiB` | `1.34 GiB`\* | **`13.27 GiB`** | **`14.11 GiB`** | **`1.89 GiB`** |
| `muse-i4r-512k` | 512K (100%) | `i4r` | ON (`share`) | `11.25 GiB` | `258 MiB` | `1.74 GiB` | **`13.67 GiB`** | **`14.52 GiB`** | **`1.48 GiB`** |
| `muse-i4r-512k-d0` | 512K (100%) | `i4r` | OFF | `10.15 GiB` | `229 MiB` | `1.74 GiB` | **`12.54 GiB`** | **`13.38 GiB`** | **`2.62 GiB`** |

\* Under a strict `VRAM_CAP_MIB=14336` (14.0 GiB) ceiling, `muse-i6r-256k` automatically scales `vram_kv` to `1.12 GiB` (`>210K` tokens, `sysfs 13.90 GiB`).

### Prefill & Decode Speed (R9700 `gfx1201` Under 16 GB Hard Cap)

Measured at `max-num-batched-tokens: 1024`, `temperature=0`, DFlash2 `fixed` (`Prefill tok/s = prompt_tokens / TTFT`, cold prompt with zero prefix cache):

| Configuration | Radiance VRAM | Short Decode (`ms/r`, `tok/r`) | 32K (`31,224` tok) Prefill / Decode | 128K (`132,933` tok) Prefill / Decode |
|---|---:|---:|---:|---:|
| `i6r` 256K (`draft-share-head: off`, cap 14.5G) | `13.54 GiB` | `122.0 tok/s` (`32.3 ms`, `3.92`) | **`2,162 tok/s`** (`14.44 s`) / **`116.7 tok/s`** | **`1,647 tok/s`** (`80.72 s`) / **`88.7 tok/s`** |
| `i6r` 256K (`draft-share-head: on`, cap 14.0G) | `13.00 GiB` | `102.3 tok/s` (`35.0 ms`, `3.55`) | **`2,094 tok/s`** (`14.91 s`) / **`109.6 tok/s`** | **`1,650 tok/s`** (`80.58 s`) / **`89.6 tok/s`** |
| `i4r` 256K (`draft-share-head: on`, cap 14.0G) | **`12.83 GiB`** | `116.0 tok/s` (`35.0 ms`, `4.02`) | **`2,108 tok/s`** (`14.81 s`) / **`104.6 tok/s`** | **`1,669 tok/s`** (`79.64 s`) / **`94.7 tok/s`** |

- Prefix-cached follow-up turns reuse the KV cache directly (e.g. ~`1.6 s` TTFT at 128K, ~`0.44 s` at 256K on R9700).

#### Image Input Latency (`vision-tower-placement: ram` vs. `vram`)

Because Radiance streams the `int8`-quantized vision weights (`1.82 GiB`) from pinned host RAM over PCIe overlapped with GPU compute, offloading the vision tower saves **`1.84 GiB`** of VRAM at only ~`0.09–0.15 s` extra TTFT per image (R9700, `muse-i4r-256k`, steady-state / first pass):

| Image Size | Prompt Tokens | `vision: ram` (16 GB cap, `12.71 GiB`) | `vision: vram` (`14.55 GiB`) | RAM Offload Overhead |
|---|---:|---:|---:|---:|
| `512 × 512` | `521` | **`452 ms`** (`509 ms`) | `365 ms` (`371 ms`) | **`+87 ms`** |
| `1024 × 1024` | `1,184` | **`973 ms`** (`979 ms`) | `826 ms` (`827 ms`) | **`+147 ms`** |
| `1920 × 1080` (Full HD) | `1,168` | **`972 ms`** (`972 ms`) | `826 ms` (`814 ms`) | **`+146 ms`** |

### Quality Verification

#### 8K Long-Context Distribution Fidelity vs. Unquantized BF16 (14,993 Scored Positions, `kld-top=256`)

Evaluated against the unquantized 56 GB `meta-models/Muse-Glimmer-1.5-30B` (`bf16` KV) using `format=radiance-kld-top-1`, `kld-top=256` (top-256 tail-lumped KL lower bound; see `radiance/docs/TOOLS.md`), and a fixed 3-document pre-release 8K corpus (`corpus_fnv1a64=1374c310bfda9d67`, 14,996 input tokens / 14,993 scored positions: Japanese 4,405, C++ 3,456, Mixed 7,132 scored positions — 3.5x beyond the 2,048 sliding window). Because that pre-release internal corpus is not redistributed in this repository, exact reproduction on the identical input is not possible; use `tools/bench_kld.py --corpus <file.jsonl>` to pin a fixed corpus for reproducible A/B comparisons:

| Configuration | Radiance VRAM | Mean KLD ↓ | P99 KLD ↓ | Top-1 Match ↑ | PPL (Ref `4.9252`) |
|---|---:|---:|---:|---:|---:|
| **Unquantized BF16 (`bf16` KV)** | `30.60 GiB` + RAM | `0.00000` | `0.000` | `100.00%` | `4.9252` (`1.0000`) |
| `IQ4R-S-V4 + lm5` (`bf16` KV) *(weights only)* | — | `0.01537` | `0.167` | `95.20%` | `4.9410` (`1.0032`) |
| **`muse-i6r-256k` (`i6r` KV)** | `13.27 GiB` | **`0.01677`** | **`0.159`** | **`95.05%`** | **`4.9291` (`1.0008`)** |
| **`muse-i4r-256k` (`i4r` KV)** | **`12.83 GiB`** | **`0.03447`** | **`0.322`** | **`92.99%`** | **`5.0192` (`1.0191`)** |

#### Automated 18-Task Practical Benchmark (`temperature=0`, 6 Categories, 16 GB Hard Cap)

| Configuration | Radiance VRAM | Score | 15 Non-Long Tasks Time (`tok/s`) | Notes |
|---|---:|---:|---:|---|
| **`muse-i6r-256k` (cap 14.5G)** | `13.23 GiB` | **18/18 (100%)** | **`72.2 s`** (`170.2 t/s`) | 100% first pass; byte-identical to BF16 on `json_invoice` & `long_4k` |
| **`muse-i4r-256k` (cap 14.0G)** | **`12.81 GiB`** | **18/18 (100%)** | `73.6 s` (`167.0 t/s`) | 100% first pass; byte-identical to BF16 on `json_invoice` & `long_4k` |
| **Unquantized BF16** *(4-task spot check)* | `30.60 GiB` + RAM | 4/4 (100%) | `~1.05 t/s` *(offloaded)* | Reference oracle (`json_invoice`, `tool_nested`, `ja_tech_trans`, `long_4k`) |

---

## Reproducing Benchmarks

All benchmark harnesses used for the tables above are bundled under [`tools/`](tools/) (Native ROCm by default; prefix with `USE_DOCKER=1 DOCKER_IMAGE=...` for Docker):

```bash
# 1) VRAM budget verification under hard gpu-memory-mib caps, Prefill/Decode speed, and Vision RAM latency
python3 tools/bench_16gb.py vram
python3 tools/bench_16gb.py speed
python3 tools/bench_16gb.py vision              # add --compare-vram on >16 GB cards

# 2) Automated 18-task practical quality benchmark (math, Python exec, SQL/JSON, tool calls, Japanese, 4K/32K/120K)
#    LLM-generated Python execution is disabled by default (--exec-mode skip); opt into isolated Docker execution
#    (--exec-mode docker) to grade the 4 coding tasks safely without executing untrusted code on the host.
python3 tools/bench_quality.py --selftest         # offline positive + negative + safety grader checks
python3 tools/bench_quality.py --preset muse-i6r-256k --exec-mode docker --exec-image python:3.12-slim --out quality_16gb_i6r.json
python3 tools/bench_quality.py --preset muse-i4r-256k --exec-mode docker --exec-image python:3.12-slim --out quality_16gb_i4r.json
# Or target any already-running OpenAI-compatible server (non-code tasks by default):
# python3 tools/bench_quality.py --url http://127.0.0.1:8071

# 3) 8K long-context KL divergence vs. unquantized BF16 (default --kld-top 256 is a KL lower bound;
#    without --corpus a 3-doc corpus is generated from current repo files, so pass --corpus to pin input across revisions)
python3 tools/bench_kld.py --selftest             # offline kld.json & corpus provenance check
python3 tools/bench_kld.py record --model /path/to/Muse-Glimmer-1.5-30B --ref-dir ./kld_ref_8k --layer-offload
# Or pin a fixed corpus JSONL explicitly:
# python3 tools/bench_kld.py record --model /path/to/Muse-Glimmer-1.5-30B --ref-dir ./kld_ref_8k --corpus ./my_corpus_8k.jsonl --layer-offload
python3 tools/bench_kld.py eval --ref-dir ./kld_ref_8k --kv bf16 i6r i4r --out kld8k_summary.json
```

---

## License, Attribution & Model Policy

- **Code**: Distributed under the **Apache License 2.0** ([`LICENSE`](LICENSE)). See [`NOTICE`](NOTICE) and [`radiance/NOTICE`](radiance/NOTICE) for upstream Radiance attribution (`StillDeadcode/radiance v2.12.1`) and a full list of modified files.
- **Model Weights**: Not stored in this repository. Quantized weights remain subject to their original model licenses and usage policies (for Muse Glimmer 1.5, **Apache-2.0** + Meta's **Muse Glimmer Usage Policy**, see [`model-release/USAGE_POLICY.md`](model-release/USAGE_POLICY.md)).
