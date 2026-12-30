# radiance-16gb

[English](README.md) | **日本語**

[StillDeadcode/radiance](https://codeberg.org/StillDeadcode/radiance) `v2.12.1`（`60883f884313`）をベースに、16 GB の AMD RDNA4 GPU（`RX 9060 XT` `gfx1200` / `RX 9070`・`RX 9070 XT` `gfx1201`）で大規模 LLM / VLM を出力劣化を抑えて運用することに特化した派生リポジトリです。

> **AI 支援開発に関する明記**  
> 本リポジトリの HIP/C++ カーネル・ランタイム最適化、量子化レシピ、各種スクリプト、ベンチマーク評価、ドキュメントは主に AI コーディングエージェントを用いて作成しています。人間による網羅的なコード精査は行っておらず、自動テスト・ベンチマークおよび AMD RDNA4 実機での動作確認・実用試用によって検証しています。

## 位置づけと対応モデル

`radiance-16gb` は 16 GB VRAM の AMD RDNA4 環境に特化した Radiance 最適化リポジトリです。エンジン共通の省 VRAM 最適化（Prefill Scratch 予算分割・コールド重みの RAM 配置・回転 KV キャッシュ）と、モデル別の実機検証済みプリセット・量子化レシピを組み合わせて提供します。今後、16 GB 環境向けに最適化・検証できた他モデルも順次追加できる構成としています。

| 対応モデル | 量子化・構成 | コンテキスト | Radiance 使用 VRAM | 状況 |
|---|---|---:|---:|---|
| Muse Glimmer 1.5 30B | `IQ4R-S-V4 + 5-bit IQR lm_head + int8 vision + DFlash2` | 256K〜512K | `12.54〜13.67 GiB` | 検証済み（`muse-*` プリセット） |

---

## 導入手順

### 1. 量子化済み `.rad` モデルの配置

Muse Glimmer 1.5 30B を使う場合、Hugging Face（[`kawa61162240/Muse-Glimmer-1.5-30B-IQ4R-radiance-16gb`](https://huggingface.co/kawa61162240/Muse-Glimmer-1.5-30B-IQ4R-radiance-16gb)）から `muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad`（`16.17 GiB`）を取得して配置します。未量子化（BF16）モデルから自作する手順は [`model-release/README.md`](model-release/README.md) と `radiance/data/recipes/museglimmer-1.5-30b-iq4r-s-v4-lm5-df2.recipe` に記載しています。

```bash
# 既定の自動探索先へ取得（別パスに置く場合は MODEL_PATH=/path/to/file.rad を指定）
SUMS="$PWD/model-release/SHA256SUMS"
uvx --from huggingface_hub hf download \
  kawa61162240/Muse-Glimmer-1.5-30B-IQ4R-radiance-16gb \
  muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad \
  --local-dir ~/.local/share/radiance/rad/muse-glimmer-1.5
(cd ~/.local/share/radiance/rad/muse-glimmer-1.5 && sha256sum -c "$SUMS")
```

### 2. 標準のネイティブ ROCm 実行

前提環境は RDNA4 対応 ROCm（例: ROCm 6.4+ / 7.x、※テスト済みは **ROCm 10.0** のみ）導入済み Linux（動作確認済みは **Ubuntu 24.04 LTS** のみ）、`cmake >= 3.21`、`ninja`、`gcc`/`g++`（C++20）、`python3` + `pyyaml` です。画像・動画 Vision を使う場合は FFmpeg 開発ヘッダ（`libavformat-dev libavcodec-dev libswscale-dev libswresample-dev`）を導入してください。

```bash
# スクリプト・YAML 設定の静的チェック
./tools/check.sh

# 構成・ビルド（既定で搭載 RDNA4 GPU を自動検出）
./tools/build.sh configure
./tools/build.sh

# RX 9060 XT (gfx1200) 向けや両対応ビルドを明示する場合:
# GPU_TARGETS=gfx1200 ./tools/build.sh configure
# GPU_TARGETS="gfx1200;gfx1201" ./tools/build.sh configure

# 単体・ランタイム CTest（14 項目）+ 変更カーネル向け r4d_selftest GPU テスト
./tools/test.sh
# 全カーネル対象の r4d_selftest（約 15 分）まで実行する場合:
# ./tools/test.sh --full-gpu

# OpenAI 互換サーバーを起動（既定 http://127.0.0.1:8071/v1）
./run.sh muse-i4r-256k          # デスクトップ併用向け 16 GB 余裕枠（Radiance 12.83 GiB）
# ./run.sh muse-i6r-256k        # BF16 に近い精度の 256K バランス枠（Radiance 13.27 GiB）
# ./run.sh muse-i4r-512k        # 512K 超長文枠（Radiance 13.67 GiB）
# ./run.sh muse-i4r-512k-d0     # 最小 VRAM 枠・DFlash2 OFF（Radiance 12.54 GiB）

# ポートを変更して起動する場合（既定: 8071）:
# PORT=8080 ./run.sh muse-i4r-256k

# 総合スモークテスト（四則演算・4.7K prefix 再利用・Tool Calling・動画）
./tools/smoke.sh muse-i4r-256k
```

`./run.sh` で動作を切り替える主な環境変数です。
- `PORT=8080`: 待ち受けポートを変更します（既定 `8071`。恒久的に変えたい場合は `configs/<プリセット>.yaml` の `server.port` を書き換えます。ネイティブ実行・`USE_DOCKER=1`・`./tools/smoke.sh` のいずれでも有効）。
- `MODEL_PATH=/path/to/model.rad`: `.rad` ファイルのパスを直接指定します。
- `RAD_DIR=/path/to/radiance`: 既定の `$HOME/.local/share/radiance` を変更します。
- `VRAM_CAP_MIB=14336`: 大容量 GPU 上で 16 GB 枠をハード上限模擬します。
- `CHECKPOINT_SLOTS=16`（または `auto`）: Prefix キャッシュのチェックポイントスロット数を上書きします（ピン留めホスト RAM 約 20〜41 MiB/スロット、VRAM 消費なし）。サブエージェントや複数セッションを併用する場合のキャッシュ追い出し対策に使えます。
- `BACKGROUND=1`: ネイティブ実行をバックグラウンド起動します（`./run.sh logs` / `./run.sh stop` で管理）。
- `CHECK=1`: 起動せずにモデル・テンプレートの解決パスを確認します。

### 3. オプションの Docker 実行

#### 方法 A: ROCm 開発イメージで `USE_DOCKER=1` を使う

ネイティブ実行は `radiance/build-hip`、`USE_DOCKER=1` は `radiance/build-hip-docker` へ別々にビルドするため、切替時に CMake パスが衝突しません（旧手順で Docker ビルドした `radiance/build-hip` から移行する場合は `USE_DOCKER=1 ./tools/build.sh configure` で再構成するか `BUILD_DIR=build-hip` を指定します）。

```bash
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 GPU_TARGETS="gfx1200;gfx1201" ./tools/build.sh configure
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 JOBS=8 ./tools/build.sh
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 ./tools/test.sh

# コンテナ起動・ログ・停止（ポート変更時は PORT=8080 を追加）
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 ./run.sh muse-i4r-256k
USE_DOCKER=1 ./run.sh logs
USE_DOCKER=1 ./run.sh stop

# R9700 上での 16 GB ハード上限模擬スモークテスト
USE_DOCKER=1 DOCKER_IMAGE=rocm/dev-ubuntu-24.04 VRAM_CAP_MIB=14336 MAX_VRAM_GIB=14.0 ./tools/smoke.sh muse-i4r-256k
```

#### 方法 B: 本家 `radiance/Dockerfile` からスタンドアロン実行イメージをビルド

```bash
docker buildx build -f radiance/Dockerfile \
  --build-arg GPU_TARGETS="gfx1200;gfx1201" \
  --build-arg JOBS=8 \
  -t radiance-16gb:latest \
  radiance
```

---

## 主な特徴

- 最小限の差分: 本家 `radiance v2.12.1` に対し、16 GB 向け省 VRAM 化・`i6r`/`i4r` 回転 KV キャッシュ・Muse Glimmer 1.5 RDNA4 高速化に必要な 42 ファイルのみを変更しています。
- Muse Glimmer 1.5 30B（同一の量子化済み `.rad` モデル・256K `i4r` KV・DFlash2 ON）では、省 VRAM 最適化前の構成（Radiance 使用 VRAM `14.84 GiB`）から `12.83 GiB`（`-2.01 GiB`）まで削減し、ベンチマークの範囲で出力劣化を抑えています。
  - 256K `i4r` + DFlash2 ON + Vision: Radiance `12.83 GiB`（GUI `0.84 GiB` 込みの GPU 全体 `13.68 GiB`、16 GB 枠に `2.32 GiB` 空き）
  - 256K `i6r`（BF16 に近い精度）+ DFlash2 ON + Vision: Radiance `13.27 GiB`（GPU 全体 `14.11 GiB`、`1.89 GiB` 空き）
  - 512K `i4r` + DFlash2 ON + Vision: Radiance `13.67 GiB`（GPU 全体 `14.52 GiB`、`1.48 GiB` 空き）
  - 512K `i4r` + DFlash2 OFF + Vision: Radiance `12.54 GiB`（GPU 全体 `13.38 GiB`、`2.62 GiB` 空き）
- 未量子化（BF16、56 GB）と比べた定量・実用ベンチマークで品質を検証しています。
  - 8K 長文 KLD（14,993 トークン、未量子化 BF16 基準）: `i6r` `0.01677`（Top-1 `95.05%`, PPL `+0.08%`）、`i4r` `0.03447`（Top-1 `92.99%`, PPL `+1.91%`）。
  - 自動採点 18 問ベンチマーク（数学/論理・Python 実実行・SQLite3/JSON・Tool Calling・日本語翻訳・4K/32K/120K マルチニードル）: `muse-i6r-256k`（`13.23 GiB`）・`muse-i4r-256k`（`12.81 GiB`）ともに初回 18/18（100%）を達成しました。
- ネイティブ ROCm 標準 + Docker オプション: Linux ネイティブ ROCm（`/opt/rocm`）でそのままビルド・起動でき、必要に応じて `USE_DOCKER=1` や `radiance/Dockerfile` によるコンテナ実行も選べます。

> **検証環境に関する注記**  
> 本リポジトリの動作確認および VRAM・速度・品質の実測は **Ubuntu 24.04 LTS / ROCm 10.0** 環境でのみ実施しています。GPU は AMD Radeon AI PRO R9700（32 GB, `gfx1201`）上で Radiance の `--gpu-memory-mib` ハード上限（`14336` / `14848` / `15360 MiB`）と `sysfs` VRAM 上限アサーション（`MAX_VRAM_GIB`）を課して測定したものです。RX 9060 XT 16 GB（`gfx1200`）・RX 9070 / 9070 XT（`gfx1201`）実機や他の ROCm バージョン・ディストリビューションでの動作確認報告も歓迎します。

---

## 実施した最適化

### エンジン共通の 16 GB 向け最適化
1. IQR Prefill Scratch の 32 MiB 予算 N チャンク化（`-225 MiB`）
   - `radiance/libr4d/r4d_gemm_iqr.hip`, `r4d_gemm_8a8_prefill.h`
   - 出力幅 `N` を約 32 MiB 予算で分割しました（`257.46 → 32.18 MiB`）。RDNA4 のダイ内 Infinity Cache に収まり、出力はビット単位で完全一致します。
2. DFlash2 Selector コードブックのピン留め RAM 配置（`-197 MiB`）
   - `radiance/core/place/planner.cpp`
   - `dflash.sel_pred` / `dflash.sel_succ`（各 `98.66 MiB`）を `embedding-placement: ram` 対象に追加しました（速度低下なし）。
3. `GateQuant` の遅延 FFN バッファ対応
   - `radiance/arch/common/rad_linear.h`
   - 融合回転量子化パスで不要な BF16 中間バッファの確保を省略できるようにしました（Muse Glimmer 1.5 で `-156 MiB`）。

### Muse Glimmer 1.5 30B 向けの最適化
4. `i6r` / `i4r` 回転 KV キャッシュ（`head_dim=128, gqa=16, block_size=16`）
   - `libr4d` の符号付き Hadamard 回転 KV カーネル（`r4d_qkv_norm_rope.hip`, `r4d_attn_paged_h128_gqa16.hip`, `r4d_attn_paged_h128_gqa16w.hip`, `r4d_kv_i4r.h`）をフル注意・スライディング窓（prefill / decode / verify / tree / 融合 `qkv_norm_rope_kv_store`）へ拡張しました。
   - 512K KV の VRAM を `i6r` で 24% 削減し（`3.48 → 2.64 GiB`）、`i4r` で 49% 削減しました（`3.48 → 1.79 GiB`）。
5. Vision Layer-Group 衝突バグ修正 + 遅延 FFN バッファ + 宣言順整理（`-964 MiB` arena, `-174 MiB` weights）
   - `radiance/arch/museglimmer/museglimmer.cpp`, `rad_block_museglimmer_vision.h`
   - Vision Tower の先頭レイヤグループ番号が DFlash2（`52..56`）と衝突し、`--vision-tower-placement ram` 指定時でも `v.blk.0..4`（`174 MiB`）が VRAM に残っていたバグを修正しました（`57` 始まりへ分離）。
   - `b_ffn` の遅延確保、Vision 宣言の DFlash2 後ろへの移動、`shape_probe_ok = 1` および `v.pos`/`v.vcrd` ガード修正により、`max-num-batched-tokens: 1024` と合わせてデバイス Arena を `1,190 → 226 MiB` へ削減しました。
6. DFlash2 ターゲット `lm_head` 共有（`draft-share-head: "on"`, `-361 MiB`）
   - `radiance/arch/museglimmer/museglimmer.cpp`, `radiance/arch/common/rad_block_dflash2.h`
   - 2-bit `dflash.draft_head.weight`（`360.7 MiB`）を読み込まず既存の 5-bit `output.weight` を共有します（短文では `+2.7 ms/round` のみ増加し、128K では採択率向上により逆にわずかに高速化します）。設定で `"on"` / `"off"` を切り替えられます。
7. 校正済み `IQ4R-S-V4 + 5-bit IQR lm_head + int8 vision` レシピ & 修正済みチャットテンプレート
   - `radiance/data/recipes/museglimmer-1.5-30b-iq4r-s-v4-lm5-df2.recipe`
   - `radiance/deploy/chat-templates/muse-glimmer-1.5-chat-template.jinja`

---

## Muse Glimmer 1.5 30B のプリセットと実測値

### VRAM 実測

R9700 上で `VRAM_CAP_MIB` によるハード上限を模擬し、GUI 常駐 VRAM = `0.84 GiB` の環境で測定した実測値です（`Radiance 使用 VRAM` = OS・デスクトップ GUI の常駐分を除いた Radiance プロセスによる増加分）。

| プリセット | コンテキスト | KV | DFlash2 | `weights` | `arena+scratch` | `vram_kv` | Radiance 使用 VRAM | GPU 全体 (GUI 込み, `sysfs`) | 16 GB 空き (GUI 込み) |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| *(省 VRAM 最適化前・同一 `.rad`)* | 256K | `i4r` | ON | `11.97 GiB` | `1.44 GiB` | `920 MiB` | `14.84 GiB` | `15.75 GiB` | `0.25 GiB` |
| `muse-i4r-256k` | 256K (100%) | `i4r` | ON (`share`) | `11.25 GiB` | `258 MiB` | `920 MiB` | `12.83 GiB` | `13.68 GiB` | `2.32 GiB` |
| `muse-i6r-256k` | 256K (100%) | `i6r` | ON (`share`) | `11.25 GiB` | `258 MiB` | `1.34 GiB`\* | `13.27 GiB` | `14.11 GiB` | `1.89 GiB` |
| `muse-i4r-512k` | 512K (100%) | `i4r` | ON (`share`) | `11.25 GiB` | `258 MiB` | `1.74 GiB` | `13.67 GiB` | `14.52 GiB` | `1.48 GiB` |
| `muse-i4r-512k-d0` | 512K (100%) | `i4r` | OFF | `10.15 GiB` | `229 MiB` | `1.74 GiB` | `12.54 GiB` | `13.38 GiB` | `2.62 GiB` |

\* `muse-i6r-256k` を `VRAM_CAP_MIB=14336`（14.0 GiB 厳格上限）で起動した場合は自動的に `vram_kv = 1.12 GiB`（`>210K` トークン、`sysfs 13.90 GiB`）へ調整されます。

### Prefill・Decode 速度実測

R9700 `gfx1201`・16 GB ハード上限下で、`max-num-batched-tokens: 1024`, `temperature=0`, DFlash2 `fixed`、コールド入力（Prefix キャッシュ未使用）により計測した値です（`Prefill tok/s = prompt_tokens / TTFT`）。

| 構成 | Radiance 使用 VRAM | 短文 Decode (`ms/r`, `tok/r`) | 32K (`31,224` tok) Prefill / Decode | 128K (`132,933` tok) Prefill / Decode |
|---|---:|---:|---:|---:|
| `i6r` 256K (`draft-share-head: off`, cap 14.5G) | `13.54 GiB` | `122.0 tok/s` (`32.3 ms`, `3.92`) | `2,162 tok/s` (`14.44 s`) / `116.7 tok/s` | `1,647 tok/s` (`80.72 s`) / `88.7 tok/s` |
| `i6r` 256K (`draft-share-head: on`, cap 14.0G) | `13.00 GiB` | `102.3 tok/s` (`35.0 ms`, `3.55`) | `2,094 tok/s` (`14.91 s`) / `109.6 tok/s` | `1,650 tok/s` (`80.58 s`) / `89.6 tok/s` |
| `i4r` 256K (`draft-share-head: on`, cap 14.0G) | `12.83 GiB` | `116.0 tok/s` (`35.0 ms`, `4.02`) | `2,108 tok/s` (`14.81 s`) / `104.6 tok/s` | `1,669 tok/s` (`79.64 s`) / `94.7 tok/s` |

- 継続ターンで Prefix キャッシュが当たると KV を再利用するため、TTFT は 128K で約 `1.6 s`、256K でも約 `0.44 s` まで短縮されます（R9700 実測）。

#### 画像入力レイテンシ

`vision-tower-placement: ram` と `vram` の比較です（R9700・`muse-i4r-256k`・定常 2 回目 / 初回）。Radiance はピン留めホスト RAM 上の `int8` Vision 重み（`1.82 GiB`）を PCIe 経由で GPU 計算と重ねながら層ごとにストリーミングするため、Vision を RAM に退避して `-1.84 GiB` 削減しても画像 1 枚あたりの TTFT 増加は約 `0.09〜0.15 秒` に収まります。

| 画像サイズ | 入力トークン数 | `vision: ram` (16 GB 枠, `12.71 GiB`) | `vision: vram` (`14.55 GiB`) | RAM 退避の差分 |
|---|---:|---:|---:|---:|
| `512 × 512` | `521` | `452 ms` (`509 ms`) | `365 ms` (`371 ms`) | `+87 ms` |
| `1024 × 1024` | `1,184` | `973 ms` (`979 ms`) | `826 ms` (`827 ms`) | `+147 ms` |
| `1920 × 1080` (Full HD) | `1,168` | `972 ms` (`972 ms`) | `826 ms` (`814 ms`) | `+146 ms` |

### 品質検証結果

#### 8K 長文の確率分布忠実度

未量子化（BF16、56 GB）の `meta-models/Muse-Glimmer-1.5-30B`（`bf16` KV）を基準に、`format=radiance-kld-top-1`・`kld-top=256`（上位 256 トークンと残り一括による KL 下限、`radiance/docs/TOOLS.md` 参照）で公開前の内部 3 文書コーパス（`corpus_fnv1a64=1374c310bfda9d67`、入力 14,996 トークン / 採点 14,993 ポジション: 日本語 4,405 / C++ 3,456 / 混合 7,132 = スライディング窓 2,048 の 3.5 倍）を評価しました。元の内部コーパス自体は本リポジトリに同梱していないため公表値と同一入力での追試はできません。手元で再現比較を行う場合は `tools/bench_kld.py --corpus` に固定 JSONL を指定してください。

| 構成 | Radiance 使用 VRAM | Mean KLD ↓ | P99 KLD ↓ | Top-1 一致率 ↑ | PPL (基準 `4.9252`) |
|---|---:|---:|---:|---:|---:|
| 未量子化 (BF16, `bf16` KV) | `30.60 GiB` + RAM | `0.00000` | `0.000` | `100.00%` | `4.9252` (`1.0000`) |
| `IQ4R-S-V4 + lm5` (`bf16` KV) *(重みのみ)* | — | `0.01537` | `0.167` | `95.20%` | `4.9410` (`1.0032`) |
| `muse-i6r-256k` (`i6r` KV) | `13.27 GiB` | `0.01677` | `0.159` | `95.05%` | `4.9291` (`1.0008`) |
| `muse-i4r-256k` (`i4r` KV) | `12.83 GiB` | `0.03447` | `0.322` | `92.99%` | `5.0192` (`1.0191`) |

#### 実用 18 問の自動採点ベンチマーク

実用 18 問・6 分野を `temperature=0`・16 GB ハード上限下で評価した結果です。

| 構成 | Radiance 使用 VRAM | スコア | 非長文 15 問 所要時間 (`tok/s`) | 備考 |
|---|---:|---:|---:|---|
| `muse-i6r-256k` (cap 14.5G) | `13.23 GiB` | 18/18 (100%) | `72.2 s` (`170.2 t/s`) | 初回 100% 満点、`json_invoice`・`long_4k` で BF16 と完全一致 |
| `muse-i4r-256k` (cap 14.0G) | `12.81 GiB` | 18/18 (100%) | `73.6 s` (`167.0 t/s`) | 初回 100% 満点、`json_invoice`・`long_4k` で BF16 と完全一致 |
| 未量子化 (BF16) *(照合 4 問)* | `30.60 GiB` + RAM | 4/4 (100%) | `~1.05 t/s` *(offload)* | 基準確認（`json_invoice`, `tool_nested`, `ja_tech_trans`, `long_4k`） |

---

## ベンチマークの再現手順

本 README の各表を計測したベンチマークスクリプトはすべて [`tools/`](tools/) に同梱しています。既定はネイティブ ROCm で、Docker 実行時は先頭に `USE_DOCKER=1 DOCKER_IMAGE=...` を付けます。

```bash
# 1) VRAM 上限検証・Prefill/Decode 速度・画像入力 (Vision RAM) レイテンシ
python3 tools/bench_16gb.py vram
python3 tools/bench_16gb.py speed
python3 tools/bench_16gb.py vision              # 24/32 GB GPU では --compare-vram で VRAM 比較も可

# 2) 自動採点 18 問ベンチマーク（数学・Python実行・SQL/JSON・Tool Calling・日本語・4K/32K/120K）
#    生成 Python コードの実行は既定で無効（--exec-mode skip）です。
#    コーディング 4 問を採点する場合は隔離コンテナ（--exec-mode docker）を明示指定します。
python3 tools/bench_quality.py --selftest         # GPU なしで正答・誤答・安全検査を自己検証
python3 tools/bench_quality.py --preset muse-i6r-256k --exec-mode docker --exec-image python:3.12-slim --out quality_16gb_i6r.json
python3 tools/bench_quality.py --preset muse-i4r-256k --exec-mode docker --exec-image python:3.12-slim --out quality_16gb_i4r.json
# 起動済みの OpenAI 互換サーバーに対して実行する場合（既定はコード実行 4 問をスキップ）:
# python3 tools/bench_quality.py --url http://127.0.0.1:8071

# 3) 8K 長文 KL ダイバージェンス（未量子化 BF16 比較、既定 --kld-top 256 は KL 下限）
#    --corpus 省略時は現在のリポジトリ文書から 3 文書を自動生成するため、版をまたいで固定比較する場合は --corpus を指定します。
python3 tools/bench_kld.py --selftest             # kld.json とコーパス記録のオフライン検証
python3 tools/bench_kld.py record --model /path/to/Muse-Glimmer-1.5-30B --ref-dir ./kld_ref_8k --layer-offload
# 固定 JSONL コーパスを指定する場合:
# python3 tools/bench_kld.py record --model /path/to/Muse-Glimmer-1.5-30B --ref-dir ./kld_ref_8k --corpus ./my_corpus_8k.jsonl --layer-offload
python3 tools/bench_kld.py eval --ref-dir ./kld_ref_8k --kv bf16 i6r i4r --out kld8k_summary.json
```

---

## ライセンス・帰属表記・モデル利用規約

- コード: Apache License 2.0（[`LICENSE`](LICENSE)）の下で公開します。本家 Radiance（`StillDeadcode/radiance v2.12.1`）の著作権表示および改変ファイル一覧は [`NOTICE`](NOTICE) と [`radiance/NOTICE`](radiance/NOTICE) を参照してください。
- モデル重み: 本 Git リポジトリには重みファイルを含めません。各量子化モデルはそれぞれの元モデルのライセンス・利用規約に従います（Muse Glimmer 1.5 は Apache-2.0 + Meta の Muse Glimmer Usage Policy、[`model-release/USAGE_POLICY.md`](model-release/USAGE_POLICY.md) を参照）。
