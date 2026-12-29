#!/usr/bin/env python3
"""8K long-context KL divergence (KLD) evaluation against an unquantized BF16 reference.

Builds a 3-document (~15K-token total, up to ~7.1K tokens per document) corpus from files in this
repository so global attention layers past a 2,048 sliding window exercise KV cache quantization
directly. Native ROCm is the default; set USE_DOCKER=1 (with DOCKER_IMAGE) to run in Docker.

Usage:
  # 1) Record a True-BF16 reference (bf16 KV, max-model-len 8192):
  python3 tools/bench_kld.py record --model /path/to/Muse-Glimmer-1.5-30B --ref-dir ./kld_ref_8k --layer-offload

  # 2) Evaluate quantized .rad across KV cache dtypes against the recorded reference:
  python3 tools/bench_kld.py eval --ref-dir ./kld_ref_8k --kv bf16 i6r i4r --out kld8k_summary.json
"""
import argparse
import grp
import json
import os
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "radiance" / "build-hip"
USE_DOCKER = os.environ.get("USE_DOCKER", "0") == "1"
DEV_IMAGE = os.environ.get("DOCKER_IMAGE", "rocm/dev-ubuntu-24.04")
RAD_DIR = Path(os.environ.get("RAD_DIR", str(Path.home() / ".local/share/radiance")))
MODEL_FILENAME = "muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad"


def resolve_default_rad() -> Path:
    explicit = os.environ.get("MODEL_PATH")
    if explicit:
        return Path(explicit)
    for cand in (
        RAD_DIR / "rad" / "muse-glimmer-1.5" / MODEL_FILENAME,
        RAD_DIR / MODEL_FILENAME,
        ROOT / "models" / MODEL_FILENAME,
    ):
        if cand.is_file():
            return cand
    return RAD_DIR / "rad" / "muse-glimmer-1.5" / MODEL_FILENAME


def build_8k_corpus(path: Path) -> None:
    ja_doc = (ROOT / "README.ja.md").read_text(errors="replace")[:9000]
    code_doc = (ROOT / "radiance/arch/museglimmer/museglimmer.cpp").read_text(errors="replace")[:11000]
    en_doc = (ROOT / "radiance/docs/ARCHITECTURES.md").read_text(errors="replace")[:10000]
    combined = (
        "# 日本語ドキュメント\n" + ja_doc[:5500]
        + "\n\n// C++ Architecture Implementation\n" + code_doc[:6500]
        + "\n\n# Technical Reference\n" + en_doc[:6500]
    )
    rows = [
        {"prompt": ja_doc, "source": "ja_3k"},
        {"prompt": code_doc, "source": "code_3k"},
        {"prompt": combined, "source": "mixed_7k"},
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"Wrote 8K corpus ({len(rows)} docs, chars={[len(r['prompt']) for r in rows]}) to {path}", flush=True)


def run_radiance(cfg_yaml: str, work_dir: Path, extra_mounts: list[tuple[str, str]], label: str) -> None:
    fd, cfg_p = tempfile.mkstemp(prefix="r16-kld-", suffix=".yaml", dir=str(work_dir))
    os.close(fd)
    cfg_path = Path(cfg_p)
    cfg_path.write_text(cfg_yaml)
    print(f">>> {label}", flush=True)
    try:
        if not USE_DOCKER:
            env = os.environ.copy()
            env["RADIANCE_HOME"] = str(BUILD / "radiance_home")
            env["GPU_MAX_ALLOC_PERCENT"] = "100"
            env["GPU_MAX_HEAP_SIZE"] = "100"
            p = subprocess.run(
                [str(BUILD / "bin" / "radiance"), "--config", str(cfg_path)],
                text=True, capture_output=True, env=env,
            )
        else:
            cmd = [
                "docker", "run", "--rm", "--init", "--network", "none",
                "--user", f"{os.getuid()}:{os.getgid()}",
                "--device", "/dev/kfd", "--device", "/dev/dri",
                "--group-add", str(grp.getgrnam("video").gr_gid),
                "--group-add", str(grp.getgrnam("render").gr_gid),
                "--ulimit", "memlock=-1",
                "-v", f"{BUILD}:/build:ro",
                "-v", f"{work_dir}:/workdata",
                "-e", "RADIANCE_HOME=/build/radiance_home",
                "-e", "GPU_MAX_ALLOC_PERCENT=100",
                "-e", "GPU_MAX_HEAP_SIZE=100",
            ]
            for h, c in extra_mounts:
                cmd.extend(["-v", f"{h}:{c}:ro"])
            cmd.extend([DEV_IMAGE, "/build/bin/radiance", "--config", f"/workdata/{cfg_path.name}"])
            p = subprocess.run(cmd, text=True, capture_output=True)
        if p.returncode != 0:
            print(p.stdout[-1500:])
            print(p.stderr[-1500:])
            raise RuntimeError(f"{label} failed rc={p.returncode}")
    finally:
        try:
            cfg_path.unlink()
        except OSError:
            pass


def cmd_record(args) -> None:
    model_path = args.model.resolve()
    ref_dir = args.ref_dir.resolve()
    work_dir = ref_dir.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    corpus = args.corpus.resolve() if args.corpus else (work_dir / "kld_corpus_8k.jsonl")
    if not args.corpus:
        build_8k_corpus(corpus)

    model_entry = "/model_in" if USE_DOCKER else str(model_path)
    ref_entry = f"/workdata/{ref_dir.name}" if USE_DOCKER else str(ref_dir)
    corpus_entry = f"/corpus_in" if USE_DOCKER else str(corpus)
    extra = [(str(model_path), "/model_in"), (str(corpus), "/corpus_in")]

    offload_lines = ""
    if args.layer_offload:
        offload_lines = f"    placement: layer_offload\n    host-pool-mib: {args.host_pool_mib}\n"

    yaml_text = f"""models:
  default:
    model: {model_entry}
    tp: 1
    max-num-seqs: 1
    max-model-len: {args.max_len}
    kv-cache-dtype: {args.kv}
    max-num-batched-tokens: {args.batch}
    num-speculative-tokens: 0
    mm-max-patches: 0
{offload_lines}    embedding-placement: ram
    kld-top: {args.kld_top}
    kld-record: {ref_entry}
    kld-corpus: {corpus_entry}
"""
    run_radiance(yaml_text, work_dir, extra, f"RECORD KLD reference ({model_path.name}, kv={args.kv})")
    print(f"Reference recorded to {ref_dir}", flush=True)


def cmd_eval(args) -> None:
    model_path = (args.model or resolve_default_rad()).resolve()
    ref_dir = args.ref_dir.resolve()
    if not (ref_dir / "manifest.json").is_file():
        raise SystemExit(f"KLD reference manifest not found in {ref_dir} (run `record` first)")
    work_dir = (args.out.resolve().parent if args.out else ref_dir.parent)
    work_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    for kv in args.kv:
        out_file = work_dir / f"kld8k_{kv}.json"
        model_entry = "/model_in" if USE_DOCKER else str(model_path)
        ref_entry = "/ref_in" if USE_DOCKER else str(ref_dir)
        out_entry = f"/workdata/{out_file.name}" if USE_DOCKER else str(out_file)
        extra = [(str(model_path), "/model_in"), (str(ref_dir), "/ref_in")]

        yaml_text = f"""models:
  default:
    model: {model_entry}
    tp: 1
    max-num-seqs: 1
    max-model-len: {args.max_len}
    kv-cache-dtype: {kv}
    max-num-batched-tokens: {args.batch}
    num-speculative-tokens: 0
    mm-max-patches: 0
    kld-ref: {ref_entry}
    kld-out: {out_entry}
"""
        run_radiance(yaml_text, work_dir, extra, f"EVAL 8K KLD ({model_path.name}, kv={kv})")
        data = json.loads(out_file.read_text())
        a = data["all"]
        summary[kv] = {
            "positions": a["positions"],
            "mean_kld": round(a["kld"]["mean"], 6),
            "median_kld": round(a["kld"]["median"], 6),
            "p99_kld": round(a["kld"]["p99"], 6),
            "top1": round(a["top1_agreement"], 5),
            "ppl": round(a["ppl"]["candidate"], 4),
            "ref_ppl": round(a["ppl"]["reference"], 4),
            "ppl_ratio": round(a["ppl"]["ratio"], 5),
            "by_source": {
                k: {
                    "pos": v["positions"],
                    "mean": round(v["kld"]["mean"], 6),
                    "top1": round(v["top1_agreement"], 5),
                }
                for k, v in data["by_source"].items()
            },
        }
        s = summary[kv]
        print(
            f"  kv={kv:5s}: mean={s['mean_kld']:.5f} p99={s['p99_kld']:.3f} "
            f"top1={s['top1'] * 100:.2f}% ppl={s['ppl']:.4f} (ref {s['ref_ppl']:.4f})",
            flush=True,
        )
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved summary to {args.out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="8K long-context KLD benchmark")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Record reference top-K logits from a BF16 checkpoint")
    p_rec.add_argument("--model", type=Path, required=True, help="Path to reference HF checkpoint dir or .rad")
    p_rec.add_argument("--ref-dir", type=Path, required=True, help="Output directory for recorded KLD reference")
    p_rec.add_argument("--corpus", type=Path, help="Optional JSONL corpus (auto-generated from repo docs if omitted)")
    p_rec.add_argument("--kv", default="bf16", help="Reference KV cache dtype (default: bf16)")
    p_rec.add_argument("--max-len", type=int, default=8192)
    p_rec.add_argument("--batch", type=int, default=512)
    p_rec.add_argument("--kld-top", type=int, default=256)
    p_rec.add_argument("--layer-offload", action="store_true", help="Use placement: layer_offload for large BF16 models")
    p_rec.add_argument("--host-pool-mib", type=int, default=26000)

    p_ev = sub.add_parser("eval", help="Evaluate quantized .rad across KV dtypes against a recorded reference")
    p_ev.add_argument("--ref-dir", type=Path, required=True, help="Directory created by `record`")
    p_ev.add_argument("--model", type=Path, help="Path to candidate .rad (auto-resolved if omitted)")
    p_ev.add_argument("--kv", nargs="+", default=["bf16", "i6r", "i4r"], help="KV cache dtypes to test")
    p_ev.add_argument("--max-len", type=int, default=8192)
    p_ev.add_argument("--batch", type=int, default=1024)
    p_ev.add_argument("--out", type=Path, help="Optional summary JSON output file")

    args = ap.parse_args()
    if args.cmd == "record":
        cmd_record(args)
    else:
        cmd_eval(args)


if __name__ == "__main__":
    main()
