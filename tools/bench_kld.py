#!/usr/bin/env python3
"""8K long-context KL divergence (KLD) evaluation against an unquantized BF16 reference.

Builds a 3-document (~15K-token total, up to ~7.1K tokens per document) corpus from files in this
repository (or uses a pinned `--corpus` JSONL) so global attention layers past a 2,048 sliding
window exercise KV cache quantization directly.

Note on `--kld-top`:
  `--kld-top 256` (default) records the top-256 probabilities and lumps the remaining tail mass
  (producing a top-K lower bound on exact full-vocabulary KL divergence; see radiance/docs/TOOLS.md).
  Pass `--kld-top 0` to record exact full-vocabulary log-probabilities (requires more disk space).

Usage:
  # 0) Verify reference metadata & parsing logic without a GPU:
  python3 tools/bench_kld.py --selftest

  # 1) Record a BF16 reference (bf16 KV, max-model-len 8192; pass --corpus to pin input across commits):
  python3 tools/bench_kld.py record --model /path/to/Muse-Glimmer-1.5-30B --ref-dir ./kld_ref_8k \
    --corpus ./kld_corpus_8k.jsonl --layer-offload

  # 2) Evaluate quantized .rad across KV cache dtypes against the recorded reference:
  python3 tools/bench_kld.py eval --ref-dir ./kld_ref_8k --kv bf16 i6r i4r --out kld8k_summary.json
"""
import argparse
import grp
import hashlib
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
USE_DOCKER = os.environ.get("USE_DOCKER", "0") == "1"
BUILD_DIR_NAME = os.environ.get("BUILD_DIR", "build-hip-docker" if USE_DOCKER else "build-hip")
if not re.fullmatch(r"[A-Za-z0-9._-]+", BUILD_DIR_NAME) or BUILD_DIR_NAME in (".", ".."):
    raise SystemExit(f"Invalid BUILD_DIR: {BUILD_DIR_NAME!r}")
BUILD = (ROOT / "radiance" / BUILD_DIR_NAME).resolve()
if BUILD.parent != (ROOT / "radiance").resolve():
    raise SystemExit(f"BUILD_DIR escapes radiance/: {BUILD_DIR_NAME!r}")
DEV_IMAGE = os.environ.get("DOCKER_IMAGE", "rocm/dev-ubuntu-24.04")
RAD_DIR = Path(os.environ.get("RAD_DIR", str(Path.home() / ".local/share/radiance")))
MODEL_FILENAME = "muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad"
REF_META_FILENAME = "kld.json"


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


def _git_head() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_8k_corpus(path: Path) -> dict:
    sources = [
        "README.ja.md",
        "radiance/arch/museglimmer/museglimmer.cpp",
        "radiance/docs/ARCHITECTURES.md",
    ]
    ja_doc = (ROOT / sources[0]).read_text(errors="replace")[:9000]
    code_doc = (ROOT / sources[1]).read_text(errors="replace")[:11000]
    en_doc = (ROOT / sources[2]).read_text(errors="replace")[:10000]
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
    digest = file_sha256(path)
    meta = {
        "corpus_path": str(path),
        "corpus_sha256": digest,
        "git_head": _git_head(),
        "sources": sources,
        "doc_chars": {r["source"]: len(r["prompt"]) for r in rows},
    }
    print(
        f"Wrote 8K corpus ({len(rows)} docs, chars={[len(r['prompt']) for r in rows]}, "
        f"sha256={digest[:16]}) to {path}",
        flush=True,
    )
    return meta


def load_ref_metadata(ref_dir: Path) -> dict:
    meta_path = ref_dir / REF_META_FILENAME
    if not meta_path.is_file():
        raise SystemExit(
            f"KLD reference metadata ({REF_META_FILENAME}) not found in {ref_dir} (run `record` first)"
        )
    try:
        meta = json.loads(meta_path.read_text())
    except Exception as e:
        raise SystemExit(f"Invalid {meta_path}: {e}") from e
    if not isinstance(meta, dict) or "format" not in meta or "rows" not in meta:
        raise SystemExit(f"Incomplete KLD metadata in {meta_path}")
    return meta


def summarize_kld_output(data: dict) -> dict:
    a = data["all"]
    return {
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


def build_eval_metadata(ref_meta: dict, ref_dir: Path, max_len: int, batch: int) -> dict:
    fmt = ref_meta.get("format")
    top = ref_meta.get("top")
    out = {
        "ref_format": fmt,
        "kld_top": top,
        "kld_bound_note": (
            "sparse top-K reference lumps remaining tail mass (lower bound on exact full-vocab KLD; see radiance/docs/TOOLS.md)"
            if fmt and "top" in str(fmt)
            else "full-vocabulary reference (exact KLD)"
        ),
        "ref_rows": ref_meta.get("rows"),
        "ref_corpus": ref_meta.get("corpus"),
        "ref_corpus_fnv1a64": ref_meta.get("corpus_fnv1a64"),
        "ref_docs": ref_meta.get("docs"),
        "eval_max_len": max_len,
        "eval_batch": batch,
    }
    sidecar = ref_dir / "corpus_meta.json"
    if sidecar.is_file():
        try:
            out["corpus_provenance"] = json.loads(sidecar.read_text())
        except Exception:
            pass
    return out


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
        corpus_meta = build_8k_corpus(corpus)
    else:
        corpus_meta = {
            "corpus_path": str(corpus),
            "corpus_sha256": file_sha256(corpus),
            "git_head": _git_head(),
            "sources": ["user_supplied"],
        }

    model_entry = "/model_in" if USE_DOCKER else str(model_path)
    ref_entry = f"/workdata/{ref_dir.name}" if USE_DOCKER else str(ref_dir)
    corpus_entry = "/corpus_in" if USE_DOCKER else str(corpus)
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
    run_radiance(yaml_text, work_dir, extra, f"RECORD KLD reference ({model_path.name}, kv={args.kv}, kld-top={args.kld_top})")
    ref_meta = load_ref_metadata(ref_dir)
    corpus_meta["kld_top"] = ref_meta.get("top")
    corpus_meta["ref_rows"] = ref_meta.get("rows")
    corpus_meta["corpus_fnv1a64"] = ref_meta.get("corpus_fnv1a64")
    (ref_dir / "corpus_meta.json").write_text(json.dumps(corpus_meta, indent=2, ensure_ascii=False))
    print(
        f"Reference recorded to {ref_dir} ({REF_META_FILENAME}: format={ref_meta.get('format')}, "
        f"top={ref_meta.get('top')}, rows={ref_meta.get('rows')}, fnv1a64={ref_meta.get('corpus_fnv1a64')})",
        flush=True,
    )


def cmd_eval(args) -> None:
    model_path = (args.model or resolve_default_rad()).resolve()
    ref_dir = args.ref_dir.resolve()
    ref_meta = load_ref_metadata(ref_dir)
    work_dir = args.out.resolve().parent if args.out else ref_dir.parent
    work_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "metadata": build_eval_metadata(ref_meta, ref_dir, args.max_len, args.batch),
        "results": {},
    }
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
        s = summarize_kld_output(data)
        summary["results"][kv] = s
        print(
            f"  kv={kv:5s}: mean={s['mean_kld']:.5f} p99={s['p99_kld']:.3f} "
            f"top1={s['top1'] * 100:.2f}% ppl={s['ppl']:.4f} (ref {s['ref_ppl']:.4f}, "
            f"pos={s['positions']}, kld_top={ref_meta.get('top')})",
            flush=True,
        )
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f"Saved summary to {args.out}", flush=True)


def selftest() -> None:
    with tempfile.TemporaryDirectory(prefix="r16-kld-selftest-") as td:
        root = Path(td)
        corpus = root / "corpus.jsonl"
        cmeta = build_8k_corpus(corpus)
        lines = [json.loads(ln) for ln in corpus.read_text().splitlines() if ln.strip()]
        assert len(lines) == 3 and [r["source"] for r in lines] == ["ja_3k", "code_3k", "mixed_7k"]
        assert len(cmeta["corpus_sha256"]) == 64

        # 1) Directory with only manifest.json (old wrong name) must be rejected.
        bad_dir = root / "bad_ref"
        bad_dir.mkdir()
        (bad_dir / "manifest.json").write_text('{"format": "kld-top", "rows": 10}\n')
        failed = False
        try:
            load_ref_metadata(bad_dir)
        except SystemExit:
            failed = True
        assert failed, "load_ref_metadata must reject directories without kld.json"

        # 2) Directory matching radiance/core/kld.cpp output (kld.json) must succeed.
        ok_dir = root / "ok_ref"
        ok_dir.mkdir()
        (ok_dir / "kld.json").write_text(json.dumps({
            "format": "rad-kld-top-v1",
            "model": "Muse-Glimmer-1.5-30B",
            "corpus": str(corpus),
            "corpus_fnv1a64": "0123456789abcdef",
            "n_vocab": 200000,
            "top": 256,
            "rows": 14993,
            "docs": [{"source": "ja_3k", "tokens": 4405, "score_from": 0, "row0": 0}],
        }))
        (ok_dir / "corpus_meta.json").write_text(json.dumps(cmeta))
        rm = load_ref_metadata(ok_dir)
        em = build_eval_metadata(rm, ok_dir, 8192, 1024)
        assert em["kld_top"] == 256
        assert em["ref_rows"] == 14993
        assert em["ref_corpus_fnv1a64"] == "0123456789abcdef"
        assert em["corpus_provenance"]["corpus_sha256"] == cmeta["corpus_sha256"]
        assert "lower bound" in em["kld_bound_note"]

        # 3) Verify summary parsing.
        sample_eval = {
            "all": {
                "positions": 14993,
                "kld": {"mean": 0.01677, "median": 0.008, "p99": 0.159},
                "top1_agreement": 0.9505,
                "ppl": {"candidate": 4.9291, "reference": 4.9252, "ratio": 1.0008},
            },
            "by_source": {
                "ja_3k": {"positions": 4405, "kld": {"mean": 0.017}, "top1_agreement": 0.95},
            },
        }
        s = summarize_kld_output(sample_eval)
        assert s["positions"] == 14993 and s["mean_kld"] == 0.01677 and s["by_source"]["ja_3k"]["pos"] == 4405
    print("BENCH_KLD SELFTEST OK")


def main() -> None:
    ap = argparse.ArgumentParser(description="8K long-context KLD benchmark")
    ap.add_argument("--selftest", action="store_true", help="Run offline kld.json & corpus provenance regression tests")
    sub = ap.add_subparsers(dest="cmd")

    p_rec = sub.add_parser("record", help="Record reference top-K logits from a BF16 checkpoint")
    p_rec.add_argument("--model", type=Path, required=True, help="Path to reference HF checkpoint dir or .rad")
    p_rec.add_argument("--ref-dir", type=Path, required=True, help="Output directory for recorded KLD reference")
    p_rec.add_argument("--corpus", type=Path, help="Optional JSONL corpus (auto-generated from repo docs if omitted)")
    p_rec.add_argument("--kv", default="bf16", help="Reference KV cache dtype (default: bf16)")
    p_rec.add_argument("--max-len", type=int, default=8192)
    p_rec.add_argument("--batch", type=int, default=512)
    p_rec.add_argument("--kld-top", type=int, default=256, help="Top-K sparse reference (256=lower bound, 0=full vocab)")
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
    if args.selftest:
        selftest()
        return
    if args.cmd == "record":
        cmd_record(args)
    elif args.cmd == "eval":
        cmd_eval(args)
    else:
        ap.error("Specify `record`, `eval`, or `--selftest`")


if __name__ == "__main__":
    main()
