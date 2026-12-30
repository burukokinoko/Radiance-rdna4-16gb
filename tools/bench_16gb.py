#!/usr/bin/env python3
"""16 GB VRAM budget verification, hard gpu-memory-mib cap testing, and speed/vision benchmark."""
import argparse
import base64
import grp
import hashlib
import json
import os
import re
import secrets
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

from vram_monitor import VramSampler, read_vram_gib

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
MODEL_RAD = f"/rad/rad/muse-glimmer-1.5/{MODEL_FILENAME}"
PORT = 8074


def resolve_host_model() -> Path:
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


SHORT_PROMPTS = [
    ("ja_prose1", "日本の四季について、気候や文化・行事の違いを交えて詳しく説明してください。"),
    ("en_prose1", "Explain how a modern CPU cache hierarchy works: cache lines, set associativity, write policies, coherence, and replacement."),
    ("code_py", "Write a complete, production-ready Python module implementing a thread-safe LRU cache with per-entry TTL, stats tracking, and unit tests."),
    ("json_tbl", "Create a structured JSON catalog of 12 major sorting algorithms with fields: name, best_time, average_time, worst_time, space, stable, in_place, and best_use_case."),
]


def build_long_doc(target_chars: int, tag: str) -> str:
    docs_dir = ROOT / "radiance" / "docs"
    parts = [f"[DOC_TAG={tag}]\n"]
    files = sorted(docs_dir.glob("*.md"))
    idx = 0
    while sum(len(p) for p in parts) < target_chars:
        f = files[idx % len(files)]
        parts.append(f"\n--- Section {idx} ({f.name}) ---\n{f.read_text(errors='replace')}\n")
        idx += 1
    return "".join(parts)[:target_chars]


def api(url: str, path: str, body=None, timeout: int = 900):
    req = urllib.request.Request(
        url + path,
        json.dumps(body).encode() if body is not None else None,
        {"Content-Type": "application/json"},
    )
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read()[:500]!r}") from e


def get_metrics(url: str) -> dict:
    with api(url, "/metrics", timeout=10) as r:
        raw = r.read().decode()
    out = {}
    for k in [
        "decode_step_seconds_best",
        "engine_step_seconds_decode_total",
        "draft_tokens_total",
        "draft_accepted_total",
    ]:
        vals = re.findall(r"^radiance:" + k + r"(?:\{[^}]*\})?\s+([.\deE+-]+)", raw, re.M)
        if vals:
            out[k] = sum(float(v) for v in vals)
    reached0 = re.findall(
        r'^radiance:draft_position_reached_total\{[^}]*position="0"[^}]*\}\s+([.\deE+-]+)',
        raw, re.M,
    )
    out["rounds"] = int(sum(float(v) for v in reached0)) if reached0 else 0
    return out


def chat_stream(url: str, messages: list, max_tokens: int, temp: float = 0.0, timeout: int = 900,
                reasoning_effort: str | None = None):
    body = {
        "model": "muse-glimmer-1.5",
        "messages": messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if temp > 0:
        body.update(seed=1000, top_p=0.95, top_k=20)
    m0 = get_metrics(url)
    t0 = time.perf_counter()
    first = None
    pieces = []
    usage = {}
    reason = None
    with api(url, "/v1/chat/completions", body, timeout=timeout) as resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            data = json.loads(payload)
            if data.get("error"):
                raise RuntimeError(str(data["error"]))
            if data.get("usage"):
                usage = data["usage"]
            for ch in data.get("choices", []):
                d = ch.get("delta") or {}
                piece = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if piece:
                    if first is None:
                        first = time.perf_counter()
                    pieces.append(piece)
                reason = ch.get("finish_reason") or reason
    t1 = time.perf_counter()
    m1 = get_metrics(url)
    text = "".join(pieces)
    raw_b = text.encode("utf-8")
    comp = usage.get("completion_tokens", 0)
    gen_s = (t1 - first) if first else (t1 - t0)
    ttft_s = (first - t0) if first else (t1 - t0)
    dec_s = m1.get("engine_step_seconds_decode_total", 0.0) - m0.get("engine_step_seconds_decode_total", 0.0)
    rounds = m1.get("rounds", 0) - m0.get("rounds", 0)
    return {
        "prompt": usage.get("prompt_tokens", 0),
        "cached": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "tokens": comp,
        "finish": reason,
        "ttft_ms": round(ttft_s * 1000, 1),
        "prefill_tok_s": round(usage.get("prompt_tokens", 0) / max(1e-6, ttft_s), 1),
        "gen_s": round(gen_s, 3),
        "tok_s": round(max(1, comp - 1) / max(1e-6, gen_s), 2),
        "rounds": rounds,
        "ms_per_round": round(dec_s * 1000 / rounds, 2) if rounds > 0 else None,
        "tok_per_round": round((comp - 1) / rounds, 2) if rounds > 0 else None,
        "best_step_ms": round(m1.get("decode_step_seconds_best", 0) * 1000, 2)
        if "decode_step_seconds_best" in m1 else None,
        "zratio": round(len(zlib.compress(raw_b)) / max(1, len(raw_b)), 3),
        "sha256": hashlib.sha256(raw_b).hexdigest()[:16],
    }


def make_yaml(
    kv: str,
    ctx: int,
    max_tok: int = 1024,
    mm_patches: int = 4096,
    queue_reserve: int = 2,
    draft: bool = True,
    share_head: bool = False,
    vram_cap_mib: int = 0,
    vision_ram: bool = True,
    port: int = PORT,
) -> str:
    lines = [
        "server:",
        "  host: 127.0.0.1",
        f"  port: {port}",
        "memory:",
        f"  queue-reserve: {queue_reserve}",
    ]
    if vram_cap_mib > 0:
        lines.append(f"  gpu-memory-mib: {vram_cap_mib}")
    model_entry = MODEL_RAD if USE_DOCKER else str(resolve_host_model())
    tpl_entry = (
        "/work/radiance/deploy/chat-templates/muse-glimmer-1.5-chat-template.jinja"
        if USE_DOCKER
        else str(ROOT / "radiance" / "deploy" / "chat-templates" / "muse-glimmer-1.5-chat-template.jinja")
    )
    lines += [
        "scheduler:",
        "  load-timeout: 900s",
        "models:",
        "  muse-glimmer-1.5:",
        f"    model: {model_entry}",
        f"    override-chat-template: {tpl_entry}",
        "    aliases: [default, muse]",
        "    tp: 1",
        "    max-num-seqs: 1",
        f"    max-model-len: {ctx}",
        f"    kv-cache-dtype: {kv}",
        f"    max-num-batched-tokens: {max_tok}",
        f"    mm-max-patches: {mm_patches}",
        "    prefix-cache-mib: 4096",
        "    checkpoint-slots: 8",
        '    chat-template-kwargs: \'{"current_date": ""}\'',
    ]
    if vision_ram and mm_patches > 0:
        lines.append("    vision-tower-placement: ram")
    if draft:
        lines.append("    draft-window: fixed")
        if share_head:
            lines.append("    plugin-options:")
            lines.append("      museglimmer:")
            lines.append("        draft-share-head: on")
    else:
        lines.append("    num-speculative-tokens: 0")
    return "\n".join(lines) + "\n"


def parse_ledger(logs: str) -> dict:
    def find(pat):
        m = re.search(pat, logs)
        return m.group(1).strip() if m else None

    return {
        "queue_reserve": find(r"queue-reserve\s+([^\n]+)"),
        "static_weights": find(r"static weights\s+([0-9.]+ \w+)"),
        "vram_kv": find(r"vram_kv\s+([0-9.]+ \w+)"),
        "staging": find(r"step staging\s+([0-9.]+ \w+)"),
        "arena": find(r"I arena:\s+([^\n]+)"),
        "arena_levels": find(r"I activation arena:\s+([^\n]+)"),
        "host_pool": find(r"host_pool\s+([0-9.]+ \w+)"),
        "placements": re.findall(r"I placement: '([^']+)' \(([^)]+)\) in the pinned host pool", logs),
    }


def _delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(a - b, 3)


def run_session(yaml_text: str, fn, port: int = PORT, gpu_card: str | None = None):
    fd, cfg_path = tempfile.mkstemp(prefix="r16-bench-", suffix=".yaml")
    os.close(fd)
    Path(cfg_path).write_text(yaml_text)
    vram_before = read_vram_gib(card_spec=gpu_card, require=False)
    url = f"http://127.0.0.1:{port}"
    if not USE_DOCKER:
        lfd, log_path = tempfile.mkstemp(prefix="r16-bench-", suffix=".log")
        os.close(lfd)
        env = os.environ.copy()
        env["RADIANCE_HOME"] = str(BUILD / "radiance_home")
        env["GPU_MAX_ALLOC_PERCENT"] = "100"
        env["GPU_MAX_HEAP_SIZE"] = "100"
        log_f = open(log_path, "wb")
        proc = subprocess.Popen(
            [str(BUILD / "bin" / "radiance"), "--config", cfg_path],
            stdout=log_f, stderr=subprocess.STDOUT, env=env,
        )
        try:
            t0 = time.perf_counter()
            while time.perf_counter() - t0 < 240:
                if proc.poll() is not None:
                    log_f.flush()
                    logs = Path(log_path).read_text(errors="replace")
                    raise RuntimeError(f"Server exited early:\n{logs[-4000:]}")
                try:
                    with api(url, "/health", timeout=3):
                        break
                except Exception:
                    time.sleep(1.0)
            else:
                log_f.flush()
                logs = Path(log_path).read_text(errors="replace")
                raise TimeoutError(f"Startup timeout:\n{logs[-4000:]}")
            log_f.flush()
            logs = Path(log_path).read_text(errors="replace")
            with VramSampler(gpu_card, interval_s=0.1, require=False) as mon:
                return fn(url, logs, vram_before, mon)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log_f.close()
            time.sleep(2.0)
            for p in (cfg_path, log_path):
                try:
                    os.unlink(p)
                except OSError:
                    pass

    name = f"radiance-16gb-bench-{os.getpid()}-{int(time.time())}-{secrets.token_hex(4)}"
    host_model = resolve_host_model()
    cmd = [
        "docker", "run", "--pull=never", "-d", "--init", "--name", name,
        "--label", "radiance.16gb.bench=1",
        "--network", "host",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--device", "/dev/kfd", "--device", "/dev/dri",
        "--group-add", str(grp.getgrnam("video").gr_gid),
        "--group-add", str(grp.getgrnam("render").gr_gid),
        "--ulimit", "memlock=-1", "--ipc", "host",
        "-v", f"{BUILD}:/build:ro",
        "-v", f"{ROOT}:/work:ro",
        "-v", f"{host_model}:{MODEL_RAD}:ro",
        "-v", f"{cfg_path}:/config.yaml:ro",
        "-e", "RADIANCE_HOME=/build/radiance_home",
        "-e", "GPU_MAX_ALLOC_PERCENT=100",
        "-e", "GPU_MAX_HEAP_SIZE=100",
        DEV_IMAGE, "/build/bin/radiance", "--config", "/config.yaml",
    ]
    cid: str | None = None
    try:
        cid = subprocess.check_output(cmd, text=True).strip()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 240:
            st = subprocess.check_output(["docker", "inspect", "-f", "{{.State.Running}}", cid], text=True).strip()
            if st != "true":
                logs = subprocess.check_output(["docker", "logs", "--tail", "60", cid], stderr=subprocess.STDOUT, text=True)
                raise RuntimeError(f"Server exited early:\n{logs}")
            try:
                with api(url, "/health", timeout=3):
                    break
            except Exception:
                time.sleep(1.0)
        else:
            logs = subprocess.check_output(["docker", "logs", "--tail", "60", cid], stderr=subprocess.STDOUT, text=True)
            raise TimeoutError(f"Startup timeout:\n{logs}")
        logs = subprocess.check_output(["docker", "logs", cid], stderr=subprocess.STDOUT, text=True)
        with VramSampler(gpu_card, interval_s=0.1, require=False) as mon:
            return fn(url, logs, vram_before, mon)
    finally:
        if cid:
            subprocess.run(["docker", "stop", "-t", "30", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["docker", "rm", "-f", cid], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            time.sleep(2.0)  # allow amdgpu VRAM accounting to settle before next run
        try:
            os.unlink(cfg_path)
        except OSError:
            pass


def cmd_vram(args):
    cases = [
        # (name, kv, ctx, max_tok, mm_patches, queue_res, draft, share_head, vram_cap_mib)
        ("i4r_256k_df2_stdhead",   "i4r", 262144, 1024, 4096, 2, True,  False, 14336),
        ("i4r_256k_df2_sharehead", "i4r", 262144, 1024, 4096, 2, True,  True,  14336),
        ("i6r_256k_df2_stdhead",   "i6r", 262144, 1024, 4096, 2, True,  False, 14848),
        ("i6r_256k_df2_sharehead", "i6r", 262144, 1024, 4096, 2, True,  True,  14336),
        ("i4r_512k_df2_sharehead", "i4r", 524288, 1024, 4096, 2, True,  True,  15360),
        ("i4r_512k_d0",            "i4r", 524288, 1024, 4096, 2, False, False, 13312),
        ("i4r_256k_textonly_sh",   "i4r", 262144, 1024,    0, 2, True,  True,  13824),
    ]
    results = {}
    for name, kv, ctx, mt, mm, qr, df, sh, cap in cases:
        print(f"\n=== VRAM+CAP: {name} (hard cap={cap} MiB / {cap/1024:.2f} GiB) ===", flush=True)
        ytxt = make_yaml(kv, ctx, mt, mm, qr, df, sh, cap)

        def probe(url, logs, vb, mon: VramSampler):
            vr = mon.before_gib
            r = chat_stream(url, [{"role": "user", "content": "17 + 25 = ? Respond with only the number."}], 32, 0.0)
            va = mon.sample_now()
            vp = mon.peak_gib
            led = parse_ledger(logs)
            delta = _delta(vp, vb)
            print(f"  weights={led['static_weights']}  kv={led['vram_kv']}  staging={led['staging']}", flush=True)
            print(f"  arena={led['arena']}", flush=True)
            print(f"  arena_levels={led['arena_levels']}", flush=True)
            print(f"  pinned_host={led['placements']}", flush=True)
            print(
                f"  sysfs({mon.card_name}): before={vb} ready={vr} peak={vp} after={va} "
                f"radiance_peak_delta={delta} GiB  ans_tok={r['tokens']}",
                flush=True,
            )
            return {
                "cap_mib": cap,
                "gpu_card": mon.card_name,
                "ledger": led,
                "vram_before_gib": vb,
                "vram_ready_gib": vr,
                "vram_peak_gib": vp,
                "vram_after_gib": va,
                "radiance_delta_gib": delta,
                "probe": r,
            }

        results[name] = run_session(ytxt, probe, gpu_card=args.gpu_card)
    out = args.out or (ROOT / "vram_16gb_results.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nWrote {out}", flush=True)


def cmd_speed(args):
    cases = [
        ("i6r_256k_stdhead",   "i6r", 262144, False, 14848),
        ("i6r_256k_sharehead", "i6r", 262144, True,  14336),
        ("i4r_256k_sharehead", "i4r", 262144, True,  14336),
    ]
    results = {}
    for name, kv, ctx, sh, cap in cases:
        print(f"\n=== SPEED A/B: {name} (cap={cap} MiB) ===", flush=True)
        ytxt = make_yaml(kv, ctx, 1024, 4096, 2, True, sh, cap)

        def run_ab(url, logs, vb, mon: VramSampler):
            chat_stream(url, [{"role": "user", "content": "Explain compilers briefly."}], 64, 0.0)
            out = {"gpu_card": mon.card_name, "ledger": parse_ledger(logs), "short": {}, "long": {}}
            for k, p in SHORT_PROMPTS:
                r = chat_stream(url, [{"role": "user", "content": p}], 512, 0.0)
                print(f"  [{name}/short/{k}] {r['tok_s']:.2f} tok/s ms/r={r['ms_per_round']} t/r={r['tok_per_round']}", flush=True)
                out["short"][k] = r
            tot_tok = sum(v["tokens"] - 1 for v in out["short"].values())
            tot_s = sum(v["gen_s"] for v in out["short"].values())
            tot_r = sum(v["rounds"] for v in out["short"].values())
            out["short_agg_tok_s"] = round(tot_tok / tot_s, 2)
            out["short_agg_t_per_r"] = round(tot_tok / max(1, tot_r), 2)

            doc32 = build_long_doc(110000, "32k-16gb")
            m32 = [{"role": "user", "content": doc32 + "\n\n上記の技術文書における重要な設計判断とトレードオフを日本語で詳しく説明してください。"}]
            r32 = chat_stream(url, m32, 256, 0.0)
            print(f"  [{name}/32k] p={r32['prompt']} prefill={r32['prefill_tok_s']:.0f} tok/s (TTFT={r32['ttft_ms']}ms) decode={r32['tok_s']:.2f} tok/s ms/r={r32['ms_per_round']} t/r={r32['tok_per_round']}", flush=True)
            out["long"]["32k"] = r32

            doc128 = build_long_doc(440000, "128k-16gb")
            m128 = [{"role": "user", "content": doc128 + "\n\n上記の文書全体の要点を、設計方針・メモリ管理・性能上の制約の3点に分けて日本語で詳しく整理してください。"}]
            r128 = chat_stream(url, m128, 256, 0.0)
            print(f"  [{name}/128k] p={r128['prompt']} prefill={r128['prefill_tok_s']:.0f} tok/s (TTFT={r128['ttft_ms']}ms) decode={r128['tok_s']:.2f} tok/s ms/r={r128['ms_per_round']} t/r={r128['tok_per_round']}", flush=True)
            out["long"]["128k"] = r128

            va = mon.sample_now()
            vp = mon.peak_gib
            out["vram_before_sysfs_gib"] = vb
            out["vram_peak_sysfs_gib"] = vp
            out["vram_after_sysfs_gib"] = va
            out["vram_peak_delta_gib"] = _delta(vp, vb)
            out["vram_samples"] = mon.samples
            print(
                f"  === [{name}] short_agg={out['short_agg_tok_s']} tok/s (t/r={out['short_agg_t_per_r']}) "
                f"gpu={mon.card_name} peak={vp} GiB (delta={out['vram_peak_delta_gib']} GiB, after={va} GiB) ===",
                flush=True,
            )
            return out

        results[name] = run_session(ytxt, run_ab, gpu_card=args.gpu_card)
    out = args.out or (ROOT / "speed_16gb_results.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nWrote {out}", flush=True)


def make_test_png_b64(w: int, h: int) -> str:
    rows = []
    for y in range(h):
        row = bytearray([0])
        for x in range(w):
            if x < w // 2 and y < h // 2:
                r, g, b = 220, 40, 40
            elif x >= w // 2 and y < h // 2:
                r, g, b = 40, 180, 60
            elif x < w // 2 and y >= h // 2:
                r, g, b = 40, 90, 220
            else:
                r, g, b = 230, 200, 40
            if ((x + y) // 16) % 2 == 0:
                r = min(255, r + 20)
            row.extend((r, g, b))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode()


def cmd_vision(args):
    imgs = [(w, h, make_test_png_b64(w, h)) for (w, h) in [(512, 512), (1024, 1024), (1920, 1080)]]
    modes = [("ram", args.cap_mib)]
    if args.compare_vram:
        modes.append(("vram", 0))
    results = {}
    for mode, cap in modes:
        print(f"\n=== VISION ({mode}, cap={cap} MiB) ===", flush=True)
        ytxt = make_yaml("i4r", 262144, 1024, 4096, 2, True, True, cap, vision_ram=(mode == "ram"))

        def run_vis(url, logs, vb, mon: VramSampler):
            vr = mon.before_gib
            chat_stream(url, [{"role": "user", "content": "Say OK."}], 8, 0.0, reasoning_effort="none")
            rec = {
                "gpu_card": mon.card_name,
                "vram_before_gib": vb,
                "vram_ready_gib": vr,
                "vram_delta_gib": _delta(vr, vb),
                "passes": {},
            }
            for rep in (1, 2):
                rec["passes"][str(rep)] = {}
                for (w, h, b64) in imgs:
                    r = chat_stream(url, [{
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                            {"type": "text", "text": f"[run={rep}] List the 4 quadrant colors concisely."},
                        ],
                    }], 64, 0.0, reasoning_effort="none")
                    va = mon.sample_now()
                    r["vram_after_gib"] = va
                    r["vram_peak_so_far_gib"] = mon.peak_gib
                    rec["passes"][str(rep)][f"{w}x{h}"] = r
                    print(
                        f"  [{mode}/pass {rep}] {w}x{h}: p={r['prompt']} TTFT={r['ttft_ms']}ms "
                        f"dec={r['tok_s']:.1f} tok/s vram_after={va} GiB peak={mon.peak_gib} GiB",
                        flush=True,
                    )
            rec["vram_peak_gib"] = mon.peak_gib
            rec["vram_peak_delta_gib"] = _delta(mon.peak_gib, vb)
            return rec

        results[mode] = run_session(ytxt, run_vis, gpu_card=args.gpu_card)
    out = args.out or (ROOT / "vision_16gb_results.json")
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"\nWrote {out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-card", default=None, help="Target DRM card (e.g. card1; defaults to GPU_CARD / ROCR_VISIBLE_DEVICES)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("vram", help="Verify VRAM budgets under hard gpu-memory-mib caps")
    p1.add_argument("--out", type=Path)
    p2 = sub.add_parser("speed", help="Measure short decode + 32K/128K prefill and decode speed")
    p2.add_argument("--out", type=Path)
    p3 = sub.add_parser("vision", help="Measure image input TTFT (512x512, 1024x1024, 1920x1080)")
    p3.add_argument("--cap-mib", type=int, default=14336, help="Hard VRAM cap for vision: ram (0 = no cap)")
    p3.add_argument("--compare-vram", action="store_true", help="Also run vision-tower-placement: vram (needs >16 GB)")
    p3.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.cmd == "vram":
        cmd_vram(args)
    elif args.cmd == "speed":
        cmd_speed(args)
    else:
        cmd_vision(args)


if __name__ == "__main__":
    main()
