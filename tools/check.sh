#!/usr/bin/env bash
# Static validation and offline regression tests without requiring a GPU or model file.
set -euo pipefail
cd "$(dirname "$0")/.."

for script in run.sh tools/*.sh; do
    bash -n "$script"
done
./run.sh help >/dev/null
python3 tools/vram_monitor.py
python3 tools/bench_quality.py --selftest
python3 tools/bench_kld.py --selftest
python3 tools/bench_16gb.py --help >/dev/null

tmp_run=$(mktemp -d)
trap 'rm -rf "$tmp_run"' EXIT

# 1) Verify BUILD_DIR rejects "." and ".." across all scripts.
for bad_bd in "." ".."; do
    if BUILD_DIR="$bad_bd" ./run.sh stop >/dev/null 2>&1; then
        echo "FAIL: run.sh accepted BUILD_DIR=$bad_bd" >&2; exit 1
    fi
    if BUILD_DIR="$bad_bd" ./tools/build.sh configure >/dev/null 2>&1; then
        echo "FAIL: build.sh accepted BUILD_DIR=$bad_bd" >&2; exit 1
    fi
    if BUILD_DIR="$bad_bd" ./tools/test.sh >/dev/null 2>&1; then
        echo "FAIL: test.sh accepted BUILD_DIR=$bad_bd" >&2; exit 1
    fi
    if BUILD_DIR="$bad_bd" python3 tools/bench_16gb.py --help >/dev/null 2>&1; then
        echo "FAIL: bench_16gb.py accepted BUILD_DIR=$bad_bd" >&2; exit 1
    fi
    if BUILD_DIR="$bad_bd" python3 tools/bench_kld.py --help >/dev/null 2>&1; then
        echo "FAIL: bench_kld.py accepted BUILD_DIR=$bad_bd" >&2; exit 1
    fi
done

# 2) Verify symlink RUN_DIR is rejected without mutating target permissions, and `help` never touches RUN_DIR.
mkdir -m 755 "$tmp_run/real_target"
ln -s "$tmp_run/real_target" "$tmp_run/sym_run"
RUN_DIR="$tmp_run/sym_run" ./run.sh help >/dev/null
if [[ $(stat -c '%a' "$tmp_run/real_target") != 755 ]]; then
    echo "FAIL: run.sh help mutated symlink RUN_DIR target permissions" >&2; exit 1
fi
if RUN_DIR="$tmp_run/sym_run" ./run.sh stop >/dev/null 2>&1; then
    echo "FAIL: run.sh stop accepted symlink RUN_DIR" >&2; exit 1
fi
if [[ $(stat -c '%a' "$tmp_run/real_target") != 755 ]]; then
    echo "FAIL: run.sh stop mutated symlink RUN_DIR target permissions" >&2; exit 1
fi

# 3) Verify run.sh refuses invalid / stale PIDs (0, 1, mismatched exe/ticks) without signalling anything.
mkdir -m 700 "$tmp_run/pid_run"
printf '0\t12345\t/bin/true\n' >"$tmp_run/pid_run/server.state"
if RUN_DIR="$tmp_run/pid_run" ./run.sh stop >/dev/null 2>&1; then
    echo "FAIL: run.sh stop unexpectedly succeeded on PID 0" >&2; exit 1
fi
printf '1\t1\t/sbin/init\n' >"$tmp_run/pid_run/server.state"
if RUN_DIR="$tmp_run/pid_run" ./run.sh stop >/dev/null 2>&1; then
    echo "FAIL: run.sh stop unexpectedly succeeded on PID 1" >&2; exit 1
fi
printf '%s\t0\t/nonexistent/radiance\n' "$$" >"$tmp_run/pid_run/server.state"
if RUN_DIR="$tmp_run/pid_run" ./run.sh stop >/dev/null 2>&1; then
    echo "FAIL: run.sh stop unexpectedly succeeded on mismatched exe/ticks" >&2; exit 1
fi

# 4) Delayed-exec regression test + CHECKPOINT_SLOTS / VRAM_CAP_MIB override tests for run.sh:
#    A 150 ms delay before execve into the target ELF must record the ELF (not bash), start cleanly,
#    and stop that exact process cleanly with no orphan surviving.
mock_repo="$tmp_run/mock_repo"
mkdir -p "$mock_repo/configs" "$mock_repo/radiance/build-hip/bin" "$mock_repo/radiance/build-hip/radiance_home" \
         "$mock_repo/radiance/deploy/chat-templates" "$tmp_run/mock_bin"
cp run.sh "$mock_repo/run.sh"
cp configs/muse-i4r-256k.yaml "$mock_repo/configs/"
cp radiance/deploy/chat-templates/muse-glimmer-1.5-chat-template.jinja "$mock_repo/radiance/deploy/chat-templates/"
cp "$(command -v sleep)" "$mock_repo/radiance/build-hip/bin/radiance"
: >"$tmp_run/dummy.rad"
cat >"$tmp_run/mock_bin/nohup" <<'SH'
#!/usr/bin/env bash
bin=$1
sleep 0.15
exec "$bin" 30
SH
cat >"$tmp_run/mock_bin/curl" <<'SH'
#!/usr/bin/env bash
exit 0
SH
cat >"$tmp_run/mock_bin/ss" <<'SH'
#!/usr/bin/env bash
exit 0
SH
chmod +x "$tmp_run/mock_bin/nohup" "$tmp_run/mock_bin/curl" "$tmp_run/mock_bin/ss" "$mock_repo/run.sh"
mkdir -m 700 "$tmp_run/exec_run"
# 4a) Reject invalid PORT and CHECKPOINT_SLOTS values cleanly before launching.
for bad_port in "0" "65536" "-1" "08080" "abc"; do
    if RUN_DIR="$tmp_run/exec_run" CHECK=1 PORT="$bad_port" \
        MODEL_PATH="$tmp_run/dummy.rad" "$mock_repo/run.sh" muse-i4r-256k >/dev/null 2>&1; then
        echo "FAIL: run.sh accepted invalid PORT=$bad_port" >&2; exit 1
    fi
done
for bad_ckpt in "-1" "foo" "16.5" "01" "99999999999999999999999"; do
    if RUN_DIR="$tmp_run/exec_run" CHECK=1 CHECKPOINT_SLOTS="$bad_ckpt" \
        MODEL_PATH="$tmp_run/dummy.rad" "$mock_repo/run.sh" muse-i4r-256k >/dev/null 2>&1; then
        echo "FAIL: run.sh accepted invalid CHECKPOINT_SLOTS=$bad_ckpt" >&2; exit 1
    fi
done
# 4b) Verify CHECK=1 reports overridden PORT and CHECKPOINT_SLOTS (int, auto, 0) and cleans up temp YAML.
port_chk=$(RUN_DIR="$tmp_run/exec_run" CHECK=1 PORT=8080 \
    MODEL_PATH="$tmp_run/dummy.rad" "$mock_repo/run.sh" muse-i4r-256k)
if ! grep -Fq "http://127.0.0.1:8080/v1" <<< "$port_chk"; then
    echo "FAIL: CHECK=1 did not report overridden PORT=8080 (got: $port_chk)" >&2; exit 1
fi
for want_ckpt in "16" "auto" "0"; do
    chk_out=$(RUN_DIR="$tmp_run/exec_run" CHECK=1 CHECKPOINT_SLOTS="$want_ckpt" \
        MODEL_PATH="$tmp_run/dummy.rad" "$mock_repo/run.sh" muse-i4r-256k)
    if ! grep -Fxq "checkpoint-slots: $want_ckpt" <<< "$chk_out"; then
        echo "FAIL: CHECK=1 did not report checkpoint-slots: $want_ckpt (got: $chk_out)" >&2; exit 1
    fi
done
if compgen -G "$tmp_run/exec_run/override-*.yaml" >/dev/null; then
    echo "FAIL: run.sh left behind override-*.yaml after CHECK=1" >&2; exit 1
fi
# 4c) Verify combined PORT + VRAM_CAP_MIB + CHECKPOINT_SLOTS + delayed-exec start/stop.
PATH="$tmp_run/mock_bin:$PATH" RUN_DIR="$tmp_run/exec_run" BACKGROUND=1 \
    PORT=8080 VRAM_CAP_MIB=14336 CHECKPOINT_SLOTS=16 \
    MODEL_PATH="$tmp_run/dummy.rad" "$mock_repo/run.sh" muse-i4r-256k >/dev/null
python3 - "$tmp_run/exec_run/active.yaml" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
assert cfg["server"]["port"] == 8080, cfg["server"]
assert cfg["memory"]["gpu-memory-mib"] == 14336, cfg["memory"]
assert cfg["models"]["muse-glimmer-1.5"]["checkpoint-slots"] == 16, cfg["models"]
PY
if compgen -G "$tmp_run/exec_run/override-*.yaml" >/dev/null; then
    echo "FAIL: run.sh left behind override-*.yaml after BACKGROUND=1" >&2; exit 1
fi
IFS=$'\t' read -r m_pid m_ticks m_exe <"$tmp_run/exec_run/server.state"
want_exe=$(readlink -f "$mock_repo/radiance/build-hip/bin/radiance")
if [[ $m_exe != "$want_exe" ]]; then
    echo "FAIL: delayed exec recorded wrong exe: got=$m_exe want=$want_exe" >&2
    kill -9 "$m_pid" >/dev/null 2>&1 || true
    exit 1
fi
RUN_DIR="$tmp_run/exec_run" "$mock_repo/run.sh" stop
if [[ -r /proc/$m_pid/stat ]]; then
    raw_st=$(<"/proc/$m_pid/stat")
    rest_st=${raw_st##*) }
    read -r pstate _ <<< "$rest_st"
    if [[ $pstate != Z && $pstate != X ]]; then
        echo "FAIL: delayed exec child pid $m_pid still alive (state=$pstate) after stop" >&2
        kill -9 "$m_pid" >/dev/null 2>&1 || true
        exit 1
    fi
fi
if [[ -e $tmp_run/exec_run/server.state ]]; then
    echo "FAIL: server.state not removed after clean stop" >&2; exit 1
fi
# 4d) Verify CHECKPOINT_SLOTS=auto writes literal "auto" into active.yaml.
PATH="$tmp_run/mock_bin:$PATH" RUN_DIR="$tmp_run/exec_run" BACKGROUND=1 \
    CHECKPOINT_SLOTS=auto \
    MODEL_PATH="$tmp_run/dummy.rad" "$mock_repo/run.sh" muse-i4r-256k >/dev/null
python3 - "$tmp_run/exec_run/active.yaml" <<'PY'
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
assert cfg["models"]["muse-glimmer-1.5"]["checkpoint-slots"] == "auto", cfg["models"]
PY
RUN_DIR="$tmp_run/exec_run" "$mock_repo/run.sh" stop

# 5) Docker communication-error & read-only logs tests for run.sh + smoke.sh stop-failure propagation.
mkdir -m 700 "$tmp_run/dk_run"
mkdir -p "$tmp_run/dk_err_bin" "$tmp_run/dk_stoperr_bin" "$tmp_run/smoke_mock"
fake_cid="0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
printf '%s\n' "$fake_cid" >"$tmp_run/dk_run/container.id"
cat >"$tmp_run/dk_err_bin/docker" <<'SH'
#!/usr/bin/env bash
echo "Cannot connect to the Docker daemon" >&2
exit 1
SH
cat >"$tmp_run/dk_stoperr_bin/docker" <<'SH'
#!/usr/bin/env bash
if [[ $1 == inspect ]]; then
    echo "1"
    exit 0
fi
echo "Docker daemon communication error" >&2
exit 1
SH
chmod +x "$tmp_run/dk_err_bin/docker" "$tmp_run/dk_stoperr_bin/docker"

# 5a) inspect failure on logs and stop must exit non-zero AND preserve container.id.
if PATH="$tmp_run/dk_err_bin:$PATH" USE_DOCKER=1 RUN_DIR="$tmp_run/dk_run" ./run.sh logs >/dev/null 2>&1; then
    echo "FAIL: run.sh logs succeeded despite Docker daemon error" >&2; exit 1
fi
[[ -f $tmp_run/dk_run/container.id ]] || { echo "FAIL: run.sh logs deleted container.id on Docker error" >&2; exit 1; }
if PATH="$tmp_run/dk_err_bin:$PATH" USE_DOCKER=1 RUN_DIR="$tmp_run/dk_run" ./run.sh stop >/dev/null 2>&1; then
    echo "FAIL: run.sh stop succeeded despite Docker daemon error" >&2; exit 1
fi
[[ -f $tmp_run/dk_run/container.id ]] || { echo "FAIL: run.sh stop deleted container.id on inspect error" >&2; exit 1; }

# 5b) inspect succeeds (label=1), then stop/rm/ps all fail -> must exit non-zero AND preserve container.id.
if PATH="$tmp_run/dk_stoperr_bin:$PATH" USE_DOCKER=1 RUN_DIR="$tmp_run/dk_run" ./run.sh stop >/dev/null 2>&1; then
    echo "FAIL: run.sh stop succeeded when stop/rm/ps failed" >&2; exit 1
fi
[[ -f $tmp_run/dk_run/container.id ]] || { echo "FAIL: run.sh stop deleted container.id when removal unconfirmed" >&2; exit 1; }

# 5c) Truncated 12-hex CID in container.id must be rejected on logs/stop/start without modifying container.id.
mkdir -m 700 "$tmp_run/dk_short_run"
printf '0123456789ab\n' >"$tmp_run/dk_short_run/container.id"
if PATH="$tmp_run/dk_stoperr_bin:$PATH" USE_DOCKER=1 RUN_DIR="$tmp_run/dk_short_run" ./run.sh stop >/dev/null 2>&1; then
    echo "FAIL: run.sh stop accepted truncated 12-hex container.id" >&2; exit 1
fi
[[ $(<"$tmp_run/dk_short_run/container.id") == "0123456789ab" ]] || { echo "FAIL: run.sh stop altered truncated container.id" >&2; exit 1; }
if PATH="$tmp_run/dk_stoperr_bin:$PATH" USE_DOCKER=1 RUN_DIR="$tmp_run/dk_short_run" ./run.sh logs >/dev/null 2>&1; then
    echo "FAIL: run.sh logs accepted truncated 12-hex container.id" >&2; exit 1
fi
[[ $(<"$tmp_run/dk_short_run/container.id") == "0123456789ab" ]] || { echo "FAIL: run.sh logs altered truncated container.id" >&2; exit 1; }

# 5d) Docker startup must NOT report READY when docker inspect fails even if /health returns 200;
#     if cleanup is also unconfirmed, container.id must be preserved and exit non-zero.
mkdir -p "$tmp_run/dk_start_bin" "$mock_repo/radiance/build-hip-docker/bin" "$mock_repo/radiance/build-hip-docker/radiance_home"
cp "$mock_repo/radiance/build-hip/bin/radiance" "$mock_repo/radiance/build-hip-docker/bin/radiance"
cp "$tmp_run/mock_bin/curl" "$tmp_run/dk_start_bin/curl"
cp "$tmp_run/mock_bin/ss" "$tmp_run/dk_start_bin/ss"
cp run.sh "$mock_repo/run.sh"
chmod +x "$mock_repo/run.sh"
cat >"$tmp_run/dk_start_bin/docker" <<'SH'
#!/usr/bin/env bash
if [[ $1 == run ]]; then
    echo "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
    exit 0
fi
echo "Docker inspect/rm communication error" >&2
exit 1
SH
chmod +x "$tmp_run/dk_start_bin/docker"
mkdir -m 700 "$tmp_run/dk_start_run"
if PATH="$tmp_run/dk_start_bin:$PATH" USE_DOCKER=1 STARTUP_TIMEOUT_S=1 RUN_DIR="$tmp_run/dk_start_run" \
    MODEL_PATH="$tmp_run/dummy.rad" "$mock_repo/run.sh" muse-i4r-256k >/dev/null 2>&1; then
    echo "FAIL: run.sh reported READY despite docker inspect error" >&2; exit 1
fi
[[ -f $tmp_run/dk_start_run/container.id ]] || { echo "FAIL: run.sh deleted container.id when startup cleanup unconfirmed" >&2; exit 1; }
# Also verify start refuses to overwrite truncated 12-hex container.id.
if PATH="$tmp_run/dk_start_bin:$PATH" USE_DOCKER=1 STARTUP_TIMEOUT_S=1 RUN_DIR="$tmp_run/dk_short_run" \
    MODEL_PATH="$tmp_run/dummy.rad" "$mock_repo/run.sh" muse-i4r-256k >/dev/null 2>&1; then
    echo "FAIL: run.sh start overwrote truncated 12-hex container.id" >&2; exit 1
fi
[[ $(<"$tmp_run/dk_short_run/container.id") == "0123456789ab" ]] || { echo "FAIL: run.sh start altered truncated container.id" >&2; exit 1; }

# 5e) smoke.sh must exit non-zero when smoke.py succeeds but run.sh stop fails.
mkdir -p "$tmp_run/smoke_mock/configs" "$tmp_run/smoke_mock/tools"
cp configs/muse-i4r-256k.yaml "$tmp_run/smoke_mock/configs/"
cp tools/smoke.sh "$tmp_run/smoke_mock/tools/smoke.sh"
cat >"$tmp_run/smoke_mock/run.sh" <<'SH'
#!/usr/bin/env bash
if [[ $1 == stop ]]; then
    echo "mock stop failure" >&2
    exit 1
fi
exit 0
SH
cat >"$tmp_run/smoke_mock/tools/smoke.py" <<'PY'
import sys
sys.exit(0)
PY
chmod +x "$tmp_run/smoke_mock/run.sh" "$tmp_run/smoke_mock/tools/smoke.sh"
mkdir -m 700 "$tmp_run/smoke_run"
if RUN_DIR="$tmp_run/smoke_run" "$tmp_run/smoke_mock/tools/smoke.sh" muse-i4r-256k >/dev/null 2>&1; then
    echo "FAIL: smoke.sh exited 0 even though run.sh stop failed" >&2; exit 1
fi

python3 - <<'PY'
from pathlib import Path
import yaml

for path in sorted(Path("tools").glob("*.py")):
    compile(path.read_bytes(), str(path), "exec")

configs = sorted(Path("configs").rglob("*.yaml"))
if not configs:
    raise SystemExit("No YAML files found in configs/")
for path in configs:
    cfg = yaml.safe_load(path.read_bytes())
    srv = cfg["server"]
    if srv["host"] != "127.0.0.1" or "api-key" in srv:
        raise SystemExit(f"{path}: default configs must bind 127.0.0.1 with no api-key")
    if not isinstance(srv["port"], int) or not 1 <= srv["port"] <= 65535:
        raise SystemExit(f"{path}: invalid server.port")
    mem = cfg.get("memory") or {}
    qr = mem.get("queue-reserve")
    if qr is not None and not (1 <= qr <= 4):
        raise SystemExit(f"{path}: 16 GB presets should set memory.queue-reserve in 1..4 (got {qr})")
    models = cfg.get("models") or {}
    if not models:
        raise SystemExit(f"{path}: empty models block")
    for mid, m in models.items():
        if not m.get("model"):
            raise SystemExit(f"{path}: {mid} requires model")
        if m.get("kv-cache-dtype") not in ("i4r", "i6r"):
            raise SystemExit(f"{path}: 16 GB presets must use i4r or i6r KV cache ({mid})")
        if "media-cache-mib" in m:
            raise SystemExit(f"{path}: unsupported key media-cache-mib in upstream v2.12.1 ({mid})")
print(f"OK: Bash, Python, BUILD_DIR/RUN_DIR/PID/delayed-exec guards, {len(configs)} 16GB YAML configs")
PY
