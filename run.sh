#!/usr/bin/env bash
# Launch 16 GB AMD RDNA4 presets (RX 9060 XT gfx1200 / RX 9070 & 9070 XT gfx1201 / simulated cap on R9700).
# Native ROCm is the default; set USE_DOCKER=1 to run in a Docker container.
set -euo pipefail
cd "$(dirname "$0")"

name=radiance-16gb
rad=${RAD_DIR:-$HOME/.local/share/radiance}
use_docker=${USE_DOCKER:-0}
image=${DOCKER_IMAGE:-rocm/dev-ubuntu-24.04}

fail() { echo "$*" >&2; exit 1; }

usage() {
    cat <<'HELP'
Usage:
  ./run.sh muse-i6r-256k      # 256K i6r KV + DFlash2 ON + Vision RAM (near-BF16 accuracy)
  ./run.sh muse-i4r-256k      # 256K i4r KV + DFlash2 ON + Vision RAM (desktop headroom)
  ./run.sh muse-i4r-512k      # 512K i4r KV + DFlash2 ON + Vision RAM (long context)
  ./run.sh muse-i4r-512k-d0   # 512K i4r KV + DFlash2 OFF + Vision RAM (minimum VRAM)
  ./run.sh stop | logs

Environment variables:
  MODEL_PATH        Explicit path to muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad
  RAD_DIR           Radiance data root (default: $HOME/.local/share/radiance)
  BUILD_DIR         Build directory name inside radiance/ (default: build-hip / build-hip-docker)
  RUN_DIR           Per-user runtime state/log dir (default: $XDG_RUNTIME_DIR/radiance-16gb)
  PORT              Override listening port (default: 8071 from preset YAML)
  VRAM_CAP_MIB      Force a hard VRAM budget in MiB (e.g. VRAM_CAP_MIB=14336 on a 32 GB GPU)
  CHECKPOINT_SLOTS  Override prefix-cache checkpoint slots in host RAM (N or auto; 0 VRAM cost)
  BACKGROUND=1      Start native server in background and wait for /health
  USE_DOCKER=1      Run inside Docker instead of native ROCm (uses DOCKER_IMAGE)
  DOCKER_IMAGE      ROCm image when USE_DOCKER=1 (default: rocm/dev-ubuntu-24.04)
  CHECK=1           Validate preset and resolved paths without launching
HELP
}

preset=${1:-help}
case "$preset" in
    help|-h|--help) usage; exit 0 ;;
esac

if [[ $use_docker == 1 ]]; then
    build_dir=${BUILD_DIR:-build-hip-docker}
else
    build_dir=${BUILD_DIR:-build-hip}
fi
if [[ ! $build_dir =~ ^[A-Za-z0-9._-]+$ || $build_dir == . || $build_dir == .. ]]; then
    echo "Invalid BUILD_DIR: $build_dir" >&2
    exit 2
fi
rad_root=$(realpath -m "$PWD/radiance")
build_abs=$(realpath -m "$rad_root/$build_dir")
if [[ $(dirname "$build_abs") != "$rad_root" ]]; then
    echo "BUILD_DIR escapes radiance/: $build_dir" >&2
    exit 2
fi
build="radiance/$build_dir"

if [[ -n ${RUN_DIR:-} ]]; then
    run_dir=$RUN_DIR
elif [[ -n ${XDG_RUNTIME_DIR:-} && -d $XDG_RUNTIME_DIR && ! -L $XDG_RUNTIME_DIR && -O $XDG_RUNTIME_DIR && -w $XDG_RUNTIME_DIR ]]; then
    run_dir="$XDG_RUNTIME_DIR/$name"
else
    cache_base="$HOME/.cache/$name"
    [[ ! -L $cache_base ]] || fail "Refusing symlink cache dir: $cache_base"
    if [[ ! -e $cache_base ]]; then
        mkdir -p -m 700 "$cache_base"
    fi
    run_dir="$cache_base/run"
fi

# Validate RUN_DIR before touching permissions: never chmod an arbitrary pre-existing path or symlink.
ensure_run_dir() {
    if [[ -L $run_dir ]]; then
        fail "Refusing symlink RUN_DIR: $run_dir"
    fi
    if [[ -e $run_dir ]]; then
        [[ -d $run_dir ]] || fail "RUN_DIR is not a directory: $run_dir"
        [[ -O $run_dir && -w $run_dir ]] || fail "RUN_DIR must be owned and writable by current user: $run_dir"
        local perm
        perm=$(stat -c '%a' "$run_dir")
        if (( (8#$perm & 077) != 0 )); then
            fail "Unsafe RUN_DIR permissions ($perm; require 0700 or tighter): $run_dir"
        fi
    else
        local parent
        parent=$(dirname "$run_dir")
        [[ ! -L $parent ]] || fail "Refusing symlink parent of RUN_DIR: $parent"
        [[ -d $parent && -w $parent ]] || fail "Parent of RUN_DIR does not exist or is not writable: $parent"
        mkdir -m 700 "$run_dir"
    fi
}
ensure_run_dir

state_file="$run_dir/server.state"
log_file="$run_dir/server.log"
lock_file="$run_dir/server.lock"
native_cfg_file="$run_dir/active.yaml"
cid_file="$run_dir/container.id"
dir_hash=$(printf '%s' "$run_dir" | sha256sum | cut -c1-8)
container_name="${name}-${dir_hash}"

# Print "<start_ticks>\t<exe_path>" for a live (non-zombie) PID > 1, or return 1.
proc_identity() {
    local p=$1
    [[ $p =~ ^[1-9][0-9]*$ && $p -gt 1 && -r /proc/$p/stat ]] || return 1
    local exe raw rest state ticks
    exe=$(readlink -f "/proc/$p/exe" 2>/dev/null || true)
    [[ -n $exe ]] || return 1
    raw=$(<"/proc/$p/stat") 2>/dev/null || return 1
    rest=${raw##*) }
    read -r state _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ticks _ <<< "$rest"
    [[ $state != Z && $state != X && $ticks =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$ticks" "$exe"
}

proc_start_ticks() {
    local p=$1
    [[ $p =~ ^[1-9][0-9]*$ && $p -gt 1 && -r /proc/$p/stat ]] || return 1
    local raw rest state ticks
    raw=$(<"/proc/$p/stat") 2>/dev/null || return 1
    rest=${raw##*) }
    read -r state _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ticks _ <<< "$rest"
    [[ $state != Z && $state != X && $ticks =~ ^[0-9]+$ ]] || return 1
    printf '%s\n' "$ticks"
}

is_matching_proc() {
    local p=$1 want_ticks=$2 want_exe=$3
    [[ $p =~ ^[1-9][0-9]*$ && $p -gt 1 && $want_ticks =~ ^[0-9]+$ && -n $want_exe ]] || return 1
    local cur cur_ticks cur_exe
    cur=$(proc_identity "$p") || return 1
    IFS=$'\t' read -r cur_ticks cur_exe <<< "$cur"
    [[ $cur_ticks == "$want_ticks" ]] || return 1
    [[ $cur_exe == "$want_exe" || $cur_exe == "$want_exe (deleted)" ]]
}

# Wait briefly for a freshly forked background child to complete execve into $want_exe.
# Prints "<start_ticks>\t<actual_exe>" on success; kills & reaps the still-matching child on failure.
wait_for_exec_identity() {
    local p=$1 want_exe=$2 init_ticks="" cur cur_ticks cur_exe
    for ((i=0; i<50; ++i)); do
        cur=$(proc_identity "$p" || true)
        if [[ -z $cur ]]; then
            return 1
        fi
        IFS=$'\t' read -r cur_ticks cur_exe <<< "$cur"
        if [[ -z $init_ticks ]]; then
            init_ticks=$cur_ticks
        elif [[ $cur_ticks != "$init_ticks" ]]; then
            return 1
        fi
        if [[ $cur_exe == "$want_exe" || $cur_exe == "$want_exe (deleted)" ]]; then
            printf '%s\t%s\n' "$init_ticks" "$cur_exe"
            return 0
        fi
        sleep 0.1
    done
    # Timed out before reaching $want_exe: clean up the exact child we spawned so no orphan remains.
    if [[ -n $init_ticks ]] && [[ $(proc_start_ticks "$p" || true) == "$init_ticks" ]]; then
        kill -TERM "$p" >/dev/null 2>&1 || true
        for ((i=0; i<20; ++i)); do
            [[ $(proc_start_ticks "$p" || true) == "$init_ticks" ]] || break
            sleep 0.1
        done
        if [[ $(proc_start_ticks "$p" || true) == "$init_ticks" ]]; then
            kill -KILL "$p" >/dev/null 2>&1 || true
        fi
    fi
    wait "$p" >/dev/null 2>&1 || true
    return 1
}

read_state() {
    [[ -f $state_file && ! -L $state_file ]] || return 1
    IFS=$'\t' read -r saved_pid saved_ticks saved_exe < "$state_file" || return 1
    [[ $saved_pid =~ ^[1-9][0-9]*$ && $saved_pid -gt 1 && $saved_ticks =~ ^[0-9]+$ && -n $saved_exe ]]
}

stop_native() {
    local saved_pid saved_ticks saved_exe
    if ! read_state; then
        rm -f "$state_file" "$native_cfg_file"
        return 1
    fi
    if is_matching_proc "$saved_pid" "$saved_ticks" "$saved_exe"; then
        kill -TERM "$saved_pid" >/dev/null 2>&1 || true
        local stopped=0
        for ((i=0; i<30; ++i)); do
            if ! is_matching_proc "$saved_pid" "$saved_ticks" "$saved_exe"; then
                stopped=1
                break
            fi
            sleep 1
        done
        if (( ! stopped )) && is_matching_proc "$saved_pid" "$saved_ticks" "$saved_exe"; then
            kill -KILL "$saved_pid" >/dev/null 2>&1 || true
            for ((i=0; i<5; ++i)); do
                if ! is_matching_proc "$saved_pid" "$saved_ticks" "$saved_exe"; then
                    stopped=1
                    break
                fi
                sleep 1
            done
        fi
        if (( ! stopped )) && is_matching_proc "$saved_pid" "$saved_ticks" "$saved_exe"; then
            echo "Failed to stop radiance process (pid $saved_pid); keeping $state_file" >&2
            return 2
        fi
        rm -f "$state_file" "$native_cfg_file"
        return 0
    fi
    # Stale state file (process exited or PID reused by another process) — clean up without signalling.
    rm -f "$state_file" "$native_cfg_file"
    return 1
}

# Pure read-only lookup of the recorded 64-hex container ID (never mutates $cid_file).
# Exit codes: 0 = valid 64-hex CID printed, 1 = no cid_file present, 2 = invalid/truncated/symlink cid_file.
read_recorded_cid() {
    if [[ -L $cid_file ]]; then
        echo "Refusing symlink container.id: $cid_file" >&2
        return 2
    fi
    [[ -f $cid_file ]] || return 1
    local cid
    cid=$(<"$cid_file")
    if [[ ! $cid =~ ^[0-9a-f]{64}$ ]]; then
        echo "Invalid or non-full container ID in $cid_file (expected 64 lowercase hex chars); refusing to modify" >&2
        return 2
    fi
    printf '%s\n' "$cid"
}

# Return 0 only when Docker responds cleanly AND the full 64-hex CID is absent from `docker ps -aq --no-trunc`.
docker_cid_absent() {
    local cid=$1 list
    [[ $cid =~ ^[0-9a-f]{64}$ ]] || return 1
    list=$(docker ps -aq --no-trunc 2>/dev/null) || return 1
    ! grep -Fxq "$cid" <<< "$list"
}

# Check label radiance.16gb=1 on a recorded 64-hex CID without side effects.
# Exit codes: 0 = verified owned, 1 = provably absent, 2 = exists without label, 3 = docker query error.
docker_check_owned() {
    local cid=$1 lbl
    [[ $cid =~ ^[0-9a-f]{64}$ ]] || return 3
    if lbl=$(docker inspect --format '{{index .Config.Labels "radiance.16gb"}}' "$cid" 2>/dev/null); then
        [[ $lbl == 1 ]] && return 0
        return 2
    fi
    if docker_cid_absent "$cid"; then
        return 1
    fi
    return 3
}

case "$preset" in
    stop)
        exec 9>"$lock_file"
        flock -x 9
        if [[ $use_docker != 1 ]]; then
            rc=0
            stop_native || rc=$?
            if (( rc == 0 )); then
                exit 0
            elif (( rc == 2 )); then
                exit 1
            fi
            fail "No running native radiance-16gb server recorded in $run_dir (for Docker, run USE_DOCKER=1 ./run.sh stop)"
        fi
        cid_rc=0
        id=$(read_recorded_cid) || cid_rc=$?
        if (( cid_rc == 2 )); then
            exit 1
        elif (( cid_rc != 0 )) || [[ -z $id ]]; then
            fail "No Docker radiance-16gb container recorded in $run_dir"
        fi
        own_rc=0
        docker_check_owned "$id" || own_rc=$?
        case "$own_rc" in
            0) ;;
            1)
                rm -f "$cid_file"
                fail "Recorded container $id no longer exists (removed stale container.id)" ;;
            2)
                fail "Container $id does not carry label radiance.16gb=1; refusing to stop (keeping $cid_file)" ;;
            *)
                fail "Cannot verify container $id via Docker; keeping $cid_file" ;;
        esac
        docker stop -t 60 "$id" >/dev/null 2>&1 || true
        if docker rm "$id" >/dev/null 2>&1 || docker_cid_absent "$id"; then
            rm -f "$cid_file"
            exit 0
        fi
        fail "Failed to stop/remove container $id or confirm its absence; keeping $cid_file" ;;
    logs)
        if [[ $use_docker != 1 ]]; then
            [[ -f $log_file && ! -L $log_file ]] || fail "No native log file found in $run_dir (for Docker, run USE_DOCKER=1 ./run.sh logs)"
            exec tail -n 100 -f "$log_file"
        fi
        cid_rc=0
        id=$(read_recorded_cid) || cid_rc=$?
        if (( cid_rc == 2 )); then
            exit 1
        elif (( cid_rc != 0 )) || [[ -z $id ]]; then
            fail "No Docker container recorded in $run_dir"
        fi
        own_rc=0
        docker_check_owned "$id" || own_rc=$?
        case "$own_rc" in
            0) exec docker logs -f "$id" ;;
            1) fail "Recorded container $id no longer exists (run USE_DOCKER=1 ./run.sh stop to clear)" ;;
            2) fail "Container $id does not carry label radiance.16gb=1" ;;
            *) fail "Cannot query Docker for container $id" ;;
        esac ;;
    muse-i6r-256k|muse-i4r-256k|muse-i4r-512k|muse-i4r-512k-d0)
        cfg="configs/$preset.yaml" ;;
    *) fail "Unknown preset: $preset (run ./run.sh help)" ;;
esac

[[ -f $cfg ]] || fail "Config not found: $cfg"
port=$(awk '$1=="port:" {print $2; exit}' "$cfg")
[[ $port =~ ^[0-9]+$ ]] || fail "Could not parse port from $cfg"

resolve_model() {
    local rel=${1#/rad/rad/}
    local base=${rel##*/}
    if [[ -n ${MODEL_PATH:-} ]]; then
        printf '%s\n' "$MODEL_PATH"
        return
    fi
    for cand in "$rad/rad/$rel" "$rad/$base" "$PWD/models/$base"; do
        if [[ -r $cand && -f $cand ]]; then
            printf '%s\n' "$cand"
            return
        fi
    done
    printf '%s\n' "$rad/rad/$rel"
}

cfg_src="$PWD/$cfg"
tmp_cfg=
cleanup_tmp() { rm -f ${tmp_cfg:+"$tmp_cfg"}; }
trap cleanup_tmp EXIT

if [[ -n ${PORT:-} ]]; then
    [[ $PORT =~ ^[1-9][0-9]*$ ]] && (( PORT >= 1 && PORT <= 65535 )) || fail 'PORT must be an integer between 1 and 65535'
    port=$PORT
fi
if [[ -n ${VRAM_CAP_MIB:-} ]]; then
    [[ $VRAM_CAP_MIB =~ ^[0-9]+$ ]] || fail 'VRAM_CAP_MIB must be an integer (MiB)'
fi
if [[ -n ${CHECKPOINT_SLOTS:-} ]]; then
    [[ $CHECKPOINT_SLOTS =~ ^(auto|0|[1-9][0-9]*)$ ]] || fail 'CHECKPOINT_SLOTS must be "auto" or a non-negative integer'
fi
if [[ -n ${PORT:-} || -n ${VRAM_CAP_MIB:-} || -n ${CHECKPOINT_SLOTS:-} ]]; then
    tmp_cfg=$(mktemp "$run_dir/override-XXXXXX.yaml")
    python3 - "$cfg_src" "$tmp_cfg" "${VRAM_CAP_MIB:-}" "${CHECKPOINT_SLOTS:-}" "${PORT:-}" <<'PY'
import sys, yaml
src, dst, cap, ckpt, port_ov = sys.argv[1:6]
data = yaml.safe_load(open(src))
if port_ov:
    srv = data.setdefault("server", {})
    srv["port"] = int(port_ov)
if cap:
    mem = data.setdefault("memory", {})
    mem.pop("gpu-headroom-mib", None)
    mem["gpu-memory-mib"] = int(cap)
if ckpt:
    val = "auto" if ckpt == "auto" else int(ckpt)
    if isinstance(val, int) and val > (1 << 63) - 1:
        raise SystemExit("CHECKPOINT_SLOTS exceeds int64 range")
    models = data.get("models") or {}
    if not isinstance(models, dict) or not models:
        raise SystemExit("Config has no models block for CHECKPOINT_SLOTS")
    for m in models.values():
        if isinstance(m, dict):
            m["checkpoint-slots"] = val
open(dst, "w").write(yaml.safe_dump(data, sort_keys=False))
PY
    cfg_src=$tmp_cfg
fi

mounts=()
resolved_model=
resolved_template=
while read -r key file; do
    case "$file" in
        /rad/rad/*)
            path=$(resolve_model "$file")
            resolved_model=$path
            [[ -r $path && -f $path ]] || fail "Model not found: $path (download the .rad file or set MODEL_PATH / RAD_DIR)"
            ;;
        /work/*)
            path="$PWD/${file#/work/}"
            resolved_template=$path
            [[ -r $path && -f $path ]] || fail "File not found: $path"
            ;;
        *) fail "Unsupported config path: $file" ;;
    esac
    mounts+=(-v "$path:$file:ro")
done < <(awk '$1=="model:" || $1=="override-chat-template:" {print $1, $2}' "$cfg")

echo "$preset  $cfg  http://127.0.0.1:$port/v1${VRAM_CAP_MIB:+  (VRAM_CAP=${VRAM_CAP_MIB} MiB)}${CHECKPOINT_SLOTS:+  (CHECKPOINT_SLOTS=${CHECKPOINT_SLOTS})}"
if [[ ${CHECK:-0} == 1 ]]; then
    echo "model: $resolved_model"
    [[ -n $resolved_template ]] && echo "chat-template: $resolved_template"
    eff_ckpt=$(awk '$1=="checkpoint-slots:" {print $2; exit}' "$cfg_src")
    [[ -n $eff_ckpt ]] && echo "checkpoint-slots: $eff_ckpt"
    echo "build: $build"
    echo "run_dir: $run_dir"
    exit 0
fi

[[ -x $build/bin/radiance ]] || fail "Binary missing ($build/bin/radiance): run ./tools/build.sh configure && ./tools/build.sh first"
if ss -H -ltn "sport = :$port" | grep -q .; then fail "Port $port is already in use"; fi

if [[ $use_docker != 1 ]]; then
    bin_exe=$(readlink -f "$PWD/$build/bin/radiance")
    write_native_cfg() {
        local dst=$1
        python3 - "$cfg_src" "$dst" "$resolved_model" "$PWD" <<'PY'
import sys, yaml
src, dst, model_path, repo_dir = sys.argv[1:5]
data = yaml.safe_load(open(src))
for m in (data.get("models") or {}).values():
    if isinstance(m, dict):
        if m.get("model", "").startswith("/rad/rad/"):
            m["model"] = model_path
        tpl = m.get("override-chat-template", "")
        if tpl.startswith("/work/"):
            m["override-chat-template"] = repo_dir + "/" + tpl[len("/work/"):]
open(dst, "w").write(yaml.safe_dump(data, sort_keys=False))
PY
    }

    if [[ ${BACKGROUND:-0} == 1 ]]; then
        exec 9>"$lock_file"
        flock -x 9
        saved_pid= saved_ticks= saved_exe=
        if read_state && is_matching_proc "$saved_pid" "$saved_ticks" "$saved_exe"; then
            fail "radiance-16gb is already running (pid $saved_pid; stop with ./run.sh stop)"
        fi
        rm -f "$state_file"
        write_native_cfg "$native_cfg_file"
        GPU_MAX_ALLOC_PERCENT=100 GPU_MAX_HEAP_SIZE=100 \
            RADIANCE_HOME="$PWD/$build/radiance_home" \
            nohup "$bin_exe" --config "$native_cfg_file" >"$log_file" 2>&1 </dev/null 9>&- &
        pid=$!
        ident=$(wait_for_exec_identity "$pid" "$bin_exe" || true)
        if [[ -z $ident ]]; then
            tail -n 45 "$log_file" >&2 || true
            rm -f "$state_file" "$native_cfg_file"
            fail "Server failed to exec into $bin_exe"
        fi
        IFS=$'\t' read -r start_ticks actual_exe <<< "$ident"
        tmp_state=$(mktemp "$run_dir/state-XXXXXX")
        chmod 600 "$tmp_state"
        printf '%s\t%s\t%s\n' "$pid" "$start_ticks" "$actual_exe" >"$tmp_state"
        mv -f "$tmp_state" "$state_file"
        for ((i=0; i<300; ++i)); do
            if ! is_matching_proc "$pid" "$start_ticks" "$actual_exe"; then
                tail -n 45 "$log_file" >&2 || true
                rm -f "$state_file" "$native_cfg_file"
                exit 1
            fi
            if curl --max-time 2 -fs "http://127.0.0.1:$port/health" >/dev/null; then
                echo "READY :$port (pid $pid)"
                exit 0
            fi
            sleep 1
        done
        tail -n 35 "$log_file" >&2 || true
        stop_native || true
        fail 'Startup timed out'
    fi

    fg_cfg=$(mktemp "$run_dir/fg-XXXXXX.yaml")
    write_native_cfg "$fg_cfg"
    cleanup_fg() { rm -f ${tmp_cfg:+"$tmp_cfg"} "$fg_cfg"; }
    trap cleanup_fg EXIT
    GPU_MAX_ALLOC_PERCENT=100 GPU_MAX_HEAP_SIZE=100 \
        RADIANCE_HOME="$PWD/$build/radiance_home" \
        "$bin_exe" --config "$fg_cfg"
    exit $?
fi

startup_timeout=${STARTUP_TIMEOUT_S:-300}
[[ $startup_timeout =~ ^[1-9][0-9]*$ ]] || fail 'STARTUP_TIMEOUT_S must be a positive integer'

exec 9>"$lock_file"
flock -x 9
cid_rc=0
old=$(read_recorded_cid) || cid_rc=$?
if (( cid_rc == 2 )); then
    exit 1
elif (( cid_rc == 0 )) && [[ -n $old ]]; then
    own_rc=0
    docker_check_owned "$old" || own_rc=$?
    if (( own_rc == 1 )); then
        rm -f "$cid_file"
    else
        fail "Container already recorded ($old; stop with USE_DOCKER=1 ./run.sh stop)"
    fi
fi

id=$(docker run -d --name "$container_name" --label radiance.16gb=1 --init --network host \
    --user "$(id -u):$(id -g)" --device /dev/kfd --device /dev/dri \
    --group-add "$(getent group render | cut -d: -f3)" \
    --group-add "$(getent group video | cut -d: -f3)" \
    --ulimit memlock=-1 --ipc host \
    -v "$PWD/$build:/build:ro" -v "$cfg_src:/config.yaml:ro" \
    "${mounts[@]}" \
    -e RADIANCE_HOME=/build/radiance_home \
    -e GPU_MAX_ALLOC_PERCENT=100 \
    -e GPU_MAX_HEAP_SIZE=100 \
    "$image" /build/bin/radiance --config /config.yaml)
[[ $id =~ ^[0-9a-f]{64}$ ]] || fail "Unexpected container ID from docker run: $id"
tmp_cid=$(mktemp "$run_dir/cid-XXXXXX")
chmod 600 "$tmp_cid"
printf '%s\n' "$id" >"$tmp_cid"
mv -f "$tmp_cid" "$cid_file"

for ((i=0; i<startup_timeout; ++i)); do
    if ! state=$(docker inspect -f '{{.State.Running}}' "$id" 2>/dev/null); then
        sleep 1
        continue
    fi
    if [[ $state == false ]]; then
        docker logs --tail 45 "$id" >&2 || true
        if docker rm "$id" >/dev/null 2>&1 || docker_cid_absent "$id"; then
            rm -f "$cid_file"
        else
            echo "Warning: failed to remove exited container $id; keeping $cid_file" >&2
        fi
        exit 1
    fi
    if [[ $state != true ]]; then
        sleep 1
        continue
    fi
    if curl --max-time 2 -fs "http://127.0.0.1:$port/health" >/dev/null; then
        echo "READY :$port"
        exit 0
    fi
    sleep 1
done
docker logs --tail 35 "$id" >&2 || true
if docker rm -f "$id" >/dev/null 2>&1 || docker_cid_absent "$id"; then
    rm -f "$cid_file"
else
    echo "Warning: failed to remove timed-out container $id; keeping $cid_file" >&2
fi
fail 'Startup timed out'
