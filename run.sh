#!/usr/bin/env bash
# Launch 16 GB AMD RDNA4 presets (RX 9060 XT gfx1200 / RX 9070 & 9070 XT gfx1201 / simulated cap on R9700).
# Native ROCm is the default; set USE_DOCKER=1 to run in a Docker container.
set -euo pipefail
cd "$(dirname "$0")"

name=radiance-16gb
rad=${RAD_DIR:-$HOME/.local/share/radiance}
use_docker=${USE_DOCKER:-0}
image=${DOCKER_IMAGE:-rocm/dev-ubuntu-24.04}
if [[ $use_docker == 1 ]]; then
    build_dir=${BUILD_DIR:-build-hip-docker}
else
    build_dir=${BUILD_DIR:-build-hip}
fi
[[ $build_dir =~ ^[A-Za-z0-9._-]+$ ]] || { echo "Invalid BUILD_DIR: $build_dir" >&2; exit 2; }
build="radiance/$build_dir"

if [[ -n ${RUN_DIR:-} ]]; then
    run_dir=$RUN_DIR
elif [[ -n ${XDG_RUNTIME_DIR:-} && -d $XDG_RUNTIME_DIR && -w $XDG_RUNTIME_DIR ]]; then
    run_dir="$XDG_RUNTIME_DIR/$name"
else
    run_dir="$HOME/.cache/$name/run"
fi
mkdir -p "$run_dir"
chmod 700 "$run_dir"
[[ -O $run_dir && ! -L $run_dir ]] || { echo "Unsafe runtime dir: $run_dir" >&2; exit 1; }

state_file="$run_dir/server.state"
log_file="$run_dir/server.log"
lock_file="$run_dir/server.lock"
native_cfg_file="$run_dir/active.yaml"
cid_file="$run_dir/container.id"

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
  MODEL_PATH     Explicit path to muse-glimmer-1.5-30b-iq4r-s-v4-lm5-df2.rad
  RAD_DIR        Radiance data root (default: $HOME/.local/share/radiance)
  BUILD_DIR      Build directory name inside radiance/ (default: build-hip / build-hip-docker)
  RUN_DIR        Per-user runtime state/log dir (default: $XDG_RUNTIME_DIR/radiance-16gb)
  VRAM_CAP_MIB   Force a hard VRAM budget in MiB (e.g. VRAM_CAP_MIB=14336 on a 32 GB GPU)
  BACKGROUND=1   Start native server in background and wait for /health
  USE_DOCKER=1   Run inside Docker instead of native ROCm (uses DOCKER_IMAGE)
  DOCKER_IMAGE   ROCm image when USE_DOCKER=1 (default: rocm/dev-ubuntu-24.04)
  CHECK=1        Validate preset and resolved paths without launching
HELP
}

# Print "<start_ticks>\t<exe_path>" for a live PID > 1, or return 1.
proc_identity() {
    local p=$1
    [[ $p =~ ^[1-9][0-9]*$ && $p -gt 1 && -r /proc/$p/stat ]] || return 1
    local exe raw rest ticks
    exe=$(readlink -f "/proc/$p/exe" 2>/dev/null || true)
    [[ -n $exe ]] || return 1
    raw=$(<"/proc/$p/stat") 2>/dev/null || return 1
    rest=${raw##*) }
    read -r _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ ticks _ <<< "$rest"
    [[ $ticks =~ ^[0-9]+$ ]] || return 1
    printf '%s\t%s\n' "$ticks" "$exe"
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
                    break
                fi
                sleep 1
            done
        fi
        rm -f "$state_file" "$native_cfg_file"
        return 0
    fi
    # Stale state file (process exited or PID reused by another process) — clean up without signalling.
    rm -f "$state_file" "$native_cfg_file"
    return 1
}

find_docker_container() {
    if [[ -f $cid_file && ! -L $cid_file ]]; then
        local cid
        cid=$(<"$cid_file")
        if [[ -n $cid ]] && docker inspect --format '{{index .Config.Labels "radiance.16gb"}}' "$cid" 2>/dev/null | grep -qx '1'; then
            printf '%s\n' "$cid"
            return 0
        fi
        rm -f "$cid_file"
    fi
    docker ps -aq --filter "name=^/$name$" --filter label=radiance.16gb=1 2>/dev/null | head -n 1 || true
}

preset=${1:-help}
case "$preset" in
    help|-h|--help) usage; exit 0 ;;
    stop)
        exec 9>"$lock_file"
        flock -x 9
        if [[ $use_docker != 1 ]] && stop_native; then
            exit 0
        fi
        id=$(find_docker_container)
        if [[ -n $id ]]; then
            docker stop -t 60 "$id" >/dev/null || true
            docker rm "$id" >/dev/null || true
            rm -f "$cid_file"
            exit 0
        fi
        if stop_native; then
            exit 0
        fi
        fail 'No running radiance-16gb server or container found' ;;
    logs)
        if [[ $use_docker != 1 && -f $log_file ]]; then
            exec tail -n 100 -f "$log_file"
        fi
        id=$(find_docker_container)
        [[ -n $id ]] || fail 'No radiance-16gb log or container found'
        exec docker logs -f "$id" ;;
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

if [[ -n ${VRAM_CAP_MIB:-} ]]; then
    [[ $VRAM_CAP_MIB =~ ^[0-9]+$ ]] || fail 'VRAM_CAP_MIB must be an integer (MiB)'
    tmp_cfg=$(mktemp "$run_dir/cap-XXXXXX.yaml")
    python3 - "$cfg_src" "$tmp_cfg" "$VRAM_CAP_MIB" <<'PY'
import sys, yaml
src, dst, cap = sys.argv[1], sys.argv[2], int(sys.argv[3])
data = yaml.safe_load(open(src))
mem = data.setdefault("memory", {})
mem.pop("gpu-headroom-mib", None)
mem["gpu-memory-mib"] = cap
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

echo "$preset  $cfg  http://127.0.0.1:$port/v1${VRAM_CAP_MIB:+  (VRAM_CAP=${VRAM_CAP_MIB} MiB)}"
if [[ ${CHECK:-0} == 1 ]]; then
    echo "model: $resolved_model"
    [[ -n $resolved_template ]] && echo "chat-template: $resolved_template"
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
        ident=$(proc_identity "$pid" || true)
        if [[ -z $ident ]]; then
            tail -n 45 "$log_file" >&2 || true
            rm -f "$state_file" "$native_cfg_file"
            fail 'Failed to capture process identity after launch'
        fi
        IFS=$'\t' read -r start_ticks actual_exe <<< "$ident"
        printf '%s\t%s\t%s\n' "$pid" "$start_ticks" "$actual_exe" >"$state_file"
        chmod 600 "$state_file"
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

exec 9>"$lock_file"
flock -x 9
old=$(find_docker_container)
[[ -z $old ]] || fail "Container already exists ($old; stop with USE_DOCKER=1 ./run.sh stop)"

id=$(docker run -d --name "$name" --label radiance.16gb=1 --init --network host \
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
printf '%s\n' "$id" >"$cid_file"
chmod 600 "$cid_file"

for ((i=0; i<300; ++i)); do
    if [[ $(docker inspect -f '{{.State.Running}}' "$id") != true ]]; then
        docker logs --tail 45 "$id" >&2
        docker rm "$id" >/dev/null
        rm -f "$cid_file"
        exit 1
    fi
    if curl --max-time 2 -fs "http://127.0.0.1:$port/health" >/dev/null; then
        echo "READY :$port"
        exit 0
    fi
    sleep 1
done
docker logs --tail 35 "$id" >&2
docker rm -f "$id" >/dev/null || true
rm -f "$cid_file"
fail 'Startup timed out'
