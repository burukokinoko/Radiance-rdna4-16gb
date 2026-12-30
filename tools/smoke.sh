#!/usr/bin/env bash
# Launch a preset, run the end-to-end smoke suite (math, 4.7K prefix reuse, tool call, video),
# assert optional continuous-peak VRAM ceiling (MAX_VRAM_GIB), and stop the server cleanly on exit.
set -euo pipefail
cd "$(dirname "$0")/.."

preset=${1:-muse-i4r-256k}
max_vram=${MAX_VRAM_GIB:-0}
use_docker=${USE_DOCKER:-0}
gpu_card=${GPU_CARD:-}
if [[ -n ${RUN_DIR:-} ]]; then
    run_dir=$RUN_DIR
elif [[ -n ${XDG_RUNTIME_DIR:-} && -d $XDG_RUNTIME_DIR && -w $XDG_RUNTIME_DIR ]]; then
    run_dir="$XDG_RUNTIME_DIR/radiance-16gb"
else
    run_dir="$HOME/.cache/radiance-16gb/run"
fi
started=0
trap 'finish "$?"' EXIT

finish() {
    local code=$1
    if (( ! started )); then return; fi
    if (( code )); then
        if [[ $use_docker == 1 ]]; then
            id=
            [[ -f $run_dir/container.id ]] && id=$(<"$run_dir/container.id")
            [[ -n $id ]] || id=$(docker ps -aq --filter 'name=^/radiance-16gb$' --filter label=radiance.16gb=1 2>/dev/null | head -n 1 || true)
            [[ -n $id ]] && docker logs --tail 45 "$id" >&2 || true
        elif [[ -f $run_dir/server.log ]]; then
            tail -n 45 "$run_dir/server.log" >&2 || true
        fi
    fi
    RUN_DIR="$run_dir" USE_DOCKER="$use_docker" ./run.sh stop >/dev/null 2>&1 || true
}

if [[ $use_docker == 1 ]]; then
    RUN_DIR="$run_dir" USE_DOCKER=1 CHECK=0 ./run.sh "$preset"
else
    RUN_DIR="$run_dir" BACKGROUND=1 CHECK=0 ./run.sh "$preset"
fi
started=1

port=$(awk '$1=="port:" {print $2; exit}' "configs/$preset.yaml")
smoke_args=("$port" --expect-model muse-glimmer-1.5 --max-vram-gib "$max_vram")
if [[ -n $gpu_card ]]; then
    smoke_args+=(--gpu-card "$gpu_card")
fi
python3 tools/smoke.py "${smoke_args[@]}"
