#!/usr/bin/env bash
# Launch a preset, run the end-to-end smoke suite (math, 4.7K prefix reuse, tool call, video),
# assert optional VRAM ceiling (MAX_VRAM_GIB), and stop the server cleanly on exit.
set -euo pipefail
cd "$(dirname "$0")/.."

preset=${1:-muse-i4r-256k}
max_vram=${MAX_VRAM_GIB:-0}
use_docker=${USE_DOCKER:-0}
started=0
trap 'finish "$?"' EXIT

finish() {
    local code=$1
    if (( ! started )); then return; fi
    if (( code )); then
        if [[ $use_docker == 1 ]]; then
            id=$(docker ps -aq --filter 'name=^/radiance-16gb$' --filter label=radiance.16gb=1 2>/dev/null || true)
            [[ -n $id ]] && docker logs --tail 45 "$id" >&2 || true
        elif [[ -f /tmp/radiance-16gb.log ]]; then
            tail -n 45 /tmp/radiance-16gb.log >&2 || true
        fi
    fi
    USE_DOCKER="$use_docker" ./run.sh stop >/dev/null 2>&1 || true
}

if [[ $use_docker == 1 ]]; then
    USE_DOCKER=1 CHECK=0 ./run.sh "$preset"
else
    BACKGROUND=1 CHECK=0 ./run.sh "$preset"
fi
started=1

port=$(awk '$1=="port:" {print $2; exit}' "configs/$preset.yaml")
python3 -I tools/smoke.py "$port" --expect-model muse-glimmer-1.5 --max-vram-gib "$max_vram"
