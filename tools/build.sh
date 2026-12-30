#!/usr/bin/env bash
# Build Radiance for AMD RDNA4 16 GB GPUs (RX 9060 XT gfx1200 / RX 9070 & R9700 gfx1201).
# Native ROCm is the default (radiance/build-hip); set USE_DOCKER=1 to build inside a ROCm dev
# container into a separate directory (radiance/build-hip-docker) to avoid CMake path collisions.
#
# Usage:
#   ./tools/build.sh configure
#   ./tools/build.sh [cmake --build args...]
#
# Environment variables:
#   ROCM_PATH      Native ROCm root (default: /opt/rocm)
#   BUILD_DIR      Build dir name inside radiance/ (default: build-hip / build-hip-docker)
#   GPU_TARGETS    auto | gfx1200 | gfx1201 | "gfx1200;gfx1201"
#                  (default: auto for native, "gfx1200;gfx1201" for Docker)
#   WITH_FFMPEG    AUTO | ON | OFF (default: AUTO for native, ON for Docker)
#   JOBS           Parallel compile jobs (default: 8)
#   USE_DOCKER     0 (default, native ROCm) | 1 (build in Docker container)
#   DOCKER_IMAGE   ROCm dev image when USE_DOCKER=1 (default: rocm/dev-ubuntu-24.04)
set -euo pipefail
cd "$(dirname "$0")/.."

jobs=${JOBS:-8}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || { echo 'JOBS must be a positive integer' >&2; exit 2; }
use_docker=${USE_DOCKER:-0}
if [[ $use_docker == 1 ]]; then
    build_dir=${BUILD_DIR:-build-hip-docker}
    gpu_targets=${GPU_TARGETS:-gfx1200;gfx1201}
    with_ffmpeg=${WITH_FFMPEG:-ON}
else
    build_dir=${BUILD_DIR:-build-hip}
    gpu_targets=${GPU_TARGETS:-auto}
    with_ffmpeg=${WITH_FFMPEG:-AUTO}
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
image=${DOCKER_IMAGE:-rocm/dev-ubuntu-24.04}

sensor=
for name in /sys/class/hwmon/hwmon*/name; do
    if [[ -r $name && $(<"$name") == k10temp ]]; then
        sensor=${name%/name}/temp1_input
        break
    fi
done

cmake_args=(
    -G Ninja -DCMAKE_BUILD_TYPE=Release
    -DRAD_WITH_HIP=ON "-DRAD_WITH_FFMPEG=$with_ffmpeg"
)
if [[ $gpu_targets != auto ]]; then
    cmake_args+=("-DRAD_GPU_TARGETS=$gpu_targets")
fi

default_targets=(
    --target radiance libr4d libgeneric libavx libref libquant spechub
    museglimmer museglimmer_test r4d_selftest
    rad-convert rad-info rad-schemas
    runtime_test rad_suite_core rad_suite_sched rad_suite_server rad_suite_text
    rad_suite_gbnf rad_suite_misc rad_suite_format arch_test ref_test kernel_table_selftest
)

if [[ $use_docker != 1 ]]; then
    rocm=${ROCM_PATH:-/opt/rocm}
    if [[ -x $rocm/lib/llvm/bin/clang++ ]]; then
        hip_clang="$rocm/lib/llvm/bin/clang++"
    elif [[ -x $rocm/llvm/bin/clang++ ]]; then
        hip_clang="$rocm/llvm/bin/clang++"
    else
        echo "HIP clang++ not found under $rocm (set ROCM_PATH or use USE_DOCKER=1)" >&2
        exit 1
    fi

    if [[ ${1:-} == configure ]]; then
        exec cmake -S radiance -B "radiance/$build_dir" "${cmake_args[@]}" \
            "-DCMAKE_HIP_COMPILER=$hip_clang" \
            "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$rocm" \
            "-DCMAKE_HIP_FLAGS=--rocm-path=$rocm" \
            "-DCMAKE_LIBRARY_PATH=$rocm" "-DCMAKE_PREFIX_PATH=$rocm"
    fi

    if (( $# == 0 )); then
        set -- "${default_targets[@]}"
    fi

    cmake --build "radiance/$build_dir" -j"$jobs" "$@" &
    pid=$!
    trap 'kill "$pid" >/dev/null 2>&1 || true' EXIT
    max=0
    while kill -0 "$pid" 2>/dev/null; do
        if [[ -r ${sensor:-} ]]; then
            t=$(<"$sensor")
            if [[ $t =~ ^[0-9]+$ ]]; then
                (( t > max )) && max=$t
                if (( t >= 88000 )); then
                    echo "CPU $((t/1000)) C: aborting build for thermal safety" >&2
                    kill "$pid" >/dev/null 2>&1 || true
                    wait "$pid" >/dev/null 2>&1 || true
                    exit 1
                fi
            fi
        fi
        sleep 2
    done
    wait "$pid"
    code=$?
    trap - EXIT
    if [[ -r ${sensor:-} ]]; then
        echo "exit $code, CPU max $((max/1000)) C"
    fi
    exit "$code"
fi

if [[ ${1:-} == configure ]]; then
    cmd=(bash -ec '
        bdir=$1; shift
        if [ -x "$ROCM_PATH/lib/llvm/bin/clang++" ]; then
            hip_clang="$ROCM_PATH/lib/llvm/bin/clang++"
        else
            hip_clang="$ROCM_PATH/llvm/bin/clang++"
        fi
        exec cmake -S . -B "$bdir" "$@" \
            "-DCMAKE_HIP_COMPILER=$hip_clang" \
            "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$ROCM_PATH" \
            "-DCMAKE_HIP_FLAGS=--rocm-path=$ROCM_PATH" \
            "-DCMAKE_LIBRARY_PATH=$ROCM_PATH" "-DCMAKE_PREFIX_PATH=$ROCM_PATH"' _ "$build_dir" "${cmake_args[@]}")
else
    if (( $# == 0 )); then
        set -- "${default_targets[@]}"
    fi
    cmd=(cmake --build "$build_dir" -j"$jobs" "$@")
fi

log="$PWD/${build_dir}.log"
id=$(docker run -d --init --network none --user "$(id -u):$(id -g)" \
    -v "$PWD/radiance:/work/radiance" -w /work/radiance "$image" "${cmd[@]}")
trap 'docker rm -f "$id" >/dev/null 2>&1 || true' EXIT
docker logs -f "$id" >"$log" 2>&1 &
logs=$!
max=0
while [[ $(docker inspect -f '{{.State.Running}}' "$id") == true ]]; do
    if [[ -r ${sensor:-} ]]; then
        t=$(<"$sensor")
        if [[ $t =~ ^[0-9]+$ ]]; then
            (( t > max )) && max=$t
            if (( t >= 88000 )); then
                echo "CPU $((t/1000)) C: aborting build for thermal safety" >&2
                exit 1
            fi
        fi
    fi
    sleep 2
done
code=$(docker inspect -f '{{.State.ExitCode}}' "$id")
wait "$logs" || true
if [[ -r ${sensor:-} ]]; then
    echo "exit $code, CPU max $((max/1000)) C"
else
    echo "exit $code (no k10temp sensor)"
fi
if (( code )); then grep -E 'error:|FAILED|CMake Error' "$log" | head -25 || true; fi
tail -5 "$log"
exit "$code"
