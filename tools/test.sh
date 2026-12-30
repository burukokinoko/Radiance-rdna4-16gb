#!/usr/bin/env bash
# Run unit, runtime, card, and GPU kernel tests for the 16 GB AMD RDNA4 build.
# Native ROCm is the default (radiance/build-hip); set USE_DOCKER=1 to run inside DOCKER_IMAGE
# against radiance/build-hip-docker.
#
# Usage:
#   ./tools/test.sh               # 14 CTest suites + focused r4d_selftest GPU kernel checks
#   ./tools/test.sh --full-gpu    # Also run the full r4d_selftest CTest target (~15 min)
#   SKIP_GPU_SELFTEST=1 ./tools/test.sh  # Run only the 14 CTest suites
set -euo pipefail
cd "$(dirname "$0")/.."

use_docker=${USE_DOCKER:-0}
image=${DOCKER_IMAGE:-rocm/dev-ubuntu-24.04}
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

full_gpu=0
ctest_extra=()
for arg in "$@"; do
    if [[ $arg == --full-gpu ]]; then
        full_gpu=1
    else
        ctest_extra+=("$arg")
    fi
done

tests='arch_test|museglimmer(_chat)?_test|spechub_dflash_couple_test|runtime_test(_card)?|checkpoint_test|fleet_guard_test|server_test|sample_test|ref_test|ops_doc|kernel_schema_sync|kernel_table_selftest'
r4d_cases=(
    gemm_iqr_tiled
    rmsnorm_post_had_quant_i8g
    qkv_norm_rope_kv_store_i4r
    attn_decode_h128_gqa16_i6r
    attn_decode_h128_gqa16w_i4r
    attn_tree_decode_h128_gqa16w_i6r
)

run_in_env() {
    if [[ $use_docker != 1 ]]; then
        "$@"
        return
    fi
    docker run --rm --init --network none --user "$(id -u):$(id -g)" \
        --device /dev/kfd --device /dev/dri \
        --group-add "$(getent group render | cut -d: -f3)" \
        --group-add "$(getent group video | cut -d: -f3)" \
        --ulimit memlock=-1 \
        -v "$PWD/radiance:/work/radiance" -w /work/radiance "$image" "$@"
}

if [[ $use_docker != 1 ]]; then
    ctest --test-dir "radiance/$build_dir" --no-tests=error --output-on-failure -R "^($tests)$" "${ctest_extra[@]}"
    if (( full_gpu )); then
        ctest --test-dir "radiance/$build_dir" --no-tests=error --output-on-failure -R '^r4d_selftest$' "${ctest_extra[@]}"
    elif [[ ${SKIP_GPU_SELFTEST:-0} != 1 ]]; then
        for c in "${r4d_cases[@]}"; do
            echo "=== r4d_selftest --case $c ==="
            RADIANCE_HOME="$PWD/radiance/$build_dir/radiance_home" \
                "radiance/$build_dir/bin/r4d_selftest" \
                "radiance/$build_dir/radiance_home/kernels/libr4d.so" --case "$c"
        done
    fi
    exit 0
fi

run_in_env ctest --test-dir "$build_dir" --no-tests=error --output-on-failure -R "^($tests)$" "${ctest_extra[@]}"
if (( full_gpu )); then
    run_in_env ctest --test-dir "$build_dir" --no-tests=error --output-on-failure -R '^r4d_selftest$' "${ctest_extra[@]}"
elif [[ ${SKIP_GPU_SELFTEST:-0} != 1 ]]; then
    for c in "${r4d_cases[@]}"; do
        echo "=== r4d_selftest --case $c ==="
        run_in_env env "RADIANCE_HOME=/work/radiance/$build_dir/radiance_home" \
            "$build_dir/bin/r4d_selftest" \
            "$build_dir/radiance_home/kernels/libr4d.so" --case "$c"
    done
fi
