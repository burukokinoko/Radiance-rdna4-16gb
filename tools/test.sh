#!/usr/bin/env bash
# Run unit and GPU tests for the 16 GB AMD RDNA4 build.
# Native ROCm is the default; set USE_DOCKER=1 to run inside DOCKER_IMAGE.
set -euo pipefail
cd "$(dirname "$0")/.."

use_docker=${USE_DOCKER:-0}
image=${DOCKER_IMAGE:-rocm/dev-ubuntu-24.04}
tests='arch_test|museglimmer(_chat)?_test|spechub_dflash_couple_test|runtime_test(_card)?|checkpoint_test|fleet_guard_test|server_test|sample_test|ref_test|ops_doc|kernel_schema_sync|kernel_table_selftest'

if [[ $use_docker != 1 ]]; then
    exec ctest --test-dir radiance/build-hip --output-on-failure -R "^($tests)$" "$@"
fi

docker run --rm --init --network none --user "$(id -u):$(id -g)" \
    --device /dev/kfd --device /dev/dri \
    --group-add "$(getent group render | cut -d: -f3)" \
    --group-add "$(getent group video | cut -d: -f3)" \
    --ulimit memlock=-1 \
    -v "$PWD/radiance:/work/radiance" -w /work/radiance "$image" \
    ctest --test-dir build-hip --output-on-failure -R "^($tests)$" "$@"
