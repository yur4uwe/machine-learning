#!/usr/bin/env bash
set -euo pipefail

# From any directory: bash path/to/run.sh > benchmark_results.csv
benchmark_dir=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$(git -C "$benchmark_dir" rev-parse --show-toplevel)
scratch=$(mktemp -d /tmp/opencode/libmlp-pinned.XXXXXX)
trap 'rm -rf -- "$scratch"' EXIT

run_variant() {
    local commit=$1
    local variant=$2
    local source="$scratch/$variant"
    mkdir "$source"
    git -C "$repo" archive "$commit" 5-6-mlp/libmlp | tar -xf - -C "$source"

    # The speed preset auto-vectorizes the reordered scalar loop.
    odin build "$benchmark_dir" -collection:pinned="$source/5-6-mlp" \
        -o:minimal -microarch:native -out:"$source/benchmark"
    "$source/benchmark" | awk -v commit="$commit" -v variant="$variant" \
        '{ print commit "," variant "," $0 }'
}

# The three commits are on benchmarks/matmul.
echo 'commit,variant,scalar_bits,m,k,n,calls_per_sample,median_us,output_checksum'
run_variant e26a45275672e0e5c1e25d534a56a87c41e1e64f direct_f32
run_variant 9e1a7b1a139b0ae3f2b2e06986f8b37e56eecf8f reordered_scalar
run_variant 95ec59e5799af2ad408cbf5f3199b86460905711 reordered_simd
