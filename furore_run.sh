#!/usr/bin/env bash
set -euo pipefail

# Uso: bash furore_run.sh [bgk|mrt|mrtgemm|all]
MODE="${1:-all}"

build_and_run() {
    local name="$1"
    local operator="$2"
    local gemm_flag="$3"
    local build_dir="build/${name}-build-dpcpp"

    echo "=== [${name}] Configurazione e compilazione (sm_70) ==="
    rm -rf "${build_dir}"
    cmake -S . -B "${build_dir}" \
        -DCMAKE_CXX_COMPILER=icpx \
        -DSYCL_IMPL=dpcpp \
        -DDPCPP_WITH_CUDA_BACKEND=ON \
        -DCUDA_ARCH=sm_70 \
        -DBGK_SYCL_DISABLE_CPU_DEVICE=ON \
        -DCMAKE_BUILD_TYPE=Release \
        -DBGK_USE_CASE=VKS \
        -DBGK_PRECISION=SINGLE \
        -DBGK_KERNEL_TYPE=FUSED \
        -DOPERATOR="${operator}" \
        -DBGK_MRT_GEMM="${gemm_flag}" \
        -DBGK_SYCL_IN_ORDER_QUEUE=ON \
        -DBGK_SYCL_ND_RANGE=OFF \
        -DBGK_DEBUG_HOST_QUEUE=OFF

    cmake --build "${build_dir}" --parallel 4

    echo "=== [${name}] Esecuzione ==="
    cp bgk.input "${build_dir}/run/"
    (
        cd "${build_dir}/run"
        ./bgk2dSYCL
    )
}

case "${MODE}" in
    bgk)
        build_and_run "bgk" "BGK" "OFF"
        ;;
    mrt)
        build_and_run "mrt" "MRT" "OFF"
        ;;
    mrtgemm)
        build_and_run "mrtgemm" "MRT" "ON"
        ;;
    all)
        build_and_run "bgk" "BGK" "OFF"
        build_and_run "mrt" "MRT" "OFF"
        build_and_run "mrtgemm" "MRT" "ON"
        ;;
    *)
        echo "Uso: $0 [bgk|mrt|mrtgemm|all]"
        exit 1
        ;;
esac
