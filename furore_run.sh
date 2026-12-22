#!/usr/bin/env bash
set -euo pipefail

# Uso: bash furore_run.sh [bgk|mrt|mrtgemm|all] [single|double|all]
MODE="${1:-all}"
PREC_ARG="${2:-all}"

build_and_run() {
    local name="$1"
    local operator="$2"
    local gemm_flag="$3"
    local prec_tag="$4"
    local bgk_precision="$5"
    local build_dir="build/${name}-${prec_tag}-build-dpcpp"

    echo "=== [${name} | ${bgk_precision}] Configurazione e compilazione (sm_70) ==="
    rm -rf "${build_dir}"
    cmake -S . -B "${build_dir}" \
        -DCMAKE_CXX_COMPILER=icpx \
        -DSYCL_IMPL=dpcpp \
        -DDPCPP_WITH_CUDA_BACKEND=ON \
        -DCUDA_ARCH=sm_70 \
        -DBGK_SYCL_DISABLE_CPU_DEVICE=ON \
        -DCMAKE_BUILD_TYPE=Release \
        -DBGK_USE_CASE=VKS \
        -DBGK_PRECISION="${bgk_precision}" \
        -DBGK_KERNEL_TYPE=FUSED \
        -DOPERATOR="${operator}" \
        -DBGK_MRT_GEMM="${gemm_flag}" \
        -DBGK_SYCL_IN_ORDER_QUEUE=ON \
        -DBGK_SYCL_ND_RANGE=OFF \
        -DBGK_DEBUG_HOST_QUEUE=OFF

    cmake --build "${build_dir}" --parallel 4

    echo "=== [${name} | ${bgk_precision}] Esecuzione ==="
    cp bgk.input "${build_dir}/run/"
    (
        cd "${build_dir}/run"
        ./bgk2dSYCL
    )
}

run_mode_for_prec() {
    local prec_tag="$1"
    local bgk_precision="$2"
    case "${MODE}" in
        bgk)
            build_and_run "bgk" "BGK" "OFF" "${prec_tag}" "${bgk_precision}"
            ;;
        mrt)
            build_and_run "mrt" "MRT" "OFF" "${prec_tag}" "${bgk_precision}"
            ;;
        mrtgemm)
            build_and_run "mrtgemm" "MRT" "ON" "${prec_tag}" "${bgk_precision}"
            ;;
        all)
            build_and_run "bgk" "BGK" "OFF" "${prec_tag}" "${bgk_precision}"
            build_and_run "mrt" "MRT" "OFF" "${prec_tag}" "${bgk_precision}"
            build_and_run "mrtgemm" "MRT" "ON" "${prec_tag}" "${bgk_precision}"
            ;;
        *)
            echo "Operatore non valido: ${MODE}. Usa bgk, mrt, mrtgemm o all."
            echo "Uso: $0 [bgk|mrt|mrtgemm|all] [single|double|all]"
            exit 1
            ;;
    esac
}

case "${PREC_ARG,,}" in
    single)
        run_mode_for_prec "single" "SINGLE"
        ;;
    double)
        run_mode_for_prec "double" "DOUBLE"
        ;;
    all)
        run_mode_for_prec "single" "SINGLE"
        run_mode_for_prec "double" "DOUBLE"
        ;;
    *)
        echo "Precisione non valida: ${PREC_ARG}. Usa single, double o all."
        echo "Uso: $0 [bgk|mrt|mrtgemm|all] [single|double|all]"
        exit 1
        ;;
esac
