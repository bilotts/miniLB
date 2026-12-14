#!/bin/bash

rm -rf build/mrt-build-dpcpp

set -e

cmake -S . -B build/mrt-build-dpcpp \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_STANDARD=20 \
    -DSYCL_IMPL=dpcpp \
    -DBGK_USE_CASE=VKS \
    -DBGK_PRECISION=DOUBLE \
    -DOPERATOR=MRT \
    -DBGK_KERNEL_TYPE=FUSED \
    -DBGK_SYCL_MALLOC_SHARED=ON \
    -DBGK_SYCL_IN_ORDER_QUEUE=ON \
    -DBGK_SYCL_ND_RANGE=OFF \
    -DBGK_DEBUG_HOST_QUEUE=OFF \
    -DBGK_SYCL_DISABLE_CPU_DEVICE=ON \
    -DCMAKE_CXX_COMPILER=/opt/intel/oneapi/compiler/2025.3/bin/icpx \
    -DDPCPP_WITH_CUDA_BACKEND=ON \
    -DCUDA_ARCH=sm_70 \
    -DBGK_SYCL_MALLOC_SHARED=ON \

cmake --build build/mrt-build-dpcpp --parallel 32
mkdir -p build/mrt-build-dpcpp/run
cp bgk.input build/mrt-build-dpcpp/run
