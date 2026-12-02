rm -rf build/mrt-build-acpp
cmake -S . -B build/mrt-build-acpp   -DCMAKE_CXX_COMPILER=acpp   -DSYCL_IMPL=AdaptiveCpp   -DCMAKE_BUILD_TYPE=Release   -DBGK_USE_CASE=VKS   -DBGK_PRECISION=SINGLE   -DBGK_KERNEL_TYPE=FUSED   -DOPERATOR=MRT   -DBGK_DEBUG_HOST_QUEUE=ON
cmake --build build/mrt-build-acpp --parallel 4
cp bgk.input build/mrt-build-acpp/run
cd build/mrt-build-acpp/run
./bgk2dSYCL
