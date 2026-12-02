rm -rf build/bgk-build-acpp
cmake -S . -B build/bgk-build-acpp   -DCMAKE_CXX_COMPILER=acpp   -DSYCL_IMPL=AdaptiveCpp   -DCMAKE_BUILD_TYPE=Release   -DBGK_USE_CASE=VKS   -DBGK_PRECISION=SINGLE   -DBGK_KERNEL_TYPE=FUSED   -DOPERATOR=BGK   -DBGK_DEBUG_HOST_QUEUE=ON
cmake --build build/bgk-build-acpp --parallel 4
cp bgk.input build/bgk-build-acpp/run
cd build/bgk-build-acpp/run
./bgk2dSYCL
