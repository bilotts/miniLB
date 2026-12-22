#if defined(MRT_GEMM)
#include "MRT_GEMMcol_MC.cc"
#elif defined(MRT)
#include "MRTcol_MC.cc"
#elif defined(BGK)
#include "BGKcol_MC.cc"
#else
#error "Define either MRT, MRT_GEMM or BGK"
#endif
