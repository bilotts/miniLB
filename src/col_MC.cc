#if defined(MRT)
#include "MRTcol_MC.cc"
#elif defined(BGK)
#include "BGKcol_MC.cc"
#else
#error "Define either MRT or BGK"
#endif