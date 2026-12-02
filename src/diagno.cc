#include <cmath>
#include <cstdlib>
#include <diagno.hh>
#include <file_manager.hh>
#include <fmt/core.h>

namespace bgk {
void diagno(storage &bgk_storage, const int itime) {
    real_kinds::mykind rtot{0}, xtot{0}, ytot{0}, stot{0};
    real_kinds::mykind xj, yj, rho, rhoinv, rdv;
    real_kinds::mykind x01, x03, x05, x08, x10;
    real_kinds::mykind x12, x14, x17, x19;
    real_kinds::mykind cte1;

    real_kinds::mykind rho_min = static_cast<real_kinds::mykind>(1e30);
    real_kinds::mykind u2_max = static_cast<real_kinds::mykind>(0);
    bool has_nan = false;

#ifdef NOSHIFT
    cte1 = storage::zero;
#else
    cte1 = storage::uno;
#endif

    rdv = storage::uno / (static_cast<real_kinds::mykind>(bgk_storage.l) * static_cast<real_kinds::mykind>(bgk_storage.m));
    
    auto& file_manager = debug::file_manager::instance();

    for(int j = 1; j <= bgk_storage.m; ++j) {
        for(int i = 1; i <= bgk_storage.l; ++i) {
            if (bgk_storage.obs_host(i, j) != 0) continue; // Salta nodi solidi del cilindro

            x01 = bgk_storage.a01_host(i,j);
            x03 = bgk_storage.a03_host(i,j);
            x05 = bgk_storage.a05_host(i,j);
            x08 = bgk_storage.a08_host(i,j);
            x10 = bgk_storage.a10_host(i,j);
            x12 = bgk_storage.a12_host(i,j);
            x14 = bgk_storage.a14_host(i,j);
            x17 = bgk_storage.a17_host(i,j);
            x19 = bgk_storage.a19_host(i,j);

            rho = (((x01 + x03 + x10 + x12) + (x05 + x08 + x14 + x17)) + x19) + cte1;

            if (std::isnan(rho) || std::isinf(rho) || rho <= storage::zero) {
                has_nan = std::isnan(rho) || std::isinf(rho);
                if (rho < rho_min) rho_min = rho;
                continue;
            }

            rhoinv = storage::uno / rho;
            xj = ((x03 - x12) + (x01 - x10) + (x05 - x14)) * rhoinv;
            yj = ((x03 - x01) + (x12 - x10) + (x08 - x17)) * rhoinv;

            if (std::isnan(xj) || std::isnan(yj)) {
                has_nan = true;
                continue;
            }

            const real_kinds::mykind u2 = xj * xj + yj * yj;
            if (rho < rho_min) rho_min = rho;
            if (u2 > u2_max) u2_max = u2;
            
            rtot += rho;
            xtot += xj;
            ytot += yj;
            stot += u2;
        }
    }

    const real_kinds::mykind ma_max = std::sqrt(u2_max) / static_cast<real_kinds::mykind>(0.5773502691896258);

    rtot = (rtot / static_cast<float>(bgk_storage.l)) / static_cast<float>(bgk_storage.m);
    xtot = (xtot / static_cast<float>(bgk_storage.l)) / static_cast<float>(bgk_storage.m);
    ytot = (ytot / static_cast<float>(bgk_storage.l)) / static_cast<float>(bgk_storage.m);
    stot = (stot / static_cast<float>(bgk_storage.l)) / static_cast<float>(bgk_storage.m);

    file_manager.write(16, fmt::format(" Timestep {:8}\n", itime));
    file_manager.write(16, fmt::format("       mean rho {:14.6e}\n", rtot));
    file_manager.write(16, fmt::format("       mean vel {:14.6e} {:14.6e} {:14.6e}\n", xtot, ytot, stot));
    file_manager.write(63, fmt::format("{:8} {:14.6e} {:14.6e} {:14.6e} {:14.6e}\n", itime, xtot, ytot, rtot, stot));

    file_manager.flush(16);
    file_manager.flush(63);

    // Stampa diagnostica a terminale per lo sweep di stabilità
    fmt::print("DIAG iter={:8d} rho_min={:14.6e} Ma_max={:14.6e}\n", itime, rho_min, ma_max);

    // Arresto immediato al superamento delle soglie di stabilità
    if (has_nan || rho_min <= storage::zero || ma_max > static_cast<real_kinds::mykind>(0.5)) {
        fmt::print("DIVERGED at iter={:8d} (nan={}, rho_min={:14.6e}, Ma_max={:14.6e})\n",
                   itime, has_nan, rho_min, ma_max);
        std::fflush(stdout);
        std::exit(0);
    }

#ifdef DEBUG_1
    if(bgk_storage.myrank == 0) { fmt::print("DEBUG1: Exiting from sub. diagno\n"); }
#endif
}
} // namespace bgk
