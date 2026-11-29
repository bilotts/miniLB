#include <fmt/core.h>

#include <array>
#include <cmath>
#include <col_MC.hh>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <kernel_utils.hh>
#include <time.hh>

// PANORAMICA DEL KERNEL (MRT D2Q9 - 1 nodo per work-item)
//
// Mappatura reale delle popolazioni nel codice:
// | nome            | direzione | (cx, cy) | peso | indice in F |
// | a19/x19/b19     | Rest (0)  | ( 0,  0) | 4/9  | 0           |
// | a05/x05/b05     | East (E)  | (+1,  0) | 1/9  | 1           |
// | a14/x14/b14     | West (W)  | (-1,  0) | 1/9  | 2           |
// | a08/x08/b08     | North (N) | ( 0, +1) | 1/9  | 3           |
// | a17/x17/b17     | South (S) | ( 0, -1) | 1/9  | 4           |
// | a03/x03/b03     | NE        | (+1, +1) | 1/36 | 5           |
// | a12/x12/b12     | NW        | (-1, +1) | 1/36 | 6           |
// | a10/x10/b10     | SW        | (-1, -1) | 1/36 | 7           |
// | a01/x01/b01     | SE        | (+1, -1) | 1/36 | 8           |

namespace bgk {

template <typename T, std::size_t Rows, std::size_t Inner, std::size_t Cols>
inline std::array<std::array<T, Cols>, Rows> matrix_multiply(
    const std::array<std::array<T, Inner>, Rows> &lhs,
    const std::array<std::array<T, Cols>, Inner> &rhs)
{
    std::array<std::array<T, Cols>, Rows> result{};
    for (std::size_t row = 0; row < Rows; ++row) {
        for (std::size_t col = 0; col < Cols; ++col) {
            for (std::size_t inner = 0; inner < Inner; ++inner) {
                result[row][col] += lhs[row][inner] * rhs[inner][col];
            }
        }
    }
    return result;
}

// Matrice d'Humieres per D2Q9 nell'ordine:
// f = [0, e, w, n, s, ne, nw, sw, se].
static constexpr std::array<std::array<real_kinds::mykind, 9>, 9> MRT_M = {{
    {{1, 1, 1, 1, 1, 1, 1, 1, 1}},
    {{-4, -1, -1, -1, -1, 2, 2, 2, 2}},
    {{4, -2, -2, -2, -2, 1, 1, 1, 1}},
    {{0, 1, -1, 0, 0, 1, -1, -1, 1}},
    {{0, -2, 2, 0, 0, 1, -1, -1, 1}},
    {{0, 0, 0, 1, -1, 1, 1, -1, -1}},
    {{0, 0, 0, -2, 2, 1, 1, -1, -1}},
    {{0, 1, 1, -1, -1, 0, 0, 0, 0}},
    {{0, 0, 0, 0, 0, 1, -1, 1, -1}},
}};

// Inversa di M nell'ordine delle popolazioni
// [0, e, w, n, s, ne, nw, sw, se].
static constexpr std::array<std::array<real_kinds::mykind, 9>, 9> MRT_M_inv = {{
    {{1.0 / 9.0, -1.0 / 9.0, 1.0 / 9.0, 0, 0, 0, 0, 0, 0}},
    {{1.0 / 9.0, -1.0 / 36.0, -1.0 / 18.0, 1.0 / 6.0, -1.0 / 6.0, 0, 0,
      1.0 / 4.0, 0}},
    {{1.0 / 9.0, -1.0 / 36.0, -1.0 / 18.0, -1.0 / 6.0, 1.0 / 6.0, 0, 0,
      1.0 / 4.0, 0}},
    {{1.0 / 9.0, -1.0 / 36.0, -1.0 / 18.0, 0, 0, 1.0 / 6.0, -1.0 / 6.0,
      -1.0 / 4.0, 0}},
    {{1.0 / 9.0, -1.0 / 36.0, -1.0 / 18.0, 0, 0, -1.0 / 6.0, 1.0 / 6.0,
      -1.0 / 4.0, 0}},
    {{1.0 / 9.0, 1.0 / 18.0, 1.0 / 36.0, 1.0 / 6.0, 1.0 / 12.0, 1.0 / 6.0,
      1.0 / 12.0, 0, 1.0 / 4.0}},
    {{1.0 / 9.0, 1.0 / 18.0, 1.0 / 36.0, -1.0 / 6.0, -1.0 / 12.0, 1.0 / 6.0,
      1.0 / 12.0, 0, -1.0 / 4.0}},
    {{1.0 / 9.0, 1.0 / 18.0, 1.0 / 36.0, -1.0 / 6.0, -1.0 / 12.0, -1.0 / 6.0,
      -1.0 / 12.0, 0, 1.0 / 4.0}},
    {{1.0 / 9.0, 1.0 / 18.0, 1.0 / 36.0, 1.0 / 6.0, 1.0 / 12.0, -1.0 / 6.0,
      -1.0 / 12.0, 0, -1.0 / 4.0}},
}};

// Tassi standard per i momenti non conservati; omega controlla i modi viscosi.
static constexpr real_kinds::mykind mrt_s_e = 1.64;
static constexpr real_kinds::mykind mrt_s_eps = 1.54;
static constexpr real_kinds::mykind mrt_s_q = 1.9;

void col_MC(storage &bgk_storage, const int itime)
{
    auto &q = *bgk_storage.dev_q;
    auto &timing = utils::timing::instance();
    constexpr real_kinds::mykind pi = 3.14159265358979;

#ifdef FUSED

#ifdef DEBUG_3
    real_kinds::mykind cte;
    std::ostringstream file_nameD;
    file_nameD << "debug." << std::setw(3) << std::setfill('0') << itime << "."
               << std::setw(3) << std::setfill('0') << bgk_storage.myrank
               << ".log";
    std::ofstream debug_file(file_nameD.str());  // debug file
#endif

#ifdef NOSHIFT
    static constexpr real_kinds::mykind cte1 = storage::zero;
#else
    static constexpr real_kinds::mykind cte1 = storage::uno;
#endif
    static constexpr real_kinds::mykind cte0 = storage::uno - cte1;

#ifndef SYCL_ND_RANGE
    // BLOCCO PRINCIPALE: kernel con range semplice (1 work-item = 1 nodo).
    auto event = q.parallel_for<class col_MC>(
        sycl::range(bgk_storage.m, bgk_storage.l),
        [a01 = bgk_storage.a01_device, a03 = bgk_storage.a03_device,
         a05 = bgk_storage.a05_device, a08 = bgk_storage.a08_device,
         a10 = bgk_storage.a10_device, a12 = bgk_storage.a12_device,
         a14 = bgk_storage.a14_device, a17 = bgk_storage.a17_device,
         a19 = bgk_storage.a19_device, b01 = bgk_storage.b01_device,
         b03 = bgk_storage.b03_device, b05 = bgk_storage.b05_device,
         b08 = bgk_storage.b08_device, b10 = bgk_storage.b10_device,
         b12 = bgk_storage.b12_device, b14 = bgk_storage.b14_device,
         b17 = bgk_storage.b17_device, b19 = bgk_storage.b19_device,
         obs = bgk_storage.obs_device, omega1 = bgk_storage.omega1,
         cteS = bgk_storage.cteS, omega0 = bgk_storage.omega, mrt_m = MRT_M,
         mrt_m_inv = MRT_M_inv, s_e = mrt_s_e, s_eps = mrt_s_eps, s_q = mrt_s_q,
         fgrad = bgk_storage.fgrad](sycl::item<2> id) {
            const auto j = id.get_id(0) + 1;
            const auto i = id.get_id(1) + 1;
            real_kinds::mykind omega = omega0;

            // 1. STREAMING + caricamento in 'v' (riutilizzato poi per f*)
            std::array<std::array<real_kinds::mykind, 1>, 9> v = {{
                {{a19(i, j)}},      // 0
                {{a05(i - 1, j)}},  // E
                {{a14(i + 1, j)}},  // W
                {{a08(i, j - 1)}},  // N
                {{a17(i, j + 1)}},  // S
                {{a03(i - 1, j - 1)}}, // NE
                {{a12(i + 1, j - 1)}}, // NW
                {{a10(i + 1, j + 1)}}, // SW
                {{a01(i - 1, j + 1)}}, // SE
            }};

            // 2. TRASFORMAZIONE IN SPAZIO DEI MOMENTI: m = M * v
            auto m = matrix_multiply(mrt_m, v);

            const real_kinds::mykind rho = m[0][0] + cte1;
            const real_kinds::mykind jx = m[3][0];
            const real_kinds::mykind jy = m[5][0];

        // 3. FORZA ESTERNA (opzionale)
#if !defined(CHANNEL) && !defined(MYVERSION)
            static constexpr real_kinds::mykind forcex = storage::zero;
            static constexpr real_kinds::mykind forcey = storage::zero;
#endif
#ifdef CHANNEL
#ifdef FORCING_Y
            real_kinds::mykind forcey = fgrad * rho;
            static constexpr real_kinds::mykind forcex = storage::zero;
#else
            real_kinds::mykind forcex = fgrad * rho;
            static constexpr real_kinds::mykind forcey = storage::zero;
#endif
#endif
#ifdef MYVERSION
#ifdef FORCING_Y
            real_kinds::mykind forcey = fgrad * rho;
            static constexpr real_kinds::mykind forcex = storage::zero;
#else
            real_kinds::mykind forcex = fgrad * rho;
            static constexpr real_kinds::mykind forcey = storage::zero;
#endif
#endif

            // Quantita di moto corretta a mezzo passo (Guo forcing)
            const real_kinds::mykind mom_x =
                jx + static_cast<real_kinds::mykind>(0.5) * forcex;
            const real_kinds::mykind mom_y =
                jy + static_cast<real_kinds::mykind>(0.5) * forcey;
            const real_kinds::mykind rhoinv = storage::uno / rho;
            const real_kinds::mykind vx = mom_x * rhoinv;
            const real_kinds::mykind vy = mom_y * rhoinv;
            const real_kinds::mykind j2 =
                (mom_x * mom_x + mom_y * mom_y) * rhoinv;

            // Equilibri condivisi tra LES e rilassamento (zero array meq[9])
            const real_kinds::mykind meq1 =
                -static_cast<real_kinds::mykind>(2) * rho +
                static_cast<real_kinds::mykind>(3) * j2 +
                static_cast<real_kinds::mykind>(2) * cte1;
            const real_kinds::mykind meq7 =
                (mom_x * mom_x - mom_y * mom_y) * rhoinv;
            const real_kinds::mykind meq8 = (mom_x * mom_y) * rhoinv;

#ifdef LES
            // 4. BLOCCO OPZIONALE LES (Smagorinsky dai momenti di non-equilibrio)
            const real_kinds::mykind trace_P =
                (m[1][0] - meq1) / static_cast<real_kinds::mykind>(3);
            const real_kinds::mykind diff_P = m[7][0] - meq7;
            const real_kinds::mykind Pxx =
                static_cast<real_kinds::mykind>(0.5) * (trace_P + diff_P);
            const real_kinds::mykind Pyy =
                static_cast<real_kinds::mykind>(0.5) * (trace_P - diff_P);
            const real_kinds::mykind Pxy = m[8][0] - meq8;

            const real_kinds::mykind Ptotal =
                sycl::sqrt((Pxx * Pxx) + (2 * Pxy * Pxy) + (Pyy * Pyy));

            const real_kinds::mykind Ts =
                1 / (2 * omega1) + sycl::sqrt(18.0 * (cteS * cteS) * Ptotal +
                                              (1.0 / omega1) * (1.0 / omega1)) /
                                       2;
            omega = 1 / Ts;
#endif  // LES

            // 5. RILASSAMENTO IN-PLACE (zero array meq[9], S_m[9], s[9])
            const real_kinds::mykind v_dot_f = vx * forcex + vy * forcey;
            const real_kinds::mykind half =
                static_cast<real_kinds::mykind>(0.5);

            m[1][0] -= s_e * (m[1][0] - meq1) -
                       (storage::uno - half * s_e) *
                           (static_cast<real_kinds::mykind>(6) * v_dot_f);
            {
                const real_kinds::mykind meq2 =
                    rho - static_cast<real_kinds::mykind>(3) * j2 - cte1;
                m[2][0] -=
                    s_eps * (m[2][0] - meq2) -
                    (storage::uno - half * s_eps) *
                        (-static_cast<real_kinds::mykind>(6) * v_dot_f);
            }
            m[3][0] += forcex;
            m[4][0] -= s_q * (m[4][0] + mom_x) -
                       (storage::uno - half * s_q) * (-forcex);
            m[5][0] += forcey;
            m[6][0] -= s_q * (m[6][0] + mom_y) -
                       (storage::uno - half * s_q) * (-forcey);
            m[7][0] -= omega * (m[7][0] - meq7) -
                       (storage::uno - half * omega) *
                           (static_cast<real_kinds::mykind>(2) *
                            (vx * forcex - vy * forcey));
            m[8][0] -= omega * (m[8][0] - meq8) -
                       (storage::uno - half * omega) *
                           (vx * forcey + vy * forcex);

            // 6. TRASFORMAZIONE INVERSA riutilizzando 'v': v = M^-1 * m
            v = matrix_multiply(mrt_m_inv, m);

            // 7. SCRITTURA DEL NUOVO STATO
            a19(i, j) = v[0][0];  // 0
            b05(i, j) = v[1][0];  // E
            b14(i, j) = v[2][0];  // W
            b08(i, j) = v[3][0];  // N
            b17(i, j) = v[4][0];  // S
            b03(i, j) = v[5][0];  // NE
            b12(i, j) = v[6][0];  // NW
            b10(i, j) = v[7][0];  // SW
            b01(i, j) = v[8][0];  // SE
        });
#else
    // BLOCCO ALTERNATIVO: kernel ND-range (1 work-item = 1 nodo).
    static kernel_size_t col_mc_setup(bgk_storage,
                                      bgk_storage.m * bgk_storage.l);

#if defined(BGK_SYCL_LAYOUT_RIGHT)
    const sycl::range<2> global_range(bgk_storage.l, bgk_storage.m);
    const sycl::range<2> local_range(1, col_mc_setup.sizes.block_size);
#else
    const sycl::range<2> global_range(bgk_storage.m, bgk_storage.l);
    const sycl::range<2> local_range(1, col_mc_setup.sizes.block_size);
#endif

    const sycl::nd_range<2> nd_range(global_range, local_range);

    auto event = q.submit([&](sycl::handler &cgh) {
        cgh.parallel_for<class col_MC>(
            nd_range,
            [l = bgk_storage.l, m_dim = bgk_storage.m,
             a01 = bgk_storage.a01_device, a03 = bgk_storage.a03_device,
             a05 = bgk_storage.a05_device, a08 = bgk_storage.a08_device,
             a10 = bgk_storage.a10_device, a12 = bgk_storage.a12_device,
             a14 = bgk_storage.a14_device, a17 = bgk_storage.a17_device,
             a19 = bgk_storage.a19_device, b01 = bgk_storage.b01_device,
             b03 = bgk_storage.b03_device, b05 = bgk_storage.b05_device,
             b08 = bgk_storage.b08_device, b10 = bgk_storage.b10_device,
             b12 = bgk_storage.b12_device, b14 = bgk_storage.b14_device,
             b17 = bgk_storage.b17_device, b19 = bgk_storage.b19_device,
             obs = bgk_storage.obs_device, omega1 = bgk_storage.omega1,
             mrt_m = MRT_M, mrt_m_inv = MRT_M_inv, s_e = mrt_s_e,
             s_eps = mrt_s_eps, s_q = mrt_s_q, cteS = bgk_storage.cteS,
             omega0 = bgk_storage.omega,
             fgrad = bgk_storage.fgrad](sycl::nd_item<2> id) {
#if defined(BGK_SYCL_LAYOUT_RIGHT)
                const auto i = id.get_global_id(0) + 1;
                const auto j = id.get_global_id(1) + 1;
#else
                const auto j = id.get_global_id(0) + 1;
                const auto i = id.get_global_id(1) + 1;
#endif
                if (i > l || j > m_dim) return;

                real_kinds::mykind omega = omega0;

                // 1. STREAMING + caricamento in 'v' (riutilizzato poi per f*)
                std::array<std::array<real_kinds::mykind, 1>, 9> v = {{
                    {{a19(i, j)}},         // 0
                    {{a05(i - 1, j)}},     // E
                    {{a14(i + 1, j)}},     // W
                    {{a08(i, j - 1)}},     // N
                    {{a17(i, j + 1)}},     // S
                    {{a03(i - 1, j - 1)}}, // NE
                    {{a12(i + 1, j - 1)}}, // NW
                    {{a10(i + 1, j + 1)}}, // SW
                    {{a01(i - 1, j + 1)}}, // SE
                }};

                // 2. TRASFORMAZIONE IN SPAZIO DEI MOMENTI: m = M * v
                auto m = matrix_multiply(mrt_m, v);

                const real_kinds::mykind rho = m[0][0] + cte1;
                const real_kinds::mykind jx = m[3][0];
                const real_kinds::mykind jy = m[5][0];

            // 3. FORZA ESTERNA (opzionale)
#if !defined(CHANNEL) && !defined(MYVERSION)
                static constexpr real_kinds::mykind forcex = storage::zero;
                static constexpr real_kinds::mykind forcey = storage::zero;
#endif
#ifdef CHANNEL
#ifdef FORCING_Y
                real_kinds::mykind forcey = fgrad * rho;
                static constexpr real_kinds::mykind forcex = storage::zero;
#else
                real_kinds::mykind forcex = fgrad * rho;
                static constexpr real_kinds::mykind forcey = storage::zero;
#endif
#endif
#ifdef MYVERSION
#ifdef FORCING_Y
                real_kinds::mykind forcey = fgrad * rho;
                static constexpr real_kinds::mykind forcex = storage::zero;
#else
                real_kinds::mykind forcex = fgrad * rho;
                static constexpr real_kinds::mykind forcey = storage::zero;
#endif
#endif

                // Quantita di moto corretta a mezzo passo (Guo forcing)
                const real_kinds::mykind mom_x =
                    jx + static_cast<real_kinds::mykind>(0.5) * forcex;
                const real_kinds::mykind mom_y =
                    jy + static_cast<real_kinds::mykind>(0.5) * forcey;
                const real_kinds::mykind rhoinv = storage::uno / rho;
                const real_kinds::mykind vx = mom_x * rhoinv;
                const real_kinds::mykind vy = mom_y * rhoinv;
                const real_kinds::mykind j2 =
                    (mom_x * mom_x + mom_y * mom_y) * rhoinv;

                // Equilibri condivisi tra LES e rilassamento (zero array meq[9])
                const real_kinds::mykind meq1 =
                    -static_cast<real_kinds::mykind>(2) * rho +
                    static_cast<real_kinds::mykind>(3) * j2 +
                    static_cast<real_kinds::mykind>(2) * cte1;
                const real_kinds::mykind meq7 =
                    (mom_x * mom_x - mom_y * mom_y) * rhoinv;
                const real_kinds::mykind meq8 = (mom_x * mom_y) * rhoinv;

#ifdef LES
                // 4. BLOCCO OPZIONALE LES (Smagorinsky dai momenti di non-equilibrio)
                const real_kinds::mykind trace_P =
                    (m[1][0] - meq1) / static_cast<real_kinds::mykind>(3);
                const real_kinds::mykind diff_P = m[7][0] - meq7;
                const real_kinds::mykind Pxx =
                    static_cast<real_kinds::mykind>(0.5) * (trace_P + diff_P);
                const real_kinds::mykind Pyy =
                    static_cast<real_kinds::mykind>(0.5) * (trace_P - diff_P);
                const real_kinds::mykind Pxy = m[8][0] - meq8;

                const real_kinds::mykind Ptotal =
                    sycl::sqrt((Pxx * Pxx) + (2 * Pxy * Pxy) + (Pyy * Pyy));

                const real_kinds::mykind Ts =
                    1 / (2 * omega1) +
                    sycl::sqrt(18.0 * (cteS * cteS) * Ptotal +
                               (1.0 / omega1) * (1.0 / omega1)) /
                        2;
                omega = 1 / Ts;
#endif  // LES

                // 5. RILASSAMENTO IN-PLACE (zero array meq[9], S_m[9], s[9])
                const real_kinds::mykind v_dot_f = vx * forcex + vy * forcey;
                const real_kinds::mykind half =
                    static_cast<real_kinds::mykind>(0.5);

                m[1][0] -= s_e * (m[1][0] - meq1) -
                           (storage::uno - half * s_e) *
                               (static_cast<real_kinds::mykind>(6) * v_dot_f);
                {
                    const real_kinds::mykind meq2 =
                        rho - static_cast<real_kinds::mykind>(3) * j2 - cte1;
                    m[2][0] -=
                        s_eps * (m[2][0] - meq2) -
                        (storage::uno - half * s_eps) *
                            (-static_cast<real_kinds::mykind>(6) * v_dot_f);
                }
                m[3][0] += forcex;
                m[4][0] -= s_q * (m[4][0] + mom_x) -
                           (storage::uno - half * s_q) * (-forcex);
                m[5][0] += forcey;
                m[6][0] -= s_q * (m[6][0] + mom_y) -
                           (storage::uno - half * s_q) * (-forcey);
                m[7][0] -= omega * (m[7][0] - meq7) -
                           (storage::uno - half * omega) *
                               (static_cast<real_kinds::mykind>(2) *
                                (vx * forcex - vy * forcey));
                m[8][0] -= omega * (m[8][0] - meq8) -
                           (storage::uno - half * omega) *
                               (vx * forcey + vy * forcex);

                // 6. TRASFORMAZIONE INVERSA riutilizzando 'v': v = M^-1 * m
                v = matrix_multiply(mrt_m_inv, m);

                // 7. SCRITTURA DEL NUOVO STATO
                a19(i, j) = v[0][0];  // 0
                b05(i, j) = v[1][0];  // E
                b14(i, j) = v[2][0];  // W
                b08(i, j) = v[3][0];  // N
                b17(i, j) = v[4][0];  // S
                b03(i, j) = v[5][0];  // NE
                b12(i, j) = v[6][0];  // NW
                b10(i, j) = v[7][0];  // SW
                b01(i, j) = v[8][0];  // SE
            });
    });
#endif  // SYCL_ND_RANGE

    event.wait_and_throw();
    // Swap populations
    bgk_storage.swap_populations();
#endif  // FUSED

#ifdef DEBUG_2
    if (bgk_storage.myrank == 0)
        std::cout << "DEBUG2: Exiting from sub. coll_MC\n";
#endif
}

}  // namespace bgk