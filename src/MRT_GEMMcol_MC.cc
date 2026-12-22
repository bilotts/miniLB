    #include <array>
    #include <col_MC.hh>
    #include <cstddef>
    #include <sycl/ext/oneapi/matrix/matrix.hpp>

    // PANORAMICA DEL KERNEL (MRT D2Q9 con GEMM + Scalar Tail su NVIDIA sm_70)
    //
    // Target: NVIDIA Volta (sm_70), warp (sub-group) = 32, tile Tensor Core FP16:
    //   TM = 8, TN = 32, TK = 16 -> accumulatore FP32.
    // Ogni sub-group (32 lane) elabora 32 nodi contigui lungo x (1 nodo per lane).

    namespace bgk {

    namespace syclex = sycl::ext::oneapi::experimental;
    namespace matrix = syclex::matrix;

    static constexpr std::size_t SG_SIZE = 32;
    static constexpr std::size_t TILE_M = 8;
    static constexpr std::size_t TILE_N = 32;
    static constexpr std::size_t TILE_K = 16;

    // Prime 8 righe della matrice d'Humieres M (paddate a 16 colonne con zeri)
    // nell'ordine delle popolazioni [0, e, w, n, s, ne, nw, sw, se].
    static constexpr std::array<float, 8 * 16> MRT_M_8x16_INIT = {
        1,  1,  1,  1, 1,  1, 1, 1, 1,  0,  0, 0,  0,  0,  0,  0,  -4, -1, -1,
        -1, -1, 2,  2, 2,  2, 0, 0, 0,  0,  0, 0,  0,  4,  -2, -2, -2, -2, 1,
        1,  1,  1,  0, 0,  0, 0, 0, 0,  0,  0, 1,  -1, 0,  0,  1,  -1, -1, 1,
        0,  0,  0,  0, 0,  0, 0, 0, -2, 2,  0, 0,  1,  -1, -1, 1,  0,  0,  0,
        0,  0,  0,  0, 0,  0, 0, 1, -1, 1,  1, -1, -1, 0,  0,  0,  0,  0,  0,
        0,  0,  0,  0, -2, 2, 1, 1, -1, -1, 0, 0,  0,  0,  0,  0,  0,  0,  1,
        1,  -1, -1, 0, 0,  0, 0, 0, 0,  0,  0, 0,  0,  0,
    };

    // Righe 1..8 della trasposta M^T (corrispondenti a [E, W, N, S, NE, NW, SW, SE])
    // paddate a 16 colonne con zeri. La riga 0 (popolazione centrale f0) e' calcolata
    // in scalar tail.
    static constexpr std::array<float, 8 * 16> MRT_MT_8x16_INIT = {
        1, -1, -2,  1, -2,  0,  0,  1,  0, 0, 0, 0, 0, 0, 0, 0,
        1, -1, -2, -1,  2,  0,  0,  1,  0, 0, 0, 0, 0, 0, 0, 0,
        1, -1, -2,  0,  0,  1, -2, -1,  0, 0, 0, 0, 0, 0, 0, 0,
        1, -1, -2,  0,  0, -1,  2, -1,  0, 0, 0, 0, 0, 0, 0, 0,
        1,  2,  1,  1,  1,  1,  1,  0,  1, 0, 0, 0, 0, 0, 0, 0,
        1,  2,  1, -1, -1,  1,  1,  0, -1, 0, 0, 0, 0, 0, 0, 0,
        1,  2,  1, -1, -1, -1, -1,  0,  1, 0, 0, 0, 0, 0, 0, 0,
        1,  2,  1,  1,  1, -1, -1,  0, -1, 0, 0, 0, 0, 0, 0, 0,
    };

    // Esegue C(8x32) = A(8x16) * B(16x32) in SLM usando joint_matrix FP16 -> FP32.
    template <std::size_t TILE_M, std::size_t TILE_N, std::size_t TILE_K,
            typename LocalHalfPtr, typename LocalFloatPtr>
    inline void gemm_8x32x16(sycl::sub_group &sg, LocalHalfPtr a_ptr,
                            LocalHalfPtr b_ptr, LocalFloatPtr c_ptr)
    {
        matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::a, TILE_M,
                            TILE_K, matrix::layout::row_major>
            sub_a;
        matrix::joint_matrix<sycl::sub_group, sycl::half, matrix::use::b, TILE_K,
                            TILE_N, matrix::layout::row_major>
            sub_b;
        matrix::joint_matrix<sycl::sub_group, float, matrix::use::accumulator,
                            TILE_M, TILE_N>
            sub_c;

        matrix::joint_matrix_fill(sg, sub_c, 0.0f);
        matrix::joint_matrix_load(sg, sub_a, a_ptr, TILE_K);
        matrix::joint_matrix_load(sg, sub_b, b_ptr, TILE_N);
        matrix::joint_matrix_mad(sg, sub_c, sub_a, sub_b, sub_c);
        matrix::joint_matrix_store(sg, sub_c, c_ptr, TILE_N,
                                matrix::layout::row_major);
        sycl::group_barrier(sg);
    }

    // Diagonale inversa D^-1 = diag(M * M^T)^-1 applicata in fp32 prima di M^T.
    static constexpr std::array<float, 9> MRT_D_INV = {
        1.0f / 9.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 6.0f, 1.0f / 12.0f,
        1.0f / 6.0f, 1.0f / 12.0f, 1.0f / 4.0f,  1.0f / 4.0f,
    };

    // Tassi standard per i momenti non conservati; omega controlla i modi viscosi.
    static constexpr real_kinds::mykind mrt_s_e = 1.64;
    static constexpr real_kinds::mykind mrt_s_eps = 1.54;
    static constexpr real_kinds::mykind mrt_s_q = 1.9;

    void col_MC(storage &bgk_storage, const int itime)
    {
        (void)itime;
        auto &q = *bgk_storage.dev_q;

    #ifdef FUSED
    #ifdef NOSHIFT
        static constexpr real_kinds::mykind cte1 = storage::zero;
    #else
        static constexpr real_kinds::mykind cte1 = storage::uno;
    #endif
        constexpr std::size_t NUM_SG_PER_WG = 4;
        constexpr std::size_t WG_SIZE = NUM_SG_PER_WG * SG_SIZE;

        const std::size_t l_dim = static_cast<std::size_t>(bgk_storage.l);
        const std::size_t m_dim = static_cast<std::size_t>(bgk_storage.m);

    #if defined(BGK_SYCL_LAYOUT_RIGHT)
        const std::size_t j_padded = ((m_dim + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
        const sycl::range<2> global_range(l_dim, j_padded);
        const sycl::range<2> local_range(1, WG_SIZE);
    #else
        const std::size_t i_padded = ((l_dim + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
        const sycl::range<2> global_range(m_dim, i_padded);
        const sycl::range<2> local_range(1, WG_SIZE);
    #endif

        const sycl::nd_range<2> nd_range(global_range, local_range);

        auto event = q.submit([&](sycl::handler &cgh) {
            // Matrice M (8x16) in SLM condivisa dal work-group
            // Matrici M e M^T (8x16) in SLM condivise dal work-group
            sycl::local_accessor<sycl::half, 1> slm_M(
                sycl::range<1>(TILE_M * TILE_K), cgh);
            sycl::local_accessor<sycl::half, 1> slm_MT(
                sycl::range<1>(TILE_M * TILE_K), cgh);
            // Matrice delle popolazioni F / momenti scalati m' (16x32) per sub-group in SLM
            sycl::local_accessor<sycl::half, 1> slm_F(
                sycl::range<1>(NUM_SG_PER_WG * TILE_K * TILE_N), cgh);
            // Output 8x32 in fp32 per sub-group in SLM (momenti M_bl / popolazioni F*)
            sycl::local_accessor<float, 1> slm_Mbl(
                sycl::range<1>(NUM_SG_PER_WG * TILE_M * TILE_N), cgh);

            cgh.parallel_for<class col_MC_GEMM>(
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
                b17 = bgk_storage.b17_device, omega1 = bgk_storage.omega1,
                cteS = bgk_storage.cteS, omega0 = bgk_storage.omega,
                fgrad = bgk_storage.fgrad, s_e = mrt_s_e, s_eps = mrt_s_eps,
                s_q = mrt_s_q, d_inv = MRT_D_INV, mrt_m_init = MRT_M_8x16_INIT,
                mrt_mt_init = MRT_MT_8x16_INIT, slm_M, slm_MT, slm_F, slm_Mbl](
                    sycl::nd_item<2> id) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                    // Caricamento cooperativo di M e M^T (8x16) in SLM
                    const std::size_t lid = id.get_local_linear_id();
                    for (std::size_t idx = lid; idx < TILE_M * TILE_K;
                        idx += WG_SIZE) {
                        slm_M[idx] = static_cast<sycl::half>(mrt_m_init[idx]);
                        slm_MT[idx] = static_cast<sycl::half>(mrt_mt_init[idx]);
                    }
                    sycl::group_barrier(id.get_group());

                    sycl::sub_group sg = id.get_sub_group();
                    const std::size_t sg_id = sg.get_group_linear_id();
                    const std::size_t lane = sg.get_local_linear_id();

    #if defined(BGK_SYCL_LAYOUT_RIGHT)
                    const auto i = static_cast<int>(id.get_global_id(0)) + 1;
                    const auto j = static_cast<int>(id.get_global_id(1)) + 1;
    #else
                    const auto j = static_cast<int>(id.get_global_id(0)) + 1;
                    const auto i = static_cast<int>(id.get_global_id(1)) + 1;
    #endif
                    const bool in_bounds = (i <= l && j <= m_dim);

                    auto slm_M_ptr =
                        slm_M.get_multi_ptr<sycl::access::decorated::no>();
                    auto slm_MT_ptr =
                        slm_MT.get_multi_ptr<sycl::access::decorated::no>();
                    auto tile_F_mptr =
                        slm_F.get_multi_ptr<sycl::access::decorated::no>() +
                        sg_id * (TILE_K * TILE_N);
                    auto tile_Mbl_mptr =
                        slm_Mbl.get_multi_ptr<sycl::access::decorated::no>() +
                        sg_id * (TILE_M * TILE_N);

                    sycl::half *tile_F = tile_F_mptr.get();
                    float *tile_Mbl = tile_Mbl_mptr.get();

                    // 1. STREAMING + creazione matrice delle popolazioni F (16x32)
                    // in SLM
                    float f5 = 0.0f, f6 = 0.0f, f7 = 0.0f, f8 = 0.0f;
                    if (in_bounds) {
                        const float f0 = static_cast<float>(a19(i, j));
                        const float f1 = static_cast<float>(a05(i - 1, j));
                        const float f2 = static_cast<float>(a14(i + 1, j));
                        const float f3 = static_cast<float>(a08(i, j - 1));
                        const float f4 = static_cast<float>(a17(i, j + 1));
                        f5 = static_cast<float>(a03(i - 1, j - 1));
                        f6 = static_cast<float>(a12(i + 1, j - 1));
                        f7 = static_cast<float>(a10(i + 1, j + 1));
                        f8 = static_cast<float>(a01(i - 1, j + 1));

                        tile_F[0 * TILE_N + lane] = static_cast<sycl::half>(f0);
                        tile_F[1 * TILE_N + lane] = static_cast<sycl::half>(f1);
                        tile_F[2 * TILE_N + lane] = static_cast<sycl::half>(f2);
                        tile_F[3 * TILE_N + lane] = static_cast<sycl::half>(f3);
                        tile_F[4 * TILE_N + lane] = static_cast<sycl::half>(f4);
                        tile_F[5 * TILE_N + lane] = static_cast<sycl::half>(f5);
                        tile_F[6 * TILE_N + lane] = static_cast<sycl::half>(f6);
                        tile_F[7 * TILE_N + lane] = static_cast<sycl::half>(f7);
                        tile_F[8 * TILE_N + lane] = static_cast<sycl::half>(f8);
                    }
                    else {
                        for (std::size_t r = 0; r < 9; ++r) {
                            tile_F[r * TILE_N + lane] =
                                static_cast<sycl::half>(0.0f);
                        }
                    }
                    for (std::size_t r = 9; r < TILE_K; ++r) {
                        tile_F[r * TILE_N + lane] = static_cast<sycl::half>(0.0f);
                    }

                    // 2. BARRIER: garantisce che tutta la matrice F del sub-group
                    // sia in SLM
                    sycl::group_barrier(sg);

                    // 3. PRIMA MM: M_bl[0..7] = M[0..7] * F (tile 8x32x16 su Tensor Core)
                    gemm_8x32x16<TILE_M, TILE_N, TILE_K>(sg, slm_M_ptr, tile_F_mptr,
                                                        tile_Mbl_mptr);

                    // Scalar tail (9a riga di M): m8 = pxy = f5 - f6 + f7 - f8
                    real_kinds::mykind m8 =
                        static_cast<real_kinds::mykind>((f5 - f6) + (f7 - f8));

                    // 4. RILASSAMENTO ELEMENTWISE IN FP32 + SCALA D^-1
                    float f0_star = 0.0f;
                    if (in_bounds) {
                        real_kinds::mykind m0 = tile_Mbl[0 * TILE_N + lane];
                        real_kinds::mykind m1 = tile_Mbl[1 * TILE_N + lane];
                        real_kinds::mykind m2 = tile_Mbl[2 * TILE_N + lane];
                        real_kinds::mykind m3 = tile_Mbl[3 * TILE_N + lane];
                        real_kinds::mykind m4 = tile_Mbl[4 * TILE_N + lane];
                        real_kinds::mykind m5 = tile_Mbl[5 * TILE_N + lane];
                        real_kinds::mykind m6 = tile_Mbl[6 * TILE_N + lane];
                        real_kinds::mykind m7 = tile_Mbl[7 * TILE_N + lane];

                        real_kinds::mykind omega = omega0;
                        const real_kinds::mykind rho = m0 + cte1;
                        const real_kinds::mykind jx = m3;
                        const real_kinds::mykind jy = m5;

    #if !defined(CHANNEL) && !defined(MYVERSION)
                        static constexpr real_kinds::mykind forcex = storage::zero;
                        static constexpr real_kinds::mykind forcey = storage::zero;
    #endif
    #if defined(CHANNEL) || defined(MYVERSION)
    #ifdef FORCING_Y
                        real_kinds::mykind forcey = fgrad * rho;
                        static constexpr real_kinds::mykind forcex = storage::zero;
    #else
                        real_kinds::mykind forcex = fgrad * rho;
                        static constexpr real_kinds::mykind forcey = storage::zero;
    #endif
    #endif

                        // Quantita' di moto corretta a mezzo passo (Guo forcing)
                        const real_kinds::mykind mom_x =
                            jx + static_cast<real_kinds::mykind>(0.5) * forcex;
                        const real_kinds::mykind mom_y =
                            jy + static_cast<real_kinds::mykind>(0.5) * forcey;
                        const real_kinds::mykind rhoinv = storage::uno / rho;
                        const real_kinds::mykind vx = mom_x * rhoinv;
                        const real_kinds::mykind vy = mom_y * rhoinv;
                        const real_kinds::mykind j2 =
                            (mom_x * mom_x + mom_y * mom_y) * rhoinv;

                        const real_kinds::mykind meq1 =
                            -static_cast<real_kinds::mykind>(2) * rho +
                            static_cast<real_kinds::mykind>(3) * j2 +
                            static_cast<real_kinds::mykind>(2) * cte1;
                        const real_kinds::mykind meq7 =
                            (mom_x * mom_x - mom_y * mom_y) * rhoinv;
                        const real_kinds::mykind meq8 = (mom_x * mom_y) * rhoinv;

    #ifdef LES
                        // Blocco opzionale LES (Smagorinsky dai momenti di
                        // non-equilibrio)
                        const real_kinds::mykind trace_P =
                            (m1 - meq1) / static_cast<real_kinds::mykind>(3);
                        const real_kinds::mykind diff_P = m7 - meq7;
                        const real_kinds::mykind Pxx =
                            static_cast<real_kinds::mykind>(0.5) *
                            (trace_P + diff_P);
                        const real_kinds::mykind Pyy =
                            static_cast<real_kinds::mykind>(0.5) *
                            (trace_P - diff_P);
                        const real_kinds::mykind Pxy = m8 - meq8;

                        const real_kinds::mykind Ptotal =
                            sycl::sqrt((Pxx * Pxx) + (2 * Pxy * Pxy) + (Pyy * Pyy));
                        const real_kinds::mykind Ts =
                            1 / (2 * omega1) +
                            sycl::sqrt(18.0 * (cteS * cteS) * Ptotal +
                                    (1.0 / omega1) * (1.0 / omega1)) /
                                2;
                        omega = 1 / Ts;
    #endif  // LES

                        const real_kinds::mykind v_dot_f =
                            vx * forcex + vy * forcey;
                        const real_kinds::mykind half =
                            static_cast<real_kinds::mykind>(0.5);

                        m1 -= s_e * (m1 - meq1) -
                            (storage::uno - half * s_e) *
                                (static_cast<real_kinds::mykind>(6) * v_dot_f);
                        {
                            const real_kinds::mykind meq2 =
                                rho - static_cast<real_kinds::mykind>(3) * j2 -
                                cte1;
                            m2 -=
                                s_eps * (m2 - meq2) -
                                (storage::uno - half * s_eps) *
                                    (-static_cast<real_kinds::mykind>(6) * v_dot_f);
                        }
                        m3 += forcex;
                        m4 -= s_q * (m4 + mom_x) -
                            (storage::uno - half * s_q) * (-forcex);
                        m5 += forcey;
                        m6 -= s_q * (m6 + mom_y) -
                            (storage::uno - half * s_q) * (-forcey);
                        m7 -= omega * (m7 - meq7) -
                            (storage::uno - half * omega) *
                                (static_cast<real_kinds::mykind>(2) *
                                (vx * forcex - vy * forcey));
                        m8 -= omega * (m8 - meq8) - (storage::uno - half * omega) *
                                                        (vx * forcey + vy * forcex);

                        // Scala D^-1 in fp32 prima della seconda MM con M^T
                        const float m0p = static_cast<float>(m0) * d_inv[0];
                        const float m1p = static_cast<float>(m1) * d_inv[1];
                        const float m2p = static_cast<float>(m2) * d_inv[2];

                        // Scalar tail del 2o prodotto: popolazione centrale f0*
                        // (riga 0 di M^T)
                        f0_star = m0p - 4.0f * m1p + 4.0f * m2p;

                        tile_F[0 * TILE_N + lane] = static_cast<sycl::half>(m0p);
                        tile_F[1 * TILE_N + lane] = static_cast<sycl::half>(m1p);
                        tile_F[2 * TILE_N + lane] = static_cast<sycl::half>(m2p);
                        tile_F[3 * TILE_N + lane] = static_cast<sycl::half>(
                            static_cast<float>(m3) * d_inv[3]);
                        tile_F[4 * TILE_N + lane] = static_cast<sycl::half>(
                            static_cast<float>(m4) * d_inv[4]);
                        tile_F[5 * TILE_N + lane] = static_cast<sycl::half>(
                            static_cast<float>(m5) * d_inv[5]);
                        tile_F[6 * TILE_N + lane] = static_cast<sycl::half>(
                            static_cast<float>(m6) * d_inv[6]);
                        tile_F[7 * TILE_N + lane] = static_cast<sycl::half>(
                            static_cast<float>(m7) * d_inv[7]);
                        tile_F[8 * TILE_N + lane] = static_cast<sycl::half>(
                            static_cast<float>(m8) * d_inv[8]);
                    }
                    else {
                        for (std::size_t r = 0; r < 9; ++r) {
                            tile_F[r * TILE_N + lane] =
                                static_cast<sycl::half>(0.0f);
                        }
                    }
                    sycl::group_barrier(sg);

                    // 5. SECONDA MM: F*[1..8] = M^T[1..8] * (D^-1 * M_bl*)
                    gemm_8x32x16<TILE_M, TILE_N, TILE_K>(sg, slm_MT_ptr,
                                                        tile_F_mptr, tile_Mbl_mptr);

                    // 6. SCRITTURA DEL NUOVO STATO (coalescente)
                    if (in_bounds) {
                        a19(i, j) = static_cast<real_kinds::mystorage>(f0_star);
                        b05(i, j) = static_cast<real_kinds::mystorage>(tile_Mbl[0 * TILE_N + lane]);  // E
                        b14(i, j) = static_cast<real_kinds::mystorage>(tile_Mbl[1 * TILE_N + lane]);  // W
                        b08(i, j) = static_cast<real_kinds::mystorage>(tile_Mbl[2 * TILE_N + lane]);  // N
                        b17(i, j) = static_cast<real_kinds::mystorage>(tile_Mbl[3 * TILE_N + lane]);  // S
                        b03(i, j) = static_cast<real_kinds::mystorage>(tile_Mbl[4 * TILE_N + lane]);  // NE
                        b12(i, j) = static_cast<real_kinds::mystorage>(tile_Mbl[5 * TILE_N + lane]);  // NW
                        b10(i, j) = static_cast<real_kinds::mystorage>(tile_Mbl[6 * TILE_N + lane]);  // SW
                        b01(i, j) = static_cast<real_kinds::mystorage>(tile_Mbl[7 * TILE_N + lane]);  // SE
                    }
                });
        });

        event.wait_and_throw();
        bgk_storage.swap_populations();
    #endif  // FUSED

    #ifdef DEBUG_2
        if (bgk_storage.myrank == 0)
            std::cout << "DEBUG2: Exiting from sub. coll_MC (MRT_GEMM)\n";
    #endif
    }

    }  // namespace bgk
