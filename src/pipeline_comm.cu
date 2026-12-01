#include "beaver_api.h"

#include <algorithm>
#include <chrono>
#include <cstring>

namespace beaver {

namespace {

// Async GPU-side delay kernel on comm_stream for CommMode::Delay.
// Uses PTX %globaltimer (nanosecond clock) with 1 thread so it consumes ~0% SM
// compute while keeping comm_stream asynchronously busy — allowing true overlap
// with compute_stream in V2/V3 and clean visibility in Nsight Systems (nsys).
__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void comm_delay_kernel(uint64_t delay_ns) {
    const uint64_t start = read_globaltimer_ns();
    while (read_globaltimer_ns() - start < delay_ns) {
        // spin on a single thread
    }
}

void enqueue_simulated_delay(size_t bytes,
                             const BenchConfig& cfg,
                             int device_id,
                             cudaStream_t comm_stream) {
    if (cfg.comm_mode != CommMode::Delay) return;

    double total_ns = cfg.latency_us * 1e3;
    if (cfg.bw_gbps > 0.0 && bytes > 0) {
        // bw_gbps is gigabits per second (10^9 bits/s) -> bytes / (bw_gbps * 1e9 / 8)
        const double transfer_sec = (static_cast<double>(bytes) * 8.0) / (cfg.bw_gbps * 1e9);
        total_ns += transfer_sec * 1e9;
    }
    if (total_ns <= 1.0) return;

    CUDA_CHECK(cudaSetDevice(device_id));
    comm_delay_kernel<<<1, 1, 0, comm_stream>>>(static_cast<uint64_t>(total_ns));
    CUDA_CHECK(cudaGetLastError());
}

// Exchanges a contiguous region [offset, offset + count) of `local_buf` between
// Party 0 and Party 1 into each party's `peer_buf`.
// Synchronous barrier inside only when Host mode needs host round-trip sync.
void exchange_contiguous(SystemContext& sys,
                         const BenchConfig& cfg,
                         size_t elem_offset,
                         size_t elem_count,
                         bool is_D) {
    if (elem_count == 0) return;
    const size_t bytes = elem_count * sizeof(uint64_t);

    PartyContext& p0 = sys.party[0];
    PartyContext& p1 = sys.party[1];

    const uint64_t* src0 = (is_D ? p0.d_D_local : p0.d_E_local) + elem_offset;
    const uint64_t* src1 = (is_D ? p1.d_D_local : p1.d_E_local) + elem_offset;
    uint64_t* dst0 = (is_D ? p0.d_D_peer : p0.d_E_peer) + elem_offset;
    uint64_t* dst1 = (is_D ? p1.d_D_peer : p1.d_E_peer) + elem_offset;

    if (cfg.comm_mode == CommMode::P2P || cfg.comm_mode == CommMode::Delay) {
        if (sys.single_gpu_sim) {
            CUDA_CHECK(cudaSetDevice(p0.device_id));
            CUDA_CHECK(cudaMemcpyAsync(dst1, src0, bytes, cudaMemcpyDeviceToDevice, p0.comm_stream));
            CUDA_CHECK(cudaMemcpyAsync(dst0, src1, bytes, cudaMemcpyDeviceToDevice, p1.comm_stream));
        } else {
            CUDA_CHECK(cudaSetDevice(p0.device_id));
            CUDA_CHECK(cudaMemcpyPeerAsync(dst1, p1.device_id, src0, p0.device_id, bytes, p0.comm_stream));
            CUDA_CHECK(cudaSetDevice(p1.device_id));
            CUDA_CHECK(cudaMemcpyPeerAsync(dst0, p0.device_id, src1, p1.device_id, bytes, p1.comm_stream));
        }
        if (cfg.comm_mode == CommMode::Delay) {
            enqueue_simulated_delay(bytes, cfg, p0.device_id, p0.comm_stream);
            enqueue_simulated_delay(bytes, cfg, p1.device_id, p1.comm_stream);
        }
        return;
    }

    // CommMode::Host: staged through pinned host memory (D2H -> H2D)
    uint64_t* h0 = (is_D ? p0.h_D_stage : p0.h_E_stage) + elem_offset;
    uint64_t* h1 = (is_D ? p1.h_D_stage : p1.h_E_stage) + elem_offset;

    CUDA_CHECK(cudaSetDevice(p0.device_id));
    CUDA_CHECK(cudaMemcpyAsync(h0, src0, bytes, cudaMemcpyDeviceToHost, p0.comm_stream));
    CUDA_CHECK(cudaSetDevice(p1.device_id));
    CUDA_CHECK(cudaMemcpyAsync(h1, src1, bytes, cudaMemcpyDeviceToHost, p1.comm_stream));

    CUDA_CHECK(cudaStreamSynchronize(p0.comm_stream));
    CUDA_CHECK(cudaStreamSynchronize(p1.comm_stream));

    CUDA_CHECK(cudaSetDevice(p0.device_id));
    CUDA_CHECK(cudaMemcpyAsync(dst0, h1, bytes, cudaMemcpyHostToDevice, p0.comm_stream));
    CUDA_CHECK(cudaSetDevice(p1.device_id));
    CUDA_CHECK(cudaMemcpyAsync(dst1, h0, bytes, cudaMemcpyHostToDevice, p1.comm_stream));
}

BeaverChunkArgs make_chunk_args(const PartyContext& pc,
                                int row_start,
                                int row_end,
                                int col_start,
                                int col_end) {
    BeaverChunkArgs args;
    args.D = pc.d_D_open;
    args.B = pc.d_B;
    args.A = pc.d_A;
    args.E = pc.d_E_open;
    args.C = pc.d_C;
    args.Z = pc.d_Z;
    args.tmp1 = pc.d_tmp1;
    args.tmp2 = pc.d_tmp2;
    args.tmp3 = pc.d_tmp3;
    args.M = pc.M;
    args.K = pc.K;
    args.N = pc.N;
    args.row_start = row_start;
    args.row_end = row_end;
    args.col_start = col_start;
    args.col_end = col_end;
    args.party_id = pc.party_id;
    return args;
}

void sync_both_parties(SystemContext& sys) {
    for (int p = 0; p < 2; ++p) {
        CUDA_CHECK(cudaSetDevice(sys.party[p].device_id));
        CUDA_CHECK(cudaStreamSynchronize(sys.party[p].compute_stream));
        CUDA_CHECK(cudaStreamSynchronize(sys.party[p].comm_stream));
    }
}

void run_sequential_online(SystemContext& sys,
                           const BenchConfig& cfg,
                           bool fused,
                           PhaseTimings* timings) {
    using Clock = std::chrono::steady_clock;
    const size_t sz_mk = static_cast<size_t>(sys.M) * sys.K;
    const size_t sz_kn = static_cast<size_t>(sys.K) * sys.N;

    const auto t0 = Clock::now();

    // Phase 1: Local masking (D_p = X_p - A_p, E_p = Y_p - B_p)
    for (int p = 0; p < 2; ++p) {
        PartyContext& pc = sys.party[p];
        CUDA_CHECK(cudaSetDevice(pc.device_id));
        launch_mask_sub(pc.d_X, pc.d_A, pc.d_D_local, sz_mk, pc.compute_stream);
        launch_mask_sub(pc.d_Y, pc.d_B, pc.d_E_local, sz_kn, pc.compute_stream);
    }
    sync_both_parties(sys);
    const auto t1 = Clock::now();

    // Phase 2: Sequential communication of full D and full E + reconstruction
    exchange_contiguous(sys, cfg, 0, sz_mk, /*is_D=*/true);
    exchange_contiguous(sys, cfg, 0, sz_kn, /*is_D=*/false);
    sync_both_parties(sys);

    for (int p = 0; p < 2; ++p) {
        PartyContext& pc = sys.party[p];
        CUDA_CHECK(cudaSetDevice(pc.device_id));
        launch_reconstruct_add(pc.d_D_local, pc.d_D_peer, pc.d_D_open, sz_mk, pc.compute_stream);
        launch_reconstruct_add(pc.d_E_local, pc.d_E_peer, pc.d_E_open, sz_kn, pc.compute_stream);
    }
    sync_both_parties(sys);
    const auto t2 = Clock::now();

    // Phase 3: Full local Beaver MatMul
    for (int p = 0; p < 2; ++p) {
        PartyContext& pc = sys.party[p];
        CUDA_CHECK(cudaSetDevice(pc.device_id));
        BeaverChunkArgs args = make_chunk_args(pc, 0, sys.M, 0, sys.N);
        if (fused) {
            launch_beaver_chunk_fused(args, pc.compute_stream);
        } else {
            launch_beaver_chunk_unfused(args, pc.compute_stream);
        }
    }
    sync_both_parties(sys);
    const auto t3 = Clock::now();

    if (timings) {
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };
        timings->total_ms = ms(t0, t3);
        timings->mask_ms = ms(t0, t1);
        timings->comm_ms = ms(t1, t2);
        timings->comp_ms = ms(t2, t3);
        timings->resolved_axis = ChunkAxis::Row;
    }
}

void run_pipelined_online(SystemContext& sys,
                          const BenchConfig& cfg,
                          bool fused,
                          PhaseTimings* timings) {
    // ========================================================================
    // TODO(communication branch — Owner: Bic1210):
    // Upgrade this baseline chunked pipeline into the full dependency-aware
    // dual-stream async pipeline!
    //
    // Key design points from the paper methodology (Section 3.2):
    //   1. Dependency awareness:
    //      Computing row-chunk Z_i = C_i + D_i*B + A_i*E + (p==0)*D_i*E
    //      requires chunk D_i AND the FULL matrix E.
    //      - If M >= N (or axis == Row): mask E_p -> exchange FULL E FIRST
    //        (overlapping with masking D_p on compute_stream!), then pipeline
    //        P row-chunks of D_i: [comm D_{i+1} on comm_stream || compute Z_i
    //        on compute_stream] synchronized purely with CUDA Events
    //        (cudaEventRecord / cudaStreamWaitEvent — NO host syncs inside loop!).
    //      - If M < N (skinny M << N, or axis == Col): invert the axis!
    //        Exchange FULL D first (smaller!), then pipeline P column-chunks
    //        of E_j using `cudaMemcpy2DPeerAsync` (or packed/strided transfer)
    //        + `launch_mask_sub_2d` / `launch_reconstruct_add_2d` +
    //        `make_chunk_args(pc, 0, M, c0, c1)`.
    //   2. Zero host synchronization inside the chunk loop:
    //      Pre-create event pools in SystemContext / internal cache so there
    //      is zero cudaEventCreate/Destroy overhead per iteration.
    //   3. Host-staged & Delay comm modes:
    //      Ensure CommMode::Host (using pinned buffers + events / async staging)
    //      and CommMode::Delay (async comm_delay_kernel on comm_stream) both
    //      overlap cleanly with compute_stream and produce clean nsys timelines.
    //   4. Analytical chunk model validation:
    //      Validate optimal P* = argmin_P T(P; M, K, N, B_comm, T_launch)
    //      across P in {1, 2, 4, 8, 16, 32}.
    // ========================================================================
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    const int P = std::max(1, std::min(cfg.chunks, sys.M));
    const size_t sz_mk = static_cast<size_t>(sys.M) * sys.K;
    const size_t sz_kn = static_cast<size_t>(sys.K) * sys.N;

    // Step 1: Mask E_p and D_p, then exchange full E first (required by all row chunks)
    for (int p = 0; p < 2; ++p) {
        PartyContext& pc = sys.party[p];
        CUDA_CHECK(cudaSetDevice(pc.device_id));
        launch_mask_sub(pc.d_Y, pc.d_B, pc.d_E_local, sz_kn, pc.compute_stream);
        launch_mask_sub(pc.d_X, pc.d_A, pc.d_D_local, sz_mk, pc.compute_stream);
    }
    sync_both_parties(sys);

    exchange_contiguous(sys, cfg, 0, sz_kn, /*is_D=*/false);
    sync_both_parties(sys);

    for (int p = 0; p < 2; ++p) {
        PartyContext& pc = sys.party[p];
        CUDA_CHECK(cudaSetDevice(pc.device_id));
        launch_reconstruct_add(pc.d_E_local, pc.d_E_peer, pc.d_E_open, sz_kn, pc.compute_stream);
    }

    // Step 2: Baseline event-synced row-chunk loop (scaffold for Bic1210 to optimize)
    std::vector<cudaEvent_t> d_ready_ev[2];
    for (int p = 0; p < 2; ++p) {
        CUDA_CHECK(cudaSetDevice(sys.party[p].device_id));
        d_ready_ev[p].resize(P);
        for (int i = 0; i < P; ++i) {
            CUDA_CHECK(cudaEventCreateWithFlags(&d_ready_ev[p][i], cudaEventDisableTiming));
        }
    }

    const int base_rows = sys.M / P;
    const int rem_rows = sys.M % P;

    for (int i = 0; i < P; ++i) {
        const int r0 = i * base_rows + std::min(i, rem_rows);
        const int r1 = r0 + base_rows + (i < rem_rows ? 1 : 0);
        const size_t offset = static_cast<size_t>(r0) * sys.K;
        const size_t count = static_cast<size_t>(r1 - r0) * sys.K;

        // Enqueue comm for chunk i on comm_stream
        exchange_contiguous(sys, cfg, offset, count, /*is_D=*/true);

        // Record arrival events on comm_stream (note: cross-GPU ordering in P2P)
        for (int p = 0; p < 2; ++p) {
            CUDA_CHECK(cudaSetDevice(sys.party[p].device_id));
            CUDA_CHECK(cudaEventRecord(d_ready_ev[p][i], sys.party[p].comm_stream));
        }

        // Each party waits for peer's comm_stream (which wrote into its d_D_peer)
        for (int p = 0; p < 2; ++p) {
            const int peer = 1 - p;
            PartyContext& pc = sys.party[p];
            CUDA_CHECK(cudaSetDevice(pc.device_id));
            CUDA_CHECK(cudaStreamWaitEvent(pc.compute_stream, d_ready_ev[peer][i], 0));
            if (cfg.comm_mode == CommMode::Host) {
                CUDA_CHECK(cudaStreamWaitEvent(pc.compute_stream, d_ready_ev[p][i], 0));
            }
            launch_reconstruct_add(pc.d_D_local + offset,
                                   pc.d_D_peer + offset,
                                   pc.d_D_open + offset,
                                   count,
                                   pc.compute_stream);
            BeaverChunkArgs args = make_chunk_args(pc, r0, r1, 0, sys.N);
            if (fused) {
                launch_beaver_chunk_fused(args, pc.compute_stream);
            } else {
                launch_beaver_chunk_unfused(args, pc.compute_stream);
            }
        }
    }

    sync_both_parties(sys);

    for (int p = 0; p < 2; ++p) {
        CUDA_CHECK(cudaSetDevice(sys.party[p].device_id));
        for (int i = 0; i < P; ++i) {
            CUDA_CHECK(cudaEventDestroy(d_ready_ev[p][i]));
        }
    }

    const auto t1 = Clock::now();
    if (timings) {
        timings->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timings->mask_ms = -1.0;
        timings->comm_ms = -1.0;
        timings->comp_ms = -1.0;
        timings->resolved_axis = ChunkAxis::Row;
    }
}

} // namespace

void beaver_init_system(SystemContext& sys,
                        int M,
                        int K,
                        int N,
                        bool force_single_gpu) {
    sys.M = M;
    sys.K = K;
    sys.N = N;

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count <= 0) {
        std::fprintf(stderr, "Error: No CUDA devices found.\n");
        std::exit(EXIT_FAILURE);
    }

    sys.single_gpu_sim = force_single_gpu || (device_count < 2);
    sys.p2p_enabled = false;

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    sys.gpu_name = prop.name;
    for (char& ch : sys.gpu_name) {
        if (ch == ' ' || ch == ',') ch = '_';
    }

    if (!sys.single_gpu_sim) {
        int can01 = 0, can10 = 0;
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can01, 0, 1));
        CUDA_CHECK(cudaDeviceCanAccessPeer(&can10, 1, 0));
        if (can01 && can10) {
            CUDA_CHECK(cudaSetDevice(0));
            cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
            if (e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) {
                CUDA_CHECK(e0);
            }
            cudaGetLastError(); // clear already-enabled if any
            CUDA_CHECK(cudaSetDevice(1));
            cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
            if (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled) {
                CUDA_CHECK(e1);
            }
            cudaGetLastError();
            sys.p2p_enabled = true;
        }
    }

    const size_t bytes_mk = static_cast<size_t>(M) * K * sizeof(uint64_t);
    const size_t bytes_kn = static_cast<size_t>(K) * N * sizeof(uint64_t);
    const size_t bytes_mn = static_cast<size_t>(M) * N * sizeof(uint64_t);

    for (int p = 0; p < 2; ++p) {
        PartyContext& pc = sys.party[p];
        pc.party_id = p;
        pc.device_id = sys.single_gpu_sim ? 0 : p;
        pc.M = M;
        pc.K = K;
        pc.N = N;

        CUDA_CHECK(cudaSetDevice(pc.device_id));
        CUDA_CHECK(cudaMalloc(&pc.d_X, bytes_mk));
        CUDA_CHECK(cudaMalloc(&pc.d_Y, bytes_kn));
        CUDA_CHECK(cudaMalloc(&pc.d_A, bytes_mk));
        CUDA_CHECK(cudaMalloc(&pc.d_B, bytes_kn));
        CUDA_CHECK(cudaMalloc(&pc.d_C, bytes_mn));

        CUDA_CHECK(cudaMalloc(&pc.d_D_local, bytes_mk));
        CUDA_CHECK(cudaMalloc(&pc.d_D_peer, bytes_mk));
        CUDA_CHECK(cudaMalloc(&pc.d_D_open, bytes_mk));
        CUDA_CHECK(cudaMalloc(&pc.d_E_local, bytes_kn));
        CUDA_CHECK(cudaMalloc(&pc.d_E_peer, bytes_kn));
        CUDA_CHECK(cudaMalloc(&pc.d_E_open, bytes_kn));

        CUDA_CHECK(cudaMalloc(&pc.d_Z, bytes_mn));
        CUDA_CHECK(cudaMalloc(&pc.d_tmp1, bytes_mn));
        CUDA_CHECK(cudaMalloc(&pc.d_tmp2, bytes_mn));
        CUDA_CHECK(cudaMalloc(&pc.d_tmp3, bytes_mn));

        CUDA_CHECK(cudaMallocHost(&pc.h_D_stage, bytes_mk));
        CUDA_CHECK(cudaMallocHost(&pc.h_E_stage, bytes_kn));

        CUDA_CHECK(cudaStreamCreateWithFlags(&pc.compute_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaStreamCreateWithFlags(&pc.comm_stream, cudaStreamNonBlocking));
    }
}

void beaver_destroy_system(SystemContext& sys) {
    for (int p = 0; p < 2; ++p) {
        PartyContext& pc = sys.party[p];
        CUDA_CHECK(cudaSetDevice(pc.device_id));

        if (pc.compute_stream) cudaStreamDestroy(pc.compute_stream);
        if (pc.comm_stream) cudaStreamDestroy(pc.comm_stream);

        cudaFree(pc.d_X);
        cudaFree(pc.d_Y);
        cudaFree(pc.d_A);
        cudaFree(pc.d_B);
        cudaFree(pc.d_C);
        cudaFree(pc.d_D_local);
        cudaFree(pc.d_D_peer);
        cudaFree(pc.d_D_open);
        cudaFree(pc.d_E_local);
        cudaFree(pc.d_E_peer);
        cudaFree(pc.d_E_open);
        cudaFree(pc.d_Z);
        cudaFree(pc.d_tmp1);
        cudaFree(pc.d_tmp2);
        cudaFree(pc.d_tmp3);
        cudaFreeHost(pc.h_D_stage);
        cudaFreeHost(pc.h_E_stage);

        pc = PartyContext{};
    }
}

void beaver_upload_inputs(SystemContext& sys, const HostProblem& prob) {
    const size_t bytes_mk = static_cast<size_t>(prob.M) * prob.K * sizeof(uint64_t);
    const size_t bytes_kn = static_cast<size_t>(prob.K) * prob.N * sizeof(uint64_t);
    const size_t bytes_mn = static_cast<size_t>(prob.M) * prob.N * sizeof(uint64_t);

    for (int p = 0; p < 2; ++p) {
        PartyContext& pc = sys.party[p];
        CUDA_CHECK(cudaSetDevice(pc.device_id));
        CUDA_CHECK(cudaMemcpy(pc.d_X, prob.X_share[p].data(), bytes_mk, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pc.d_Y, prob.Y_share[p].data(), bytes_kn, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pc.d_A, prob.A_share[p].data(), bytes_mk, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pc.d_B, prob.B_share[p].data(), bytes_kn, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(pc.d_C, prob.C_share[p].data(), bytes_mn, cudaMemcpyHostToDevice));
    }
}

void beaver_download_outputs(SystemContext& sys,
                             std::vector<uint64_t>& Z0,
                             std::vector<uint64_t>& Z1) {
    const size_t sz_mn = static_cast<size_t>(sys.M) * sys.N;
    const size_t bytes_mn = sz_mn * sizeof(uint64_t);
    Z0.resize(sz_mn);
    Z1.resize(sz_mn);

    CUDA_CHECK(cudaSetDevice(sys.party[0].device_id));
    CUDA_CHECK(cudaMemcpy(Z0.data(), sys.party[0].d_Z, bytes_mn, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaSetDevice(sys.party[1].device_id));
    CUDA_CHECK(cudaMemcpy(Z1.data(), sys.party[1].d_Z, bytes_mn, cudaMemcpyDeviceToHost));
}

void beaver_prepare_kernel_only_inputs(SystemContext& sys,
                                       const HostProblem& prob,
                                       int party_id) {
    const size_t sz_mk = static_cast<size_t>(prob.M) * prob.K;
    const size_t sz_kn = static_cast<size_t>(prob.K) * prob.N;
    std::vector<uint64_t> D(sz_mk), E(sz_kn);
    for (size_t i = 0; i < sz_mk; ++i) {
        D[i] = prob.X[i] - (prob.A_share[0][i] + prob.A_share[1][i]);
    }
    for (size_t i = 0; i < sz_kn; ++i) {
        E[i] = prob.Y[i] - (prob.B_share[0][i] + prob.B_share[1][i]);
    }
    PartyContext& pc = sys.party[party_id];
    CUDA_CHECK(cudaSetDevice(pc.device_id));
    CUDA_CHECK(cudaMemcpy(pc.d_D_open, D.data(), sz_mk * sizeof(uint64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(pc.d_E_open, E.data(), sz_kn * sizeof(uint64_t), cudaMemcpyHostToDevice));
}

void beaver_run_online(SystemContext& sys,
                       const BenchConfig& cfg,
                       PhaseTimings* timings) {
    switch (cfg.version) {
        case Version::V0:
            run_sequential_online(sys, cfg, /*fused=*/false, timings);
            break;
        case Version::V1:
            run_sequential_online(sys, cfg, /*fused=*/true, timings);
            break;
        case Version::V2:
            run_pipelined_online(sys, cfg, /*fused=*/false, timings);
            break;
        case Version::V3:
            run_pipelined_online(sys, cfg, /*fused=*/true, timings);
            break;
    }
}

void beaver_run_kernel_only(SystemContext& sys,
                            const BenchConfig& cfg,
                            double* elapsed_ms) {
    const int p = (cfg.kernel_party_id == 1) ? 1 : 0;
    PartyContext& pc = sys.party[p];
    CUDA_CHECK(cudaSetDevice(pc.device_id));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    if (elapsed_ms) {
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));
        CUDA_CHECK(cudaEventRecord(ev_start, pc.compute_stream));
    }

    BeaverChunkArgs args = make_chunk_args(pc, 0, sys.M, 0, sys.N);
    const bool fused = (cfg.version == Version::V1 || cfg.version == Version::V3);
    if (fused) {
        launch_beaver_chunk_fused(args, pc.compute_stream);
    } else {
        launch_beaver_chunk_unfused(args, pc.compute_stream);
    }

    if (elapsed_ms) {
        CUDA_CHECK(cudaEventRecord(ev_stop, pc.compute_stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        *elapsed_ms = static_cast<double>(ms);
        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));
    } else {
        CUDA_CHECK(cudaStreamSynchronize(pc.compute_stream));
    }
}

} // namespace beaver
