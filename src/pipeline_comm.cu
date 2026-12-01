#include "beaver_api.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
struct NvtxScope {
    explicit NvtxScope(const char* name) { nvtxRangePushA(name); }
    ~NvtxScope() { nvtxRangePop(); }
};
#define BEAVER_NVTX_RANGE(name) NvtxScope nvtx_scope_##__LINE__(name)
#else
#define BEAVER_NVTX_RANGE(name) do {} while (0)
#endif

namespace beaver {

namespace {

// Reusable per-SystemContext CUDA Event pool (zero cudaEventCreate/Destroy
// during timed iterations, cleaned up automatically in beaver_destroy_system).
struct PipelineEventPool {
    bool initialized = false;
    int dev_id[2] = {0, 0};
    cudaEvent_t init_masked[2] = {nullptr, nullptr};
    cudaEvent_t init_d2h[2] = {nullptr, nullptr};
    cudaEvent_t init_comm[2] = {nullptr, nullptr};
    std::vector<cudaEvent_t> chunk_masked[2];
    std::vector<cudaEvent_t> chunk_d2h[2];
    std::vector<cudaEvent_t> chunk_comm[2];

    void ensure(const SystemContext& sys, int P) {
        if (!initialized) {
            for (int p = 0; p < 2; ++p) {
                dev_id[p] = sys.party[p].device_id;
                CUDA_CHECK(cudaSetDevice(dev_id[p]));
                CUDA_CHECK(cudaEventCreateWithFlags(&init_masked[p], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&init_d2h[p], cudaEventDisableTiming));
                CUDA_CHECK(cudaEventCreateWithFlags(&init_comm[p], cudaEventDisableTiming));
            }
            initialized = true;
        }
        const size_t need = static_cast<size_t>(P);
        if (chunk_comm[0].size() < need) {
            for (int p = 0; p < 2; ++p) {
                CUDA_CHECK(cudaSetDevice(dev_id[p]));
                const size_t old_sz = chunk_comm[p].size();
                chunk_masked[p].resize(need, nullptr);
                chunk_d2h[p].resize(need, nullptr);
                chunk_comm[p].resize(need, nullptr);
                for (size_t i = old_sz; i < need; ++i) {
                    CUDA_CHECK(cudaEventCreateWithFlags(&chunk_masked[p][i], cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&chunk_d2h[p][i], cudaEventDisableTiming));
                    CUDA_CHECK(cudaEventCreateWithFlags(&chunk_comm[p][i], cudaEventDisableTiming));
                }
            }
        }
    }

    void destroy() {
        if (!initialized) return;
        for (int p = 0; p < 2; ++p) {
            cudaSetDevice(dev_id[p]);
            if (init_masked[p]) cudaEventDestroy(init_masked[p]);
            if (init_d2h[p]) cudaEventDestroy(init_d2h[p]);
            if (init_comm[p]) cudaEventDestroy(init_comm[p]);
            for (cudaEvent_t ev : chunk_masked[p]) {
                if (ev) cudaEventDestroy(ev);
            }
            for (cudaEvent_t ev : chunk_d2h[p]) {
                if (ev) cudaEventDestroy(ev);
            }
            for (cudaEvent_t ev : chunk_comm[p]) {
                if (ev) cudaEventDestroy(ev);
            }
            init_masked[p] = nullptr;
            init_d2h[p] = nullptr;
            init_comm[p] = nullptr;
            chunk_masked[p].clear();
            chunk_d2h[p].clear();
            chunk_comm[p].clear();
        }
        initialized = false;
    }
};

std::mutex g_pool_mutex;
std::unordered_map<const SystemContext*, PipelineEventPool> g_event_pools;

PipelineEventPool& get_event_pool(const SystemContext& sys, int P) {
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    PipelineEventPool& pool = g_event_pools[&sys];
    pool.ensure(sys, P);
    return pool;
}

void destroy_event_pool(const SystemContext& sys) {
    std::lock_guard<std::mutex> lock(g_pool_mutex);
    auto it = g_event_pools.find(&sys);
    if (it != g_event_pools.end()) {
        it->second.destroy();
        g_event_pools.erase(it);
    }
}

ChunkAxis resolve_chunk_axis(const SystemContext& sys, ChunkAxis requested) {
    if (requested == ChunkAxis::Row) return ChunkAxis::Row;
    if (requested == ChunkAxis::Col) return ChunkAxis::Col;
    // Auto: exchange smaller matrix upfront; pipeline chunks of the larger matrix.
    //   M >= N -> KN <= MK -> exchange full E upfront, pipeline row-chunks of D.
    //   M <  N -> MK <  KN -> exchange full D upfront, pipeline col-chunks of E.
    return (sys.M >= sys.N) ? ChunkAxis::Row : ChunkAxis::Col;
}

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

// Zero-host-sync bidirectional contiguous exchange on `comm_stream` for all 3 comm modes.
// Contract:
//   - Caller must ensure `p.comm_stream` has already waited on `p`'s local mask event.
//   - On return, `ev_comm_done[owner]` is recorded on `owner`'s `comm_stream` where:
//       * P2P / Delay: `owner == peer` (peer's comm_stream wrote into p's d_*_peer)
//       * Host:        `owner == p`    (p's comm_stream performed H2D into p's d_*_peer)
void exchange_contiguous_async(SystemContext& sys,
                               const BenchConfig& cfg,
                               size_t elem_offset,
                               size_t elem_count,
                               bool is_D,
                               cudaEvent_t ev_d2h[2],
                               cudaEvent_t ev_comm_done[2]) {
    PartyContext& p0 = sys.party[0];
    PartyContext& p1 = sys.party[1];

    if (elem_count == 0) {
        CUDA_CHECK(cudaSetDevice(p0.device_id));
        CUDA_CHECK(cudaEventRecord(ev_comm_done[0], p0.comm_stream));
        CUDA_CHECK(cudaSetDevice(p1.device_id));
        CUDA_CHECK(cudaEventRecord(ev_comm_done[1], p1.comm_stream));
        return;
    }

    const size_t bytes = elem_count * sizeof(uint64_t);
    const uint64_t* src0 = (is_D ? p0.d_D_local : p0.d_E_local) + elem_offset;
    const uint64_t* src1 = (is_D ? p1.d_D_local : p1.d_E_local) + elem_offset;
    uint64_t* dst0 = (is_D ? p0.d_D_peer : p0.d_E_peer) + elem_offset;
    uint64_t* dst1 = (is_D ? p1.d_D_peer : p1.d_E_peer) + elem_offset;

    if (cfg.comm_mode == CommMode::P2P || cfg.comm_mode == CommMode::Delay) {
        if (sys.single_gpu_sim) {
            CUDA_CHECK(cudaSetDevice(p0.device_id));
            CUDA_CHECK(cudaMemcpyAsync(dst1, src0, bytes, cudaMemcpyDeviceToDevice, p0.comm_stream));
            if (cfg.comm_mode == CommMode::Delay) {
                enqueue_simulated_delay(bytes, cfg, p0.device_id, p0.comm_stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_comm_done[0], p0.comm_stream));

            CUDA_CHECK(cudaMemcpyAsync(dst0, src1, bytes, cudaMemcpyDeviceToDevice, p1.comm_stream));
            if (cfg.comm_mode == CommMode::Delay) {
                enqueue_simulated_delay(bytes, cfg, p1.device_id, p1.comm_stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_comm_done[1], p1.comm_stream));
        } else {
            CUDA_CHECK(cudaSetDevice(p0.device_id));
            CUDA_CHECK(cudaMemcpyPeerAsync(dst1, p1.device_id, src0, p0.device_id, bytes, p0.comm_stream));
            if (cfg.comm_mode == CommMode::Delay) {
                enqueue_simulated_delay(bytes, cfg, p0.device_id, p0.comm_stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_comm_done[0], p0.comm_stream));

            CUDA_CHECK(cudaSetDevice(p1.device_id));
            CUDA_CHECK(cudaMemcpyPeerAsync(dst0, p0.device_id, src1, p1.device_id, bytes, p1.comm_stream));
            if (cfg.comm_mode == CommMode::Delay) {
                enqueue_simulated_delay(bytes, cfg, p1.device_id, p1.comm_stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_comm_done[1], p1.comm_stream));
        }
        return;
    }

    // CommMode::Host: fully asynchronous D2H -> cross-stream event -> H2D (zero host sync!)
    uint64_t* h0 = (is_D ? p0.h_D_stage : p0.h_E_stage) + elem_offset;
    uint64_t* h1 = (is_D ? p1.h_D_stage : p1.h_E_stage) + elem_offset;

    CUDA_CHECK(cudaSetDevice(p0.device_id));
    CUDA_CHECK(cudaMemcpyAsync(h0, src0, bytes, cudaMemcpyDeviceToHost, p0.comm_stream));
    CUDA_CHECK(cudaEventRecord(ev_d2h[0], p0.comm_stream));

    CUDA_CHECK(cudaSetDevice(p1.device_id));
    CUDA_CHECK(cudaMemcpyAsync(h1, src1, bytes, cudaMemcpyDeviceToHost, p1.comm_stream));
    CUDA_CHECK(cudaEventRecord(ev_d2h[1], p1.comm_stream));

    CUDA_CHECK(cudaSetDevice(p0.device_id));
    CUDA_CHECK(cudaStreamWaitEvent(p0.comm_stream, ev_d2h[1], 0));
    CUDA_CHECK(cudaMemcpyAsync(dst0, h1, bytes, cudaMemcpyHostToDevice, p0.comm_stream));
    CUDA_CHECK(cudaEventRecord(ev_comm_done[0], p0.comm_stream));

    CUDA_CHECK(cudaSetDevice(p1.device_id));
    CUDA_CHECK(cudaStreamWaitEvent(p1.comm_stream, ev_d2h[0], 0));
    CUDA_CHECK(cudaMemcpyAsync(dst1, h0, bytes, cudaMemcpyHostToDevice, p1.comm_stream));
    CUDA_CHECK(cudaEventRecord(ev_comm_done[1], p1.comm_stream));
}

// Zero-host-sync bidirectional 2D column-slice exchange of E[:, col_start:col_end) (K x N).
// Uses contiguous fast path when col_start == 0 && col_end == N.
// Uses cudaMemcpy3DPeerAsync (depth=1) for 2-GPU P2P/Delay, cudaMemcpy2DAsync for 1-GPU sim
// and Host-staged transfers (packed contiguously into disjoint slices of h_E_stage).
void exchange_col_slice_async(SystemContext& sys,
                              const BenchConfig& cfg,
                              int col_start,
                              int col_end,
                              cudaEvent_t ev_d2h[2],
                              cudaEvent_t ev_comm_done[2]) {
    const int col_count = col_end - col_start;
    if (col_start == 0 && col_end == sys.N) {
        const size_t sz_kn = static_cast<size_t>(sys.K) * sys.N;
        exchange_contiguous_async(sys, cfg, 0, sz_kn, /*is_D=*/false, ev_d2h, ev_comm_done);
        return;
    }

    PartyContext& p0 = sys.party[0];
    PartyContext& p1 = sys.party[1];
    if (col_count <= 0 || sys.K <= 0) {
        CUDA_CHECK(cudaSetDevice(p0.device_id));
        CUDA_CHECK(cudaEventRecord(ev_comm_done[0], p0.comm_stream));
        CUDA_CHECK(cudaSetDevice(p1.device_id));
        CUDA_CHECK(cudaEventRecord(ev_comm_done[1], p1.comm_stream));
        return;
    }

    const size_t pitch_bytes = static_cast<size_t>(sys.N) * sizeof(uint64_t);
    const size_t width_bytes = static_cast<size_t>(col_count) * sizeof(uint64_t);
    const size_t height_rows = static_cast<size_t>(sys.K);
    const size_t total_bytes = width_bytes * height_rows;

    const uint64_t* src0 = p0.d_E_local + col_start;
    const uint64_t* src1 = p1.d_E_local + col_start;
    uint64_t* dst0 = p0.d_E_peer + col_start;
    uint64_t* dst1 = p1.d_E_peer + col_start;

    if (cfg.comm_mode == CommMode::P2P || cfg.comm_mode == CommMode::Delay) {
        if (sys.single_gpu_sim) {
            CUDA_CHECK(cudaSetDevice(p0.device_id));
            CUDA_CHECK(cudaMemcpy2DAsync(dst1, pitch_bytes, src0, pitch_bytes,
                                         width_bytes, height_rows,
                                         cudaMemcpyDeviceToDevice, p0.comm_stream));
            if (cfg.comm_mode == CommMode::Delay) {
                enqueue_simulated_delay(total_bytes, cfg, p0.device_id, p0.comm_stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_comm_done[0], p0.comm_stream));

            CUDA_CHECK(cudaMemcpy2DAsync(dst0, pitch_bytes, src1, pitch_bytes,
                                         width_bytes, height_rows,
                                         cudaMemcpyDeviceToDevice, p1.comm_stream));
            if (cfg.comm_mode == CommMode::Delay) {
                enqueue_simulated_delay(total_bytes, cfg, p1.device_id, p1.comm_stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_comm_done[1], p1.comm_stream));
        } else {
            CUDA_CHECK(cudaSetDevice(p0.device_id));
            cudaMemcpy3DPeerParms parms0{};
            parms0.srcPtr = make_cudaPitchedPtr(const_cast<uint64_t*>(src0), pitch_bytes, width_bytes, height_rows);
            parms0.srcDevice = p0.device_id;
            parms0.dstPtr = make_cudaPitchedPtr(dst1, pitch_bytes, width_bytes, height_rows);
            parms0.dstDevice = p1.device_id;
            parms0.extent = make_cudaExtent(width_bytes, height_rows, 1);
            CUDA_CHECK(cudaMemcpy3DPeerAsync(&parms0, p0.comm_stream));
            if (cfg.comm_mode == CommMode::Delay) {
                enqueue_simulated_delay(total_bytes, cfg, p0.device_id, p0.comm_stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_comm_done[0], p0.comm_stream));

            CUDA_CHECK(cudaSetDevice(p1.device_id));
            cudaMemcpy3DPeerParms parms1{};
            parms1.srcPtr = make_cudaPitchedPtr(const_cast<uint64_t*>(src1), pitch_bytes, width_bytes, height_rows);
            parms1.srcDevice = p1.device_id;
            parms1.dstPtr = make_cudaPitchedPtr(dst0, pitch_bytes, width_bytes, height_rows);
            parms1.dstDevice = p0.device_id;
            parms1.extent = make_cudaExtent(width_bytes, height_rows, 1);
            CUDA_CHECK(cudaMemcpy3DPeerAsync(&parms1, p1.comm_stream));
            if (cfg.comm_mode == CommMode::Delay) {
                enqueue_simulated_delay(total_bytes, cfg, p1.device_id, p1.comm_stream);
            }
            CUDA_CHECK(cudaEventRecord(ev_comm_done[1], p1.comm_stream));
        }
        return;
    }

    // CommMode::Host: pack column slice contiguously into disjoint pinned slice
    // [col_start * K, col_end * K) of h_E_stage so chunks never alias in host memory.
    const size_t host_elem_offset = static_cast<size_t>(col_start) * sys.K;
    uint64_t* h0 = p0.h_E_stage + host_elem_offset;
    uint64_t* h1 = p1.h_E_stage + host_elem_offset;

    CUDA_CHECK(cudaSetDevice(p0.device_id));
    CUDA_CHECK(cudaMemcpy2DAsync(h0, width_bytes, src0, pitch_bytes,
                                 width_bytes, height_rows,
                                 cudaMemcpyDeviceToHost, p0.comm_stream));
    CUDA_CHECK(cudaEventRecord(ev_d2h[0], p0.comm_stream));

    CUDA_CHECK(cudaSetDevice(p1.device_id));
    CUDA_CHECK(cudaMemcpy2DAsync(h1, width_bytes, src1, pitch_bytes,
                                 width_bytes, height_rows,
                                 cudaMemcpyDeviceToHost, p1.comm_stream));
    CUDA_CHECK(cudaEventRecord(ev_d2h[1], p1.comm_stream));

    CUDA_CHECK(cudaSetDevice(p0.device_id));
    CUDA_CHECK(cudaStreamWaitEvent(p0.comm_stream, ev_d2h[1], 0));
    CUDA_CHECK(cudaMemcpy2DAsync(dst0, pitch_bytes, h1, width_bytes,
                                 width_bytes, height_rows,
                                 cudaMemcpyHostToDevice, p0.comm_stream));
    CUDA_CHECK(cudaEventRecord(ev_comm_done[0], p0.comm_stream));

    CUDA_CHECK(cudaSetDevice(p1.device_id));
    CUDA_CHECK(cudaStreamWaitEvent(p1.comm_stream, ev_d2h[0], 0));
    CUDA_CHECK(cudaMemcpy2DAsync(dst1, pitch_bytes, h0, width_bytes,
                                 width_bytes, height_rows,
                                 cudaMemcpyHostToDevice, p1.comm_stream));
    CUDA_CHECK(cudaEventRecord(ev_comm_done[1], p1.comm_stream));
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
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    BEAVER_NVTX_RANGE("beaver_pipelined_online");

    const ChunkAxis axis = resolve_chunk_axis(sys, cfg.axis);
    const int dim_len = (axis == ChunkAxis::Row) ? sys.M : sys.N;
    const int P = std::max(1, std::min(cfg.chunks, dim_len));

    const size_t sz_mk = static_cast<size_t>(sys.M) * sys.K;
    const size_t sz_kn = static_cast<size_t>(sys.K) * sys.N;

    PipelineEventPool& pool = get_event_pool(sys, P);

    const int base_len = dim_len / P;
    const int rem_len = dim_len % P;

    auto chunk_bounds = [base_len, rem_len](int idx, int& lo, int& hi) {
        lo = idx * base_len + std::min(idx, rem_len);
        hi = lo + base_len + (idx < rem_len ? 1 : 0);
    };

    auto comm_ready_owner = [&cfg](int p) -> int {
        // In Host mode, p's own comm_stream wrote p.d_*_peer (H2D).
        // In P2P / Delay mode, peer's comm_stream wrote p.d_*_peer.
        return (cfg.comm_mode == CommMode::Host) ? p : (1 - p);
    };

    if (axis == ChunkAxis::Row) {
        // ====================================================================
        // Row-Chunking Path (M >= N or axis == Row):
        //   1. Mask full E_p -> immediately start full-E exchange on comm_stream
        //      while compute_stream masks D_p chunk-by-chunk (overlapped!).
        //   2. Reconstruct full E on compute_stream once E arrives.
        //   3. Pipeline P row-chunks of D_i: comm_stream transfers D_{i+1}
        //      while compute_stream reconstructs D_i and executes Z_i.
        // ====================================================================
        {
            BEAVER_NVTX_RANGE("phase_mask_and_init_E_comm");
            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                launch_mask_sub(pc.d_Y, pc.d_B, pc.d_E_local, sz_kn, pc.compute_stream);
                CUDA_CHECK(cudaEventRecord(pool.init_masked[p], pc.compute_stream));
            }

            // Enqueue full-E exchange on comm_stream right away (waits only for E mask)
            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                CUDA_CHECK(cudaStreamWaitEvent(pc.comm_stream, pool.init_masked[p], 0));
            }
            exchange_contiguous_async(sys, cfg, 0, sz_kn, /*is_D=*/false,
                                      pool.init_d2h, pool.init_comm);

            // Mask D_p chunk-by-chunk on compute_stream while full-E is in flight
            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                for (int i = 0; i < P; ++i) {
                    int r0 = 0, r1 = 0;
                    chunk_bounds(i, r0, r1);
                    const size_t offset = static_cast<size_t>(r0) * sys.K;
                    const size_t count = static_cast<size_t>(r1 - r0) * sys.K;
                    launch_mask_sub(pc.d_X + offset, pc.d_A + offset,
                                    pc.d_D_local + offset, count, pc.compute_stream);
                    CUDA_CHECK(cudaEventRecord(pool.chunk_masked[p][i], pc.compute_stream));
                }
            }

            // Reconstruct full E on compute_stream once peer's E arrives
            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                CUDA_CHECK(cudaStreamWaitEvent(pc.compute_stream,
                                               pool.init_comm[comm_ready_owner(p)], 0));
                launch_reconstruct_add(pc.d_E_local, pc.d_E_peer, pc.d_E_open,
                                       sz_kn, pc.compute_stream);
            }
        }

        // Event-synchronized row-chunk pipeline (zero host sync inside loop!)
        for (int i = 0; i < P; ++i) {
            BEAVER_NVTX_RANGE("row_chunk_stage");
            int r0 = 0, r1 = 0;
            chunk_bounds(i, r0, r1);
            const size_t offset = static_cast<size_t>(r0) * sys.K;
            const size_t count = static_cast<size_t>(r1 - r0) * sys.K;

            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                CUDA_CHECK(cudaStreamWaitEvent(pc.comm_stream, pool.chunk_masked[p][i], 0));
            }
            cudaEvent_t ev_d2h[2] = {pool.chunk_d2h[0][i], pool.chunk_d2h[1][i]};
            cudaEvent_t ev_comm[2] = {pool.chunk_comm[0][i], pool.chunk_comm[1][i]};
            exchange_contiguous_async(sys, cfg, offset, count, /*is_D=*/true, ev_d2h, ev_comm);

            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                CUDA_CHECK(cudaStreamWaitEvent(pc.compute_stream,
                                               ev_comm[comm_ready_owner(p)], 0));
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
    } else {
        // ====================================================================
        // Column-Chunking Path (M < N, e.g. skinny inference, or axis == Col):
        //   1. Mask full D_p (smaller!) -> immediately start full-D exchange on
        //      comm_stream while compute_stream masks E_p column-chunks (2D).
        //   2. Reconstruct full D on compute_stream once D arrives.
        //   3. Pipeline P column-chunks of E_j: comm_stream transfers E[:, c0:c1)
        //      while compute_stream reconstructs E_j (2D) and executes Z[:, c0:c1).
        // ====================================================================
        {
            BEAVER_NVTX_RANGE("phase_mask_and_init_D_comm");
            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                launch_mask_sub(pc.d_X, pc.d_A, pc.d_D_local, sz_mk, pc.compute_stream);
                CUDA_CHECK(cudaEventRecord(pool.init_masked[p], pc.compute_stream));
            }

            // Enqueue full-D exchange on comm_stream right away (waits only for D mask)
            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                CUDA_CHECK(cudaStreamWaitEvent(pc.comm_stream, pool.init_masked[p], 0));
            }
            exchange_contiguous_async(sys, cfg, 0, sz_mk, /*is_D=*/true,
                                      pool.init_d2h, pool.init_comm);

            // Mask E_p column-chunk-by-chunk on compute_stream while full-D is in flight
            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                for (int j = 0; j < P; ++j) {
                    int c0 = 0, c1 = 0;
                    chunk_bounds(j, c0, c1);
                    launch_mask_sub_2d(pc.d_Y, pc.d_B, pc.d_E_local,
                                       sys.K, sys.N, c0, c1, pc.compute_stream);
                    CUDA_CHECK(cudaEventRecord(pool.chunk_masked[p][j], pc.compute_stream));
                }
            }

            // Reconstruct full D on compute_stream once peer's D arrives
            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                CUDA_CHECK(cudaStreamWaitEvent(pc.compute_stream,
                                               pool.init_comm[comm_ready_owner(p)], 0));
                launch_reconstruct_add(pc.d_D_local, pc.d_D_peer, pc.d_D_open,
                                       sz_mk, pc.compute_stream);
            }
        }

        // Event-synchronized column-chunk pipeline (zero host sync inside loop!)
        for (int j = 0; j < P; ++j) {
            BEAVER_NVTX_RANGE("col_chunk_stage");
            int c0 = 0, c1 = 0;
            chunk_bounds(j, c0, c1);

            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                CUDA_CHECK(cudaStreamWaitEvent(pc.comm_stream, pool.chunk_masked[p][j], 0));
            }
            cudaEvent_t ev_d2h[2] = {pool.chunk_d2h[0][j], pool.chunk_d2h[1][j]};
            cudaEvent_t ev_comm[2] = {pool.chunk_comm[0][j], pool.chunk_comm[1][j]};
            exchange_col_slice_async(sys, cfg, c0, c1, ev_d2h, ev_comm);

            for (int p = 0; p < 2; ++p) {
                PartyContext& pc = sys.party[p];
                CUDA_CHECK(cudaSetDevice(pc.device_id));
                CUDA_CHECK(cudaStreamWaitEvent(pc.compute_stream,
                                               ev_comm[comm_ready_owner(p)], 0));
                launch_reconstruct_add_2d(pc.d_E_local,
                                          pc.d_E_peer,
                                          pc.d_E_open,
                                          sys.K,
                                          sys.N,
                                          c0,
                                          c1,
                                          pc.compute_stream);
                BeaverChunkArgs args = make_chunk_args(pc, 0, sys.M, c0, c1);
                if (fused) {
                    launch_beaver_chunk_fused(args, pc.compute_stream);
                } else {
                    launch_beaver_chunk_unfused(args, pc.compute_stream);
                }
            }
        }
    }

    sync_both_parties(sys);

    const auto t1 = Clock::now();
    if (timings) {
        timings->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timings->mask_ms = -1.0;
        timings->comm_ms = -1.0;
        timings->comp_ms = -1.0;
        timings->resolved_axis = axis;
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
    destroy_event_pool(sys);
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
