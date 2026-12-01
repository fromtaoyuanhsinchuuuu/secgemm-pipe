#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// ============================================================================
// LOCKED INTERFACE CONTRACT (main branch)
// ----------------------------------------------------------------------------
// Both parallel tracks depend on this header:
//   - Computation track (`computation` branch): owns `src/kernels_comp.cu`
//   - Communication track (`communication` branch): owns `src/pipeline_comm.cu`
//
// Do NOT change existing struct fields or function signatures in this file
// without coordinating with your teammate on `main`.
//
// Ring semantics:
//   All values live in Z_{2^64} represented as `uint64_t` in Row-Major layout.
//   Unsigned 64-bit wraparound arithmetic in C++/CUDA naturally implements
//   exact arithmetic modulo 2^64 with zero explicit modulo overhead.
//
// Beaver Triple Online Phase (2-Party Additive Secret Sharing):
//   Inputs:  X = X_0 + X_1  (M x K),  Y = Y_0 + Y_1  (K x N)
//   Triple:  A = A_0 + A_1  (M x K),  B = B_0 + B_1  (K x N),
//            C = C_0 + C_1  (M x N)  where C = A * B (mod 2^64)
//   Step 1:  D_p = X_p - A_p,  E_p = Y_p - B_p
//   Step 2:  Open D = D_0 + D_1,  E = E_0 + E_1  via inter-GPU exchange
//   Step 3:  Z_p = C_p + D * B_p + A_p * E + (p == 0 ? D * E : 0)
//   Check:   Z_0 + Z_1 == X * Y (mod 2^64) bit-exactly.
// ============================================================================

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d (%s): %s\n",             \
                         __FILE__, __LINE__, #call,                            \
                         cudaGetErrorString(err__));                           \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace beaver {

enum class Version {
    V0 = 0, // Unfused naive GEMM + Sequential comm (baseline)
    V1 = 1, // Fused tiled GEMM + Sequential comm (computation optimization)
    V2 = 2, // Unfused naive GEMM + Chunked dual-stream pipeline (comm overlap)
    V3 = 3  // Fused tiled GEMM + Chunked dual-stream pipeline (combined)
};

enum class CommMode {
    P2P = 0,   // Native GPU-to-GPU cudaMemcpyPeerAsync (NVLink / PCIe)
    Host = 1,  // Host-staged pinned-memory transfer (D2H -> H2D across GPUs)
    Delay = 2  // Host/P2P + bandwidth/latency emulation (e.g. 10-100 Gbps LAN)
};

enum class ChunkAxis {
    Auto = 0,  // Row-chunk D if M >= N (exchange E first); col-chunk E if M < N (exchange D first)
    Row = 1,   // Always exchange full E first, then pipeline row chunks of D
    Col = 2    // Always exchange full D first, then pipeline col chunks of E
};

enum class VerifyMode {
    Auto = 0,   // Full CPU matmul when M*K*N <= 2e8, else exact sampled verification
    Full = 1,   // Full bit-exact CPU reference check on all M*N outputs
    Sample = 2, // Exact bit-exact check on deterministic sample of output entries
    None = 3    // Skip verification (e.g., inside ncu/nsys runs)
};

struct BenchConfig {
    Version version = Version::V0;
    int M = 1024;
    int K = 1024;
    int N = 1024;
    int chunks = 1;                  // Number of pipeline chunks P (V2/V3)
    CommMode comm_mode = CommMode::P2P;
    double bw_gbps = 0.0;            // Used when comm_mode == Delay (e.g. 10, 25, 100)
    double latency_us = 0.0;         // Used when comm_mode == Delay (e.g. 20, 50)
    ChunkAxis axis = ChunkAxis::Auto;
    int warmup = 3;
    int iters = 10;
    VerifyMode verify = VerifyMode::Auto;
    uint64_t seed = 42;
    bool force_single_gpu = false;   // Force 1-GPU simulation even if >=2 GPUs exist
    bool kernel_only = false;        // Profile/bench ONLY the local Beaver compute kernel on GPU 0
    int kernel_party_id = 0;         // Party ID (0 or 1) used in --kernel-only mode
};

// Host-side problem instance with secret shares & plaintext ground truth inputs.
struct HostProblem {
    int M = 0;
    int K = 0;
    int N = 0;

    // Plaintext matrices (only for verification)
    std::vector<uint64_t> X;         // M x K
    std::vector<uint64_t> Y;         // K x N

    // Secret shares per party p in {0, 1}
    std::vector<uint64_t> X_share[2]; // M x K
    std::vector<uint64_t> Y_share[2]; // K x N
    std::vector<uint64_t> A_share[2]; // M x K
    std::vector<uint64_t> B_share[2]; // K x N
    std::vector<uint64_t> C_share[2]; // M x N  (C_0 + C_1 == A * B mod 2^64)
};

// Device-side buffers & streams for one party (GPU 0 for party 0, GPU 1 for party 1).
struct PartyContext {
    int party_id = 0;
    int device_id = 0;
    int M = 0;
    int K = 0;
    int N = 0;

    // Input shares resident on this party's GPU
    uint64_t* d_X = nullptr;         // M x K
    uint64_t* d_Y = nullptr;         // K x N
    uint64_t* d_A = nullptr;         // M x K
    uint64_t* d_B = nullptr;         // K x N
    uint64_t* d_C = nullptr;         // M x N

    // Online-phase buffers (separate local/peer/open prevents concurrent R/W races)
    uint64_t* d_D_local = nullptr;   // M x K : X_p - A_p
    uint64_t* d_D_peer = nullptr;    // M x K : received D_{1-p}
    uint64_t* d_D_open = nullptr;    // M x K : D_0 + D_1
    uint64_t* d_E_local = nullptr;   // K x N : Y_p - B_p
    uint64_t* d_E_peer = nullptr;    // K x N : received E_{1-p}
    uint64_t* d_E_open = nullptr;    // K x N : E_0 + E_1

    // Output share Z_p
    uint64_t* d_Z = nullptr;         // M x N

    // Unfused scratch buffers (used ONLY by V0/V2; untouched by V1/V3)
    uint64_t* d_tmp1 = nullptr;      // M x N
    uint64_t* d_tmp2 = nullptr;      // M x N
    uint64_t* d_tmp3 = nullptr;      // M x N

    // Pinned host staging buffers (used by CommMode::Host and CommMode::Delay)
    uint64_t* h_D_stage = nullptr;   // M x K
    uint64_t* h_E_stage = nullptr;   // K x N

    // Primary streams (communication branch may add extra events/streams internally)
    cudaStream_t compute_stream = nullptr;
    cudaStream_t comm_stream = nullptr;
};

struct SystemContext {
    PartyContext party[2];
    bool single_gpu_sim = false;
    bool p2p_enabled = false;
    std::string gpu_name;
    int M = 0;
    int K = 0;
    int N = 0;
};

struct PhaseTimings {
    double total_ms = 0.0;
    double mask_ms = -1.0;   // -1 when overlapped / not separately synchronized
    double comm_ms = -1.0;
    double comp_ms = -1.0;
    ChunkAxis resolved_axis = ChunkAxis::Row;
};

// Unified argument pack for computing a rectangular output sub-block
// [row_start, row_end) x [col_start, col_end) of:
//   Z[r, c] = C[r, c] + (D * B)[r, c] + (A * E)[r, c] + (party_id == 0 ? (D * E)[r, c] : 0)
// All matrices are full Row-Major arrays with leading dimensions:
//   D, A: K  |  B, E: N  |  C, Z, tmp1, tmp2, tmp3: N
struct BeaverChunkArgs {
    const uint64_t* D = nullptr;     // [M x K], valid on rows [row_start, row_end)
    const uint64_t* B = nullptr;     // [K x N], valid on cols [col_start, col_end)
    const uint64_t* A = nullptr;     // [M x K]
    const uint64_t* E = nullptr;     // [K x N], valid on cols [col_start, col_end)
    const uint64_t* C = nullptr;     // [M x N]
    uint64_t* Z = nullptr;           // [M x N]

    // Scratch buffers of shape [M x N] used ONLY by unfused kernels (V0/V2).
    // Fused kernels (V1/V3) MUST NOT read or write tmp1/tmp2/tmp3.
    uint64_t* tmp1 = nullptr;
    uint64_t* tmp2 = nullptr;
    uint64_t* tmp3 = nullptr;

    int M = 0;
    int K = 0;
    int N = 0;
    int row_start = 0;
    int row_end = 0;
    int col_start = 0;
    int col_end = 0;
    int party_id = 0;                // 0 or 1
};

struct VerifyResult {
    bool passed = false;
    std::string status;              // "PASS_FULL", "PASS_SAMPLE", "SKIP", "FAIL"
    size_t checked_elements = 0;
    size_t mismatch_count = 0;
    int first_bad_row = -1;
    int first_bad_col = -1;
    uint64_t expected_val = 0;
    uint64_t actual_val = 0;
};

// ============================================================================
// String helpers
// ============================================================================
inline const char* version_to_str(Version v) {
    switch (v) {
        case Version::V0: return "v0";
        case Version::V1: return "v1";
        case Version::V2: return "v2";
        case Version::V3: return "v3";
    }
    return "v0";
}

inline const char* comm_mode_to_str(CommMode m) {
    switch (m) {
        case CommMode::P2P:   return "p2p";
        case CommMode::Host:  return "host";
        case CommMode::Delay: return "delay";
    }
    return "p2p";
}

inline const char* axis_to_str(ChunkAxis a) {
    switch (a) {
        case ChunkAxis::Auto: return "auto";
        case ChunkAxis::Row:  return "row";
        case ChunkAxis::Col:  return "col";
    }
    return "row";
}

// ============================================================================
// 1. CPU Reference & Verification API  (implemented in src/cpu_ref.cpp)
// ============================================================================

// Generates deterministic plaintext X, Y, additive secret shares, and a valid
// Beaver triple (A, B, C = A*B mod 2^64).
// Note: For large problems where O(M*K*N) dense triple generation on CPU would
// be slow, `fast_triple` uses a structured rank-r / exact low-cost triple that
// STILL satisfies C_0 + C_1 == A * B (mod 2^64) bit-exactly while preserving
// full 64-bit pseudo-randomness in all shares!
void generate_problem(HostProblem& prob, int M, int K, int N, uint64_t seed);

// Verifies Z_0 + Z_1 == X * Y (mod 2^64) bit-exactly.
VerifyResult verify_beaver_output(const HostProblem& prob,
                                  const std::vector<uint64_t>& Z0,
                                  const std::vector<uint64_t>& Z1,
                                  VerifyMode mode,
                                  uint64_t sample_seed = 1337);

// Verifies a single-party kernel output against exact CPU Beaver formula:
//   Z_p == C_p + D * B_p + A_p * E + (party_id == 0 ? D * E : 0)
VerifyResult verify_single_party_output(const HostProblem& prob,
                                        int party_id,
                                        const std::vector<uint64_t>& Zp,
                                        VerifyMode mode,
                                        uint64_t sample_seed = 1337);

// ============================================================================
// 2. Computation Kernel API  (OWNER: YOU — src/kernels_comp.cu)
// ============================================================================

// Elementwise contiguous masking: out[i] = lhs[i] - rhs[i] (mod 2^64)
void launch_mask_sub(const uint64_t* lhs,
                     const uint64_t* rhs,
                     uint64_t* out,
                     size_t n,
                     cudaStream_t stream);

// Elementwise contiguous reconstruction: out[i] = local[i] + peer[i] (mod 2^64)
void launch_reconstruct_add(const uint64_t* local,
                            const uint64_t* peer,
                            uint64_t* out,
                            size_t n,
                            cudaStream_t stream);

// 2D strided masking on sub-columns [col_start, col_end) of a [rows x ld] matrix:
//   out[r*ld + c] = lhs[r*ld + c] - rhs[r*ld + c]
// Enables column-chunking of E (K x N) when M << N without copying/transposing.
void launch_mask_sub_2d(const uint64_t* lhs,
                        const uint64_t* rhs,
                        uint64_t* out,
                        int rows,
                        int ld,
                        int col_start,
                        int col_end,
                        cudaStream_t stream);

// 2D strided reconstruction on sub-columns [col_start, col_end) of a [rows x ld] matrix:
//   out[r*ld + c] = local[r*ld + c] + peer[r*ld + c]
void launch_reconstruct_add_2d(const uint64_t* local,
                               const uint64_t* peer,
                               uint64_t* out,
                               int rows,
                               int ld,
                               int col_start,
                               int col_end,
                               cudaStream_t stream);

// V0 / V2 compute kernel: unfused naive Beaver MatMul chunk.
// Computes separate intermediate GEMMs into tmp1, tmp2 (, tmp3) and sums with C.
void launch_beaver_chunk_unfused(const BeaverChunkArgs& args,
                                 cudaStream_t stream);

// V1 / V3 compute kernel: Shared-Memory Tiled + Epilogue Fused Beaver MatMul chunk.
// Computes Z[r, c] = C[r, c] + (D*B + A*E + (p==0 ? D*E : 0))[r, c] in ONE kernel
// without materializing intermediate matrices in global memory (HBM).
void launch_beaver_chunk_fused(const BeaverChunkArgs& args,
                               cudaStream_t stream);

// ============================================================================
// 3. Communication & Pipeline API  (OWNER: Bic1210 — src/pipeline_comm.cu)
// ============================================================================

void beaver_init_system(SystemContext& sys,
                        int M,
                        int K,
                        int N,
                        bool force_single_gpu);

void beaver_destroy_system(SystemContext& sys);

void beaver_upload_inputs(SystemContext& sys, const HostProblem& prob);

void beaver_download_outputs(SystemContext& sys,
                             std::vector<uint64_t>& Z0,
                             std::vector<uint64_t>& Z1);

// Prepares open D and E on GPU 0 for `--kernel-only` single-GPU benchmarking/ncu.
void beaver_prepare_kernel_only_inputs(SystemContext& sys,
                                       const HostProblem& prob,
                                       int party_id);

// Runs one iteration of the full 2-party online phase (V0 / V1 / V2 / V3).
// Must finish with both GPUs synchronized before returning.
void beaver_run_online(SystemContext& sys,
                       const BenchConfig& cfg,
                       PhaseTimings* timings = nullptr);

// Runs one iteration of ONLY the local compute kernel on GPU 0 (for V0 vs V1 ncu).
void beaver_run_kernel_only(SystemContext& sys,
                            const BenchConfig& cfg,
                            double* elapsed_ms = nullptr);

} // namespace beaver
