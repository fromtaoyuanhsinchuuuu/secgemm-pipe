#include "beaver_api.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace beaver {

namespace {

constexpr int kElemBlock = 256;
constexpr int kGemmBlockX = 16;
constexpr int kGemmBlockY = 16;
constexpr int kSmemPad = 2; // +2 uint64_t (16 B) padding: keeps LDS.128 aligned & avoids bank conflicts

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0;
}

// ============================================================================
// 1. Elementwise Masking & Reconstruction Kernels (1D + 2D strided)
// ============================================================================

template <bool IS_ADD>
__global__ void elem_op_scalar_kernel(const uint64_t* __restrict__ a,
                                      const uint64_t* __restrict__ b,
                                      uint64_t* __restrict__ out,
                                      size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = IS_ADD ? (a[idx] + b[idx]) : (a[idx] - b[idx]);
    }
}

template <bool IS_ADD>
__global__ void elem_op_vec2_kernel(const uint64_t* __restrict__ a,
                                    const uint64_t* __restrict__ b,
                                    uint64_t* __restrict__ out,
                                    size_t n,
                                    size_t vec_n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        const ulonglong2 va = reinterpret_cast<const ulonglong2*>(a)[idx];
        const ulonglong2 vb = reinterpret_cast<const ulonglong2*>(b)[idx];
        ulonglong2 vc;
        vc.x = IS_ADD ? (va.x + vb.x) : (va.x - vb.x);
        vc.y = IS_ADD ? (va.y + vb.y) : (va.y - vb.y);
        reinterpret_cast<ulonglong2*>(out)[idx] = vc;
    } else if ((n & 1ULL) && idx == vec_n) {
        out[n - 1] = IS_ADD ? (a[n - 1] + b[n - 1]) : (a[n - 1] - b[n - 1]);
    }
}

template <bool IS_ADD>
__global__ void elem_op_2d_kernel(const uint64_t* __restrict__ a,
                                  const uint64_t* __restrict__ b,
                                  uint64_t* __restrict__ out,
                                  int rows,
                                  int ld,
                                  int col_start,
                                  int col_count) {
    const int c_off = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c_off < col_count) {
        const size_t idx = static_cast<size_t>(r) * ld + (col_start + c_off);
        out[idx] = IS_ADD ? (a[idx] + b[idx]) : (a[idx] - b[idx]);
    }
}

// ============================================================================
// 2. V0 Baseline Kernels (UNTOUCHED — naive GEMM + separate epilogue)
// ============================================================================

__global__ void naive_gemm_subblock_kernel(const uint64_t* __restrict__ L,
                                           const uint64_t* __restrict__ R,
                                           uint64_t* __restrict__ Out,
                                           int K,
                                           int N,
                                           int row_start,
                                           int row_count,
                                           int col_start,
                                           int col_count) {
    const int c_off = blockIdx.x * blockDim.x + threadIdx.x;
    const int r_off = blockIdx.y * blockDim.y + threadIdx.y;
    if (r_off >= row_count || c_off >= col_count) return;

    const int r = row_start + r_off;
    const int c = col_start + c_off;
    const uint64_t* l_row = L + static_cast<size_t>(r) * K;

    uint64_t acc = 0;
    for (int k = 0; k < K; ++k) {
        acc += l_row[k] * R[static_cast<size_t>(k) * N + c];
    }
    Out[static_cast<size_t>(r) * N + c] = acc;
}

__global__ void unfused_epilogue_kernel(const uint64_t* __restrict__ C,
                                        const uint64_t* __restrict__ tmp1,
                                        const uint64_t* __restrict__ tmp2,
                                        const uint64_t* __restrict__ tmp3,
                                        uint64_t* __restrict__ Z,
                                        int N,
                                        int row_start,
                                        int row_count,
                                        int col_start,
                                        int col_count,
                                        int party_id) {
    const int c_off = blockIdx.x * blockDim.x + threadIdx.x;
    const int r_off = blockIdx.y * blockDim.y + threadIdx.y;
    if (r_off >= row_count || c_off >= col_count) return;

    const int r = row_start + r_off;
    const int c = col_start + c_off;
    const size_t idx = static_cast<size_t>(r) * N + c;

    uint64_t val = C[idx] + tmp1[idx] + tmp2[idx];
    if (party_id == 0) val += tmp3[idx];
    Z[idx] = val;
}

// ============================================================================
// 3. Shared Device Helpers for V1 Tiled / Fused Kernels
// ============================================================================

template <bool ALIGNED_VEC2>
__device__ __forceinline__ ulonglong2 load_vec2_row(const uint64_t* __restrict__ ptr,
                                                    int r,
                                                    int row_end,
                                                    int k,
                                                    int K) {
    ulonglong2 v = {0ULL, 0ULL};
    if (r < row_end && k < K) {
        const size_t idx = static_cast<size_t>(r) * K + k;
        if constexpr (ALIGNED_VEC2) {
            v = *reinterpret_cast<const ulonglong2*>(&ptr[idx]);
        } else {
            v.x = ptr[idx];
            if (k + 1 < K) v.y = ptr[idx + 1];
        }
    }
    return v;
}

template <bool ALIGNED_VEC2>
__device__ __forceinline__ ulonglong2 load_vec2_col(const uint64_t* __restrict__ ptr,
                                                    int k,
                                                    int K,
                                                    int c,
                                                    int col_end,
                                                    int N) {
    ulonglong2 v = {0ULL, 0ULL};
    if (k < K && c < col_end) {
        const size_t idx = static_cast<size_t>(k) * N + c;
        if constexpr (ALIGNED_VEC2) {
            if (c + 1 < col_end) {
                v = *reinterpret_cast<const ulonglong2*>(&ptr[idx]);
            } else {
                v.x = ptr[idx];
            }
        } else {
            v.x = ptr[idx];
            if (c + 1 < col_end) v.y = ptr[idx + 1];
        }
    }
    return v;
}

// Compute one TM x TN outer-product pass: acc += L_smem[k][..] * R_smem[k][..]
template <int TM, int TN, int THREADS_X, int THREADS_Y, int SMEM_L_STRIDE, int SMEM_R_STRIDE>
__device__ __forceinline__ void mma_smem_slice(const uint64_t* __restrict__ L_row,
                                               const uint64_t* __restrict__ R_row,
                                               int tx,
                                               int ty,
                                               uint64_t acc[TM][TN]) {
    constexpr int VM = TM / 2;
    constexpr int VN = TN / 2;
    uint64_t l_reg[TM];

    #pragma unroll
    for (int vm = 0; vm < VM; ++vm) {
        const int r_off = ty * 2 + vm * (THREADS_Y * 2);
        const ulonglong2 lv = *reinterpret_cast<const ulonglong2*>(&L_row[r_off]);
        l_reg[vm * 2 + 0] = lv.x;
        l_reg[vm * 2 + 1] = lv.y;
    }

    #pragma unroll
    for (int vn = 0; vn < VN; ++vn) {
        const int c_off = tx * 2 + vn * (THREADS_X * 2);
        const ulonglong2 rv = *reinterpret_cast<const ulonglong2*>(&R_row[c_off]);
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            acc[i][vn * 2 + 0] += l_reg[i] * rv.x;
            acc[i][vn * 2 + 1] += l_reg[i] * rv.y;
        }
    }
    (void)SMEM_L_STRIDE;
    (void)SMEM_R_STRIDE;
}

// Write fused epilogue Z = C + acc (or raw Out = acc when C == nullptr)
template <bool ALIGNED_VEC2, bool ADD_C, int TM, int TN, int THREADS_X, int THREADS_Y>
__device__ __forceinline__ void store_epilogue(const uint64_t* __restrict__ C,
                                               uint64_t* __restrict__ Z,
                                               int N,
                                               int block_row_base,
                                               int block_col_base,
                                               int row_end,
                                               int col_end,
                                               int tx,
                                               int ty,
                                               const uint64_t acc[TM][TN]) {
    constexpr int VM = TM / 2;
    constexpr int VN = TN / 2;

    #pragma unroll
    for (int vm = 0; vm < VM; ++vm) {
        const int r_local = ty * 2 + vm * (THREADS_Y * 2);
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int r_global = block_row_base + r_local + ms;
            if (r_global >= row_end) continue;
            const size_t row_off = static_cast<size_t>(r_global) * N;

            #pragma unroll
            for (int vn = 0; vn < VN; ++vn) {
                const int c_global = block_col_base + tx * 2 + vn * (THREADS_X * 2);
                const uint64_t a0 = acc[vm * 2 + ms][vn * 2 + 0];
                const uint64_t a1 = acc[vm * 2 + ms][vn * 2 + 1];

                if constexpr (ALIGNED_VEC2) {
                    if (c_global + 1 < col_end) {
                        const size_t idx = row_off + c_global;
                        ulonglong2 zv = {a0, a1};
                        if constexpr (ADD_C) {
                            const ulonglong2 cv = *reinterpret_cast<const ulonglong2*>(&C[idx]);
                            zv.x += cv.x;
                            zv.y += cv.y;
                        }
                        *reinterpret_cast<ulonglong2*>(&Z[idx]) = zv;
                    } else if (c_global < col_end) {
                        const size_t idx = row_off + c_global;
                        Z[idx] = ADD_C ? (C[idx] + a0) : a0;
                    }
                } else {
                    if (c_global < col_end) {
                        const size_t idx = row_off + c_global;
                        Z[idx] = ADD_C ? (C[idx] + a0) : a0;
                    }
                    if (c_global + 1 < col_end) {
                        const size_t idx = row_off + c_global + 1;
                        Z[idx] = ADD_C ? (C[idx] + a1) : a1;
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. V1 Optimized Kernel (Default):
//    - Single-kernel Epilogue Fusion (zero tmp1..tmp3 HBM traffic)
//    - Algebraic Factoring for Party 0: D*B + A*E + D*E == D*(B + E) + A*E
//    - 2-Stage Double-Buffered SMEM (< 48 KB) + Unrolled Inner Loop
//    - 128-bit Vectorized Global Loads/Stores (ALIGNED_VEC2) + L2 CTA Swizzle
//    - H100 132-SM Occupancy & Grid-Saturation Aware Tile Dispatch
// ============================================================================

template <int PARTY_ID,
          bool ALIGNED_VEC2,
          int BM,
          int BN,
          int BK,
          int TM,
          int TN,
          int MIN_BLOCKS_PER_SM,
          int GROUP_M>
__global__ void __launch_bounds__((BM / TM) * (BN / TN), MIN_BLOCKS_PER_SM)
beaver_fused_opt_kernel(const uint64_t* __restrict__ D,
                        const uint64_t* __restrict__ B,
                        const uint64_t* __restrict__ A,
                        const uint64_t* __restrict__ E,
                        const uint64_t* __restrict__ C,
                        uint64_t* __restrict__ Z,
                        int K,
                        int N,
                        int row_start,
                        int row_end,
                        int col_start,
                        int col_end) {
    constexpr int THREADS_X = BN / TN;
    constexpr int THREADS_Y = BM / TM;
    constexpr int NUM_THREADS = THREADS_X * THREADS_Y;
    constexpr int kAStride = BM + kSmemPad;
    constexpr int kBStride = BN + kSmemPad;
    constexpr int kAKVec2 = BK / 2;
    constexpr int kBNVec2 = BN / 2;
    constexpr int kAIters = (BM * kAKVec2) / NUM_THREADS;
    constexpr int kBIters = (BK * kBNVec2) / NUM_THREADS;

    static_assert((BM * kAKVec2) % NUM_THREADS == 0 && (BK * kBNVec2) % NUM_THREADS == 0,
                  "Thread block must evenly cover vec2 tile loads");

    // 2-stage double-buffered shared memory (4 matrices x 2 stages < 48 KB)
    __shared__ alignas(16) uint64_t Ds[2][BK][kAStride];
    __shared__ alignas(16) uint64_t As[2][BK][kAStride];
    __shared__ alignas(16) uint64_t Bs[2][BK][kBStride];
    __shared__ alignas(16) uint64_t Es[2][BK][kBStride];
    static_assert(sizeof(Ds) + sizeof(As) + sizeof(Bs) + sizeof(Es) < 49152,
                  "2-stage static shared memory must stay < 48 KB");

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % THREADS_X;
    const int ty = tid / THREADS_X;

    // 2D CTA group swizzle: improves L2 cache hit rate across concurrent SMs
    int tile_col = static_cast<int>(blockIdx.x);
    int tile_row = static_cast<int>(blockIdx.y);
    if constexpr (GROUP_M > 1) {
        const int gx = static_cast<int>(gridDim.x);
        const int gy = static_cast<int>(gridDim.y);
        const int linear_id = tile_row * gx + tile_col;
        const int group_size = GROUP_M * gx;
        const int group_id = linear_id / group_size;
        const int first_row = group_id * GROUP_M;
        const int group_rows = (gy - first_row < GROUP_M) ? (gy - first_row) : GROUP_M;
        const int in_group = linear_id - group_id * group_size;
        tile_row = first_row + (in_group % group_rows);
        tile_col = in_group / group_rows;
    }

    const int block_row_base = row_start + tile_row * BM;
    const int block_col_base = col_start + tile_col * BN;

    uint64_t acc[TM][TN] = {};

    auto prefetch_tile = [&](int k0,
                             ulonglong2 d_buf[kAIters],
                             ulonglong2 a_buf[kAIters],
                             ulonglong2 b_buf[kBIters],
                             ulonglong2 e_buf[kBIters]) {
        #pragma unroll
        for (int i = 0; i < kAIters; ++i) {
            const int v = tid + i * NUM_THREADS;
            const int r = block_row_base + (v / kAKVec2);
            const int k = k0 + (v % kAKVec2) * 2;
            d_buf[i] = load_vec2_row<ALIGNED_VEC2>(D, r, row_end, k, K);
            a_buf[i] = load_vec2_row<ALIGNED_VEC2>(A, r, row_end, k, K);
        }
        #pragma unroll
        for (int i = 0; i < kBIters; ++i) {
            const int v = tid + i * NUM_THREADS;
            const int k = k0 + (v / kBNVec2);
            const int c = block_col_base + (v % kBNVec2) * 2;
            b_buf[i] = load_vec2_col<ALIGNED_VEC2>(B, k, K, c, col_end, N);
            e_buf[i] = load_vec2_col<ALIGNED_VEC2>(E, k, K, c, col_end, N);
        }
    };

    auto commit_tile = [&](int st,
                           const ulonglong2 d_buf[kAIters],
                           const ulonglong2 a_buf[kAIters],
                           const ulonglong2 b_buf[kBIters],
                           const ulonglong2 e_buf[kBIters]) {
        #pragma unroll
        for (int i = 0; i < kAIters; ++i) {
            const int v = tid + i * NUM_THREADS;
            const int r_loc = v / kAKVec2;
            const int k_loc = (v % kAKVec2) * 2;
            Ds[st][k_loc + 0][r_loc] = d_buf[i].x;
            Ds[st][k_loc + 1][r_loc] = d_buf[i].y;
            As[st][k_loc + 0][r_loc] = a_buf[i].x;
            As[st][k_loc + 1][r_loc] = a_buf[i].y;
        }
        #pragma unroll
        for (int i = 0; i < kBIters; ++i) {
            const int v = tid + i * NUM_THREADS;
            const int k_loc = v / kBNVec2;
            const int c_loc = (v % kBNVec2) * 2;
            ulonglong2 bs = b_buf[i];
            if constexpr (PARTY_ID == 0) {
                // Party 0 algebraic factoring: Bs = B + E -> D*(B+E) + A*E
                bs.x += e_buf[i].x;
                bs.y += e_buf[i].y;
            }
            *reinterpret_cast<ulonglong2*>(&Bs[st][k_loc][c_loc]) = bs;
            *reinterpret_cast<ulonglong2*>(&Es[st][k_loc][c_loc]) = e_buf[i];
        }
    };

    // Prologue: load first K-tile into stage 0
    if (K > 0) {
        ulonglong2 d0[kAIters], a0[kAIters], b0[kBIters], e0[kBIters];
        prefetch_tile(0, d0, a0, b0, e0);
        commit_tile(0, d0, a0, b0, e0);
    }
    __syncthreads();

    // Main double-buffered loop: overlap next-tile GMEM prefetch with current-tile MMA
    int stage = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_k0 = k0 + BK;
        const bool has_next = (next_k0 < K);
        ulonglong2 dn[kAIters], an[kAIters], bn[kBIters], en[kBIters];
        if (has_next) {
            prefetch_tile(next_k0, dn, an, bn, en);
        }

        // Unrolled K-loop with two lightweight passes (keeps register count <= 80 for 3 blocks/SM)
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            mma_smem_slice<TM, TN, THREADS_X, THREADS_Y, kAStride, kBStride>(
                Ds[stage][k], Bs[stage][k], tx, ty, acc);
            mma_smem_slice<TM, TN, THREADS_X, THREADS_Y, kAStride, kBStride>(
                As[stage][k], Es[stage][k], tx, ty, acc);
        }

        if (has_next) {
            stage ^= 1;
            commit_tile(stage, dn, an, bn, en);
            __syncthreads();
        }
    }

    store_epilogue<ALIGNED_VEC2, true, TM, TN, THREADS_X, THREADS_Y>(
        C, Z, N, block_row_base, block_col_base, row_end, col_end, tx, ty, acc);
}

// ============================================================================
// 5. Waterfall Ablation Kernels (controlled via BEAVER_FUSED_VARIANT env var)
//    - tiled_unfused : Tiled single-matrix GEMM (writes tmp1..tmp3 to HBM)
//    - fused_nofactor: Single-stage fused without D*(B+E) factoring
//    - fused_base    : Single-stage fused with D*(B+E) factoring
// ============================================================================

enum class FusedVariant { Opt = 0, FusedBase = 1, FusedNoFactor = 2, TiledUnfused = 3 };

inline FusedVariant get_fused_variant() {
    static const FusedVariant v = []() {
        const char* env = std::getenv("BEAVER_FUSED_VARIANT");
        if (!env || env[0] == '\0' || std::strcmp(env, "opt") == 0) return FusedVariant::Opt;
        if (std::strcmp(env, "fused_base") == 0) return FusedVariant::FusedBase;
        if (std::strcmp(env, "fused_nofactor") == 0) return FusedVariant::FusedNoFactor;
        if (std::strcmp(env, "tiled_unfused") == 0) return FusedVariant::TiledUnfused;
        return FusedVariant::Opt;
    }();
    return v;
}

template <int BM, int BN, int BK, int TM, int TN>
__global__ void beaver_tiled_single_gemm_kernel(const uint64_t* __restrict__ L,
                                                const uint64_t* __restrict__ R,
                                                uint64_t* __restrict__ Out,
                                                int K,
                                                int N,
                                                int row_start,
                                                int row_end,
                                                int col_start,
                                                int col_end) {
    constexpr int THREADS_X = BN / TN;
    constexpr int THREADS_Y = BM / TM;
    constexpr int NUM_THREADS = THREADS_X * THREADS_Y;
    constexpr int kLStride = NUM_THREADS / BK;
    constexpr int kRStride = NUM_THREADS / BN;

    __shared__ alignas(16) uint64_t Ls[BK][BM + kSmemPad];
    __shared__ alignas(16) uint64_t Rs[BK][BN + kSmemPad];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % THREADS_X;
    const int ty = tid / THREADS_X;
    const int br = row_start + static_cast<int>(blockIdx.y) * BM;
    const int bc = col_start + static_cast<int>(blockIdx.x) * BN;

    uint64_t acc[TM][TN] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int lk = tid % BK;
        for (int r = tid / BK; r < BM; r += kLStride) {
            const int rg = br + r, kg = k0 + lk;
            Ls[lk][r] = (rg < row_end && kg < K) ? L[static_cast<size_t>(rg) * K + kg] : 0ULL;
        }
        const int rc = tid % BN;
        for (int k = tid / BN; k < BK; k += kRStride) {
            const int kg = k0 + k, cg = bc + rc;
            Rs[k][rc] = (kg < K && cg < col_end) ? R[static_cast<size_t>(kg) * N + cg] : 0ULL;
        }
        __syncthreads();
        #pragma unroll 1
        for (int k = 0; k < BK; ++k) {
            mma_smem_slice<TM, TN, THREADS_X, THREADS_Y, BM + kSmemPad, BN + kSmemPad>(
                Ls[k], Rs[k], tx, ty, acc);
        }
        __syncthreads();
    }
    store_epilogue<false, false, TM, TN, THREADS_X, THREADS_Y>(
        nullptr, Out, N, br, bc, row_end, col_end, tx, ty, acc);
}

template <int PARTY_ID, bool FACTOR, int BM, int BN, int BK, int TM, int TN>
__global__ void beaver_fused_single_stage_kernel(const uint64_t* __restrict__ D,
                                                 const uint64_t* __restrict__ B,
                                                 const uint64_t* __restrict__ A,
                                                 const uint64_t* __restrict__ E,
                                                 const uint64_t* __restrict__ C,
                                                 uint64_t* __restrict__ Z,
                                                 int K,
                                                 int N,
                                                 int row_start,
                                                 int row_end,
                                                 int col_start,
                                                 int col_end) {
    constexpr int THREADS_X = BN / TN;
    constexpr int THREADS_Y = BM / TM;
    constexpr int NUM_THREADS = THREADS_X * THREADS_Y;
    constexpr int kAStride = NUM_THREADS / BK;
    constexpr int kBStride = NUM_THREADS / BN;

    __shared__ alignas(16) uint64_t Ds[BK][BM + kSmemPad];
    __shared__ alignas(16) uint64_t As[BK][BM + kSmemPad];
    __shared__ alignas(16) uint64_t Bs[BK][BN + kSmemPad];
    __shared__ alignas(16) uint64_t Es[BK][BN + kSmemPad];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % THREADS_X;
    const int ty = tid / THREADS_X;
    const int br = row_start + static_cast<int>(blockIdx.y) * BM;
    const int bc = col_start + static_cast<int>(blockIdx.x) * BN;

    uint64_t acc[TM][TN] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int ak = tid % BK;
        for (int r = tid / BK; r < BM; r += kAStride) {
            const int rg = br + r, kg = k0 + ak;
            if (rg < row_end && kg < K) {
                const size_t idx = static_cast<size_t>(rg) * K + kg;
                Ds[ak][r] = D[idx];
                As[ak][r] = A[idx];
            } else {
                Ds[ak][r] = 0ULL;
                As[ak][r] = 0ULL;
            }
        }
        const int bc_loc = tid % BN;
        for (int k = tid / BN; k < BK; k += kBStride) {
            const int kg = k0 + k, cg = bc + bc_loc;
            if (kg < K && cg < col_end) {
                const size_t idx = static_cast<size_t>(kg) * N + cg;
                const uint64_t bv = B[idx];
                const uint64_t ev = E[idx];
                Bs[k][bc_loc] = (PARTY_ID == 0 && FACTOR) ? (bv + ev) : bv;
                Es[k][bc_loc] = ev;
            } else {
                Bs[k][bc_loc] = 0ULL;
                Es[k][bc_loc] = 0ULL;
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int k = 0; k < BK; ++k) {
            mma_smem_slice<TM, TN, THREADS_X, THREADS_Y, BM + kSmemPad, BN + kSmemPad>(
                Ds[k], Bs[k], tx, ty, acc);
            mma_smem_slice<TM, TN, THREADS_X, THREADS_Y, BM + kSmemPad, BN + kSmemPad>(
                As[k], Es[k], tx, ty, acc);
            if constexpr (PARTY_ID == 0 && !FACTOR) {
                mma_smem_slice<TM, TN, THREADS_X, THREADS_Y, BM + kSmemPad, BN + kSmemPad>(
                    Ds[k], Es[k], tx, ty, acc);
            }
        }
        __syncthreads();
    }
    store_epilogue<false, true, TM, TN, THREADS_X, THREADS_Y>(
        C, Z, N, br, bc, row_end, col_end, tx, ty, acc);
}

// ============================================================================
// 6. Shape-Aware Launch Dispatchers
// ============================================================================

template <int PARTY_ID, bool VEC2, int BM, int BN, int BK, int TM, int TN, int MIN_BLK, int GRP_M>
void launch_opt_tile(const BeaverChunkArgs& args, int rows, int cols, cudaStream_t stream) {
    dim3 block((BM / TM) * (BN / TN));
    dim3 grid((cols + BN - 1) / BN, (rows + BM - 1) / BM);
    beaver_fused_opt_kernel<PARTY_ID, VEC2, BM, BN, BK, TM, TN, MIN_BLK, GRP_M>
        <<<grid, block, 0, stream>>>(
            args.D, args.B, args.A, args.E, args.C, args.Z,
            args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
    CUDA_CHECK(cudaGetLastError());
}

template <int PARTY_ID, bool VEC2>
void dispatch_opt(const BeaverChunkArgs& args, int rows, int cols, cudaStream_t stream) {
    // Grid-saturation dispatch: ensure H100 (132 SMs) gets >= 256 CTAs on skinny shapes
    // while large shapes get 64x64 tiles at 3 blocks/SM (37.5% occupancy, 0 spills).
    const int blocks_64x64 = ((rows + 63) / 64) * ((cols + 63) / 64);
    if (rows <= 32) {
        if (cols >= 1024) {
            // 16x32 tile -> 256 CTAs on 32x4096 (fills all 132 H100 SMs with 2 CTAs/SM!)
            launch_opt_tile<PARTY_ID, VEC2, 16, 32, 8, 2, 4, 4, 1>(args, rows, cols, stream);
        } else {
            launch_opt_tile<PARTY_ID, VEC2, 32, 32, 8, 4, 4, 4, 1>(args, rows, cols, stream);
        }
    } else if (cols <= 32) {
        launch_opt_tile<PARTY_ID, VEC2, 64, 32, 8, 4, 4, 3, 1>(args, rows, cols, stream);
    } else if (blocks_64x64 < 256) {
        // Medium skinny shapes like 128x4096 (128 CTAs at 64x64 -> 256 CTAs at 32x64!)
        launch_opt_tile<PARTY_ID, VEC2, 32, 64, 8, 4, 4, 3, 1>(args, rows, cols, stream);
    } else {
        // Large compute-bound shapes (2048^3, 4096^3, 512x4096^2, 128x4096x11008)
        launch_opt_tile<PARTY_ID, VEC2, 64, 64, 8, 4, 4, 2, 8>(args, rows, cols, stream);
    }
}

template <int PARTY_ID, bool FACTOR>
void dispatch_single_stage(const BeaverChunkArgs& args, int rows, int cols, cudaStream_t stream) {
    auto launch = [&](auto bm, auto bn, auto tm, auto tn) {
        constexpr int BM = decltype(bm)::value, BN = decltype(bn)::value;
        constexpr int TM = decltype(tm)::value, TN = decltype(tn)::value;
        dim3 block((BM / TM) * (BN / TN));
        dim3 grid((cols + BN - 1) / BN, (rows + BM - 1) / BM);
        beaver_fused_single_stage_kernel<PARTY_ID, FACTOR, BM, BN, 16, TM, TN>
            <<<grid, block, 0, stream>>>(
                args.D, args.B, args.A, args.E, args.C, args.Z,
                args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
        CUDA_CHECK(cudaGetLastError());
    };
    if (rows <= 32) {
        launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 32>{},
               std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{});
    } else if (cols <= 32) {
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{},
               std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
    } else {
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{},
               std::integral_constant<int, 4>{}, std::integral_constant<int, 4>{});
    }
}

void dispatch_tiled_unfused(const BeaverChunkArgs& args, int rows, int cols, cudaStream_t stream) {
    auto run_gemm = [&](const uint64_t* L, const uint64_t* R, uint64_t* Out) {
        if (rows <= 32) {
            dim3 block(128), grid((cols + 31) / 32, (rows + 31) / 32);
            beaver_tiled_single_gemm_kernel<32, 32, 16, 2, 4><<<grid, block, 0, stream>>>(
                L, R, Out, args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
        } else if (cols <= 32) {
            dim3 block(128), grid((cols + 31) / 32, (rows + 63) / 64);
            beaver_tiled_single_gemm_kernel<64, 32, 16, 4, 4><<<grid, block, 0, stream>>>(
                L, R, Out, args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
        } else {
            dim3 block(256), grid((cols + 63) / 64, (rows + 63) / 64);
            beaver_tiled_single_gemm_kernel<64, 64, 16, 4, 4><<<grid, block, 0, stream>>>(
                L, R, Out, args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    run_gemm(args.D, args.B, args.tmp1);
    run_gemm(args.A, args.E, args.tmp2);
    if (args.party_id == 0) run_gemm(args.D, args.E, args.tmp3);

    dim3 epi_block(kGemmBlockX, kGemmBlockY);
    dim3 epi_grid((cols + epi_block.x - 1) / epi_block.x,
                  (rows + epi_block.y - 1) / epi_block.y);
    unfused_epilogue_kernel<<<epi_grid, epi_block, 0, stream>>>(
        args.C, args.tmp1, args.tmp2, args.tmp3, args.Z,
        args.N, args.row_start, rows, args.col_start, cols, args.party_id);
    CUDA_CHECK(cudaGetLastError());
}

template <int PARTY_ID>
void launch_fused_impl(FusedVariant variant, const BeaverChunkArgs& args,
                       int rows, int cols, cudaStream_t stream) {
    if (variant == FusedVariant::Opt) {
        const bool vec2 = is_aligned_16(args.D) && is_aligned_16(args.B) &&
                          is_aligned_16(args.A) && is_aligned_16(args.E) &&
                          is_aligned_16(args.C) && is_aligned_16(args.Z) &&
                          ((args.K & 1) == 0) && ((args.N & 1) == 0) &&
                          ((args.col_start & 1) == 0);
        if (vec2) dispatch_opt<PARTY_ID, true>(args, rows, cols, stream);
        else      dispatch_opt<PARTY_ID, false>(args, rows, cols, stream);
    } else if (variant == FusedVariant::FusedBase) {
        dispatch_single_stage<PARTY_ID, true>(args, rows, cols, stream);
    } else if (variant == FusedVariant::FusedNoFactor) {
        dispatch_single_stage<PARTY_ID, false>(args, rows, cols, stream);
    } else {
        dispatch_tiled_unfused(args, rows, cols, stream);
    }
}

} // namespace

// ============================================================================
// Public Track A API (declared in include/beaver_api.h)
// ============================================================================

void launch_mask_sub(const uint64_t* lhs, const uint64_t* rhs, uint64_t* out,
                     size_t n, cudaStream_t stream) {
    if (n == 0) return;
    if (n >= 2 && is_aligned_16(lhs) && is_aligned_16(rhs) && is_aligned_16(out)) {
        const size_t vec_n = n >> 1;
        const size_t blocks = (vec_n + (n & 1ULL) + kElemBlock - 1) / kElemBlock;
        elem_op_vec2_kernel<false><<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
            lhs, rhs, out, n, vec_n);
    } else {
        const size_t blocks = (n + kElemBlock - 1) / kElemBlock;
        elem_op_scalar_kernel<false><<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
            lhs, rhs, out, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_reconstruct_add(const uint64_t* local, const uint64_t* peer, uint64_t* out,
                            size_t n, cudaStream_t stream) {
    if (n == 0) return;
    if (n >= 2 && is_aligned_16(local) && is_aligned_16(peer) && is_aligned_16(out)) {
        const size_t vec_n = n >> 1;
        const size_t blocks = (vec_n + (n & 1ULL) + kElemBlock - 1) / kElemBlock;
        elem_op_vec2_kernel<true><<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
            local, peer, out, n, vec_n);
    } else {
        const size_t blocks = (n + kElemBlock - 1) / kElemBlock;
        elem_op_scalar_kernel<true><<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
            local, peer, out, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_mask_sub_2d(const uint64_t* lhs, const uint64_t* rhs, uint64_t* out,
                        int rows, int ld, int col_start, int col_end, cudaStream_t stream) {
    const int cols = col_end - col_start;
    if (rows <= 0 || cols <= 0) return;
    dim3 block(16, 16), grid((cols + 15) / 16, (rows + 15) / 16);
    elem_op_2d_kernel<false><<<grid, block, 0, stream>>>(lhs, rhs, out, rows, ld, col_start, cols);
    CUDA_CHECK(cudaGetLastError());
}

void launch_reconstruct_add_2d(const uint64_t* local, const uint64_t* peer, uint64_t* out,
                               int rows, int ld, int col_start, int col_end, cudaStream_t stream) {
    const int cols = col_end - col_start;
    if (rows <= 0 || cols <= 0) return;
    dim3 block(16, 16), grid((cols + 15) / 16, (rows + 15) / 16);
    elem_op_2d_kernel<true><<<grid, block, 0, stream>>>(local, peer, out, rows, ld, col_start, cols);
    CUDA_CHECK(cudaGetLastError());
}

void launch_beaver_chunk_unfused(const BeaverChunkArgs& args, cudaStream_t stream) {
    const int rows = args.row_end - args.row_start;
    const int cols = args.col_end - args.col_start;
    if (rows <= 0 || cols <= 0) return;

    dim3 block(kGemmBlockX, kGemmBlockY);
    dim3 grid((cols + block.x - 1) / block.x, (rows + block.y - 1) / block.y);

    naive_gemm_subblock_kernel<<<grid, block, 0, stream>>>(
        args.D, args.B, args.tmp1, args.K, args.N, args.row_start, rows, args.col_start, cols);
    CUDA_CHECK(cudaGetLastError());

    naive_gemm_subblock_kernel<<<grid, block, 0, stream>>>(
        args.A, args.E, args.tmp2, args.K, args.N, args.row_start, rows, args.col_start, cols);
    CUDA_CHECK(cudaGetLastError());

    if (args.party_id == 0) {
        naive_gemm_subblock_kernel<<<grid, block, 0, stream>>>(
            args.D, args.E, args.tmp3, args.K, args.N, args.row_start, rows, args.col_start, cols);
        CUDA_CHECK(cudaGetLastError());
    }

    unfused_epilogue_kernel<<<grid, block, 0, stream>>>(
        args.C, args.tmp1, args.tmp2, args.tmp3, args.Z,
        args.N, args.row_start, rows, args.col_start, cols, args.party_id);
    CUDA_CHECK(cudaGetLastError());
}

void launch_beaver_chunk_fused(const BeaverChunkArgs& args, cudaStream_t stream) {
    const int rows = args.row_end - args.row_start;
    const int cols = args.col_end - args.col_start;
    if (rows <= 0 || cols <= 0) return;

    const FusedVariant variant = get_fused_variant();
    if (args.party_id == 0) {
        launch_fused_impl<0>(variant, args, rows, cols, stream);
    } else {
        launch_fused_impl<1>(variant, args, rows, cols, stream);
    }
}

} // namespace beaver
