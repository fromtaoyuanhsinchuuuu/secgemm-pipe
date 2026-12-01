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
constexpr int kSmemPad = 2;

__global__ void mask_sub_kernel(const uint64_t* __restrict__ lhs,
                                const uint64_t* __restrict__ rhs,
                                uint64_t* __restrict__ out,
                                size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = lhs[idx] - rhs[idx];
    }
}

__global__ void mask_sub_vec2_kernel(const uint64_t* __restrict__ lhs,
                                     const uint64_t* __restrict__ rhs,
                                     uint64_t* __restrict__ out,
                                     size_t n,
                                     size_t vec_n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        const ulonglong2 a = reinterpret_cast<const ulonglong2*>(lhs)[idx];
        const ulonglong2 b = reinterpret_cast<const ulonglong2*>(rhs)[idx];
        ulonglong2 c;
        c.x = a.x - b.x;
        c.y = a.y - b.y;
        reinterpret_cast<ulonglong2*>(out)[idx] = c;
    } else if ((n & 1ULL) && idx == vec_n) {
        out[n - 1] = lhs[n - 1] - rhs[n - 1];
    }
}

__global__ void reconstruct_add_kernel(const uint64_t* __restrict__ local,
                                       const uint64_t* __restrict__ peer,
                                       uint64_t* __restrict__ out,
                                       size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = local[idx] + peer[idx];
    }
}

__global__ void reconstruct_add_vec2_kernel(const uint64_t* __restrict__ local,
                                            const uint64_t* __restrict__ peer,
                                            uint64_t* __restrict__ out,
                                            size_t n,
                                            size_t vec_n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        const ulonglong2 a = reinterpret_cast<const ulonglong2*>(local)[idx];
        const ulonglong2 b = reinterpret_cast<const ulonglong2*>(peer)[idx];
        ulonglong2 c;
        c.x = a.x + b.x;
        c.y = a.y + b.y;
        reinterpret_cast<ulonglong2*>(out)[idx] = c;
    } else if ((n & 1ULL) && idx == vec_n) {
        out[n - 1] = local[n - 1] + peer[n - 1];
    }
}

__global__ void mask_sub_2d_kernel(const uint64_t* __restrict__ lhs,
                                   const uint64_t* __restrict__ rhs,
                                   uint64_t* __restrict__ out,
                                   int rows,
                                   int ld,
                                   int col_start,
                                   int col_count) {
    const int c_off = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c_off < col_count) {
        const size_t idx = static_cast<size_t>(r) * ld + (col_start + c_off);
        out[idx] = lhs[idx] - rhs[idx];
    }
}

__global__ void reconstruct_add_2d_kernel(const uint64_t* __restrict__ local,
                                          const uint64_t* __restrict__ peer,
                                          uint64_t* __restrict__ out,
                                          int rows,
                                          int ld,
                                          int col_start,
                                          int col_count) {
    const int c_off = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c_off < col_count) {
        const size_t idx = static_cast<size_t>(r) * ld + (col_start + c_off);
        out[idx] = local[idx] + peer[idx];
    }
}

// V0 naive unfused GEMM on rectangular sub-block [row_start, row_end) x [col_start, col_end)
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
    if (r_off >= row_count || c_off >= col_count) {
        return;
    }

    const int r = row_start + r_off;
    const int c = col_start + c_off;
    const uint64_t* l_row = L + static_cast<size_t>(r) * K;

    uint64_t acc = 0;
    for (int k = 0; k < K; ++k) {
        acc += l_row[k] * R[static_cast<size_t>(k) * N + c];
    }
    Out[static_cast<size_t>(r) * N + c] = acc;
}

// V0 unfused epilogue: Z = C + tmp1 + tmp2 + (party_id == 0 ? tmp3 : 0)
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
    if (r_off >= row_count || c_off >= col_count) {
        return;
    }

    const int r = row_start + r_off;
    const int c = col_start + c_off;
    const size_t idx = static_cast<size_t>(r) * N + c;

    uint64_t val = C[idx] + tmp1[idx] + tmp2[idx];
    if (party_id == 0) {
        val += tmp3[idx];
    }
    Z[idx] = val;
}

enum class FusedVariant {
    Opt = 0,
    FusedBase = 1,
    FusedNoFactor = 2,
    TiledUnfused = 3
};

inline FusedVariant get_fused_variant() {
    static const FusedVariant variant = []() {
        const char* env = std::getenv("BEAVER_FUSED_VARIANT");
        if (!env || env[0] == '\0' || std::strcmp(env, "opt") == 0) {
            return FusedVariant::Opt;
        }
        if (std::strcmp(env, "fused_base") == 0) {
            return FusedVariant::FusedBase;
        }
        if (std::strcmp(env, "fused_nofactor") == 0) {
            return FusedVariant::FusedNoFactor;
        }
        if (std::strcmp(env, "tiled_unfused") == 0) {
            return FusedVariant::TiledUnfused;
        }
        std::fprintf(stderr,
                     "Warning: unknown BEAVER_FUSED_VARIANT='%s', using 'opt'\n",
                     env);
        return FusedVariant::Opt;
    }();
    return variant;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define BEAVER_BASE_LAUNCH_BOUNDS(threads) __launch_bounds__((threads), 3)
#define BEAVER_TILED_LAUNCH_BOUNDS(threads) __launch_bounds__((threads), 3)
#else
#define BEAVER_BASE_LAUNCH_BOUNDS(threads) __launch_bounds__((threads))
#define BEAVER_TILED_LAUNCH_BOUNDS(threads) __launch_bounds__((threads), 3)
#endif

// Single-matrix shared-memory tiled GEMM kernel for waterfall ablation ("tiled_unfused").
// Computes Out[r, c] = sum_k L[r, k] * R[k, c] over [row_start, row_end) x [col_start, col_end).
template <int BM, int BN, int BK, int TM, int TN>
__global__ void BEAVER_TILED_LAUNCH_BOUNDS((BM / TM) * (BN / TN))
beaver_tiled_gemm_subblock_kernel(const uint64_t* __restrict__ L,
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
    constexpr int VM = TM / 2;
    constexpr int VN = TN / 2;
    constexpr int kLoadLStride = NUM_THREADS / BK;
    constexpr int kLoadLRows = BM / kLoadLStride;
    constexpr int kLoadRStride = NUM_THREADS / BN;
    constexpr int kLoadRRows = BK / kLoadRStride;

    __shared__ alignas(16) uint64_t Ls[BK][BM + kSmemPad];
    __shared__ alignas(16) uint64_t Rs[BK][BN + kSmemPad];

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % THREADS_X;
    const int ty = tid / THREADS_X;

    const int block_row_base = row_start + static_cast<int>(blockIdx.y) * BM;
    const int block_col_base = col_start + static_cast<int>(blockIdx.x) * BN;

    const int load_l_k = tid % BK;
    const int load_l_r0 = tid / BK;
    const int load_r_c = tid % BN;
    const int load_r_k0 = tid / BN;
    const int r_c_global = block_col_base + load_r_c;

    uint64_t acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0ULL;
        }
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int l_k_global = k0 + load_l_k;
        const bool l_k_valid = (l_k_global < K);
        #pragma unroll
        for (int i = 0; i < kLoadLRows; ++i) {
            const int r_local = load_l_r0 + i * kLoadLStride;
            const int r_global = block_row_base + r_local;
            if (r_global < row_end && l_k_valid) {
                Ls[load_l_k][r_local] = L[static_cast<size_t>(r_global) * K + l_k_global];
            } else {
                Ls[load_l_k][r_local] = 0ULL;
            }
        }

        #pragma unroll
        for (int i = 0; i < kLoadRRows; ++i) {
            const int k_local = load_r_k0 + i * kLoadRStride;
            const int k_global = k0 + k_local;
            if (k_global < K && r_c_global < col_end) {
                Rs[k_local][load_r_c] = R[static_cast<size_t>(k_global) * N + r_c_global];
            } else {
                Rs[k_local][load_r_c] = 0ULL;
            }
        }

        __syncthreads();

        #pragma unroll 1
        for (int k = 0; k < BK; ++k) {
            uint64_t l_reg[TM];
            #pragma unroll
            for (int vm = 0; vm < VM; ++vm) {
                const int r_off = ty * 2 + vm * (THREADS_Y * 2);
                const ulonglong2 lv = *reinterpret_cast<const ulonglong2*>(&Ls[k][r_off]);
                l_reg[vm * 2 + 0] = lv.x;
                l_reg[vm * 2 + 1] = lv.y;
            }

            #pragma unroll
            for (int vn = 0; vn < VN; ++vn) {
                const int c_off = tx * 2 + vn * (THREADS_X * 2);
                const ulonglong2 rv = *reinterpret_cast<const ulonglong2*>(&Rs[k][c_off]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    acc[i][vn * 2 + 0] += l_reg[i] * rv.x;
                    acc[i][vn * 2 + 1] += l_reg[i] * rv.y;
                }
            }
        }

        __syncthreads();
    }

    #pragma unroll
    for (int vm = 0; vm < VM; ++vm) {
        const int r_local = ty * 2 + vm * (THREADS_Y * 2);
        #pragma unroll
        for (int m_sub = 0; m_sub < 2; ++m_sub) {
            const int r_global = block_row_base + r_local + m_sub;
            if (r_global < row_end) {
                const size_t row_offset = static_cast<size_t>(r_global) * N;
                #pragma unroll
                for (int vn = 0; vn < VN; ++vn) {
                    const int c_local = tx * 2 + vn * (THREADS_X * 2);
                    #pragma unroll
                    for (int n_sub = 0; n_sub < 2; ++n_sub) {
                        const int c_global = block_col_base + c_local + n_sub;
                        if (c_global < col_end) {
                            Out[row_offset + c_global] = acc[vm * 2 + m_sub][vn * 2 + n_sub];
                        }
                    }
                }
            }
        }
    }
}

// Single-stage Shared-Memory Tiled + 2D Register-Blocked Beaver MatMul kernel
// used for waterfall ablations ("fused_base" with FACTOR=true, "fused_nofactor" with FACTOR=false).
template <int PARTY_ID, bool FACTOR, int BM, int BN, int BK, int TM, int TN>
__global__ void BEAVER_BASE_LAUNCH_BOUNDS((BM / TM) * (BN / TN))
beaver_fused_gemm_kernel(const uint64_t* __restrict__ D,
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
    constexpr int VM = TM / 2;
    constexpr int VN = TN / 2;
    constexpr int kLoadAStride = NUM_THREADS / BK;
    constexpr int kLoadARows = BM / kLoadAStride;
    constexpr int kLoadBStride = NUM_THREADS / BN;
    constexpr int kLoadBRows = BK / kLoadBStride;

    static_assert(BM % TM == 0 && BN % TN == 0, "Tile dims must divide block dims");
    static_assert(TM % 2 == 0 && TN % 2 == 0, "TM and TN must be even for LDS.128");
    static_assert(BM % 2 == 0 && BN % 2 == 0, "BM and BN must be even for smem 16B alignment");
    static_assert(NUM_THREADS >= BK && NUM_THREADS % BK == 0 && BM % kLoadAStride == 0,
                  "Thread block must evenly cover BM x BK load");
    static_assert(NUM_THREADS >= BN && NUM_THREADS % BN == 0 && BK % kLoadBStride == 0,
                  "Thread block must evenly cover BK x BN load");

    __shared__ alignas(16) uint64_t Ds[BK][BM + kSmemPad];
    __shared__ alignas(16) uint64_t As[BK][BM + kSmemPad];
    __shared__ alignas(16) uint64_t Bs[BK][BN + kSmemPad];
    __shared__ alignas(16) uint64_t Es[BK][BN + kSmemPad];
    static_assert(sizeof(Ds) + sizeof(As) + sizeof(Bs) + sizeof(Es) < 49152,
                  "Static shared memory must stay < 48 KB");

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % THREADS_X;
    const int ty = tid / THREADS_X;

    const int block_row_base = row_start + static_cast<int>(blockIdx.y) * BM;
    const int block_col_base = col_start + static_cast<int>(blockIdx.x) * BN;

    const int load_a_k = tid % BK;
    const int load_a_r0 = tid / BK;

    const int load_b_c = tid % BN;
    const int load_b_k0 = tid / BN;
    const int b_c_global = block_col_base + load_b_c;

    uint64_t acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0ULL;
        }
    }

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int a_k_global = k0 + load_a_k;
        const bool a_k_valid = (a_k_global < K);
        #pragma unroll
        for (int i = 0; i < kLoadARows; ++i) {
            const int r_local = load_a_r0 + i * kLoadAStride;
            const int r_global = block_row_base + r_local;
            if (r_global < row_end && a_k_valid) {
                const size_t idx = static_cast<size_t>(r_global) * K + a_k_global;
                Ds[load_a_k][r_local] = D[idx];
                As[load_a_k][r_local] = A[idx];
            } else {
                Ds[load_a_k][r_local] = 0ULL;
                As[load_a_k][r_local] = 0ULL;
            }
        }

        #pragma unroll
        for (int i = 0; i < kLoadBRows; ++i) {
            const int k_local = load_b_k0 + i * kLoadBStride;
            const int k_global = k0 + k_local;
            if (k_global < K && b_c_global < col_end) {
                const size_t idx = static_cast<size_t>(k_global) * N + b_c_global;
                const uint64_t b_val = B[idx];
                const uint64_t e_val = E[idx];
                if constexpr (PARTY_ID == 0 && FACTOR) {
                    Bs[k_local][load_b_c] = b_val + e_val;
                } else {
                    Bs[k_local][load_b_c] = b_val;
                }
                Es[k_local][load_b_c] = e_val;
            } else {
                Bs[k_local][load_b_c] = 0ULL;
                Es[k_local][load_b_c] = 0ULL;
            }
        }

        __syncthreads();

        #pragma unroll 1
        for (int k = 0; k < BK; ++k) {
            uint64_t d_reg[TM];
            #pragma unroll
            for (int vm = 0; vm < VM; ++vm) {
                const int r_off = ty * 2 + vm * (THREADS_Y * 2);
                const ulonglong2 dv = *reinterpret_cast<const ulonglong2*>(&Ds[k][r_off]);
                d_reg[vm * 2 + 0] = dv.x;
                d_reg[vm * 2 + 1] = dv.y;
            }

            #pragma unroll
            for (int vn = 0; vn < VN; ++vn) {
                const int c_off = tx * 2 + vn * (THREADS_X * 2);
                const ulonglong2 bv = *reinterpret_cast<const ulonglong2*>(&Bs[k][c_off]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    acc[i][vn * 2 + 0] += d_reg[i] * bv.x;
                    acc[i][vn * 2 + 1] += d_reg[i] * bv.y;
                }
            }
        }

        #pragma unroll 1
        for (int k = 0; k < BK; ++k) {
            uint64_t a_reg[TM];
            #pragma unroll
            for (int vm = 0; vm < VM; ++vm) {
                const int r_off = ty * 2 + vm * (THREADS_Y * 2);
                const ulonglong2 av = *reinterpret_cast<const ulonglong2*>(&As[k][r_off]);
                a_reg[vm * 2 + 0] = av.x;
                a_reg[vm * 2 + 1] = av.y;
            }

            #pragma unroll
            for (int vn = 0; vn < VN; ++vn) {
                const int c_off = tx * 2 + vn * (THREADS_X * 2);
                const ulonglong2 ev = *reinterpret_cast<const ulonglong2*>(&Es[k][c_off]);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    acc[i][vn * 2 + 0] += a_reg[i] * ev.x;
                    acc[i][vn * 2 + 1] += a_reg[i] * ev.y;
                }
            }
        }

        if constexpr (PARTY_ID == 0 && !FACTOR) {
            #pragma unroll 1
            for (int k = 0; k < BK; ++k) {
                uint64_t d_reg[TM];
                #pragma unroll
                for (int vm = 0; vm < VM; ++vm) {
                    const int r_off = ty * 2 + vm * (THREADS_Y * 2);
                    const ulonglong2 dv = *reinterpret_cast<const ulonglong2*>(&Ds[k][r_off]);
                    d_reg[vm * 2 + 0] = dv.x;
                    d_reg[vm * 2 + 1] = dv.y;
                }

                #pragma unroll
                for (int vn = 0; vn < VN; ++vn) {
                    const int c_off = tx * 2 + vn * (THREADS_X * 2);
                    const ulonglong2 ev = *reinterpret_cast<const ulonglong2*>(&Es[k][c_off]);
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        acc[i][vn * 2 + 0] += d_reg[i] * ev.x;
                        acc[i][vn * 2 + 1] += d_reg[i] * ev.y;
                    }
                }
            }
        }

        __syncthreads();
    }

    // Epilogue fusion: Z = C + acc (strictly predicated per element)
    #pragma unroll
    for (int vm = 0; vm < VM; ++vm) {
        const int r_local = ty * 2 + vm * (THREADS_Y * 2);
        #pragma unroll
        for (int m_sub = 0; m_sub < 2; ++m_sub) {
            const int r_global = block_row_base + r_local + m_sub;
            if (r_global < row_end) {
                const size_t row_offset = static_cast<size_t>(r_global) * N;
                #pragma unroll
                for (int vn = 0; vn < VN; ++vn) {
                    const int c_local = tx * 2 + vn * (THREADS_X * 2);
                    #pragma unroll
                    for (int n_sub = 0; n_sub < 2; ++n_sub) {
                        const int c_global = block_col_base + c_local + n_sub;
                        if (c_global < col_end) {
                            const size_t idx = row_offset + c_global;
                            Z[idx] = C[idx] + acc[vm * 2 + m_sub][vn * 2 + n_sub];
                        }
                    }
                }
            }
        }
    }
}

template <int PARTY_ID, bool FACTOR, int BM, int BN, int BK, int TM, int TN>
void dispatch_base_tile(const BeaverChunkArgs& args,
                        int row_count,
                        int col_count,
                        cudaStream_t stream) {
    constexpr int kNumThreads = (BM / TM) * (BN / TN);
    dim3 block(kNumThreads);
    dim3 grid((col_count + BN - 1) / BN,
              (row_count + BM - 1) / BM);
    beaver_fused_gemm_kernel<PARTY_ID, FACTOR, BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(
        args.D, args.B, args.A, args.E, args.C, args.Z,
        args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
    CUDA_CHECK(cudaGetLastError());
}

template <int BM, int BN, int BK, int TM, int TN>
void dispatch_tiled_unfused_tile(const BeaverChunkArgs& args,
                                 int row_count,
                                 int col_count,
                                 cudaStream_t stream) {
    if (!args.tmp1 || !args.tmp2 || (args.party_id == 0 && !args.tmp3)) {
        std::fprintf(stderr, "Error: tiled_unfused requires non-null tmp1/tmp2(/tmp3).\n");
        std::exit(EXIT_FAILURE);
    }
    constexpr int kNumThreads = (BM / TM) * (BN / TN);
    dim3 block(kNumThreads);
    dim3 grid((col_count + BN - 1) / BN,
              (row_count + BM - 1) / BM);

    beaver_tiled_gemm_subblock_kernel<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(
        args.D, args.B, args.tmp1,
        args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
    CUDA_CHECK(cudaGetLastError());

    beaver_tiled_gemm_subblock_kernel<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(
        args.A, args.E, args.tmp2,
        args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
    CUDA_CHECK(cudaGetLastError());

    if (args.party_id == 0) {
        beaver_tiled_gemm_subblock_kernel<BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(
            args.D, args.E, args.tmp3,
            args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
        CUDA_CHECK(cudaGetLastError());
    }

    dim3 epi_block(kGemmBlockX, kGemmBlockY);
    dim3 epi_grid((col_count + epi_block.x - 1) / epi_block.x,
                  (row_count + epi_block.y - 1) / epi_block.y);
    unfused_epilogue_kernel<<<epi_grid, epi_block, 0, stream>>>(
        args.C, args.tmp1, args.tmp2, args.tmp3, args.Z,
        args.N, args.row_start, row_count, args.col_start, col_count,
        args.party_id);
    CUDA_CHECK(cudaGetLastError());
}

template <int PARTY_ID, bool FACTOR>
void dispatch_base_shape(const BeaverChunkArgs& args,
                         int row_count,
                         int col_count,
                         cudaStream_t stream) {
    if (row_count <= 32) {
        dispatch_base_tile<PARTY_ID, FACTOR, 32, 32, 16, 2, 4>(args, row_count, col_count, stream);
    } else if (col_count <= 32) {
        dispatch_base_tile<PARTY_ID, FACTOR, 64, 32, 16, 4, 4>(args, row_count, col_count, stream);
    } else {
        dispatch_base_tile<PARTY_ID, FACTOR, 64, 64, 16, 4, 4>(args, row_count, col_count, stream);
    }
}

void dispatch_tiled_unfused_shape(const BeaverChunkArgs& args,
                                  int row_count,
                                  int col_count,
                                  cudaStream_t stream) {
    if (row_count <= 32) {
        dispatch_tiled_unfused_tile<32, 32, 16, 2, 4>(args, row_count, col_count, stream);
    } else if (col_count <= 32) {
        dispatch_tiled_unfused_tile<64, 32, 16, 4, 4>(args, row_count, col_count, stream);
    } else {
        dispatch_tiled_unfused_tile<64, 64, 16, 4, 4>(args, row_count, col_count, stream);
    }
}

// ============================================================================
// Optimized V1 Kernel: 2-Stage Double-Buffered SMEM + Unrolled LDS Prefetch
// + 128-bit Vectorized Global Loads & Epilogue
// ============================================================================

template <bool ALIGNED_VEC2>
__device__ __forceinline__ void load_da_vec2(const uint64_t* __restrict__ D,
                                             const uint64_t* __restrict__ A,
                                             int K,
                                             int r_global,
                                             int row_end,
                                             int k_global,
                                             ulonglong2& d_out,
                                             ulonglong2& a_out) {
    d_out = {0ULL, 0ULL};
    a_out = {0ULL, 0ULL};
    if (r_global < row_end && k_global < K) {
        const size_t idx = static_cast<size_t>(r_global) * K + k_global;
        if constexpr (ALIGNED_VEC2) {
            d_out = *reinterpret_cast<const ulonglong2*>(&D[idx]);
            a_out = *reinterpret_cast<const ulonglong2*>(&A[idx]);
        } else {
            d_out.x = D[idx];
            a_out.x = A[idx];
            if (k_global + 1 < K) {
                d_out.y = D[idx + 1];
                a_out.y = A[idx + 1];
            }
        }
    }
}

template <bool ALIGNED_VEC2>
__device__ __forceinline__ void load_be_vec2(const uint64_t* __restrict__ B,
                                             const uint64_t* __restrict__ E,
                                             int K,
                                             int N,
                                             int k_global,
                                             int c_global,
                                             int col_end,
                                             ulonglong2& b_out,
                                             ulonglong2& e_out) {
    b_out = {0ULL, 0ULL};
    e_out = {0ULL, 0ULL};
    if (k_global < K && c_global < col_end) {
        const size_t idx = static_cast<size_t>(k_global) * N + c_global;
        if constexpr (ALIGNED_VEC2) {
            if (c_global + 1 < col_end) {
                b_out = *reinterpret_cast<const ulonglong2*>(&B[idx]);
                e_out = *reinterpret_cast<const ulonglong2*>(&E[idx]);
            } else {
                b_out.x = B[idx];
                e_out.x = E[idx];
            }
        } else {
            b_out.x = B[idx];
            e_out.x = E[idx];
            if (c_global + 1 < col_end) {
                b_out.y = B[idx + 1];
                e_out.y = E[idx + 1];
            }
        }
    }
}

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
beaver_fused_gemm_opt_kernel(const uint64_t* __restrict__ D,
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
    constexpr int VM = TM / 2;
    constexpr int VN = TN / 2;
    constexpr int kSmemAStride = BM + kSmemPad;
    constexpr int kSmemBStride = BN + kSmemPad;
    constexpr int kSmemAElems = BK * kSmemAStride;
    constexpr int kSmemBElems = BK * kSmemBStride;
    constexpr int kSmemStageElems = 2 * kSmemAElems + 2 * kSmemBElems;
    constexpr int kAVec2Total = BM * (BK / 2);
    constexpr int kBVec2Total = BK * (BN / 2);
    constexpr int kAIters = (kAVec2Total + NUM_THREADS - 1) / NUM_THREADS;
    constexpr int kBIters = (kBVec2Total + NUM_THREADS - 1) / NUM_THREADS;
    constexpr int kAKVec2 = BK / 2;
    constexpr int kBNVec2 = BN / 2;

    static_assert(BM % TM == 0 && BN % TN == 0, "Tile dims must divide block dims");
    static_assert(TM % 2 == 0 && TN % 2 == 0, "TM and TN must be even for LDS.128");
    static_assert(BM % 2 == 0 && BN % 2 == 0 && BK % 2 == 0, "BM, BN, BK must be even");
    static_assert(kAVec2Total % NUM_THREADS == 0 && kBVec2Total % NUM_THREADS == 0,
                  "Thread block must evenly cover global vec2 tile loads");

    __shared__ alignas(16) uint64_t static_smem[2 * kSmemStageElems];
    static_assert(sizeof(static_smem) < 49152, "2-stage static shared memory must stay < 48 KB");

    auto get_ds = [&](int st, int k, int r) -> uint64_t& {
        return static_smem[st * kSmemStageElems + k * kSmemAStride + r];
    };
    auto get_as = [&](int st, int k, int r) -> uint64_t& {
        return static_smem[st * kSmemStageElems + kSmemAElems + k * kSmemAStride + r];
    };
    auto get_bs = [&](int st, int k, int c) -> uint64_t& {
        return static_smem[st * kSmemStageElems + 2 * kSmemAElems + k * kSmemBStride + c];
    };
    auto get_es = [&](int st, int k, int c) -> uint64_t& {
        return static_smem[st * kSmemStageElems + 2 * kSmemAElems + kSmemBElems + k * kSmemBStride + c];
    };

    const int tid = static_cast<int>(threadIdx.x);
    const int tx = tid % THREADS_X;
    const int ty = tid / THREADS_X;

    // 2D CTA group swizzling improves L2 cache reuse across concurrent SMs
    int tile_col = static_cast<int>(blockIdx.x);
    int tile_row = static_cast<int>(blockIdx.y);
    if constexpr (GROUP_M > 1) {
        const int gx = static_cast<int>(gridDim.x);
        const int gy = static_cast<int>(gridDim.y);
        const int linear_id = tile_row * gx + tile_col;
        const int group_size = GROUP_M * gx;
        const int group_id = linear_id / group_size;
        const int first_row = group_id * GROUP_M;
        const int rem_rows = gy - first_row;
        const int group_rows = rem_rows < GROUP_M ? rem_rows : GROUP_M;
        const int in_group = linear_id - group_id * group_size;
        tile_row = first_row + (in_group % group_rows);
        tile_col = in_group / group_rows;
    }

    const int block_row_base = row_start + tile_row * BM;
    const int block_col_base = col_start + tile_col * BN;

    uint64_t acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            acc[i][j] = 0ULL;
        }
    }

    auto issue_loads = [&](int k0,
                           ulonglong2 d_buf[kAIters],
                           ulonglong2 a_buf[kAIters],
                           ulonglong2 b_buf[kBIters],
                           ulonglong2 e_buf[kBIters]) {
        #pragma unroll
        for (int i = 0; i < kAIters; ++i) {
            const int vec_idx = tid + i * NUM_THREADS;
            const int r_local = vec_idx / kAKVec2;
            const int k_local = (vec_idx % kAKVec2) * 2;
            load_da_vec2<ALIGNED_VEC2>(D, A, K, block_row_base + r_local, row_end,
                                       k0 + k_local, d_buf[i], a_buf[i]);
        }
        #pragma unroll
        for (int i = 0; i < kBIters; ++i) {
            const int vec_idx = tid + i * NUM_THREADS;
            const int k_local = vec_idx / kBNVec2;
            const int c_local = (vec_idx % kBNVec2) * 2;
            load_be_vec2<ALIGNED_VEC2>(B, E, K, N, k0 + k_local,
                                       block_col_base + c_local, col_end,
                                       b_buf[i], e_buf[i]);
        }
    };

    auto store_smem = [&](int st,
                          const ulonglong2 d_buf[kAIters],
                          const ulonglong2 a_buf[kAIters],
                          const ulonglong2 b_buf[kBIters],
                          const ulonglong2 e_buf[kBIters]) {
        #pragma unroll
        for (int i = 0; i < kAIters; ++i) {
            const int vec_idx = tid + i * NUM_THREADS;
            const int r_local = vec_idx / kAKVec2;
            const int k_local = (vec_idx % kAKVec2) * 2;
            get_ds(st, k_local + 0, r_local) = d_buf[i].x;
            get_ds(st, k_local + 1, r_local) = d_buf[i].y;
            get_as(st, k_local + 0, r_local) = a_buf[i].x;
            get_as(st, k_local + 1, r_local) = a_buf[i].y;
        }
        #pragma unroll
        for (int i = 0; i < kBIters; ++i) {
            const int vec_idx = tid + i * NUM_THREADS;
            const int k_local = vec_idx / kBNVec2;
            const int c_local = (vec_idx % kBNVec2) * 2;
            ulonglong2 bs_val = b_buf[i];
            if constexpr (PARTY_ID == 0) {
                bs_val.x += e_buf[i].x;
                bs_val.y += e_buf[i].y;
            }
            *reinterpret_cast<ulonglong2*>(&get_bs(st, k_local, c_local)) = bs_val;
            *reinterpret_cast<ulonglong2*>(&get_es(st, k_local, c_local)) = e_buf[i];
        }
    };

    if (K > 0) {
        ulonglong2 d_init[kAIters], a_init[kAIters];
        ulonglong2 b_init[kBIters], e_init[kBIters];
        issue_loads(0, d_init, a_init, b_init, e_init);
        store_smem(0, d_init, a_init, b_init, e_init);
    }
    __syncthreads();

    int stage = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int next_k0 = k0 + BK;
        const bool has_next = (next_k0 < K);

        ulonglong2 d_next[kAIters], a_next[kAIters];
        ulonglong2 b_next[kBIters], e_next[kBIters];
        if (has_next) {
            issue_loads(next_k0, d_next, a_next, b_next, e_next);
        }

        // Unrolled alternating ping-pong: D*B overlaps LDS(A,E), A*E overlaps LDS(next D,B)
        uint64_t d_reg[TM];
        uint64_t b_reg[TN];
        uint64_t a_reg[TM];
        uint64_t e_reg[TN];

        auto load_db_k = [&](int kk) {
            #pragma unroll
            for (int vm = 0; vm < VM; ++vm) {
                const int r_off = ty * 2 + vm * (THREADS_Y * 2);
                const ulonglong2 dv = *reinterpret_cast<const ulonglong2*>(&get_ds(stage, kk, r_off));
                d_reg[vm * 2 + 0] = dv.x;
                d_reg[vm * 2 + 1] = dv.y;
            }
            #pragma unroll
            for (int vn = 0; vn < VN; ++vn) {
                const int c_off = tx * 2 + vn * (THREADS_X * 2);
                const ulonglong2 bv = *reinterpret_cast<const ulonglong2*>(&get_bs(stage, kk, c_off));
                b_reg[vn * 2 + 0] = bv.x;
                b_reg[vn * 2 + 1] = bv.y;
            }
        };
        auto load_ae_k = [&](int kk) {
            #pragma unroll
            for (int vm = 0; vm < VM; ++vm) {
                const int r_off = ty * 2 + vm * (THREADS_Y * 2);
                const ulonglong2 av = *reinterpret_cast<const ulonglong2*>(&get_as(stage, kk, r_off));
                a_reg[vm * 2 + 0] = av.x;
                a_reg[vm * 2 + 1] = av.y;
            }
            #pragma unroll
            for (int vn = 0; vn < VN; ++vn) {
                const int c_off = tx * 2 + vn * (THREADS_X * 2);
                const ulonglong2 ev = *reinterpret_cast<const ulonglong2*>(&get_es(stage, kk, c_off));
                e_reg[vn * 2 + 0] = ev.x;
                e_reg[vn * 2 + 1] = ev.y;
            }
        };

        load_db_k(0);
        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            load_ae_k(k);
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += d_reg[i] * b_reg[j];
                }
            }
            if (k + 1 < BK) {
                load_db_k(k + 1);
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    acc[i][j] += a_reg[i] * e_reg[j];
                }
            }
        }

        if (has_next) {
            const int next_stage = stage ^ 1;
            store_smem(next_stage, d_next, a_next, b_next, e_next);
            __syncthreads();
            stage = next_stage;
        }
    }

    // Epilogue fusion: Z = C + acc (128-bit vectorized when ALIGNED_VEC2, scalar fallback otherwise)
    #pragma unroll
    for (int vm = 0; vm < VM; ++vm) {
        const int r_local = ty * 2 + vm * (THREADS_Y * 2);
        #pragma unroll
        for (int m_sub = 0; m_sub < 2; ++m_sub) {
            const int r_global = block_row_base + r_local + m_sub;
            if (r_global < row_end) {
                const size_t row_offset = static_cast<size_t>(r_global) * N;
                #pragma unroll
                for (int vn = 0; vn < VN; ++vn) {
                    const int c_local = tx * 2 + vn * (THREADS_X * 2);
                    const int c_global = block_col_base + c_local;
                    if constexpr (ALIGNED_VEC2) {
                        if (c_global + 1 < col_end) {
                            const size_t idx = row_offset + c_global;
                            const ulonglong2 cv = *reinterpret_cast<const ulonglong2*>(&C[idx]);
                            ulonglong2 zv;
                            zv.x = cv.x + acc[vm * 2 + m_sub][vn * 2 + 0];
                            zv.y = cv.y + acc[vm * 2 + m_sub][vn * 2 + 1];
                            *reinterpret_cast<ulonglong2*>(&Z[idx]) = zv;
                        } else if (c_global < col_end) {
                            const size_t idx = row_offset + c_global;
                            Z[idx] = C[idx] + acc[vm * 2 + m_sub][vn * 2 + 0];
                        }
                    } else {
                        #pragma unroll
                        for (int n_sub = 0; n_sub < 2; ++n_sub) {
                            const int cg = c_global + n_sub;
                            if (cg < col_end) {
                                const size_t idx = row_offset + cg;
                                Z[idx] = C[idx] + acc[vm * 2 + m_sub][vn * 2 + n_sub];
                            }
                        }
                    }
                }
            }
        }
    }
}

template <int PARTY_ID,
          bool ALIGNED_VEC2,
          int BM,
          int BN,
          int BK,
          int TM,
          int TN,
          int MIN_BLOCKS_PER_SM,
          int GROUP_M>
void dispatch_opt_tile(const BeaverChunkArgs& args,
                       int row_count,
                       int col_count,
                       cudaStream_t stream) {
    constexpr int kNumThreads = (BM / TM) * (BN / TN);
    dim3 block(kNumThreads);
    dim3 grid((col_count + BN - 1) / BN,
              (row_count + BM - 1) / BM);
    beaver_fused_gemm_opt_kernel<
        PARTY_ID, ALIGNED_VEC2, BM, BN, BK, TM, TN, MIN_BLOCKS_PER_SM, GROUP_M>
        <<<grid, block, 0, stream>>>(
            args.D, args.B, args.A, args.E, args.C, args.Z,
            args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
    CUDA_CHECK(cudaGetLastError());
}

template <int PARTY_ID, bool ALIGNED_VEC2>
void dispatch_opt_shape(const BeaverChunkArgs& args,
                        int row_count,
                        int col_count,
                        cudaStream_t stream) {
    if (row_count <= 32) {
        dispatch_opt_tile<PARTY_ID, ALIGNED_VEC2, 32, 64, 8, 4, 4, 2, 1>(
            args, row_count, col_count, stream);
    } else if (col_count <= 32) {
        dispatch_opt_tile<PARTY_ID, ALIGNED_VEC2, 64, 32, 8, 4, 4, 2, 1>(
            args, row_count, col_count, stream);
    } else {
        dispatch_opt_tile<PARTY_ID, ALIGNED_VEC2, 64, 64, 8, 4, 4, 2, 8>(
            args, row_count, col_count, stream);
    }
}

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0;
}

template <int PARTY_ID>
void launch_fused_by_variant(FusedVariant variant,
                             const BeaverChunkArgs& args,
                             int row_count,
                             int col_count,
                             cudaStream_t stream) {
    switch (variant) {
        case FusedVariant::Opt: {
            const bool aligned_vec2 =
                is_aligned_16(args.D) && is_aligned_16(args.B) &&
                is_aligned_16(args.A) && is_aligned_16(args.E) &&
                is_aligned_16(args.C) && is_aligned_16(args.Z) &&
                ((args.K & 1) == 0) && ((args.N & 1) == 0) &&
                ((args.col_start & 1) == 0);
            if (aligned_vec2) {
                dispatch_opt_shape<PARTY_ID, true>(args, row_count, col_count, stream);
            } else {
                dispatch_opt_shape<PARTY_ID, false>(args, row_count, col_count, stream);
            }
            break;
        }
        case FusedVariant::FusedBase:
            dispatch_base_shape<PARTY_ID, true>(args, row_count, col_count, stream);
            break;
        case FusedVariant::FusedNoFactor:
            dispatch_base_shape<PARTY_ID, false>(args, row_count, col_count, stream);
            break;
        case FusedVariant::TiledUnfused:
            dispatch_tiled_unfused_shape(args, row_count, col_count, stream);
            break;
    }
}

} // namespace

void launch_mask_sub(const uint64_t* lhs,
                     const uint64_t* rhs,
                     uint64_t* out,
                     size_t n,
                     cudaStream_t stream) {
    if (n == 0) return;
    if (n >= 2 && is_aligned_16(lhs) && is_aligned_16(rhs) && is_aligned_16(out)) {
        const size_t vec_n = n >> 1;
        const size_t total_work = vec_n + (n & 1ULL);
        const size_t blocks = (total_work + kElemBlock - 1) / kElemBlock;
        mask_sub_vec2_kernel<<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
            lhs, rhs, out, n, vec_n);
    } else {
        const size_t blocks = (n + kElemBlock - 1) / kElemBlock;
        mask_sub_kernel<<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
            lhs, rhs, out, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_reconstruct_add(const uint64_t* local,
                            const uint64_t* peer,
                            uint64_t* out,
                            size_t n,
                            cudaStream_t stream) {
    if (n == 0) return;
    if (n >= 2 && is_aligned_16(local) && is_aligned_16(peer) && is_aligned_16(out)) {
        const size_t vec_n = n >> 1;
        const size_t total_work = vec_n + (n & 1ULL);
        const size_t blocks = (total_work + kElemBlock - 1) / kElemBlock;
        reconstruct_add_vec2_kernel<<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
            local, peer, out, n, vec_n);
    } else {
        const size_t blocks = (n + kElemBlock - 1) / kElemBlock;
        reconstruct_add_kernel<<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
            local, peer, out, n);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_mask_sub_2d(const uint64_t* lhs,
                        const uint64_t* rhs,
                        uint64_t* out,
                        int rows,
                        int ld,
                        int col_start,
                        int col_end,
                        cudaStream_t stream) {
    const int col_count = col_end - col_start;
    if (rows <= 0 || col_count <= 0) return;
    dim3 block(16, 16);
    dim3 grid((col_count + block.x - 1) / block.x,
              (rows + block.y - 1) / block.y);
    mask_sub_2d_kernel<<<grid, block, 0, stream>>>(
        lhs, rhs, out, rows, ld, col_start, col_count);
    CUDA_CHECK(cudaGetLastError());
}

void launch_reconstruct_add_2d(const uint64_t* local,
                               const uint64_t* peer,
                               uint64_t* out,
                               int rows,
                               int ld,
                               int col_start,
                               int col_end,
                               cudaStream_t stream) {
    const int col_count = col_end - col_start;
    if (rows <= 0 || col_count <= 0) return;
    dim3 block(16, 16);
    dim3 grid((col_count + block.x - 1) / block.x,
              (rows + block.y - 1) / block.y);
    reconstruct_add_2d_kernel<<<grid, block, 0, stream>>>(
        local, peer, out, rows, ld, col_start, col_count);
    CUDA_CHECK(cudaGetLastError());
}

void launch_beaver_chunk_unfused(const BeaverChunkArgs& args,
                                 cudaStream_t stream) {
    const int row_count = args.row_end - args.row_start;
    const int col_count = args.col_end - args.col_start;
    if (row_count <= 0 || col_count <= 0) return;

    dim3 block(kGemmBlockX, kGemmBlockY);
    dim3 grid((col_count + block.x - 1) / block.x,
              (row_count + block.y - 1) / block.y);

    // 1. tmp1 = D * B
    naive_gemm_subblock_kernel<<<grid, block, 0, stream>>>(
        args.D, args.B, args.tmp1,
        args.K, args.N, args.row_start, row_count, args.col_start, col_count);
    CUDA_CHECK(cudaGetLastError());

    // 2. tmp2 = A * E
    naive_gemm_subblock_kernel<<<grid, block, 0, stream>>>(
        args.A, args.E, args.tmp2,
        args.K, args.N, args.row_start, row_count, args.col_start, col_count);
    CUDA_CHECK(cudaGetLastError());

    // 3. tmp3 = D * E (party 0 only)
    if (args.party_id == 0) {
        naive_gemm_subblock_kernel<<<grid, block, 0, stream>>>(
            args.D, args.E, args.tmp3,
            args.K, args.N, args.row_start, row_count, args.col_start, col_count);
        CUDA_CHECK(cudaGetLastError());
    }

    // 4. Z = C + tmp1 + tmp2 + (party_id == 0 ? tmp3 : 0)
    unfused_epilogue_kernel<<<grid, block, 0, stream>>>(
        args.C, args.tmp1, args.tmp2, args.tmp3, args.Z,
        args.N, args.row_start, row_count, args.col_start, col_count,
        args.party_id);
    CUDA_CHECK(cudaGetLastError());
}

void launch_beaver_chunk_fused(const BeaverChunkArgs& args,
                               cudaStream_t stream) {
    const int row_count = args.row_end - args.row_start;
    const int col_count = args.col_end - args.col_start;
    if (row_count <= 0 || col_count <= 0) return;

    const FusedVariant variant = get_fused_variant();
    if (args.party_id == 0) {
        launch_fused_by_variant<0>(variant, args, row_count, col_count, stream);
    } else {
        launch_fused_by_variant<1>(variant, args, row_count, col_count, stream);
    }
}

} // namespace beaver
