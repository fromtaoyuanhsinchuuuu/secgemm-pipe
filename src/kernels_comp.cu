#include "beaver_api.h"

#include <cstdint>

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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#define BEAVER_LAUNCH_BOUNDS(threads) __launch_bounds__((threads), 3)
#else
#define BEAVER_LAUNCH_BOUNDS(threads) __launch_bounds__((threads))
#endif

// Fused, Shared-Memory Tiled + 2D Register-Blocked Beaver MatMul kernel.
// Computes Z[r, c] = C[r, c] + sum_k (D[r,k]*B[k,c] + A[r,k]*E[k,c] + [p==0]*D[r,k]*E[k,c])
// over Z_{2^64} with zero intermediate HBM traffic.
template <int PARTY_ID, int BM, int BN, int BK, int TM, int TN>
__global__ void BEAVER_LAUNCH_BOUNDS((BM / TM) * (BN / TN))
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
        // Load D and A tiles [BM x BK] transposed into Ds, As [BK][BM + kSmemPad]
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

        // Load B and E tiles [BK x BN] into Bs, Es [BK][BN + kSmemPad]
        // Algebraic factoring: Party 0 pre-sums (B + E) into Bs so both parties
        // run the exact same branchless 2-multiply inner loop.
        #pragma unroll
        for (int i = 0; i < kLoadBRows; ++i) {
            const int k_local = load_b_k0 + i * kLoadBStride;
            const int k_global = k0 + k_local;
            if (k_global < K && b_c_global < col_end) {
                const size_t idx = static_cast<size_t>(k_global) * N + b_c_global;
                const uint64_t b_val = B[idx];
                const uint64_t e_val = E[idx];
                if constexpr (PARTY_ID == 0) {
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

        // Accumulate D * B across k = 0..BK-1, then A * E across k = 0..BK-1.
        // Splitting the two outer-product passes and streaming B/E in 2-col chunks
        // minimizes live operand registers to unlock 3 blocks/SM with 0 spills.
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

template <int PARTY_ID, int BM, int BN, int BK, int TM, int TN>
void dispatch_fused_tile(const BeaverChunkArgs& args,
                         int row_count,
                         int col_count,
                         cudaStream_t stream) {
    constexpr int kNumThreads = (BM / TM) * (BN / TN);
    dim3 block(kNumThreads);
    dim3 grid((col_count + BN - 1) / BN,
              (row_count + BM - 1) / BM);
    beaver_fused_gemm_kernel<PARTY_ID, BM, BN, BK, TM, TN><<<grid, block, 0, stream>>>(
        args.D, args.B, args.A, args.E, args.C, args.Z,
        args.K, args.N, args.row_start, args.row_end, args.col_start, args.col_end);
    CUDA_CHECK(cudaGetLastError());
}

template <int PARTY_ID>
void dispatch_fused_shape(const BeaverChunkArgs& args,
                          int row_count,
                          int col_count,
                          cudaStream_t stream) {
    if (row_count <= 32) {
        dispatch_fused_tile<PARTY_ID, 32, 32, 16, 2, 4>(args, row_count, col_count, stream);
    } else if (col_count <= 32) {
        dispatch_fused_tile<PARTY_ID, 64, 32, 16, 4, 4>(args, row_count, col_count, stream);
    } else {
        dispatch_fused_tile<PARTY_ID, 64, 64, 16, 4, 4>(args, row_count, col_count, stream);
    }
}

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15ULL) == 0;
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

    if (args.party_id == 0) {
        dispatch_fused_shape<0>(args, row_count, col_count, stream);
    } else {
        dispatch_fused_shape<1>(args, row_count, col_count, stream);
    }
}

} // namespace beaver
