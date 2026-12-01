#include "beaver_api.h"

namespace beaver {

namespace {

constexpr int kElemBlock = 256;
constexpr int kGemmBlockX = 16;
constexpr int kGemmBlockY = 16;

__global__ void mask_sub_kernel(const uint64_t* __restrict__ lhs,
                                const uint64_t* __restrict__ rhs,
                                uint64_t* __restrict__ out,
                                size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = lhs[idx] - rhs[idx];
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

} // namespace

void launch_mask_sub(const uint64_t* lhs,
                     const uint64_t* rhs,
                     uint64_t* out,
                     size_t n,
                     cudaStream_t stream) {
    if (n == 0) return;
    const size_t blocks = (n + kElemBlock - 1) / kElemBlock;
    mask_sub_kernel<<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
        lhs, rhs, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void launch_reconstruct_add(const uint64_t* local,
                            const uint64_t* peer,
                            uint64_t* out,
                            size_t n,
                            cudaStream_t stream) {
    if (n == 0) return;
    const size_t blocks = (n + kElemBlock - 1) / kElemBlock;
    reconstruct_add_kernel<<<static_cast<unsigned int>(blocks), kElemBlock, 0, stream>>>(
        local, peer, out, n);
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
    // ========================================================================
    // TODO(computation branch — Owner: YOU):
    // Replace this placeholder with your Shared-Memory Tiled + Epilogue Fused
    // Z_{2^64} Beaver GEMM kernel!
    //
    // Requirements:
    //   1. Must compute bit-exact:
    //        Z[r, c] = C[r, c] + (D*B)[r, c] + (A*E)[r, c]
    //                  + (party_id == 0 ? (D*E)[r, c] : 0)   (mod 2^64)
    //      for all r in [row_start, row_end), c in [col_start, col_end).
    //   2. MUST NOT touch args.tmp1 / args.tmp2 / args.tmp3 (zero intermediate
    //      HBM traffic!).
    //   3. Must handle arbitrary non-tile-aligned M, K, N, row_start/end, and
    //      col_start/end (including skinny shapes like M=32, 128, 512).
    //   4. Algebraic tip (mod 2^64 ring distributive law):
    //        Party 0: d*b + a*e + d*e == d*(b + e) + a*e
    //        Party 1: d*b + a*e
    //      This reduces Party 0 from 3 multiplies to 2 multiplies per K step
    //      AND eliminates GPU 0 vs GPU 1 straggler imbalance!
    //   5. Optimize for H100 (sm_90): shared-memory tiling, register blocking
    //      (2D thread tiling e.g. 4x4 or 8x4), padded smem bank-conflict
    //      avoidance, vectorized loads where aligned, and template/const
    //      party_id specialization.
    // ========================================================================
    launch_beaver_chunk_unfused(args, stream);
}

} // namespace beaver
