// Final Report kernels. Compiled with nvcc (backend="nvcc") because of <mma.h>.
//
// Scale out (streams): chunk_seg and chunk_mval rebuild the IR2 layout for one block of genes on the
// device, so the host only has to send each block's CSR rows. pb_gather_fm (IR2, kernels.cu) then runs
// on the block.
//
// Scale up (tensor cores): pb_tc computes PB_d = M_d X_d^T per donor d with WMMA (m32n8k16, FP16 in,
// FP32 accumulate). M_d is the 0/1 group-by-cell matrix (exact in FP16). X_d is densified tile by tile
// in shared memory and split into hi + lo FP16 halves so the product keeps about FP32 precision.
// pb_dense is the same algorithm on CUDA cores (FP32 adds), the "same work without tensor cores" twin.
#include <mma.h>
using namespace nvcuda;

#define CELLS 32     // cells per window: two k-steps of 16
#define GENES 32     // genes per warp: four n=8 fragments

// ---------------------------------------------------------------------------------------------------------
// Streams: per-block layout on the device
// ---------------------------------------------------------------------------------------------------------

// One thread per (local gene r, donor d): first nonzero of row r whose cell belongs to donor d or later.
// Cells are numbered donor by donor, so donor d's cells are [donor_start[d], donor_start[d+1]).
// indptr is the block's slice of the global row pointer (n_rows + 1 entries, not rebased).
extern "C" __global__ void chunk_seg(const long long* __restrict__ indptr, const int* __restrict__ col,
                                     const int* __restrict__ donor_start, int* seg, int n_rows, int n_donors)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const long long base = indptr[0];
    if (t == n_rows * n_donors) { seg[t] = (int)(indptr[n_rows] - base); return; }
    if (t > n_rows * n_donors) return;
    const int r = t / n_donors, d = t % n_donors;
    int lo = (int)(indptr[r] - base), hi = (int)(indptr[r + 1] - base);
    const int key = donor_start[d];
    while (lo < hi) {                       // lower_bound(col[lo:hi], key)
        const int mid = (lo + hi) >> 1;
        if (col[mid] < key) lo = mid + 1; else hi = mid;
    }
    seg[t] = lo;
}

// The fused mask stream of IR2 idea 3, for one block: mval[i] = mask[col[i]].
extern "C" __global__ void chunk_mval(const int* __restrict__ col, const unsigned* __restrict__ mask,
                                      unsigned* mval, int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) mval[i] = mask[col[i]];
}

// ---------------------------------------------------------------------------------------------------------
// Tensor cores
// ---------------------------------------------------------------------------------------------------------

// Per warp: A = 32 groups x 32 cells (half, row major), Bhi/Blo = 32 cells x 32 genes (half, see bidx).
// The output staging (32 x 32 floats) reuses Bhi + Blo, which are exactly 4 KB together.
struct __align__(32) TcTile {
    half A[32 * CELLS];
    half B[2][CELLS * GENES];
};

// B is stored as four 32-cell x 8-gene blocks, one per n fragment, so every fragment pointer is 256-bit
// aligned (WMMA requires it) with ldm = 8.
__device__ __forceinline__ int bidx(int c, int j) { return (j >> 3) * (CELLS * 8) + c * 8 + (j & 7); }

// Densify one window of cells [c0, c0 + CELLS) of the warp's 32 genes. Lane j owns gene g0 + j and walks its
// own (gene, donor) segment from p (kept across windows). Writes hi/lo halves of val * scale.
__device__ __forceinline__ void densify(TcTile& t, const int* __restrict__ col, const float* __restrict__ val,
                                        int& p, int end, int c0, float scale, int lane)
{
    unsigned* hz = reinterpret_cast<unsigned*>(t.B);          // zero both B tiles: 1024 words
    #pragma unroll
    for (int w = lane; w < CELLS * GENES; w += 32) hz[w] = 0u;
    __syncwarp();
    while (p < end) {
        const int c = col[p] - c0;
        if (c >= CELLS) break;
        const float v = val[p] * scale;
        const half h = __float2half_rn(v);
        const int at = bidx(c, lane);
        t.B[0][at] = h;
        t.B[1][at] = __float2half_rn(v - __half2float(h));
        ++p;
    }
}

// Group bits of the window's cells: A[k][c] = bit k of mask[c0 + c] (0 for cells past the donor's end).
__device__ __forceinline__ void build_a(TcTile& t, const unsigned* __restrict__ mask, int c0, int c_end, int lane)
{
    const unsigned m = (c0 + lane < c_end) ? mask[c0 + lane] : 0u;
    #pragma unroll
    for (int k = 0; k < 32; ++k) t.A[k * CELLS + lane] = ((m >> k) & 1u) ? __float2half(1.f) : __float2half(0.f);
}

// One warp per (donor d, 32-gene tile). seg_ptr/col/val are the IR2 gene-major layout (cells donor-sorted),
// mask is per (sorted) cell. Output PB is (n_donors*K) x n_genes, unnormalised, times 1/scale.
extern "C" __global__ void pb_tc(const int* __restrict__ seg_ptr, const int* __restrict__ col,
                                 const float* __restrict__ val, const unsigned* __restrict__ mask,
                                 const int* __restrict__ donor_start, float* PB,
                                 int n_genes, int n_donors, int K, float scale)
{
    extern __shared__ __align__(32) unsigned char smem_tc[];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    TcTile& t = reinterpret_cast<TcTile*>(smem_tc)[wib];
    const int n_tiles = (n_genes + GENES - 1) / GENES;
    const int task = blockIdx.x * (blockDim.x >> 5) + wib;
    if (task >= n_tiles * n_donors) return;
    const int d = task % n_donors, g0 = (task / n_donors) * GENES;
    const int g = g0 + lane;
    int p = 0, end = 0;
    if (g < n_genes) { p = seg_ptr[g * n_donors + d]; end = seg_ptr[g * n_donors + d + 1]; }
    const int cs = donor_start[d], ce = donor_start[d + 1];

    wmma::fragment<wmma::accumulator, 32, 8, 16, float> acc[4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) wmma::fill_fragment(acc[n], 0.f);
    wmma::fragment<wmma::matrix_a, 32, 8, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 32, 8, 16, half, wmma::row_major> b;

    for (int c0 = cs; c0 < ce; c0 += CELLS) {
        densify(t, col, val, p, end, c0, scale, lane);
        build_a(t, mask, c0, ce, lane);
        __syncwarp();
        #pragma unroll
        for (int ks = 0; ks < CELLS / 16; ++ks) {
            wmma::load_matrix_sync(a, t.A + ks * 16, CELLS);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    wmma::load_matrix_sync(b, t.B[h] + n * (CELLS * 8) + ks * 16 * 8, 8);
                    wmma::mma_sync(acc[n], a, b, acc[n]);
                }
            }
        }
        __syncwarp();
    }
    float* out = reinterpret_cast<float*>(t.B);              // 32 x 32 floats
    #pragma unroll
    for (int n = 0; n < 4; ++n) wmma::store_matrix_sync(out + n * 8, acc[n], GENES, wmma::mem_row_major);
    __syncwarp();
    if (g < n_genes) {
        const float inv = 1.f / scale;
        for (int k = 0; k < K; ++k) PB[((size_t)d * K + k) * n_genes + g] = out[k * GENES + lane] * inv;
    }
}

// The same tiles on CUDA cores. Lane j owns gene g0 + j and keeps the 32 group totals of it in registers.
// For every cell of the window (zeros included): 32 masked adds. FP32 values, so no hi/lo split is needed.
extern "C" __global__ void pb_dense(const int* __restrict__ seg_ptr, const int* __restrict__ col,
                                    const float* __restrict__ val, const unsigned* __restrict__ mask,
                                    const int* __restrict__ donor_start, float* PB,
                                    int n_genes, int n_donors, int K)
{
    extern __shared__ __align__(16) unsigned char smem_dense[];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    float* B = reinterpret_cast<float*>(smem_dense) + wib * (CELLS * GENES + CELLS);
    unsigned* M = reinterpret_cast<unsigned*>(B + CELLS * GENES);
    const int n_tiles = (n_genes + GENES - 1) / GENES;
    const int task = blockIdx.x * (blockDim.x >> 5) + wib;
    if (task >= n_tiles * n_donors) return;
    const int d = task % n_donors, g0 = (task / n_donors) * GENES;
    const int g = g0 + lane;
    int p = 0, end = 0;
    if (g < n_genes) { p = seg_ptr[g * n_donors + d]; end = seg_ptr[g * n_donors + d + 1]; }
    const int cs = donor_start[d], ce = donor_start[d + 1];

    float acc[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) acc[k] = 0.f;
    for (int c0 = cs; c0 < ce; c0 += CELLS) {
        #pragma unroll
        for (int w = lane; w < CELLS * GENES; w += 32) B[w] = 0.f;
        M[lane] = (c0 + lane < ce) ? mask[c0 + lane] : 0u;
        __syncwarp();
        while (p < end) {
            const int c = col[p] - c0;
            if (c >= CELLS) break;
            B[c * GENES + lane] = val[p];
            ++p;
        }
        __syncwarp();
        for (int c = 0; c < CELLS; ++c) {
            const float v = B[c * GENES + lane];
            const unsigned m = M[c];
            #pragma unroll
            for (int k = 0; k < 32; ++k) acc[k] += ((m >> k) & 1u) ? v : 0.f;
        }
        __syncwarp();
    }
    if (g < n_genes)
        for (int k = 0; k < K; ++k) PB[((size_t)d * K + k) * n_genes + g] = acc[k];
}

// ---------------------------------------------------------------------------------------------------------
// v2. The v1 profile shows the tiles, not the tensor cores, cost the time (pb_tc's time grows with density
// while its MMA count does not). Three changes, the same in both kernels so they stay twins:
//  (1) batched densify: a lane loads its next 8 nonzeros at once (independent loads, so their latencies
//      overlap) instead of one dependent load per nonzero;
//  (2) the tile is zeroed once, and afterwards only the cells a lane wrote are cleared (about 2.5 per window
//      at 8% density instead of 32 stores);
//  (3) pb_tc2 reads the group matrix A from global memory, built once per pseudo-bulk set by build_abits
//      (64 bytes a cell, L2-resident), instead of rebuilding it in every warp for every window.
// ---------------------------------------------------------------------------------------------------------

#define BATCH 8

// abits[c * 32 + k] = bit k of mask[c], as half. 32 zero cells of padding at the end. Column-major A tiles
// start at abits + c0 * 32, which is 64-byte aligned for every c0.
extern "C" __global__ void build_abits(const unsigned* __restrict__ mask, half* abits, int n_cells)
{
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= (n_cells + 32) * 32) return;
    const int c = t >> 5, k = t & 31;
    abits[t] = (c < n_cells && ((mask[c] >> k) & 1u)) ? __float2half(1.f) : __float2half(0.f);
}

// Densify the lane's gene into the window [c0, c0 + 32). Returns a bit per cell written.
template <bool SPLIT, typename T>
__device__ __forceinline__ unsigned densify2(T* B0, T* B1, const int* __restrict__ col,
                                             const float* __restrict__ val, int& p, int end, int c0,
                                             float scale, int lane)
{
    unsigned written = 0;
    while (true) {
        int cc[BATCH];
        float vv[BATCH];
        #pragma unroll
        for (int e = 0; e < BATCH; ++e) {
            const int q = p + e;
            cc[e] = q < end ? __ldg(col + q) - c0 : 0x7fffffff;
            vv[e] = q < end ? __ldg(val + q) : 0.f;
        }
        int taken = 0;
        #pragma unroll
        for (int e = 0; e < BATCH; ++e) {
            const int c = cc[e];
            if (c < CELLS) {                    // a lane's cells are sorted, so the taken ones are a prefix
                if (SPLIT) {
                    const float v = vv[e] * scale;
                    const half h = __float2half_rn(v);
                    reinterpret_cast<half*>(B0)[bidx(c, lane)] = h;
                    reinterpret_cast<half*>(B1)[bidx(c, lane)] = __float2half_rn(v - __half2float(h));
                } else {
                    reinterpret_cast<float*>(B0)[c * GENES + lane] = vv[e];
                }
                written |= 1u << c;
                ++taken;
            }
        }
        p += taken;
        if (taken < BATCH) break;
    }
    return written;
}

extern "C" __global__ void pb_tc2(const int* __restrict__ seg_ptr, const int* __restrict__ col,
                                  const float* __restrict__ val, const half* __restrict__ abits,
                                  const int* __restrict__ donor_start, float* PB,
                                  int n_genes, int n_donors, int K, float scale)
{
    extern __shared__ __align__(32) unsigned char smem_tc2[];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    half* B0 = reinterpret_cast<half*>(smem_tc2) + wib * 2 * CELLS * GENES;
    half* B1 = B0 + CELLS * GENES;
    const int n_tiles = (n_genes + GENES - 1) / GENES;
    const int task = blockIdx.x * (blockDim.x >> 5) + wib;
    if (task >= n_tiles * n_donors) return;
    const int d = task % n_donors, g0 = (task / n_donors) * GENES;
    const int g = g0 + lane;
    int p = 0, end = 0;
    if (g < n_genes) { p = seg_ptr[g * n_donors + d]; end = seg_ptr[g * n_donors + d + 1]; }
    const int cs = donor_start[d], ce = donor_start[d + 1];

    unsigned* z = reinterpret_cast<unsigned*>(B0);
    #pragma unroll
    for (int w = lane; w < CELLS * GENES; w += 32) z[w] = 0u;       // both tiles, once
    __syncwarp();

    wmma::fragment<wmma::accumulator, 32, 8, 16, float> acc[4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) wmma::fill_fragment(acc[n], 0.f);
    wmma::fragment<wmma::matrix_a, 32, 8, 16, half, wmma::col_major> a;
    wmma::fragment<wmma::matrix_b, 32, 8, 16, half, wmma::row_major> b;

    for (int c0 = cs; c0 < ce; c0 += CELLS) {
        unsigned written = densify2<true>(B0, B1, col, val, p, end, c0, scale, lane);
        __syncwarp();
        #pragma unroll
        for (int ks = 0; ks < CELLS / 16; ++ks) {
            wmma::load_matrix_sync(a, abits + (size_t)(c0 + ks * 16) * 32, 32);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                wmma::load_matrix_sync(b, B0 + n * (CELLS * 8) + ks * 16 * 8, 8);
                wmma::mma_sync(acc[n], a, b, acc[n]);
                wmma::load_matrix_sync(b, B1 + n * (CELLS * 8) + ks * 16 * 8, 8);
                wmma::mma_sync(acc[n], a, b, acc[n]);
            }
        }
        __syncwarp();
        while (written) {                       // clear only what this lane wrote
            const int c = __ffs(written) - 1;
            written &= written - 1;
            B0[bidx(c, lane)] = __float2half(0.f);
            B1[bidx(c, lane)] = __float2half(0.f);
        }
        __syncwarp();
    }
    float* out = reinterpret_cast<float*>(B0);
    #pragma unroll
    for (int n = 0; n < 4; ++n) wmma::store_matrix_sync(out + n * 8, acc[n], GENES, wmma::mem_row_major);
    __syncwarp();
    if (g < n_genes) {
        const float inv = 1.f / scale;
        for (int k = 0; k < K; ++k) PB[((size_t)d * K + k) * n_genes + g] = out[k * GENES + lane] * inv;
    }
}

extern "C" __global__ void pb_dense2(const int* __restrict__ seg_ptr, const int* __restrict__ col,
                                     const float* __restrict__ val, const unsigned* __restrict__ mask,
                                     const int* __restrict__ donor_start, float* PB,
                                     int n_genes, int n_donors, int K)
{
    extern __shared__ __align__(16) unsigned char smem_dense2[];
    const int lane = threadIdx.x & 31, wib = threadIdx.x >> 5;
    float* B = reinterpret_cast<float*>(smem_dense2) + wib * (CELLS * GENES + CELLS);
    unsigned* M = reinterpret_cast<unsigned*>(B + CELLS * GENES);
    const int n_tiles = (n_genes + GENES - 1) / GENES;
    const int task = blockIdx.x * (blockDim.x >> 5) + wib;
    if (task >= n_tiles * n_donors) return;
    const int d = task % n_donors, g0 = (task / n_donors) * GENES;
    const int g = g0 + lane;
    int p = 0, end = 0;
    if (g < n_genes) { p = seg_ptr[g * n_donors + d]; end = seg_ptr[g * n_donors + d + 1]; }
    const int cs = donor_start[d], ce = donor_start[d + 1];
    #pragma unroll
    for (int w = lane; w < CELLS * GENES; w += 32) B[w] = 0.f;

    float acc[32];
    #pragma unroll
    for (int k = 0; k < 32; ++k) acc[k] = 0.f;
    for (int c0 = cs; c0 < ce; c0 += CELLS) {
        M[lane] = (c0 + lane < ce) ? mask[c0 + lane] : 0u;
        unsigned written = densify2<false>(B, B, col, val, p, end, c0, 1.f, lane);
        __syncwarp();
        for (int c = 0; c < CELLS; ++c) {
            const float v = B[c * GENES + lane];
            const unsigned m = M[c];
            #pragma unroll
            for (int k = 0; k < 32; ++k) acc[k] += ((m >> k) & 1u) ? v : 0.f;
        }
        __syncwarp();
        while (written) {
            const int c = __ffs(written) - 1;
            written &= written - 1;
            B[c * GENES + lane] = 0.f;
        }
        __syncwarp();
    }
    if (g < n_genes)
        for (int k = 0; k < K; ++k) PB[((size_t)d * K + k) * n_genes + g] = acc[k];
}
