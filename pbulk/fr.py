"""Final Report: host-side pieces of the streamed pipeline and the tensor-core kernel, plus NumPy models of
both for tests on small data (no GPU needed).

The streamed pipeline separates the work that depends only on X from the work that depends on the cell
selection S. X is fixed for a dataset and many pseudo-bulk sets are drawn from it, so X is prepared once:
`sorted_csr` stores it gene by gene with cells in donor order (the IR2 layout without the segment index).
Per run, only the 32-bit group mask of each cell is new. The device then rebuilds each block's segment
index (chunk_seg) and fused mask stream (chunk_mval) as the block arrives.
"""
import numpy as np
import scipy.sparse as sp

from .layout import donor_codes


def sorted_csr(X, subject):
    """One-time preparation of X: genes x cells CSR with cells ordered donor by donor.

    Returns dict(indptr int64, col int32, val float32, donor_start int32 (D+1), perm (old cell id of each
    sorted position), codes_sorted).
    """
    codes, D = donor_codes(subject)
    perm = np.argsort(codes, kind="stable")
    Xr = sp.csc_matrix(X)[:, perm].tocsr()
    Xr.sort_indices()
    counts = np.bincount(codes, minlength=D)
    return dict(indptr=Xr.indptr.astype(np.int64), col=Xr.indices.astype(np.int32), val=Xr.data.astype(np.float32),
                donor_start=np.concatenate([[0], np.cumsum(counts)]).astype(np.int32), perm=perm,
                n_genes=X.shape[0], n_donors=D)


def sorted_mask(S, K, perm):
    """Group mask per cell in sorted order: bit k set when the cell is in pseudo-bulk k of its donor."""
    coo = S.tocoo()
    mask = np.zeros(S.shape[1], dtype=np.uint32)
    np.bitwise_or.at(mask, coo.col, (np.uint32(1) << (coo.row % K).astype(np.uint32)))
    return mask[perm]


def gene_chunks(n_genes, chunk_genes):
    return [(g0, min(g0 + chunk_genes, n_genes)) for g0 in range(0, n_genes, chunk_genes)]


def chunk_seg_model(indptr, col, donor_start, g0, g1):
    """NumPy model of chunk_seg: the (gene, donor) segment index of genes [g0, g1), rebased to the block."""
    base = indptr[g0]
    D = donor_start.size - 1
    seg = np.empty((g1 - g0) * D + 1, dtype=np.int64)
    for r, g in enumerate(range(g0, g1)):
        lo, hi = indptr[g], indptr[g + 1]
        seg[r * D:(r + 1) * D] = lo - base + np.searchsorted(col[lo:hi], donor_start[:-1], side="left")
    seg[-1] = indptr[g1] - base
    return seg


def tc_scale(val, limit=16384.0):
    """Power of two that brings the largest value under `limit`, so hi halves never overflow FP16 (max 65504)
    and the scaling itself is exact."""
    vmax = float(np.max(np.abs(val))) if val.size else 1.0
    return float(2.0 ** np.floor(np.log2(limit / vmax))) if vmax > 0 else 1.0


def tc_model(seg_ptr, col, val, mask, donor_start, n_genes, K, scale, split=True, cells=32):
    """NumPy model of pb_tc: per donor, dense windows of `cells` cells, values split into FP16 hi + lo,
    0/1 group matrix, FP32 accumulation (float64 here, which only makes the model more exact).
    seg_ptr/col/val are the gene-major layout with cells donor-sorted (IR2's build_donor_layout)."""
    D = donor_start.size - 1
    out = np.zeros((D * K, n_genes))
    bits = np.arange(32, dtype=np.uint32)
    for d in range(D):
        cs, ce = int(donor_start[d]), int(donor_start[d + 1])
        n = ce - cs
        dense = np.zeros((n, n_genes))
        for g in range(n_genes):
            a, b = seg_ptr[g * D + d], seg_ptr[g * D + d + 1]
            dense[col[a:b] - cs, g] = val[a:b]
        v = (dense * scale).astype(np.float32)
        hi = v.astype(np.float16)
        B = hi.astype(np.float64)
        if split:
            B += (v - hi.astype(np.float32)).astype(np.float16).astype(np.float64)
        A = ((mask[cs:ce, None] >> bits) & 1).astype(np.float64).T          # 32 x n
        out[d * K:(d + 1) * K] = (A @ B)[:K] / scale
    return out
