"""Final Report host code (CuPy, needs a GPU): the streamed out-of-core pipeline and the tensor-core kernels."""
import os
import pathlib
import shutil

# <mma.h> needs nvcc. Colab has it in /usr/local/cuda/bin but not on the PATH, so tell CuPy where it is
# (CuPy reads the NVCC variable, and caches the lookup).
_nvcc = shutil.which("nvcc") or next((p for p in ("/usr/local/cuda/bin/nvcc",) if os.path.exists(p)), None)
if _nvcc:
    os.environ.setdefault("NVCC", _nvcc)
    os.environ["PATH"] = os.path.dirname(_nvcc) + os.pathsep + os.environ.get("PATH", "")

import cupy as cp  # noqa: E402

if _nvcc:   # CuPy caches the nvcc lookup, and something may have looked before the variable was set
    import cupy._environment as _cenv  # noqa: E402
    _cenv._nvcc_path = _nvcc
import cupyx  # noqa: E402
import numpy as np  # noqa: E402

from . import gpu  # noqa: E402
from .fr import gene_chunks  # noqa: E402

_mod = cp.RawModule(code=(pathlib.Path(__file__).parent / "kernels_fr.cu").read_text(), backend="nvcc",
                    options=("-std=c++14",))
_seg = _mod.get_function("chunk_seg")
_mval = _mod.get_function("chunk_mval")
_tc = _mod.get_function("pb_tc")
_dense = _mod.get_function("pb_dense")
_tc2 = _mod.get_function("pb_tc2")
_dense2 = _mod.get_function("pb_dense2")
_abits = _mod.get_function("build_abits")
_fm = gpu._variants["gather_fm"]

TC_TILE_BYTES = 32 * 32 * 2 + 2 * 32 * 32 * 2      # A + Bhi + Blo per warp
DENSE_TILE_BYTES = (32 * 32 + 32) * 4


def _grid(n, block):
    return (n + block - 1) // block


def pinned_copy(a):
    """A page-locked copy of a NumPy array (so host-device copies can run asynchronously)."""
    out = cupyx.empty_pinned(a.shape, a.dtype)
    out[...] = a
    return out


def host_arrays(sc, K, pinned=True):
    """The host side of the stream: X's sorted CSR arrays and the output, page-locked or not."""
    conv = pinned_copy if pinned else np.ascontiguousarray
    out = (cupyx.empty_pinned if pinned else np.empty)((sc["n_donors"] * K, sc["n_genes"]), np.float32)
    return dict(pinned=pinned, indptr=conv(sc["indptr"]), col=conv(sc["col"]), val=conv(sc["val"]), out=out)


class Streamer:
    """PB for data that need not fit on the device. Genes are cut into blocks of `chunk_genes`; each block's CSR
    rows go up, the block's segment index and mask stream are built on the device, pb_gather_fm runs, and the
    block's columns of PB come back, on `n_slots` CUDA streams with their own device buffers. Only the cell
    masks (4 bytes a cell) and the slot buffers live on the device, whatever the size of X."""

    def __init__(self, sc, host, K, chunk_genes, n_slots, block=64):
        """sc: sorted_csr(X). host: host_arrays(sc, pinned), shared by every Streamer on the same data."""
        self.sc, self.K, self.block, self.pinned = sc, K, block, host["pinned"]
        self.G, self.D = sc["n_genes"], sc["n_donors"]
        self.chunks = gene_chunks(self.G, chunk_genes)
        ip = sc["indptr"]
        self.max_nnz = int(max(ip[g1] - ip[g0] for g0, g1 in self.chunks))
        self.h_indptr, self.h_col, self.h_val, self.h_out = host["indptr"], host["col"], host["val"], host["out"]
        pool = cp.get_default_memory_pool()
        before = pool.used_bytes()
        self.d_start = cp.asarray(sc["donor_start"])
        self.d_mask = cp.empty(int(sc["donor_start"][-1]), dtype=cp.uint32)
        cg = max(g1 - g0 for g0, g1 in self.chunks)
        self.slots = [dict(stream=cp.cuda.Stream(non_blocking=True),
                           indptr=cp.empty(cg + 1, cp.int64), col=cp.empty(self.max_nnz, cp.int32),
                           val=cp.empty(self.max_nnz, cp.float32), mval=cp.empty(self.max_nnz, cp.uint32),
                           seg=cp.empty(cg * self.D + 1, cp.int32), out=cp.empty((self.D * K, cg), cp.float32))
                      for _ in range(n_slots)]
        gpu.sync()
        self.device_bytes = int(pool.used_bytes() - before)
        self.host_bytes = int(self.h_indptr.nbytes + self.h_col.nbytes + self.h_val.nbytes)

    def run(self, mask, timeline=False):
        """mask: sorted-cell group masks (NumPy uint32). Returns the unnormalised PB on the host (a view of the
        pinned output buffer) and, with timeline=True, per-block event times in ms from the start."""
        self.d_mask.set(mask)
        gpu.sync()
        t0 = cp.cuda.Event()
        t0.record(self.slots[0]["stream"])
        events = []
        D, K = self.D, self.K
        for i, (g0, g1) in enumerate(self.chunks):
            s = self.slots[i % len(self.slots)]
            st = s["stream"]
            a, b = int(self.h_indptr[g0]), int(self.h_indptr[g1])
            n, rows = b - a, g1 - g0
            ev = [cp.cuda.Event() for _ in range(4)] if timeline else None
            with st:
                if timeline:
                    ev[0].record(st)
                s["indptr"][:rows + 1].set(self.h_indptr[g0:g1 + 1], stream=st)
                s["col"][:n].set(self.h_col[a:b], stream=st)
                s["val"][:n].set(self.h_val[a:b], stream=st)
                if timeline:
                    ev[1].record(st)
                _seg((_grid(rows * D + 1, 256),), (256,), (s["indptr"], s["col"], self.d_start, s["seg"],
                                                           np.int32(rows), np.int32(D)))
                _mval((_grid(max(n, 1), 256),), (256,), (s["col"], self.d_mask, s["mval"], np.int32(n)))
                _fm((_grid(rows * D, self.block // 32),), (self.block,),
                    (s["seg"], s["mval"], s["val"], s["out"], np.int32(rows), np.int32(D), np.int32(K)))
                if timeline:
                    ev[2].record(st)
                cp.cuda.runtime.memcpy2DAsync(self.h_out.ctypes.data + g0 * 4, self.G * 4, s["out"].data.ptr,
                                              rows * 4, rows * 4, D * K, cp.cuda.runtime.memcpyDeviceToHost,
                                              st.ptr)
                if timeline:
                    ev[3].record(st)
            if timeline:
                events.append((g0, g1, i % len(self.slots), ev))
        for s in self.slots:
            s["stream"].synchronize()
        if not timeline:
            return self.h_out, None
        tl = [dict(g0=g0, g1=g1, slot=sl, h2d=[cp.cuda.get_elapsed_time(t0, e[0]), cp.cuda.get_elapsed_time(t0, e[1])],
                   kernels=[cp.cuda.get_elapsed_time(t0, e[1]), cp.cuda.get_elapsed_time(t0, e[2])],
                   d2h=[cp.cuda.get_elapsed_time(t0, e[2]), cp.cuda.get_elapsed_time(t0, e[3])])
              for g0, g1, sl, e in events]
        return self.h_out, tl


def h2d_bandwidth(nbytes=256 << 20, pinned=True, repeats=5):
    """GB/s of one large host-to-device copy, pinned or pageable."""
    h = cupyx.empty_pinned(nbytes, np.uint8) if pinned else np.empty(nbytes, np.uint8)
    h[...] = 1
    d = cp.empty(nbytes, cp.uint8)
    ts = gpu.time_samples(lambda: d.set(h), repeats=repeats)
    return nbytes / (np.median(ts) * 1e-3) / 1e9


# ---------------------------------------------------------------------------------------------------------
# Tensor cores
# ---------------------------------------------------------------------------------------------------------

def abits(mask):
    """The 0/1 group matrix as half, (cells + 32) x 32, cell-major, for pb_tc2. Built once per pseudo-bulk set."""
    n = int(mask.size)
    out = cp.empty((n + 32) * 32, dtype=cp.float16)
    _abits((_grid((n + 32) * 32, 256),), (256,), (mask, out, np.int32(n)))
    return out


def tc_kernel(which, seg_ptr, col, val, mask, donor_start, n_genes, n_donors, K, scale=1.0, block=128,
              normalise=True, ab=None):
    """which = "tc" / "tc2" (WMMA) or "dense" / "dense2" (the same tiles on CUDA cores). Arrays on the device,
    IR2 layout. tc2 takes ab = abits(mask) instead of mask."""
    warps = block // 32
    tasks = _grid(n_genes, 32) * n_donors
    PB = cp.empty((n_donors * K, n_genes), dtype=cp.float32)
    if which == "tc2":
        _tc2((_grid(tasks, warps),), (block,), (seg_ptr, col, val, ab, donor_start, PB, np.int32(n_genes),
                                                 np.int32(n_donors), np.int32(K), np.float32(scale)),
             shared_mem=warps * 2 * 32 * 32 * 2)
    elif which == "dense2":
        _dense2((_grid(tasks, warps),), (block,), (seg_ptr, col, val, mask, donor_start, PB, np.int32(n_genes),
                                                   np.int32(n_donors), np.int32(K)),
                shared_mem=warps * DENSE_TILE_BYTES)
    elif which == "tc":
        _tc((_grid(tasks, warps),), (block,), (seg_ptr, col, val, mask, donor_start, PB, np.int32(n_genes),
                                               np.int32(n_donors), np.int32(K), np.float32(scale)),
            shared_mem=warps * TC_TILE_BYTES)
    else:
        _dense((_grid(tasks, warps),), (block,), (seg_ptr, col, val, mask, donor_start, PB, np.int32(n_genes),
                                                  np.int32(n_donors), np.int32(K)),
               shared_mem=warps * DENSE_TILE_BYTES)
    return gpu._normalise(PB) if normalise else PB
