"""For Nsight Compute: pb_gather_fm, pb_dense, pb_tc, pb_dense2 and pb_tc2 launched once each on one input
(python -m bench.fr_profile_target)."""
import argparse

from bench.ir1 import SIZES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="medium", choices=sorted(SIZES))
    a = ap.parse_args()

    import cupy as cp
    import numpy as np
    from bench.fr import problem
    from pbulk import gpu, gpu_fr
    from pbulk.fr import tc_scale
    from pbulk.layout import build_donor_layout, fused_arrays
    X, S, subject, K = problem(SIZES[a.size])
    G, D = X.shape[0], S.shape[0] // K
    lay = build_donor_layout(X, S, subject, K)
    d = {k: cp.asarray(lay[k]) for k in ("seg_ptr", "col", "val", "mask")}
    start = cp.asarray(np.concatenate([[0], np.cumsum(lay["donor_cells"])]).astype(np.int32))
    fm = [cp.asarray(x) for x in fused_arrays(lay)]
    gpu.variant_kernel("gather_fm", fm, G, D, K, block=64)
    gpu_fr.tc_kernel("dense", d["seg_ptr"], d["col"], d["val"], d["mask"], start, G, D, K)
    gpu_fr.tc_kernel("tc", d["seg_ptr"], d["col"], d["val"], d["mask"], start, G, D, K, scale=tc_scale(lay["val"]))
    gpu_fr.tc_kernel("dense2", d["seg_ptr"], d["col"], d["val"], d["mask"], start, G, D, K)
    ab = gpu_fr.abits(d["mask"])
    gpu_fr.tc_kernel("tc2", d["seg_ptr"], d["col"], d["val"], None, start, G, D, K, scale=tc_scale(lay["val"]), ab=ab)
    gpu.sync()
    print("profile target done")
