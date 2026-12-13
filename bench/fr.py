"""Every Final Report experiment in one run, on a real GPU (Colab T4). Writes one JSON, saved after each stage.

    python -m bench.fr --out results/fr_results.json

Stages:
  tc       tensor cores: pb_tc (WMMA) vs pb_dense (same tiles on CUDA cores) vs pb_gather_fm (IR2's best,
           sparse, CUDA cores) vs pb_gather (IR1), on small / medium / large and a density sweep
  stream   the out-of-core pipeline: blocks of genes on 1 to 3 CUDA streams vs one-shot, pinned vs pageable,
           device memory used, a per-block timeline, on medium, large and the real-shape xl
  ncu      Nsight Compute on medium for the five kernels, plus tensor-pipe counters
  verify   strict correctness, no timings: outputs pre-filled with NaN so an unwritten entry fails
"""
import argparse
import datetime as dt
import gc
import hashlib
import json
import pathlib
import subprocess
import sys
import time
import traceback

import numpy as np

from bench import profiling
from bench.ir1 import SIZES, environment, reference64
from bench.ir2 import NCU_METRICS, NCU_SECTIONS, med, normalised64, parse_ncu
from pbulk.fr import sorted_csr, sorted_mask, tc_scale
from pbulk.layout import build_donor_layout, fused_arrays, gather_arrays
from pbulk.reference import make_selection
from pbulk.synthetic import make_synthetic

ROOT = pathlib.Path(__file__).resolve().parent.parent
XL = dict(genes=14378, cells=241924, donors=30, K=30, density=0.04)   # the real dataset's shape
DENSITIES = (0.02, 0.04, 0.08, 0.16, 0.32)


def now():
    return time.perf_counter()


def problem(cfg, density=0.08, seed=0):
    X, meta = make_synthetic(cfg["genes"], cfg["cells"], cfg["donors"], density=cfg.get("density", density), seed=seed)
    subject = meta["SubjectName"].values
    S, _, _ = make_selection(subject, K=cfg["K"])
    return X, S, subject, cfg["K"]


def max_rel(out, ref):
    """Largest relative error over the nonzero reference entries, and whether zero entries stayed zero."""
    out, ref = np.asarray(out, np.float64), np.asarray(ref, np.float64)
    nz = ref != 0
    return float(np.max(np.abs(out - ref)[nz] / np.abs(ref)[nz])) if nz.any() else 0.0, bool(np.all(out[~nz] == 0))


# ---------------------------------------------------------------------------------------------------------
# tensor cores
# ---------------------------------------------------------------------------------------------------------

def tc_size(name, cfg, trials, density=None):
    import cupy as cp
    from pbulk import gpu, gpu_fr
    X, S, subject, K = problem(cfg, density=density or 0.08)
    G, D = X.shape[0], S.shape[0] // K
    res = dict(size=name, **cfg, density=density or cfg.get("density", 0.08), nnz=int(X.nnz),
               dense_elements=int(G) * int(X.shape[1]), trials=trials)
    print(f"[tc {name}] X {X.shape} nnz={X.nnz:,}", flush=True)
    ref = reference64(X, S)
    lay = build_donor_layout(X, S, subject, K)
    sc_start = np.concatenate([[0], np.cumsum(lay["donor_cells"])]).astype(np.int32)
    d = {k: cp.asarray(lay[k]) for k in ("seg_ptr", "col", "val", "mask")}
    d_start = cp.asarray(sc_start)
    fm = [cp.asarray(a) for a in fused_arrays(lay)]
    base = [cp.asarray(a) for a in gather_arrays(lay)]
    scale = tc_scale(lay["val"])
    res["tc_scale"] = scale
    ab = gpu_fr.abits(d["mask"])
    res["abits_ms"] = gpu.time_samples(lambda: gpu_fr.abits(d["mask"]), repeats=10)
    res["fm_prep_ms"] = gpu.time_samples(lambda: fused_arrays(d), repeats=10)
    runs = {
        "gather": lambda nrm=False: gpu.gather_kernel(base, G, D, K, normalise=nrm),
        "gather_fm": lambda nrm=False: gpu.variant_kernel("gather_fm", fm, G, D, K, block=64, normalise=nrm),
        "dense": lambda nrm=False: gpu_fr.tc_kernel("dense", d["seg_ptr"], d["col"], d["val"], d["mask"], d_start,
                                                    G, D, K, normalise=nrm),
        "tc": lambda nrm=False: gpu_fr.tc_kernel("tc", d["seg_ptr"], d["col"], d["val"], d["mask"], d_start,
                                                 G, D, K, scale=scale, normalise=nrm),
        "dense2": lambda nrm=False: gpu_fr.tc_kernel("dense2", d["seg_ptr"], d["col"], d["val"], d["mask"], d_start,
                                                     G, D, K, normalise=nrm),
        "tc2": lambda nrm=False: gpu_fr.tc_kernel("tc2", d["seg_ptr"], d["col"], d["val"], None, d_start,
                                                  G, D, K, scale=scale, normalise=nrm, ab=ab),
    }
    ref_n = normalised64(ref)
    for k, fn in runs.items():
        try:
            out = cp.asnumpy(fn())
            err, zeros = max_rel(out, ref)
            res[k] = dict(max_rel_err=err, zeros_ok=zeros,
                          normalised_rel_err=float(np.max(np.abs(normalised64(out) - ref_n) / (np.abs(ref_n) + 1e-3))),
                          ms=[med(gpu.time_samples(fn, repeats=10)) for _ in range(trials)])
            print(f"[tc {name}] {k:10s} {med(res[k]['ms']):8.3f} ms  rel err {err:.2e}", flush=True)
        except Exception:  # noqa: BLE001
            res[k] = dict(error=traceback.format_exc()[-2500:])
            print(res[k]["error"], flush=True)
    del d, fm, base, d_start, ab
    gpu.free()
    return res


# ---------------------------------------------------------------------------------------------------------
# streams
# ---------------------------------------------------------------------------------------------------------

def stream_size(name, cfg, trials, check_ref=True, ref_genes=64):
    import cupy as cp
    from pbulk import gpu, gpu_fr
    t = now(); X, S, subject, K = problem(cfg); gen_ms = (now() - t) * 1e3
    G = X.shape[0]
    res = dict(size=name, **cfg, nnz=int(X.nnz), generate_ms=gen_ms, trials=trials, configs=[])
    print(f"[stream {name}] X {X.shape} nnz={X.nnz:,}", flush=True)
    t = now(); sc = sorted_csr(X, subject); res["prepare_X_ms"] = (now() - t) * 1e3      # one time per dataset
    t = now(); mask = sorted_mask(S, K, sc["perm"]); res["mask_ms"] = (now() - t) * 1e3   # per pseudo-bulk set
    # float64 reference: all genes when small enough, else a random sample of genes
    rng = np.random.default_rng(7)
    genes = np.arange(G) if not ref_genes else np.sort(rng.choice(G, min(ref_genes, G), replace=False))
    Xg = X.tocsr()[genes]
    ref = (S.astype(np.float64) @ Xg.T.tocsr().astype(np.float64)).toarray()
    res["ref_genes"] = int(genes.size)
    del X, Xg
    gc.collect()
    host = {True: gpu_fr.host_arrays(sc, K, pinned=True)}
    res["host_bytes"] = int(sum(host[True][k].nbytes for k in ("indptr", "col", "val")))
    res["h2d_gbps_pinned"] = gpu_fr.h2d_bandwidth(pinned=True)
    res["h2d_gbps_pageable"] = gpu_fr.h2d_bandwidth(pinned=False)
    res["pcie_bound_ms"] = res["host_bytes"] / (res["h2d_gbps_pinned"] * 1e9) * 1e3
    first = None
    configs = [("one-shot", 1, 1, False), ("one-shot", 1, 1, True)]
    configs += [("stream", n, s, True) for n in (8, 32, 128) for s in (1, 2, 3)]
    for label, n_chunks, slots, pinned in configs:
        try:
            if pinned not in host:
                host[pinned] = gpu_fr.host_arrays(sc, K, pinned=pinned)
            st = gpu_fr.Streamer(sc, host[pinned], K, chunk_genes=-(-G // n_chunks), n_slots=slots)
            st.run(mask)                     # warm-up
            ms = []
            for _ in range(trials):
                t = now(); out, _ = st.run(mask); ms.append((now() - t) * 1e3)
            out = np.array(out)
            if first is None:
                first = out
            err, zeros = max_rel(out[:, genes], ref)
            c = dict(label=label, n_chunks=len(st.chunks), slots=slots, pinned=pinned, ms=ms,
                     device_bytes=st.device_bytes, max_rel_err=err, zeros_ok=zeros,
                     identical_to_first=bool(np.array_equal(out, first)))
            if label == "stream" and n_chunks == 32 and slots == 3:
                c["timeline"] = st.run(mask, timeline=True)[1]
            res["configs"].append(c)
            print(f"[stream {name}] {label:8s} chunks {len(st.chunks):4d} slots {slots} pinned {pinned!s:5s} "
                  f"{med(ms):8.1f} ms  dev {st.device_bytes / 2**20:7.1f} MB  err {err:.1e}", flush=True)
            del st, out
            gpu.free()
        except Exception:  # noqa: BLE001
            res["configs"].append(dict(label=label, n_chunks=n_chunks, slots=slots, pinned=pinned,
                                       error=traceback.format_exc()[-2500:]))
            print(res["configs"][-1]["error"], flush=True)
            gpu.free()
    # resident kernel alone, for comparison: the same three device steps on all genes at once
    try:
        st = gpu_fr.Streamer(sc, host[True], K, chunk_genes=G, n_slots=1)
        st.run(mask)
        res["resident_kernels_ms"] = resident_ms(st, mask)
        del st
    except Exception:  # noqa: BLE001
        res["resident_error"] = traceback.format_exc()[-2000:]
    del host
    gpu.free()
    gc.collect()
    return res


# ---------------------------------------------------------------------------------------------------------
# strict correctness: every output entry must be written (no timings)
# ---------------------------------------------------------------------------------------------------------

def _complete(out, ref):
    out = np.asarray(out)
    err, zeros = max_rel(out, ref) if np.isfinite(out).all() else (float("nan"), False)
    return dict(all_finite=bool(np.isfinite(out).all()), max_rel_err=err, zeros_ok=zeros)


def tc_verify(name, cfg, density=None):
    """Each kernel's output buffer is pre-filled with NaN, so an entry the kernel never writes fails the check
    instead of showing the previous kernel's values. poisoned says the kernel really received that buffer."""
    import cupy as cp
    from pbulk import gpu, gpu_fr
    X, S, subject, K = problem(cfg, density=density or 0.08)
    G, D = X.shape[0], S.shape[0] // K
    ref = reference64(X, S)
    lay = build_donor_layout(X, S, subject, K)
    sc_start = np.concatenate([[0], np.cumsum(lay["donor_cells"])]).astype(np.int32)
    d = {k: cp.asarray(lay[k]) for k in ("seg_ptr", "col", "val", "mask")}
    d_start = cp.asarray(sc_start)
    fm = [cp.asarray(a) for a in fused_arrays(lay)]
    base = [cp.asarray(a) for a in gather_arrays(lay)]
    scale = tc_scale(lay["val"])
    ab = gpu_fr.abits(d["mask"])
    runs = {
        "gather": lambda: gpu.gather_kernel(base, G, D, K, normalise=False),
        "gather_fm": lambda: gpu.variant_kernel("gather_fm", fm, G, D, K, block=64, normalise=False),
        "dense": lambda: gpu_fr.tc_kernel("dense", d["seg_ptr"], d["col"], d["val"], d["mask"], d_start, G, D, K,
                                          normalise=False),
        "tc": lambda: gpu_fr.tc_kernel("tc", d["seg_ptr"], d["col"], d["val"], d["mask"], d_start, G, D, K,
                                       scale=scale, normalise=False),
        "dense2": lambda: gpu_fr.tc_kernel("dense2", d["seg_ptr"], d["col"], d["val"], d["mask"], d_start, G, D, K,
                                           normalise=False),
        "tc2": lambda: gpu_fr.tc_kernel("tc2", d["seg_ptr"], d["col"], d["val"], None, d_start, G, D, K,
                                        scale=scale, normalise=False, ab=ab),
    }
    res = dict(size=name, density=density or cfg.get("density", 0.08), nnz=int(X.nnz))
    pool = cp.get_default_memory_pool()
    for k, fn in runs.items():
        try:
            o = fn(); n = o.nbytes; cp.cuda.Device().synchronize(); del o
            pool.free_all_blocks()
            poison = cp.full(n // 4, cp.nan, dtype=cp.float32); ptr = poison.data.ptr
            cp.cuda.Device().synchronize(); del poison
            o = fn(); hit = o.data.ptr == ptr
            res[k] = dict(poisoned=bool(hit), **_complete(cp.asnumpy(o), ref))
            del o
            print(f"[verify {name}] {k:10s} {res[k]}", flush=True)
        except Exception:  # noqa: BLE001
            res[k] = dict(error=traceback.format_exc()[-2500:])
            print(res[k]["error"], flush=True)
    del d, fm, base, d_start, ab
    gpu.free()
    return res


def stream_verify(name, cfg, ref_genes=0):
    """Every streamed configuration with the host output pre-filled with NaN before the checked run: all
    genes must come back finite, equal to the one-shot output bit for bit, and match float64."""
    from pbulk import gpu, gpu_fr
    X, S, subject, K = problem(cfg)
    G = X.shape[0]
    sc = sorted_csr(X, subject)
    mask = sorted_mask(S, K, sc["perm"])
    rng = np.random.default_rng(7)
    genes = np.arange(G) if not ref_genes else np.sort(rng.choice(G, min(ref_genes, G), replace=False))
    Xg = X.tocsr()[genes]
    ref = (S.astype(np.float64) @ Xg.T.tocsr().astype(np.float64)).toarray()
    del X, Xg
    gc.collect()
    res = dict(size=name, ref_genes=int(genes.size), genes=int(G), configs=[])
    host, first = {}, None
    configs = [("one-shot", 1, 1, False), ("one-shot", 1, 1, True)]
    configs += [("stream", n, s, True) for n in (8, 32, 128) for s in (1, 2, 3)]
    for label, n_chunks, slots, pinned in configs:
        try:
            if pinned not in host:
                host[pinned] = gpu_fr.host_arrays(sc, K, pinned=pinned)
            st = gpu_fr.Streamer(sc, host[pinned], K, chunk_genes=-(-G // n_chunks), n_slots=slots)
            st.run(mask)
            host[pinned]["out"].fill(np.nan)
            out, _ = st.run(mask)
            out = np.array(out)
            c = dict(label=label, n_chunks=len(st.chunks), slots=slots, pinned=pinned,
                     all_finite=bool(np.isfinite(out).all()))
            c.update({k: v for k, v in _complete(out[:, genes], ref).items() if k != "all_finite"})
            if first is None:
                first = out
            c["identical_to_first"] = bool(np.array_equal(out, first))
            res["configs"].append(c)
            print(f"[verify stream {name}] {c}", flush=True)
            del st, out
            gpu.free()
        except Exception:  # noqa: BLE001
            res["configs"].append(dict(label=label, n_chunks=n_chunks, slots=slots, pinned=pinned,
                                       error=traceback.format_exc()[-2500:]))
            print(res["configs"][-1]["error"], flush=True)
            gpu.free()
    del host
    gpu.free()
    gc.collect()
    return res


def resident_ms(st, mask):
    """Device-only time of chunk_seg + chunk_mval + pb_gather_fm with the data already on the device."""
    import cupy as cp
    from pbulk import gpu, gpu_fr
    s = st.slots[0]
    ip = st.h_indptr
    n, rows, D, K = int(ip[-1]), st.G, st.D, st.K
    s["indptr"][:rows + 1].set(ip)
    s["col"][:n].set(st.h_col)
    s["val"][:n].set(st.h_val)
    st.d_mask.set(mask)

    def once():
        gpu_fr._seg((gpu_fr._grid(rows * D + 1, 256),), (256,), (s["indptr"], s["col"], st.d_start, s["seg"],
                                                                   np.int32(rows), np.int32(D)))
        gpu_fr._mval((gpu_fr._grid(n, 256),), (256,), (s["col"], st.d_mask, s["mval"], np.int32(n)))
        gpu_fr._fm((gpu_fr._grid(rows * D, 2),), (64,), (s["seg"], s["mval"], s["val"], s["out"], np.int32(rows),
                                                         np.int32(D), np.int32(K)))
    return gpu.time_samples(once, repeats=10)


# ---------------------------------------------------------------------------------------------------------
# Nsight Compute
# ---------------------------------------------------------------------------------------------------------

def ncu_stage(size="medium"):
    ncu = profiling._find("ncu", profiling.NCU_PATHS)
    log = []
    if ncu is None:
        log.append(profiling._try_install_ncu())
        ncu = profiling._find("ncu", profiling.NCU_PATHS)
    if ncu is None:
        return {"available": False, "log": log}
    out = {"available": False, "tool": ncu, "size": size, "log": log}
    try:
        q = subprocess.run([ncu, "--query-metrics", "--chip", "tu104"], capture_output=True, text=True, timeout=120)
        names = [l.split()[0] for l in q.stdout.splitlines() if l.strip() and "tensor" in l.split()[0]]
        out["tensor_metric_names"] = names
    except Exception as e:  # noqa: BLE001
        names = []
        log.append(repr(e))
    target = [sys.executable, "-m", "bench.fr_profile_target", "--size", size]
    cmd = [ncu, "--csv", "--kernel-name", "regex:^pb_", "--launch-count", "5"]
    for s in NCU_SECTIONS:
        cmd += ["--section", s]
    cmd += ["--metrics", ",".join(NCU_METRICS)] + target
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=900, cwd=str(ROOT))
        out["kernels"] = parse_ncu(r.stdout)
        out["available"] = bool(out["kernels"])
        if not out["kernels"]:
            log.append((r.stdout + r.stderr)[-2000:])
    except Exception as e:  # noqa: BLE001
        log.append(repr(e))
    # tensor pipe counters, in their own run so an unknown name cannot spoil the main one
    want = [m for m in names if m.startswith(("sm__pipe_tensor", "sm__inst_executed_pipe_tensor",
                                              "smsp__inst_executed_pipe_tensor"))]
    sel = []
    for m in want:
        sel += [m + ".avg.pct_of_peak_sustained_active"] if m.startswith("sm__pipe") else [m + ".sum"]
    if sel:
        try:
            r = subprocess.run([ncu, "--csv", "--kernel-name", "regex:^pb_", "--launch-count", "5", "--metrics",
                                ",".join(sel)] + target, capture_output=True, text=True, timeout=600, cwd=str(ROOT))
            out["tensor"] = parse_ncu(r.stdout)
            if not out["tensor"]:
                log.append((r.stdout + r.stderr)[-2000:])
        except Exception as e:  # noqa: BLE001
            log.append(repr(e))
    return out


def resource_usage():
    """ptxas registers / shared / spills of the FR kernels (nvcc --resource-usage)."""
    import shutil
    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    try:
        r = subprocess.run([nvcc, "--resource-usage", "-arch=sm_75", "-std=c++14", "-c",
                            str(ROOT / "pbulk" / "kernels_fr.cu"), "-o", "/tmp/kfr.o"], capture_output=True,
                           text=True, timeout=300)
        return {"text": (r.stdout + r.stderr)[-6000:], "parsed": profiling.parse_resource_usage(r.stdout + r.stderr)}
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/fr_results.json")
    ap.add_argument("--stages", default="resources,tc,density,stream,xl,ncu")
    ap.add_argument("--trials", type=int, default=3)
    a = ap.parse_args(argv)
    from bench.backends import get
    from pbulk import gpu
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    r = {"schema": "fr-1", "meta": environment(get("cuda")), "errors": [], "tc": {}, "density": {}, "stream": {},
         "verify": {}}
    r["meta"]["kernels_fr_sha256"] = hashlib.sha256((ROOT / "pbulk" / "kernels_fr.cu").read_bytes()).hexdigest()

    def save():
        out.write_text(json.dumps(r, indent=1, default=float))

    def stage(key, sub, fn):
        try:
            r[key][sub] = fn()
        except Exception:  # noqa: BLE001
            r["errors"].append({"stage": f"{key}/{sub}", "trace": traceback.format_exc()[-3000:]})
            print(traceback.format_exc(), flush=True)
        save()
        gc.collect()
        gpu.free()

    st = set(a.stages.split(","))
    if "resources" in st:
        r["resource_usage"] = resource_usage()
        print(r["resource_usage"].get("text", "")[-1500:], flush=True)
        save()
    if "tc" in st:
        for name in ("small", "medium", "large"):
            stage("tc", name, lambda: tc_size(name, SIZES[name], a.trials))
    if "density" in st:
        for dens in DENSITIES:
            stage("density", str(dens), lambda: tc_size(f"medium@{dens}", SIZES["medium"], a.trials, density=dens))
    if "stream" in st:
        for name in ("medium", "large"):
            stage("stream", name, lambda: stream_size(name, SIZES[name], a.trials, ref_genes=0 if name == "medium" else 256))
    if "xl" in st:
        stage("stream", "xl", lambda: stream_size("xl", XL, a.trials, ref_genes=128))
    if "verify" in st:
        for name in ("small", "medium", "large"):
            stage("verify", f"tc/{name}", lambda: tc_verify(name, SIZES[name]))
        for dens in DENSITIES:
            stage("verify", f"tc/medium@{dens}", lambda: tc_verify(f"medium@{dens}", SIZES["medium"], density=dens))
        for name in ("medium", "large"):
            stage("verify", f"stream/{name}", lambda: stream_verify(name, SIZES[name]))
        stage("verify", "stream/xl", lambda: stream_verify("xl", XL, ref_genes=2048))
    if "ncu" in st:
        r["ncu"] = ncu_stage("medium")
        save()
    r["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    save()
    print("wrote", out, "errors:", len(r["errors"]), flush=True)


if __name__ == "__main__":
    main()
