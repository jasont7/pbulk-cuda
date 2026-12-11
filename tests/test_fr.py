"""Final Report: the streamed layout and the tensor-core algorithm, checked with their NumPy models."""
import numpy as np
import pytest

from bench.ir1 import make_case, reference64
from pbulk.fr import chunk_seg_model, gene_chunks, sorted_csr, sorted_mask, tc_model, tc_scale
from pbulk.layout import build_donor_layout, gather_model

CASES = [dict(genes=7, cells=300, donors=3, K=30, density=0.3, seed=1),
         dict(genes=40, cells=900, donors=5, K=32, density=0.1, seed=2),
         dict(genes=13, cells=200, donors=1, K=5, density=0.5, seed=3, ratio=(0.05, 0.95)),
         dict(genes=70, cells=500, donors=6, K=17, density=0.2, seed=5, lone_donor=True)]


def setup(case):
    X, S, subject = make_case(**case)
    K = case["K"]
    return X, S, K, build_donor_layout(X, S, subject, K), sorted_csr(X, subject)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("chunk", [1, 3, 32, 10_000])
def test_chunks_rebuild_the_ir2_layout(case, chunk):
    X, S, K, lay, sc = setup(case)
    assert np.array_equal(sc["col"], lay["col"]) and np.array_equal(sc["val"], lay["val"])
    assert np.array_equal(sorted_mask(S, K, sc["perm"]), lay["mask"])
    D = sc["n_donors"]
    parts = []
    for g0, g1 in gene_chunks(X.shape[0], chunk):
        seg = chunk_seg_model(sc["indptr"], sc["col"], sc["donor_start"], g0, g1)
        parts.append(seg[:-1] + sc["indptr"][g0])
        assert seg[-1] == sc["indptr"][g1] - sc["indptr"][g0]
    assert np.array_equal(np.concatenate(parts + [[sc["indptr"][-1]]]), lay["seg_ptr"])


@pytest.mark.parametrize("case", CASES)
def test_chunked_gather_equals_whole(case):
    X, S, K, lay, sc = setup(case)
    whole = gather_model(lay)
    D, G = sc["n_donors"], X.shape[0]
    out = np.zeros_like(whole)
    for g0, g1 in gene_chunks(G, 4):
        seg = chunk_seg_model(sc["indptr"], sc["col"], sc["donor_start"], g0, g1)
        a, b = sc["indptr"][g0], sc["indptr"][g1]
        sub = dict(seg_ptr=seg, col=sc["col"][a:b], val=sc["val"][a:b], mask=lay["mask"], n_genes=g1 - g0,
                   n_donors=D, K=K)
        out[:, g0:g1] = gather_model(sub)
    assert np.allclose(out, whole, rtol=1e-12, atol=0)


@pytest.mark.parametrize("case", CASES)
def test_tensor_core_split_keeps_fp32_precision(case):
    X, S, K, lay, sc = setup(case)
    ref = reference64(X, S)
    D = sc["n_donors"]
    scale = tc_scale(lay["val"])
    split = tc_model(lay["seg_ptr"], lay["col"], lay["val"], lay["mask"], sc["donor_start"], X.shape[0], K, scale)
    plain = tc_model(lay["seg_ptr"], lay["col"], lay["val"], lay["mask"], sc["donor_start"], X.shape[0], K, scale,
                     split=False)
    nz = ref != 0
    err = lambda o: np.max(np.abs(o - ref)[nz] / np.abs(ref)[nz])
    assert np.all(split[~nz] == 0)
    assert err(split) < 1e-5            # hi + lo: about FP32
    assert err(plain) > err(split)      # FP16 alone loses 3 decimal digits


def test_scale_keeps_values_in_fp16_range():
    v = np.array([3.0, 250_000.0, 0.5], dtype=np.float32)
    s = tc_scale(v)
    assert s == 2.0 ** np.floor(np.log2(16384 / 250_000))
    assert np.max(v * s) <= 16384 and np.isfinite(np.float16(v * s)).all()
