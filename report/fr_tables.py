"""Tables and figures of the Final Report, from report/data/fr_results.json.

    python report/fr_tables.py      # writes report/generated/fr_tables.tex and figures/fr_*.pdf
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RES = HERE / "data" / "fr_results.json"
OUT = HERE / "generated" / "fr_tables.tex"
FIG = HERE / "figures"
KN = {"gather": "gather (IR1)", "gather_fm": "gather\\_fm (IR2)", "dense": "dense v1 (CUDA cores)", "tc": "tc v1 (tensor cores)",
      "dense2": "dense v2 (CUDA cores)", "tc2": "tc v2 (tensor cores)"}


def med(x):
    return float(np.median(np.ravel(x)))


def f(x, d=2):
    return f"{x:,.{d}f}"


def mb(b):
    return f"{b / 2**20:,.0f}"


def ncu_val(k, *names):
    for n in names:
        if n in k:
            try:
                return float(k[n]["value"].replace(",", ""))
            except ValueError:
                return None
    return None


def tc_table(r, L):
    T = r["tc"]
    sizes = [s for s in ("small", "medium", "large") if s in T]
    L += [r"\begin{table}[t]", r"\caption{Kernel time (ms, CUDA-event median of three trials of ten launches, unnormalised sums, so the "
          r"row scaling to $10^6$ is excluded for every kernel). Below the line, ratios of times: dense v1 / tc v1 is "
          r"how many times faster the tensor-core kernel is than its CUDA-core twin, and tc v1 / gather\_fm how many "
          r"times slower it is than the fused sparse kernel. Max rel.\ err: largest relative error against the float64 reference, over all six kernels.}",
          r"\label{tab:tc}", r"\small", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{@{}l" + "r" * len(sizes) + "@{}}", r"\toprule",
          "Kernel & " + " & ".join(f"{s} ({T[s]['nnz'] / 1e6:.1f} M)" for s in sizes) + r" \\", r"\midrule"]
    for k in ("gather", "gather_fm", "dense", "tc", "dense2", "tc2"):
        L.append(KN[k] + " & " + " & ".join(f(med(T[s][k]["ms"]), 3) if "ms" in T[s].get(k, {}) else "--"
                                            for s in sizes) + r" \\")
    L.append(r"\midrule")
    L.append(r"dense v1 / tc v1 & " + " & ".join(f"{med(T[s]['dense']['ms']) / med(T[s]['tc']['ms']):.2f}$\\times$"
                                                  for s in sizes) + r" \\")
    L.append(r"tc v1 / gather\_fm & " + " & ".join(f"{med(T[s]['tc']['ms']) / med(T[s]['gather_fm']['ms']):.2f}$\\times$"
                                                for s in sizes) + r" \\")
    errs = [T[s][k]["max_rel_err"] for s in sizes for k in KN if "max_rel_err" in T[s].get(k, {})]
    L.append(r"Max rel.\ err & \multicolumn{" + str(len(sizes)) + "}{r}{" + f"{max(errs):.1e}" + r"} \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]


def density_fig(r):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = r["density"]
    xs = sorted(D, key=float)
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    style = {"gather_fm": ("C0", "o"), "dense": ("C1", "s"), "tc": ("C3", "^"), "gather": ("C7", "x"), "tc2": ("C4", "v")}
    for k in ("gather", "gather_fm", "dense", "tc", "tc2"):
        pts = [(float(x) * 100, med(D[x][k]["ms"])) for x in xs if "ms" in D[x].get(k, {})]
        if pts:
            ax.plot(*zip(*pts), marker=style[k][1], color=style[k][0], label=KN[k].replace("\\_", "_"), lw=1.2, ms=4)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([float(x) * 100 for x in xs])
    ax.set_xticklabels([f"{float(x) * 100:g}" for x in xs])
    ax.set_xlabel("density of X (% nonzero)")
    ax.set_ylabel("kernel ms (log)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3))
    fig.tight_layout()
    fig.savefig(FIG / "fr_density.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def density_table(r, L):
    D = r["density"]
    xs = sorted(D, key=float)
    L += [r"\begin{table}[t]", r"\caption{Density sweep on the medium shape (4,000 genes by 50,000 cells). "
          r"Kernel ms. Best twin: the faster of the two CUDA-core twins (dense v1, dense v2) at that density. "
          r"twin/tc: how many times faster the tensor-core kernel is than it. tc/fm: how many times slower it is "
          r"than the fused sparse kernel.}", r"\label{tab:density}",
          r"\small", r"\begin{tabular}{@{}rrrrrrr@{}}", r"\toprule",
          r"Density & nnz (M) & gather\_fm & best twin & tc v1 & twin/tc & tc/fm \\", r"\midrule"]
    for x in xs:
        d = D[x]
        row = [f"{float(x) * 100:g}\\%", f"{d['nnz'] / 1e6:.1f}"]
        twin = min(med(d[k]["ms"]) for k in ("dense", "dense2") if "ms" in d.get(k, {}))
        row += [f(med(d["gather_fm"]["ms"]), 3), f(twin, 3), f(med(d["tc"]["ms"]), 3)]
        row.append(f"{twin / med(d['tc']['ms']):.2f}$\\times$")
        row.append(f"{med(d['tc']['ms']) / med(d['gather_fm']['ms']):.2f}$\\times$")
        L.append(" & ".join(row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]


def stream_table(r, L):
    S = r["stream"]
    sizes = [s for s in ("medium", "large", "xl") if s in S]
    L += [r"\begin{table*}[t]", r"\caption{The streamed pipeline: time from the cell masks on the host to PB on the host "
          r"(ms, median of three runs), and the device memory it allocates. One-shot sends every gene in one block. "
          r"Bound: the input bytes over the measured pinned host-to-device bandwidth. Every configuration produced "
          r"bit-identical output.}", r"\label{tab:stream}", r"\small",
          r"\begin{tabular}{@{}llr" + "rr" * len(sizes) + "@{}}", r"\toprule",
          r"Mode & Host memory & Blocks$\times$streams & " + " & ".join(
              rf"\multicolumn{{2}}{{c}}{{{s} ({S[s]['nnz'] / 1e6:.0f} M nnz, {S[s]['host_bytes'] / 2**30:.2f} GiB)}}"
              for s in sizes) + r" \\",
          " & & & " + " & ".join("ms & device MiB" for _ in sizes) + r" \\", r"\midrule"]

    def cfg(s, label, n, slots, pinned):
        for c in S[s]["configs"]:
            if c["label"] == label and c["slots"] == slots and c["pinned"] == pinned and (label == "one-shot" or c["n_chunks"] == n or
                                                                                          abs(c["n_chunks"] - n) <= 0.05 * n):
                return c
        return None
    rows = [("one-shot", 1, 1, False), ("one-shot", 1, 1, True)]
    rows += [("stream", n, s, True) for n in (8, 32, 128) for s in (1, 2, 3)]
    for label, n, slots, pinned in rows:
        cells = []
        for s in sizes:
            c = cfg(s, label, n, slots, pinned)
            if c is None or "ms" not in c:
                cells += ["--", "--"]
            else:
                cells += [f(med(c["ms"]), 1), mb(c["device_bytes"])]
        L.append(f"{label} & {'pinned' if pinned else 'pageable'} & {n}$\\times${slots} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    L.append(r"PCIe bound & & & " + " & ".join(f"{f(S[s]['pcie_bound_ms'], 1)} & " for s in sizes) + r" \\")
    L.append(r"Kernels alone & & & " + " & ".join(
        (f"{f(med(S[s]['resident_kernels_ms']), 1)} & " if "resident_kernels_ms" in S[s] else "-- & ") for s in sizes) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]


def timeline_fig(r, size="large"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = r["stream"].get(size)
    c = next((c for c in S["configs"] if "timeline" in c), None) if S else None
    if not c:
        return False
    tl = c["timeline"]
    fig, ax = plt.subplots(figsize=(7.0, 1.7))
    colors = {"h2d": "#4C72B0", "kernels": "#DD8452", "d2h": "#55A868"}
    for b in tl:
        for k, col in colors.items():
            a, e = b[k]
            ax.broken_barh([(a, max(e - a, 0.02))], (b["slot"] - 0.38, 0.76), color=col, lw=0)
    ax.set_yticks(range(c["slots"]))
    ax.set_yticklabels([f"stream {i}" for i in range(c["slots"])])
    ax.set_xlabel("ms from the first copy")
    ax.set_xlim(0, max(b["d2h"][1] for b in tl) * 1.01)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=v, label={"h2d": "host to device", "kernels": "layout + kernel",
                                             "d2h": "device to host"}[k]) for k, v in colors.items()],
              ncol=3, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.32))
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "fr_timeline.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return True


def ncu_table(r, L):
    N = r.get("ncu", {})
    K = N.get("kernels") or {}
    names = [k for k in ("pb_gather_fm", "pb_dense", "pb_tc", "pb_dense2", "pb_tc2") if k in K]
    if not names:
        return
    T = N.get("tensor") or {}
    rows = [("Duration ($\\mu$s, 600 MHz)", ("gpu__time_duration.sum", "Duration"), 0),
            ("SM throughput (\\%)", ("sm__throughput.avg.pct_of_peak_sustained_elapsed", "Compute (SM) Throughput"), 1),
            ("DRAM throughput (\\%)", ("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
                                      "DRAM Throughput", "Memory Throughput"), 1),
            ("L1/TEX throughput (\\%)", ("l1tex__throughput.avg.pct_of_peak_sustained_active", "L1/TEX Cache Throughput"), 1),
            ("Instructions (M)", ("smsp__inst_executed.sum",), -6),
            ("Warp cycles per instr.", ("smsp__average_warp_latency_per_inst_issued.ratio", "Warp Cycles Per Issued Instruction"), 1),
            ("Achieved occupancy (\\%)", ("sm__warps_active.avg.pct_of_peak_sustained_active", "Achieved Occupancy"), 1),
            ("Registers / thread", ("launch__registers_per_thread", "Registers Per Thread"), 0),
            ("Shared bank conflicts (M)", ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",), -6),
            ("DRAM bytes read (MB)", ("dram__bytes_read.sum",), -6)]
    L += [r"\begin{table}[t]", r"\caption{Nsight Compute, one launch of each kernel, medium instance. Nsight locks "
          r"the SM clock at 600 MHz.}", r"\label{tab:ncu}", r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
          r"\begin{tabular}{@{}l" + "r" * len(names) + "@{}}", r"\toprule",
          "Metric & " + " & ".join(n.replace("pb_", "").replace("_", "\\_") for n in names) + r" \\", r"\midrule"]
    for label, keys, d in rows:
        vals = []
        for n in names:
            v = ncu_val(K[n], *keys)
            if v is not None and d < 0:
                unit = K[n][next(k for k in keys if k in K[n])]["unit"] or ""
                scale = {"byte": 1e-6, "Kbyte": 1e-3, "Mbyte": 1, "Gbyte": 1e3}.get(unit, 1e-6) if "byte" in unit.lower() else 1e-6
                v = v * scale
                vals.append(f(v, 1))
            elif v is not None and "Duration" in label:
                unit = K[n][next(k for k in keys if k in K[n])]["unit"] or ""
                vals.append(f(v / 1e3 if unit in ("nsecond", "ns") else (v * 1e3 if unit in ("msecond", "ms") else v), 0))
            else:
                vals.append("--" if v is None else f(v, d if d > 0 else 0))
        L.append(label + " & " + " & ".join(vals) + r" \\")
    for label, m, sc in (("Tensor-pipe instructions (M)", "sm__inst_executed_pipe_tensor.sum", 1e-6),
                         ("Tensor pipe active (\\%)", "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active", 1)):
        if any(m in T.get(n, {}) for n in names):
            L.append(label + " & " + " & ".join(f((ncu_val(T[n], m) or 0) * sc, 1) if n in T else "--" for n in names)
                     + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]


def milestone_table(r, L):
    """One pseudo-bulk draw across the three milestones, medium and large, from the IR2 and FR results."""
    ir2 = json.loads((RES.parent / "ir2_results.json").read_text())["end_to_end"]
    S = r["stream"]
    sizes = [s for s in ("medium", "large") if s in ir2 and s in S]

    def best(s, label, slots=None):
        cs = [c for c in S[s]["configs"] if c.get("label") == label and c.get("pinned") and "ms" in c
              and (slots is None or c["slots"] == slots)]
        return min(cs, key=lambda c: med(c["ms"]))

    def e2e(s, k):
        # device part per repeat (total minus host), then medians: paired, so Host + Device need not equal Total
        r = ir2[s][k]
        dev = [t - h for t, h in zip(r["total_ms"], r["host_prep_ms"])]
        return (med(r["host_prep_ms"]), med(dev), med(r["total_ms"]))

    rows = [("scatter (IR1)", {s: e2e(s, "scatter") for s in sizes}),
            ("gather, host layout (IR1)", {s: e2e(s, "gather_ir1") for s in sizes}),
            ("gather\\_fm, GPU layout (IR2)", {s: e2e(s, "gather_fm_gpu_layout") for s in sizes}),
            ("one-shot, pinned (FR)", {s: (S[s]["mask_ms"], med(best(s, "one-shot")["ms"]), None, S[s]["prepare_X_ms"])
                                       for s in sizes}),
            ("streamed, 2 streams (FR)", {s: (S[s]["mask_ms"], med(best(s, "stream", 2)["ms"]), None, S[s]["prepare_X_ms"])
                                          for s in sizes})]
    rows = [(n, {s: (v[s] + (None,)) if len(v[s]) == 3 else v[s] for s in v}) for n, v in rows]
    L += [r"\begin{table*}[t]",
          r"\caption{One pseudo-bulk draw across the three milestones (ms, medians). Host: per-draw work on the host "
          r"(the IR1 layout build, the donor codes, or the cell masks). Device: everything after it, copies "
          r"included (for IR1 and IR2 the median of total minus host over five repeats, so the columns need not add "
          r"up). FR host and once times are single measurements. Once: work done once per dataset and reused by every draw. The IR1 and IR2 rows are IR2's "
          r"measurements (pageable host memory, row scaling included). The FR rows use pinned memory and leave the "
          r"row scaling out, so the comparison favours them by that one pass over the output.}",
          r"\label{tab:milestones}", r"\small",
          r"\begin{tabular}{@{}l" + "rrrr" * len(sizes) + "@{}}", r"\toprule",
          " & " + " & ".join(rf"\multicolumn{{4}}{{c}}{{{s}}}" for s in sizes) + r" \\",
          " ".join(rf"\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}" for i in range(len(sizes))),
          "Pipeline & " + " & ".join("Host & Device & Total & Once" for _ in sizes) + r" \\", r"\midrule"]
    for name, v in rows:
        cells = []
        for s in sizes:
            h, dv, tot, once = v[s]
            tot = h + dv if tot is None else tot
            cells += [f(h, 1), f(dv, 1), r"\textbf{" + f(tot, 1) + "}", f(once, 0) if once else "--"]
        L.append(name + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]


def main():
    r = json.loads(RES.read_text())
    if r["meta"]["backend"] != "cuda" and "--allow-fake" not in sys.argv:
        raise SystemExit("results not from a real GPU")
    L = ["% Generated by report/fr_tables.py from report/data/fr_results.json. Do not edit."]
    if r.get("tc"):
        tc_table(r, L)
    if r.get("density"):
        density_table(r, L)
        density_fig(r)
    if r.get("stream"):
        stream_table(r, L)
        timeline_fig(r)
        milestone_table(r, L)
    ncu_table(r, L)
    OUT.write_text("\n".join(L) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
