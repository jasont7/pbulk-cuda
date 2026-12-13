"""Writes notebooks/fr_colab.ipynb: the same code snapshot as the IR1 notebook, running bench/fr.py.

    python notebooks/build_fr_notebook.py
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import build_notebook as nb  # noqa: E402

OUT = nb.ROOT / "notebooks" / "fr_colab.ipynb"

INTRO = """# pbulk-cuda: Final Report experiments

**How to run:** Runtime > Change runtime type > **T4 GPU**, then Runtime > **Run all**. About 25 minutes.

Runs the unit tests, then `bench/fr.py`: the tensor-core kernel (WMMA) against the same tiles on CUDA cores and
IR2's best sparse kernel, a density sweep, the streamed out-of-core pipeline on medium, large and the real-shape
size, and Nsight Compute on medium. Writes `fr_results.json` and offers it as a download.
"""

HARNESS = """harness_code, _ = run([sys.executable, "-m", "bench.fr", "--out", RESULTS, *EXTRA_ARGS])
print("harness exit code", harness_code)
"""

SUMMARY = """import json
results = json.loads(RESULTS.read_text())
results["tests"] = {"pytest_exit": test_code, "summary": test_summary}
RESULTS.write_text(json.dumps(results, indent=1))
print("errors:", len(results["errors"]))
for e in results["errors"]:
    print(e["stage"]); print(e["trace"][-800:])
print("ncu available:", results.get("ncu", {}).get("available"))
"""


PRINT = """# The results file as gzip + base64 between markers, for copying out of the page if the download is blocked.
import base64, gzip
print("BEGIN_FR_RESULTS")
print(base64.b64encode(gzip.compress(RESULTS.read_bytes())).decode())
print("END_FR_RESULTS")
"""


def build(extra=None):
    snap = "# The code of the repository, packed by notebooks/build_notebook.py. Generated, do not edit.\n" \
           f'SNAPSHOT = "{nb.snapshot()}"\n'
    unpack = nb.UNPACK.replace("pbulk-cuda-ir1", "pbulk-cuda-fr").replace("ir1_results.json", "fr_results.json")
    cells = [nb.cell("markdown", INTRO), nb.cell("code", nb.CHECK_GPU), nb.cell("code", snap), nb.cell("code", unpack),
             nb.cell("code", nb.DEPS), nb.cell("code", nb.TESTS), nb.cell("code", HARNESS if not extra else HARNESS.replace("*EXTRA_ARGS]", "*EXTRA_ARGS, " + ", ".join(repr(a) for a in extra) + "]")), nb.cell("code", SUMMARY),
             nb.cell("code", PRINT), nb.cell("code", nb.DOWNLOAD)]
    for i, c in enumerate(cells):
        c["id"] = f"cell-{i}"
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                         "language_info": {"name": "python"}}}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=1) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
    # Run 2: the v2 tensor-core kernels, so only the kernel stages and Nsight (streams are from run 1).
    two = OUT.with_name("fr2_colab.ipynb")
    two.write_text(json.dumps(build(["--stages", "resources,tc,density,ncu"]), indent=1) + "\n")
    print(f"wrote {two}")
    # Run 3: strict correctness only (outputs pre-filled with NaN), after the independent review.
    three = OUT.with_name("fr3_colab.ipynb")
    three.write_text(json.dumps(build(["--stages", "resources,verify"]), indent=1) + "\n")
    print(f"wrote {three}")
