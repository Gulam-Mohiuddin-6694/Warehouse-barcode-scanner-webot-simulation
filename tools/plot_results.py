#!/usr/bin/env python3
"""results/summary_*.json -> results/benchmark.png + results/table.md"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
ORDER = ["naive_mcu", "p4_fullframe", "p4_roi", "ideal_gpu"]
COL = {"naive_mcu": "#c0392b", "p4_fullframe": "#e69f00", "p4_roi": "#0072b2", "ideal_gpu": "#7f7f7f"}
NAME = {"naive_mcu": "Naive MCU (33 FPS, 4 ms exp, full frame)",
        "p4_fullframe": "P4 100 FPS strobe, no ROI gating",
        "p4_roi": "P4 proposed (PPA + ROI gating + tracking)",
        "ideal_gpu": "x86/GPU smart-camera reference"}


def main():
    rows = [json.load(open(f)) for f in glob.glob(os.path.join(RES, "summary_*.json"))]
    if not rows:
        print("no results yet"); return
    by = {}
    for r in rows:
        by.setdefault(r["mode"], []).append(r)
    for m in by:
        by[m].sort(key=lambda r: r["speed_mps"])
    modes = [m for m in ORDER if m in by] + [m for m in by if m not in ORDER]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for m in modes:
        rs = by[m]
        sp = [r["speed_mps"] for r in rs]
        kw = dict(marker="o", color=COL.get(m), label=NAME.get(m, m), lw=2)
        ax[0].plot(sp, [100 * (r["read_rate"] or 0) for r in rs], **kw)
        ax[1].plot(sp, [r["decode_latency_ms_p95"] for r in rs], **kw)
        ax[2].plot(sp, [100 * max(r["cpu_load_core0"], r["cpu_load_core1"]) for r in rs], **kw)
    ax[0].set(title="Read rate (items with a correct EAN-13 read)", xlabel="belt speed (m/s)", ylabel="%", ylim=(0, 105))
    ax[1].set(title="Decode latency p95 (capture -> result)", xlabel="belt speed (m/s)", ylabel="ms")
    ax[2].set(title="Busiest-core load (modelled, 400 MHz)", xlabel="belt speed (m/s)", ylabel="%")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "benchmark.png"), dpi=130)

    keys = ["mode", "speed_mps", "fps", "exposure_ms", "items", "read_rate", "no_reads", "misreads",
            "max_blur_px", "frames_dropped_compute", "pixel_reduction_vs_fullframe",
            "decode_latency_ms_p95", "cpu_load_core0", "cpu_load_core1", "items_per_min"]
    with open(os.path.join(RES, "table.md"), "w") as f:
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for m in modes:
            for r in by[m]:
                f.write("| " + " | ".join(str(r.get(k)) for k in keys) + " |\n")
    print("wrote results/benchmark.png and results/table.md")


if __name__ == "__main__":
    main()
