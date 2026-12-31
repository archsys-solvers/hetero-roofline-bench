#!/usr/bin/env python3
"""2x2 Statistical & Multivariate Showcase using real cluster CSV/JSON data.

Demonstrates the right HPC use case for each statistical chart type:
  (a) Scatter Plot : Comm overhead (%) vs. 3D Stencil throughput (trade-off correlation)
  (b) Bubble Chart : 4D Hybrid design space (Ranks x Bandwidth x Comm% size x Nodes color)
  (c) Boxplot+Strip: Hyperfine wall-time stability + PMU LLC cache-miss rate (2 -> 96 ranks)
  (d) Histogram    : Log-latency frequency distribution across 112 MPI_Allreduce runs
"""

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import hrb_style as S


def load_stencil(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            for k in ("nodes", "ranks", "threads", "total_cores", "nx", "ny", "nz"):
                r[k] = int(r[k])
            for k in ("comm_pct", "gcells_s", "eff_bw_gbs"):
                r[k] = float(r[k])
            rows.append(r)
    return rows


def load_hyperfine(json_path: Path):
    with json_path.open("r") as f:
        data = json.load(f)
    groups = []
    for entry in data["results"]:
        times = [m["time_wall_clock"]["value"] for m in entry["measurements"]]
        cm = entry["summary"].get("cache_misses", {}).get("mean", 0.0)
        cr = entry["summary"].get("cache_references", {}).get("mean", 1.0)
        miss_pct = (cm / cr * 100.0) if cr > 0 else 0.0
        short = entry["name"].split(" ")[0] + "r"
        groups.append({"label": short, "times": times, "miss_pct": miss_pct})
    return groups


def load_allreduce_latencies(csv_path: Path):
    intra, inter = [], []
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            lat = float(r["latency_us"])
            if r["placement"] == "intra_node":
                intra.append(lat)
            else:
                inter.append(lat)
    return intra, inter


def main():
    parser = argparse.ArgumentParser(description="Generate 2x2 statistical chart comparison from real HPC data.")
    parser.add_argument("--outdir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    stencil = load_stencil(root / "results/stencil3d_mpi_96c.csv")
    hf_groups = load_hyperfine(root / "results/mpi_allreduce_hyperfine.json")
    lat_intra, lat_inter = load_allreduce_latencies(root / "results/mpi_allreduce.csv")

    S.apply()

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.2))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # =========================================================================
    # (a) Scatter Plot: Comm Overhead (%) vs. Stencil Throughput (GCell/s)
    # =========================================================================
    n1 = [r for r in stencil if r["nodes"] == 1]
    n2_blk = [r for r in stencil if r["nodes"] == 2 and r["halo"] == "blocking"]
    n2_ovl = [r for r in stencil if r["nodes"] == 2 and r["halo"] == "overlap"]

    ax1.axvspan(0, 12, color=S.BAND_COOL, alpha=0.55, zorder=0)
    ax1.axvspan(30, 52, color=S.BAND_WARM, alpha=0.45, zorder=0)
    ax1.text(6.0, 18.1, "Sweet Spot\n(<12% comm)", ha="center", va="top",
             fontsize=7.8, fontweight="semibold", color=S.COOL_TEXT)
    ax1.text(41.0, 18.1, "Comm-Bound\n(>30% comm)", ha="center", va="top",
             fontsize=7.8, fontweight="semibold", color=S.WARM_TEXT)

    ax1.scatter([r["comm_pct"] for r in n1], [r["gcells_s"] for r in n1],
                s=58, marker="o", color=S.LAGOON, edgecolor="white", linewidth=0.8, zorder=4,
                label="1 node (48c)")
    ax1.scatter([r["comm_pct"] for r in n2_blk], [r["gcells_s"] for r in n2_blk],
                s=64, marker="s", color=S.AMBER, edgecolor="white", linewidth=0.8, zorder=4,
                label="2 nodes blocking (96c)")
    ax1.scatter([r["comm_pct"] for r in n2_ovl], [r["gcells_s"] for r in n2_ovl],
                s=72, marker="D", color=S.OCEAN, edgecolor="white", linewidth=0.8, zorder=5,
                label="2 nodes overlap (96c)")

    best = max(stencil, key=lambda r: r["gcells_s"])
    flat96 = [r for r in stencil if r["config_label"] == "2n_96r_x_1t" and r["halo"] == "blocking"][0]
    omp1n = [r for r in stencil if r["config_label"] == "1n_1r_x_48t"][0]

    ax1.annotate(
        f"Best: 4r x 24t ({best['gcells_s']:.2f} GCell/s)",
        xy=(best["comm_pct"], best["gcells_s"]),
        xytext=(17.5, 15.6),
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": S.OCEAN},
        fontsize=8.0,
        fontweight="semibold",
        color=S.COOL_TEXT,
    )
    ax1.annotate(
        f"Flat 96r ({flat96['gcells_s']:.2f}, {flat96['comm_pct']:.0f}% comm)",
        xy=(flat96["comm_pct"], flat96["gcells_s"]),
        xytext=(24.0, 7.6),
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": S.CLAY},
        fontsize=7.9,
        fontweight="semibold",
        color=S.WARM_TEXT,
    )
    ax1.annotate(
        "1n OpenMP (NUMA bound)",
        xy=(omp1n["comm_pct"], omp1n["gcells_s"]),
        xytext=(6.5, 3.6),
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "lw": 0.85, "color": S.INK_SOFT},
        fontsize=7.8,
        color=S.INK_SOFT,
    )

    ax1.set_xlim(-2, 52)
    ax1.set_ylim(2, 18.8)
    ax1.set_xlabel("MPI Halo Communication Overhead (% of step)")
    ax1.set_ylabel("Solver Throughput (GCell/s)")
    ax1.set_title("(a) Scatter Plot: Comm Overhead vs. Throughput", pad=10)
    ax1.grid(True)
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=S.GRID, framealpha=0.95, fontsize=8.0)

    # =========================================================================
    # (b) Bubble Chart: 4D Design Space (Ranks x BW x Bubble=Comm% x Nodes)
    # =========================================================================
    # Deduplicate to best halo per config_label on 512^3 + weak 4r x 24t for clean reading
    strong = [r for r in stencil if r["nz"] == 512]
    best_by_cfg = {}
    for r in strong:
        k = r["config_label"]
        if k not in best_by_cfg or r["eff_bw_gbs"] > best_by_cfg[k]["eff_bw_gbs"]:
            best_by_cfg[k] = r
    pts_b = list(best_by_cfg.values())

    for r in pts_b:
        # Bubble area proportional to communication overhead (min floor so 0% stays visible)
        area = 55.0 + 18.0 * r["comm_pct"]
        col = S.OCEAN if r["nodes"] == 2 and r["comm_pct"] < 20 else (S.CLAY if r["nodes"] == 2 else S.LAGOON)
        ax2.scatter(
            [r["ranks"]], [r["eff_bw_gbs"]],
            s=area, color=col, alpha=0.82, edgecolor=S.INK, linewidth=0.9, zorder=4,
        )

    # Direct clean labels for key bubbles (non-overlapping coordinates)
    label_offsets = {
        "1n_1r_x_48t": ("1n: 1r x 48t", (1.28, 63), "left"),
        "1n_2r_x_24t": ("1n: 2r x 24t", (1.65, 118), "right"),
        "1n_48r_x_1t": ("1n: 48r (32%)", (44.0, 92), "right"),
        "2n_2r_x_48t": ("2n: 2r x 48t", (2.45, 142), "left"),
        "2n_4r_x_24t": ("2n: 4r x 24t\n(240 GB/s, 10% comm)", (5.5, 244), "left"),
        "2n_8r_x_12t": ("2n: 8r (47% comm)", (12.2, 198), "left"),
        "2n_96r_x_1t": ("2n: 96r\n(35% comm)", (64.0, 168), "right"),
    }
    for k, (txt, pos, align) in label_offsets.items():
        if k not in best_by_cfg:
            continue
        r = best_by_cfg[k]
        col = S.COOL_TEXT if k == "2n_4r_x_24t" else (S.WARM_TEXT if r["comm_pct"] >= 30 else S.INK_SOFT)
        fw = "semibold" if k in ("2n_4r_x_24t", "2n_96r_x_1t", "2n_8r_x_12t") else "normal"
        ax2.text(pos[0], pos[1], txt, fontsize=7.8, fontweight=fw, color=col, va="center", ha=align)

    # Bubble-size key pinned strictly to ax2 (not plt!)
    size_handles = [
        ax2.scatter([], [], s=55 + 18 * p, color=S.BAND_NEUTRAL, edgecolor=S.INK, linewidth=0.8, label=f"{p}% comm")
        for p in (5, 20, 40)
    ]
    ax2.legend(handles=size_handles, title="Bubble size = Comm %", title_fontsize=8.0,
               loc="upper left", frameon=True, facecolor="white", edgecolor=S.GRID,
               framealpha=0.95, fontsize=7.8, labelspacing=0.9, borderpad=0.6)

    ax2.set_xscale("log", base=2)
    ax2.set_xticks([1, 2, 4, 8, 16, 48, 96])
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
    ax2.xaxis.set_minor_locator(ticker.NullLocator())
    ax2.set_xlim(0.7, 165)
    ax2.set_ylim(45, 285)
    ax2.set_xlabel("MPI Ranks (log2 scale, 512^3 strong scaling)")
    ax2.set_ylabel("Effective Bandwidth (GB/s)")
    ax2.set_title("(b) Bubble Chart: 4D Ranks x BW x Comm% x Nodes", pad=10)
    ax2.grid(True, which="major")
    ax2.set_axisbelow(True)

    # =========================================================================
    # (c) Boxplot + Raw Strip Overlay: Hyperfine Wall-Time + PMU Cache-Miss %
    # =========================================================================
    positions = list(range(1, len(hf_groups) + 1))
    data_box = [g["times"] for g in hf_groups]
    box_colors = [S.OCEAN, S.LAGOON, S.SAGE, S.AMBER, S.CLAY]

    bp = ax3.boxplot(
        data_box,
        positions=positions,
        widths=0.44,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": S.INK, "linewidth": 1.8},
        whiskerprops={"color": S.INK_SOFT, "linewidth": 1.1},
        capprops={"color": S.INK_SOFT, "linewidth": 1.1},
    )
    for patch, col in zip(bp["boxes"], box_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
        patch.set_edgecolor(col)
        patch.set_linewidth(1.4)

    # Overlay raw individual runs (n=3 per group) + PMU LLC cache-miss % callout
    for pos, g, col in zip(positions, hf_groups, box_colors):
        jitter = [-0.08, 0.0, 0.08]
        xs_j = [pos + dx for dx in jitter[:len(g["times"])]]
        ax3.scatter(xs_j, g["times"], s=34, color=col, edgecolor="white", linewidth=0.7, zorder=5)
        top_y = max(g["times"])
        ax3.text(pos, top_y + 0.24, f"LLC miss\n{g['miss_pct']:.0f}%",
                 ha="center", va="bottom", fontsize=7.5, fontweight="semibold", color=S.INK_SOFT, family=S.MONO)

    ax3.set_xticks(positions)
    ax3.set_xticklabels([g["label"] for g in hf_groups], fontsize=8.8)
    ax3.set_ylim(1.2, 7.6)
    ax3.set_xlabel("2-Node MPI_Allreduce Ranks (hyperfine, n=3 runs/box)")
    ax3.set_ylabel("End-to-End Wall Time (s)")
    ax3.set_title("(c) Boxplot + Strip: Run Jitter & PMU Cache-Miss Rate", pad=10)
    ax3.grid(axis="y")
    ax3.set_axisbelow(True)

    # =========================================================================
    # (d) Histogram: Log10 Latency Distribution (112 MPI_Allreduce Runs)
    # =========================================================================
    log_intra = [math.log10(v) for v in lat_intra]
    log_inter = [math.log10(v) for v in lat_inter]
    bins = [-0.75 + 0.48 * i for i in range(13)]

    ax4.hist(log_intra, bins=bins, color=S.OCEAN, alpha=0.55, edgecolor="white",
             linewidth=0.8, label=f"1-node SHM (n={len(log_intra)})", zorder=3)
    ax4.hist(log_inter, bins=bins, color=S.CLAY, alpha=0.48, edgecolor="white",
             linewidth=0.8, label=f"2-node 100G OPA (n={len(log_inter)})", zorder=3)

    med_intra = sorted(log_intra)[len(log_intra) // 2]
    med_inter = sorted(log_inter)[len(log_inter) // 2]
    ax4.axvline(med_intra, color=S.OCEAN, linestyle="--", linewidth=1.5, zorder=5)
    ax4.axvline(med_inter, color=S.CLAY, linestyle="--", linewidth=1.5, zorder=5)
    ax4.text(med_intra - 0.14, 20.6, f"SHM median\n{10**med_intra:.1f} us",
             ha="right", va="top", fontsize=7.8, fontweight="semibold", color=S.COOL_TEXT)
    ax4.text(med_inter + 0.14, 20.6, f"OPA median\n{10**med_inter:.1f} us",
             ha="left", va="top", fontsize=7.8, fontweight="semibold", color=S.WARM_TEXT)

    ax4.set_xticks([0, 1, 2, 3, 4])
    ax4.set_xticklabels(["1 us", "10 us", "100 us", "1 ms", "10 ms"])
    ax4.set_xlim(-0.85, 5.15)
    ax4.set_ylim(0, 22.0)
    ax4.set_xlabel("MPI_Allreduce Latency (log10 scale, 8 B to 16 MiB)")
    ax4.set_ylabel("Number of Benchmark Runs")
    ax4.set_title("(d) Histogram: Latency Distribution (112 Runs)", pad=10)
    ax4.grid(axis="y")
    ax4.set_axisbelow(True)
    ax4.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=S.GRID, framealpha=0.95, fontsize=8.0)

    S.suptitle(fig, "Statistical & Multivariate HPC Visualization Guide (Real Cluster Telemetry)", y=0.985)
    S.footer(fig, "Real data from results/stencil3d_mpi_96c.csv, mpi_allreduce_hyperfine.json (PMU perf), and mpi_allreduce.csv")
    fig.tight_layout(rect=[0, 0.03, 1, 0.945])

    S.save(fig, args.outdir, "hpc_statistical_explorer")


if __name__ == "__main__":
    main()
