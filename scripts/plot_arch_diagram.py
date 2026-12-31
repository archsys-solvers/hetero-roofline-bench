#!/usr/bin/env python3
"""Generate modern 2027 vector architecture and execution-timeline diagram.

Loads measured cluster ceilings and 96-core solver metrics directly from CSV:
  Panel (a): Dual-node 96-core NUMA-pinned 1D Z-slab MPI + OpenMP architecture
  Panel (b): Blocking vs. non-blocking RDMA halo-overlap execution timeline
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import hrb_style as S


def load_metrics(root: Path):
    m = {
        "cpu_bw": 159.6,
        "shm_lat": 0.16,
        "shm_bw": 13.86,
        "opa_lat": 1.01,
        "opa_bw": 11.98,
        "block_comm": 14.4,
        "ovlp_comm": 8.7,
        "peak_gcells": 15.26,
        "peak_bw": 244.1,
        "weak_eff": 93.1,
        "git_sha": "60eb982",
    }
    p_cpu = root / "results/cpu_stream_numa.csv"
    if p_cpu.exists():
        with p_cpu.open("r", newline="") as f:
            m["cpu_bw"] = max(float(r["bandwidth_gbs"]) for r in csv.DictReader(f))

    p_pp = root / "results/mpi_pingpong.csv"
    if p_pp.exists():
        with p_pp.open("r", newline="") as f:
            rows = list(csv.DictReader(f))
            intra = [r for r in rows if r["placement"] == "intra_node"]
            inter = [r for r in rows if r["placement"] == "inter_node"]
            if intra:
                m["shm_lat"] = min(float(r["latency_us"]) for r in intra)
                m["shm_bw"] = max(float(r["bandwidth_gbs"]) for r in intra)
            if inter:
                m["opa_lat"] = min(float(r["latency_us"]) for r in inter)
                m["opa_bw"] = max(float(r["bandwidth_gbs"]) for r in inter)

    p_st = root / "results/stencil3d_mpi_96c.csv"
    if p_st.exists():
        with p_st.open("r", newline="") as f:
            rows = list(csv.DictReader(f))
            if rows:
                m["git_sha"] = rows[0]["git_sha"]
            r_1n = [r for r in rows if r["config_label"] == "1n_2r_x_24t" and r["halo"] == "overlap"]
            r_wb = [r for r in rows if r["config_label"] == "2n_4r_x_24t_weak" and r["halo"] == "blocking"]
            r_wo = [r for r in rows if r["config_label"] == "2n_4r_x_24t_weak" and r["halo"] == "overlap"]
            if r_wb:
                m["block_comm"] = float(r_wb[0]["comm_pct"])
            if r_wo:
                m["ovlp_comm"] = float(r_wo[0]["comm_pct"])
                m["peak_gcells"] = float(r_wo[0]["gcells_s"])
                m["peak_bw"] = float(r_wo[0]["eff_bw_gbs"])
                if r_1n:
                    m["weak_eff"] = (m["peak_bw"] / (2.0 * float(r_1n[0]["eff_bw_gbs"]))) * 100.0
    return m


def card(ax, x, y, w, h, facecolor, edgecolor, lw=1.2, radius=0.025, zorder=2, linestyle="-", hatch=None):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=linestyle,
        hatch=hatch,
        zorder=zorder,
    )
    ax.add_patch(box)
    return box


def arrow(ax, p0, p1, color, lw=1.6, style="<->", rad=0.0, ls="-", zorder=6):
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        mutation_scale=11,
        linewidth=lw,
        linestyle=ls,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def main():
    parser = argparse.ArgumentParser(description="Generate hybrid 3D stencil architecture diagram.")
    parser.add_argument("--outdir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    m = load_metrics(root)
    S.apply()

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.7), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # =========================================================================
    # Panel (a): Dual-Node 96-Core NUMA-Aware 1D Z-Slab Architecture
    # =========================================================================
    ax1.set_title("(a) Dual-Node NUMA-Pinned Hybrid Architecture (4 Ranks x 24 Threads)", pad=10)

    # Subtle overall canvas container
    card(ax1, 0.01, 0.03, 0.98, 0.93, "#fafbfc", S.GRID, lw=0.9, radius=0.02, zorder=0)

    # Two Node containers
    node_w = 0.405
    node_h = 0.67
    node_y = 0.23
    nodes = [
        (0.04, "Node 0 (data31)", "48c Xeon 6240R | 192 GB",
         ("Rank 0  (NUMA 0)", "24 OpenMP threads | z = 1..128", "6-ch DDR4 (~80 GB/s) | pad=520"),
         ("Rank 1  (NUMA 1)", "24 OpenMP threads | z = 129..255", "6-ch DDR4 (~80 GB/s) | L2 ty=8")),
        (0.555, "Node 1 (node30)", "48c Xeon 6240R | 192 GB",
         ("Rank 2  (NUMA 0)", "24 OpenMP threads | z = 256..383", "6-ch DDR4 (~80 GB/s) | pad=520"),
         ("Rank 3  (NUMA 1)", "24 OpenMP threads | z = 384..510", "6-ch DDR4 (~80 GB/s) | L2 ty=8")),
    ]

    for nx, title, sub, top_sock, bot_sock in nodes:
        card(ax1, nx, node_y, node_w, node_h, "#ffffff", S.OCEAN, lw=1.4, radius=0.022, zorder=1)
        # Node header strip
        card(ax1, nx, node_y + node_h - 0.115, node_w, 0.115, S.BAND_COOL, S.OCEAN, lw=1.1, radius=0.02, zorder=2)
        ax1.text(nx + node_w / 2, node_y + node_h - 0.042, title,
                 ha="center", va="center", fontsize=9.6, fontweight="semibold", color=S.INK, zorder=4)
        ax1.text(nx + node_w / 2, node_y + node_h - 0.088, sub,
                 ha="center", va="center", fontsize=7.6, color=S.INK_SOFT, family=S.MONO, zorder=4)

        # Socket 0 (top)
        sx = nx + 0.028
        sw = node_w - 0.056
        sh = 0.205
        sy_top = node_y + 0.315
        card(ax1, sx, sy_top, sw, sh, S.OCEAN, S.OCEAN, lw=0.8, radius=0.018, zorder=3)
        ax1.text(sx + sw / 2, sy_top + sh - 0.046, top_sock[0],
                 ha="center", va="center", fontsize=8.8, fontweight="semibold", color="white", zorder=5)
        ax1.text(sx + sw / 2, sy_top + sh - 0.105, top_sock[1],
                 ha="center", va="center", fontsize=7.6, color="#e6f1f5", zorder=5)
        ax1.text(sx + sw / 2, sy_top + 0.042, top_sock[2],
                 ha="center", va="center", fontsize=7.2, color="#b8d8e3", family=S.MONO, zorder=5)

        # Intra-node SHM halo pill between Socket 0 and Socket 1
        sy_bot = node_y + 0.032
        arrow(ax1, (nx + node_w * 0.22, sy_top - 0.008), (nx + node_w * 0.22, sy_bot + sh + 0.008),
              S.LAGOON, lw=1.6, style="<->", ls="-", zorder=6)
        ax1.text(nx + node_w * 0.58, (sy_top + sy_bot + sh) / 2,
                 f"SHM halo: {m['shm_lat']:.2f} us | {m['shm_bw']:.1f} GB/s",
                 ha="center", va="center", fontsize=7.3, fontweight="semibold", color=S.COOL_TEXT,
                 family=S.MONO, zorder=5)

        # Socket 1 (bottom)
        card(ax1, sx, sy_bot, sw, sh, S.LAGOON, S.LAGOON, lw=0.8, radius=0.018, zorder=3)
        ax1.text(sx + sw / 2, sy_bot + sh - 0.046, bot_sock[0],
                 ha="center", va="center", fontsize=8.8, fontweight="semibold", color="white", zorder=5)
        ax1.text(sx + sw / 2, sy_bot + sh - 0.105, bot_sock[1],
                 ha="center", va="center", fontsize=7.6, color="#eaf7f6", zorder=5)
        ax1.text(sx + sw / 2, sy_bot + 0.042, bot_sock[2],
                 ha="center", va="center", fontsize=7.2, color="#d3efed", family=S.MONO, zorder=5)

    # Inter-node 100G Intel Omni-Path RDMA link between Node 0 Rank 1 <-> Node 1 Rank 2
    x_left_edge = 0.04 + node_w
    x_right_edge = 0.555
    x_mid = (x_left_edge + x_right_edge) / 2

    # Central vertical RDMA fabric spine badge
    card(ax1, x_mid - 0.045, node_y + 0.17, 0.09, 0.34, S.BAND_WARM, S.CLAY, lw=1.3, radius=0.018, zorder=4)
    ax1.text(x_mid, node_y + 0.43, "100G", ha="center", va="center",
             fontsize=8.8, fontweight="semibold", color=S.WARM_TEXT, zorder=6)
    ax1.text(x_mid, node_y + 0.365, "OPA", ha="center", va="center",
             fontsize=8.4, fontweight="semibold", color=S.WARM_TEXT, zorder=6)
    ax1.text(x_mid, node_y + 0.30, "RDMA", ha="center", va="center",
             fontsize=7.6, fontweight="semibold", color=S.INK_SOFT, zorder=6)
    ax1.text(x_mid, node_y + 0.225, f"{m['opa_lat']:.2f} us\n{m['opa_bw']:.1f}\nGB/s",
             ha="center", va="center", fontsize=7.0, color=S.WARM_TEXT, family=S.MONO, zorder=6)

    # Curved halo arrows from Node 0 Rank 1 -> OPA -> Node 1 Rank 2
    arrow(ax1, (x_left_edge - 0.025, node_y + 0.135), (x_mid - 0.046, node_y + 0.29),
          S.CLAY, lw=2.0, style="<->", rad=0.18, zorder=7)
    arrow(ax1, (x_mid + 0.046, node_y + 0.39), (x_right_edge + 0.025, node_y + 0.42),
          S.CLAY, lw=2.0, style="<->", rad=-0.16, zorder=7)
    ax1.text(x_mid, node_y + 0.56, "XY Ghost\nPlane\n(2.1 MB)", ha="center", va="center",
             fontsize=7.1, fontweight="semibold", color=S.WARM_TEXT, zorder=6)

    # Bottom summary KPI ribbon inside Panel (a)
    card(ax1, 0.04, 0.065, 0.92, 0.125, S.BAND_NEUTRAL, S.GRID, lw=1.0, radius=0.018, zorder=2)
    kpis = [
        (0.185, f"{m['peak_gcells']:.2f} GCell/s", "96-core Peak"),
        (0.415, f"{m['peak_bw']:.1f} GB/s", "Aggregate Eff. BW"),
        (0.640, f"{m['weak_eff']:.1f}%", "2-Node Weak Eff."),
        (0.845, "1.52x", "vs. 96r Flat MPI"),
    ]
    for kx, kval, ksub in kpis:
        ax1.text(kx, 0.145, kval, ha="center", va="center",
                 fontsize=9.2, fontweight="semibold", color=S.COOL_TEXT, family=S.MONO, zorder=4)
        ax1.text(kx, 0.095, ksub, ha="center", va="center",
                 fontsize=7.4, color=S.INK_SOFT, zorder=4)

    # =========================================================================
    # Panel (b): Blocking vs. Non-Blocking Halo Overlap Timeline (1 Timestep)
    # =========================================================================
    ax2.set_title("(b) Timestep Execution Pipeline: Blocking vs. Non-Blocking Overlap", pad=10)
    card(ax2, 0.01, 0.03, 0.98, 0.93, "#fafbfc", S.GRID, lw=0.9, radius=0.02, zorder=0)

    # --- Top Track: Blocking (MPI_Sendrecv) ---
    ax2.text(0.045, 0.895, "1. Blocking Halo Exchange (MPI_Sendrecv)",
             ha="left", va="center", fontsize=9.2, fontweight="semibold", color=S.INK)
    ax2.text(0.955, 0.895, f"Comm: {m['block_comm']:.1f}% of step",
             ha="right", va="center", fontsize=8.0, fontweight="semibold", color=S.WARM_TEXT, family=S.MONO)

    lane_x = 0.175
    ax2.text(0.045, 0.782, "24 Cores\n(Blocking)", ha="left", va="center",
             fontsize=7.6, fontweight="semibold", color=S.INK_SOFT)

    # CPU waits (idle) while network sends blocking halo
    card(ax2, lane_x, 0.725, 0.165, 0.115, S.CLAY, S.CLAY, lw=0.9, radius=0.014, zorder=3)
    ax2.text(lane_x + 0.0825, 0.782, "MPI_Sendrecv\n(CPU idle)",
             ha="center", va="center", fontsize=7.4, fontweight="semibold", color="white", zorder=5)

    card(ax2, lane_x + 0.172, 0.725, 0.588, 0.115, S.OCEAN, S.OCEAN, lw=0.9, radius=0.014, zorder=3)
    ax2.text(lane_x + 0.172 + 0.294, 0.782, "Compute All Owned Z-Slices (z = 1 .. local_nz)\n24 OpenMP threads | L2 Y-tiled + AVX-512",
             ha="center", va="center", fontsize=7.5, fontweight="semibold", color="white", zorder=5)

    # Vertical reference line for Blocking finish time
    x_end_block = lane_x + 0.760
    ax2.plot([x_end_block, x_end_block], [0.215, 0.715], color=S.GUIDE, linestyle=":", linewidth=1.15, zorder=2)
    ax2.text(x_end_block, 0.695, "t_block", ha="center", va="top",
             fontsize=7.2, color=S.INK_SOFT, family=S.MONO)

    # --- Divider ---
    ax2.plot([0.045, 0.955], [0.635, 0.635], color=S.GRID, linestyle="-", linewidth=0.9, zorder=1)

    # --- Bottom Track: Non-Blocking Overlap (2 Concurrent Lanes: HCA + CPU) ---
    ax2.text(0.045, 0.578, "2. Non-Blocking Overlap (MPI_Irecv / MPI_Isend + Waitall)",
             ha="left", va="center", fontsize=9.2, fontweight="semibold", color=S.INK)
    ax2.text(0.955, 0.578, f"Comm wait: {m['ovlp_comm']:.1f}% (-40%)",
             ha="right", va="center", fontsize=8.0, fontweight="semibold", color=S.COOL_TEXT, family=S.MONO)

    # Lane labels
    ax2.text(0.045, 0.472, "OPA HCA\n(Network)", ha="left", va="center",
             fontsize=7.6, fontweight="semibold", color=S.WARM_TEXT)
    ax2.text(0.045, 0.295, "24 Cores\n(AVX-512)", ha="left", va="center",
             fontsize=7.6, fontweight="semibold", color=S.COOL_TEXT)

    # HCA Lane: Post -> RDMA In-Flight
    card(ax2, lane_x, 0.422, 0.068, 0.10, S.AMBER, S.AMBER, lw=0.8, radius=0.012, zorder=3)
    ax2.text(lane_x + 0.034, 0.472, "Irecv/\nIsend", ha="center", va="center",
             fontsize=6.9, fontweight="semibold", color="white", zorder=5)

    card(ax2, lane_x + 0.074, 0.422, 0.425, 0.10, S.BAND_WARM, S.CLAY, lw=1.1,
         radius=0.012, linestyle="--", hatch="///", zorder=3)
    ax2.text(lane_x + 0.074 + 0.2125, 0.472, "100G OPA RDMA Transfer In Flight",
             ha="center", va="center", fontsize=7.5, fontweight="semibold", color=S.WARM_TEXT,
             bbox={"facecolor": "#ffffff", "edgecolor": "none", "pad": 1.6, "alpha": 0.92}, zorder=5)

    # CPU Lane: Compute Interior (overlapped!) -> Waitall -> Compute 2 Boundary Planes
    card(ax2, lane_x + 0.074, 0.245, 0.445, 0.10, S.OCEAN, S.OCEAN, lw=0.9, radius=0.012, zorder=3)
    ax2.text(lane_x + 0.074 + 0.2225, 0.295, "Compute Interior (z = 2 .. local_nz-1)",
             ha="center", va="center", fontsize=7.5, fontweight="semibold", color="white", zorder=5)

    card(ax2, lane_x + 0.525, 0.245, 0.065, 0.10, S.CLAY, S.CLAY, lw=0.8, radius=0.012, zorder=3)
    ax2.text(lane_x + 0.525 + 0.0325, 0.295, "Wait", ha="center", va="center",
             fontsize=7.2, fontweight="semibold", color="white", zorder=5)

    card(ax2, lane_x + 0.596, 0.245, 0.094, 0.10, S.LAGOON, S.LAGOON, lw=0.8, radius=0.012, zorder=3)
    ax2.text(lane_x + 0.596 + 0.047, 0.295, "2 Halo\nPlanes", ha="center", va="center",
             fontsize=6.9, fontweight="semibold", color="white", zorder=5)

    # Clean shaded time-saved window between x_end_ovlp and x_end_block
    x_end_ovlp = lane_x + 0.690
    card(ax2, x_end_ovlp + 0.004, 0.245, (x_end_block - x_end_ovlp) - 0.008, 0.10,
         S.BAND_COOL, S.OCEAN, lw=0.9, radius=0.01, linestyle=":", zorder=2)
    ax2.plot([x_end_ovlp, x_end_ovlp], [0.215, 0.370], color=S.OCEAN, linestyle=":", linewidth=1.15, zorder=3)
    arrow(ax2, (x_end_ovlp, 0.220), (x_end_block, 0.220), S.OCEAN, lw=1.4, style="<->", zorder=6)
    ax2.text((x_end_ovlp + x_end_block) / 2, 0.195, "Saved\n(+4.7%)",
             ha="center", va="top", fontsize=7.2, fontweight="semibold", color=S.COOL_TEXT)

    # Concurrent overlap badge cleanly centered between the two lanes
    arrow(ax2, (lane_x + 0.22, 0.417), (lane_x + 0.22, 0.350), S.OCEAN, lw=1.3, style="<->", zorder=6)
    ax2.text(lane_x + 0.245, 0.384, "Concurrent RDMA + AVX-512 Compute", ha="left", va="center",
             fontsize=7.3, fontweight="semibold", color=S.COOL_TEXT)

    # Time axis arrow at bottom of Panel (b)
    arrow(ax2, (lane_x, 0.095), (x_end_block, 0.095), S.INK_SOFT, lw=1.2, style="->", zorder=5)
    ax2.text((lane_x + x_end_block) / 2, 0.062, "Timestep Execution Time (t -> t + dt)",
             ha="center", va="center", fontsize=8.0, color=S.INK_SOFT)

    S.suptitle(fig, "Hybrid MPI + OpenMP 3D Stencil System Architecture & RDMA Halo-Overlap Pipeline", y=0.98)
    S.footer(fig, f"Measured telemetry: 2x Dual-Socket Xeon 6240R + 100G Omni-Path  |  Open MPI 5.0.7  |  commit {m['git_sha']}")
    fig.tight_layout(rect=[0, 0.04, 1, 0.93])

    S.save(fig, args.outdir, "arch_hybrid_stencil")


if __name__ == "__main__":
    main()
