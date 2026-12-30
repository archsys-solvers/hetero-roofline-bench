#!/usr/bin/env python3
"""Plot 96-core intra/inter-node MPI_Allreduce collective scaling from CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt


# Approved academic palette (scientific-figure-architect, no default tab10)
NAVY = "#1b4965"
TEAL = "#62b6cb"
CRIMSON = "#d9534f"
AMBER = "#e09f3e"
GREEN = "#2b9348"
SLATE = "#7f8c8d"


def setup_style():
    font_dir = Path.home() / ".local" / "share" / "fonts"
    for name in ("FiraCode-Regular.ttf", "FiraCode-Medium.ttf", "FiraCode-Bold.ttf"):
        ttf = font_dir / name
        if ttf.exists():
            font_manager.fontManager.addfont(str(ttf))
    plt.rcParams.update({
        "font.family": ["Fira Code", "DejaVu Sans Mono", "monospace"],
        "font.size": 9.2,
        "axes.labelsize": 9.8,
        "axes.titlesize": 10.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.3,
        "figure.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def load_rows(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            row["ranks"] = int(row["ranks"])
            row["nodes"] = int(row["nodes"])
            row["msg_bytes"] = int(row["msg_bytes"])
            row["latency_us"] = float(row["latency_us"])
            row["bus_bw_gbs"] = float(row["bus_bw_gbs"])
            rows.append(row)
    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")
    return rows


def filter_series(rows, placement: str, msg_bytes: int):
    pts = [r for r in rows if r["placement"] == placement and r["msg_bytes"] == msg_bytes]
    return sorted(pts, key=lambda r: r["ranks"])


def main():
    parser = argparse.ArgumentParser(description="Generate MPI_Allreduce scaling figures from CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/mpi_allreduce.csv"),
        help="Input CSV file (default: results/mpi_allreduce.csv)",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/figures"),
        help="Output directory for PDF/PNG/SVG figures (default: results/figures)",
    )
    args = parser.parse_args()

    rows = load_rows(args.input)
    args.outdir.mkdir(parents=True, exist_ok=True)
    setup_style()

    mpi_stack = rows[0]["mpi_stack"].replace("mpirun ", "").strip()
    compiler = rows[0]["compiler"]
    git_sha = rows[0]["git_sha"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.0))
    rank_ticks = [2, 8, 16, 24, 32, 48, 64, 96]

    # --- Panel (a): Small-Message Collective Latency (8 B & 4 KiB) ---
    ax1.axvspan(0, 48, color=TEAL, alpha=0.07, zorder=0)
    ax1.axvspan(48, 100, color=AMBER, alpha=0.07, zorder=0)
    ax1.axvline(x=48, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.8, zorder=1)
    ax1.text(24, 36.2, "Up to 1 Node (48c)", fontsize=7.8, color=NAVY, ha="center", fontweight="bold")
    ax1.text(74, 36.2, "2-Node Scale (96c)", fontsize=7.8, color="#9a6700", ha="center", fontweight="bold")

    s_intra_8 = filter_series(rows, "intra_node", 8)
    s_inter_8 = filter_series(rows, "inter_node", 8)
    s_intra_4k = filter_series(rows, "intra_node", 4096)
    s_inter_4k = filter_series(rows, "inter_node", 4096)

    ax1.plot(
        [r["ranks"] for r in s_intra_8], [r["latency_us"] for r in s_intra_8],
        marker="o", markersize=4.8, linewidth=1.8, linestyle="--", color=NAVY,
        label="8 B (1 node SHM)",
    )
    ax1.plot(
        [r["ranks"] for r in s_inter_8], [r["latency_us"] for r in s_inter_8],
        marker="s", markersize=4.8, linewidth=2.0, color=CRIMSON,
        label="8 B (2 nodes 100G OPA)",
    )
    ax1.plot(
        [r["ranks"] for r in s_intra_4k], [r["latency_us"] for r in s_intra_4k],
        marker="^", markersize=4.8, linewidth=1.8, linestyle="--", color=TEAL,
        label="4 KiB (1 node SHM)",
    )
    ax1.plot(
        [r["ranks"] for r in s_inter_4k], [r["latency_us"] for r in s_inter_4k],
        marker="D", markersize=4.5, linewidth=2.0, color=AMBER,
        label="4 KiB (2 nodes 100G OPA)",
    )

    last_8 = s_inter_8[-1]
    last_4k = s_inter_4k[-1]
    ax1.annotate(
        f"96 ranks (8B): {last_8['latency_us']:.2f} us",
        xy=(last_8["ranks"], last_8["latency_us"]),
        xytext=(68, 13.5),
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": CRIMSON},
        fontsize=8.0,
        fontweight="bold",
        color=CRIMSON,
    )
    ax1.annotate(
        f"96 ranks (4K): {last_4k['latency_us']:.1f} us",
        xy=(last_4k["ranks"], last_4k["latency_us"]),
        xytext=(66, 31.8),
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#9a6700"},
        fontsize=8.0,
        fontweight="bold",
        color="#9a6700",
    )

    ax1.set_title("(a) Collective Latency vs. MPI Ranks (Small Payloads)", pad=10)
    ax1.set_xlabel("MPI Ranks (1 Rank / Physical Core)")
    ax1.set_ylabel("Allreduce Latency (us)")
    ax1.set_xticks(rank_ticks)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 39.0)
    ax1.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.4)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.91), frameon=True, facecolor="#ffffff", edgecolor="#dddddd", framealpha=0.92)

    # --- Panel (b): Large-Payload Bus Bandwidth & Per-Node Contention ---
    ax2.axvspan(0, 48, color=TEAL, alpha=0.07, zorder=0)
    ax2.axvspan(48, 100, color=AMBER, alpha=0.07, zorder=0)
    ax2.axvline(x=48, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.8, zorder=1)
    ax2.text(24, 5.65, "Up to 1 Node (48c)", fontsize=7.8, color=NAVY, ha="center", fontweight="bold")
    ax2.text(74, 5.65, "2-Node Scale (96c)", fontsize=7.8, color="#9a6700", ha="center", fontweight="bold")

    b_intra_256k = filter_series(rows, "intra_node", 262144)
    b_inter_256k = filter_series(rows, "inter_node", 262144)
    b_intra_16m = filter_series(rows, "intra_node", 16777216)
    b_inter_16m = filter_series(rows, "inter_node", 16777216)

    ax2.plot(
        [r["ranks"] for r in b_intra_256k], [r["bus_bw_gbs"] for r in b_intra_256k],
        marker="o", markersize=4.8, linewidth=1.8, linestyle="--", color=NAVY,
        label="256 KiB (1 node SHM)",
    )
    ax2.plot(
        [r["ranks"] for r in b_inter_256k], [r["bus_bw_gbs"] for r in b_inter_256k],
        marker="s", markersize=4.8, linewidth=2.0, color=CRIMSON,
        label="256 KiB (2 nodes 100G OPA)",
    )
    ax2.plot(
        [r["ranks"] for r in b_intra_16m], [r["bus_bw_gbs"] for r in b_intra_16m],
        marker="^", markersize=4.8, linewidth=1.8, linestyle="--", color=TEAL,
        label="16 MiB (1 node SHM)",
    )
    ax2.plot(
        [r["ranks"] for r in b_inter_16m], [r["bus_bw_gbs"] for r in b_inter_16m],
        marker="D", markersize=4.5, linewidth=2.0, color=GREEN,
        label="16 MiB (2 nodes 100G OPA)",
    )

    p2_256k = b_inter_256k[0]
    p96_16m = b_inter_16m[-1]
    ax2.annotate(
        f"Peak: {p2_256k['bus_bw_gbs']:.2f} GB/s (2r)",
        xy=(p2_256k["ranks"], p2_256k["bus_bw_gbs"]),
        xytext=(24, 5.10),
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": CRIMSON},
        fontsize=8.0,
        fontweight="bold",
        color=CRIMSON,
    )
    ax2.annotate(
        f"HCA/MEM contention:\n{p96_16m['bus_bw_gbs']:.2f} GB/s @ 96r",
        xy=(p96_16m["ranks"], p96_16m["bus_bw_gbs"]),
        xytext=(74, 2.05),
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": GREEN},
        fontsize=7.9,
        fontweight="bold",
        color=GREEN,
    )

    ax2.set_title("(b) Effective Bus Bandwidth vs. MPI Ranks (Large Payloads)", pad=10)
    ax2.set_xlabel("MPI Ranks (1 Rank / Physical Core)")
    ax2.set_ylabel("Allreduce Bus Bandwidth (GB/s)")
    ax2.set_xticks(rank_ticks)
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, 6.1)
    ax2.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.4)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.91), frameon=True, facecolor="#ffffff", edgecolor="#dddddd", framealpha=0.92)

    fig.suptitle(
        "MPI_Allreduce Scaling Across 96 Physical Cores (1 Node SHM vs. 2 Nodes 100G Omni-Path)",
        fontsize=11.0,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.5,
        0.012,
        f"FP64 MPI_SUM (8 B to 16 MiB)  |  {mpi_stack}  |  {compiler}  |  commit {git_sha}",
        ha="center",
        fontsize=8.3,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])

    pdf_path = args.outdir / "mpi_allreduce.pdf"
    png_path = args.outdir / "mpi_allreduce.png"
    svg_path = args.outdir / "mpi_allreduce.svg"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)

    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Saved {svg_path}")


if __name__ == "__main__":
    main()
