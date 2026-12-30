#!/usr/bin/env python3
"""Plot intra-node vs. inter-node 100G Omni-Path MPI Ping-Pong latency and bandwidth."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# Approved academic palette (scientific-figure-architect, no default tab10)
NAVY = "#1b4965"
CRIMSON = "#d9534f"
TEAL = "#62b6cb"
AMBER = "#e09f3e"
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
        "legend.fontsize": 8.8,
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
            row["msg_bytes"] = int(row["msg_bytes"])
            row["iters"] = int(row["iters"])
            row["latency_us"] = float(row["latency_us"])
            row["bandwidth_gbs"] = float(row["bandwidth_gbs"])
            rows.append(row)
    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")
    return rows


def format_bytes(val, _pos=None):
    val = int(val)
    if val >= 1024 * 1024:
        return f"{val // (1024 * 1024)}M"
    if val >= 1024:
        return f"{val // 1024}K"
    return f"{val}B"


def add_regime_bands(ax):
    ax.axvspan(8, 8192, color=TEAL, alpha=0.08, zorder=0)
    ax.axvspan(8192, 262144, color=AMBER, alpha=0.08, zorder=0)
    ax.axvspan(262144, 33554432, color=NAVY, alpha=0.04, zorder=0)
    ax.axvline(x=8192, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.7, zorder=1)
    ax.axvline(x=262144, color=SLATE, linestyle=":", linewidth=0.9, alpha=0.7, zorder=1)


def main():
    parser = argparse.ArgumentParser(description="Generate MPI Ping-Pong figures from CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/mpi_pingpong.csv"),
        help="Input CSV file (default: results/mpi_pingpong.csv)",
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

    intra = sorted([r for r in rows if r["placement"] == "intra_node"], key=lambda r: r["msg_bytes"])
    inter = sorted([r for r in rows if r["placement"] == "inter_node"], key=lambda r: r["msg_bytes"])

    mpi_stack = rows[0]["mpi_stack"].replace("mpirun ", "").strip()
    compiler = rows[0]["compiler"]
    git_sha = rows[0]["git_sha"]

    intra_x = [r["msg_bytes"] for r in intra]
    intra_lat = [r["latency_us"] for r in intra]
    intra_bw = [r["bandwidth_gbs"] for r in intra]

    inter_x = [r["msg_bytes"] for r in inter]
    inter_lat = [r["latency_us"] for r in inter]
    inter_bw = [r["bandwidth_gbs"] for r in inter]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    xticks = [8, 64, 512, 4096, 32768, 262144, 2097152, 33554432]

    # --- Panel (a): One-Way Latency (Log-Log) ---
    add_regime_bands(ax1)
    ax1.loglog(
        intra_x, intra_lat,
        marker="o", markersize=4.5, linewidth=1.9, color=NAVY,
        label=f"Intra-node SHM ({intra[0]['rank0_host']})",
    )
    ax1.loglog(
        inter_x, inter_lat,
        marker="s", markersize=4.5, linewidth=1.9, color=CRIMSON,
        label=f"Inter-node 100G OPA ({inter[0]['rank0_host']} <-> {inter[0]['rank1_host']})",
    )

    ax1.text(140, 6200, "Eager / Latency", fontsize=7.8, color=NAVY, ha="center", fontweight="bold")
    ax1.text(46000, 6200, "Rendezvous", fontsize=7.8, color="#9a6700", ha="center", fontweight="bold")
    ax1.text(3500000, 6200, "BW-Bound", fontsize=7.8, color=NAVY, ha="center", fontweight="bold")

    ax1.annotate(
        f"8B OPA: {inter_lat[0]:.2f} us",
        xy=(inter_x[0], inter_lat[0]),
        xytext=(48, 8.5),
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": CRIMSON},
        fontsize=8.2,
        fontweight="bold",
        color=CRIMSON,
    )
    ax1.annotate(
        f"8B SHM: {intra_lat[0]:.2f} us",
        xy=(intra_x[0], intra_lat[0]),
        xytext=(120, 0.10),
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": NAVY},
        fontsize=8.2,
        fontweight="bold",
        color=NAVY,
    )

    ax1.set_title("(a) One-Way Latency vs. Message Size", pad=10)
    ax1.set_xlabel("Message Size (Bytes)")
    ax1.set_ylabel("One-Way Latency (us)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(xticks)
    ax1.xaxis.set_major_formatter(ticker.FuncFormatter(format_bytes))
    ax1.xaxis.set_minor_locator(ticker.NullLocator())
    ax1.set_xlim(6, 48000000)
    ax1.set_ylim(0.06, 15000)
    ax1.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.4)

    # --- Panel (b): Unidirectional Bandwidth (Log-X, Linear-Y) ---
    add_regime_bands(ax2)
    ax2.axhline(
        y=12.5,
        color=SLATE,
        linestyle="--",
        linewidth=1.2,
        zorder=2,
        label="100 Gbps OPA Line Rate (12.5 GB/s)",
    )
    ax2.semilogx(
        intra_x, intra_bw,
        marker="o", markersize=4.5, linewidth=1.9, color=NAVY,
    )
    ax2.semilogx(
        inter_x, inter_bw,
        marker="s", markersize=4.5, linewidth=1.9, color=CRIMSON,
    )

    peak_intra = max(intra, key=lambda r: r["bandwidth_gbs"])
    peak_inter = max(inter, key=lambda r: r["bandwidth_gbs"])
    opa_eff = (peak_inter["bandwidth_gbs"] / 12.5) * 100.0

    ax2.text(140, 16.6, "Eager", fontsize=7.8, color=NAVY, ha="center", fontweight="bold")
    ax2.text(46000, 16.6, "Rendezvous", fontsize=7.8, color="#9a6700", ha="center", fontweight="bold")
    ax2.text(3500000, 16.6, "RDMA Peak", fontsize=7.8, color=NAVY, ha="center", fontweight="bold")

    ax2.annotate(
        f"SHM Peak: {peak_intra['bandwidth_gbs']:.2f} GB/s (2M)",
        xy=(peak_intra["msg_bytes"], peak_intra["bandwidth_gbs"]),
        xytext=(280000, 15.1),
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": NAVY},
        fontsize=8.0,
        fontweight="bold",
        color=NAVY,
    )
    ax2.annotate(
        f"OPA Peak:\n{peak_inter['bandwidth_gbs']:.2f} GB/s ({opa_eff:.1f}%)",
        xy=(peak_inter["msg_bytes"], peak_inter["bandwidth_gbs"]),
        xytext=(380000, 6.2),
        ha="left",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": CRIMSON},
        fontsize=8.0,
        fontweight="bold",
        color=CRIMSON,
    )
    ax2.annotate(
        "SHM L3 spill:\n10.70 GB/s",
        xy=(intra[-1]["msg_bytes"], intra[-1]["bandwidth_gbs"]),
        xytext=(2400000, 2.2),
        ha="left",
        arrowprops={"arrowstyle": "->", "lw": 0.85, "color": NAVY},
        fontsize=7.9,
        color=NAVY,
    )

    ax2.set_title("(b) Unidirectional Bandwidth vs. Message Size", pad=10)
    ax2.set_xlabel("Message Size (Bytes)")
    ax2.set_ylabel("Bandwidth (GB/s)")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(xticks)
    ax2.xaxis.set_major_formatter(ticker.FuncFormatter(format_bytes))
    ax2.xaxis.set_minor_locator(ticker.NullLocator())
    ax2.set_xlim(6, 48000000)
    ax2.set_ylim(0, 17.8)
    ax2.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.4)

    # Combine legend handles cleanly at top
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.suptitle(
        "MPI Ping-Pong Interconnect Profile: Shared Memory vs. 100G Omni-Path RDMA",
        fontsize=11.3,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        h1 + h2,
        l1 + l2,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.918),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.012,
        f"2 ranks, 8B to 32 MiB  |  {mpi_stack}  |  {compiler}  |  commit {git_sha}",
        ha="center",
        fontsize=8.3,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.855])

    pdf_path = args.outdir / "mpi_pingpong.pdf"
    png_path = args.outdir / "mpi_pingpong.png"
    svg_path = args.outdir / "mpi_pingpong.svg"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)

    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Saved {svg_path}")


if __name__ == "__main__":
    main()
