#!/usr/bin/env python3
"""Plot CPU STREAM Triad NUMA scaling and first-touch results from CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt


# Approved academic palette (scientific-figure-architect, no default tab10)
NAVY = "#1b4965"
AMBER = "#e09f3e"
CRIMSON = "#d9534f"
TEAL = "#62b6cb"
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


def clean_cpu_name(raw: str) -> str:
    return (
        raw.replace("(R)", "")
        .replace("(TM)", "")
        .replace(" CPU ", " ")
        .replace("  ", " ")
        .strip()
    )


def load_rows(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            row["threads"] = int(row["threads"])
            row["N"] = int(row["N"])
            row["bytes_total"] = int(row["bytes_total"])
            row["best_sec"] = float(row["best_sec"])
            row["median_sec"] = float(row["median_sec"])
            row["bandwidth_gbs"] = float(row["bandwidth_gbs"])
            row["gflops"] = float(row["gflops"])
            rows.append(row)
    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")
    return rows


def style_axes(ax):
    ax.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.4)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description="Generate CPU NUMA STREAM figures from CSV.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/cpu_stream_numa.csv"),
        help="Input CSV file (default: results/cpu_stream_numa.csv)",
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

    spread_par = sorted(
        [r for r in rows if r["omp_bind"] == "spread" and r["first_touch"] == "parallel"],
        key=lambda r: r["threads"],
    )
    close_par = sorted(
        [r for r in rows if r["omp_bind"] == "close" and r["first_touch"] == "parallel"],
        key=lambda r: r["threads"],
    )
    spread_ser = sorted(
        [r for r in rows if r["omp_bind"] == "spread" and r["first_touch"] == "serial"],
        key=lambda r: r["threads"],
    )

    cpu_model = clean_cpu_name(rows[0]["cpu_model"])
    compiler = rows[0]["compiler"]
    git_sha = rows[0]["git_sha"]
    gib = rows[0]["bytes_total"] / 1e9
    max_bw = max(r["bandwidth_gbs"] for r in rows)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.22, 1.0]}
    )

    # --- Panel (a): Thread Scaling with 1-Socket vs. 2-Socket Shaded Regimes ---
    ax1.axvspan(0, 24, color=TEAL, alpha=0.08, zorder=0)
    ax1.axvspan(24, 50, color=NAVY, alpha=0.04, zorder=0)
    ax1.axvline(x=24, color=SLATE, linestyle=":", linewidth=1.0, alpha=0.75, zorder=1)
    ax1.axhline(y=82.0, color=SLATE, linestyle="--", linewidth=0.9, alpha=0.65, zorder=1)

    ax1.text(12, max_bw * 1.18, "1 Socket (24c)", fontsize=7.8, color=NAVY, ha="center", fontweight="bold")
    ax1.text(37, max_bw * 1.18, "2 Sockets (48c)", fontsize=7.8, color=NAVY, ha="center", fontweight="bold")
    ax1.text(1.4, 85.0, "1-socket ceiling (~82 GB/s)", fontsize=7.6, color=SLATE, ha="left")

    ax1.plot(
        [r["threads"] for r in spread_par],
        [r["bandwidth_gbs"] for r in spread_par],
        marker="o",
        linewidth=1.9,
        markersize=5.2,
        color=NAVY,
        label="spread + parallel first-touch",
    )
    if close_par:
        ax1.plot(
            [r["threads"] for r in close_par],
            [r["bandwidth_gbs"] for r in close_par],
            marker="s",
            linewidth=1.9,
            markersize=5.2,
            color=AMBER,
            label="close + parallel first-touch",
        )
    if spread_ser:
        ax1.plot(
            [r["threads"] for r in spread_ser],
            [r["bandwidth_gbs"] for r in spread_ser],
            marker="^",
            linestyle="--",
            linewidth=1.8,
            markersize=5.8,
            color=CRIMSON,
            label="spread + serial first-touch",
        )

    peak_row = max(rows, key=lambda r: r["bandwidth_gbs"])
    ax1.annotate(
        f"Peak: {peak_row['bandwidth_gbs']:.1f} GB/s ({peak_row['threads']}t, {peak_row['omp_bind']})",
        xy=(peak_row["threads"], peak_row["bandwidth_gbs"]),
        xytext=(24, peak_row["bandwidth_gbs"] + 15.5),
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": AMBER},
        fontsize=8.2,
        fontweight="bold",
        color="#9a6700",
    )

    if spread_ser:
        ser_48 = spread_ser[-1]
        ax1.annotate(
            f"NUMA penalty: {ser_48['bandwidth_gbs']:.1f} GB/s (-58%)",
            xy=(ser_48["threads"], ser_48["bandwidth_gbs"]),
            xytext=(34, 34),
            ha="center",
            arrowprops={"arrowstyle": "->", "lw": 0.9, "color": CRIMSON},
            fontsize=8.0,
            fontweight="bold",
            color=CRIMSON,
        )

    ax1.set_title("(a) Memory Bandwidth Scaling vs. Thread Count", pad=10)
    ax1.set_xlabel("OpenMP Threads")
    ax1.set_ylabel("STREAM Triad Bandwidth (GB/s)")
    ax1.set_xticks([1, 4, 8, 12, 24, 36, 48])
    ax1.set_xlim(0, 50)
    ax1.set_ylim(0, max_bw * 1.26)
    style_axes(ax1)

    # --- Panel (b): Placement & First-Touch Comparison at 24 vs. 48 Threads ---
    lookup = {(r["threads"], r["omp_bind"], r["first_touch"]): r["bandwidth_gbs"] for r in rows}
    groups = [24, 48]
    configs = [
        ("close", "parallel", "close + parallel first-touch", AMBER, None),
        ("spread", "parallel", "spread + parallel first-touch", NAVY, None),
        ("spread", "serial", "spread + serial first-touch", CRIMSON, "//"),
    ]

    x_positions = list(range(len(groups)))
    width = 0.25

    for idx, (bind, ft, label, color, hatch) in enumerate(configs):
        offsets = [x + (idx - 1) * width for x in x_positions]
        vals = [lookup.get((t, bind, ft), 0.0) for t in groups]
        bars = ax2.bar(
            offsets,
            vals,
            width=width * 0.88,
            color=color,
            edgecolor="#ffffff",
            linewidth=0.6,
            hatch=hatch,
            label=label,
        )
        for bar, val in zip(bars, vals):
            if val > 0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 3.0,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#222222",
                )

    ax2.axhline(y=82.0, color=SLATE, linestyle="--", linewidth=0.9, alpha=0.65, zorder=1)
    ax2.set_title("(b) NUMA Placement & First-Touch Impact", pad=10)
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels([f"{t} Threads" for t in groups])
    ax2.set_ylabel("STREAM Triad Bandwidth (GB/s)")
    ax2.set_ylim(0, max_bw * 1.26)
    style_axes(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle(
        f"NUMA Memory Bandwidth: {cpu_model}",
        fontsize=11.3,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.918),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.012,
        f"STREAM Triad (3 arrays, {gib:.2f} GB)  |  {compiler}  |  commit {git_sha}",
        ha="center",
        fontsize=8.3,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.855])

    pdf_path = args.outdir / "cpu_stream_numa.pdf"
    png_path = args.outdir / "cpu_stream_numa.png"
    svg_path = args.outdir / "cpu_stream_numa.svg"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)

    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Saved {svg_path}")


if __name__ == "__main__":
    main()
