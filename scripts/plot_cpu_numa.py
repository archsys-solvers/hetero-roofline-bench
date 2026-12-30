#!/usr/bin/env python3
"""Plot CPU STREAM Triad NUMA scaling and first-touch results from CSV."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt


def setup_firacode():
    font_dir = Path.home() / ".local" / "share" / "fonts"
    for name in ("FiraCode-Regular.ttf", "FiraCode-Medium.ttf", "FiraCode-Bold.ttf"):
        ttf = font_dir / name
        if ttf.exists():
            font_manager.fontManager.addfont(str(ttf))
    plt.rcParams.update({
        "font.family": ["Fira Code", "DejaVu Sans Mono", "monospace"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.8,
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
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description="Generate CPU NUMA STREAM figures.")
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
        help="Output directory for PNG/SVG figures (default: results/figures)",
    )
    args = parser.parse_args()

    rows = load_rows(args.input)
    args.outdir.mkdir(parents=True, exist_ok=True)

    # Split series cleanly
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

    # Metadata from first row
    cpu_model = clean_cpu_name(rows[0]["cpu_model"])
    compiler = rows[0]["compiler"]
    git_sha = rows[0]["git_sha"]
    gib = rows[0]["bytes_total"] / 1e9

    setup_firacode()

    # Colorblind-safe Okabe-Ito palette
    c_blue = "#0072B2"
    c_orange = "#E69F00"
    c_red = "#D55E00"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # --- Panel (a): Scaling Curve ---
    ax1.plot(
        [r["threads"] for r in spread_par],
        [r["bandwidth_gbs"] for r in spread_par],
        marker="o",
        linewidth=2.0,
        markersize=6,
        color=c_blue,
        label="spread + parallel first-touch",
    )
    if close_par:
        ax1.plot(
            [r["threads"] for r in close_par],
            [r["bandwidth_gbs"] for r in close_par],
            marker="s",
            linewidth=2.0,
            markersize=6,
            color=c_orange,
            label="close + parallel first-touch",
        )
    if spread_ser:
        ax1.plot(
            [r["threads"] for r in spread_ser],
            [r["bandwidth_gbs"] for r in spread_ser],
            marker="^",
            linestyle="--",
            linewidth=1.8,
            markersize=6.5,
            color=c_red,
            label="spread + serial first-touch",
        )

    max_bw = max(r["bandwidth_gbs"] for r in rows)
    peak_row = max(rows, key=lambda r: r["bandwidth_gbs"])
    ax1.annotate(
        f"Peak: {peak_row['bandwidth_gbs']:.1f} GB/s ({peak_row['threads']}t, {peak_row['omp_bind']})",
        xy=(peak_row["threads"], peak_row["bandwidth_gbs"]),
        xytext=(peak_row["threads"] - 10, peak_row["bandwidth_gbs"] + 16),
        arrowprops={"arrowstyle": "->", "lw": 1.0, "color": "#333333"},
        fontsize=9,
        fontweight="bold",
    )

    ax1.set_title("(a) Memory Bandwidth Scaling vs. Thread Count", pad=10)
    ax1.set_xlabel("OpenMP Threads")
    ax1.set_ylabel("STREAM Triad Bandwidth (GB/s)")
    ax1.set_xticks([1, 4, 8, 12, 24, 36, 48])
    ax1.set_ylim(0, max_bw * 1.24)
    style_axes(ax1)

    # --- Panel (b): Placement & First-Touch Comparison at 24 vs 48 Threads ---
    lookup = {(r["threads"], r["omp_bind"], r["first_touch"]): r["bandwidth_gbs"] for r in rows}
    groups = [24, 48]
    configs = [
        ("close", "parallel", "close + parallel first-touch", c_orange),
        ("spread", "parallel", "spread + parallel first-touch", c_blue),
        ("spread", "serial", "spread + serial first-touch", c_red),
    ]

    x_positions = list(range(len(groups)))
    width = 0.25

    for idx, (bind, ft, label, color) in enumerate(configs):
        offsets = [x + (idx - 1) * width for x in x_positions]
        vals = [lookup.get((t, bind, ft), 0.0) for t in groups]
        bars = ax2.bar(offsets, vals, width=width * 0.90, color=color, label=label)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + 3.0,
                    f"{val:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                )

    ax2.set_title("(b) NUMA Placement & First-Touch Impact", pad=10)
    ax2.set_xticks(x_positions)
    ax2.set_xticklabels([f"{t} Threads" for t in groups])
    ax2.set_ylabel("STREAM Triad Bandwidth (GB/s)")
    ax2.set_ylim(0, max_bw * 1.24)
    style_axes(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.suptitle(
        f"NUMA Memory Bandwidth: {cpu_model}",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.915),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.01,
        f"STREAM Triad (3 arrays, {gib:.2f} GB)  |  {compiler}  |  commit {git_sha}",
        ha="center",
        fontsize=8.8,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.85])

    png_path = args.outdir / "cpu_stream_numa.png"
    svg_path = args.outdir / "cpu_stream_numa.svg"
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)

    print(f"Saved {png_path}")
    print(f"Saved {svg_path}")


if __name__ == "__main__":
    main()
