#!/usr/bin/env python3
"""Plot empirical FP64 AVX-512 CPU Roofline from CSV benchmark data."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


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
        "font.size": 9.3,
        "axes.labelsize": 10.0,
        "axes.titlesize": 11.0,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.5,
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


def load_roofline_csv(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="") as f:
        for row in csv.DictReader(f):
            row["oi"] = float(row["oi_flop_per_byte"])
            row["gflops"] = float(row["gflops"])
            row["bandwidth_gbs"] = float(row["bandwidth_gbs"])
            row["threads"] = int(row["threads"])
            rows.append(row)
    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")
    return rows


def load_stream_peak(stream_csv: Path):
    if not stream_csv.exists():
        return None
    best = None
    with stream_csv.open("r", newline="") as f:
        for row in csv.DictReader(f):
            bw = float(row["bandwidth_gbs"])
            gf = float(row["gflops"])
            if best is None or bw > best["bandwidth_gbs"]:
                best = {"bandwidth_gbs": bw, "gflops": gf, "oi": 2.0 / 24.0}
    return best


def main():
    parser = argparse.ArgumentParser(description="Generate empirical CPU FP64 Roofline figure.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/cpu_fp64_roofline.csv"),
        help="Input Roofline CSV (default: results/cpu_fp64_roofline.csv)",
    )
    parser.add_argument(
        "--stream-csv",
        type=Path,
        default=Path("results/cpu_stream_numa.csv"),
        help="Optional STREAM Triad CSV for peak memory roof overlay",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/figures"),
        help="Output directory for PDF/PNG/SVG figures (default: results/figures)",
    )
    args = parser.parse_args()

    rows = load_roofline_csv(args.input)
    stream_peak = load_stream_peak(args.stream_csv)
    args.outdir.mkdir(parents=True, exist_ok=True)
    setup_style()

    dram_pts = sorted([r for r in rows if r["regime"] == "dram_sweep"], key=lambda r: r["oi"])
    peak_pts = sorted([r for r in rows if r["regime"] == "fma_peak"], key=lambda r: r["oi"])

    cpu_model = clean_cpu_name(rows[0]["cpu_model"])
    compiler = rows[0]["compiler"]
    git_sha = rows[0]["git_sha"]
    threads = rows[0]["threads"]

    # Empirical roofs directly from measured CSV data
    dram_bw = max(r["bandwidth_gbs"] for r in dram_pts)
    peak_gflops = max(r["gflops"] for r in rows)
    ridge_oi = peak_gflops / dram_bw

    fig, ax = plt.subplots(figsize=(9.8, 5.5))

    x_min, x_max = 0.05, 800.0
    y_min, y_max = 5.0, 12000.0

    # Shaded Memory-Bound vs. Compute-Bound hardware regimes
    ax.axvspan(x_min, ridge_oi, color=TEAL, alpha=0.08, zorder=0)
    ax.axvspan(ridge_oi, x_max, color=AMBER, alpha=0.07, zorder=0)
    ax.axvline(x=ridge_oi, color=SLATE, linestyle=":", linewidth=1.1, alpha=0.85, zorder=1)

    # Build smooth log-spaced roof envelope curve
    n_grid = 400
    xs = [x_min * ((x_max / x_min) ** (i / (n_grid - 1))) for i in range(n_grid)]
    roof_dram = [min(dram_bw * x, peak_gflops) for x in xs]

    ax.loglog(
        xs,
        roof_dram,
        color=CRIMSON,
        linewidth=2.1,
        zorder=3,
        label=f"Empirical Roof ({dram_bw:.1f} GB/s DRAM | {peak_gflops / 1000.0:.2f} TFLOP/s FP64)",
    )

    if stream_peak is not None:
        roof_stream = [min(stream_peak["bandwidth_gbs"] * x, peak_gflops) for x in xs]
        ax.loglog(
            xs,
            roof_stream,
            color=TEAL,
            linestyle="--",
            linewidth=1.4,
            zorder=2,
            label=f"STREAM Triad Peak Roof ({stream_peak['bandwidth_gbs']:.1f} GB/s)",
        )
        ax.scatter(
            [stream_peak["oi"]],
            [stream_peak["gflops"]],
            marker="D",
            s=58,
            color=AMBER,
            edgecolor="#222222",
            linewidth=0.7,
            zorder=5,
            label=f"STREAM Triad ({stream_peak['gflops']:.1f} GFLOP/s @ 0.083 FLOP/B)",
        )

    ax.scatter(
        [r["oi"] for r in dram_pts],
        [r["gflops"] for r in dram_pts],
        marker="o",
        s=52,
        color=NAVY,
        edgecolor="#ffffff",
        linewidth=0.6,
        zorder=5,
        label="Measured DRAM Sweep (1.02 GB, OI = 0.125 to 64)",
    )
    if peak_pts:
        ax.scatter(
            [r["oi"] for r in peak_pts],
            [r["gflops"] for r in peak_pts],
            marker="^",
            s=62,
            color=GREEN,
            edgecolor="#ffffff",
            linewidth=0.6,
            zorder=5,
            label="Measured L1/L2 FMA Ceiling (AVX-512 zmm)",
        )

    # Regime headers inside clean top whitespace
    ax.text(
        math.sqrt(x_min * ridge_oi),
        8200,
        "Memory-Bound Regime",
        fontsize=8.6,
        color=NAVY,
        ha="center",
        fontweight="bold",
    )
    ax.text(
        math.sqrt(ridge_oi * x_max),
        8200,
        "Compute-Bound Regime",
        fontsize=8.6,
        color="#9a6700",
        ha="center",
        fontweight="bold",
    )

    # Key annotations placed strictly in open whitespace
    ax.annotate(
        f"AVX-512 Peak: {peak_gflops:,.0f} GFLOP/s ({peak_gflops / 1000.0:.2f} TFLOP/s)",
        xy=(64.0, peak_gflops),
        xytext=(145.0, 5600),
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": CRIMSON},
        fontsize=8.1,
        fontweight="bold",
        color=CRIMSON,
    )
    ax.annotate(
        f"Ridge Point: I* = {ridge_oi:.1f} FLOP/B",
        xy=(ridge_oi, peak_gflops),
        xytext=(1.6, 2600),
        ha="center",
        arrowprops={"arrowstyle": "->", "lw": 0.9, "color": SLATE},
        fontsize=8.2,
        fontweight="bold",
        color="#444444",
    )
    ax.text(
        0.52,
        92,
        f"DRAM slope: {dram_bw:.1f} GB/s",
        rotation=33.5,
        fontsize=8.0,
        color=NAVY,
        fontweight="bold",
        ha="center",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
    ax.grid(True, which="major", linestyle="--", linewidth=0.55, alpha=0.4)
    ax.set_axisbelow(True)

    ax.set_xlabel("Operational Intensity (FLOP / Byte)")
    ax.set_ylabel("Attainable Performance (GFLOP/s, FP64)")
    ax.set_title(
        f"Empirical FP64 Roofline: {cpu_model} ({threads} Cores)",
        fontsize=11.3,
        fontweight="bold",
        pad=12,
    )

    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#dddddd",
        framealpha=0.94,
    )

    fig.text(
        0.5,
        0.012,
        f"AVX-512 FMA (-mprefer-vector-width=512)  |  {compiler}  |  commit {git_sha}",
        ha="center",
        fontsize=8.3,
        color="#555555",
    )
    fig.tight_layout(rect=[0, 0.035, 1, 0.98])

    pdf_path = args.outdir / "cpu_fp64_roofline.pdf"
    png_path = args.outdir / "cpu_fp64_roofline.png"
    svg_path = args.outdir / "cpu_fp64_roofline.svg"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    fig.savefig(svg_path)
    plt.close(fig)

    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Saved {svg_path}")


if __name__ == "__main__":
    main()
