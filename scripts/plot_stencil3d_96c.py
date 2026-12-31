#!/usr/bin/env python3
"""Plot 96-core Hybrid MPI + OpenMP 3D Heat Stencil scaling and Roofline placement."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import hrb_style as S


def load_stencil(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            for k in ("nodes", "ranks", "threads", "total_cores", "nx", "ny", "nz", "steps"):
                r[k] = int(r[k])
            for k in ("elapsed_sec", "comm_sec", "comm_pct", "gcells_s", "gflops", "eff_bw_gbs", "l2_err"):
                r[k] = float(r[k])
            rows.append(r)
    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")
    return rows


def load_stream_peak(csv_path: Path) -> float:
    if not csv_path.exists():
        return 159.63
    with csv_path.open("r", newline="") as f:
        return max(float(r["bandwidth_gbs"]) for r in csv.DictReader(f))


def load_compute_peak(csv_path: Path) -> float:
    if not csv_path.exists():
        return 3639.89
    with csv_path.open("r", newline="") as f:
        return max(float(r["gflops"]) for r in csv.DictReader(f))


def pick_best(rows, label: str, halo=None):
    cand = [r for r in rows if r["config_label"] == label and (halo is None or r["halo"] == halo)]
    if not cand:
        return None
    return max(cand, key=lambda r: r["gcells_s"])


def main():
    parser = argparse.ArgumentParser(description="Generate 96-core 3D Stencil Roofline & scaling figure.")
    parser.add_argument("--input", type=Path, default=Path("results/stencil3d_mpi_96c.csv"))
    parser.add_argument("--stream-csv", type=Path, default=Path("results/cpu_stream_numa.csv"))
    parser.add_argument("--roofline-csv", type=Path, default=Path("results/cpu_fp64_roofline.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    rows = load_stencil(args.input)
    bw_1n = load_stream_peak(args.stream_csv)
    gf_1n = load_compute_peak(args.roofline_csv)
    S.apply()

    mpi_stack = rows[0]["mpi_stack"].replace("mpirun ", "").strip()
    compiler = rows[0]["compiler"]
    git_sha = rows[0]["git_sha"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0, 1.15]}
    )

    # =========================================================================
    # Panel (a): 512^3 Strong Scaling Showdown (Horizontal Bars, Compute vs Comm)
    # =========================================================================
    order_a = [
        ("2n_4r_x_24t", "2n: 4r x 24t (Hybrid NUMA)", S.OCEAN),
        ("2n_8r_x_12t", "2n: 8r x 12t (Hybrid)",      S.LAGOON),
        ("2n_96r_x_1t", "2n: 96r x 1t (Flat MPI)",    S.CLAY),
        ("2n_2r_x_48t", "2n: 2r x 48t (Cross-NUMA)",  S.AMBER),
        ("1n_2r_x_24t", "1n: 2r x 24t (Hybrid NUMA)", S.SAGE),
        ("1n_48r_x_1t", "1n: 48r x 1t (Flat MPI)",    S.SAND),
        ("1n_1r_x_48t", "1n: 1r x 48t (Pure OpenMP)", S.GUIDE),
    ]
    items_a = [(lbl, col, pick_best(rows, key)) for key, lbl, col in order_a]
    items_a = [(lbl, col, r) for lbl, col, r in items_a if r is not None]

    y_a = list(range(len(items_a) - 1, -1, -1))
    max_gc = max(r["gcells_s"] for _l, _c, r in items_a)
    for y, (lbl, col, r) in zip(y_a, items_a):
        gc = r["gcells_s"]
        ax1.barh(y, gc, height=0.64, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        note = f"{gc:.2f}"
        if r["comm_pct"] >= 15.0:
            note += f" ({r['comm_pct']:.0f}% comm)"
        ax1.text(gc + 0.25, y, note, va="center", ha="left", fontsize=8.0,
                 fontweight="semibold", color=S.INK)

    ax1.axhline(2.5, color=S.GUIDE, linestyle=":", linewidth=0.9, zorder=2)
    ax1.text(max_gc * 1.28, 2.65, "2 nodes (96c)", fontsize=7.6, color=S.COOL_TEXT,
             ha="right", va="bottom", fontweight="semibold")
    ax1.text(max_gc * 1.28, 2.30, "1 node (48c)", fontsize=7.6, color=S.INK_SOFT,
             ha="right", va="top", fontweight="semibold")

    ax1.set_yticks(y_a)
    ax1.set_yticklabels([lbl for lbl, _c, _r in items_a], fontsize=8.3)
    ax1.set_xlim(0, max_gc * 1.35)
    ax1.set_xlabel("Throughput (GCell/s, 512^3 = 2.15 GB)")
    ax1.set_title("(a) Strong Scaling: Hybrid vs. Flat MPI", pad=10)
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)

    # =========================================================================
    # Panel (b): Weak Scaling 512x512x1024 (4.30 GB), Blocking vs. Overlap
    # =========================================================================
    r_1n_base = pick_best(rows, "1n_2r_x_24t")
    ideal_2n_bw = 2.0 * r_1n_base["eff_bw_gbs"] if r_1n_base else 262.16

    weak_groups = [
        ("2n_4r_x_24t_weak", "4r x 24t\n(Hybrid NUMA)"),
        ("2n_96r_x_1t_weak", "96r x 1t\n(Flat MPI)"),
        ("2n_2r_x_48t_weak", "2r x 48t\n(Cross-NUMA)"),
    ]
    w_bar = 0.34
    for i, (key, glabel) in enumerate(weak_groups):
        rb = pick_best(rows, key, "blocking")
        ro = pick_best(rows, key, "overlap")
        if rb is not None and ro is not None:
            ax2.bar(i - w_bar / 2, rb["eff_bw_gbs"], width=w_bar * 0.9, color=S.AMBER,
                    edgecolor="white", linewidth=0.6, zorder=3, label="Blocking (Sendrecv)" if i == 0 else None)
            ax2.bar(i + w_bar / 2, ro["eff_bw_gbs"], width=w_bar * 0.9, color=S.OCEAN,
                    edgecolor="white", linewidth=0.6, zorder=3, label="Non-blocking (Overlap)" if i == 0 else None)
            ax2.text(i - w_bar / 2, rb["eff_bw_gbs"] + 5, f"{rb['eff_bw_gbs']:.0f}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="semibold", color=S.AMBER_TEXT)
            ax2.text(i + w_bar / 2, ro["eff_bw_gbs"] + 5, f"{ro['eff_bw_gbs']:.0f}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="semibold", color=S.COOL_TEXT)
        elif ro is not None:
            ax2.bar(i, ro["eff_bw_gbs"], width=w_bar * 0.9, color=S.OCEAN,
                    edgecolor="white", linewidth=0.6, zorder=3)
            ax2.text(i, ro["eff_bw_gbs"] + 5, f"{ro['eff_bw_gbs']:.0f}",
                     ha="center", va="bottom", fontsize=8.0, fontweight="semibold", color=S.COOL_TEXT)

    ax2.axhline(ideal_2n_bw, color=S.GUIDE, linestyle="--", linewidth=1.2, zorder=2)
    ax2.text(2.42, ideal_2n_bw + 6, f"Ideal 2n ({ideal_2n_bw:.0f} GB/s)",
             ha="right", va="bottom", fontsize=7.8, color=S.INK_SOFT, fontweight="semibold")

    r_w_best = pick_best(rows, "2n_4r_x_24t_weak", "overlap")
    if r_w_best is not None:
        eff_pct = (r_w_best["eff_bw_gbs"] / ideal_2n_bw) * 100.0
        ax2.annotate(
            f"{eff_pct:.1f}% weak-scale eff.\n(comm {r_w_best['comm_pct']:.1f}%)",
            xy=(0 + w_bar / 2 + 0.08, r_w_best["eff_bw_gbs"] + 16),
            xytext=(1.12, 298),
            ha="center",
            arrowprops={"arrowstyle": "->", "lw": 0.9, "color": S.OCEAN},
            fontsize=7.9,
            fontweight="semibold",
            color=S.COOL_TEXT,
        )

    ax2.set_xticks(range(len(weak_groups)))
    ax2.set_xticklabels([g[1] for g in weak_groups], fontsize=8.3)
    ax2.set_xlim(-0.55, 2.55)
    ax2.set_ylim(0, 345)
    ax2.set_ylabel("Effective Bandwidth (GB/s, 16 B/cell)")
    ax2.set_title("(b) Weak Scaling (4.30 GB) & Halo Overlap", pad=10)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=S.GRID, framealpha=0.95, fontsize=8.0)

    # =========================================================================
    # Panel (c): Empirical 1-Node vs. 2-Node Roofline with Real Stencil Points
    # =========================================================================
    x_min, x_max = 0.08, 120.0
    xs = [x_min * ((x_max / x_min) ** (i / 299.0)) for i in range(300)]
    roof_1n = [min(bw_1n * x, gf_1n) for x in xs]
    roof_2n = [min(2.0 * bw_1n * x, 2.0 * gf_1n) for x in xs]

    ax3.axvspan(x_min, gf_1n / bw_1n, color=S.BAND_COOL, alpha=0.45, zorder=0)
    ax3.axvspan(gf_1n / bw_1n, x_max, color=S.BAND_WARM, alpha=0.45, zorder=0)

    ax3.loglog(xs, roof_2n, color=S.OCEAN, linewidth=2.0, zorder=2,
               label=f"2-Node Roof ({2 * bw_1n:.0f} GB/s | {2 * gf_1n / 1000:.2f} TF/s)")
    ax3.loglog(xs, roof_1n, color=S.GUIDE, linestyle="--", linewidth=1.4, zorder=2,
               label=f"1-Node Roof ({bw_1n:.0f} GB/s | {gf_1n / 1000:.2f} TF/s)")

    oi_stencil = 0.50  # 8 FLOPs / 16 Bytes algorithmic minimum
    ax3.axvline(oi_stencil, color=S.GUIDE, linestyle=":", linewidth=0.9, zorder=1)

    pts_c = [
        ("2n_4r_x_24t_weak", "overlap", "2n Hybrid (122 GF/s)", S.OCEAN, "D", 70, (2.2, 205)),
        ("2n_96r_x_1t",      "overlap", "2n Flat MPI (79 GF/s)", S.CLAY, "s", 54, (2.2, 92)),
        ("1n_2r_x_24t",      "overlap", "1n Hybrid (66 GF/s)", S.LAGOON, "o", 54, (2.2, 42)),
        ("1n_1r_x_48t",      "overlap", "1n OpenMP (33 GF/s)", S.AMBER, "^", 54, (2.2, 19)),
    ]
    for key, halo, label, col, mk, sz, xy_txt in pts_c:
        r = pick_best(rows, key, halo)
        if r is None:
            continue
        ax3.scatter([oi_stencil], [r["gflops"]], marker=mk, s=sz, color=col,
                    edgecolor="white", linewidth=0.8, zorder=5)
        ax3.annotate(
            label,
            xy=(oi_stencil, r["gflops"]),
            xytext=xy_txt,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "->", "lw": 0.85, "color": col},
            fontsize=7.8,
            fontweight="semibold",
            color=col if col != S.AMBER else S.AMBER_TEXT,
        )

    ax3.text(oi_stencil, 9.5, "OI = 0.50", ha="center", va="bottom",
             fontsize=7.6, color=S.INK_SOFT, fontweight="semibold")

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(x_min, x_max)
    ax3.set_ylim(8.0, 14000.0)
    ax3.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax3.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v):,}" if v >= 1 else f"{v:g}"))
    ax3.set_xlabel("Operational Intensity (FLOP / Byte)")
    ax3.set_ylabel("Attainable Performance (GFLOP/s, FP64)")
    ax3.set_title("(c) Solver Placement on Empirical Roofline", pad=10)
    ax3.grid(True, which="major")
    ax3.set_axisbelow(True)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=S.GRID, framealpha=0.95, fontsize=7.6)

    S.suptitle(fig, "96-Core Hybrid MPI + OpenMP 3D Heat Equation Solver (2x Dual-Socket Xeon + 100G Omni-Path)", y=0.98)
    S.footer(fig, f"7-pt FP64 stencil (pad=520, ty=8, L2=1.67e-9 / 6.45e-10)  |  {mpi_stack}  |  {compiler}  |  commit {git_sha}")
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])

    S.save(fig, args.outdir, "stencil3d_mpi_96c")


if __name__ == "__main__":
    main()
