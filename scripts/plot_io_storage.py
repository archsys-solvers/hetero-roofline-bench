#!/usr/bin/env python3
"""Plot storage tier I/O profile with modern editorial chart archetypes.

Panels:
  (a) Sequential write bandwidth vs. block size (log-Y, clean human ticks, no fake interpolation)
  (b) 1-stream vs. 8-stream throughput at 16 MiB (horizontal dumbbell / connected-dot chart)
  (c) Small-file metadata throughput (horizontal grouped bars, log-X)
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

import hrb_style as S

# Tier palette: on-node = COOL, network filesystems = WARM
TIERS = [
    ("local", "/local (node XFS)", S.OCEAN, "o"),
    ("scratch", "/scratch (BeeGFS)", S.AMBER, "s"),
    ("data", "/data (NFS)", S.CLAY, "D"),
]
BLOCKS = [65536, 1048576, 16777216]
BLOCK_LABELS = ["64 KiB", "1 MiB", "16 MiB"]


def load_rows(csv_path: Path):
    rows = []
    with csv_path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            r["block_bytes"] = int(r["block_bytes"])
            r["streams"] = int(r["streams"])
            r["median_gbs"] = float(r["median_gbs"])
            r["best_gbs"] = float(r["best_gbs"])
            r["ops_per_sec"] = float(r["ops_per_sec"])
            rows.append(r)
    if not rows:
        raise SystemExit(f"No data rows found in {csv_path}")
    return rows


def pick(rows, tier, test, block=None, streams=None):
    for r in rows:
        if r["tier"] != tier or r["test"] != test:
            continue
        if block is not None and r["block_bytes"] != block:
            continue
        if streams is not None and r["streams"] != streams:
            continue
        return r
    return None


def fmt_bw(v: float) -> str:
    if v >= 1.0:
        return f"{v:.2f} GB/s"
    if v >= 0.1:
        return f"{v:.2f} GB/s"
    return f"{v * 1000:.0f} MB/s"


def fmt_bw_short(v: float) -> str:
    if v >= 0.1:
        return f"{v:.2f}"
    return f"{v * 1000:.0f}M"


def fmt_ops(v: float) -> str:
    if v >= 1e6:
        return f"{v / 1e6:.2f}M"
    if v >= 1e4:
        return f"{v / 1e3:.0f}k"
    if v >= 1e3:
        return f"{v / 1e3:.1f}k"
    return f"{v:.0f}"


def main():
    parser = argparse.ArgumentParser(description="Generate storage tier I/O figure from CSV.")
    parser.add_argument("--input", type=Path, default=Path("results/io_storage_bw.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    rows = load_rows(args.input)
    S.apply()

    present = [t for t in TIERS if any(r["tier"] == t[0] for r in rows)]
    node = rows[0]["node"]
    git_sha = rows[0]["git_sha"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.6, 5.1), gridspec_kw={"width_ratios": [1.05, 1.15, 1.05]}
    )

    # =========================================================================
    # Panel (a): Sequential Write Bandwidth vs. Block Size (Log-Y)
    # =========================================================================
    ax1.axhspan(0.001, 0.1, color=S.BAND_WARM, alpha=0.55, zorder=0)
    ax1.axhspan(0.1, 8.0, color=S.BAND_COOL, alpha=0.35, zorder=0)
    ax1.axhline(0.1, color=S.GUIDE, linestyle=":", linewidth=0.9, zorder=1)
    ax1.text(2.18, 0.125, "High-throughput (> 0.1 GB/s)", fontsize=7.6, color=S.COOL_TEXT,
             ha="right", va="bottom", fontweight="semibold")
    ax1.text(2.18, 0.075, "Congested shared NFS", fontsize=7.6, color=S.WARM_TEXT,
             ha="right", va="top", fontweight="semibold")

    xs = list(range(len(BLOCKS)))
    for tier, _label, color, marker in present:
        vals = [pick(rows, tier, "seq_write", b, 1) for b in BLOCKS]
        pts = [(x, r["median_gbs"]) for x, r in zip(xs, vals) if r is not None]
        if not pts:
            continue
        # Connect consecutive measured block sizes with solid line; dashed if a middle block timed out
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            ls = "-" if (x1 - x0) == 1 else ":"
            ax1.plot([x0, x1], [y0, y1], linestyle=ls, color=color, linewidth=2.2, zorder=3)
        ax1.scatter(
            [p[0] for p in pts], [p[1] for p in pts],
            marker=marker, s=48, color=color, edgecolor="white", linewidth=0.8, zorder=4,
        )

        # Clean non-overlapping value labels at first and last measured point
        x_first, y_first = pts[0]
        x_last, y_last = pts[-1]
        if tier == "local":
            ax1.text(x_first + 0.08, y_first * 1.25, fmt_bw(y_first), fontsize=8.0,
                     fontweight="semibold", color=S.COOL_TEXT, ha="left", va="bottom")
            ax1.text(x_last - 0.06, y_last * 0.72, fmt_bw(y_last), fontsize=8.0,
                     fontweight="semibold", color=S.COOL_TEXT, ha="right", va="top")
        elif tier == "scratch":
            ax1.text(x_first + 0.08, y_first * 0.68, fmt_bw(y_first), fontsize=8.0,
                     fontweight="semibold", color=S.AMBER_TEXT, ha="left", va="top")
            ax1.text(x_last - 0.05, y_last * 1.22, fmt_bw(y_last), fontsize=8.2,
                     fontweight="semibold", color=S.AMBER_TEXT, ha="right", va="bottom")
        else:
            ax1.text(x_first - 0.02, y_first * 1.55, fmt_bw(y_first), fontsize=8.0,
                     fontweight="semibold", color=S.WARM_TEXT, ha="left", va="bottom")
            if len(pts) > 1:
                ax1.text(x_last - 0.04, y_last * 1.42, fmt_bw(y_last), fontsize=8.0,
                         fontweight="semibold", color=S.WARM_TEXT, ha="right", va="bottom")

    ax1.set_yscale("log")
    yt = [0.002, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 4.0]
    ax1.set_yticks(yt)
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: f"{v:g}" if v >= 0.1 else f"{int(round(v * 1000))}M"
    ))
    ax1.yaxis.set_minor_locator(ticker.NullLocator())
    ax1.set_ylim(0.0015, 7.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(BLOCK_LABELS)
    ax1.set_xlim(-0.28, 2.28)
    ax1.set_xlabel("Block Size (1 stream, O_DIRECT)")
    ax1.set_ylabel("Write Bandwidth (GB/s, median)")
    ax1.set_title("(a) Write Scaling vs. Block Size", pad=10)
    ax1.grid(axis="y", which="major")
    ax1.set_axisbelow(True)

    # =========================================================================
    # Panel (b): 1-Stream vs. 8-Stream Throughput (Horizontal Dumbbell Chart)
    # =========================================================================
    spec_rows = [
        ("scratch", "seq_write", "/scratch  Write", S.AMBER, S.AMBER_TEXT),
        ("scratch", "seq_read",  "/scratch  Read",  S.AMBER, S.AMBER_TEXT),
        ("local",   "seq_read",  "/local  Read",    S.OCEAN, S.COOL_TEXT),
        ("local",   "seq_write", "/local  Write",   S.OCEAN, S.COOL_TEXT),
        ("data",    "seq_read",  "/data  Read",     S.CLAY,  S.WARM_TEXT),
        ("data",    "seq_write", "/data  Write",    S.CLAY,  S.WARM_TEXT),
    ]
    active_b = []
    for tier, test, label, color, tcolor in spec_rows:
        r1 = pick(rows, tier, test, 16777216, 1)
        r8 = pick(rows, tier, test, 16777216, 8)
        if r1 is not None or r8 is not None:
            active_b.append((label, color, tcolor, r1, r8))

    y_pos = list(range(len(active_b) - 1, -1, -1))
    xmax_b = 0.0
    for y, (label, color, tcolor, r1, r8) in zip(y_pos, active_b):
        if y % 2 == 0:
            ax2.axhspan(y - 0.42, y + 0.42, color=S.BAND_NEUTRAL, alpha=0.55, zorder=0)
        v1 = r1["median_gbs"] if r1 is not None else None
        v8 = r8["median_gbs"] if r8 is not None else None
        if v1 is not None and v8 is not None:
            ax2.plot([v1, v8], [y, y], color=color, linewidth=3.2, alpha=0.85, solid_capstyle="round", zorder=2)
            ax2.scatter([v1], [y], s=58, facecolor="white", edgecolor=color, linewidth=1.8, zorder=4)
            ax2.scatter([v8], [y], s=58, facecolor=color, edgecolor="white", linewidth=0.9, zorder=5)
            hi, lo = max(v1, v8), min(v1, v8)
            xmax_b = max(xmax_b, hi)
            if hi - lo >= 0.30:
                ax2.text(hi + 0.09, y, fmt_bw_short(hi), va="center", ha="left",
                         fontsize=8.1, fontweight="semibold", color=tcolor)
                ax2.text(max(lo - 0.09, 0.03), y, fmt_bw_short(lo), va="center", ha="right",
                         fontsize=8.0, color=S.INK_SOFT)
            else:
                ax2.text(hi + 0.09, y, fmt_bw(v8), va="center", ha="left",
                         fontsize=8.1, fontweight="semibold", color=tcolor)
        elif v1 is not None:
            ax2.scatter([v1], [y], s=58, facecolor="white", edgecolor=color, linewidth=1.8, zorder=4)
            xmax_b = max(xmax_b, v1)
            ax2.text(v1 + 0.09, y, f"{fmt_bw(v1)} (1s)", va="center", ha="left",
                     fontsize=8.0, fontweight="semibold", color=tcolor)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([item[0] for item in active_b], fontsize=8.8)
    ax2.set_xlim(-0.08, max(xmax_b * 1.24, 3.8))
    ax2.set_ylim(-0.6, len(active_b) - 0.4)
    ax2.set_xlabel("Aggregate Bandwidth (GB/s, 16 MiB O_DIRECT)")
    ax2.set_title("(b) 1-Stream vs. 8-Stream Throughput", pad=10)
    ax2.grid(axis="x")
    ax2.set_axisbelow(True)

    # Clean marker legend in bottom-right whitespace
    h_b = [
        plt.Line2D([], [], marker="o", linestyle="none", markersize=6.5,
                   markerfacecolor="white", markeredgecolor=S.INK, markeredgewidth=1.6, label="1 stream"),
        plt.Line2D([], [], marker="o", linestyle="none", markersize=6.5,
                   markerfacecolor=S.INK, markeredgecolor="white", markeredgewidth=0.8, label="8 streams"),
    ]
    ax2.legend(handles=h_b, loc="lower right", frameon=True, facecolor="white",
               edgecolor=S.GRID, framealpha=0.95, fontsize=8.2)

    # =========================================================================
    # Panel (c): Small-File Metadata Throughput (Horizontal Grouped Bars, Log-X)
    # =========================================================================
    meta_ops = [("meta_stat", "stat"), ("meta_unlink", "unlink"), ("meta_create", "create")]
    meta_tiers = [t for t in present if any(pick(rows, t[0], m[0]) is not None for m in meta_ops)]
    n_mt = max(len(meta_tiers), 1)
    bar_h = 0.72 / n_mt
    ymax_ops = 0.0

    for g, (mkey, _mlab) in enumerate(meta_ops):
        y_center = len(meta_ops) - 1 - g
        for i, (tier, _tlab, color, _m) in enumerate(meta_tiers):
            r = pick(rows, tier, mkey)
            if r is None:
                continue
            v = r["ops_per_sec"]
            ymax_ops = max(ymax_ops, v)
            y_bar = y_center + ((n_mt - 1) / 2.0 - i) * bar_h
            ax3.barh(y_bar, v, height=bar_h * 0.86, color=color, edgecolor="white", linewidth=0.6, zorder=3)
            ax3.text(v * 1.18, y_bar, fmt_ops(v), va="center", ha="left",
                     fontsize=8.1, fontweight="semibold", color=S.INK)

    ax3.set_xscale("log")
    ax3.set_xlim(100, max(ymax_ops * 5.0, 5e6))
    ax3.xaxis.set_major_locator(ticker.LogLocator(base=10, numticks=6))
    ax3.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"
    ))
    ax3.xaxis.set_minor_locator(ticker.NullLocator())
    ax3.set_yticks([len(meta_ops) - 1 - g for g in range(len(meta_ops))])
    ax3.set_yticklabels([ml for _k, ml in meta_ops], fontsize=9.0)
    ax3.set_xlabel("Metadata Operations / s (1,000 files)")
    ax3.set_title("(c) Small-File Metadata Speed", pad=10)
    ax3.grid(axis="x", which="major")
    ax3.set_axisbelow(True)

    # =========================================================================
    # Shared Header, Legend & Provenance Footer
    # =========================================================================
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=2.4, markersize=6.2)
               for _t, _l, c, m in present]
    labels = [l for _t, l, _c, _m in present]

    S.suptitle(fig, f"Storage Tier I/O Profile: Node-Local XFS vs. Parallel BeeGFS vs. Shared NFS ({node})", y=0.98)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.918), ncol=len(present))

    skipped_note = ""
    if any(t[0] == "data" for t in present) and pick(rows, "data", "seq_write", 1048576, 1) is None:
        skipped_note = "  |  /data 1 MiB timed out (>600s, dashed gap)"
    S.footer(fig, f"storage_bw (O_DIRECT, median of 3 runs)  |  commit {git_sha}{skipped_note}")
    fig.tight_layout(rect=[0, 0.045, 1, 0.865])

    S.save(fig, args.outdir, "io_storage_bw")


if __name__ == "__main__":
    main()
