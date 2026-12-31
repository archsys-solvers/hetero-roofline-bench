#!/usr/bin/env python3
"""MPI_Allreduce scaling: annotated heatmaps (all 112 runs) + hyperfine run-stability boxplot.

  (a) Latency heatmap   : rows = 14 rank configs (1 node SHM + 2 nodes OPA), cols = 8 payloads
  (b) Bus BW heatmap    : same grid, so every measured point is visible (nothing sliced away)
  (c) Boxplot + strip   : hyperfine end-to-end wall time (n=3 per config) + PMU LLC miss rate
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb

import hrb_style as S

SIZES = [8, 64, 512, 4096, 32768, 262144, 2097152, 16777216]
SIZE_LABELS = ["8 B", "64 B", "512 B", "4 KiB", "32 KiB", "256 KiB", "2 MiB", "16 MiB"]

# Sequential maps built from the shared palette: warm = slow (latency), cool = fast (bandwidth)
CMAP_LAT = LinearSegmentedColormap.from_list("lat", ["#fbf4e9", S.SAND, S.AMBER, S.CLAY, "#6e2617"])
CMAP_BW = LinearSegmentedColormap.from_list("bw", ["#f3f8f7", "#d4e9e3", S.SAGE, S.LAGOON, S.OCEAN])


def load_allreduce(path: Path):
    rows = []
    with path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "placement": r["placement"],
                "ranks": int(r["ranks"]),
                "msg": int(r["msg_bytes"]),
                "lat": float(r["latency_us"]),
                "bw": float(r["bus_bw_gbs"]),
                "mpi": r["mpi_stack"].replace("mpirun ", "").strip(),
                "git": r["git_sha"],
            })
    if not rows:
        raise SystemExit(f"No data rows found in {path}")
    return rows


def load_hyperfine(path: Path):
    if not path.exists():
        return []
    with path.open("r") as f:
        data = json.load(f)
    groups = []
    for e in data["results"]:
        times = [m["time_wall_clock"]["value"] for m in e["measurements"]]
        summ = e["summary"]
        cm = summ.get("cache_misses", {}).get("mean", 0.0)
        cr = summ.get("cache_references", {}).get("mean", 0.0)
        groups.append({
            "label": e["name"].split(" ")[0] + "r",
            "times": times,
            "mean": summ["time_wall_clock"]["mean"],
            "std": summ["time_wall_clock"]["stddev"],
            "miss": (cm / cr * 100.0) if cr > 0 else None,
        })
    return groups


def build_grid(rows, metric):
    """Return (row_labels, matrix, n_intra). Missing cells stay None (never interpolated)."""
    keys = []
    for placement in ("intra_node", "inter_node"):
        for rk in sorted({r["ranks"] for r in rows if r["placement"] == placement}):
            keys.append((placement, rk))
    lookup = {(r["placement"], r["ranks"], r["msg"]): r[metric] for r in rows}
    matrix = [[lookup.get((p, rk, s)) for s in SIZES] for p, rk in keys]
    labels = [f"{rk}r" for _p, rk in keys]
    n_intra = sum(1 for p, _ in keys if p == "intra_node")
    return labels, matrix, n_intra


def text_color(rgba):
    r, g, b = to_rgb(rgba)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "white" if lum < 0.55 else S.INK


def fmt_lat(us):
    if us >= 1000:
        return f"{us / 1000:.1f}ms"
    if us >= 100:
        return f"{us:.0f}"
    if us >= 10:
        return f"{us:.1f}"
    return f"{us:.2f}"


def fmt_bw(gbs):
    if gbs >= 0.1:
        return f"{gbs:.2f}"
    return f"{gbs * 1000:.0f}M" if gbs >= 0.01 else f"{gbs * 1000:.1f}M"


def draw_heatmap(ax, fig, labels, matrix, n_intra, cmap, fmt, cbar_label, title):
    vals = [v for row in matrix for v in row if v is not None]
    norm = LogNorm(vmin=min(vals), vmax=max(vals))
    masked = [[(v if v is not None else float("nan")) for v in row] for row in matrix]

    im = ax.imshow(masked, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            if v is None:
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=6.8, color=S.GUIDE)
                continue
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=7.0,
                    fontweight="medium", color=text_color(cmap(norm(v))), family=S.MONO)

    # White cell gutters for a clean tiled look
    ax.set_xticks([x - 0.5 for x in range(1, len(SIZES))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(labels))], minor=True)
    ax.grid(which="minor", color="white", linewidth=1.4)
    ax.tick_params(which="minor", length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    # Separator between 1-node and 2-node groups
    ax.axhline(n_intra - 0.5, color=S.INK, linewidth=1.6)

    ax.set_xticks(range(len(SIZES)))
    ax.set_xticklabels(SIZE_LABELS, rotation=40, ha="right", fontsize=8.0)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.0)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("Message Size (FP64 MPI_SUM)")
    ax.set_title(title, pad=10)

    # Group labels in the left margin (axes-fraction x, data y) so they never touch tick labels
    n_total = len(labels)
    trans = ax.get_yaxis_transform()
    ax.text(-0.115, (n_intra - 1) / 2, "1 node (SHM)", transform=trans, ha="center", va="center",
            rotation=90, fontsize=8.2, fontweight="semibold", color=S.COOL_TEXT)
    ax.text(-0.115, n_intra + (n_total - n_intra - 1) / 2, "2 nodes (100G OPA)", transform=trans,
            ha="center", va="center", rotation=90, fontsize=8.2, fontweight="semibold", color=S.WARM_TEXT)

    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02)
    cb.set_label(cbar_label, fontsize=8.4)
    cb.ax.tick_params(labelsize=7.6)
    cb.ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
    cb.ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    cb.outline.set_visible(False)


def main():
    parser = argparse.ArgumentParser(description="Generate MPI_Allreduce heatmap + stability figure.")
    parser.add_argument("--input", type=Path, default=Path("results/mpi_allreduce.csv"))
    parser.add_argument("--hyperfine", type=Path, default=Path("results/mpi_allreduce_hyperfine.json"))
    parser.add_argument("--outdir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    rows = load_allreduce(args.input)
    hf = load_hyperfine(args.hyperfine)
    S.apply()

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16.2, 6.4), gridspec_kw={"width_ratios": [1.12, 1.12, 0.82]}
    )

    labels, lat, n_intra = build_grid(rows, "lat")
    _l, bw, _n = build_grid(rows, "bw")

    draw_heatmap(ax1, fig, labels, lat, n_intra, CMAP_LAT, fmt_lat,
                 "Latency (us, log scale)", "(a) Allreduce Latency (all 112 runs)")
    draw_heatmap(ax2, fig, labels, bw, n_intra, CMAP_BW, fmt_bw,
                 "Bus Bandwidth (GB/s, log; M = MB/s)", "(b) Effective Bus Bandwidth")

    # --- (c) hyperfine boxplot + raw strip + PMU LLC miss rate ---
    if hf:
        pos = list(range(1, len(hf) + 1))
        colors = [S.OCEAN, S.LAGOON, S.SAGE, S.AMBER, S.CLAY][: len(hf)]
        bp = ax3.boxplot([g["times"] for g in hf], positions=pos, widths=0.5, patch_artist=True,
                         showfliers=False,
                         medianprops={"color": S.INK, "linewidth": 1.8},
                         whiskerprops={"color": S.INK_SOFT, "linewidth": 1.0},
                         capprops={"color": S.INK_SOFT, "linewidth": 1.0})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.30)
            patch.set_edgecolor(c)
            patch.set_linewidth(1.3)
        for p, g, c in zip(pos, hf, colors):
            jit = [-0.09, 0.0, 0.09, -0.045, 0.045][: len(g["times"])]
            ax3.scatter([p + d for d in jit], g["times"], s=30, color=c,
                        edgecolor="white", linewidth=0.7, zorder=5)
            cv = g["std"] / g["mean"] * 100.0
            note = f"{g['mean']:.2f}s\n+/-{cv:.1f}%"
            if g["miss"] is not None:
                note += f"\nLLC {g['miss']:.0f}%"
            ax3.text(p, max(g["times"]) + 0.22, note, ha="center", va="bottom",
                     fontsize=7.3, color=S.INK_SOFT, family=S.MONO)
        ax3.set_xticks(pos)
        ax3.set_xticklabels([g["label"] for g in hf])
        top = max(max(g["times"]) for g in hf)
        ax3.set_ylim(0, top * 1.32)
        ax3.set_xlabel("Ranks on 2 nodes (hyperfine, 3 runs each)")
        ax3.set_ylabel("End-to-End Wall Time (s)")
        ax3.set_title("(c) Run Stability & LLC Miss Rate", pad=10)
        ax3.grid(axis="y")
        ax3.set_axisbelow(True)
    else:
        ax3.axis("off")
        ax3.text(0.5, 0.5, "hyperfine JSON not found", ha="center", va="center", color=S.GUIDE)

    S.suptitle(fig, "MPI_Allreduce Scaling: 1 Node Shared Memory vs. 2 Nodes 100G Omni-Path (up to 96 Cores)")
    S.footer(fig, f"FP64 MPI_SUM, 8 B to 16 MiB, worst-rank latency  |  {rows[0]['mpi']}  |  commit {rows[0]['git']}")
    fig.tight_layout(rect=[0, 0.035, 1, 0.94])

    S.save(fig, args.outdir, "mpi_allreduce")


if __name__ == "__main__":
    main()
