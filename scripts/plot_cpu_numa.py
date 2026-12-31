#!/usr/bin/env python3
"""CPU STREAM Triad on a dual-socket node: thread scaling + effect of placement and first touch.

  (a) Area chart of bandwidth vs. threads with the 1-socket and 2-socket ceilings marked
  (b) Dumbbell chart: how each placement changes going from 24 to 48 threads
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

import hrb_style as S


def load_rows(path: Path):
    rows = []
    with path.open("r", newline="") as f:
        for r in csv.DictReader(f):
            rows.append({
                "bind": r["omp_bind"],
                "ft": r["first_touch"],
                "t": int(r["threads"]),
                "bw": float(r["bandwidth_gbs"]),
                "cpu": r["cpu_model"],
                "cc": r["compiler"],
                "git": r["git_sha"],
                "bytes": int(r["bytes_total"]),
            })
    if not rows:
        raise SystemExit(f"No data rows found in {path}")
    return rows


def series(rows, bind, ft):
    return sorted([r for r in rows if r["bind"] == bind and r["ft"] == ft], key=lambda r: r["t"])


def get(rows, bind, ft, t):
    for r in rows:
        if r["bind"] == bind and r["ft"] == ft and r["t"] == t:
            return r["bw"]
    return None


def clean_cpu(name: str) -> str:
    return name.replace("(R)", "").replace("(TM)", "").replace(" CPU ", " ").replace("  ", " ").strip()


def main():
    parser = argparse.ArgumentParser(description="Generate CPU NUMA STREAM figure from CSV.")
    parser.add_argument("--input", type=Path, default=Path("results/cpu_stream_numa.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()

    rows = load_rows(args.input)
    S.apply()

    spread = series(rows, "spread", "parallel")
    close = series(rows, "close", "parallel")
    peak = max(r["bw"] for r in rows)
    one_socket = get(rows, "spread", "parallel", 24) or 82.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.0), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # ---------------- (a) scaling area chart ----------------
    xs = [r["t"] for r in spread]
    ys = [r["bw"] for r in spread]
    ax1.fill_between(xs, ys, color=S.BAND_COOL, zorder=1)
    ax1.plot(xs, ys, color=S.OCEAN, marker="o", zorder=3, label="spread")
    ax1.plot([r["t"] for r in close], [r["bw"] for r in close], color=S.LAGOON, marker="s",
             linestyle="--", zorder=4, label="close")

    for y, txt, col in ((peak, f"node peak {peak:.0f} GB/s", S.COOL_TEXT),
                        (one_socket, f"one socket ~{one_socket:.0f} GB/s", S.INK_SOFT)):
        ax1.axhline(y, color=S.GUIDE, linestyle=":", linewidth=1.0, zorder=2)
        ax1.text(1.0, y + 3.0, txt, fontsize=8.0, color=col, ha="left", va="bottom")

    # The plateau: spread with 12 or 24 threads only lands on even CPU ids (socket 0)
    ax1.annotate("", xy=(24, one_socket - 6), xytext=(12, one_socket - 6),
                 arrowprops={"arrowstyle": "-", "color": S.CLAY, "lw": 1.4})
    ax1.text(18, one_socket - 10, "flat: spread keeps all\nthreads on socket 0",
             ha="center", va="top", fontsize=8.0, color=S.WARM_TEXT)

    ax1.annotate(f"{peak:.1f} GB/s with only 24 threads",
                 xy=(24, peak), xytext=(29, 178), ha="left", va="center", fontsize=8.2,
                 fontweight="semibold", color=S.COOL_TEXT,
                 arrowprops={"arrowstyle": "->", "lw": 0.9, "color": S.LAGOON})

    ax1.set_xticks([1, 4, 8, 12, 24, 36, 48])
    ax1.set_xlim(0, 50)
    ax1.set_ylim(0, 195)
    ax1.set_xlabel("OpenMP threads")
    ax1.set_ylabel("Bandwidth (GB/s)")
    ax1.set_title("(a) Scaling with threads (parallel first touch)", pad=10)
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(loc="lower right", title="OMP_PROC_BIND", title_fontsize=8.2)

    # ---------------- (b) dumbbell: 24 -> 48 threads ----------------
    cases = [
        ("close", "parallel", "close, parallel init"),
        ("spread", "parallel", "spread, parallel init"),
        ("spread", "serial", "spread, serial init"),
    ]
    ys_b = list(range(len(cases) - 1, -1, -1))
    for y, (bind, ft, label) in zip(ys_b, cases):
        a = get(rows, bind, ft, 24)
        b = get(rows, bind, ft, 48)
        if a is None or b is None:
            continue
        gain = b >= a
        col = S.OCEAN if gain else S.CLAY
        ax2.add_patch(FancyArrowPatch((a, y), (b, y), arrowstyle="-|>", mutation_scale=12,
                                      color=col, linewidth=2.2, shrinkA=6, shrinkB=6, zorder=2))
        ax2.scatter([a], [y], s=70, facecolor="white", edgecolor=col, linewidth=1.8, zorder=3)
        ax2.scatter([b], [y], s=70, facecolor=col, edgecolor="white", linewidth=0.8, zorder=4)

        lo, hi = (a, b) if a < b else (b, a)
        ax2.text(lo - 4, y, f"{lo:.0f}", ha="right", va="center", fontsize=8.2, color=S.INK_SOFT)
        ax2.text(hi + 4, y, f"{hi:.0f}", ha="left", va="center", fontsize=8.2, color=S.INK_SOFT)
        pct = (b - a) / a * 100.0
        ax2.text(208, y, f"{pct:+.0f}%", ha="right", va="center", fontsize=9.0,
                 fontweight="semibold", color=S.COOL_TEXT if gain else S.WARM_TEXT)

    ax2.set_yticks(ys_b)
    ax2.set_yticklabels([c[2] for c in cases])
    ax2.set_xlim(40, 212)
    ax2.set_ylim(-0.7, len(cases) - 0.3)
    ax2.set_xlabel("Bandwidth (GB/s)")
    ax2.set_title("(b) Going from 24 to 48 threads", pad=10)
    ax2.grid(axis="x")
    ax2.set_axisbelow(True)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.scatter([], [], s=60, facecolor="white", edgecolor=S.INK_SOFT, linewidth=1.6, label="24 threads")
    ax2.scatter([], [], s=60, facecolor=S.INK_SOFT, edgecolor="white", label="48 threads")
    ax2.legend(loc="lower left", ncol=2)

    S.suptitle(fig, f"Memory bandwidth on 2x {clean_cpu(rows[0]['cpu'])} (STREAM Triad)")
    S.footer(fig, f"3 arrays, {rows[0]['bytes'] / 1e9:.2f} GB, best of 30  |  {rows[0]['cc']}  |  commit {rows[0]['git']}")
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    S.save(fig, args.outdir, "cpu_stream_numa")


if __name__ == "__main__":
    main()
