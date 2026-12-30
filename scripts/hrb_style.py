"""Shared figure style for hetero-roofline-bench.

Typography: IBM Plex Sans for all text, IBM Plex Mono for provenance/code tokens.
Palette:    two natural color families with a clear meaning in every figure.

  COOL  (ocean / lagoon / sage)    -> on-node, memory, local, "good" configurations
  WARM  (clay / amber / sand-gold) -> network, remote, compute, penalties

Inside a family, dark -> light encodes a secondary variable (e.g. small -> large
payload), so related series always read as one group. Marker shapes stay distinct
for colorblind safety and grayscale printing.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt

# --- Palette -----------------------------------------------------------------
INK = "#1f2d36"          # text, axes, neutral envelopes
INK_SOFT = "#5b6770"     # secondary text, footers
GUIDE = "#9aa3a8"        # reference lines, regime boundaries
GRID = "#d9dee1"

OCEAN = "#1d4e63"        # COOL dark
LAGOON = "#3a8d8c"       # COOL mid
SAGE = "#8cbfae"         # COOL light

CLAY = "#b4472f"         # WARM dark
AMBER = "#dd8a3e"        # WARM mid
SAND = "#e6b85c"         # WARM light

COOL = (OCEAN, LAGOON, SAGE)
WARM = (CLAY, AMBER, SAND)

# Readable text colors for annotations next to light series
COOL_TEXT = "#1d4e63"
WARM_TEXT = "#9c3b26"
AMBER_TEXT = "#9a5a17"

# Very light background bands for hardware regimes
BAND_COOL = "#e7f1ef"
BAND_WARM = "#f8ede0"
BAND_NEUTRAL = "#eef0f2"

SANS = ["IBM Plex Sans", "DejaVu Sans", "sans-serif"]
MONO = ["IBM Plex Mono", "DejaVu Sans Mono", "monospace"]

_FONT_FILES = (
    "IBMPlexSans-Regular.ttf",
    "IBMPlexSans-Medium.ttf",
    "IBMPlexSans-SemiBold.ttf",
    "IBMPlexSans-Bold.ttf",
    "IBMPlexMono-Regular.ttf",
    "IBMPlexMono-Medium.ttf",
)


def apply():
    """Register fonts and set global rcParams (call once per script)."""
    font_dir = Path.home() / ".local" / "share" / "fonts"
    for name in _FONT_FILES:
        ttf = font_dir / name
        if ttf.exists():
            font_manager.fontManager.addfont(str(ttf))

    plt.rcParams.update({
        "font.family": SANS,
        "font.size": 9.5,
        "axes.titlesize": 10.8,
        "axes.titleweight": "semibold",
        "axes.titlecolor": INK,
        "axes.labelsize": 10.0,
        "axes.labelcolor": INK,
        "axes.edgecolor": INK_SOFT,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.labelcolor": INK,
        "ytick.labelcolor": INK,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.7,
        "legend.frameon": False,
        "grid.color": GRID,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.2,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "pdf.fonttype": 42,      # TrueType Type 42 (journal requirement)
        "ps.fonttype": 42,
        "svg.fonttype": "none",  # keep text as editable text in SVG
    })


def suptitle(fig, text, y=0.98):
    fig.suptitle(text, fontsize=12.0, fontweight="semibold", color=INK, y=y)


def footer(fig, text, y=0.012):
    """Provenance line in Plex Mono (benchmark config | toolchain | commit)."""
    fig.text(0.5, y, text, ha="center", fontsize=8.0, color=INK_SOFT, family=MONO)


def save(fig, outdir: Path, stem: str):
    outdir.mkdir(parents=True, exist_ok=True)
    paths = [outdir / f"{stem}.{ext}" for ext in ("pdf", "png", "svg")]
    for p in paths:
        fig.savefig(p, dpi=300 if p.suffix == ".png" else None)
    plt.close(fig)
    for p in paths:
        print(f"Saved {p}")
