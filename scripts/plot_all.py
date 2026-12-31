#!/usr/bin/env python3
"""Regenerate all figures whose CSV datasets are present."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

JOBS = [
    ("plot_cpu_numa.py",      "results/cpu_stream_numa.csv"),
    ("plot_mpi_pingpong.py",  "results/mpi_pingpong.csv"),
    ("plot_cpu_roofline.py",  "results/cpu_fp64_roofline.csv"),
    ("plot_mpi_allreduce.py", "results/mpi_allreduce.csv"),
    ("plot_io_storage.py",    "results/io_storage_bw.csv"),
    ("plot_stencil3d_96c.py", "results/stencil3d_mpi_96c.csv"),
    ("plot_arch_diagram.py",  "results/stencil3d_mpi_96c.csv"),
    ("plot_statistical_explorer.py", "results/stencil3d_mpi_96c.csv"),
]


def main() -> int:
    ran = 0
    skipped = 0
    for script, csv_rel in JOBS:
        csv_path = ROOT / csv_rel
        script_path = ROOT / "scripts" / script
        if not csv_path.exists():
            print(f"[SKIP] {script} (missing {csv_rel})")
            skipped += 1
            continue
        print(f"[RUN]  {script}")
        res = subprocess.run([sys.executable, str(script_path)], cwd=ROOT)
        if res.returncode != 0:
            print(f"[FAIL] {script} exited with code {res.returncode}", file=sys.stderr)
            return res.returncode
        ran += 1

    print(f"Done: {ran} figure script(s) regenerated, {skipped} skipped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
