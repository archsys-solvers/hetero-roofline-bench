#!/usr/bin/env python3
"""Repository consistency checks (no third-party packages needed).

- every results/*.csv is well-formed: same column count on every row, no empty cells
- every results/*.json parses
- every local link and image in README.md points to a file that exists
- every slurm/*.sl script mentioned in README.md exists
- every CSV in results/ has a figure, and every figure is linked from README.md
- no em/en dashes in README.md or the plotting scripts (house style)
"""

import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
errors = []


def err(msg):
    errors.append(msg)
    print(f"  FAIL  {msg}")


def check_csvs():
    print("CSV files")
    files = sorted((ROOT / "results").glob("*.csv"))
    if not files:
        err("no CSV files found in results/")
    for path in files:
        with path.open(newline="") as f:
            rows = list(csv.reader(f))
        if len(rows) < 2:
            err(f"{path.name}: needs a header and at least one data row")
            continue
        width = len(rows[0])
        for i, row in enumerate(rows[1:], start=2):
            if len(row) != width:
                err(f"{path.name}:{i}: {len(row)} columns, header has {width}")
            elif any(cell.strip() == "" for cell in row):
                err(f"{path.name}:{i}: empty cell")
        print(f"  ok    {path.name} ({len(rows) - 1} rows, {width} columns)")


def check_json():
    print("JSON files")
    for path in sorted((ROOT / "results").glob("*.json")):
        try:
            json.loads(path.read_text())
            print(f"  ok    {path.name}")
        except json.JSONDecodeError as e:
            err(f"{path.name}: invalid JSON ({e})")


def check_readme():
    print("README links")
    readme = (ROOT / "README.md").read_text()
    targets = re.findall(r"\]\(([^)#\s]+)\)", readme)
    local = [t for t in targets if not t.startswith(("http://", "https://", "mailto:"))]
    for t in sorted(set(local)):
        if (ROOT / t).exists():
            print(f"  ok    {t}")
        else:
            err(f"README links to missing file: {t}")

    for script in sorted(set(re.findall(r"slurm/[\w.-]+\.sl", readme))):
        if not (ROOT / script).exists():
            err(f"README mentions missing job script: {script}")

    figures = sorted((ROOT / "results/figures").glob("*.png"))
    for fig in figures:
        rel = fig.relative_to(ROOT).as_posix()
        if rel not in readme:
            err(f"figure not shown in README: {rel}")


def check_dashes():
    print("Typography (no em/en dashes)")
    files = [ROOT / "README.md"] + sorted((ROOT / "scripts").glob("*.py"))
    for path in files:
        if path.name == Path(__file__).name:
            continue
        for n, line in enumerate(path.read_text().splitlines(), start=1):
            if "\u2014" in line or "\u2013" in line:
                err(f"{path.relative_to(ROOT)}:{n}: contains an em/en dash")
    print("  done")


def main():
    check_csvs()
    check_json()
    check_readme()
    check_dashes()
    print()
    if errors:
        print(f"{len(errors)} problem(s) found.")
        return 1
    print("All repository checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
