"""Command line: ``camber goal.json --out foil.dat``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from camber.goal import PRESETS, Goal
from camber.solve import Design, design
from camber.table import cache_path


def report(d: Design) -> str:
    g = d.check["geometry"]
    start = f"the published section {d.start}" + (", changed by the search" if d.changed else ", with no change")
    out = [
        "PASS: every limit holds in NeuralFoil." if d.passed else "NOT SOLVED: this is the closest section that the search found.",
        f"Section: {start}. {d.calls} checks.",
        f"Thickness {100 * g.get('max_thickness', 0):.1f}%, camber {100 * g.get('max_camber', 0):.2f}%, trailing edge {100 * g.get('te_thickness', 0):.2f}% of the chord.",
        "",
        f"{'point':12}{'Re':>10}{'alpha':>8}{'CL':>8}{'CD':>9}{'CM':>8}",
    ]
    out += [f"{p['name'][:11]:12}{p['re']:10.3g}{p['alpha']:8.2f}{p['cl']:8.3f}{p['cd']:9.5f}{p['cm']:8.3f}" for p in d.check["points"]]
    if not d.passed:
        out += ["", "Missed limits: " + ", ".join(k for k, v in d.check["violations"].items() if v > 0)]
    if g.get("te_thickness", 1) < 0.001:
        out += ["", "The trailing edge is sharp. Set te_thickness_min (for example 0.004) if you must build it."]
    out += ["", "Checked in simulation only. Test a section before people depend on it."]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="camber", description="Foil goal in, checked section file out.")
    ap.add_argument("goal", nargs="?", help="a goal file (JSON), or the name of an example: " + ", ".join(PRESETS))
    ap.add_argument("--out", type=Path, help="where to write the section (.dat, Selig format)")
    ap.add_argument("--print-goal", action="store_true", help="print the goal as JSON and stop, to use as a template")
    a = ap.parse_args(argv)
    if a.goal is None:
        ap.print_help()
        return 2
    try:
        goal = PRESETS[a.goal] if a.goal in PRESETS else Goal.from_json(Path(a.goal).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, KeyError) as e:
        print(f"camber: cannot read the goal {a.goal!r}: {e}", file=sys.stderr)
        return 2
    if a.print_goal:
        print(json.dumps(goal.to_dict(), indent=2))
        return 0
    if a.out and not a.out.resolve().parent.is_dir():
        print(f"camber: the folder of {str(a.out)!r} does not exist.", file=sys.stderr)
        return 2
    if not cache_path().exists():
        print("First run: building the lookup table. This takes about a minute.", file=sys.stderr)
    d = design(goal)
    print(report(d))
    if a.out:
        a.out.write_text(d.dat(a.out.stem), encoding="utf-8")
        print(f"\nWrote {a.out}")
    return 0 if d.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
