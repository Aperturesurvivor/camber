"""Score the tool and simple methods on the frozen goals.

    python benchmark/score.py solve        # every method, 3 seeds, in parallel: solved goals and checker calls
    python benchmark/score.py time         # the tool alone, one goal at a time: seconds per goal
    python benchmark/score.py table        # print the results table

Every method uses the same checker, local search and limit of 2,180 checker calls:

- ``camber``: the tool as shipped;
- ``camber_hidden``: the tool with the goal's source section, and every section within 1% of the chord of it, hidden;
- ``random``: 5 random published sections as the start;
- ``optimizer``: 1 random published section as the start, with the whole limit;
- ``model``: 5 proposals of our trained model, Camber 0.2 (1.77 million parameters), as the start.
"""

from __future__ import annotations

import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):  # one core per process
    os.environ.setdefault(_v, "1")

import argparse
import gzip
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from camber.goal import Goal
from camber.solve import MAX_CALLS, design, solve_from
from camber.table import load_table

HERE = Path(__file__).parent
ARMS = ("camber", "camber_hidden", "random", "optimizer", "model")
FEASIBLE = ("normal_air", "hard_air", "water")


@lru_cache(maxsize=1)
def _model_starts() -> dict:
    with gzip.open(HERE / "model-starts.json.gz", "rt") as f:
        return json.load(f)


def _hidden(source: str) -> np.ndarray:
    from make_goals import surfaces

    t = load_table()
    s = surfaces(t.cst)
    return np.abs(s - s[int(np.flatnonzero(t.names == source)[0])]).max(axis=1) >= 0.01


def _solve(job: tuple[dict, int, str, int]) -> dict:
    it, k, arm, seed = job
    g, t = Goal.from_dict(it["goal"]), load_table()
    s = 1000 * seed + k
    if arm.startswith("camber"):
        d = design(g, seed=s, allowed=_hidden(it["source"]) if arm == "camber_hidden" else None)
        ok, calls, changed, cst = d.passed, d.calls, d.changed, d.cst
    else:
        if arm == "model":
            starts = [np.array(c) for c in _model_starts()[f"{it['id']}/{seed}"]["cst"]]
        else:
            starts = list(t.cst[np.random.default_rng([seed, k, 7]).choice(len(t.cst), 5 if arm == "random" else 1, replace=False)])
        j, cst, calls, _, changed = solve_from(g, starts, t.bounds, seed=s)
        ok = bool(j["pass"])
    if calls > MAX_CALLS:
        raise RuntimeError(f"{it['id']} {arm}: {calls} calls")
    return {"id": it["id"], "split": it["split"], "arm": arm, "seed": seed, "passed": ok, "calls": calls, "changed": changed, "cst": [round(float(v), 7) for v in cst]}


def solve(items: list[dict], out: Path, arms: list[str], workers: int) -> None:
    jobs = [(it, k, a, s) for k, it in enumerate(items) for a in arms for s in range(3) if it["split"] != "impossible" or (a, s) == ("camber", 0)]
    load_table()  # build it once before the workers start
    with ProcessPoolExecutor(workers) as ex, out.open("x", encoding="utf-8") as f:
        for r in ex.map(_solve, jobs, chunksize=4):
            f.write(json.dumps(r) + "\n")


def timing(items: list[dict], out: Path) -> None:
    """Wall time from a Goal object to the text of the section file. Loading the table and Python is not included.

    ``model_ms`` is the same for the trained model: its sampling time, measured apart, plus check and search.
    """
    bounds = load_table().bounds
    design(Goal.from_dict(items[0]["goal"]))  # warm up
    rows = []
    for it in items:
        if it["split"] == "impossible":
            continue
        g = Goal.from_dict(it["goal"])
        a = time.perf_counter()
        d = design(g)
        d.dat()
        b = time.perf_counter()
        m = _model_starts()[f"{it['id']}/0"]
        j, *_ = solve_from(g, [np.array(c) for c in m["cst"]], bounds)
        e = time.perf_counter()
        rows.append({"id": it["id"], "split": it["split"], "ms": round((b - a) * 1e3, 2), "passed": d.passed, "calls": d.calls,
                     "model_ms": round(m["ms"] + (e - b) * 1e3, 2), "model_passed": bool(j["pass"])})  # fmt: skip
    with out.open("x", encoding="utf-8") as f:
        json.dump({"machine": platform.platform(), "load_average_at_end": os.getloadavg(), "rows": rows}, f, indent=1)


def read_rows(results: Path) -> list[dict]:
    """Fresh rows if they exist, else the published ones."""
    p = results / "rows.jsonl"
    text = p.read_text(encoding="utf-8") if p.exists() else gzip.decompress((results / "rows.jsonl.gz").read_bytes()).decode()
    return [json.loads(x) for x in text.splitlines()]


def table(rows: list[dict], times: dict | None) -> str:
    out = ["| Method | Solved | Normal air | Hard air | Water | Solved in 5 calls | Mean calls |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for a in dict.fromkeys(r["arm"] for r in rows):
        sub = [r for r in rows if r["arm"] == a and r["split"] != "impossible"]
        seeds = sorted({r["seed"] for r in sub})

        def rate(tiers, five=False, sub=sub, seeds=seeds):
            v = [np.mean([r["passed"] and (not five or r["calls"] <= 5) for r in sub if r["seed"] == s and r["split"] in tiers]) for s in seeds]
            return f"{100 * np.mean(v):.1f} ± {100 * np.std(v, ddof=1):.1f}%"

        out.append(f"| `{a}` | {rate(FEASIBLE)} | " + " | ".join(rate((t,)) for t in FEASIBLE) + f" | {rate(FEASIBLE, True)} | {np.mean([r['calls'] for r in sub]):.0f} |")
    imp = [r for r in rows if r["split"] == "impossible"]
    if imp:
        out.append(f"\nImpossible goals that the tool claims to solve: {sum(r['passed'] for r in imp)} of {len(imp)}.")
    tool = [r for r in rows if r["arm"] == "camber" and r["passed"] and r["split"] != "impossible"]
    if tool:
        out.append(f"Answers of the tool that are a published section with no change: {100 * np.mean([not r['changed'] for r in tool]):.0f}%.")
    if times:
        out.append("\n| One goal at a time | Median | Mean | 95th percentile | Longest |\n| --- | ---: | ---: | ---: | ---: |")
        for name, key in (("The tool", "ms"), ("Trained model", "model_ms")):
            ms = np.array([r[key] for r in times["rows"]])
            out.append(f"| {name} | {np.median(ms):.0f} ms | {ms.mean():.0f} ms | {np.percentile(ms, 95):.0f} ms | {ms.max() / 1e3:.1f} s |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("solve", "time", "table"))
    ap.add_argument("--goals", type=Path, default=HERE / "goals-v4.json")
    ap.add_argument("--results", type=Path, default=HERE / "results")
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()
    items = json.loads(a.goals.read_text(encoding="utf-8"))["goals"]
    a.results.mkdir(parents=True, exist_ok=True)
    if a.what == "solve":
        solve(items, a.results / "rows.jsonl", a.arms, a.workers)
    elif a.what == "time":
        timing(items, a.results / "times.json")
    else:
        t = a.results / "times.json"
        print(table(read_rows(a.results), json.loads(t.read_text()) if t.exists() else None))


if __name__ == "__main__":
    main()
