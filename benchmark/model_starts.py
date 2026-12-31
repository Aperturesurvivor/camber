"""Sections proposed by our trained model, Camber 0.2, for the ``model`` arm (kept for the record).

The model and its code are in a private research repository, so this runs there:
    cd Ogive-model && PYTHONPATH=src .venv/bin/python ../camber/benchmark/model_starts.py ../camber/benchmark
Its output, model-starts.json.gz, is enough to rerun the arm.
"""

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
from camber.goal import Goal
from camber.model import load_checkpoint
from camber.tokens import decode_cst

here = Path(sys.argv[1])
items = [g for g in json.loads((here / "goals-v4.json").read_text())["goals"] if g["split"] != "impossible"]
out = {}
for s in range(3):
    m, _ = load_checkpoint(Path(f"models/camber-0.2-seed{s}.pt"))
    m.sample_for_goal(Goal.from_dict(items[0]["goal"]), 5, np.random.default_rng(0))  # warm up
    for k, it in enumerate(items):
        g = Goal.from_dict(it["goal"])
        t = time.perf_counter()
        q = m.sample_for_goal(g, 5, np.random.default_rng([s, k]), temperature=0.85, greedy_first=True)
        _u, first = np.unique(q, axis=0, return_index=True)
        c = [decode_cst(q[i]).tolist() for i in sorted(first)]
        out[f"{it['id']}/{s}"] = {"cst": c, "ms": (time.perf_counter() - t) * 1e3}
with gzip.open(here / "model-starts.json.gz", "wt") as f:
    json.dump(out, f)
print(len(out), "median ms", np.median([v["ms"] for v in out.values()]))
