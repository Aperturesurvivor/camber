"""Check the tool's passing sections in XFoil 6.99, a second simulation (needs the xfoil program).

Takes up to 40 goals per tier, seed 0, in the order of the SHA-256 of the goal id, so nobody picks them.
Strict: every limit of the goal holds in XFoil. Close: each miss is at most 0.15 in the checker's own units.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from xfoil import audit_cst_with_xfoil

from camber.goal import Goal
from camber.judge import judge_cst_for_goal

HERE = Path(__file__).parent


def _check(a: tuple[dict, dict]) -> dict:
    row, gd = a
    g, c = Goal.from_dict(gd), np.array(row["cst"])
    x = audit_cst_with_xfoil(c, g, nf_result=judge_cst_for_goal(c, g))
    v = {k: round(float(s), 4) for k, s in x["violations"].items() if s > 1e-12}
    conv = bool(x["converged"])
    return {"id": row["id"], "split": row["split"], "converged": conv, "strict": conv and bool(x["pass"]), "close": conv and all(s <= 0.15 for s in v.values()), "misses": v}


def main() -> None:
    goals = {g["id"]: g["goal"] for g in json.loads((HERE / "goals-v4.json").read_text(encoding="utf-8"))["goals"]}
    rows = [json.loads(x) for x in (HERE / "results/rows.jsonl").read_text(encoding="utf-8").splitlines()]
    jobs = []
    for tier in ("normal_air", "hard_air", "water"):
        sub = [r for r in rows if r["arm"] == "camber" and r["seed"] == 0 and r["passed"] and r["split"] == tier]
        jobs += [(r, goals[r["id"]]) for r in sorted(sub, key=lambda r: hashlib.sha256(r["id"].encode()).hexdigest())[:40]]
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(_check, jobs))
    for t in ("normal_air", "hard_air", "water", "all"):
        s = [r for r in res if t in (r["split"], "all")]
        print(t, len(s), {k: sum(r[k] for r in s) for k in ("converged", "strict", "close")}, dict(Counter(k.split(".")[-1] for r in s for k in r["misses"])))
    (HERE / "results/xfoil.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
