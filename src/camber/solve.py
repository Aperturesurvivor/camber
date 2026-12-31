"""Goal in, checked section out: table lookup, exact check, then local search if no section passes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from camber.geometry import write_selig_dat
from camber.goal import Goal
from camber.judge import judge_cst_for_goal
from camber.search import optimize_cst_for_goal
from camber.table import load_table, lookup

MAX_CALLS = 2180
N_STARTS = 5
FIRST_BURST = 40  # search calls for each start in the first round


@dataclass(frozen=True)
class Design:
    passed: bool
    cst: np.ndarray
    check: dict  # what the checker found at each point, and every miss
    calls: int
    start: str  # the published section that this design started from
    changed: bool  # False: the design is that published section

    def dat(self, name: str = "camber-foil") -> str:
        """Selig coordinates, for XFoil, XFLR5 and CAD."""
        return write_selig_dat(self.cst, name)


def solve_from(goal: Goal, starts: list[np.ndarray], bounds, *, max_calls: int = MAX_CALLS, seed: int = 0) -> tuple[dict, np.ndarray, int, int, bool]:
    """Check the starts in order, then search. Returns (check, cst, calls, index of the start, changed).

    Each start gets a short search. The best half goes on with twice the calls, until one is left.
    That one is searched again with new random steps until a section passes or the calls run out.
    """
    pool, calls = [], 0  # (closeness, start index, cst, check, changed)
    for i, c in enumerate(starts[:max_calls]):
        j = judge_cst_for_goal(c, goal)
        calls += 1
        pool.append((float(j["closeness"]), i, c, j, False))
        if j["pass"]:
            return j, c, calls, i, False
    pool.sort(key=lambda t: t[:2])
    burst, rnd = FIRST_BURST, 0
    while calls < max_calls:
        new = []
        for rank, (_, i, c, j, changed) in enumerate(pool):
            budget = min(burst, max_calls - calls)
            if budget < 1:
                new.append((float(j["closeness"]), i, c, j, changed))
                continue
            o = optimize_cst_for_goal(c, goal, budget=budget, seed=seed + 1009 * rnd + 101 * rank, bounds=bounds, initial_judge=j)
            calls += o["calls"]
            moved = changed or not np.array_equal(o["best_cst"], c)
            new.append((float(o["best_judge"]["closeness"]), i, o["best_cst"], o["best_judge"], moved))
            if o["passed"]:
                return o["best_judge"], o["best_cst"], calls, i, True
        new.sort(key=lambda t: t[:2])
        pool = new[: (len(new) + 1) // 2]
        if len(pool) > 1:
            burst *= 2
        rnd += 1
    _, i, c, j, changed = pool[0]
    return j, c, calls, i, changed


def design(goal: Goal, *, max_calls: int = MAX_CALLS, seed: int = 0, allowed: np.ndarray | None = None) -> Design:
    """Design one section for the goal. ``passed`` is True only if every limit holds in the checker."""
    t = load_table()
    top = lookup(t, goal, N_STARTS, allowed)
    j, c, calls, i, changed = solve_from(goal, [t.cst[k] for k in top], t.bounds, max_calls=max_calls, seed=seed)
    return Design(bool(j["pass"]), np.asarray(c), j, calls, str(t.names[top[i]]), changed)
