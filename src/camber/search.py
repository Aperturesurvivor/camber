"""Local search on the 18 shape numbers, using exact checker calls."""

from __future__ import annotations

import time

import numpy as np

from camber.geometry import CST_DIM, validate_cst_geometry
from camber.goal import Goal
from camber.judge import judge_cst_for_goal


def _repair_cst_for_goal(x: np.ndarray, goal: Goal, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Project TE thickness and overall thickness into the goal's geometric box before optimization."""
    out = np.clip(x.astype(float, copy=True), lo, hi)
    if goal.te_thickness_min > 0.0:
        out[17] = max(out[17], goal.te_thickness_min + 0.0002)
    ok, gm, _ = validate_cst_geometry(out)
    if ok and (goal.thickness.min is not None or goal.thickness.max is not None):
        cur_t = float(gm["max_thickness"])
        t_lo = goal.thickness.min if goal.thickness.min is not None else 0.04
        t_hi = goal.thickness.max if goal.thickness.max is not None else 0.26
        if cur_t < t_lo or cur_t > t_hi:
            target_t = 0.5 * (t_lo + t_hi)
            scale = float(np.clip(target_t / max(cur_t, 0.02), 0.5, 1.8))
            u = out[:8]
            l = out[8:16]
            mid = 0.5 * (u + l)
            half = 0.5 * (u - l) * scale
            cand = out.copy()
            cand[:8] = np.clip(mid + half, lo[:8], hi[:8])
            cand[8:16] = np.clip(mid - half, lo[8:16], hi[8:16])
            if validate_cst_geometry(cand)[0]:
                out = cand
    return out


def repair_or_fallback_cst(x: np.ndarray, goal: Goal, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Geometric repair of ``x``; if still invalid (e.g. self-crossing), a valid NACA-like section."""
    repaired = _repair_cst_for_goal(x, goal, lo, hi)
    if not validate_cst_geometry(repaired)[0]:
        t_lo = goal.thickness.min if goal.thickness.min is not None else 0.10
        t_hi = goal.thickness.max if goal.thickness.max is not None else 0.14
        t_mid = float(np.clip(0.5 * (t_lo + t_hi), 0.06, 0.20))
        scale = t_mid / 0.12
        fallback = np.r_[
            np.full(8, 0.17 * scale),
            np.full(8, -0.14 * scale),
            0.0,
            max(0.002, goal.te_thickness_min + 0.0002),
        ]
        repaired = np.clip(fallback, lo, hi)
    return repaired


def optimize_cst_for_goal(
    x0: np.ndarray,
    goal: Goal,
    *,
    budget: int = 50,
    seed: int = 0,
    bounds: tuple[np.ndarray, np.ndarray],
    initial_judge: dict | None = None,
) -> dict:
    """Optimize 18-parameter CST airfoil for ``goal`` using up to ``budget`` exact judge calls.

    Uses a physics-structured adaptive (1+1)-ES (global thickness/camber modes,
    front/mid/aft Bernstein modes, and sparse coordinate moves) with 1/5th-rule
    step-size adaptation.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    lo, hi = bounds

    calls = 0
    best_x = np.asarray(x0, dtype=float).copy()
    if initial_judge is not None:
        best_j = initial_judge
    else:
        best_j = judge_cst_for_goal(best_x, goal)
        calls += 1

    if best_j["pass"]:
        return {
            "passed": True,
            "calls": calls,
            "wall_ms": (time.perf_counter() - t0) * 1000.0,
            "best_cst": best_x,
            "best_closeness": 0.0,
            "best_judge": best_j,
        }

    # Try immediate geometric repair first if budget allows
    repaired = repair_or_fallback_cst(best_x, goal, lo, hi)

    if calls < budget and np.linalg.norm(repaired - best_x) > 1e-6:
        rj = judge_cst_for_goal(repaired, goal)
        calls += 1
        if rj["pass"] or float(rj["closeness"]) < float(best_j["closeness"]) or not validate_cst_geometry(best_x)[0]:
            best_x = repaired
            best_j = rj
            if best_j["pass"]:
                return {
                    "passed": True,
                    "calls": calls,
                    "wall_ms": (time.perf_counter() - t0) * 1000.0,
                    "best_cst": best_x,
                    "best_closeness": 0.0,
                    "best_judge": best_j,
                }

    best_cl = float(best_j["closeness"])
    base_step = np.r_[np.full(16, 0.032), 0.035, 0.0012]
    sigma = 1.0
    win_hist: list[int] = []
    attempts = 0
    max_attempts = max(budget * 4, 20)

    while calls < budget and attempts < max_attempts:
        attempts += 1
        mode = float(rng.random())
        cand = best_x.copy()
        if mode < 0.25:
            # Global thickness + camber shift
            d_thick = float(rng.normal(0.0, 0.055 * sigma))
            d_camb = float(rng.normal(0.0, 0.025 * sigma))
            u, l = cand[:8], cand[8:16]
            mid = 0.5 * (u + l) + d_camb
            half = 0.5 * (u - l) * max(0.65, 1.0 + d_thick)
            cand[:8] = mid + half
            cand[8:16] = mid - half
        elif mode < 0.60:
            # Smooth regional Bernstein mode (LE / rooftop / aft loading)
            reg = int(rng.integers(0, 3))
            sl = slice(0, 3) if reg == 0 else (slice(2, 6) if reg == 1 else slice(4, 8))
            du = float(rng.normal(0.0, 0.035 * sigma))
            dl = float(rng.normal(0.0, 0.035 * sigma))
            cand[:8][sl] += du * np.linspace(0.7, 1.0, len(cand[:8][sl]))
            cand[8:16][sl] += dl * np.linspace(0.7, 1.0, len(cand[8:16][sl]))
            if reg == 0:
                cand[16] += float(rng.normal(0.0, 0.03 * sigma))
        else:
            # Sparse coordinate or full-vector perturbation
            delta = rng.normal(0.0, 1.0, size=CST_DIM) * base_step * sigma
            if rng.random() < 0.65:
                k_active = int(rng.integers(2, 7))
                mask = np.zeros(CST_DIM, dtype=float)
                mask[rng.choice(CST_DIM, size=k_active, replace=False)] = 1.0
                delta *= mask
            cand += delta

        cand = np.clip(cand, lo, hi)
        if goal.te_thickness_min > 0.0:
            cand[17] = max(cand[17], goal.te_thickness_min)

        # Skip geometrically invalid candidates without burning a NeuralFoil call (up to 3 retries)
        if not validate_cst_geometry(cand)[0]:
            sigma = max(0.12, sigma * 0.92)
            continue

        cj = judge_cst_for_goal(cand, goal)
        calls += 1
        cl_val = float(cj["closeness"])
        if cj["pass"] or cl_val < best_cl - 1e-9:
            best_x = cand
            best_j = cj
            best_cl = cl_val
            win_hist.append(1)
            if cj["pass"]:
                break
        else:
            win_hist.append(0)

        # 1/5th success rule step-size adaptation every 10 steps
        if len(win_hist) >= 10:
            rate = sum(win_hist[-10:]) / 10.0
            if rate > 0.25:
                sigma = min(2.2, sigma * 1.18)
            elif rate < 0.15:
                sigma = max(0.08, sigma * 0.82)
            win_hist = win_hist[-5:]

    return {
        "passed": bool(best_j["pass"]),
        "calls": calls,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
        "best_cst": best_x,
        "best_closeness": 0.0 if best_j["pass"] else best_cl,
        "best_judge": best_j,
    }
