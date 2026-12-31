"""The checker: does a section meet every limit of a goal in NeuralFoil?"""

from __future__ import annotations

import math

import neuralfoil as nf
import numpy as np

from camber.geometry import (
    CST_DIM,
    thickness_at_x,
    validate_cst_geometry,
)
from camber.goal import Goal, OperatingPoint

DEFAULT_MODEL_SIZE = "large"
DEFAULT_MIN_CONFIDENCE = 0.80
# Default alpha search grid when OperatingPoint.alpha is not fixed (deg)
ALPHA_GRID = np.linspace(-4.0, 14.0, 19)
# Calibrated Cp_min conservatism offset (subtracted from NeuralFoil cp_min -> more negative peak).
# Empirically calibrated from 200-section NeuralFoil vs XFoil 6.99 comparison
DEFAULT_CP_MIN_OFFSET = 0.12
# Small surrogate-to-XFoil interior buffer (used optionally before XFoil final gating)
SURROGATE_CD_MARGIN = 0.015
SURROGATE_CL_MIN_MARGIN = 0.015
SURROGATE_CM_MARGIN = 0.0025


def tighten_goal_for_surrogate(
    goal: Goal,
    *,
    cd_margin: float = SURROGATE_CD_MARGIN,
    cl_min_margin: float = SURROGATE_CL_MIN_MARGIN,
    cm_margin: float = SURROGATE_CM_MARGIN,
) -> Goal:
    """Return a slightly tightened copy of ``goal`` so NeuralFoil steers clear of XFoil boundary misses.

    Never relaxes any constraint and is only used for surrogate search prior to checking the
    original, unmodified ``goal`` in XFoil 6.99.
    """
    tight_pts = []
    for pt in goal.points:
        tight_pts.append(
            OperatingPoint(
                name=pt.name,
                re=pt.re,
                speed_mps=pt.speed_mps,
                alpha=pt.alpha,
                cl=pt.cl,
                cl_tol=pt.cl_tol,
                cl_min=(pt.cl_min + cl_min_margin) if pt.cl_min is not None else None,
                cl_max=pt.cl_max,
                cd_max=(pt.cd_max * (1.0 - cd_margin)) if pt.cd_max is not None else None,
                objective=pt.objective,
            )
        )
    return Goal(
        medium=goal.medium,
        points=tuple(tight_pts),
        chord_m=goal.chord_m,
        cm_min=(goal.cm_min + cm_margin) if goal.cm_min is not None else None,
        thickness=goal.thickness,
        te_thickness_min=goal.te_thickness_min,
        cavitation=goal.cavitation,
        ncrit=goal.ncrit,
        nu_m2_s=goal.nu_m2_s,
        n_options=goal.n_options,
    )


def eval_cst_batch(
    cst_batch: np.ndarray,
    alphas: np.ndarray,
    res: np.ndarray,
    *,
    ncrit: float = 9.0,
    model_size: str = DEFAULT_MODEL_SIZE,
    cp_min_offset: float = DEFAULT_CP_MIN_OFFSET,
    chunk_size: int = 8192,
) -> dict[str, np.ndarray]:
    """Evaluate a batch of (N, 18) CST shapes at paired (N,) alphas and Re in NeuralFoil."""
    arr = np.asarray(cst_batch, dtype=float)
    a_arr = np.asarray(alphas, dtype=float)
    r_arr = np.asarray(res, dtype=float)
    if arr.ndim == 1:
        arr = arr[None, :]
    n = arr.shape[0]
    if arr.shape[1] != CST_DIM:
        raise ValueError(f"Expected CST shape (N, {CST_DIM}), got {arr.shape}")
    if a_arr.ndim == 0:
        a_arr = np.full(n, float(a_arr), dtype=float)
    if r_arr.ndim == 0:
        r_arr = np.full(n, float(r_arr), dtype=float)
    if len(a_arr) != n or len(r_arr) != n:
        raise ValueError(f"Batch mismatch: cst={n}, alphas={len(a_arr)}, res={len(r_arr)}")

    cl_out = np.empty(n, dtype=float)
    cd_out = np.empty(n, dtype=float)
    cm_out = np.empty(n, dtype=float)
    conf_out = np.empty(n, dtype=float)
    cp_raw_out = np.empty(n, dtype=float)

    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        sub = arr[start:end]
        kparams = {
            "upper_weights": sub[:, :8].T,
            "lower_weights": sub[:, 8:16].T,
            "leading_edge_weight": sub[:, 16],
            "TE_thickness": sub[:, 17],
        }
        o = nf.get_aero_from_kulfan_parameters(
            kparams,
            alpha=a_arr[start:end],
            Re=r_arr[start:end],
            n_crit=float(ncrit),
            model_size=model_size,
        )
        cl_out[start:end] = np.asarray(o["CL"], dtype=float).reshape(-1)
        cd_out[start:end] = np.asarray(o["CD"], dtype=float).reshape(-1)
        cm_out[start:end] = np.asarray(o["CM"], dtype=float).reshape(-1)
        conf_out[start:end] = np.asarray(o["analysis_confidence"], dtype=float).reshape(-1)

        # NeuralFoil uses negative sign for lower-surface edge velocity ue/vinf -> use abs()
        ue_abs = np.stack(
            [np.abs(np.asarray(o[f"upper_bl_ue/vinf_{i}"], dtype=float).reshape(-1)) for i in range(32)]
            + [np.abs(np.asarray(o[f"lower_bl_ue/vinf_{i}"], dtype=float).reshape(-1)) for i in range(32)],
            axis=0,
        )
        cp_raw_out[start:end] = 1.0 - np.max(ue_abs, axis=0) ** 2

    return {
        "CL": cl_out,
        "CD": cd_out,
        "CM": cm_out,
        "confidence": conf_out,
        "cp_min_raw": cp_raw_out,
        "cp_min": cp_raw_out - float(cp_min_offset),
    }


def eval_cst_polar(
    cst: np.ndarray,
    alphas: np.ndarray | list[float],
    re: float,
    *,
    ncrit: float = 9.0,
    model_size: str = DEFAULT_MODEL_SIZE,
    cp_min_offset: float = DEFAULT_CP_MIN_OFFSET,
) -> dict[str, np.ndarray]:
    """Evaluate a single (18,) CST airfoil over a sweep of alphas at a fixed Re."""
    arr = np.asarray(cst, dtype=float)
    a_arr = np.asarray(alphas, dtype=float).reshape(-1)
    cst_rep = np.broadcast_to(arr[None, :], (len(a_arr), CST_DIM))
    res = np.full(len(a_arr), float(re), dtype=float)
    out = eval_cst_batch(
        cst_rep,
        a_arr,
        res,
        ncrit=ncrit,
        model_size=model_size,
        cp_min_offset=cp_min_offset,
    )
    out["alpha"] = a_arr.copy()
    return out


def _point_violation_arrays(
    pt: OperatingPoint,
    goal: Goal,
    cl: np.ndarray,
    cd: np.ndarray,
    cm: np.ndarray,
    conf: np.ndarray,
    cp_min: np.ndarray,
    *,
    min_confidence: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Vectorized non-negative violation scores for one OperatingPoint across a candidate array."""
    zeros = np.zeros_like(cl, dtype=float)
    v_conf = np.maximum(0.0, (min_confidence - conf) / 0.2)
    v_cl = zeros.copy()
    if pt.cl is not None:
        v_cl = np.maximum(0.0, (np.abs(cl - pt.cl) - pt.cl_tol) / max(pt.cl_tol, 0.02))
    v_cl_min = np.maximum(0.0, (pt.cl_min - cl) / 0.1) if pt.cl_min is not None else zeros.copy()
    v_cl_max = np.maximum(0.0, (cl - pt.cl_max) / 0.1) if pt.cl_max is not None else zeros.copy()
    v_cd = np.maximum(0.0, (cd - pt.cd_max) / max(pt.cd_max, 0.005)) if pt.cd_max is not None else zeros.copy()
    v_cm = np.maximum(0.0, (goal.cm_min - cm) / 0.05) if goal.cm_min is not None else zeros.copy()

    sigma = goal.point_sigma(pt)
    if sigma is not None and goal.cavitation is not None:
        cp_limit = sigma * (1.0 - goal.cavitation.margin)
        v_cav = np.maximum(0.0, (-cp_min - cp_limit) / max(cp_limit, 0.5))
    else:
        v_cav = zeros.copy()

    total = v_conf + v_cl + v_cl_min + v_cl_max + v_cd + v_cm + v_cav
    parts = {
        "confidence": v_conf,
        "cl": v_cl,
        "cl_min": v_cl_min,
        "cl_max": v_cl_max,
        "cd": v_cd,
        "cm": v_cm,
        "cavitation": v_cav,
    }
    return total, parts


def _point_objective_value(pt: OperatingPoint, cl: float, cd: float) -> float:
    """Lower-is-better objective scalar for ranking passing options."""
    obj = pt.objective
    if obj == "min_cd":
        return float(cd)
    if obj == "max_ld":
        return -float(cl) / max(float(cd), 1e-5)
    if obj == "max_cl":
        return -float(cl)
    return float(cd)


def _solve_point_alpha(
    cst: np.ndarray,
    pt: OperatingPoint,
    goal: Goal,
    re_val: float,
    grid_out: dict[str, np.ndarray],
    *,
    model_size: str,
    min_confidence: float,
    cp_min_offset: float,
) -> dict:
    """Resolve the operating alpha for one point given precomputed ALPHA_GRID outputs."""
    alphas = ALPHA_GRID
    cl_g = grid_out["CL"]
    cd_g = grid_out["CD"]
    cm_g = grid_out["CM"]
    cf_g = grid_out["confidence"]
    cp_g = grid_out["cp_min"]
    cpr_g = grid_out["cp_min_raw"]

    # Case 1: target CL given -> bracket on attached branch and refine with 2 secant steps
    if pt.cl is not None:
        target = float(pt.cl)
        # Attached branch up to peak CL (avoid picking post-stall crossing)
        peak_idx = int(np.argmax(cl_g))
        branch_cl = cl_g[: peak_idx + 1]
        branch_a = alphas[: peak_idx + 1]
        cand_alpha: float | None = None
        if len(branch_cl) >= 2 and branch_cl[0] <= target <= branch_cl[-1]:
            for idx in range(len(branch_cl) - 1):
                if branch_cl[idx] <= target <= branch_cl[idx + 1] and branch_cl[idx + 1] > branch_cl[idx] + 1e-9:
                    frac = (target - branch_cl[idx]) / (branch_cl[idx + 1] - branch_cl[idx])
                    cand_alpha = float(branch_a[idx] + frac * (branch_a[idx + 1] - branch_a[idx]))
                    break
        if cand_alpha is not None:
            a_cur = cand_alpha
            # Two quick Newton/secant steps using local dCL/dalpha ≈ 0.105/deg
            slope = 0.105
            best_row = None
            best_err = math.inf
            for _step in range(2):
                o = eval_cst_batch(
                    cst[None, :],
                    np.array([a_cur]),
                    np.array([re_val]),
                    ncrit=goal.effective_ncrit,
                    model_size=model_size,
                    cp_min_offset=cp_min_offset,
                )
                err = abs(float(o["CL"][0]) - target)
                if err < best_err:
                    best_err = err
                    best_row = (
                        a_cur,
                        float(o["CL"][0]),
                        float(o["CD"][0]),
                        float(o["CM"][0]),
                        float(o["confidence"][0]),
                        float(o["cp_min"][0]),
                        float(o["cp_min_raw"][0]),
                    )
                if err <= min(0.003, 0.25 * pt.cl_tol):
                    break
                a_next = float(np.clip(a_cur + (target - float(o["CL"][0])) / slope, -6.0, 18.0))
                if abs(a_next - a_cur) < 1e-4:
                    break
                a_cur = a_next
            assert best_row is not None
            a_sel, cl_s, cd_s, cm_s, cf_s, cp_s, cpr_s = best_row
            tot, parts = _point_violation_arrays(
                pt,
                goal,
                np.array([cl_s]),
                np.array([cd_s]),
                np.array([cm_s]),
                np.array([cf_s]),
                np.array([cp_s]),
                min_confidence=min_confidence,
            )
            return {
                "name": pt.name,
                "re": re_val,
                "alpha": a_sel,
                "cl": cl_s,
                "cd": cd_s,
                "cm": cm_s,
                "confidence": cf_s,
                "cp_min": cp_s,
                "cp_min_raw": cpr_s,
                "sigma": goal.point_sigma(pt),
                "violation": float(tot[0]),
                "violations": {k: float(v[0]) for k, v in parts.items()},
            }

    # Case 2: inequality point (e.g. cl_min/cd_max) or target CL outside attached grid
    tot, parts = _point_violation_arrays(
        pt,
        goal,
        cl_g,
        cd_g,
        cm_g,
        cf_g,
        cp_g,
        min_confidence=min_confidence,
    )
    passing_idx = np.where(tot <= 1e-12)[0]
    if len(passing_idx) > 0:
        if pt.objective == "max_cl":
            best_i = int(passing_idx[int(np.argmax(cl_g[passing_idx]))])
        elif pt.objective == "max_ld":
            ld = cl_g[passing_idx] / np.maximum(cd_g[passing_idx], 1e-5)
            best_i = int(passing_idx[int(np.argmax(ld))])
        else:
            best_i = int(passing_idx[int(np.argmin(cd_g[passing_idx]))])
    else:
        best_i = int(np.argmin(tot))

    return {
        "name": pt.name,
        "re": re_val,
        "alpha": float(alphas[best_i]),
        "cl": float(cl_g[best_i]),
        "cd": float(cd_g[best_i]),
        "cm": float(cm_g[best_i]),
        "confidence": float(cf_g[best_i]),
        "cp_min": float(cp_g[best_i]),
        "cp_min_raw": float(cpr_g[best_i]),
        "sigma": goal.point_sigma(pt),
        "violation": float(tot[best_i]),
        "violations": {k: float(v[best_i]) for k, v in parts.items()},
    }


def judge_cst_for_goal(
    cst: np.ndarray,
    goal: Goal,
    *,
    model_size: str = DEFAULT_MODEL_SIZE,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    cp_min_offset: float = DEFAULT_CP_MIN_OFFSET,
) -> dict:
    """Check one 18-parameter CST section against a full multi-point Goal."""
    arr = np.asarray(cst, dtype=float)
    valid, gmetrics, gerrors = validate_cst_geometry(arr)
    violations: dict[str, float] = {}
    if not valid:
        violations["geometry"] = 10.0
        return {
            "pass": False,
            "closeness": 10.0,
            "objective_score": math.inf,
            "violations": violations,
            "geometry": gmetrics,
            "geometry_errors": gerrors,
            "points": [],
        }

    # Global geometric constraints from goal
    t_val = (
        thickness_at_x(arr, goal.thickness.at_x)
        if goal.thickness.at_x is not None
        else float(gmetrics["max_thickness"])
    )
    gmetrics["checked_thickness"] = t_val
    if goal.thickness.min is not None:
        violations["thickness_min"] = max(0.0, (goal.thickness.min - t_val) / 0.02)
    else:
        violations["thickness_min"] = 0.0
    if goal.thickness.max is not None:
        violations["thickness_max"] = max(0.0, (t_val - goal.thickness.max) / 0.02)
    else:
        violations["thickness_max"] = 0.0
    if goal.te_thickness_min > 0.0:
        violations["te_thickness"] = max(0.0, (goal.te_thickness_min - float(gmetrics["te_thickness"])) / 0.002)
    else:
        violations["te_thickness"] = 0.0

    # Batch all initial NeuralFoil evaluations across all points in one call
    fixed_idx: list[int] = []
    free_idx: list[int] = []
    eval_alphas: list[float] = []
    eval_res: list[float] = []
    re_by_pt = [goal.point_re(pt) for pt in goal.points]

    for idx, pt in enumerate(goal.points):
        if pt.alpha is not None:
            fixed_idx.append(idx)
            eval_alphas.append(float(pt.alpha))
            eval_res.append(re_by_pt[idx])
        else:
            free_idx.append(idx)
            for a in ALPHA_GRID:
                eval_alphas.append(float(a))
                eval_res.append(re_by_pt[idx])

    cst_rep = np.broadcast_to(arr[None, :], (len(eval_alphas), CST_DIM))
    raw = eval_cst_batch(
        cst_rep,
        np.asarray(eval_alphas, dtype=float),
        np.asarray(eval_res, dtype=float),
        ncrit=goal.effective_ncrit,
        model_size=model_size,
        cp_min_offset=cp_min_offset,
    )

    pt_results: list[dict | None] = [None] * len(goal.points)
    cursor = 0
    for idx, pt in enumerate(goal.points):
        re_val = re_by_pt[idx]
        if pt.alpha is not None:
            cl_s = float(raw["CL"][cursor])
            cd_s = float(raw["CD"][cursor])
            cm_s = float(raw["CM"][cursor])
            cf_s = float(raw["confidence"][cursor])
            cp_s = float(raw["cp_min"][cursor])
            cpr_s = float(raw["cp_min_raw"][cursor])
            cursor += 1
            tot, parts = _point_violation_arrays(
                pt,
                goal,
                np.array([cl_s]),
                np.array([cd_s]),
                np.array([cm_s]),
                np.array([cf_s]),
                np.array([cp_s]),
                min_confidence=min_confidence,
            )
            pt_results[idx] = {
                "name": pt.name,
                "re": re_val,
                "alpha": float(pt.alpha),
                "cl": cl_s,
                "cd": cd_s,
                "cm": cm_s,
                "confidence": cf_s,
                "cp_min": cp_s,
                "cp_min_raw": cpr_s,
                "sigma": goal.point_sigma(pt),
                "violation": float(tot[0]),
                "violations": {k: float(v[0]) for k, v in parts.items()},
            }
        else:
            n_g = len(ALPHA_GRID)
            sub = {k: v[cursor : cursor + n_g] for k, v in raw.items()}
            cursor += n_g
            pt_results[idx] = _solve_point_alpha(
                arr,
                pt,
                goal,
                re_val,
                sub,
                model_size=model_size,
                min_confidence=min_confidence,
                cp_min_offset=cp_min_offset,
            )

    final_pts = [p for p in pt_results if p is not None]
    obj_terms: list[float] = []
    for pt, pr in zip(goal.points, final_pts):
        for k, val in pr["violations"].items():
            if val > 0.0:
                violations[f"{pt.name}.{k}"] = float(val)
        if pt.objective is not None:
            obj_terms.append(_point_objective_value(pt, pr["cl"], pr["cd"]))
    if not obj_terms:
        obj_terms = [float(pr["cd"]) for pr in final_pts]

    closeness = float(sum(violations.values()))
    passed = all(v <= 1e-12 for v in violations.values())
    return {
        "pass": passed,
        "closeness": closeness,
        "objective_score": float(np.mean(obj_terms)),
        "violations": violations,
        "geometry": gmetrics,
        "geometry_errors": [],
        "points": final_pts,
    }


def screen_cst_batch_for_goal(
    cst_batch: np.ndarray,
    goal: Goal,
    *,
    top_k: int = 16,
    model_size: str = DEFAULT_MODEL_SIZE,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    cp_min_offset: float = DEFAULT_CP_MIN_OFFSET,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized screening of (B, 18) shapes on ALPHA_GRID, returning (indices, scores).

    Used by catalog lookup to shortlist the top_k candidates in ~0.3 s before running
    exact alpha-refined ``judge_cst_for_goal`` on each shortlisted candidate.
    """
    from camber.geometry import validate_cst_batch

    arr = np.asarray(cst_batch, dtype=float)
    b = len(arr)
    valid, max_t = validate_cst_batch(arr)
    scores = np.full(b, 1e6, dtype=float)

    # Geometric penalties
    idx_valid = np.where(valid)[0]
    if len(idx_valid) == 0:
        return np.array([], dtype=int), np.array([], dtype=float)

    sub_arr = arr[idx_valid]
    nb = len(sub_arr)
    geom_pen = np.zeros(nb, dtype=float)
    if goal.thickness.at_x is not None:
        t_chk = np.array([thickness_at_x(row, goal.thickness.at_x) for row in sub_arr], dtype=float)
    else:
        t_chk = max_t[idx_valid]
    if goal.thickness.min is not None:
        geom_pen += np.maximum(0.0, (goal.thickness.min - t_chk) / 0.02)
    if goal.thickness.max is not None:
        geom_pen += np.maximum(0.0, (t_chk - goal.thickness.max) / 0.02)
    if goal.te_thickness_min > 0.0:
        geom_pen += np.maximum(0.0, (goal.te_thickness_min - sub_arr[:, 17]) / 0.002)

    total_v = geom_pen.copy()
    obj_cd = np.zeros(nb, dtype=float)
    n_g = len(ALPHA_GRID)

    for pt in goal.points:
        re_val = goal.point_re(pt)
        if pt.alpha is not None:
            o = eval_cst_batch(
                sub_arr,
                np.full(nb, float(pt.alpha)),
                np.full(nb, re_val),
                ncrit=goal.effective_ncrit,
                model_size=model_size,
                cp_min_offset=cp_min_offset,
            )
            tv, _ = _point_violation_arrays(
                pt, goal, o["CL"], o["CD"], o["CM"], o["confidence"], o["cp_min"], min_confidence=min_confidence
            )
            total_v += tv
            obj_cd += o["CD"]
        else:
            # Broadcast (nb, n_g)
            cst_rep = np.repeat(sub_arr, n_g, axis=0)
            a_rep = np.tile(ALPHA_GRID, nb)
            r_rep = np.full(nb * n_g, re_val, dtype=float)
            o = eval_cst_batch(
                cst_rep,
                a_rep,
                r_rep,
                ncrit=goal.effective_ncrit,
                model_size=model_size,
                cp_min_offset=cp_min_offset,
            )
            cl = o["CL"].reshape(nb, n_g)
            cd = o["CD"].reshape(nb, n_g)
            cm = o["CM"].reshape(nb, n_g)
            cf = o["confidence"].reshape(nb, n_g)
            cp = o["cp_min"].reshape(nb, n_g)

            if pt.cl is not None:
                # Allow 0.5-deg grid interpolation slack during screening so no true passer is missed
                screen_pt = OperatingPoint(
                    name=pt.name,
                    re=pt.re,
                    speed_mps=pt.speed_mps,
                    alpha=None,
                    cl=pt.cl,
                    cl_tol=max(pt.cl_tol, 0.06),
                    cl_min=pt.cl_min,
                    cl_max=pt.cl_max,
                    cd_max=pt.cd_max,
                    objective=pt.objective,
                )
            else:
                screen_pt = pt
            tv, _ = _point_violation_arrays(
                screen_pt, goal, cl, cd, cm, cf, cp, min_confidence=min_confidence
            )
            best_j = np.argmin(tv + 0.01 * cd, axis=1)
            rows = np.arange(nb)
            total_v += tv[rows, best_j]
            obj_cd += cd[rows, best_j]

    scores[idx_valid] = total_v + 0.05 * (obj_cd / max(len(goal.points), 1))
    order = np.argsort(scores)[: min(top_k, len(idx_valid))]
    return order, scores[order]
