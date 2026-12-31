"""Standalone XFoil subprocess wrapper, Cp_min calibration, and release audit.

Calls the external GPL ``xfoil`` binary as a separate process (never vendored).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from camber.geometry import thickness_at_x, validate_cst_geometry, write_selig_dat
from camber.goal import Goal
from camber.judge import (
    DEFAULT_CP_MIN_OFFSET,
    DEFAULT_MODEL_SIZE,
    eval_cst_batch,
    judge_cst_for_goal,
)


def find_xfoil_binary() -> str | None:
    """Locate the external xfoil binary from env, PATH, or ~/.local/bin/xfoil."""
    env_bin = os.environ.get("XFOIL_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("xfoil")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "xfoil"
    if local_bin.is_file():
        return str(local_bin)
    return None


def xfoil_available() -> bool:
    return find_xfoil_binary() is not None


_ITER_RE = re.compile(
    r"a\s*=\s*([-\d.]+)\s+CL\s*=\s*([-\d.]+)\s+Cm\s*=\s*([-\d.]+)\s+CD\s*=\s*([-\d.]+)"
)


def _parse_stdout_point(stdout: str) -> dict | None:
    # Split on the final OPER prompt/command so an earlier warmup step does not mask final status
    tail = stdout.split("CPWR cp.txt")[0] if "CPWR cp.txt" in stdout else stdout
    # Take the portion after the last ALFA/CL invocation marker ("a =" header block)
    last_solve = tail.rsplit("Calculating unit vorticity", 1)[-1]
    # Check the last 12 lines before CPWR for non-convergence
    last_lines = "\n".join(last_solve.splitlines()[-15:])
    if "Convergence failed" in last_lines or "NOT converged" in last_lines:
        return None
    matches = _ITER_RE.findall(last_solve)
    if not matches:
        return None
    a_s, cl_s, cm_s, cd_s = matches[-1]
    return {
        "alpha": float(a_s),
        "CL": float(cl_s),
        "CM": float(cm_s),
        "CD": float(cd_s),
    }


def _parse_cp_file(path: Path) -> tuple[float | None, int]:
    if not path.exists():
        return None, 0
    cps: list[float] = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 2:
            try:
                cps.append(float(parts[-1]))
            except ValueError:
                continue
    if not cps:
        return None, 0
    return float(min(cps)), len(cps)


def _run_xfoil_once(
    dat_text: str,
    *,
    exe: str,
    re: float,
    alpha: float | None,
    cl_target: float | None,
    ncrit: float,
    n_panels: int,
    max_iter: int,
    alpha_step: float,
    warmup_alpha: float | None,
    timeout_s: float,
) -> dict:
    with tempfile.TemporaryDirectory(prefix="camber-xfoil-") as tmpdir:
        tdir = Path(tmpdir)
        dat_path = tdir / "foil.dat"
        cp_path = tdir / "cp.txt"
        dat_path.write_text(dat_text, encoding="utf-8")

        cmds = [
            "PLOP",
            "G F",
            "",
            "LOAD foil.dat",
        ]
        if int(n_panels) == 160:
            cmds.append("PANE")
        else:
            cmds += ["PPAR", f"N {int(n_panels)}", "", ""]
        cmds += [
            "OPER",
            f"VISC {float(re):.1f}",
            "VPAR",
            f"N {float(ncrit):.2f}",
            "",
            f"ITER {int(max_iter)}",
        ]
        step_mag = max(0.5, float(alpha_step))
        if cl_target is not None:
            # Step smoothly from 0 deg toward warmup_alpha (if known) before solving exact CL
            if warmup_alpha is not None and abs(warmup_alpha) > step_mag + 0.2:
                step = step_mag if warmup_alpha > 0 else -step_mag
                a_cur = 0.0
                steps_n = 0
                while abs(warmup_alpha - a_cur) > step_mag + 1e-6 and steps_n < 30:
                    cmds.append(f"ALFA {a_cur:.3f}")
                    a_cur += step
                    steps_n += 1
                cmds.append(f"ALFA {warmup_alpha:.3f}")
            else:
                cmds.append("ALFA 0.0")
            cmds.append(f"CL {float(cl_target):.5f}")
        else:
            assert alpha is not None
            a_val = float(alpha)
            if abs(a_val) > step_mag + 0.5:
                step = step_mag if a_val > 0 else -step_mag
                a_cur = 0.0
                steps_n = 0
                while abs(a_val - a_cur) > step_mag + 1e-6 and steps_n < 30:
                    cmds.append(f"ALFA {a_cur:.3f}")
                    a_cur += step
                    steps_n += 1
            elif abs(a_val) > 0.1:
                cmds.append("ALFA 0.0")
            cmds.append(f"ALFA {a_val:.4f}")
        cmds += ["CPWR cp.txt", "", "QUIT", ""]
        script = "\n".join(cmds)

        stdout = ""
        stderr = ""
        rc = None
        try:
            proc = subprocess.run(
                [exe],
                input=script,
                text=True,
                capture_output=True,
                cwd=tmpdir,
                timeout=timeout_s,
                check=False,
            )
            timed_out = False
            stdout = proc.stdout
            stderr = proc.stderr
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True

        pol = _parse_stdout_point(stdout)
        cp_min, n_cp = _parse_cp_file(cp_path)

    if timed_out or pol is None or cp_min is None or not math.isfinite(pol["CD"]) or pol["CD"] <= 0:
        return {
            "converged": False,
            "timed_out": timed_out,
            "returncode": rc,
            "stderr_tail": stderr[-250:],
            "stdout_tail": stdout[-350:],
            "alpha": float(alpha) if alpha is not None else float("nan"),
            "CL": float("nan"),
            "CD": float("nan"),
            "CM": float("nan"),
            "cp_min": float("nan"),
            "n_cp_points": n_cp,
        }

    return {
        "converged": True,
        "timed_out": False,
        "alpha": float(pol["alpha"]),
        "CL": float(pol["CL"]),
        "CD": float(pol["CD"]),
        "CM": float(pol["CM"]),
        "cp_min": float(cp_min),
        "n_cp_points": n_cp,
    }


def run_xfoil_point(
    cst_or_dat: np.ndarray | str,
    *,
    re: float,
    alpha: float | None = None,
    cl_target: float | None = None,
    ncrit: float = 9.0,
    n_panels: int = 160,
    max_iter: int = 120,
    warmup_alpha: float | None = None,
    retry_fine: bool = True,
    timeout_s: float = 15.0,
    xfoil_bin: str | None = None,
) -> dict:
    """Run external XFoil at one (Re, alpha or CL) point with automatic 1-deg low-Re retry."""
    exe = xfoil_bin or find_xfoil_binary()
    if not exe:
        raise FileNotFoundError("External xfoil binary not found on PATH or ~/.local/bin/xfoil.")
    if alpha is None and cl_target is None:
        raise ValueError("Provide either alpha or cl_target.")

    dat_text = cst_or_dat if isinstance(cst_or_dat, str) else write_selig_dat(cst_or_dat, name="camber")
    res = _run_xfoil_once(
        dat_text,
        exe=exe,
        re=re,
        alpha=alpha,
        cl_target=cl_target,
        ncrit=ncrit,
        n_panels=n_panels,
        max_iter=max_iter,
        alpha_step=2.0,
        warmup_alpha=warmup_alpha,
        timeout_s=timeout_s,
    )
    if res["converged"] or not retry_fine:
        return res

    # Retry with 1-deg alpha stepping and higher iteration cap (handles low-Re laminar bubbles)
    return _run_xfoil_once(
        dat_text,
        exe=exe,
        re=re,
        alpha=alpha,
        cl_target=cl_target,
        ncrit=ncrit,
        n_panels=n_panels,
        max_iter=max(220, max_iter),
        alpha_step=1.0,
        warmup_alpha=warmup_alpha,
        timeout_s=timeout_s,
    )


def audit_cst_with_xfoil(
    cst: np.ndarray,
    goal: Goal,
    *,
    nf_result: dict | None = None,
    n_panels: int = 160,
    max_iter: int = 120,
    xfoil_bin: str | None = None,
) -> dict:
    """Audit one CST section against a Goal using external XFoil (no NeuralFoil offset)."""
    arr = np.asarray(cst, dtype=float)
    valid, gmetrics, gerrors = validate_cst_geometry(arr)
    if not valid:
        return {
            "converged": True,
            "pass": False,
            "geometry_errors": gerrors,
            "points": [],
            "violations": {"geometry": 10.0},
        }

    nf_res = nf_result or judge_cst_for_goal(arr, goal)
    violations: dict[str, float] = {}
    t_val = (
        thickness_at_x(arr, goal.thickness.at_x)
        if goal.thickness.at_x is not None
        else float(gmetrics["max_thickness"])
    )
    if goal.thickness.min is not None and t_val < goal.thickness.min:
        violations["thickness_min"] = (goal.thickness.min - t_val) / 0.02
    if goal.thickness.max is not None and t_val > goal.thickness.max:
        violations["thickness_max"] = (t_val - goal.thickness.max) / 0.02
    if goal.te_thickness_min > 0.0 and float(gmetrics["te_thickness"]) < goal.te_thickness_min:
        violations["te_thickness"] = (goal.te_thickness_min - float(gmetrics["te_thickness"])) / 0.002

    pt_outs: list[dict] = []
    all_conv = True
    for idx, pt in enumerate(goal.points):
        re_val = goal.point_re(pt)
        nf_pt = nf_res["points"][idx] if idx < len(nf_res.get("points", [])) else None
        if pt.alpha is not None:
            xf = run_xfoil_point(
                arr,
                re=re_val,
                alpha=pt.alpha,
                ncrit=goal.effective_ncrit,
                n_panels=n_panels,
                max_iter=max_iter,
                xfoil_bin=xfoil_bin,
            )
        elif pt.cl is not None:
            hint_a = float(nf_pt["alpha"]) if nf_pt is not None else None
            xf = run_xfoil_point(
                arr,
                re=re_val,
                cl_target=pt.cl,
                ncrit=goal.effective_ncrit,
                n_panels=n_panels,
                max_iter=max_iter,
                warmup_alpha=hint_a,
                xfoil_bin=xfoil_bin,
            )
            if not xf["converged"] and hint_a is not None:
                xf = run_xfoil_point(
                    arr,
                    re=re_val,
                    alpha=hint_a,
                    ncrit=goal.effective_ncrit,
                    n_panels=n_panels,
                    max_iter=max_iter,
                    xfoil_bin=xfoil_bin,
                )
        else:
            a_use = float(nf_pt["alpha"]) if nf_pt is not None else 4.0
            xf = run_xfoil_point(
                arr,
                re=re_val,
                alpha=a_use,
                ncrit=goal.effective_ncrit,
                n_panels=n_panels,
                max_iter=max_iter,
                xfoil_bin=xfoil_bin,
            )
            # Alpha is free: if fixed NF alpha missed cl_min or failed to converge, let XFoil solve cl_min directly
            if pt.cl_min is not None and (not xf["converged"] or xf["CL"] < pt.cl_min):
                xf_cl = run_xfoil_point(
                    arr,
                    re=re_val,
                    cl_target=pt.cl_min + 0.006,
                    ncrit=goal.effective_ncrit,
                    n_panels=n_panels,
                    max_iter=max_iter,
                    warmup_alpha=a_use,
                    xfoil_bin=xfoil_bin,
                )
                if xf_cl["converged"]:
                    xf = xf_cl

        if not xf["converged"]:
            all_conv = False
            violations[f"{pt.name}.convergence"] = 1.0
            pt_outs.append({"name": pt.name, "re": re_val, **xf})
            continue

        cl, cd, cm, cp_min = xf["CL"], xf["CD"], xf["CM"], xf["cp_min"]
        if pt.cl is not None and abs(cl - pt.cl) > pt.cl_tol + 1e-6:
            violations[f"{pt.name}.cl"] = (abs(cl - pt.cl) - pt.cl_tol) / max(pt.cl_tol, 0.02)
        if pt.cl_min is not None and cl < pt.cl_min - 1e-6:
            violations[f"{pt.name}.cl_min"] = (pt.cl_min - cl) / 0.1
        if pt.cl_max is not None and cl > pt.cl_max + 1e-6:
            violations[f"{pt.name}.cl_max"] = (cl - pt.cl_max) / 0.1
        if pt.cd_max is not None and cd > pt.cd_max + 1e-6:
            violations[f"{pt.name}.cd"] = (cd - pt.cd_max) / max(pt.cd_max, 0.005)
        if goal.cm_min is not None and cm < goal.cm_min - 1e-6:
            violations[f"{pt.name}.cm"] = (goal.cm_min - cm) / 0.05
        sigma = goal.point_sigma(pt)
        if sigma is not None and goal.cavitation is not None:
            cp_lim = sigma * (1.0 - goal.cavitation.margin)
            if -cp_min > cp_lim + 1e-6:
                violations[f"{pt.name}.cavitation"] = (-cp_min - cp_lim) / max(cp_lim, 0.5)

        pt_outs.append({"name": pt.name, "re": re_val, "sigma": sigma, **xf})

    return {
        "converged": all_conv,
        "pass": all_conv and not violations,
        "violations": violations,
        "points": pt_outs,
    }
