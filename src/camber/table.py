"""The stored lookup table: polars of every published section, computed once on the user's own computer.

The section coordinates come from the installed AeroSandbox package. Nothing from them is shipped here.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from functools import cached_property, lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np

from camber.geometry import CST_DIM, thickness_at_x, validate_cst_batch
from camber.goal import Goal, OperatingPoint
from camber.judge import ALPHA_GRID, DEFAULT_MIN_CONFIDENCE, _point_violation_arrays, eval_cst_batch

KEYS = ("CL", "CD", "CM", "confidence", "cp_min")
RE_GRID = np.geomspace(1e4, 1.2e7, 16)
NCRIT_GRID = (4.0, 9.0)
X_GRID = np.linspace(0.02, 0.98, 49)


@dataclass(frozen=True)
class Table:
    names: np.ndarray  # (N,)
    cst: np.ndarray  # (N, 18)
    polars: np.ndarray  # (ncrit, Re, key, N, alpha), float16
    max_t: np.ndarray  # (N,)
    t_at_x: np.ndarray  # (N, 49)

    @cached_property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """The box that the optimizer searches: the 2nd to 98th percentile of the catalog, 8% wider."""
        lo, hi = np.percentile(self.cst, [2, 98], axis=0)
        pad = 0.08 * (hi - lo)
        lo, hi = lo - pad, hi + pad
        lo[0], hi[8] = max(lo[0], 0.045), min(hi[8], -0.045)
        lo[17], hi[17] = 0.0, max(hi[17], 0.012)
        return lo, hi


def cache_path() -> Path:
    root = Path(os.environ.get("CAMBER_CACHE", Path.home() / ".cache" / "camber-foil"))
    return root / f"table_v1_asb{version('aerosandbox')}_nf{version('neuralfoil')}.npz"


def _catalog() -> tuple[np.ndarray, np.ndarray]:
    """Fit 18 shape numbers to every section file in AeroSandbox."""
    import aerosandbox as asb

    names, rows = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in sorted((Path(asb.__file__).parent / "geometry/airfoil/airfoil_database").glob("*.dat")):
            try:
                k = asb.Airfoil(name=f.stem, coordinates=str(f)).to_kulfan_airfoil(n_weights_per_side=8)
                v = np.r_[k.upper_weights, k.lower_weights, float(k.leading_edge_weight), float(k.TE_thickness)].astype(float)
            except (TypeError, ValueError, IndexError, RuntimeError):
                continue  # some files hold no usable section
            if v.shape == (CST_DIM,) and np.isfinite(v).all():
                names.append(f.stem)
                rows.append(v)
    cst = np.array(rows)
    ok = validate_cst_batch(cst)[0]
    return np.array(names)[ok], cst[ok]


def build_table() -> Table:
    names, cst = _catalog()
    n, na = len(cst), len(ALPHA_GRID)
    polars = np.empty((len(NCRIT_GRID), len(RE_GRID), len(KEYS), n, na), np.float16)
    rep, alpha = np.repeat(cst, na, axis=0), np.tile(ALPHA_GRID, n)
    for i, nc in enumerate(NCRIT_GRID):
        for j, re in enumerate(RE_GRID):
            o = eval_cst_batch(rep, alpha, np.full(n * na, re), ncrit=nc)
            for k, key in enumerate(KEYS):
                polars[i, j, k] = np.clip(o[key], -6e4, 6e4).reshape(n, na)
    t_at_x = np.array([[thickness_at_x(c, x) for x in X_GRID] for c in cst], np.float32)
    return Table(names, cst, polars, validate_cst_batch(cst)[1], t_at_x)


@lru_cache(maxsize=1)
def load_table() -> Table:
    """Read the table, or build it on first use (about a minute)."""
    p = cache_path()
    if p.exists():
        with np.load(p, allow_pickle=False) as d:
            return Table(**{k: d[k] for k in Table.__dataclass_fields__})
    t = build_table()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.npz")
    np.savez(tmp, **{k: getattr(t, k) for k in Table.__dataclass_fields__})
    os.replace(tmp, p)
    return t


def lookup(table: Table, goal: Goal, k: int = 5, allowed: np.ndarray | None = None) -> np.ndarray:
    """Positions of the k sections whose stored polars come closest to the goal. Makes no checker call.

    ``allowed`` (a boolean mask) is for benchmarks that hide sections from the lookup.
    """
    if goal.thickness.at_x is None:
        t = table.max_t
    else:
        x = np.interp(goal.thickness.at_x, X_GRID, np.arange(len(X_GRID)))
        j = min(int(x), len(X_GRID) - 2)
        t = table.t_at_x[:, j] * (1 - (x - j)) + table.t_at_x[:, j + 1] * (x - j)
    score = np.zeros(len(table.cst))
    if goal.thickness.min is not None:
        score += np.maximum(0.0, (goal.thickness.min - t) / 0.02)
    if goal.thickness.max is not None:
        score += np.maximum(0.0, (t - goal.thickness.max) / 0.02)
    if goal.te_thickness_min > 0:
        score += np.maximum(0.0, (goal.te_thickness_min - table.cst[:, 17]) / 0.002)
    nc = int(np.argmin([abs(goal.effective_ncrit - v) for v in NCRIT_GRID]))
    rows, cd_sum = np.arange(len(score)), np.zeros(len(score))
    for p in goal.points:
        r = np.interp(np.log(goal.point_re(p)), np.log(RE_GRID), np.arange(len(RE_GRID)))
        j = min(int(r), len(RE_GRID) - 2)
        w = np.float32(r - j)
        pol = table.polars[nc, j].astype(np.float32) * (1 - w) + table.polars[nc, j + 1].astype(np.float32) * w
        if p.alpha is not None:
            a = np.interp(p.alpha, ALPHA_GRID, np.arange(len(ALPHA_GRID)))
            i = min(int(a), len(ALPHA_GRID) - 2)
            pol = pol[..., i : i + 1] * (1 - (a - i)) + pol[..., i + 1 : i + 2] * (a - i)
        elif p.cl is not None:  # the angle grid is coarse, so allow more lift error here than the checker does
            p = OperatingPoint(name=p.name, re=p.re, speed_mps=p.speed_mps, cl=p.cl, cl_tol=max(p.cl_tol, 0.06), cl_min=p.cl_min, cl_max=p.cl_max, cd_max=p.cd_max)
        miss, _ = _point_violation_arrays(p, goal, *pol, min_confidence=DEFAULT_MIN_CONFIDENCE)
        best = np.argmin(miss + 0.01 * pol[1], axis=1)
        score += miss[rows, best]
        cd_sum += pol[1][rows, best]
    score += 0.05 * cd_sum / len(goal.points)
    if allowed is not None:
        score = np.where(allowed, score, np.inf)
    return np.argsort(score, kind="stable")[:k]
