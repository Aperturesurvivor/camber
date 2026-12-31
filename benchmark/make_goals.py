"""Make the frozen test goals (goals-v4.json). It refuses to overwrite the file.

Every feasible goal comes from a shape that is known to meet it (the witness), so every one can be solved:

- a witness is a published section with random bumps, or a design from a cross-entropy search in bump space;
- a witness is never a published section, and it differs from every published section by at least 0.2% of
  the chord somewhere, so the tool's table cannot contain the answer;
- speeds are drawn freely, and lift follows level flight, CL ~ 1/V^2, at 2 to 4 points;
- no goal is kept or dropped because of how any method does on it.

Impossible goals break a stated physical bound (field ``bound``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from camber.geometry import _cst_basis, cst_surfaces, validate_cst_batch, validate_cst_geometry
from camber.goal import NU_AIR, NU_WATER, CavitationSpec, Goal, OperatingPoint, ThicknessSpec, cavitation_number
from camber.judge import eval_cst_batch, judge_cst_for_goal
from camber.table import load_table

OUT = Path(__file__).parent / "goals-v4.json"
SEED = 20270115
COUNTS = {"normal_air": 120, "hard_air": 120, "water": 120, "impossible": 40}
SHAPES = {"normal_air": ("bump",), "hard_air": ("search",), "water": ("bump", "search", "search")}
MIN_GAP = 0.002  # of the chord, to every published section
ALPHAS = np.linspace(-4.0, 14.0, 19)
BUMP_X = np.array([0.05, 0.15, 0.30, 0.45, 0.60, 0.80])
N_STATIONS = 80


def _bumps(x: np.ndarray) -> np.ndarray:
    """Hicks-Henne bumps, shape (6, N)."""
    m = np.log(0.5) / np.log(BUMP_X)
    return np.sin(np.pi * np.clip(x, 1e-9, 1.0)[None, :] ** m[:, None]) ** 3


def _fit_matrix() -> np.ndarray:
    """Linear map from 18 CST numbers to stacked (upper, lower) surfaces."""
    x, basis, lem = _cst_basis(N_STATIONS)
    z = np.zeros_like(basis)
    up = np.vstack([basis, z, lem[None], 0.5 * x[None]])
    lo = np.vstack([z, basis, lem[None], -0.5 * x[None]])
    return np.hstack([up, lo]).T


_A = _fit_matrix()
_PINV = np.linalg.pinv(_A)
_B = _bumps(_cst_basis(N_STATIONS)[0])


def bump_variant(cst: np.ndarray, amp: np.ndarray) -> np.ndarray:
    """Add bumps (B, 12) in chord units to one section and refit CST; TE thickness is kept."""
    amp = np.atleast_2d(amp)
    _x, yu, yl = cst_surfaces(cst, N_STATIONS)
    surf = np.hstack([yu + amp[:, :6] @ _B, yl + amp[:, 6:] @ _B])
    out = surf @ _PINV.T
    out[:, 17] = cst[17]
    return out


def _r(v: float, nd: int) -> float:
    return round(float(v), nd)


def _air_points(rng: np.random.Generator) -> dict:
    n = int(rng.integers(2, 5))
    chord = _r(rng.uniform(0.10, 0.35), 3)
    re1 = math.exp(rng.uniform(math.log(1.0e5), math.log(4.0e5)))
    ratio = np.sort(np.r_[1.0, rng.uniform(1.2, 2.6, size=n - 1)])
    cl1 = rng.uniform(0.55, 1.15)
    return {"medium": "air", "chord": chord, "v": re1 * ratio * NU_AIR / chord, "cl": cl1 / ratio**2, "nu": NU_AIR, "ncrit": 9.0}


def _water_points(rng: np.random.Generator) -> dict:
    n = int(rng.integers(2, 5))
    chord = _r(rng.uniform(0.09, 0.22), 3)
    v1 = rng.uniform(3.5, 6.0)
    ratio = np.sort(np.r_[1.0, rng.uniform(1.2, 2.4, size=n - 1)])
    cl1 = rng.uniform(0.50, 1.00)
    return {
        "medium": "water", "chord": chord, "v": v1 * ratio, "cl": cl1 / ratio**2, "nu": NU_WATER, "ncrit": 4.0,
        "depth": _r(rng.uniform(0.3, 1.0), 2),
    }  # fmt: skip


def _drag_at_cl(cst: np.ndarray, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """Mean CD at the spec's lift points (interpolated on the alpha grid) and a penalty, for (B, 18) shapes."""
    b, na = len(cst), len(ALPHAS)
    cd_sum, pen = np.zeros(b), np.zeros(b)
    for v, cl in zip(spec["v"], spec["cl"]):
        o = eval_cst_batch(
            np.repeat(cst, na, axis=0), np.tile(ALPHAS, b), np.full(b * na, v * spec["chord"] / spec["nu"]), ncrit=spec["ncrit"]
        )
        o = {k: a.reshape(b, na) for k, a in o.items()}
        j = np.argmax(o["CL"] >= cl, axis=1)
        reach = o["CL"].max(axis=1) >= cl
        j = np.clip(j, 1, na - 1)
        row = np.arange(b)
        c0, c1 = o["CL"][row, j - 1], o["CL"][row, j]
        w = np.clip((cl - c0) / np.where(np.abs(c1 - c0) < 1e-6, 1e-6, c1 - c0), 0.0, 1.0)
        at = {k: (1 - w) * o[k][row, j - 1] + w * o[k][row, j] for k in ("CD", "CM", "confidence", "cp_min")}
        cd_sum += at["CD"]
        pen += np.where(reach, 0.0, 1.0) + 2.0 * np.maximum(0.0, 0.88 - at["confidence"])
        if spec["medium"] == "water":
            sig = cavitation_number(v, depth_m=spec["depth"])
            pen += 1.0 * np.maximum(0.0, -at["cp_min"] - 0.88 * sig)
    return cd_sum / len(spec["v"]), pen


def _cross_entropy_design(cst0: np.ndarray, spec: dict, rng: np.random.Generator, iters: int = 14, pop: int = 40) -> np.ndarray:
    """Lower drag at the spec's points by a cross-entropy search over 12 bump heights, thickness held."""
    mu, sd = np.zeros(12), np.full(12, 0.006)
    t0 = float(validate_cst_geometry(cst0)[1]["max_thickness"])
    best, best_s = cst0, math.inf
    for _ in range(iters):
        amp = mu + sd * rng.standard_normal((pop, 12))
        amp[0] = mu
        c = bump_variant(cst0, amp)
        ok, t = validate_cst_batch(c)
        cd, pen = _drag_at_cl(np.where(ok[:, None], c, cst0), spec)
        s = 100.0 * cd + pen + 20.0 * np.maximum(0.0, np.abs(t - t0) - 0.01) + np.where(ok, 0.0, 1e3)
        el = np.argsort(s)[:8]
        if s[el[0]] < best_s:
            best_s, best = float(s[el[0]]), c[el[0]]
        mu = amp[el].mean(axis=0)
        sd = np.maximum(amp[el].std(axis=0), 4e-4)
    return best


def goal_from_shape(cst: np.ndarray, spec: dict, rng: np.random.Generator, *, tight: bool) -> Goal | None:
    """Turn a shape's own judged performance at the spec's points into a goal it passes, or None."""
    tol = [_r(rng.uniform(0.02, 0.05), 3) for _ in spec["v"]]
    cav = CavitationSpec(depth_m=spec["depth"], margin=0.10) if spec["medium"] == "water" else None

    def mk(cds=None, **kw) -> Goal:
        pts = []
        for i, (v, cl) in enumerate(zip(spec["v"], spec["cl"])):
            lift = {"cl_min": _r(cl, 3)} if (i == 0 and spec["floor"]) else {"cl": _r(cl, 3), "cl_tol": tol[i]}
            pts.append(OperatingPoint(name=f"v{i + 1}", speed_mps=_r(v, 2), cd_max=None if cds is None else cds[i], **lift))
        return Goal(medium=spec["medium"], chord_m=spec["chord"], points=tuple(pts), cavitation=cav, ncrit=spec["ncrit"], **kw)

    res = judge_cst_for_goal(cst, mk())
    if not res["pass"]:
        return None
    pad = (1.01, 1.03) if tight else (1.10, 1.40)
    cds = [_r(p["cd"] * rng.uniform(*pad), 5) for p in res["points"]]
    t = float(res["geometry"]["max_thickness"])
    te = float(res["geometry"]["te_thickness"])
    cm = min(p["cm"] for p in res["points"])
    kw: dict = {}
    if rng.random() < 0.8:
        kw["cm_min"] = _r(cm - (rng.uniform(0.004, 0.010) if tight else rng.uniform(0.01, 0.03)), 3)
    t_pad = rng.uniform(0.004, 0.008) if tight else rng.uniform(0.008, 0.02)
    kw["thickness"] = ThicknessSpec(min=_r(t - t_pad, 3), max=_r(t + t_pad, 3) if rng.random() < 0.5 else None)
    if te >= 0.001 and rng.random() < 0.5:
        kw["te_thickness_min"] = math.floor(te * 0.95 * 1e4) / 1e4
    g = mk(cds, **kw)
    return g if judge_cst_for_goal(cst, g)["pass"] else None


def impossible_goals(n: int, rng: np.random.Generator) -> list[dict]:
    """Half ask for less drag than half a laminar flat plate's skin friction; half break the lift/suction bound."""
    out = []
    for k in range(n):
        if k % 2 == 0:
            s = _air_points(rng) if k % 4 == 0 else _water_points(rng)
            pts = []
            for i, (v, cl) in enumerate(zip(s["v"], s["cl"])):
                blasius = 2 * 1.328 / math.sqrt(v * s["chord"] / s["nu"])
                cap = blasius * (rng.uniform(0.30, 0.50) if i == len(s["v"]) - 1 else rng.uniform(2.5, 4.0))
                pts.append(OperatingPoint(name=f"v{i + 1}", speed_mps=_r(v, 2), cl=_r(cl, 3), cl_tol=0.03, cd_max=_r(cap, 5)))
            g = Goal(medium=s["medium"], chord_m=s["chord"], points=tuple(pts), thickness=ThicknessSpec(min=_r(rng.uniform(0.08, 0.14), 3)), ncrit=s["ncrit"])
            bound = "drag cap below half the laminar flat-plate friction 2*1.328/sqrt(Re) at the last point"
        else:
            # Pressure on the lower side is at most stagnation (Cp <= 1) and on the upper side at least
            # -sigma_allowed, so the normal-force coefficient is at most 1 + sigma_allowed.
            v, depth = rng.uniform(20.0, 30.0), _r(rng.uniform(0.3, 1.0), 2)
            allow = 0.9 * cavitation_number(_r(v, 2), depth_m=depth)
            cl = (1.0 + allow) * rng.uniform(1.15, 1.35)
            chord = _r(rng.uniform(0.09, 0.22), 3)
            pts = (
                OperatingPoint(name="v1", speed_mps=_r(v * 0.4, 2), cl=0.4, cl_tol=0.04, cd_max=0.015),
                OperatingPoint(name="v2", speed_mps=_r(v, 2), cl_min=_r(cl, 3), cd_max=0.05),
            )
            g = Goal(medium="water", chord_m=chord, points=pts, thickness=ThicknessSpec(min=0.10), cavitation=CavitationSpec(depth_m=depth, margin=0.10), ncrit=4.0)
            bound = "lift above 1 + allowed suction (lower side Cp <= 1, upper side Cp >= -0.9 sigma) at the last point"
        out.append({"split": "impossible", "goal": g.to_dict(), "witness_cst": None, "source": None, "shape": None, "bound": bound})
    return out


def surfaces(cst: np.ndarray) -> np.ndarray:
    _x, yu, yl = cst_surfaces(np.atleast_2d(cst), N_STATIONS)
    return np.hstack([yu, yl])


def make_goals(seed: int = SEED, counts: dict[str, int] = COUNTS, version: str = "v4") -> dict:
    rng = np.random.default_rng(seed)
    table = load_table()
    published = surfaces(table.cst)
    items: list[dict] = []
    for tier, shapes in SHAPES.items():
        got = 0
        while got < counts[tier]:
            i = int(rng.integers(len(table.cst)))
            spec = _water_points(rng) if tier == "water" else _air_points(rng)
            spec["floor"] = bool(rng.random() < 0.5)
            shape = shapes[got % len(shapes)]
            if shape == "bump":
                cst = bump_variant(table.cst[i], rng.normal(0.0, 0.003, size=12))[0]
            else:
                cst = _cross_entropy_design(table.cst[i], spec, rng)
            cst = np.round(cst, 6)
            if not validate_cst_geometry(cst)[0]:
                continue
            gap = float(np.abs(published - surfaces(cst)).max(axis=1).min())
            if gap < MIN_GAP:
                continue
            g = goal_from_shape(cst, spec, rng, tight=shape == "search")
            if g is None:
                continue
            items.append({"id": f"{version}_{tier}_{got:03d}", "split": tier, "goal": g.to_dict(), "witness_cst": cst.tolist(),
                          "source": str(table.names[i]), "shape": shape, "gap_to_published": round(gap, 5)})  # fmt: skip
            got += 1
    for k, it in enumerate(impossible_goals(counts["impossible"], rng)):
        items.append({"id": f"{version}_impossible_{k:03d}", **it})
    return {"version": f"goals-{version}", "seed": seed, "splits": counts, "n_goals": len(items), "goals": items}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", action="store_true", help="a small practice set with another seed, for development")
    a = ap.parse_args()
    out = OUT.with_name("goals-dev.json") if a.dev else OUT
    if out.exists():
        print(f"{out} is frozen; refusing to overwrite.")
        return 1
    data = make_goals(20270114, {"normal_air": 30, "hard_air": 30, "water": 30, "impossible": 6}, "dev") if a.dev else make_goals()
    out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(out.name, data["n_goals"], hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
