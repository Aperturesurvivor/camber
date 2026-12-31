"""The browser demo's Python side: a filled-in form goes in, a checked section and its files come out.

This file, the camber package and NeuralFoil run in the visitor's browser through Pyodide. Nothing is sent to a server.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np

from camber import PRESETS, CavitationSpec, Design, Goal, OperatingPoint, ThicknessSpec, solve
from camber import search as camber_search
from camber.geometry import cst_surfaces, cst_to_coordinates
from camber.table import Table

EXAMPLES = {
    "Small boat hydrofoil": "small_boat_hydrofoil",
    "Wing foil": "wing_foil",
    "eFoil": "efoil",
    "Boat rudder": "boat_rudder",
    "RC glider": "rc_glider",
    "Small UAV wing": "small_uav",
}
WEB_CALLS = 1000  # keeps an impossible request short


# The table file: half-precision polars, stored as differences along the angle axis with the two bytes of each number apart.
def pack_table(t: Table, path: Path) -> None:
    d = np.diff(t.polars.view(np.uint16), axis=-1, prepend=np.uint16(0)).astype("<u2")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:  # the outer zip compresses it
        z.writestr(zipfile.ZipInfo("polars"), np.moveaxis(d.view(np.uint8).reshape(*d.shape, 2), -1, 0).tobytes())
        z.writestr(zipfile.ZipInfo("shape"), json.dumps(d.shape))
        z.writestr(zipfile.ZipInfo("names"), json.dumps([str(n) for n in t.names]))
        for k in ("cst", "max_t", "t_at_x"):
            a = getattr(t, k)
            z.writestr(zipfile.ZipInfo(k), a.tobytes())
            z.writestr(zipfile.ZipInfo(k + ".meta"), json.dumps([a.dtype.str, a.shape]))


def unpack_table(path: Path) -> Table:
    with zipfile.ZipFile(path) as z:
        shape = json.loads(z.read("shape"))
        lo, hi = np.frombuffer(z.read("polars"), np.uint8).reshape(2, *shape)
        d = lo.astype(np.uint16) | (hi.astype(np.uint16) << 8)
        rest = {}
        for k in ("cst", "max_t", "t_at_x"):
            dtype, sh = json.loads(z.read(k + ".meta"))
            rest[k] = np.frombuffer(z.read(k), dtype).reshape(sh)
        return Table(np.array(json.loads(z.read("names"))), polars=np.cumsum(d, axis=-1, dtype=np.uint16).view(np.float16), **rest)


def use_table(path: Path) -> None:
    t = unpack_table(path)
    solve.load_table = lambda: t


def on_check(report) -> None:
    """Call report(n) after each search check, so the page can show progress."""
    n, judge = 0, solve.judge_cst_for_goal

    def counted(*a, **k):
        nonlocal n
        n += 1
        if n % 10 == 0:
            report(n)
        return judge(*a, **k)

    solve.judge_cst_for_goal = camber_search.judge_cst_for_goal = counted

    def reset():
        nonlocal n
        n = 0

    on_check.reset = reset


def goal_to_form(g: Goal) -> dict:
    points = []
    for p in g.points:
        v = p.speed_mps or p.re * g.effective_nu / g.chord_m
        points.append({"name": p.name, "speed": round(v, 2), "cl": p.cl if p.cl is not None else p.cl_min, "kind": "exact" if p.cl is not None else "min", "cd": p.cd_max})
    pct = lambda v: round(100 * v, 3) if v else None  # noqa: E731
    return {
        "medium": g.medium, "chord": round(g.chord_m * 1000), "points": points, "t_min": pct(g.thickness.min), "t_max": pct(g.thickness.max),
        "te_min": pct(g.te_thickness_min), "cm_min": g.cm_min, "cavitation": g.cavitation is not None, "depth": g.cavitation.depth_m if g.cavitation else 0.5,
    }  # fmt: skip


def examples() -> dict:
    return {label: goal_to_form(PRESETS[key]) for label, key in EXAMPLES.items()}


def _num(v, what: str, *, blank: bool = False) -> float | None:
    if v is None or str(v).strip() == "":
        if blank:
            return None
        raise ValueError(f"Enter a number for {what}.")
    try:
        x = float(v)
    except ValueError:
        raise ValueError(f"Enter a number for {what}. It is {v!r} now.") from None
    if not np.isfinite(x):
        raise ValueError(f"Enter a number for {what}.")
    return x


def _between(x: float | None, lo: float, hi: float, what: str, unit: str) -> None:
    if x is not None and not lo <= x <= hi:
        raise ValueError(f"{what} must be from {lo:g} to {hi:g}{unit}.")


def form_to_goal(f: dict) -> Goal:
    chord = _num(f.get("chord"), "the chord")
    if chord <= 0:
        raise ValueError("The chord must be more than zero.")
    points = []
    for i, r in enumerate(f["points"]):
        name = str(r.get("name") or "").strip() or f"speed {i + 1}"
        cl = _num(r.get("cl"), f"the lift coefficient of {name}")
        speed, cd = _num(r.get("speed"), f"the speed of {name}"), _num(r.get("cd"), f"the drag limit of {name}", blank=True)
        if speed <= 0 or (cd is not None and cd <= 0):
            raise ValueError(f"The speed and the drag limit of {name} must be more than zero.")
        lift = {"cl_min": cl} if r.get("kind") == "min" else {"cl": cl, "cl_tol": 0.03}
        points.append(OperatingPoint(name=name, speed_mps=speed, cd_max=cd, **lift))
    if not points:
        raise ValueError("Add at least one speed.")
    t_min, t_max = _num(f.get("t_min"), "the least thickness", blank=True), _num(f.get("t_max"), "the most thickness", blank=True)
    te, depth = _num(f.get("te_min"), "the trailing edge", blank=True) or 0, None
    _between(t_min or None, 3, 30, "The least thickness", "% of the chord")
    _between(t_max or None, 3, 30, "The most thickness", "% of the chord")
    _between(te, 0, 5, "The least trailing edge", "% of the chord")
    if t_min and t_max and t_min > t_max:
        raise ValueError("The least thickness is more than the most thickness.")
    if f["medium"] == "water" and f.get("cavitation"):
        depth = _num(f.get("depth"), "the depth")
        _between(depth, 0, 1000, "The depth", " m")
    return Goal(
        medium=f["medium"], chord_m=chord / 1000, points=tuple(points), cm_min=_num(f.get("cm_min"), "the pitching moment", blank=True),
        thickness=ThicknessSpec(min=t_min / 100 if t_min else None, max=t_max / 100 if t_max else None),
        te_thickness_min=te / 100,
        cavitation=CavitationSpec(depth_m=depth) if depth is not None else None,
    )  # fmt: skip


def template_svg(d: Design, chord_m: float) -> str:
    """The outline at real size, in millimetres, for printing or cutting."""
    mm, pad = chord_m * 1000, 10
    xy = cst_to_coordinates(d.cst, 150) * mm
    top, h = xy[:, 1].max(), xy[:, 1].max() - xy[:, 1].min()
    pts = " ".join(f"{x + pad:.3f},{top - y + pad:.3f}" for x, y in xy)
    w, tall = max(mm, 100) + 2 * pad, h + 2 * pad + 8
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}mm" height="{tall:.2f}mm" viewBox="0 0 {w:.2f} {tall:.2f}">'
        f'<polygon points="{pts}" fill="none" stroke="black" stroke-width="0.2"/>'
        f'<path d="M{pad} {tall - 5:.2f}h20" stroke="black" stroke-width="0.3"/>'
        f'<text x="{pad + 22}" y="{tall - 4:.2f}" font-size="3" font-family="sans-serif">20 mm: measure this line after you print</text></svg>\n'
    )


def run(form: dict) -> dict:
    """Design one section. A bad form gives {"error": text}."""
    if hasattr(on_check, "reset"):
        on_check.reset()
    try:
        g = form_to_goal(form)
    except ValueError as e:
        return {"error": str(e)}
    d = solve.design(g, max_calls=WEB_CALLS)
    geo = d.check["geometry"]
    x, yu, yl = cst_surfaces(d.cst, 120)
    return {
        "passed": d.passed, "changed": d.changed, "start": d.start, "calls": d.calls,
        "missed": [k for k, v in d.check["violations"].items() if v > 0],
        "points": [{k: p[k] for k in ("name", "re", "alpha", "cl", "cd", "cm")} for p in d.check["points"]],
        "thickness": geo.get("max_thickness"), "camber": geo.get("max_camber"), "te": geo.get("te_thickness"), "chord": g.chord_m,
        "x": np.round(x, 5).tolist(), "upper": np.round(yu, 5).tolist(), "lower": np.round(yl, 5).tolist(),
        "files": {"camber-foil.dat": d.dat(), "camber-foil-real-size.svg": template_svg(d, g.chord_m), "goal.json": json.dumps(g.to_dict(), indent=2)},
    }  # fmt: skip


def run_json(form: str) -> str:
    return json.dumps(run(json.loads(form)))
