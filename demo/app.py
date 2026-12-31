"""Camber web demo: say how a foil must perform, get a checked section file.

    pip install . gradio==5.50.0 matplotlib && python demo/app.py     # http://127.0.0.1:7863
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from camber import PRESETS, CavitationSpec, Design, Goal, OperatingPoint, ThicknessSpec, design
from camber.geometry import cst_surfaces, cst_to_coordinates
from camber.table import load_table

try:  # Hugging Face ZeroGPU Spaces need one GPU function. Camber runs on the CPU, so nothing calls this one.
    import spaces

    @spaces.GPU
    def _unused() -> None: ...
except ImportError:
    pass

G, RHO = 9.80665, {"water": 1000.0, "air": 1.225}
EXAMPLES = {
    "Small boat hydrofoil": "small_boat_hydrofoil",
    "Wing foil": "wing_foil",
    "eFoil": "efoil",
    "Boat rudder": "boat_rudder",
    "RC glider": "rc_glider",
    "Small UAV wing": "small_uav",
}
HEAD = ["Name", "Speed (m/s)", "Lift coefficient", "Lift is", "Max drag coefficient"]
KINDS = {"exact": "exactly", "min": "at least"}
WEB_CALLS = 1000  # keeps an impossible request to a few seconds


def goal_to_form(label: str) -> list:
    g = PRESETS[EXAMPLES[label]]
    rows = []
    for p in g.points:
        v = p.speed_mps or p.re * g.effective_nu / g.chord_m
        rows.append([p.name, round(v, 2), p.cl if p.cl is not None else p.cl_min, KINDS["exact" if p.cl is not None else "min"], p.cd_max])
    return [
        g.medium, round(g.chord_m * 1000), rows, 100 * (g.thickness.min or 0), 100 * (g.thickness.max or 0),
        100 * g.te_thickness_min, g.cm_min, g.cavitation is not None, g.cavitation.depth_m if g.cavitation else 0.5,
    ]  # fmt: skip


def _num(v, what: str, *, blank: bool = False) -> float | None:
    if v is None or str(v).strip() in ("", "nan", "None"):
        if blank:
            return None
        raise gr.Error(f"Enter a number for {what}.")
    try:
        x = float(v)
    except ValueError:
        raise gr.Error(f"{what} must be a number, and it is {v!r}.") from None
    if x != x or abs(x) == float("inf"):
        raise gr.Error(f"{what} must be a number.")
    return x


def form_to_goal(medium, chord_mm, rows, t_min, t_max, te_min, cm_min, cav, depth) -> Goal:
    pts = []
    for i, r in enumerate(rows):
        if all(v is None or str(v).strip() in ("", "nan", "None") for v in (r[1], r[2])):
            continue
        name = str(r[0] or f"point {i + 1}")
        kind = str(r[3]).strip().lower()
        if kind not in KINDS.values():
            raise gr.Error(f'Point "{name}": "Lift is" must be "exactly" or "at least".')
        cl = _num(r[2], f'the lift coefficient of "{name}"')
        lift = {"cl_min": cl} if kind == KINDS["min"] else {"cl": cl, "cl_tol": 0.03}
        pts.append(OperatingPoint(name=name, speed_mps=_num(r[1], f'the speed of "{name}"'), cd_max=_num(r[4], "drag", blank=True), **lift))
    if not pts:
        raise gr.Error("Add at least one operating point.")
    t_min, t_max, chord = _num(t_min, "thickness", blank=True), _num(t_max, "thickness", blank=True), _num(chord_mm, "the chord")
    water = medium == "water"
    try:
        return Goal(
            medium=medium, chord_m=chord / 1000, points=tuple(pts), cm_min=_num(cm_min, "the pitching moment", blank=True),
            thickness=ThicknessSpec(min=t_min / 100 if t_min else None, max=t_max / 100 if t_max else None),
            te_thickness_min=(_num(te_min, "the trailing edge", blank=True) or 0) / 100,
            cavitation=CavitationSpec(depth_m=_num(depth, "the depth")) if water and cav else None,
        )  # fmt: skip
    except ValueError as e:
        raise gr.Error(str(e)) from e


def fill_lift(medium, rows, mass, area):
    """Lift coefficient = weight / (0.5 * density * speed^2 * area)."""
    mass, area = _num(mass, "the mass"), _num(area, "the wing area")
    if mass <= 0 or area <= 0:
        raise gr.Error("Mass and wing area must be more than zero.")
    out = []
    for r in rows:
        v = _num(r[1], "speed", blank=True)
        out.append([r[0], r[1], round(mass * G / (0.5 * RHO[medium] * v**2 * area), 3) if v else r[2], *r[3:]])
    return out


def template_svg(d: Design, chord_m: float) -> str:
    """The outline at real size, in millimetres, for printing or cutting."""
    mm, pad = chord_m * 1000, 10
    xy = cst_to_coordinates(d.cst, 150) * mm
    top, h = xy[:, 1].max(), xy[:, 1].max() - xy[:, 1].min()
    pts = " ".join(f"{x + pad:.3f},{top - y + pad:.3f}" for x, y in xy)
    w, tall = max(mm, 20) + 2 * pad, h + 2 * pad + 8
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.2f}mm" height="{tall:.2f}mm" viewBox="0 0 {w:.2f} {tall:.2f}">'
        f'<polygon points="{pts}" fill="none" stroke="black" stroke-width="0.2"/>'
        f'<path d="M{pad} {tall - 5:.2f}h20" stroke="black" stroke-width="0.3"/>'
        f'<text x="{pad + 22}" y="{tall - 4:.2f}" font-size="3" font-family="sans-serif">20 mm: measure this line after you print</text></svg>\n'
    )


def picture(d: Design, path: Path) -> None:
    x, yu, yl = cst_surfaces(d.cst, 200)
    fig, ax = plt.subplots(figsize=(9, 2.6), dpi=140)
    ax.fill_between(x, yl, yu, color="#2f6f8f", alpha=0.25)
    ax.plot(x, yu, x, yl, color="#174a63", lw=1.6)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def describe(d: Design, g: Goal) -> str:
    c, geo = d.check, d.check["geometry"]
    head = "## It passes every limit you set" if d.passed else "## No section found that meets every limit"
    origin = f"This is the published section **{d.start}**, with no change." if not d.changed else f"The search started from the published section **{d.start}** and changed it."
    out = [head, origin if d.passed else f"This is the closest one. {origin}"]
    if not d.passed:
        out.append("**Missed limits:** " + ", ".join(k.replace(".", ": ").replace("_", " ") for k, v in c["violations"].items() if v > 0) + ". Loosen one of them and try again.")
    if geo.get("max_thickness"):
        out.append(f"Thickness {100 * geo['max_thickness']:.1f}% of the chord ({1000 * geo['max_thickness'] * g.chord_m:.1f} mm), camber {100 * geo['max_camber']:.1f}%, trailing edge {1000 * geo['te_thickness'] * g.chord_m:.2f} mm.")
        if geo["te_thickness"] < 0.001:
            out.append("The trailing edge is sharp. Set a minimum under *Shape limits* if you must build it.")
    out.append("| Point | Reynolds number | Angle | Lift | Drag | Lift / drag | Moment |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n" + "\n".join(
        f"| {p['name']} | {p['re']:,.0f} | {p['alpha']:.1f}° | {p['cl']:.3f} | {p['cd']:.5f} | {p['cl'] / p['cd']:.0f} | {p['cm']:.3f} |" for p in c["points"]))  # fmt: skip
    if d.passed:
        rate = "about half of the sections that Camber changed" if d.changed else "93% of the unchanged published sections"
        out.append(f"Next, check it in XFoil. In our test, {rate} also met every limit there.")
    return "\n\n".join(out)


def run(*form):
    g = form_to_goal(*form)
    d = design(g, max_calls=WEB_CALLS)
    tmp = Path(tempfile.mkdtemp(prefix="camber-"))
    picture(d, tmp / "section.png")
    (tmp / "camber-foil.dat").write_text(d.dat(), encoding="utf-8")
    (tmp / "camber-foil-real-size.svg").write_text(template_svg(d, g.chord_m), encoding="utf-8")
    (tmp / "goal.json").write_text(json.dumps(g.to_dict(), indent=2), encoding="utf-8")
    return describe(d, g), str(tmp / "section.png"), [str(tmp / f) for f in ("camber-foil.dat", "camber-foil-real-size.svg", "goal.json")]


def build() -> gr.Blocks:
    first = next(iter(EXAMPLES))
    v = goal_to_form(first)
    with gr.Blocks(title="Camber: foil sections from performance goals") as app:
        gr.Markdown(
            "# Camber\nSay how your wing, hydrofoil or rudder must perform. Camber finds a section, checks it in NeuralFoil, "
            "and gives you a `.dat` file for XFLR5, XFoil or CAD.\n\n"
            "**Before you build:** every check is a simulation, and no Camber section has been tested in air or water. Camber does not check "
            "strength, ventilation or the shape of the full 3D wing. Do not let people depend on a section that you have not tested."
        )
        example = gr.Dropdown(list(EXAMPLES), value=first, label="Start from an example")
        with gr.Row():
            medium = gr.Radio(["water", "air"], value=v[0], label="Moves through")
            chord = gr.Number(v[1], label="Chord, front to back (mm)")
        gr.Markdown("### How it must perform\nOne row for each speed. Clear a row to remove it.")
        rows = gr.Dataframe(v[2], headers=HEAD, datatype=["str", "number", "number", "str", "number"], type="array", row_count=(3, "dynamic"), col_count=(5, "fixed"), label='"Lift is" takes: exactly, or at least')
        with gr.Accordion("I know the weight, but not the lift coefficient", open=False), gr.Row():
            mass = gr.Number(None, label="Mass that this wing lifts (kg)")
            area = gr.Number(None, label="Wing area (m²)")
            fill = gr.Button("Fill the lift column")
        with gr.Accordion("Shape limits and cavitation", open=False):
            with gr.Row():
                t_min = gr.Number(v[3], label="Min thickness (% of chord)")
                t_max = gr.Number(v[4], label="Max thickness (% of chord, 0 for none)")
                te = gr.Number(v[5], label="Min trailing edge (% of chord)")
                cm = gr.Number(v[6], label="Lowest pitching moment (Cm)")
            with gr.Row():
                cav = gr.Checkbox(v[7], label="Prevent cavitation (water only)")
                depth = gr.Number(v[8], label="Depth (m)")
        go = gr.Button("Find a section", variant="primary")
        text = gr.Markdown()
        img = gr.Image(label="Section", type="filepath", show_label=False)
        files = gr.File(label="Files", file_count="multiple")
        gr.Markdown("Published sections come from the UIUC Airfoil Coordinates Database through AeroSandbox. Checks by NeuralFoil.")
        form = [medium, chord, rows, t_min, t_max, te, cm, cav, depth]
        example.change(goal_to_form, example, form)
        fill.click(fill_lift, [medium, rows, mass, area], rows)
        go.click(run, form, [text, img, files])
        app.load(run, form, [text, img, files])  # show an answer to the first example
    return app


if __name__ == "__main__":
    load_table()  # build or read it before the first visitor
    build().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7863")),
    )
