import json
import sys
from pathlib import Path

import numpy as np
import pytest

from camber import PRESETS, design, search, solve
from camber.geometry import parse_selig_dat
from camber.table import load_table

sys.path.insert(0, str(Path(__file__).parents[1] / "demo/web"))
import camber_web as web


@pytest.mark.parametrize("label", web.EXAMPLES)
def test_every_example_passes_and_gives_files(label):
    r = json.loads(web.run_json(json.dumps(web.examples()[label])))
    assert r["passed"] and not r["missed"]
    assert len(parse_selig_dat(r["files"]["camber-foil.dat"])[1]) > 100
    assert 'mm"' in r["files"]["camber-foil-real-size.svg"]
    assert json.loads(r["files"]["goal.json"])["medium"] in ("air", "water")


def test_impossible_goal_says_so():
    f = web.examples()["Wing foil"]
    f["points"][1]["cd"] = 0.0005
    r = web.run(f)
    assert not r["passed"] and r["missed"] and r["calls"] <= web.WEB_CALLS


@pytest.mark.parametrize("change", [
    {"chord": ""}, {"chord": -5}, {"chord": "wide"}, {"chord": 1e9}, {"chord": "nan"}, {"points": []}, {"t_min": 90}, {"t_min": 15, "t_max": 10}, {"te_min": 20}, {"te_min": -1}, {"depth": ""}, {"depth": -1},
    {"points": [{"name": "a", "speed": "", "cl": 0.5, "kind": "exact", "cd": 0.01}]}, {"points": [{"name": "a", "speed": 5, "cl": "", "kind": "exact", "cd": 0.01}]}, {"points": [{"name": "a", "speed": 5, "cl": 0.5, "kind": "exact", "cd": 0}]},
])  # fmt: skip
def test_bad_input_gives_a_message(change):
    r = web.run(web.examples()["Wing foil"] | {"cavitation": True} | change)
    assert set(r) == {"error"}
    assert "_" not in r["error"]  # no internal field names


def test_blank_limits_mean_no_limit():
    f = web.examples()["RC glider"] | {"t_min": "", "t_max": None, "te_min": "", "cm_min": "", "cavitation": False}
    f["points"][0]["cd"] = ""
    g = web.form_to_goal(f)
    assert g.thickness.min is g.thickness.max is g.cm_min is g.cavitation is g.points[0].cd_max is None


def test_the_packed_table_is_exact(tmp_path):
    t = load_table()
    web.pack_table(t, tmp_path / "t")
    u = web.unpack_table(tmp_path / "t")
    assert u.names.tolist() == t.names.tolist()
    for k in ("cst", "max_t", "t_at_x"):
        assert np.array_equal(getattr(u, k), getattr(t, k))
    assert np.array_equal(u.polars.view(np.uint16), t.polars.view(np.uint16))


def test_progress_does_not_change_the_answer(monkeypatch):
    g = PRESETS["rc_glider"]
    before = design(g, max_calls=60)
    monkeypatch.setattr(solve, "judge_cst_for_goal", solve.judge_cst_for_goal)  # restore them after the test
    monkeypatch.setattr(search, "judge_cst_for_goal", search.judge_cst_for_goal)
    web.on_check(lambda n: None)
    assert np.array_equal(design(g, max_calls=60).cst, before.cst)
