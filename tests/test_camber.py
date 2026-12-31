import json

import numpy as np
import pytest

from camber import PRESETS, Goal, OperatingPoint, design
from camber import cli, solve
from camber.geometry import cst_surfaces, parse_selig_dat
from camber.judge import judge_cst_for_goal, screen_cst_batch_for_goal
from camber.table import load_table, lookup

HARD = Goal(medium="air", chord_m=0.2, points=(OperatingPoint(name="a", re=5e5, cl=0.5, cd_max=0.0005),))  # below any real drag


@pytest.mark.parametrize("name", PRESETS)
def test_examples_pass_and_recheck(name):
    d = design(PRESETS[name])
    assert d.passed and judge_cst_for_goal(d.cst, PRESETS[name])["pass"]


def test_same_seed_gives_same_section():
    a, b = design(PRESETS["wing_foil"], seed=3), design(PRESETS["wing_foil"], seed=3)
    assert np.array_equal(a.cst, b.cst) and a.calls == b.calls


def test_unchanged_flag_is_true_to_the_catalog():
    t = load_table()
    for g in PRESETS.values():
        d = design(g)
        same = np.array_equal(d.cst, t.cst[int(np.flatnonzero(t.names == d.start)[0])])
        assert same == (not d.changed)


@pytest.mark.parametrize("cap", (1, 5, 7, 200, 400))
def test_call_cap_holds_and_counts_are_true(monkeypatch, cap):
    n = 0

    def counted(*a, **k):
        nonlocal n
        n += 1
        return judge_cst_for_goal(*a, **k)

    monkeypatch.setattr(solve, "judge_cst_for_goal", counted)
    monkeypatch.setattr("camber.search.judge_cst_for_goal", counted)
    d = design(HARD, max_calls=cap)
    assert not d.passed and d.calls == n <= cap


def test_hidden_sections_are_not_used():
    t, g = load_table(), PRESETS["small_uav"]
    first = lookup(t, g)
    mask = np.ones(len(t.cst), bool)
    mask[first] = False
    assert not set(first) & set(lookup(t, g, allowed=mask))


def test_table_agrees_with_a_live_screen():
    t = load_table()
    for g in PRESETS.values():
        live = screen_cst_batch_for_goal(t.cst, g, top_k=40)[0]
        assert len(set(lookup(t, g)) & set(live)) >= 3


def test_dat_file_holds_the_checked_shape():
    d = design(PRESETS["rc_glider"])
    _, xy = parse_selig_dat(d.dat())
    x, yu, yl = cst_surfaces(d.cst)
    assert np.abs(np.r_[yu[::-1], yl[1:]] - xy[:, 1]).max() < 1e-5


def test_cli(tmp_path, capsys):
    f = tmp_path / "g.json"
    f.write_text(json.dumps(PRESETS["efoil"].to_dict()))
    assert cli.main([str(f), "--out", str(tmp_path / "a.dat")]) == 0
    assert (tmp_path / "a.dat").stat().st_size > 1000 and "PASS" in capsys.readouterr().out
    assert cli.main([str(tmp_path / "missing.json")]) == 2
    f.write_text("{}")
    assert cli.main([str(f)]) == 2


def _goal(**change):
    d = PRESETS["efoil"].to_dict()
    point = change.pop("point", {})
    d["points"][0].update(point)
    d.update(change)
    return d


@pytest.mark.parametrize("bad", [
    {"thickness_min": 0.25},  # unknown names were once ignored, and the answer was a wrong PASS
    {"thickness": {"minimum": 0.1}},
    {"point": {"cdmax": 0.01}},
    {"chord_m": None, "points": [{"name": "a", "re": 5e6, "cl": 0.8}]},  # cavitation cannot be checked
    {"medium": "air"},  # cavitation asked for in air
    {"thickness": {"min": float("nan")}},
    {"te_thickness_min": float("nan")},
    {"point": {"cl": float("nan")}},
    {"point": {"cd_max": float("inf")}},
    {"ncrit": -5},
    {"point": {"speed_mps": 0.01}},  # Reynolds number too low
    {"point": {"speed_mps": 5000}},
    {"point": {"re": 1e6}},  # does not agree with the speed
    {"point": {"cl": "0.5"}},
    {"point": {"name": 3}},
    {"point": {"cl_min": 0.9, "cl_max": 0.5}},
    {"thickness": 0.12},
    {"thickness": {"min": 12}},
    {"te_thickness_min": 0.06},
    {"cavitation": True},
    {"nu_m2_s": 0},
    {"points": []},
    {"points": 5},
    {"points": [5]},
])  # fmt: skip
def test_bad_goals_are_refused_with_a_message(bad, tmp_path, capsys):
    with pytest.raises(ValueError):
        Goal.from_dict(_goal(**bad))
    f = tmp_path / "g.json"
    f.write_text(json.dumps(_goal(**bad)))
    assert cli.main([str(f)]) == 2 and "cannot read the goal" in capsys.readouterr().err


def test_goal_survives_a_round_trip():
    for g in PRESETS.values():
        assert Goal.from_json(g.to_json()) == g


def test_missing_out_folder_is_found_before_the_search(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "design", lambda g: pytest.fail("searched first"))
    assert cli.main(["efoil", "--out", str(tmp_path / "no" / "a.dat")]) == 2


def test_every_benchmark_goal_is_accepted():
    from pathlib import Path

    for x in json.loads((Path(__file__).parents[1] / "benchmark/goals-v4.json").read_text())["goals"]:
        assert Goal.from_dict(x["goal"]).to_dict() == json.loads(json.dumps(x["goal"])) | {"points": x["goal"]["points"]}
