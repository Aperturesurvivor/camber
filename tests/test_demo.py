import sys
from pathlib import Path

import pytest

gr = pytest.importorskip("gradio")
pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).parents[1] / "demo"))
import app

from camber.geometry import parse_selig_dat


@pytest.mark.parametrize("label", app.EXAMPLES)
def test_every_example_gives_files(label):
    text, img, files = app.run(*app.goal_to_form(label))
    assert "passes every limit" in text and Path(img).stat().st_size > 1000
    assert len(parse_selig_dat(Path(files[0]).read_text())[1]) > 100
    assert 'mm"' in Path(files[1]).read_text()


def test_impossible_goal_says_so():
    f = app.goal_to_form("Wing foil")
    f[2][1][4] = 0.0005
    assert "No section found" in app.run(*f)[0]


def test_bad_input_gives_a_message():
    for row, chord in (([["a", "fast", 0.5, "exactly", 0.01]], 100), ([["a", 5, 0.5, "maybe", 0.01]], 100), ([[None, None, None, None, None]], 100), ([["a", 5, 0.5, "exactly", 0.01]], -5)):
        f = app.goal_to_form("Wing foil")
        f[1], f[2] = chord, row
        with pytest.raises(gr.Error):
            app.run(*f)


def test_lift_from_weight():
    rows = app.fill_lift("water", [["a", 5.0, 0, "exactly", None]], 90, 0.12)
    assert rows[0][2] == pytest.approx(90 * 9.80665 / (0.5 * 1000 * 25 * 0.12), abs=1e-3)


def test_page_builds():
    assert app.build()
