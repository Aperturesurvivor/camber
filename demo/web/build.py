"""Pack everything that the browser demo needs.

    python demo/web/build.py OUT_DIR

OUT_DIR gets a zip, a worker.js that names it, and examples.json. A page needs only those three and its own form.
The zip holds the camber package, NeuralFoil's code with its "large" network, three small stand-in modules, and the
lookup table (shape numbers and polars that Camber computed from the published sections, no coordinate files).
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import zipfile
from importlib.metadata import distribution
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import neuralfoil  # noqa: E402

import camber  # noqa: E402
from camber.table import load_table  # noqa: E402
from camber_web import examples, pack_table  # noqa: E402


def files() -> dict[str, bytes]:
    nf = Path(neuralfoil.__file__).parent
    out = {f"camber/{p.name}": p.read_bytes() for p in sorted((ROOT / "src/camber").glob("*.py"))}
    out |= {f"neuralfoil/{n}": (nf / n).read_bytes() for n in ("__init__.py", "main.py", "_basic_data_type.py")}
    out |= {f"neuralfoil/nn_weights_and_biases/{n}": (nf / "nn_weights_and_biases" / n).read_bytes() for n in ("nn-large.npz", "scaled_input_distribution.npz")}
    out |= {str(p.relative_to(HERE / "stubs")): p.read_bytes() for p in sorted((HERE / "stubs").rglob("*.py"))}
    out["camber_web.py"] = (HERE / "camber_web.py").read_bytes()
    lic = next(f for f in distribution("neuralfoil").files if f.name == "LICENSE.txt")
    out |= {"LICENSE": (ROOT / "LICENSE").read_bytes(), "NOTICE": (ROOT / "NOTICE").read_bytes(), "neuralfoil/LICENSE.txt": lic.locate().read_bytes()}
    with tempfile.TemporaryDirectory() as tmp:
        pack_table(load_table(), Path(tmp) / "t")
        out["table.zip"] = (Path(tmp) / "t").read_bytes()
    return out


def build(out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in files().items():  # ZipInfo has a fixed date, so equal input gives an equal file
            z.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED, 9)
    data = buf.getvalue()
    # New content gets a new name, so a browser can keep the file.
    target = out / f"camber-{camber.__version__}-{hashlib.sha256(data).hexdigest()[:8]}.zip"
    target.write_bytes(data)
    (out / "worker.js").write_text((HERE / "worker.js").read_text(encoding="utf-8").replace("BUNDLE_NAME", target.name), encoding="utf-8")
    (out / "examples.json").write_text(json.dumps(examples(), indent=1) + "\n", encoding="utf-8")
    return target


if __name__ == "__main__":
    made = build(Path(sys.argv[1]))
    print(f"{made}: {made.stat().st_size / 1e6:.1f} MB")
