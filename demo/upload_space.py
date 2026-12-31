"""Build the Space folder, and upload it to a PRIVATE Hugging Face Space.

    python demo/upload_space.py --build-only
    HF_TOKEN=... python demo/upload_space.py --space owner/camber

It refuses to upload to a public Space. Making a Space public is a click in its settings, for the owner only.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "build" / "space"


def build() -> Path:
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(ROOT / "src" / "camber", OUT / "camber", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(ROOT / "demo" / "app.py", OUT)
    for f in ("LICENSE", "NOTICE", "demo/space/README.md", "demo/space/requirements.txt"):
        shutil.copy(ROOT / f, OUT)
    return OUT


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", help="owner/name")
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args()
    folder = build()
    print(f"built {folder}")
    if a.build_only:
        return
    token = os.environ.get("HF_TOKEN")
    if not (a.space and token):
        raise SystemExit("Give --space and set HF_TOKEN. Nothing was uploaded.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    if not api.repo_info(a.space, repo_type="space").private:
        raise SystemExit(f"{a.space} is public. Nothing was uploaded.")
    api.upload_folder(folder_path=str(folder), repo_id=a.space, repo_type="space", commit_message="Camber 1.0", delete_patterns=["src/*", "models/*", "camber/*"])
    print(f"uploaded to https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()
