"""Local paths for the code release (added for the release; not part of the original experiment code).

The original scripts had the authors' local folders written in as defaults. In this release every such default
is read from here instead. An environment variable overrides the key in configs/paths.json, which overrides the
default:

    key in configs/paths.json   environment variable    default
    -------------------------   --------------------    ------------------------------------------------
    data_root                   STDR_DATA_ROOT          <release root>/data
    idrid_grading_source        STDR_IDRID_SOURCE       <data_root>/IDRiD_source/B. Disease Grading
    deepdrid_source             STDR_DEEPDRID_SOURCE    <data_root>/DeepDRiD

Copy configs/paths.example.json to configs/paths.json and edit it, or set the variables. Command-line options
such as --data-root override all three. See README.md ("Data") for the folder layout expected under data_root.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "paths.json"


def _config() -> dict:
    if CONFIG.is_file():
        return json.loads(CONFIG.read_text(encoding="utf-8"))
    return {}


def _path(key: str, env: str, default: Path) -> Path:
    value = os.environ.get(env) or _config().get(key)
    return Path(value).expanduser() if value else default


DATA_ROOT = _path("data_root", "STDR_DATA_ROOT", ROOT / "data")
IDRID_GRADING_SOURCE = _path("idrid_grading_source", "STDR_IDRID_SOURCE",
                             DATA_ROOT / "IDRiD_source" / "B. Disease Grading")
DEEPDRID_SOURCE = _path("deepdrid_source", "STDR_DEEPDRID_SOURCE", DATA_ROOT / "DeepDRiD")
IDRID_OFFICIAL = DATA_ROOT / "IDRiD_official"          # written by scripts/build_idrid_official_labels.py
DEEPDRID_EVAL = DATA_ROOT / "DeepDRiD_eval"            # written by scripts/build_deepdrid_labels.py
DEEPDRID_MANIFEST = DEEPDRID_EVAL / "deepdrid_manifest.json"


if __name__ == "__main__":
    for name in ("DATA_ROOT", "IDRID_GRADING_SOURCE", "DEEPDRID_SOURCE", "IDRID_OFFICIAL", "DEEPDRID_MANIFEST"):
        print(f"{name:22s} {globals()[name]}")
