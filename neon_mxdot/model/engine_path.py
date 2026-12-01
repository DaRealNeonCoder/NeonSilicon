"""Locate the NeonML engine's test helpers (`llm_formats.py`: packers and the float64 `gemv_q_ref`).

neon_mxdot used to live inside the neonML repo (hw/neon_mxdot) and found them by relative path.
It now lives in NeonSilicon, so the neonML checkout is found by, in order:

1. the NEONML_TESTS environment variable (the folder that contains llm_formats.py),
2. the default checkout, as seen from WSL and as seen from Windows.
"""
from __future__ import annotations

import os
import sys

_REL = os.path.join("shaders", "ML", "tests")
_SIBLING = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "NeonML", _REL)
)
_CANDIDATES = [
    os.environ.get("NEONML_TESTS", ""),
    _SIBLING,
    "/mnt/c/Users/ZyBros/Documents/GitHub/NeonML/shaders/ML/tests",
    os.path.join("C:\\", "Users", "ZyBros", "Documents", "GitHub", "NeonML", _REL),
]


def engine_tests_dir() -> str:
    for c in _CANDIDATES:
        if c and os.path.isfile(os.path.join(c, "llm_formats.py")):
            return c
    raise ImportError(
        "llm_formats.py not found. Set NEONML_TESTS to the neonML 'shaders/ML/tests' folder "
        "(tried: %s)" % ", ".join(c for c in _CANDIDATES if c))


def add_engine_tests_to_path() -> None:
    d = engine_tests_dir()
    if d not in sys.path:
        sys.path.insert(0, d)
