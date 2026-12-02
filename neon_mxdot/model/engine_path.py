"""Load the MXFP4 packers and float64 `gemv_q_ref` for neon_mxdot tests.

By default, uses the self-contained `mxfp4_ref.py` bundled in this repository so
NeonSilicon runs completely standalone. If `NEONML_TESTS` is explicitly set to a
NeonML `shaders/ML/tests` directory containing `llm_formats.py`, loads that
external reference instead for cross-repo parity checks.
"""
from __future__ import annotations

import importlib
import os
import sys
from types import ModuleType


def load_mxfp4_ref() -> ModuleType:
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    override = os.environ.get("NEONML_TESTS", "").strip()
    if override:
        if not os.path.isfile(os.path.join(override, "llm_formats.py")):
            raise ImportError(
                f"NEONML_TESTS={override!r} does not contain llm_formats.py"
            )
        if override not in sys.path:
            sys.path.insert(0, override)
        return importlib.import_module("llm_formats")
    return importlib.import_module("mxfp4_ref")
