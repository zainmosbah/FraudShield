# -*- coding: utf-8 -*-
"""Backward-compatible entry point.

The original teaching script (``fraud_detection_project.py``) has been replaced
by the complete, modular implementation in ``src/``.  This thin wrapper keeps
the filename referenced by the project guide working:

    python fraud_detection_project.py
    python fraud_detection_project.py --quick
    python run_pipeline.py            # identical behaviour

The full pipeline, trained artifacts and interactive application are documented
in ``README.md``.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_pipeline import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
