"""Bootstrap `src/` onto sys.path so `python -m unittest discover -s tests` works zero-config."""

import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
