"""Convenience wrapper: run the CLI from a source checkout.

Equivalent to ``python -m nfriskmodelling.cli`` or the installed
``nfrisk-train`` console script.
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if SRC.exists() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from nfriskmodelling.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
