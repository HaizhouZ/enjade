"""Compatibility entry point for the shared accepted-trajectory renderer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from render_scene import main  # noqa: E402

if __name__ == "__main__":
    main()
