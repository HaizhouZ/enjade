"""Production BSR assembly and RF/PCG burst, compiled offline."""

from pathlib import Path


def artifact_directory():
    """Installed offline artifacts. Importing this module never invokes a compiler."""
    return Path(__file__).resolve().parent / "artifacts"
