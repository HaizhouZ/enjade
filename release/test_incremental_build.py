"""CMake detects changed inlined helpers and reuses an unchanged native build."""

import os
from pathlib import Path
import subprocess
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/cmake"


def dry_run():
    result = subprocess.run(
        ["cmake", "--build", str(BUILD), "--", "-n"],
        cwd=ROOT, capture_output=True, text=True,
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


class VerifyBuild(unittest.TestCase):
    def test_inlined_helper_dependency_and_incremental_reuse(self):
        self.assertIn("no work to do", dry_run(), "Complete the native build first")
        source = ROOT / "src/enjade/core/geometry/distance/common.py"
        before = source.stat()
        # Only change freshness; never alter the user's source contents.
        try:
            os.utime(source, ns=(before.st_atime_ns, max(time.time_ns(), before.st_mtime_ns) + 1_000_000_000))
            changed = dry_run()
            for module in ("solver.hybrid_dat.scan.kernel", "solver.hybrid_dat.coverage.kernel", "solver.hybrid_dat.traversal.kernel", "interactions.contact.evaluation_ops.kernel"):
                self.assertIn("CuTe native AOT: " + module, changed)
            self.assertNotIn("CuTe native AOT: backend.storage.kernel", changed)
        finally:
            os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertIn("no work to do", dry_run())
