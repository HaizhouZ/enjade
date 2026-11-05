"""AOT source consistency detects changed inlined macros without writing artifacts."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class VerifyBuild(unittest.TestCase):
    def test_macro_and_unrelated_variant(self):
        original = json.loads((ROOT / "build/native/artifacts/manifest.json").read_text())
        variants = {}
        for name, entry in original["kernels"].items():
            if (
                entry["operation"] == "contact.contact_area.finish_program"
                or (entry["operation"] == "model.body.body_chunks_program" and entry["choices"] == [False, 6])
                or (entry["operation"] == "solver.dual_state_local_pcg.outer_finish_program" and entry["choices"] == [128, False, False])
            ):
                variants[name] = entry
        self.assertEqual(len(variants), 4)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "src"
            shutil.copytree(ROOT / "src/vertex_lab", source / "vertex_lab", ignore=shutil.ignore_patterns("__pycache__"))
            # Match the actual build's include path: it is part of the fingerprint.
            backend = source / "vertex_lab/aot/backend.py"
            code = backend.read_text()
            old = 'str(Path(__file__).with_name("atomics.cuh"))'
            self.assertIn(old, code)
            backend.write_text(code.replace(old, repr(str(ROOT / "src/vertex_lab/aot/atomics.cuh"))))
            output = root / "artifacts"
            output.mkdir()
            manifest = output / "manifest.json"
            manifest.write_text(json.dumps(original | {"kernels": variants}))
            before = hashlib.sha256(manifest.read_bytes()).hexdigest()
            command = [
                sys.executable, "-m", "vertex_lab.aot.build", "--verify", "--output", str(output),
                "--architecture", "sm_89", "--jobs", "4", "--only", *variants,
            ]
            environment = os.environ | {"PYTHONPATH": str(source)}
            baseline = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True, text=True)
            self.assertEqual(baseline.returncode, 0, baseline.stdout + baseline.stderr)
            # Running from a different working directory must not change the result.
            shifted = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True)
            self.assertEqual(shifted.returncode, 0, shifted.stdout + shifted.stderr)
            contact = source / "vertex_lab/contact/contact_area.py"
            code = contact.read_text()
            self.assertIn("EPISODE_DECAY = 0.9", code)
            contact.write_text(code.replace("EPISODE_DECAY = 0.9", "EPISODE_DECAY = 0.91"))
            changed = subprocess.run(command, cwd=root, env=environment, capture_output=True, text=True)
            self.assertNotEqual(changed.returncode, 0, changed.stdout + changed.stderr)
            stale = {line.removeprefix("stale ") for line in changed.stdout.splitlines() if line.startswith("stale ")}
            expected = {name for name, entry in variants.items() if entry["operation"] != "model.body.body_chunks_program"}
            self.assertEqual(stale, expected, changed.stdout + changed.stderr)
            self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(), before)


if __name__ == "__main__":
    unittest.main()
