"""Build contracts only: declarations, completeness and wheel contents; no simulation."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.aot.dispatch import dispatch_key
from vertex_lab.aot.install import install
from vertex_lab.aot.library import Library

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build/native"


class BuildContract(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((NATIVE / "artifacts/manifest.json").read_text())

    def test_generated_signatures_select_every_variant(self):
        # Exercise actual selection without loading CUDA or invoking a compiler.
        library = Library.__new__(Library)
        library.manifest = self.manifest
        library.functions = dict(self.manifest["kernels"])
        library.dispatch = {
            dispatch_key(e["operation"], e["choices"]): name
            for name, e in library.functions.items()
        }
        for entry in library.functions.values():
            operation, choices = entry["operation"], entry["choices"]
            parameters = self.manifest["operations"][operation]["parameters"]
            self.assertIs(library.select(operation, *choices), entry)
            self.assertIs(
                library.select(operation, **dict(zip(parameters, choices))), entry
            )
        with self.assertRaises(TypeError):
            library.select("assembly.plane_store.plane_table_program", nonexistent=1)

    def test_partial_inventory_cannot_be_packaged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for kind in ("artifacts", "pcg_artifacts"):
                (root / kind).mkdir()
                manifest = json.loads((NATIVE / kind / "manifest.json").read_text())
                if kind == "artifacts":
                    manifest["kernels"].pop(next(iter(manifest["kernels"])))
                (root / kind / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                install(root, root / "destination")

    def test_wheel_contains_exact_manifest_files(self):
        wheels = list((ROOT / "dist").glob("*.whl"))
        self.assertTrue(wheels, "Build the wheel first")
        wheel = max(wheels, key=lambda path: path.stat().st_mtime)
        with zipfile.ZipFile(wheel) as archive:
            for kind in ("artifacts", "pcg_artifacts"):
                prefix = "vertex_lab/aot/" + kind + "/"
                manifest = json.loads(archive.read(prefix + "manifest.json"))
                self.assertEqual(
                    manifest, json.loads((NATIVE / kind / "manifest.json").read_text())
                )
                expected = {prefix + "manifest.json"}
                for entry in list(manifest["kernels"].values()) + manifest.get(
                    "runtime_libraries", []
                ):
                    name = prefix + entry["file"]
                    expected.add(name)
                    self.assertEqual(
                        hashlib.sha256(archive.read(name)).hexdigest(), entry["sha256"]
                    )
                self.assertEqual(
                    {name for name in archive.namelist() if name.startswith(prefix)},
                    expected,
                )
            self.assertFalse(
                any(
                    name.endswith(("kernel_api.py", "inventory.py"))
                    for name in archive.namelist()
                )
            )
            metadata = next(
                name for name in archive.namelist() if name.endswith(".dist-info/WHEEL")
            )
            self.assertIn("Root-Is-Purelib: false", archive.read(metadata).decode())


if __name__ == "__main__":
    unittest.main()
