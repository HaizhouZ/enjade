"""Build contracts only: declarations, completeness and wheel contents; no simulation."""

import hashlib
import json
import re
from pathlib import Path
import sys
import tempfile
import tarfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vertex_lab.aot.install import ARTIFACT_ABI, install
from vertex_lab.aot.library import Library

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build/native"


class BuildContract(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((NATIVE / "artifacts/manifest.json").read_text())

    def test_old_abi_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for version in range(2, ARTIFACT_ABI):
                (root / "manifest.json").write_text(
                    json.dumps(self.manifest | {"abi_version": version})
                )
                with self.assertRaisesRegex(RuntimeError, "artifact ABI"):
                    Library(root)

    def test_generated_variant_bindings_cover_every_kernel(self):
        entries = self.manifest["kernels"]
        declared = {
            (operation, json.dumps(choice))
            for operation, definition in self.manifest["operations"].items()
            for choice in definition["variants"]
        }
        actual = {(entry["operation"], json.dumps(entry["choices"])) for entry in entries.values()}
        self.assertEqual(declared, actual)
        self.assertEqual(len(actual), len(entries))
        source = (NATIVE / "artifacts" / self.manifest["bindings"]["file"]).read_text()
        compile(source, "generated programs", "exec")
        indices = [int(value) for value in re.findall(r"library\.kernels\[(\d+)\]", source)]
        self.assertEqual(sorted(indices), list(range(len(entries))))

    def test_native_symbols_resolve_from_shared_modules(self):
        library = Library(NATIVE / "artifacts")
        entries = self.manifest["kernels"]
        self.assertEqual(len(library.modules), len({entry["file"] for entry in entries.values()}))
        self.assertEqual(len(library.kernels), len(entries))
        self.assertTrue(all(callable(kernel) for kernel in library.kernels))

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
                local = json.loads((NATIVE / kind / "manifest.json").read_text())
                # An sdist rebuild has different build timings/cache provenance.
                # Match its ABI and compiled inputs, then verify every bundled byte.
                for key in ("architecture", "abi_version", "operations"):
                    self.assertEqual(manifest.get(key), local.get(key))
                self.assertEqual(set(manifest["kernels"]), set(local["kernels"]))
                for name, entry in manifest["kernels"].items():
                    for key in ("operation", "choices", "arguments"):
                        self.assertEqual(
                            entry.get(key), local["kernels"][name].get(key)
                        )
                expected = {prefix + "manifest.json"}
                entries = list(manifest["kernels"].values()) + manifest.get(
                    "runtime_libraries", []
                )
                if kind == "artifacts":
                    entries.append(manifest["bindings"])
                for entry in entries:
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
            project_metadata = archive.read(
                metadata.removesuffix("WHEEL") + "METADATA"
            ).decode()
            self.assertIn("License-Expression: Apache-2.0", project_metadata)
            for path in [
                ROOT / "LICENSE",
                ROOT / "THIRD_PARTY.md",
                *sorted((ROOT / "licenses").glob("*.txt")),
            ]:
                matches = [
                    name
                    for name in archive.namelist()
                    if name.endswith("/" + path.name)
                ]
                self.assertEqual(len(matches), 1, path.name)
                self.assertEqual(archive.read(matches[0]), path.read_bytes())

    def test_runtime_libraries_are_required_before_installation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for kind in ("artifacts", "pcg_artifacts"):
                (root / kind).mkdir()
                manifest = json.loads((NATIVE / kind / "manifest.json").read_text())
                if kind == "pcg_artifacts":
                    manifest["kernels"].pop("runtime")
                (root / kind / "manifest.json").write_text(json.dumps(manifest))
            destination = root / "destination"
            with self.assertRaisesRegex(RuntimeError, "native runtime library"):
                install(root, destination)
            self.assertFalse(destination.exists())

    def test_install_removes_stale_files_but_keeps_runtime(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            (destination / "artifacts").mkdir()
            stale = destination / "artifacts/obsolete.so"
            stale.write_bytes(b"old variant")
            install(NATIVE, destination)
            self.assertFalse(stale.exists())
            for entry in self.manifest["runtime_libraries"]:
                self.assertEqual(
                    hashlib.sha256(
                        (destination / "artifacts" / entry["file"]).read_bytes()
                    ).hexdigest(),
                    entry["sha256"],
                )

    def test_sdist_contains_source_and_regression_fixtures(self):
        archives = list((ROOT / "dist").glob("*.tar.gz"))
        self.assertTrue(archives, "Build the source distribution first")
        with tarfile.open(
            max(archives, key=lambda path: path.stat().st_mtime)
        ) as archive:
            files = {
                str(Path(member.name).relative_to(Path(member.name).parts[0]))
                for member in archive.getmembers()
                if member.isfile()
            }
        required = {
            str(path.relative_to(ROOT))
            for directory in ("src/vertex_lab", "tests/robot/fixtures")
            for path in (ROOT / directory).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        }
        self.assertFalse(required - files, sorted(required - files))
        self.assertFalse(
            any(
                Path(name).parts[0] in {"build", "results", "data", ".venv"}
                for name in files
            )
        )


if __name__ == "__main__":
    unittest.main()
