"""Build contracts only: declarations, completeness and wheel contents; no simulation."""

import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tomllib
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build/native"


class BuildContract(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((NATIVE / "artifacts/manifest.json").read_text())

    def test_wheel_contains_exact_manifest_files(self):
        wheels = list((ROOT / "dist").glob("*.whl"))
        self.assertTrue(wheels, "Build the wheel first")
        wheel = max(wheels, key=lambda path: path.stat().st_mtime)
        with zipfile.ZipFile(wheel) as archive:
            for kind in ("artifacts", "pcg_artifacts"):
                prefix = "enjade/aot/" + kind + "/"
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
                entries = list(manifest["kernels"].values())
                if kind == "artifacts":
                    entries.append(manifest["bindings"])
                    expected.add(prefix + "hybrid_dat_manifest.json")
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
                    Path(name).suffix in {".cu", ".cuh", ".cc", ".h"}
                    or Path(name).name in {"kernel_api.py", "inventory.py"}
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
            license_id = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["license"]
            self.assertIn(f"SPDX-License-Identifier: {license_id}", (ROOT / "LICENSE").read_text().splitlines())
            self.assertIn(f"License-Expression: {license_id}", project_metadata.splitlines())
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
            for directory in ("src/enjade", "tests/typing", "experiments/robot/fixtures")
            for path in (ROOT / directory).rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        }
        required.update({"tests/contact_matrix.py", "tests/architecture/test_architecture.py"})
        self.assertFalse(required - files, sorted(required - files))
        self.assertFalse(
            any(
                Path(name).parts[0] in {"build", "results", "data", ".venv"}
                for name in files
            )
        )
