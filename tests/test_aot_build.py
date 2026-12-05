import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from enjade.aot import library
from enjade.aot.install import ARTIFACT_ABI, install
from enjade.aot.library import Library

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "build/native"


class BuildContract(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((NATIVE / "artifacts/manifest.json").read_text())

    def test_old_abi_rejected_before_loading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for version in range(2, ARTIFACT_ABI):
                (root / "manifest.json").write_text(json.dumps(self.manifest | {"abi_version": version}))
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
            (root / "hybrid_dat").symlink_to(NATIVE / "hybrid_dat", target_is_directory=True)
            for kind in ("artifacts", "pcg_artifacts"):
                (root / kind).mkdir()
                manifest = json.loads((NATIVE / kind / "manifest.json").read_text())
                if kind == "artifacts":
                    manifest["kernels"].pop(next(iter(manifest["kernels"])))
                (root / kind / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(RuntimeError, "Incomplete"):
                install(root, root / "destination")

    def test_runtime_libraries_are_required_before_installation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "hybrid_dat").symlink_to(NATIVE / "hybrid_dat", target_is_directory=True)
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
                    hashlib.sha256((destination / "artifacts" / entry["file"]).read_bytes()).hexdigest(),
                    entry["sha256"],
                )


def test_runtime_selection():
    with TemporaryDirectory() as temporary:
        support = Path(temporary) / "pcg_artifacts"
        support.mkdir()
        binary = support / "runtime.so"
        content = b"native CUDA support"
        binary.write_bytes(content)
        entry = {"file": binary.name, "sha256": hashlib.sha256(content).hexdigest()}
        (support / "manifest.json").write_text(json.dumps({"kernels": {"runtime": entry}}))
        with (
            patch("enjade.aot.dispatch.artifact_directory", return_value=support) as directory,
            patch.object(library.ctypes, "CDLL", side_effect=lambda path, mode: path),
        ):
            library.load_runtime.cache_clear()
            assert library.load_runtime() == [str(binary.resolve())]
            directory.assert_called_once_with("pcg_artifacts")
            binary.write_bytes(b"corrupt CUDA support")
            library.load_runtime.cache_clear()
            try:
                library.load_runtime()
            except RuntimeError as error:
                assert "Invalid native artifact" in str(error)
            else:
                raise AssertionError("corrupt runtime was accepted")
        library.load_runtime.cache_clear()
