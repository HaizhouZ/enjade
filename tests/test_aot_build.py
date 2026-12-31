import hashlib
import json
import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from enjade.backend.aot import library
from enjade.backend.aot.bindings import Export, Manifest
from enjade.backend.aot.dispatch import artifact_directory
from enjade.backend.aot.install import ARTIFACT_ABI, install
from enjade.backend.aot.library import Library

NATIVE = artifact_directory().parent


class BuildContract(unittest.TestCase):
    def setUp(self):
        self.manifest: Manifest = json.loads(
            (NATIVE / "artifacts/manifest.json").read_text()
        )

    def test_old_abi_rejected_before_loading(self):
        with TemporaryDirectory() as temporary:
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
        actual = {
            (entry["operation"], json.dumps(entry["choices"]))
            for entry in entries.values()
        }
        self.assertEqual(declared, actual)
        self.assertEqual(len(actual), len(entries))
        assert "bindings" in self.manifest
        source = (NATIVE / "artifacts" / self.manifest["bindings"]["file"]).read_text()
        compile(source, "generated programs", "exec")
        indices = [
            int(value) for value in re.findall(r"library\.kernels\[(\d+)\]", source)
        ]
        self.assertEqual(sorted(indices), list(range(len(entries))))

    def test_mismatched_native_exports(self):
        from enjade.backend.aot.install import validate_inventory

        entries = self.manifest["kernels"]
        a, b = [
            k
            for k, v in entries.items()
            if v["operation"] == "domains.mpm.mpm_slide.kernel.patches"
        ][1:3]
        swap = {a: b, b: a}
        swapped: dict[str, Export] = {}
        for key, value in entries.items():
            moved = value.copy()
            moved["entry"] = swap.get(key, key)
            swapped[swap.get(key, key)] = moved
        altered = self.manifest.copy()
        altered["kernels"] = swapped
        with self.assertRaises(RuntimeError):
            validate_inventory(altered)
        changed_entry = entries[a].copy()
        changed_entry["entry"] = b
        for changed in (
            {**entries, a: changed_entry},
            dict(reversed(entries.items())),
        ):
            altered = self.manifest.copy()
            altered["kernels"] = changed
            with self.assertRaises(RuntimeError):
                validate_inventory(altered)

    def test_native_symbols_resolve_from_shared_modules(self):
        library = Library(NATIVE / "artifacts")
        entries = self.manifest["kernels"]
        assert all("file" in entry for entry in entries.values())
        files = {entry.get("file") for entry in entries.values()}
        self.assertEqual(len(library.modules), len(files))
        self.assertEqual(len(library.kernels), len(entries))
        self.assertTrue(all(callable(kernel) for kernel in library.kernels))

    def _check_missing_kernel(self, group: str, name: str, error: str) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for kind in ("artifacts", "pcg_artifacts"):
                (root / kind).mkdir()
                manifest = json.loads((NATIVE / kind / "manifest.json").read_text())
                if kind == group:
                    manifest["kernels"].pop(name)
                (root / kind / "manifest.json").write_text(json.dumps(manifest))
            destination = root / "destination"
            with self.assertRaisesRegex(RuntimeError, error):
                install(root, destination)
            self.assertFalse(destination.exists())

    def test_partial_inventory_cannot_be_packaged(self):
        self._check_missing_kernel(
            "artifacts", next(iter(self.manifest["kernels"])), "Incomplete"
        )

    def test_runtime_libraries_are_required_before_installation(self):
        self._check_missing_kernel("pcg_artifacts", "runtime", "native runtime library")

    def test_install_removes_stale_files_but_keeps_runtime(self):
        with TemporaryDirectory() as temporary:
            destination = Path(temporary)
            (destination / "artifacts").mkdir()
            stale = destination / "artifacts/obsolete.so"
            stale.write_bytes(b"old variant")
            install(NATIVE, destination)
            self.assertFalse(stale.exists())
            # Corrupt a packaged library even when operators move between modules.
            entry = next(reversed(self.manifest["kernels"].values()))
            assert "file" in entry
            kernel = destination / "artifacts" / entry["file"]
            self.assertTrue(kernel.is_file())
            kernel.write_bytes(b"corrupt")
            with patch.object(library, "load_module") as load:
                with self.assertRaisesRegex(RuntimeError, "Invalid native artifact"):
                    Library(kernel.parent)
                load.assert_not_called()
            support = NATIVE / "pcg_artifacts"
            for entry in json.loads((support / "manifest.json").read_text())[
                "kernels"
            ].values():
                self.assertEqual(
                    hashlib.sha256(
                        (destination / "pcg_artifacts" / entry["file"]).read_bytes()
                    ).hexdigest(),
                    entry["sha256"],
                )


def test_runtime_selection() -> None:
    with TemporaryDirectory() as temporary:
        support = Path(temporary) / "pcg_artifacts"
        support.mkdir()
        binary = support / "runtime.so"
        content = b"native CUDA support"
        binary.write_bytes(content)
        entry = {"file": binary.name, "sha256": hashlib.sha256(content).hexdigest()}
        (support / "manifest.json").write_text(
            json.dumps({"kernels": {"runtime": entry}})
        )

        def identity(path: str, mode: int) -> str:
            return path

        with (
            patch(
                "enjade.backend.aot.dispatch.artifact_directory", return_value=support
            ) as directory,
            patch.object(library.ctypes, "CDLL", side_effect=identity),
        ):
            library.load_runtime.cache_clear()
            assert library.load_runtime() == str(binary.resolve())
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
