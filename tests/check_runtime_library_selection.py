"""Runtime selection must not depend on an unrelated TileLang installation."""

import hashlib
import json
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vertex_lab.aot import library


def test_runtime_selection():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        artifacts = root / "artifacts"
        installed = root / "installed" / "tilelang" / "lib"
        artifacts.mkdir()
        installed.mkdir(parents=True)
        filename = "runtime.so"
        content = b"matching runtime"
        entry = {"file": filename, "sha256": hashlib.sha256(content).hexdigest()}
        (artifacts / "manifest.json").write_text(json.dumps({"runtime_libraries": [entry]}))

        class Distribution:
            def locate_file(self, _):
                return installed

        def lookup(name, allow_missing):
            return None if name == "runtime.TVMTensorAllocWithScope" else object()

        with patch.object(library.tvm_ffi, "get_global_func", side_effect=lookup), patch.object(
            library.ctypes, "CDLL", side_effect=lambda path, mode: path
        ), patch.object(library, "distribution") as distribution:
            distribution.side_effect = PackageNotFoundError("tilelang")
            (artifacts / filename).write_bytes(content)
            library.load_runtime.cache_clear()
            assert library.load_runtime(artifacts) == [str((artifacts / filename).resolve())]
            distribution.side_effect = None
            distribution.return_value = Distribution()
            for installed_content in (content, b"incompatible runtime"):
                (installed / filename).write_bytes(installed_content)
                library.load_runtime.cache_clear()
                assert library.load_runtime(artifacts) == [str((artifacts / filename).resolve())]
            (artifacts / filename).unlink()
            (installed / filename).write_bytes(content)
            library.load_runtime.cache_clear()
            assert library.load_runtime(artifacts) == [str((installed / filename).resolve())]
            (installed / filename).write_bytes(b"incompatible runtime")
            library.load_runtime.cache_clear()
            try:
                library.load_runtime(artifacts)
            except RuntimeError as error:
                assert "does not match" in str(error)
            else:
                raise AssertionError("incompatible build-tree runtime was accepted")
            (artifacts / filename).write_bytes(b"corrupt bundled runtime")
            (installed / filename).write_bytes(content)
            library.load_runtime.cache_clear()
            try:
                library.load_runtime(artifacts)
            except RuntimeError as error:
                assert "Invalid native artifact" in str(error)
            else:
                raise AssertionError("corrupt bundled runtime was accepted")
        library.load_runtime.cache_clear()


if __name__ == "__main__":
    test_runtime_selection()
    print("PASS: bundled and build-tree runtime selection")
