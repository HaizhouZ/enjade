"""The CUDA support library is selected from its verified artifact manifest."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from vertex_lab.aot import library


def test_runtime_selection():
    with TemporaryDirectory() as temporary:
        support = Path(temporary) / "pcg_artifacts"
        support.mkdir()
        binary = support / "runtime.so"
        content = b"native CUDA support"
        binary.write_bytes(content)
        entry = {"file": binary.name, "sha256": hashlib.sha256(content).hexdigest()}
        (support / "manifest.json").write_text(json.dumps({"kernels": {"runtime": entry}}))
        with patch("vertex_lab.aot.dispatch.artifact_directory", return_value=support) as directory, \
             patch.object(library.ctypes, "CDLL", side_effect=lambda path, mode: path):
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


if __name__ == "__main__":
    test_runtime_selection()
    print("PASS: native CUDA runtime selection")
