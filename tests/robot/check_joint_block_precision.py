"""Audit compiled joint-block kernels, including implicit library FP64 operations."""

import json
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import nvidia

from vertex_lab.aot.dispatch import artifact_directory


def disassembler():
    candidate = shutil.which("nvdisasm")
    if candidate:
        return candidate
    for package in nvidia.__path__:
        for path in sorted(Path(package).glob("cu*/bin/nvdisasm"), reverse=True):
            if path.is_file():
                return str(path)
    raise RuntimeError("nvdisasm is required to audit native cubin precision")


def device_code(data):
    """Extract complete CUDA ELF images embedded in a native C-ABI library."""
    start = 0
    while (offset := data.find(b"\x7fELF", start)) >= 0:
        start = offset + 4
        if offset + 64 > len(data) or data[offset + 4:offset + 6] != b"\x02\x01":
            continue
        header = struct.unpack_from("<16sHHIQQQIHHHHHH", data, offset)
        if header[2] != 190:
            continue
        phoff, shoff = header[5], header[6]
        phsize, phnum, shsize, shnum = header[9], header[10], header[11], header[12]
        end = max(phoff + phsize * phnum, shoff + shsize * shnum)
        if offset + end > len(data):
            raise ValueError("Truncated embedded CUDA ELF")
        for index in range(shnum):
            section = struct.unpack_from("<IIQQQQIIQQ", data, offset + shoff + index * shsize)
            if section[1] != 8:  # SHT_NOBITS has no file payload.
                end = max(end, section[4] + section[5])
        if offset + end > len(data):
            raise ValueError("Truncated embedded CUDA ELF section")
        yield data[offset:offset + end]


def audit_binary(data, name, tool, operations):
    images = list(device_code(data))
    assert images, f"Cannot inspect embedded device code: {name}"
    found = set()
    with tempfile.TemporaryDirectory() as directory:
        for index, image in enumerate(images):
            path = Path(directory) / f"kernel-{index}.cubin"
            path.write_bytes(image)
            assembly = subprocess.run(
                [tool, str(path)], check=True, capture_output=True, text=True
            ).stdout
            symbols = re.findall(r"\.section\s+\.text\.([^,\s]+)", assembly)
            selected = {operation for operation in operations if any(
                symbol.startswith("kernel_cutlass__" + operation.rsplit(".", 1)[-1] + "_")
                for symbol in symbols
            )}
            if not selected:
                continue
            found.update(selected)
            instructions = re.findall(
                r"/\*[0-9a-fA-F]+\*/\s+(?:@!?[UP][0-9]+\s+)?([A-Z][A-Z0-9_.]*)\s",
                assembly,
            )
            assert instructions, f"Cannot disassemble embedded CUDA ELF: {name}"
            for instruction in instructions:
                assert not re.match(r"D(?:ADD|MUL|FMA|SET|MNMX)", instruction), (name, instruction)
                assert not re.search(r"(?:^|\.)F64(?:\.|$)|R(?:SQ|CP)64", instruction), (name, instruction)
    assert found == operations, f"Missing device kernels in {name}: {operations - found}"


def main():
    directory = artifact_directory()
    manifest = json.loads((directory / "manifest.json").read_text())
    checked = []
    audited = set()
    tool = disassembler()
    required = {
        "model.joint_block.maximal_path",
        "model.joint_block.coverage",
        "model.joint_block.rows",
        "model.joint_block.primitive",
        "model.joint_block.publish",
        "model.joint_block.propagate",
        "model.joint_block.finish",
        "contact.dat_refine.prepare",
        "contact.dat_refine.bounds",
        "contact.dat_refine.gather",
        "contact.dat_refine.scan_geometry",
        "contact.dat_search.dat_guard_tiles",
        "contact.dat_search.group_query",
        "contact.dat_search.group_pair_filter",
        "contact.dat_search.query_grow_warp",
        "solver.dual_state_local_pcg.dual_state",
    }
    operations_by_file = {}
    for entry in manifest["kernels"].values():
        operation = entry.get("operation")
        if operation in required:
            operations_by_file.setdefault(entry["file"], set()).add(operation)
    for name, entry in manifest["kernels"].items():
        operation = entry.get("operation")
        if operation not in required:
            continue
        filename = entry["file"]
        if filename not in audited:
            audit_binary((directory / filename).read_bytes(), name, tool, operations_by_file[filename])
            audited.add(filename)
        checked.append(operation)
    assert required <= set(checked), required - set(checked)
    print(f"FP32 joint-block artifact audit: {len(checked)} kernels passed")


if __name__ == "__main__":
    main()
