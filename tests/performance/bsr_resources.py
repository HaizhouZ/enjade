"""Extract embedded device ELF to inspect resources without GPU profiler replay."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import struct
import subprocess

p = argparse.ArgumentParser(__doc__)
p.add_argument("library", type=Path)
a = p.parse_args()
report = {}
for name, entry in json.loads((a.library / "manifest.json").read_text())[
    "kernels"
].items():
    if name.startswith("tail_"):
        continue
    data = (a.library / entry["file"]).read_bytes()
    pos = 0
    while True:
        pos = data.find(b"\x7fELF", pos + 1)
        if pos < 0:
            raise ValueError("missing CUDA ELF")
        if struct.unpack_from("<H", data, pos + 18)[0] == 190:
            break
    shoff = struct.unpack_from("<Q", data, pos + 40)[0]
    ents, count = struct.unpack_from("<HH", data, pos + 58)
    size = shoff + ents * count
    for i in range(count):
        off = pos + shoff + i * ents
        typ = struct.unpack_from("<I", data, off + 4)[0]
        start, length = struct.unpack_from("<QQ", data, off + 24)
        if typ != 8:
            size = max(size, start + length)
    phoff = struct.unpack_from("<Q", data, pos + 32)[0]
    phents, phnum = struct.unpack_from("<HH", data, pos + 54)
    size = max(size, phoff + phents * phnum)
    file = a.library / (name + ".cubin")
    file.write_bytes(data[pos : pos + size])
    text = subprocess.check_output(
        [
            "/home/harper/miniconda3/lib/python3.11/site-packages/triton/backends/nvidia/bin/cuobjdump",
            "--dump-sass",
            "--dump-resource-usage",
            str(file),
        ],
        text=True,
    )
    (a.library / (name + ".sass")).write_text(text)
    report[name] = dict(
        resources=re.findall(r"REG:.*", text),
        instructions=Counter(
            re.findall(r"\*/\s+(?:@!?P\d+\s+)?((?:LDG|STG|LDL|STL)[^ ;]*)", text)
        ),
    )
(a.library / "resources.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
