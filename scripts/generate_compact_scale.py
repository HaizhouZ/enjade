"""Batch independent graph components without changing the eight-world stride.

Only wraps generated TileLang tensor arguments; arithmetic is unchanged.
"""

import ast
import hashlib
import json
import math
from pathlib import Path
import re

root = Path("results/compact-static")
manifest = json.loads((root / "manifest.json").read_text())
for base in ("uniform", "local-generic"):
    source = (root / (base + ".py")).read_text()
    assert (
        hashlib.sha256(source.encode()).hexdigest()
        == manifest["kernels"][base]["source_sha256"]
    )
    tensors = re.findall(r'(\w+): T.Tensor\((\([^\n]+?\)), "(\w+)"\)', source)
    aliases = []
    buffers = {}
    for name, shape, dtype in tensors:
        shape = ast.literal_eval(shape)
        buffers[name] = dict(shape=shape, dtype=dtype)
        source = source.replace(
            f'{name}: T.Tensor({shape}, "{dtype}")',
            f'Batch{name}: T.Tensor({(4, *shape)}, "{dtype}")',
        )
        aliases.append(
            f'            {name} = T.make_tensor(Batch{name}.access_ptr("rw", '
            f'offset=component * {math.prod(shape)}), {shape}, "{dtype}")'
        )
    source, count = re.subn(
        r"with T.Kernel\((\d+), threads=128\) as bx:",
        lambda m: (
            f"with T.Kernel({m[1]}, 4, threads=128) as (bx, component):\n"
            + "\n".join(aliases)
        ),
        source,
    )
    assert count == 1
    name = "scale-" + base
    (root / (name + ".py")).write_text(source)
    manifest["kernels"][name] = dict(
        manifest["kernels"][base],
        source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        component_buffers=buffers,
        base=base,
    )
(root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
