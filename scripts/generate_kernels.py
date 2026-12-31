"""Expand EnJade launch declarations before kCuteDSL audits and compiles them."""

import ast
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/enjade"
HEADER = "# Generated from kernel.py.in by scripts/generate_kernels.py.\n"
ACCESS = {"Read": "read", "Write": "write", "ReadWrite": "readwrite"}
ALIGN = {"float32": 4, "float64": 8, "int32": 4, "int64": 8, "uint32": 4, "uint64": 8}


def expand(template: Path) -> str:
    source = template.read_text()
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line.encode()))
    edits = []
    for cls in reversed(ast.parse(source, filename=str(template)).body):
        if not isinstance(cls, ast.ClassDef):
            continue
        methods = {m.name: m for m in cls.body if isinstance(m, ast.FunctionDef)}
        launch = methods.get("launch")
        if launch is None:
            continue
        if launch.args.args[-1].arg != "stream":
            raise ValueError(f"{template}: launch must end with stream")
        tensors = []
        views = {}
        for arg in launch.args.args:
            spec = arg.annotation
            if not isinstance(spec, ast.Call):
                continue
            tag = ast.unparse(spec.func)
            mode = ACCESS[tag]
            dtype, shape = spec.args
            options = {kw.arg: ast.unparse(kw.value) for kw in spec.keywords}
            kind = getattr(dtype, "value", None)
            align = options.pop("align", None) or str(ALIGN[kind])
            address = options.pop("addressable", "False") == "True"
            annotation = (
                "Pointer"
                if kind == "pointer"
                else "Addressable"
                if address
                else "CuteTensorLike"
            )
            if isinstance(shape, ast.Name) and shape.id.startswith("DYNAMIC_"):
                options["stride_mode"] = "ROW_MAJOR"
            if "enabled" in options:
                annotation += " | None"
                options.update(optional="True", enabled=options.pop("enabled"))
            edits.append((spec, annotation))
            fields = [repr(arg.arg), ast.unparse(dtype), ast.unparse(shape), align]
            if mode != "read":
                fields.append(repr(mode))
            fields.extend(f"{k}={v}" for k, v in options.items())
            tensors.append(f"SymbolicTensorSpec({', '.join(fields)})")
            views[arg.arg] = f"GMem{tag}({arg.arg}, alignment_bytes={align})"
        table = "(" + ", ".join(tensors) + ",)"
        operands = ", ".join(views.get(x.arg, x.arg) for x in launch.args.args[1:-1])
        for node in ast.walk(launch):
            if (
                isinstance(node, ast.Starred)
                and isinstance(node.value, ast.Name)
                and node.value.id == "operands"
            ):
                edits.append((node, operands))
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "views"
            ):
                edits.append((node, views[node.attr]))
        if "aot_signature" in methods:
            sig = methods["aot_signature"]
            result = sig.body[-1]
            if not isinstance(result, ast.Return) or not isinstance(
                result.value, ast.Call
            ):
                raise ValueError(f"{template}: expected an AotSpec return")
            (placeholder,) = [
                kw.value for kw in result.value.keywords if kw.arg == "tensors"
            ]
            if (
                not isinstance(placeholder, ast.Constant)
                or placeholder.value is not Ellipsis
            ):
                raise ValueError(f"{template}: expected tensors=...")
            edits.append((placeholder, table))
        else:
            field = next(
                st
                for st in cls.body
                if isinstance(st, ast.Assign)
                and ast.unparse(st.targets[0]) == "aot_name"
            )
            name = ast.unparse(field.value)
            edits.append(
                (
                    field,
                    f"def aot_signature(self) -> AotSpec:\n        return AotSpec(name={name}, tensors={table}, enable_tvm_ffi=False)",
                )
            )
    # AST columns are byte offsets. Preserve all authored device code and comments.
    data = bytearray(source.encode())
    for node, text in sorted(
        edits, key=lambda item: (item[0].lineno, item[0].col_offset), reverse=True
    ):
        begin = offsets[node.lineno - 1] + node.col_offset
        end = offsets[node.end_lineno - 1] + node.end_col_offset
        data[begin:end] = text.encode()
    return HEADER + data.decode()


def main():
    templates = sorted(SOURCE.rglob("kernel.py.in"))
    if not templates:
        raise RuntimeError("No kernel templates found")
    with TemporaryDirectory() as temp:
        outputs = {}
        for template in templates:
            dst = template.with_suffix("")
            tmp = Path(temp) / dst.relative_to(SOURCE)
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(expand(template))
            outputs[dst] = tmp
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "format",
                "--config",
                str(ROOT / "src/ruff.toml"),
                temp,
            ],
            check=True,
        )
        for dst, tmp in outputs.items():
            data = tmp.read_bytes()
            if dst.exists():
                old = dst.read_bytes()
                if old == data:
                    continue
                if not old.startswith(HEADER.encode()):
                    raise ValueError(
                        f"Refusing to overwrite a handwritten kernel: {dst}"
                    )
            dst.write_bytes(data)
        for stale in set(SOURCE.rglob("kernel.py")) - outputs.keys():
            if stale.read_text().startswith(HEADER):
                stale.unlink()


if __name__ == "__main__":
    main()
