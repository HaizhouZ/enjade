# ruff: noqa: E402
"""Isolated source-level contact ablations; never mutate production force law."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import runpy
import sys

sys.path[:0] = ["src", "scripts", "tests/motosim"]


def install_variant(mode, output):
    if mode == "no-persistence-response":
        parts = [
            install_variant(x, output.with_name(output.name + "-" + x))
            for x in ("no-far-retention", "no-unloaded-curvature")
        ]
        return dict(
            mode=mode,
            components=parts,
            note="Far retention and unloaded curvature disabled; episode force weighting remains unchanged",
        )
    if mode == "no-unloaded-curvature":
        source = Path("src/vertex_lab/tile_contact_slots.py")
        before = "T.if_then_else(active and mu > 0, 0.0, kn)"
        after = "T.if_then_else(active and mu <= 0, kn, 0.0)"
        target = "response"
    elif mode == "no-far-retention":
        source = Path("src/vertex_lab/tile_contact_persistence.py")
        before = "distance[0] < Settings[w, 1] or Episode[w, slot] >= EPISODE_THRESHOLD"
        after = "distance[0] < Settings[w, 1]"
        target = "retention"
    else:
        raise ValueError(mode)
    original = source.read_text()
    if original.count(before) != 1:
        raise ValueError("Diagnostic replacement no longer matches exactly once")
    variant = original.replace(before, after)
    generated = output.with_name(output.name + "-kernel.py")
    generated.parent.mkdir(parents=True, exist_ok=True)
    generated.write_text(variant)
    name = "vertex_lab._diagnostic_" + mode.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, generated)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if target == "response":
        import vertex_lab.compact_local as consumer

        consumer.make_slot_response = module.make_slot_response
    else:
        import vertex_lab.tile_contact_persistence as consumer

        consumer.make_persistent_geometry = module.make_persistent_geometry
    return dict(
        mode=mode,
        source=str(source),
        changed_from=before,
        changed_to=after,
        generated_source=str(generated),
        source_sha256=hashlib.sha256(variant.encode()).hexdigest(),
    )


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument(
        "mode",
        choices=[
            "no-unloaded-curvature",
            "no-far-retention",
            "no-persistence-response",
        ],
    )
    args, rest = ap.parse_known_args()
    output = Path(rest[rest.index("--output") + 1])
    meta = install_variant(args.mode, output)
    import grasp_input

    original = grasp_input.save_run_config

    def save(*a, **kw):
        config = original(*a, **kw)
        config["implementation"]["contact_ablation"] = meta
        (Path(a[0]) / "run-config.json").write_text(json.dumps(config, indent=2) + "\n")
        return config

    grasp_input.save_run_config = save
    sys.argv = ["tests/motosim/run_moving_plane.py", "grasp", *rest]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        if output.exists():
            (output / "contact-ablation.json").write_text(
                json.dumps(meta, indent=2) + "\n"
            )


if __name__ == "__main__":
    main()
