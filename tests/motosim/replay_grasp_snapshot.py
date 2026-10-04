"""Replay an archived solver package with the unchanged versioned grasp input."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("snapshot", type=Path, help="Directory containing vertex_lab")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=105)
    parser.add_argument(
        "--far-no-response",
        action="store_true",
        help="Diagnostic: retain AL history but zero far-pair force and matrix",
    )
    parser.add_argument(
        "--moving-plane",
        action="store_true",
        help="Use the current isolated moving-plane diagnostic",
    )
    args = parser.parse_args()
    snapshot = args.snapshot.resolve()
    sys.path[:0] = [str(snapshot), "scripts"]
    import vertex_lab

    if args.moving_plane:
        from moving_plane_dat import install

        install()
    import grasp_input

    assert Path(vertex_lab.__file__).resolve().is_relative_to(snapshot)
    identity = {
        "root": str(snapshot),
        "files": {
            str(p.relative_to(snapshot)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(snapshot.rglob("*.py"))
        },
    }
    original = grasp_input.save_run_config

    if args.far_no_response:
        import vertex_lab.dual_state_local_pcg as dual_module

        install = dual_module.install_dual_state_local_pcg

        def install_mask(sim, *a, **kw):
            result = install(sim, *a, **kw)
            assert len(sim.runtime_batches) == 1 and sim.runtime_batches[0].size == 1
            batch = sim.runtime_batches[0]
            local, dual = batch.compact_local, batch.nonlocal_step
            run = local._run

            def masked_run(name, *a, **kw):
                result = run(name, *a, **kw)
                if name == "contact_response":
                    values = local.values
                    ids = values["SlotIds"][0].clamp(0, dual.anchor.shape[1] - 1).long()
                    relative = (
                        dual.anchor[0, ids] * values["SlotWeights"][0, :, :, None]
                    ).sum(0)
                    separation = (relative * values["ContactData"][0, 3:6].T).sum(1)
                    far = separation >= batch.storage["settings"][0, 1]
                    values["ContactResponse"][0].mul_((~far)[None, :])
                return result

            local._run = masked_run
            return result

        dual_module.install_dual_state_local_pcg = install_mask

    def save(*a, **kw):
        config = original(*a, **kw)
        config["code"] = {"diagnostic_snapshot": identity}
        config["implementation"]["diagnostic"] = "archived-solver-source-replay"
        config["implementation"]["far_no_response"] = args.far_no_response
        config["implementation"]["moving_plane_diagnostic"] = args.moving_plane
        config["implementation"]["replay_runner_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        (Path(a[0]) / "run-config.json").write_text(json.dumps(config, indent=2) + "\n")
        return config

    grasp_input.save_run_config = save
    sys.argv = [
        "scripts/simulate_dual_local_pcg.py",
        "--output",
        str(args.output),
        "--frames",
        str(args.frames),
    ]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sources = {
            name: str(Path(module.__file__).resolve())
            for name, module in sys.modules.items()
            if (name == "vertex_lab" or name.startswith("vertex_lab."))
            and getattr(module, "__file__", None)
        }
        assert all(Path(p).is_relative_to(snapshot) for p in sources.values())
        if args.output.exists():
            (args.output / "snapshot-replay.json").write_text(
                json.dumps(dict(snapshot=identity, loaded_sources=sources), indent=2)
                + "\n"
            )


if __name__ == "__main__":
    main()
