"""CPU regression: historical recipe, explicit defaults, and input identity."""
# ruff: noqa: E402

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from vertex_lab.model.model import Model
from configure_grasp_cloth import configure
from grasp_input import (
    DEFAULT_PROFILE,
    load_input,
    save_run_config,
    sha256,
    verify_saved_input,
)
from simulate_dual_local_pcg import parse_args


class GraspInputTest(unittest.TestCase):
    def test_historical_recipe(self):
        model, motion, identity = load_input()
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            path = Path(tmp) / "Y200-lowdamp"
            configure(
                ROOT / "data/grasp-core-soft-cloth",
                path,
                membrane_modulus=200,
                membrane_damping_time=0.000002,
            )
            old = Model.load(path / "model.npz")
        group = motion["group"]
        cloth_tri = (group[old.data["tri_indices"]] == 0).all(1)
        cloth_edge = (group[np.maximum(old.data["edge_indices"], 0)] == 0).all(1)
        old.data["tri_materials"][cloth_tri, :2] *= 2
        old.data["edge_bending_properties"][cloth_edge, 0] *= 100
        old.contact.beta = 100
        old.contact.plane_friction = 0.2
        old.contact.plane_damping = 0
        for key, value in old.data.items():
            np.testing.assert_array_equal(value, model.data[key], err_msg=key)
        np.testing.assert_array_equal(old.rest, model.rest)
        np.testing.assert_array_equal(old.planes, model.planes)
        self.assertEqual(old.contact, model.contact)
        self.assertEqual(identity["profile_id"], "grasp-high-stiffness-v1")
        self.assertEqual(model.to_length_unit("m").contact.beta, 10000)

    def test_defaults_and_explicit_custom_input(self):
        args = parse_args(["--output", "unused"])
        self.assertEqual((args.outer, args.inner, args.dt), (20, 5, 1 / 120))
        self.assertTrue(args.residual_forwarding)
        self.assertFalse(
            parse_args(
                ["--output", "unused", "--no-residual-forwarding"]
            ).residual_forwarding
        )
        _, _, identity = load_input(scene=ROOT / "data/grasp-core-soft-cloth")
        self.assertEqual(identity["profile_id"], "custom-scene")
        self.assertIsNone(identity["profile"])
        with self.assertRaises(ValueError):
            load_input(DEFAULT_PROFILE, ROOT / "data/grasp-core-soft-cloth")

    def test_hash_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            spec = json.loads(DEFAULT_PROFILE.read_text())
            spec["source"]["sha256"]["model.npz"] = "0" * 64
            profile = path / "invalid.json"
            profile.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "source hash mismatch"):
                load_input(profile)
            model, motion, identity = load_input()
            model.save(path / "model.npz")
            np.savez_compressed(path / "motion.npz", **motion)
            config = save_run_config(
                path, model, motion, identity, parse_args(["--output", str(path)])
            )
            report = dict(
                profile_id=identity["profile_id"],
                model_physics_sha256=config["effective"]["model_physics_sha256"],
                run_config_sha256=sha256(path / "run-config.json"),
            )
            verify_saved_input(path, report)
            with (path / "model.npz").open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Saved input was modified"):
                verify_saved_input(path, report)


if __name__ == "__main__":
    unittest.main()
