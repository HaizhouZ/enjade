"""Versioned grasp inputs; all material edits finish before Simulation exists."""

import argparse
from collections.abc import Mapping
from typing import TypedDict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from enjade.api.model import ContactSettings, Model  # noqa: E402
from enjade.backend import runtime as gpu  # noqa: E402


DEFAULT_PROFILE = ROOT / "configs/grasp/high-stiffness-v1.json"


class InputIdentity(TypedDict):
    profile_id: str
    profile_path: str | None
    profile_sha256: str | None
    profile: dict[str, object] | None
    source_directory: str
    source_sha256: dict[str, str]


class Effective(TypedDict):
    model_physics_sha256: str


class RunConfig(InputIdentity):
    effective: Effective


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(gpu.host_array(value))
    h = hashlib.sha256(str((value.dtype.str, value.shape)).encode())
    h.update(value.tobytes())
    return h.hexdigest()


def load_input(
    profile: str | Path | None = None, scene: str | Path | None = None
) -> tuple[Model, dict[str,np.ndarray], InputIdentity]:
    if profile is not None and scene is not None:
        raise ValueError("Select one profile or one explicit custom scene")
    spec = None
    if scene is None:
        profile = Path(profile or DEFAULT_PROFILE).resolve()
        spec = json.loads(profile.read_text())
        if spec["schema_version"] != 1:
            raise ValueError("Unsupported grasp profile schema")
        scene = ROOT / spec["source"]["directory"]
        for name, expected in spec["source"]["sha256"].items():
            if sha256(scene / name) != expected:
                raise ValueError(f"Grasp source hash mismatch: {scene / name}")
    scene = Path(scene).resolve()
    model = Model.load(scene / "model.npz")
    with np.load(scene / "motion.npz") as data:
        motion = {k: data[k].copy() for k in data.files}
    if spec is not None:
        if model.length_unit != spec["length_unit"]:
            raise ValueError("Profile/source length unit mismatch")
        cloth = spec["cloth"]
        group = motion["group"]
        tris = (group[model.data.tri_indices] == 0).all(1)
        edges = (group[np.maximum(model.data.edge_indices, 0)] == 0).all(1)
        young, nu = cloth["membrane_modulus_N_per_m"], cloth["poisson"]
        model.data.tri_materials[tris, :3] = [
            young / (2 * (1 + nu)),
            young * nu / (1 - nu**2),
            cloth["membrane_damping_coefficient"],
        ]
        # Preserve the historical FP32 coefficient multiplication and absolute
        # damping. The source arrays are locked by SHA256 above.
        model.data.edge_bending_properties[edges, 0] *= (
            cloth["bending_rigidity_Nm"] / cloth["source_bending_rigidity_Nm"]
        )
        model.data.edge_bending_properties[edges, 1] *= cloth[
            "bending_damping_scale"
        ]
        model.contact = ContactSettings(**spec["contact_model_units"])
        model.name = spec["id"]
        model.validate()
    identity: InputIdentity = dict(
        profile_id=spec["id"] if spec else "custom-scene",
        profile_path=str(profile) if spec else None,
        profile_sha256=sha256(profile) if spec else None,
        profile=spec,
        source_directory=str(scene),
        source_sha256={n: sha256(scene / n) for n in ("model.npz", "motion.npz")},
    )
    return model, motion, identity



def effective_parameters(model, motion):
    arrays = dict(vars(model.data), rest=model.rest, planes=model.planes)
    hashes = {k: array_hash(v) for k, v in sorted(arrays.items())}
    contact = asdict(model.contact)
    physics = dict(length_unit=model.length_unit, contact=contact, arrays=hashes)
    return dict(
        length_unit=model.length_unit,
        contact_model_units=contact,
        contact_SI=asdict(model.to_length_unit("m").contact),
        material_values={
            k: np.unique(gpu.host_array(arrays[k]), axis=0).tolist()
            for k in ("tri_materials", "tet_materials", "edge_bending_properties")
        },
        array_sha256=hashes,
        model_physics_sha256=hashlib.sha256(
            json.dumps(physics, sort_keys=True).encode()
        ).hexdigest(),
        motion_array_sha256={k: array_hash(v) for k, v in sorted(motion.items())},
    )


def code_identity():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    revision = git("rev-parse", "HEAD").decode().strip()
    diff = git("diff", "HEAD", "--", "src", "scripts", "configs", "experiments/grasp")
    untracked = (
        git(
            "ls-files",
            "--others",
            "--exclude-standard",
            "--",
            "src",
            "scripts",
            "configs",
            "experiments/grasp",
        )
        .decode()
        .splitlines()
    )
    return dict(
        revision=revision,
        dirty=bool(diff or untracked),
        tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
        untracked_sha256={name: sha256(ROOT / name) for name in untracked},
    )


def save_run_config(
    path: Path, model: Model, motion: Mapping[str,np.ndarray],
    identity: InputIdentity, args: argparse.Namespace,
) -> RunConfig:
    solver = dict(
        worlds=args.worlds,
        outer=args.outer,
        inner=args.inner,
        residual_forwarding=args.residual_forwarding,
        dt=args.dt,
        frames=args.frames,
        cache_capacity=args.cache_capacity,
    )
    defaults = identity["profile"]["run_defaults"] if identity["profile"] else None
    result = dict(
        schema_version=1,
        **identity,
        effective=effective_parameters(model, motion),
        solver=solver,
        matches_profile_run_defaults=solver == defaults,
        implementation=dict(
            local="native-compact-local-pcg",
            dat="retained-dynamic-radius",
            dat_acceptance="zero-start-finite-pass-jacobi",
            tetrahedral_inversion_guard=False,
            coarse=False,
            persistent_trial=False,
            inner_budget="1 RF action + inner-1 PCG"
            if args.residual_forwarding
            else "inner PCG",
            cuda_graph=not args.no_graph,
            audit_frame=args.audit_frame,
        ),
        code=code_identity(),
        saved_input_sha256={
            name: sha256(path / name) for name in ("model.npz", "motion.npz")
        },
    )
    (path / "run-config.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def verify_saved_input(path: Path, report: Mapping[str, object]) -> None:
    """Reject renamed/mutated inputs when interpreting an identified new run."""
    if "run_config_sha256" not in report:
        return  # Old outputs have no verified configuration identity.
    manifest = path / "run-config.json"
    if sha256(manifest) != report["run_config_sha256"]:
        raise ValueError("Saved run configuration was modified")
    config = json.loads(manifest.read_text())
    for name, expected in config["saved_input_sha256"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Saved input was modified: {name}")
    if (
        report["profile_id"] != config["profile_id"]
        or report["model_physics_sha256"] != config["effective"]["model_physics_sha256"]
    ):
        raise ValueError("Report/input identity mismatch")
