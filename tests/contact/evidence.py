"""Evidence for isolated experiments; no simulation or algorithm changes."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ExperimentRecord:
    def __init__(self, output, inputs=()):
        self.output = Path(output)
        self.path = self.output / 'provenance.json'
        if self.path.exists():
            raise FileExistsError(self.path)
        from vertex_lab.aot.dispatch import artifact_directory, runtime_library
        library = runtime_library()
        files = set((ROOT / 'src').rglob('*.py'))
        files.update(Path(__file__).parent.glob('*.py'))
        files.add(ROOT / 'tests/motosim/scenes.py')
        files.update(Path(p).resolve() for p in inputs)
        for directory in (library.directory, artifact_directory('pcg_artifacts')):
            manifest = directory / 'manifest.json'
            files.add(manifest)
            entries = json.loads(manifest.read_text())
            for entry in [*entries['kernels'].values(), *([entries['bindings']] if 'bindings' in entries else [])]:
                path = directory / entry['file']
                if digest(path) != entry['sha256']:
                    raise RuntimeError(f'Native artifact hash mismatch: {path}')
                files.add(path)
        # Record the libraries actually mapped into this process as well.
        for line in Path('/proc/self/maps').read_text().splitlines():
            name = line.split()[-1]
            if name.startswith('/') and (name.endswith('.so') or '.so.' in name):
                files.add(Path(name))
        self.hashes = {str(p.resolve()): digest(p) for p in sorted(files)}
        self.data = dict(schema=2, status='running', argv=sys.argv, executable=sys.executable,
                         artifact_directory=str(library.directory.resolve()),
                         files=self.hashes, cases=[])
        with zipfile.ZipFile(self.output / 'source-snapshot.zip', 'x', zipfile.ZIP_DEFLATED) as z:
            for path in sorted(files):
                if path.suffix == '.py' and path.is_relative_to(ROOT):
                    z.write(path, path.relative_to(ROOT))
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.data, indent=2))

    def case(self, name, simulation, model_path, *, expected=None):
        import numpy as np
        path = str(Path(model_path).resolve())
        checksum = digest(path)
        if path in self.hashes and self.hashes[path] != checksum:
            raise RuntimeError(f'Model changed during experiment: {path}')
        self.hashes[path] = checksum
        q = np.ascontiguousarray(simulation.worlds[0].positions())
        states = []
        for world in simulation.worlds:
            arrays = dict(position=world.positions(), velocity=world.velocities(),
                          force=world.force.numpy(), gravity=world.gravity.numpy(),
                          contact_settings=world.settings.numpy())
            if world.body_attached:
                arrays.update(body_pose=world.body_pose.numpy(),
                              body_velocity=world.body_velocity.numpy(),
                              body_force=world.body_force.numpy())
            if world.joints_attached:
                arrays.update(joint_control=world.joint_control.numpy(),
                              joint_state=world.joint_state.numpy(),
                              joint_multiplier=world.joint_multiplier.numpy())
            states.append({key: dict(shape=list(value.shape), dtype=str(value.dtype),
                            sha256=hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest())
                           for key, value in arrays.items()})
        case = dict(name=name, model_sha256=checksum,
                    initial_positions_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
                    initial_shape=list(q.shape), dt=simulation.dt,
                    substeps=simulation.substeps, outer=simulation.sweeps,
                    solver=asdict(simulation.pcg_options), initial_states=states,
                    time=simulation.time, length_unit=simulation.length_unit,
                    cache_capacity=simulation.cache_capacity, cache_slack=simulation.cache_slack,
                    batch_execution=simulation.batch_execution,
                    graph_enabled=simulation.graph is not None)
        self.data['cases'].append(case)
        self.write()
        conditions = {k: v for k, v in case.items() if k != 'name'}
        if expected is not None and conditions != expected:
            changed = sorted(k for k in conditions.keys() | expected.keys()
                             if k not in conditions or k not in expected or conditions[k] != expected[k])
            raise ValueError(f'Comparison conditions differ for {name}: {changed}')
        return conditions

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        changed = [p for p, h in self.hashes.items() if not Path(p).exists() or digest(p) != h]
        self.data.update(status='failed' if error or changed else 'complete',
                         error=repr(error) if error else None, changed_files=changed,
                         outputs={str(p.relative_to(self.output)): digest(p)
                                  for p in sorted(self.output.rglob('*'))
                                  if p.is_file() and p != self.path})
        self.write()
        if changed and error is None:
            raise RuntimeError('Experiment inputs changed during the run; result excluded')
        return False
