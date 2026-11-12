"""Evidence for isolated experiments; no simulation or algorithm changes."""
from dataclasses import asdict
import hashlib
import json
import os
import fcntl
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def library_signature(path):
    s = Path(path).stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def library_hashes(paths):
    cache = os.environ.get('VERTEX_EVIDENCE_LIBRARY_CACHE')
    if not cache:
        return {str(p): digest(p) for p in sorted(paths)}
    # One fresh, batch-owned cache; source and AOT never enter this cache.
    with Path(cache).open('r+') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        entries = json.load(file)
        for path in sorted(paths):
            name = str(path)
            signature = library_signature(path)
            if name in entries:
                if entries[name]['signature'] != signature:
                    raise RuntimeError(f'Loaded library changed during batch: {name}')
            else:
                checksum = digest(path)
                if library_signature(path) != signature:
                    raise RuntimeError(f'Loaded library changed while hashing: {name}')
                entries[name] = dict(signature=signature, sha256=checksum)
        file.seek(0); json.dump(entries, file); file.truncate()
        return {str(p): entries[str(p)]['sha256'] for p in paths}


def start_library_cache(output):
    if os.environ.get('VERTEX_EVIDENCE_LIBRARY_CACHE'):
        return False
    path = Path(output).resolve() / 'loaded-libraries.json'
    with path.open('x') as file:
        file.write('{}')
    os.environ['VERTEX_EVIDENCE_LIBRARY_CACHE'] = str(path)
    return True


def finish_library_cache():
    path = Path(os.environ['VERTEX_EVIDENCE_LIBRARY_CACHE'])
    entries = json.loads(path.read_text())
    for name, entry in entries.items():
        if (library_signature(name) != entry['signature'] or digest(name) != entry['sha256']
                or library_signature(name) != entry['signature']):
            raise RuntimeError(f'Loaded library changed during batch: {name}')
    path.with_suffix('.verified.json').write_text(json.dumps(dict(
        full_content_rechecked=True, libraries=len(entries), cache_sha256=digest(path))))
    del os.environ['VERTEX_EVIDENCE_LIBRARY_CACHE']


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
        mapped = set()
        for line in Path('/proc/self/maps').read_text().splitlines():
            name = line.split()[-1]
            if name.startswith('/') and (name.endswith('.so') or '.so.' in name):
                mapped.add(Path(name).resolve())
        files = {p.resolve() for p in files}
        self.external_libraries = mapped - files
        self.hashes = {str(p): digest(p) for p in sorted(files)}
        self.hashes.update(library_hashes(self.external_libraries))
        files.update(mapped)
        self.data = dict(schema=2, status='running', argv=sys.argv, executable=sys.executable,
                         artifact_directory=str(library.directory.resolve()),
                         files=self.hashes, cases=[],
                         library_cache=os.environ.get('VERTEX_EVIDENCE_LIBRARY_CACHE'))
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
        external = library_hashes(self.external_libraries)
        changed = [p for p, h in self.hashes.items() if not Path(p).exists()
                   or (external[p] if p in external else digest(p)) != h]
        # The snapshot is the source evidence; completed outputs are not launchers.
        archived = {}
        if error is None and not changed:
            with zipfile.ZipFile(self.output / 'source-snapshot.zip') as snapshot:
                for source in (Path(p) for p in self.hashes):
                    if source.suffix != '.py' or not source.is_relative_to(self.output):
                        continue
                    member = str(source.relative_to(ROOT))
                    if snapshot.read(member) != source.read_bytes():
                        raise RuntimeError(f'Source snapshot mismatch: {source}')
                    archived[str(source.relative_to(self.output))] = member
                for source in archived:
                    (self.output / source).unlink()
        self.data['archived_output_sources'] = archived
        self.data.update(status='failed' if error or changed else 'complete',
                         error=repr(error) if error else None, changed_files=changed,
                         outputs={str(p.relative_to(self.output)): digest(p)
                                  for p in sorted(self.output.rglob('*'))
                                  if p.is_file() and p != self.path})
        self.write()
        if changed and error is None:
            raise RuntimeError('Experiment inputs changed during the run; result excluded')
        return False
