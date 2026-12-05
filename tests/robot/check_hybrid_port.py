"""Check public CuTeDSL Hybrid DAT on the same articulated cloth fixture."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from dataclasses import asdict
import numpy as np
from tests.body.check_rigid import box
from enjade.model.joints import JointModel
from enjade.model.scene import cloth, Model
from enjade.solver.runtime import Simulation, SolverComparison, SolverSettings, SimulationCfg
from enjade.aot.dispatch import artifact_directory


def fixture(contact, dense):
    n = 17 if dense else 9
    m = cloth(n, size=0.42, height=0.099 if contact else 0.10, pinned=False)
    for index in (0, n-1, n*(n-1), n*n-1):
        m.data.particle_flags[index] = 0
    bodies = [box(mode="static" if i == 0 else "dynamic", center=((i-4.5)*0.05,0.,0.078))
              for i in range(10)]
    joints = [JointModel(i-1,i,"revolute" if i<=7 else "prismatic",
                         parent_position=[0.025,0,0],child_position=[-0.025,0,0]) for i in range(1,10)]
    m = m.with_bodies(bodies).with_joints(joints)
    m.contact.capacity = 16384 if dense else 4096
    if contact:
        # Force both VT and EE endpoints into the final LP. This is a separate
        # coverage fixture and never changes the default-budget control.
        m.contact.dat_gamma = 0.01
    return m


def run(backend, coord, frames, out, contact, final_ubt):
    settings = SolverSettings(inner=10, affine_bodies=True, joint_dat=True, point_dat=True,
                              dat_max_passes=8, hybrid_dat_coordinates=coord,
                              comparison=SolverComparison(hybrid_final_ubt=final_ubt), record_dat_stats=True, linesearch=True)
    model = Model.load(out/"model.npz")
    capacity = 2 * model.contact.capacity
    sim = Simulation(model, cfg=SimulationCfg(dt=1/120, sweeps=5, solver=settings), cache_capacity=capacity, )
    world = sim.worlds[0]
    if contact:
        q, v = world.positions(), world.velocities()
        v[:model.soft_vertex_count, 2] = -0.5
        world.set_kinematics(q, v)
    np.savez(out/f'{coord}-{backend}-initial.npz', q=world.positions(), v=world.velocities())
    sim.enable_graph()
    reports = []
    states = []
    times = []
    for frame in range(frames):
        start = time.perf_counter()
        sim.step()
        times.append(1000*(time.perf_counter()-start))
        reports.append(sim.dat_report())
        states.append(sim.worlds[0].positions().copy())
        assert np.isfinite(states[-1]).all()
    maps = Path('/proc/self/maps')
    loaded = sorted({line.split()[-1] for line in maps.read_text().splitlines()
                     if '/hybrid_dat/' in line and '.so' in line}) if maps.exists() else []
    record = dict(loaded_legacy_libraries=loaded, settings=asdict(settings),dt=1/120,sweeps=5,capacity=capacity,report=reports[-1],history=reports,ms=times)
    (out/f'{coord}-{backend}.json').write_text(json.dumps(record, default=str))
    np.save(out/f'{coord}-{backend}.npy', states)
    print(coord, backend, 'median step ms', np.median(times[1:] or times),
          'endpoints', max(r['selected_endpoints'] for r in reports), flush=True)
    return np.stack(states), reports


def main(out, frames, contact=False, final_ubt=False, dense=False):
    contact = contact or dense
    if frames < 1:
        raise ValueError("Expected at least one frame")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Run in a fresh output directory")
    fixture(contact, dense).save(out/'model.npz')
    files = [artifact_directory()/'manifest.json', artifact_directory()/'hybrid_dat_manifest.json',
             artifact_directory('pcg_artifacts')/'manifest.json']
    (out/'artifacts.json').write_text(json.dumps({str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                                                 for p in files}))
    for coord in ("mm", "unit"):
        _, reports = run("cute", coord, frames, out, contact, final_ubt)
        info = json.loads((out / f"{coord}-cute.json").read_text())
        assert not info["loaded_legacy_libraries"], info["loaded_legacy_libraries"]
        assert all(r["final_simplex_backend"] == "cute" for r in reports)
        if contact:
            assert reports[0]["selected_endpoints"] > 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('frames', type=int)
    parser.add_argument('--contact', action='store_true')
    parser.add_argument('--dense', action='store_true', help='17x17 contact case with working-set admission')
    parser.add_argument('--final-ubt', action='store_true')
    args = parser.parse_args()
    main(args.output, args.frames, args.contact, args.final_ubt, args.dense)
