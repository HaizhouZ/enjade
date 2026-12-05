"""Outer staging: current geometry/area/bulk before response; factors once."""
from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from enjade.assembly.bsr.step import AssemblyAlgo
from enjade.solver.dual_state_step import DualStateSolve


def check(form, bodies):
    events = []
    def stage(name, *expected):
        def call(*args):
            assert args == expected
            events.append(name)
        return call
    assembly = AssemblyAlgo.__new__(AssemblyAlgo)
    assembly.indices_only = False
    assembly.analytic_collision = True
    assembly.initial_dt = 0.02
    assembly.data = SimpleNamespace(is_mpm=False, nt=1, tasks=1, soft=4, bodies=int(bodies))
    for name in ("prefix", "columns", "destinations", "references", "factors",
                 "material", "publish", "bulk"):
        setattr(assembly, "call_"+name, stage(name))
    assembly.call_contact = stage("contact", True, 0.02)
    assembly.call_body = stage("body", True)
    solve = DualStateSolve.__new__(DualStateSolve)
    solve.assembly = assembly
    solve.refinement = None
    refresh = tuple(stage(name) for name in ("geometry", "support", "area", "trial_bind"))
    solve.refresh_calls = (refresh, refresh)
    solve.pcg = SimpleNamespace(initialize=stage("pcg_initialize"))
    solve.joint = SimpleNamespace(prepare=stage("joint_prepare"))
    solve.body_transition = SimpleNamespace(call_bulk=stage("body_bulk"), initialize=stage("body_complete")) if bodies else None
    solve.contact = SimpleNamespace(response_calls=((stage("outer_planes"), stage("outer_mesh")), (stage("planes"), stage("mesh"))))
    solve.prepare_outer(1)
    assert events[:6] == ["geometry", "support", "area", "trial_bind", "pcg_initialize", "joint_prepare"]
    assert events.count("factors") == 1
    assert events[-1] == "publish"
    assert events.index("factors") < events.index("bulk") < events.index("planes") < events.index("mesh") < events.index("columns")
    if bodies:
        assert events.index("body_bulk") < events.index("planes")
        assert events.index("mesh") < events.index("body_complete") < events.index("body")
    events.clear()
    solve.prepare_outer(0)
    assert "outer_planes" in events
    assert not {"planes", "mesh"}.intersection(events)
    print(f"PASS form={form}, bodies={bodies}: current-stage dependency order and one material-factor evaluation")


if __name__ == "__main__":
    for form in (1, 2):
        for bodies in (False, True):
            check(form, bodies)


def check_finish_order():
    events=[]
    def stage(name):return lambda: events.append(name)
    solve=DualStateSolve.__new__(DualStateSolve)
    solve.linesearch=stage('search')
    solve.contact_recovery=SimpleNamespace(calls=(stage('recovery'),))
    solve.contact=SimpleNamespace()
    from enjade.model.data import TransitionPhase
    solve.transitions={TransitionPhase.TRIAL:(stage('trial'),)}
    solve.joint=None
    solve.dual_calls=(stage('history'),)
    solve.accept=lambda reset:events.append('DAT')
    solve.finish_outer()
    assert events==['search','recovery','trial','history','DAT'],events
    events.clear()
    solve.finish_outer(lambda reset: events.append('full DAT'))
    assert events == ['search', 'recovery', 'trial', 'history', 'full DAT'], events
    print('PASS local and final DAT follow force recovery exactly once')

if __name__=='__main__':check_finish_order()
