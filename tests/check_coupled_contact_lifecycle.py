"""Coupled-step row ownership, history and integration-boundary regression."""
import sys
from pathlib import Path
sys.path[:0]=[str(Path('src').resolve()),str(Path('tests/motosim').resolve())]
import numpy as np
from scenes import build
from vertex_lab.solver.runtime import Simulation,SolverSettings
import vertex_lab.solver.coupled_contact as coupled
m,meta=build('cloth_sandwich')
s=Simulation([m],dt=.01,sweeps=5,gravity=meta['gravity'],cache_capacity=262144,
 solver_options=SolverSettings(inner=10,linesearch=False,coupled_contact=True))
o=s.solvers[0]
newton = coupled.contact_newton
last_state = {}
continuations = [0]
def check_newton(W, gap, multipliers, omega, friction, dt):
 rows = list(o.contact_rows.values())
 for i,row in enumerate(rows):
  if id(row) in last_state and last_state[id(row)][0] is row:
   _, previous_lam, previous_omega = last_state[id(row)]
   np.testing.assert_array_equal(multipliers[i], previous_lam)
   np.testing.assert_array_equal(omega[i], previous_omega)
   continuations[0] += 1
  else:
   assert np.count_nonzero(multipliers[i]) == np.count_nonzero(omega[i]) == 0
 result, lam, weights = newton(W, gap, multipliers, omega, friction, dt)
 last_state.clear()
 last_state.update({id(row):(row,lam[i].copy(),weights[i].copy()) for i,row in enumerate(rows)})
 return result,lam,weights
coupled.contact_newton = check_newton
checks=[0]
pinned={}
changed_live=[0]
late_births=[0]
retained_absent=[0]
outer_in_frame=[0]
before={}
def capture_native():
 before['mesh']=o.contact.history.state.numpy().copy()
 before['plane']=o.plane.data.state.numpy().copy()
o.dual_calls=(*o.dual_calls,capture_native)
finish=o.finish_outer
def check_finish():
 finish()
 outer_in_frame[0] += 1
 assert len(o.contact_rows)==int(o.metrics[-1][0])
 assert len(o.contact_force)==len(o.slots)+len(o.plane_pairs)
 retained_absent[0]+=len(o.contact_rows)-len(o.contact_force)
 for key,row in o.contact_rows.items():
  fields=(row.ids,row.support,row.normal,row.parameters,row.jacobian)
  if key in pinned:
   for actual,expected in zip(fields,pinned[key]): np.testing.assert_array_equal(actual,expected)
  else:
   if outer_in_frame[0]>1: late_births[0]+=1
   pinned[key]=tuple(value.copy() for value in fields)
 live=o.contact.history.keys.numpy()[0][:,o.slots].T
 inputs=o.contact.inputs.numpy()[0,o.slots]
 for i,(a,b) in enumerate(live):
  row=o.contact_rows[(0,int(a),int(b))]
  if not np.array_equal(row.support,inputs[i,4:8]):changed_live[0]+=1
 after=o.contact.history.state.numpy();plane=o.plane.data.state.numpy()
 np.testing.assert_array_equal(after[:,:,3:7],before['mesh'][:,:,3:7])
 np.testing.assert_array_equal(plane[:,:,3:,:],before['plane'][:,:,3:,:])
 checks[0]+=1
 assert o.linesearch is None
 assert after.dtype==plane.dtype==np.float32
 assert o.candidate.dtype==o.contact_force.dtype==np.float32
 assert all(row.multipliers.dtype==row.omega.dtype==row.frame.dtype==np.float32 for row in o.contact_rows.values())
o.finish_outer=check_finish
for _ in range(40):
 old_rows=o.contact_rows.copy()
 pinned.clear();outer_in_frame[0]=0
 s.step()
 assert outer_in_frame[0]==5
 assert all(key not in old_rows or row is not old_rows[key] for key,row in o.contact_rows.items())
assert changed_live[0]>0 and late_births[0]>0 and retained_absent[0]>0
assert checks[0]==200 and len(o.contact_rows)>0
assert all(row[3] == float(np.float32(.01)) for row in o.metrics)
try:s.enable_graph()
except ValueError:pass
else:raise AssertionError('reference must reject capture')
coupled.contact_newton = newton
assert continuations[0] > 0
s.reset()
assert not s.solvers[0].contact_rows and not s.solvers[0].metrics
pinned.clear()
s.step()
assert len(s.solvers[0].metrics)==5
print('PASS: pinned rows across real geometry changes, new intra-frame contacts, per-step refresh, 200 native metadata writes, FP32, capture rejection and reset',changed_live[0],late_births[0],retained_absent[0])
