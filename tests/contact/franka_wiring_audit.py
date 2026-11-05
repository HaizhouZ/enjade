"""Read-only frozen-input audit; never publishes candidate coefficients or forces."""
import json
import numpy as np
from franka_contact_factor import TRI


class WiringAudit:
    def __init__(self, adapter, output):
        self.adapter,self.output=adapter,output
        self.records=[]
        self.pending=None
        solver=adapter.solver
        self.solve=solver.pcg.solve
        solver.pcg.solve=self.before_solve
        solver.contact_recovery.calls=(self.before_recovery,*solver.contact_recovery.calls,self.after_recovery)
        solver.dual_calls+=(self.after_finish,)

    def before_solve(self):
        a=self.adapter
        frame=a.outer//5+1
        self.pending=None
        if a.outer%5==0 and frame in (150,180,210,240,300,330,800,840,870,900,930,960):
            cases={}
            for zero in (False,True):
                a.zero_birth=zero
                a.capture()
                st=a.state;n=st['prior'][:,4:7]
                f=st['f'];fn=np.sum(f*n,axis=1);ft=f-n*fn[:,None]
                excess=np.maximum(np.linalg.norm(ft,axis=1)-a.friction*np.maximum(fn,0),0)
                cases['zero' if zero else 'history']=dict(rows=len(f),cone_excess_rows=int(np.count_nonzero(excess>1e-5)),cone_excess_max_N=float(excess.max(initial=0)))
            slots=a.state['slots'];m=len(slots)
            rows=a.solver.contact.inputs.numpy()[0,slots].copy()
            st=a.state
            self.pending=dict(frame=frame,slots=slots,J=st['J'][:3*m],normal=st['prior'][:m,4:7].copy(),mu=a.friction[:m].copy(),rows=rows,cases=cases)
            np.savez_compressed(self.output/f'rows-{frame:04d}.npz',native_rows=rows,candidate_force=st['f'],candidate_H=st['h'],prior=st['prior'],mu=a.friction)
        self.solve()

    def before_recovery(self):
        if self.pending is None:return
        p=self.pending;a=self.adapter
        dx=a.data.displacement.numpy().reshape(-1)
        step=np.asarray(p['J']@dx).reshape(-1,3)
        f=p['rows'][:,8:11]-np.einsum('mij,mj->mi',p['rows'][:,11:17][:,TRI],step)
        n=p['normal'];raw=np.sum(f*n,axis=1);fn=np.maximum(raw,0)
        ft=f-n*raw[:,None]
        ft*=np.minimum(1,p['mu']*fn/np.maximum(np.linalg.norm(ft,axis=1),np.float32(1e-30)))[:,None]
        p['expected']=n*fn[:,None]+ft
        p['alpha']=float(a.solver.linesearch.stats.numpy()[0,0])

    def after_recovery(self):
        if self.pending is None:return
        p=self.pending
        p['actual']=self.adapter.solver.contact.inputs.numpy()[0,p['slots'],17:20].copy()

    def after_finish(self):
        if self.pending is None:return
        p=self.pending
        history=self.adapter.solver.contact.history.state.numpy()[0,p['slots'],:3]
        error=float(abs(p['actual']-p['expected']).max(initial=0))
        self.records.append(dict(frame=p['frame'],cases=p['cases'],alpha=p['alpha'],native_linear_recovery_max_error_N=error,native_history_vs_recovered_max_error_N=float(abs(history-p['actual']).max(initial=0)),force_scale_N=float(abs(p['actual']).max(initial=0))))

    def save(self):
        (self.output/'wiring-audit.json').write_text(json.dumps(self.records,indent=2))
