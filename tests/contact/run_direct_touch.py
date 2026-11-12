"""Full direct solver with measured bilateral finger/cloth contact before lift."""
import argparse,json
from pathlib import Path
import numpy as np
import run_franka_gpu as runner
import franka_center_hold as center
from run_direct_contact import DirectSolve

class ContactReadout:
    def __init__(self,s,model):
        self.latest={8:dict(count=0,normal=0.),9:dict(count=0,normal=0.)};self.samples=[];self.outer=0
        self.s=s;self.body=np.asarray(model.data.vertex_body);h=s.contact.history
        prepare,finish=s.prepare_outer,s.finish_outer
        def prep(first):
            prepare(first);self.outer+=1
            if self.outer%5==0:
                n=int(s.integration.status.numpy()[0,1]);self.slots=h.rows.numpy()[0,:n];self.slots=self.slots[self.slots>=0].copy()
        def done():
            finish()
            if self.outer%5:return
            slots=self.slots;inp=s.contact.inputs.numpy()[0,slots];state=h.state.numpy()[0,slots];data=h.data.numpy()[0][:,slots].T;q=s.integration.anchor.numpy()[0]
            ids=inp[:,:4].copy().view(np.int32);weights=inp[:,4:8];valid=(ids>=0)&(weights!=0);safe=np.maximum(ids,0);owners=self.body[safe]
            soft=np.any(valid&(owners<0),axis=1);rel=np.sum(q[safe]*weights[:,:,None],axis=1);gap=np.sum(rel*state[:,4:7],axis=1)-data[:,15];fn=np.sum(state[:,:3]*state[:,4:7],axis=1)
            result={}
            for b in [8,9]:
                mask=soft&np.any(valid&(owners==b),axis=1);loaded=mask&(fn>1e-6)&(gap<=.00005)
                result[b]=dict(count=int(loaded.sum()),normal=float(np.sum(fn[loaded])),all_rows=int(mask.sum()),min_gap_mm=float(np.min(gap[mask])*1000) if mask.any() else None)
            self.latest=result;self.samples.append(dict(frame=self.outer//5,contacts=result))
        s.prepare_outer,s.finish_outer=prep,done
    def both(self):return all(self.latest[b]['count']>0 for b in [8,9])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);ap.add_argument('--frames',type=int,default=2400);ap.add_argument('--disabled',action='store_true');ap.add_argument('--trace',action='store_true');ap.add_argument('--native-pcg',action='store_true');a=ap.parse_args();setup=runner.setup;holders=[];readouts=[];controllers=[];Original=center.CenterHoldController
    class Touch(Original):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs);self.extra=0.;self.touch_stable=0;self.trace=[];controllers.append(self)
        def desired_grab(self,point):
            if self.state=='descend' and readouts[0].both():
                return self.command.copy()
            target=super().desired_grab(point);target[2]-=self.extra;return target
        def step(self,frame,q,poses):
            both=readouts[0].both();self.touch_stable=self.touch_stable+1 if both else 0
            if self.state=='descend':
                nominal=Original.desired_grab(self,q[self.patch_ids].mean(0)+self.aim_offset)
                if not both and np.linalg.norm(poses[7,:3]-nominal)<.003:
                    self.extra=min(.003,self.extra+.005*self.dt)
                # Contact is the arrival condition. Do not require reaching a
                # commanded point below the position now blocked by contact.
                if self.touch_stable>=3:
                    self.transition('close',frame,self.observe(q,poses))
            if self.state=='close' and not both and self.extra<.003:
                dz=min(.005*self.dt,.003-self.extra);self.extra+=dz;self.command[2]-=dz
            out=super().step(frame,q,poses)
            self.trace.append(dict(frame=frame,extra_down_m=self.extra,bilateral=both,stable=self.touch_stable,contacts=readouts[0].latest))
            return out
        def transition(self,state,frame,obs):
            if state in ('close','transfer') and self.touch_stable<3:return
            return super().transition(state,frame,obs)
    def wrapped(frames):
        result=setup(frames)
        if not a.native_pcg:holders.append(DirectSolve(result[3].solvers[0],a.output,audit_counts=(1300,1331,1345,1400,1500,1645,1750) if a.trace else ()))
        readouts.append(ContactReadout(result[3].solvers[0],result[0]));return result
    runner.setup=wrapped
    if not a.disabled:center.CenterHoldController=Touch
    try:runner.run(a.output,a.frames,center_hold=True,motion_only=True,contact_trace=a.trace,trace_window=(260,min(360,a.frames)))
    finally:
        if holders:holders[0].export()
        if a.output.exists():
            (a.output/'contact-readout.json').write_text(json.dumps(readouts[0].samples,indent=2))
            if controllers:(a.output/'touch-controller.json').write_text(json.dumps(controllers[0].trace,indent=2))
            (a.output/'experiment.json').write_text(json.dumps(dict(mode='native RF-PCG' if a.native_pcg else 'full direct solve',outer=5,PCG_used=a.native_pcg,RF_used=a.native_pcg,inner=10 if a.native_pcg else None,controller_touch=not a.disabled,extra_down_limit_m=.003,approach_contact_speed_m_s=.005,normal_threshold_N=1e-6,accepted_gap_threshold_m=.00005),indent=2))
if __name__=='__main__':main()
