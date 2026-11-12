"""Application-only central first grasp; unchanged native contact physics."""
from dataclasses import replace
import numpy as np
from franka_state_controller import SecondFoldController, Settings


class CenterHoldController(SecondFoldController):
    lift_height = .30
    lift_seconds = 2.0
    hold_seconds = 3.0

    def __init__(self, model, meta, reference, dt):
        super().__init__(model, meta, reference, dt,
                         settings=replace(Settings(), start_frame=0, tip_margin=0.,
                                          entry_contact_margin=model.contact.radius))
        rest = np.asarray(model.rest)[:model.soft_vertex_count]
        center = (rest.min(0)+rest.max(0))/2
        self.patch_ids = np.argsort(np.linalg.norm(rest-center, axis=1))[:9]
        self.center_rest = center.copy()

    def select_patch(self, q):
        # Keep the requested center identities, rather than search toward an edge.
        self.aim_offset = np.zeros(3)
        self.last_patch = None
        self.selection = dict(selected_ids=self.patch_ids.tolist(),
                              rest_center_m=self.center_rest.tolist(),
                              center_m=np.asarray(q)[self.patch_ids].mean(0).tolist())

    def transition(self, state, frame, obs):
        if state == 'transfer':
            state = 'lift'
            self.destination = self.start + np.array([0., 0., self.lift_height])
        super().transition(state, frame, obs)

    def step(self, frame, q, poses):
        if self.state not in ('lift', 'hold'):
            return super().step(frame, q, poses)
        o = self.observe(q, poses)
        s = self.settings
        self.age += 1
        error = float(np.linalg.norm(o['hand']-self.command))
        if self.state == 'lift':
            self.progress = min(1., self.age*self.dt/self.lift_seconds)
            t = self.progress
            self.command = self.start + (t*t*(3-2*t))*(self.destination-self.start)
            if self.progress >= 1:
                self.transition('hold', frame, o)
        elif self.age*self.dt >= self.hold_seconds:
            self.transition('done', frame, o)
        self.bias = np.clip(self.bias+s.hand_integral_gain*self.dt*(self.command-o['hand']),
                            -s.hand_integral_limit, s.hand_integral_limit)
        self.observations.append(dict(frame=frame,state=self.state,covered=o['covered'],
            aperture_m=o['aperture'],hand_error_m=error,patch_center_m=o['center'].tolist(),
            target_m=self.command.tolist(),tracking_bias_m=self.bias.tolist(),
            opening_target_m=self.opening,progress=self.progress))
        return self.ik()

    def export(self, out):
        import json
        super().export(out)
        path=out/'state-controller.json'
        data=json.loads(path.read_text())
        data['experiment']=dict(kind='center_lift_hold',lift_height_m=self.lift_height,
            lift_seconds=self.lift_seconds,hold_seconds=self.hold_seconds,
            center_rest_m=self.center_rest.tolist())
        path.write_text(json.dumps(data,indent=2))
