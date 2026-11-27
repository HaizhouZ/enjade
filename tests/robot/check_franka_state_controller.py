"""Observed grip entry and continuous transport, with coverage as a diagnostic."""
from pathlib import Path
import sys, unittest
import numpy as np
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'tests/contact')]
from franka_state_controller import SecondFoldController, Settings
from franka_center_hold import CenterHoldController


def controller(state='transfer'):
    c=SecondFoldController.__new__(SecondFoldController)
    c.settings=Settings();c.dt=1/120;c.patch_ids=np.arange(3);c.last_patch=None
    c.stable=c.age=0;c.progress=0.;c.events=[];c.observations=[];c.failure=None;c.state=state
    c.command=np.zeros(3);c.bias=np.zeros(3);c.opening=.0003;c.start=np.zeros(3);c.destination=np.array([.1,0,0])
    c.receiving_ids=np.arange(3);c.ik=lambda:np.zeros(9)
    return c


class StateControllerChecks(unittest.TestCase):
    def test_pad_interior_excludes_tip_and_outside(self):
        c=controller();p=np.zeros((10,12));p[:,3:]=np.eye(3).reshape(-1);p[9,1]=-.002
        q=np.array([[-.003,-.001,.041],[0,-.001,.041],[.003,-.001,.041]])
        self.assertEqual(c.observe(q,p)['covered'],3)
        q[:,2]=.054
        self.assertEqual(c.observe(q,p)['covered'],0)
        q[:,2]=.041;q[:,0]=.02
        self.assertEqual(c.observe(q,p)['covered'],0)

    def test_stability_requires_consecutive_observations(self):
        c=controller()
        for _ in range(5):self.assertFalse(c.gate(True))
        self.assertFalse(c.gate(False))
        for _ in range(5):self.assertFalse(c.gate(True))
        self.assertTrue(c.gate(True))

    def test_center_entry_includes_only_tip_contact_radius(self):
        c=controller();c.settings=replace(c.settings,tip_margin=0.,entry_contact_margin=.0005)
        p=np.zeros((10,12));p[:,3:]=np.eye(3).reshape(-1);p[9,1]=-.002
        q=np.array([[-.003,-.001,.0548],[0,-.001,.0548],[.003,-.001,.0548]])
        self.assertEqual(c.observe(q,p)['covered'],3)
        q[:,2]=.0551
        self.assertEqual(c.observe(q,p)['covered'],0)

    def observation(self, covered, hand=None):
        return dict(covered=covered,hand=np.zeros(3) if hand is None else hand,
                    aperture=.002,center=np.zeros(3),local=np.zeros((3,3)),speed=0.)

    def test_selected_patch_coverage_loss_does_not_stop_transport(self):
        c=controller();c.observe=lambda q,p:self.observation(0)
        for f in range(round(c.settings.transfer_seconds/c.dt)):
            previous=c.progress
            c.step(f,np.zeros((3,3)),None)
            self.assertGreater(c.progress,previous)
        self.assertEqual(c.state,'place');self.assertIsNone(c.failure)
        self.assertTrue(all(row['covered']==0 for row in c.observations))

    def test_tracking_error_and_single_vertex_do_not_pause_transport(self):
        c=controller();c.observe=lambda q,p:self.observation(1,np.array([.02,0,0]))
        positions=[]
        for f in range(round(c.settings.transfer_seconds/c.dt)):
            previous=c.progress;c.step(f,np.zeros((3,3)),None)
            self.assertGreater(c.progress,previous)
            positions.append(c.command.copy())
        self.assertEqual(c.state,'place')
        np.testing.assert_allclose(c.command,c.destination,atol=1e-12)
        delta=np.diff(np.vstack([c.start,positions]),axis=0)
        # Smooth entry/exit despite a persistent 20mm tracking error.
        self.assertLess(np.linalg.norm(delta[0]),1e-5)
        self.assertLess(np.linalg.norm(delta[-1]),1e-5)
        self.assertTrue((delta[:,0]>0).all())

    def test_close_requires_actual_aperture_and_coverage(self):
        for covered,aperture in ((3,.04),(0,.002)):
            c=controller('close');o=self.observation(covered);o['aperture']=aperture
            c.observe=lambda q,p:o
            for f in range(20):c.step(f,np.zeros((3,3)),None)
            self.assertEqual(c.state,'close')

    def test_observed_closure_starts_transport_without_probe_or_settling(self):
        c=controller('close');c.observe=lambda q,p:self.observation(3)
        c.desired_grab=lambda center:np.array([.1,0,.01])
        c.step(0,np.zeros((3,3)),None)
        self.assertEqual(c.state,'transfer')
        self.assertEqual(c.events[0]['previous'],'close')
        self.assertEqual(c.progress,0.)
        np.testing.assert_array_equal(c.destination,[.1,0,.01])

    def test_placement_releases_on_hand_arrival_without_waiting_for_cloth(self):
        c=controller('place');c.command=c.destination.copy()
        o=self.observation(0,c.destination.copy());o['center']=np.array([.2,.2,.02])
        c.observe=lambda q,p:o
        for f in range(5):
            c.step(f,np.zeros((3,3)),None)
            self.assertEqual(c.state,'place')
        c.step(5,np.zeros((3,3)),None)
        self.assertEqual(c.state,'release')

    def test_placement_does_not_release_before_hand_arrives(self):
        c=controller('place');c.observe=lambda q,p:self.observation(3)
        for f in range(20):c.step(f,np.zeros((3,3)),None)
        self.assertEqual(c.state,'place')

    def test_opening_then_retreat_requires_actual_open_fingers(self):
        c=controller('release');c.opening=c.settings.open_target
        o=self.observation(0);c.observe=lambda q,p:o
        for f in range(10):c.step(f,np.zeros((3,3)),None)
        self.assertEqual(c.state,'release')
        o['aperture']=.05
        for f in range(6):c.step(10+f,np.zeros((3,3)),None)
        self.assertEqual(c.state,'retreat')
        np.testing.assert_allclose(c.retreat,c.command+[0,0,.12])
        c.step(16,np.zeros((3,3)),None)
        self.assertGreater(c.command[2],0.)

    def test_release_and_retreat_correct_persistent_tracking_bias(self):
        c=controller('release');c.opening=c.settings.open_target
        c.bias=np.array([-.0066467,-.0048165,-.0054903])
        hand=c.command+c.bias
        o=self.observation(0,hand.copy());o['aperture']=.05
        c.observe=lambda q,p:o
        initial=np.linalg.norm(c.bias)
        for frame in range(480):
            # Ideal tracking of the previous biased IK target leaves the
            # physical hand short until feedback cancels the stale bias.
            o['hand']=hand.copy()
            c.step(frame,np.zeros((3,3)),None)
            hand=c.command+c.bias
            if c.state=='done':break
        self.assertEqual(c.state,'done')
        self.assertIsNone(c.failure)
        self.assertLess(np.linalg.norm(hand-c.retreat),c.settings.hand_tolerance)
        self.assertLess(np.linalg.norm(c.bias),initial)
        self.assertTrue(any(row['state']=='retreat' for row in c.observations))

    def test_release_bias_updates_toward_physical_target(self):
        c=controller('release');c.bias=np.array([-.008,0,0])
        o=self.observation(0,c.command+c.bias);c.observe=lambda q,p:o
        c.step(0,np.zeros((3,3)),None)
        self.assertGreater(c.bias[0],-.008)
        self.assertLessEqual(np.max(np.abs(c.bias)),c.settings.hand_integral_limit)

    def test_center_lift_then_hold_does_not_follow_cloth_or_open(self):
        c=CenterHoldController.__new__(CenterHoldController)
        c.__dict__.update(controller('close').__dict__)
        o=self.observation(3);c.observe=lambda q,p:o
        c.transition('transfer',0,o)
        self.assertEqual(c.state,'lift')
        np.testing.assert_allclose(c.destination,[0,0,.3])
        o['covered']=0
        for f in range(240):c.step(f,np.zeros((3,3)),None)
        self.assertEqual(c.state,'hold')
        np.testing.assert_allclose(c.command,[0,0,.3])
        for f in range(359):c.step(240+f,np.zeros((3,3)),None)
        self.assertEqual(c.state,'hold')
        c.step(599,np.zeros((3,3)),None)
        self.assertEqual(c.state,'done')
        np.testing.assert_allclose(c.command,[0,0,.3])
        self.assertEqual(c.opening,c.settings.closed_target)

if __name__=='__main__':unittest.main()
