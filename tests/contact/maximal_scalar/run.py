"""Run the isolated scalar ABD acceptance through the original Franka frame graph."""
import argparse
import ctypes as C
from functools import partial
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import run_franka_gpu as fr
from check_maximal_scalar_dat import read, weights, joint_rows, errors, FR
from franka_shared_simplex import SharedSimplex, P
from evidence import ExperimentRecord

ROOT = fr.ROOT


class Extra(C.Structure):
    _fields_ = [(s,P) for s in ('qa','qt','displacement','softmass','native_caps','inertia','frame_data',
                                'parents','caps_cost','raw','bound','soft','ids','rows','status')] + [
                                    ('stride',C.c_int),('ns',C.c_int)]


class Scalar:
    def __init__(self,j,m,library, *, historical_endpoint=False, metadata=None, uniform_solver=None):
        self.solver = uniform_solver if uniform_solver is not None else SharedSimplex(j,library)
        self.j = j
        ns = j.soft_count
        meta = metadata if metadata is not None else json.loads(str(read(fr.SOURCE/'model.npz')['metadata']))
        moments,frames,parents = [],[],[]
        for body in meta['bodies']:
            inertia=np.asarray(body['inertia'])
            moments.append(np.r_[body['mass'],(inertia.trace()/2*np.eye(3)-inertia).ravel()])
        for c,joint in enumerate(meta['joints'],1):
            assert joint['child']==c and (joint['kind']=='prismatic')==(c>=8)
            parents.append(joint['parent'])
            f = []
            for side in ('parent','child'):
                u = Rotation.from_quat(np.roll(joint[side+'_quaternion'],-1)).as_matrix()
                f.extend(np.r_[joint[side+'_position'],u.T.ravel()])
            frames.append(f)
        self.tables = [fr.gpu.tensor(x) for x in (m.data.particle_mass[:ns],np.asarray(moments),
                                                  np.asarray(frames),np.asarray(parents,np.int32))]
        # The existing caps pointer addresses a contiguous [soft caps, all costs] buffer.
        self.caps_cost = fr.gpu.empty(2*ns+9)
        if uniform_solver is None:
            self.solver.q.caps = self.caps_cost.data_ptr()
        mass,inertia,frame,parent=self.tables
        self.data = Extra(*(t.data_ptr() for t in (j.rigid.anchor,j.rigid.trial,j.integration.displacement,
                     mass,j.iteration.Caps,inertia,frame,parent,self.caps_cost,j.Raw,j.Bound,j.Soft,
                     j.SoftId,j.Rows,j.integration.status)),j.Raw.shape[-1],ns)
        self.lib=C.CDLL(str(library)) if uniform_solver is not None else self.solver.lib
        self.lib.path_only.argtypes=[P]*5
        self.lib.append_scalar.argtypes=[Extra,P]
        self.append_rows = partial(self.lib.append_scalar, self.data)
        if historical_endpoint:
            self.selection = fr.gpu.tensor(np.array([(1 << len(m.joints)) - 1], dtype=np.int32))
            self.lib.append_selected_scalar.argtypes = [Extra, P, P]
            self.append_rows = partial(self.lib.append_selected_scalar, self.data, self.selection.data_ptr())
        self.path_args=[t.data_ptr() for t in (j.Path,j.Rows,j.rigid.anchor,j.rigid.trial)]
        assert j.Path.strides[-3:] == (108,12,1) and j.integration.displacement.strides[-2:]==(3,1)
        j.call_path=self.path
        j.solve=self.solve

    def path(self):
        if self.lib.path_only(*self.path_args,int(fr.gpu.current_stream().cuda_stream)):
            raise RuntimeError('Scalar ABD path launch failed')

    def assemble(self):
        if self.append_rows(int(fr.gpu.current_stream().cuda_stream)):
            raise RuntimeError('Scalar joint row assembly failed')

    def solve(self):
        self.assemble()
        self.solver.solve()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--frozen',type=Path)
    parser.add_argument('--control',action='store_true')
    parser.add_argument('--velocity',action='store_true')
    parser.add_argument('--audit-two-folds', action='store_true',
                        help='Run the selected grasp audit through the original second-fold planner')
    parser.add_argument('--audit-spatial-early', choices=('prediction', 'corrections', 'both', 'refit-only'),
                        help='Use spatial alpha for the selected early accepts in the matched grasp audit')
    parser.add_argument('--trace-audit-accepts', action='store_true', help='Save individual DAT inputs and outputs during the grasp audit')
    parser.add_argument('--audit-window-stage', choices=('all','prediction','corrections'), default='all')
    parser.add_argument('--audit-window-price', choices=('alpha','both-price','rigid-alpha-in-mm','cloth-alpha-in-mm','alpha-in-mm'), default='alpha')
    parser.add_argument('--audit-pad-window', choices=('alpha', 'alpha-corrections', 'mm'),
                        help='Read active pad features and proposals on the matched frames 86..96')
    parser.add_argument('--audit-price-shadow', nargs='?', const='both-price', choices=('alpha','both-price'),
                        help='Compare absolute pricing on the exact same live trial in unit and millimetre coordinates')
    parser.add_argument('--audit-alpha-window', type=int, nargs=2, metavar=('START','END'),
                        help='Use native alpha on this inclusive frame interval within the full-dual pricing audit')
    parser.add_argument('--audit-grasp-early', choices=('alpha', 'mm', 'cloth-price', 'rigid-price', 'both-price', 'cloth-mm', 'rigid-mm', 'rounded-mm', 'snap-mm'),
                        help='Objective of the spatial dual before any final override; ordinary uses it for all six calls')
    parser.add_argument('--audit-grasp-final', choices=('alpha', 'mm', 'ordinary'),
                        help='Trace the first 300 frames with the indicated last acceptance')
    parser.add_argument('--include-jacobi-hybrid', action='store_true',
                        help='Pair Jacobi DAT intermediate accepts with either final dual objective')
    parser.add_argument('--trace-right-closure', action='store_true', help='Trace pad friction and cloth transport during closure')
    parser.add_argument('--left-response-check', choices=('keep','omit','omit-z','only-z','omit-force','omit-stiffness'), help='Test left-pad mesh support at frames 93..96 during the price audit')
    parser.add_argument('--crossing-rhs', choices=('keep','membrane','bend','plane','plane-xy','plane-z','plane-84-xy','mesh','inertia'), help='Remove one cloth RHS term only from the first PCG direction of frame 98')
    parser.add_argument('--replay-closure-controls', type=Path, help='Apply the recorded nine joint commands from frames 90 through 105 after native control')
    parser.add_argument('--trace-price-mechanism', action='store_true', help='Record objective and accepted components of the pulse, through frame 105')
    parser.add_argument('--closure-price-pulse', choices=('mm','alpha','cloth-mm','rigid-mm'), help='Use this price for just the first frame after the specified switch, then restore the original')
    parser.add_argument('--switch-closure-after', type=int, help='Switch only spatial pricing after this committed frame')
    parser.add_argument('--trace-left-closure', action='store_true', help='Record left pad/cloth contact normals and the six closure proposals')
    parser.add_argument('--from-start-grasp', choices=('mm','alpha','jacobi-mm','jacobi-alpha'),
                        help='Run this acceptance route from the initial scene through first transport')
    parser.add_argument('--compare-grasp-slip', choices=('alpha','mm','mm-to-alpha'),
                        help='Start paired transport replays from a tilted grasp acquired with this objective')
    parser.add_argument('--tilted-mm-first-grasp', nargs='?', const='unit', choices=('unit','mm'),
                        help='Replay the first grasp with prescribed wrist tilt and the mm objective; choose unit or raw mm coordinates')
    parser.add_argument('--timed-two-fold', action='store_true',
                        help='Run the Franka timed compliant controller, maximal/point DAT and final dual')
    parser.add_argument('--fem-dominance', action='store_true', help='Prune dominated cloth endpoint rows before the spatial simplex solve')
    parser.add_argument('--spatial-library',type=Path,help='Spatial simplex library to load and record for a velocity run')
    parser.add_argument('--trace-trial-frame',type=int,help='Capture each DAT trial and candidate set in the specified replay frame')
    gap=parser.add_mutually_exclusive_group()
    gap.add_argument('--surface-gap',action='store_true',help='Use true surface gaps and replan fold two from frame 600')
    gap.add_argument('--surface-gap-motion',type=Path,help='Replay a complete position-controlled fold archive with true surface gaps')
    parser.add_argument('--cloth-fb-kernels', type=Path, metavar='DIR',
                        help='Use the recorded 0.5 mm cloth and 0 mm rigid FB kernels (any.so and recovery.so)')
    parser.add_argument('--scalar-slide',action='store_true',help='Use the original transverse bound for tied rigid factors')
    parser.add_argument('--tie-cloth',action='store_true',help='Compare one physical factor per cloth point')
    parser.add_argument('--tie-rigid',action='store_true',help='Compare a single shared ratio per body in the same LP')
    parser.add_argument('--frames',type=int,default=1260)
    parser.add_argument('--trace-table-wrench',action='store_true',help='Measure the direct-effort joint and contact wrenches during closure')
    parser.add_argument('--support-settle-frames', type=int, default=0, help='Additional dwell before closing in the short bilateral grasp check')
    parser.add_argument('--feedback-support-window', action='store_true', help='Recompute the compliant controller feedback after the verified solver-budget branch')
    parser.add_argument('--record-support-input', action='store_true', help='Save the committed state history and drive commands for solver accuracy replay')
    parser.add_argument('--replay-support-input', type=Path, help='Recorded native grasp input for an open-loop accuracy check')
    parser.add_argument('--support-window', nargs=4, type=int, metavar=('FIRST','LAST','OUTER','INNER'))
    parser.add_argument('--bare-table', choices=('close','hold','fixed-close','fixed-hold'), help='Settle the two open fingers on a bare table before closing or holding')
    parser.add_argument('--compliant-wrist', action='store_true', help='Use wrist heave and tilt compliance for the bilateral position controller')
    parser.add_argument('--bilateral-support', action='store_true', help='Adjust grasp position targets from the two vertical support reactions')
    parser.add_argument('--right-support-n',type=float,help='Regulate the right finger support in the roll experiment')
    parser.add_argument('--table-force-roll', action='store_true', help='Use left floor load to command world-x wrist tilt during closure')
    parser.add_argument('--table-force-effort', action='store_true', help='Apply the vertical wrench at the left leading edge')
    parser.add_argument('--table-force-n', type=float, help='Left finger table-normal force during closure; zero replays the control')
    parser.add_argument('--clearance-case', choices=('native','cloth-aside','cloth-aside-raised-arm','hold-before-crossing','smaller-mesh-radius','smaller-plane-radius'))
    parser.add_argument('--finger-pulse-n', type=float, help='One frame of extra inward effort after the verified prefix')
    parser.add_argument('--finger-preload-n', type=float, default=0.0,
                        help='Extra PD effort per finger at full closure in the complete spatial fold')
    parser.add_argument('--trace-first-grasp',type=Path,metavar='TRAJECTORY')
    parser.add_argument('--switch-grasp-at', type=int, metavar='FRAME')
    parser.add_argument('--scalar-prefix', action='store_true')
    parser.add_argument('--prefix-reference', type=Path, metavar='TRAJECTORY')
    parser.add_argument('--dat-row-replay', type=int, choices=range(-1,6), metavar='CALL',
                        help='Dump the native DAT rows (-1) or replace exactly one call by scalar from the same spatial prefix')
    parser.add_argument('--spatial-calls', nargs='*', type=int, choices=range(6),
                        help='Use spatial DAT at only these calls of the next frame, then resume scalar DAT')
    parser.add_argument('--trace-pads-until',type=int,metavar='FRAME',help='Record each outer of a first-grasp call crossover through this frame')
    parser.add_argument('--friction-pad', choices=('right','left'), default='right', help='Finger to change during the diagnostic friction window')
    parser.add_argument('--pad-friction-window', nargs=3, type=float, metavar=('FIRST','LAST','MU'))
    parser.add_argument('--edge-heights-from', type=Path, metavar='TRAJECTORY',
                        help='Copy only the outer two cloth rows in z after the recorded prefix, then replay')
    parser.add_argument('--edge-columns', choices=('all','near','far'), default='all',
                        help='Use columns 0..4, their complement, or all columns in the two free rows')
    parser.add_argument('--cloth-floor-delta', type=Path, help='Recorded change to the vertical cloth/table diagonal for one outer')
    parser.add_argument('--edge-audit', choices=('native','direct','direct4','holdz4','holdxy4','holdz2','settle','continue','raise4','swap-dat','cloth-floor2','cloth-floor4','unload-window','unload-frame','unload-control'), help='Audit the five assembled outer solves of the frame after the verified prefix')
    parser.add_argument('--direct-grasp', choices=('native','scalar','spatial','unclipped','unclipped-frame'), help='Replay the target frame with full sparse LU from outer 2; native is the matched control')
    parser.add_argument('--spatial-points',type=int,nargs='*',metavar='VERTEX',
        help='Limit the single spatial acceptance to these soft vertices, using the verified scalar publication elsewhere')
    parser.add_argument('--spatial-axis',choices=('all','x','y','none'),default='all',help='Use only this component of the selected point publication')
    parser.add_argument('--scalar-call-reference',type=Path,metavar='ACCEPTS')
    parser.add_argument('--omit-response-keys',type=Path,metavar='JSON',help='Diagnostic omission before native publication in one traced frame and outer')
    args=parser.parse_args()
    if sum(bool(v) for v in (args.crossing_rhs,args.replay_closure_controls,args.left_response_check))>1:
        parser.error('select one closure intervention')
    if (args.replay_closure_controls or args.crossing_rhs) and not args.trace_price_mechanism:
        parser.error('--replay-closure-controls requires a price mechanism capture')
    if args.left_response_check and not args.trace_price_mechanism:
        parser.error('--left-response-check requires a price mechanism capture')
    if args.trace_price_mechanism and not (args.closure_price_pulse and args.switch_closure_after==88):
        parser.error('Price mechanism capture requires a single price pulse after frame 88')
    if args.closure_price_pulse and args.switch_closure_after is None:
        parser.error('--closure-price-pulse needs --switch-closure-after')
    if args.switch_closure_after is not None and not (args.trace_right_closure and 80 <= args.switch_closure_after < 145):
        parser.error('--switch-closure-after requires a right closure trace and a committed frame in 80..144')
    if (args.trace_right_closure or args.trace_left_closure) and args.from_start_grasp not in ('alpha', 'mm'):
        parser.error('--trace-left-closure requires a from-start full dual run')
    if args.from_start_grasp:
        flags = ['--trace-left-closure'] if args.trace_left_closure else []
        if args.trace_right_closure:
            flags += ['--trace-right-closure']
        if args.switch_closure_after is not None:
            flags += ['--switch-closure-after', str(args.switch_closure_after)]
        if args.crossing_rhs:
            flags += ['--crossing-rhs', args.crossing_rhs]
        if args.replay_closure_controls:
            flags += ['--replay-closure-controls',str(args.replay_closure_controls)]
        if args.left_response_check:
            flags += ['--left-response-check',args.left_response_check]
        if args.trace_price_mechanism:
            flags += ['--trace-price-mechanism']
        if args.closure_price_pulse:
            flags += ['--closure-price-pulse', args.closure_price_pulse]
        if args != parser.parse_args(['--output', str(args.output), '--from-start-grasp', args.from_start_grasp, *flags]):
            parser.error('--from-start-grasp takes only the route and --output')
        args.tilted_mm_first_grasp = 'unit'
        args.include_jacobi_hybrid = args.from_start_grasp.startswith('jacobi-')
    if args.include_jacobi_hybrid and not (args.compare_grasp_slip or args.from_start_grasp):
        parser.error('--include-jacobi-hybrid requires --compare-grasp-slip')
    if args.compare_grasp_slip:
        flags = ['--include-jacobi-hybrid'] if args.include_jacobi_hybrid else []
        if args != parser.parse_args(['--output', str(args.output), '--compare-grasp-slip', args.compare_grasp_slip, *flags]):
            parser.error('--compare-grasp-slip takes an acquisition objective and --output')
        args.tilted_mm_first_grasp = 'unit'
    if args.tilted_mm_first_grasp:
        if not (args.compare_grasp_slip or args.from_start_grasp) and args != parser.parse_args(['--output', str(args.output), '--tilted-mm-first-grasp', args.tilted_mm_first_grasp]):
            parser.error('--tilted-mm-first-grasp takes only --output')
        args.velocity = args.surface_gap = True
        args.finger_preload_n = 2.
        args.cloth_fb_kernels = ROOT/'outputs/maximal-scalar-videos/body-joint-axis/cloth-offset-01/any-cloth'
        args.audit_grasp_final = 'ordinary'
        args.audit_grasp_early = 'both-price' if args.tilted_mm_first_grasp == 'unit' else 'mm'
        if args.compare_grasp_slip == 'alpha' or args.from_start_grasp in ('alpha', 'jacobi-alpha'):
            args.audit_grasp_early = 'alpha'
    if args.audit_alpha_window and not (args.audit_grasp_early and args.audit_grasp_final == 'ordinary'
            and not args.audit_two_folds and 1 <= args.audit_alpha_window[0] <= args.audit_alpha_window[1] <= 300):
        parser.error('Window requires a 300-frame full-dual audit')
    if args.audit_grasp_early and not (args.velocity and args.audit_grasp_final):
        parser.error('--audit-grasp-early needs a velocity grasp audit')
    if args.audit_two_folds and (not args.audit_grasp_final or args.trace_audit_accepts):
        parser.error('The full trajectory requires a grasp audit without prefix tracing')
    if args.audit_spatial_early and (args.audit_grasp_final not in ('alpha', 'mm') or args.velocity or args.trace_audit_accepts):
        parser.error('Early exchange uses the scalar setup with a specified final objective and no tracing')
    if args.trace_audit_accepts and args.audit_grasp_final not in ('alpha', 'mm'):
        parser.error('--trace-audit-accepts requires an explicit final objective')
    if args.audit_grasp_final and not (args.cloth_fb_kernels and args.surface_gap and args.finger_preload_n == 2
            and not args.timed_two_fold and not args.control and not args.frozen
            and (args.velocity or args.audit_grasp_final != 'ordinary')):
        parser.error('Grasp audit requires mixed FB, normal position control and 2 N feedforward')
    if args.timed_two_fold:
        defaults = parser.parse_args(['--output', str(args.output), '--timed-two-fold'])
        if args != defaults:
            parser.error('--timed-two-fold takes only --output; other options select different experiments')
        args.surface_gap = True
        args.finger_preload_n = 2.
        args.cloth_fb_kernels = ROOT/'outputs/maximal-scalar-videos/body-joint-axis/cloth-offset-01/any-cloth'

    if args.spatial_library and not args.velocity:
        parser.error("--spatial-library requires --velocity")
    if args.bare_table and not (args.compliant_wrist and args.bilateral_support and args.table_force_n and args.frames==180 and not (args.clearance_case or args.record_support_input or args.replay_support_input or args.support_settle_frames)):
        parser.error("Bare-table control uses the short bilateral compliant experiment")
    if (args.record_support_input or args.replay_support_input) and not (args.bilateral_support and args.compliant_wrist and args.frames==180 and args.table_force_n):
        parser.error("The support accuracy study requires the short compliant wrist experiment")
    if args.feedback_support_window and not args.replay_support_input:
        parser.error("Live feedback needs a verified support replay prefix")
    if bool(args.replay_support_input) != bool(args.support_window) or (args.record_support_input and args.replay_support_input):
        parser.error("Supply one recorded input together with its replay window")
    if args.compliant_wrist and not args.bilateral_support:
        parser.error("--compliant-wrist requires --bilateral-support")
    if args.support_settle_frames and (not args.bilateral_support or args.frames != 180 or not args.table_force_n or not 0 < args.support_settle_frames <= 600):
        parser.error('Extra settling requires the short bilateral grasp check')
    if args.bilateral_support and (args.table_force_n is None or args.table_force_effort or args.table_force_roll):
        parser.error("Bilateral support uses position targets and requires --table-force-n")
    if args.right_support_n is not None and (not args.table_force_roll or not np.isfinite(args.right_support_n) or args.right_support_n < 0):
        parser.error("The right support target requires the roll experiment and a nonnegative force")
    if args.table_force_roll and (args.table_force_n is None or args.table_force_effort):
        parser.error("Roll uses its own table-normal force loop")
    if args.trace_table_wrench and not (args.table_force_effort or args.table_force_roll):
        parser.error("The wrench trace requires direct effort or roll")
    if args.table_force_effort and args.table_force_n is None:
        parser.error("The vertical effort requires a table force setpoint")
    if args.table_force_n is not None and (not np.isfinite(args.table_force_n) or args.table_force_n<0 or
            not args.velocity or args.frames not in (180,1260) or args.finger_preload_n or args.switch_grasp_at
            or args.trace_first_grasp or args.clearance_case or args.tie_cloth or args.tie_rigid):
        parser.error('Table force uses the zero-preload spatial run of 180 or 1260 frames')
    if args.clearance_case and (not args.velocity or args.frames != 150 or args.switch_grasp_at
                                or args.trace_first_grasp or args.finger_preload_n):
        parser.error('The floor clearance diagnostic uses --velocity --frames 150 without preload')
    if args.finger_pulse_n is not None and (
        not np.isfinite(args.finger_pulse_n) or args.finger_pulse_n < 0 or args.scalar_prefix
        or not args.switch_grasp_at or args.finger_preload_n or args.edge_audit or args.direct_grasp
        or args.edge_heights_from or args.dat_row_replay is not None or args.spatial_calls is not None
    ):
        parser.error('The finger pulse requires a plain spatial prefix and nonnegative inward effort')
    if not np.isfinite(args.finger_preload_n) or args.finger_preload_n < 0:
        parser.error('Finger preload must be finite and nonnegative')
    if args.finger_preload_n and (args.frozen or args.control or args.frames != 1260
                                 or args.switch_grasp_at or args.trace_first_grasp):
        parser.error('Finger preload requires a complete scalar or spatial fold')
    if args.dat_row_replay is not None and (not args.switch_grasp_at or args.scalar_prefix or args.edge_audit or args.spatial_calls is not None or args.direct_grasp or args.edge_heights_from):
        parser.error('Row replay requires an unmodified spatial prefix')
    if args.friction_pad == 'left' and not args.pad_friction_window:
        parser.error('Finger selection requires a diagnostic friction window')
    if args.pad_friction_window:
        start, stop, mu = args.pad_friction_window
        if not (args.trace_first_grasp and args.trace_pads_until and start.is_integer() and stop.is_integer()
                and 89 <= start <= stop <= args.trace_pads_until and np.isfinite(mu) and mu >= 0):
            parser.error('Pad friction requires a window within the natural pad trace and a nonnegative coefficient')
    if bool(args.cloth_floor_delta) != (args.edge_audit in ('cloth-floor2','cloth-floor4')):
        parser.error('A cloth/table audit requires its recorded diagonal change')
    if args.edge_columns != 'all' and not args.edge_heights_from:
        parser.error('Column selection requires a height donor')
    if args.edge_heights_from and (not args.switch_grasp_at or args.spatial_calls is not None or args.edge_audit or args.direct_grasp):
        parser.error('Edge height replay needs one verified, uninterrupted prefix')
    if args.edge_audit and not (args.switch_grasp_at and args.spatial_calls is None and not args.direct_grasp):
        parser.error("Edge audit needs one verified prefix")
    if args.direct_grasp and not (args.scalar_prefix and args.switch_grasp_at == 88 and args.velocity and args.spatial_calls is None):
        parser.error('--direct-grasp requires the scalar velocity prefix through frame 88')
    if args.omit_response_keys and not args.trace_pads_until:
        parser.error("--omit-response-keys requires --trace-pads-until")
    if args.spatial_axis!="all" and args.spatial_points is None:
        parser.error("--spatial-axis requires --spatial-points")
    if (args.spatial_points is None) != (args.scalar_call_reference is None) or (
        args.spatial_points is not None and (args.spatial_calls is None or len(args.spatial_calls)!=1)):
        parser.error("--spatial-points requires one --spatial-calls index and --scalar-call-reference")
    if args.trace_pads_until is not None and not args.trace_first_grasp and (args.spatial_calls is None or not args.switch_grasp_at
            or not args.switch_grasp_at < args.trace_pads_until < 420):
        parser.error("--trace-pads-until requires a call crossover and an end frame before 420")
    if args.spatial_calls is not None and not (args.switch_grasp_at and args.scalar_prefix):
        parser.error("--spatial-calls needs a scalar prefix and a switch frame")
    if args.switch_grasp_at is not None:
        if not (args.velocity and 0 < args.switch_grasp_at < 420 and args.prefix_reference
                and not (args.trace_first_grasp or args.tie_cloth or args.tie_rigid)):
            parser.error("Grasp crossover needs --velocity, a frame in 1..419 and its --prefix-reference")
    elif args.scalar_prefix or args.prefix_reference:
        parser.error("Prefix options require --switch-grasp-at")
    if args.fem_dominance and (not args.velocity or args.tie_rigid or args.tie_cloth or args.switch_grasp_at is not None):
        parser.error("--fem-dominance requires the untied live velocity path")
    if args.scalar_slide and not args.tie_rigid:
        parser.error("--scalar-slide requires --tie-rigid")
    if (args.tie_rigid or args.tie_cloth) and not args.velocity:
        parser.error("Tied factor comparisons require --velocity")
    if args.trace_first_grasp and args.trace_pads_until is not None and not 89 <= args.trace_pads_until < 420:
        parser.error('Natural pad trace ends between frames 89 and 419')
    if args.trace_first_grasp and not args.velocity:
        parser.error("--trace-first-grasp requires --velocity")
    if args.velocity and (args.frozen or args.control):
        parser.error("--velocity runs its own live solver")
    if args.frames != 1260 and not (args.velocity and 0 < args.frames <= 600):
        parser.error("A shortened velocity run covers the recorded first fold (1..600 frames)")
    use_surface_gap = args.surface_gap or args.surface_gap_motion is not None
    scalar_point = not (args.velocity or args.frozen or args.control)
    if use_surface_gap and ((not args.velocity and not scalar_point) or args.frames != 1260 or args.table_force_n is not None
                                    or args.clearance_case or args.switch_grasp_at):
        parser.error('Surface-gap folds require a full position-controlled scalar or velocity run')
    if args.cloth_fb_kernels and not use_surface_gap:
        parser.error('--cloth-fb-kernels requires --surface-gap or --surface-gap-motion')
    out=args.output
    out.mkdir(parents=True,exist_ok=False)
    library=ROOT/'build/checks/maximal-scalar-native/libmaximal_scalar_dat.so'
    baseline=ROOT/'build/checks/franka-adaptive951/adaptive.so'
    from contextlib import nullcontext
    binding = nullcontext()
    sources = [__file__,HERE/'acceptance.cu',HERE/'../franka_shared_simplex.cu',library,baseline,
               fr.SOURCE/'model.npz',fr.SOURCE/'motion.npz']
    if args.replay_closure_controls:
        sources.append(args.replay_closure_controls.resolve())
    if args.velocity or scalar_point:
        from point_support import search_kernels
        from spatial_live import FrankaSpatial, OWNER_BACKEND, save_capacity_input
        spatial_library=(args.spatial_library or OWNER_BACKEND.with_name("libspatial_simplex.so")).resolve()
        if args.velocity:
            binding = search_kernels(OWNER_BACKEND.parent,"body_box_support")
        else:
            sources += [HERE/"displacement_objective.cu", OWNER_BACKEND.with_name("libdisplacement_objective.so")]
        sources += [HERE/name for name in ("spatial_live.py","spatial_franka.py","spatial_joints.cu",
                                          "abd_velocity.cuh","spatial_components.cuh","point_support.py")]
        if args.table_force_n is not None: sources.extend([HERE/"table_force.py",Path(fr.__file__)])
        if args.record_support_input or args.replay_support_input:
            sources.append(HERE/"support_accuracy.py")
        if args.replay_support_input: sources.append(args.replay_support_input)
        if args.bare_table: sources.append(HERE/"empty_table_grasp.py")
        if args.bilateral_support: sources.append(HERE/"supported_grasp.py")
        if args.trace_table_wrench: sources.append(HERE/"table_wrench.py")
        if args.trace_table_wrench and args.table_force_roll: sources.extend([HERE/"palm_response.py",HERE.parent/"run_bulk_inverse.py"])
        if args.clearance_case: sources.extend([HERE/'floor_clearance.py', Path(fr.__file__)])
        if args.cloth_floor_delta: sources.append(args.cloth_floor_delta)
        if args.dat_row_replay is not None: sources.extend([HERE/"dat_row_replay.py", HERE/"grasp_pad_trace.py"])
        if args.edge_audit or args.crossing_rhs: sources += [HERE/'edge_audit.py',HERE.parent/'run_bulk_inverse.py']
        if args.direct_grasp: sources += [HERE/'grasp_direct.py', HERE.parent/'run_bulk_inverse.py']
        if args.trace_pads_until: sources.append(HERE/'grasp_pad_trace.py')
        if args.trace_first_grasp: sources.append(args.trace_first_grasp)
        if args.prefix_reference: sources.append(args.prefix_reference)
        if args.edge_heights_from and args.edge_heights_from != args.prefix_reference:
            sources.append(args.edge_heights_from)
        if args.scalar_call_reference: sources.append(args.scalar_call_reference)
        if args.omit_response_keys: sources.append(args.omit_response_keys)
        if args.fem_dominance:
            sources += [HERE/"fem_dominance.cu", OWNER_BACKEND.with_name("libfem_dominance.so")]
        sources += [spatial_library,OWNER_BACKEND.with_name("body_box_support.so")]
    timed_grasp = args.timed_two_fold
    if args.compare_grasp_slip or args.from_start_grasp:
        sources += [HERE/'grasp_slip.py', HERE/'recovery_timing.py']
    if timed_grasp or args.tilted_mm_first_grasp:
        sources += [HERE/'supported_grasp.py', HERE/'table_force.py']
    if args.trace_audit_accepts or args.audit_pad_window or args.audit_price_shadow:
        sources.append(HERE/'grasp_accept_trace.py')
    if args.audit_pad_window:
        sources.append(HERE/'grasp_pad_trace.py')
    if args.velocity and (args.audit_grasp_early not in (None, 'alpha') or args.audit_grasp_final == 'mm'):
        sources += [HERE/'displacement_objective.cu', OWNER_BACKEND.with_name('libdisplacement_objective.so')]
    if use_surface_gap:
        if args.finger_preload_n:
            from shared_scenes import OWNER_BACKEND
            sources.extend([HERE/'finger_preload.cu',OWNER_BACKEND.with_name('libfinger_preload.so')])
        from surface_gap_press import physical_gap, PLANE
        sources.extend([PLANE,HERE/'surface_gap_press.py',Path(fr.__file__),ROOT/'examples/franka_fold_plan.py'])
        if args.cloth_fb_kernels:
            sources.extend(args.cloth_fb_kernels / name for name in ('any.so', 'recovery.so'))
        if args.surface_gap_motion:
            sources.extend([args.surface_gap_motion/'motion.npz',args.surface_gap_motion/'run.json'])
    with ExperimentRecord(out,sources) as rec:
        with binding:
            m,meta,reference,sim,_,_,ctrl=fr.setup(point_dat=scalar_point or args.include_jacobi_hybrid, clearance_case="cloth-aside" if args.bare_table else args.clearance_case)
        if scalar_point:
            meta['dat_solver'] = 'maximal Scalar.solve + point DAT; final full spatial dual (mm)'
        if use_surface_gap:
            assert m.contact.normal_form == 'fb' and sim.sweeps == 5
            if args.cloth_fb_kernels:
                from surface_gap_press import cloth_fb_gap
                gap_binding = cloth_fb_gap(sim.solvers[0], args.cloth_fb_kernels)
                meta['force_gap'] = 'cloth 0.5 mm, rigid 0 mm'
            else:
                gap_binding = physical_gap(sim.solvers[0])
                meta['force_gap']='physical surface'
            meta.update(outer=sim.sweeps, inner=sim.pcg_options.inner, normal_form=m.contact.normal_form,
                        control="Recorded open-loop joint position targets, joint PD and gravity compensation",
                        planning="Replay both folds from archived motion")
            if args.surface_gap_motion:
                meta['fixed_position_motion']=str(args.surface_gap_motion.resolve())
            else:
                meta['planning']="Original second-fold planner on accepted frame 600"
        m.save(out/'model.npz')
        name = 'franka-joint-reference' if args.control else 'franka-scalar'
        if args.velocity:
            name = 'franka-bounded-spatial-velocity'
            if args.tie_rigid: name += '-tied-body'
            if args.tie_cloth: name += '-tied-cloth'
            if args.scalar_slide: name += '-scalar-slide'
        if scalar_point:
            name = 'franka-maximal-point-final-dual'
        rec.case(name,sim,out/'model.npz')
        j=sim.solvers[0].joint_acceptance
        if args.audit_grasp_final:
            from spatial_live import bind_final_dual
            metadata = json.loads(str(read(fr.SOURCE/'model.npz')['metadata']))
            solver = sim.solvers[0]
            hybrid = None
            if args.include_jacobi_hybrid:
                from grasp_slip import hybrid_routes
                hybrid = hybrid_routes(solver, m, library, Scalar)
            if args.velocity:
                early = FrankaSpatial(solver, m, metadata, library, library=spatial_library,
                                      displacement_objective=args.audit_grasp_early in ('mm','snap-mm'),
                                      snap_endpoints=args.audit_grasp_early == 'snap-mm',
                                      ratio_probe={'cloth-price':1, 'rigid-price':2, 'both-price':3, 'cloth-mm':4, 'rigid-mm':5, 'rounded-mm':6}.get(args.audit_grasp_early, 0))
            else:
                early = Scalar(j, m, library)
            if args.audit_grasp_final != 'ordinary':
                final = bind_final_dual(solver, m, metadata, library, spatial_library,
                                        displacement_objective=args.audit_grasp_final == 'mm')
            if args.audit_spatial_early:
                final_accept = solver.final_accept
                if args.audit_grasp_final == 'mm':
                    spatial_alpha = bind_final_dual(solver, m, metadata, library, spatial_library,
                                                    displacement_objective=False)
                spatial_accept = solver.final_accept
                solver.final_accept = final_accept
                spatial_dat = spatial_accept.__self__.dat
                spatial_dat.search[True] = spatial_dat.search[False]
                scalar_accept = solver.accept
                # Refit the scalar coverage after the other representation has used the shared arena.
                solver.dat.search[False] = solver.dat.search[True]
                def select_accept(reset):
                    use_spatial = (args.audit_spatial_early == 'both'
                                   or (reset and args.audit_spatial_early == 'prediction')
                                   or (not reset and args.audit_spatial_early == 'corrections'))
                    (spatial_accept if use_spatial else scalar_accept)(reset)
                solver.accept = select_accept
                meta['audit_spatial_early'] = args.audit_spatial_early
            trace = None
            if args.audit_alpha_window:
                from franka_shared_simplex import recapture_remaining_frames
                native = FrankaSpatial(solver, m, metadata, library, library=spatial_library,
                                       ratio_probe={'both-price':3, 'rigid-alpha-in-mm':7, 'cloth-alpha-in-mm':8,
                                                    'alpha-in-mm':9}.get(args.audit_window_price, 0))
                lo, hi = args.audit_alpha_window
                j.solve = native.solve if lo == 1 else early.solve
                meta['objective_window'] = [lo, hi, args.audit_window_price, args.audit_window_stage]
                original_accept = solver.accept
                def active_accept(reset):
                    use_window = args.audit_window_stage == 'all' or (args.audit_window_stage == 'prediction') == reset
                    j.solve = native.solve if use_window else early.solve
                    original_accept(reset)
                if lo == 1: solver.accept = active_accept
                def trace(device):
                    completed = 0
                    for stop, window in ((lo-1, False), (hi, True), (300, False)):
                        if stop == completed:
                            continue
                        j.solve = early.solve
                        solver.accept = active_accept if window else original_accept
                        if completed:
                            recapture_remaining_frames(device)
                        device.launch(stop-completed)
                        status = device.result()
                        if status['error']:
                            return
                        assert status['completed'] == stop
                        completed = stop
            if args.audit_pad_window:
                from grasp_accept_trace import first_touch_pads
                assert args.audit_grasp_early == 'mm' and args.audit_grasp_final == 'ordinary' and not trace
                alternate = (FrankaSpatial(solver,m,metadata,library,library=spatial_library)
                             if args.audit_pad_window != 'mm' else early)
                j.solve = early.solve
                trace = partial(first_touch_pads, solver=solver, model=m, baseline=early,
                                alternate=alternate, output=out,
                                corrections_only=args.audit_pad_window == 'alpha-corrections')
            if args.audit_price_shadow:
                from grasp_accept_trace import shadow_pricing
                assert args.audit_grasp_early == 'mm' and args.audit_grasp_final == 'ordinary' and not trace
                other = FrankaSpatial(solver, m, metadata, library, library=spatial_library, ratio_probe=3 if args.audit_price_shadow=='both-price' else 0)
                trace = shadow_pricing(solver, early, other, out)
            if args.trace_audit_accepts:
                from grasp_accept_trace import trace_accepts
                stats = early.device.stats if args.velocity else early.solver.stats
                trace = trace_accepts(solver, stats, final.device.stats, spatial_library, out,
                                      alpha_lp=final if args.audit_grasp_final == 'alpha' else None)
            meta['dat_solver'] = ('spatial' if args.velocity else 'maximal scalar + point') + ', final ' + args.audit_grasp_final
            meta['audit_final'] = args.audit_grasp_final
            meta['audit_early'] = 'spatial ' + (args.audit_grasp_early or 'alpha') if args.velocity else 'scalar + point'
            if args.velocity and args.audit_grasp_final == 'ordinary':
                meta['dat_solver'] = 'full spatial dual, all calls ' + (args.audit_grasp_early or 'alpha')
            grasp = None
            if args.tilted_mm_first_grasp:
                from supported_grasp import SupportedGrasp
                grasp = SupportedGrasp(m, sim, ctrl, 0., out, timed=True, tilt_for_cloth=True)
                meta.update(dat_solver='full spatial dual, all calls', lp_objective='millimetres',
                            lp_coordinates=args.tilted_mm_first_grasp)
            if args.compare_grasp_slip:
                from grasp_slip import paired_transport
                source = 'alpha' if args.compare_grasp_slip=='alpha' else 'mm'
                other = FrankaSpatial(solver, m, metadata, library, library=spatial_library,
                                      ratio_probe=3 if source=='alpha' else 0)
                j.solve = early.solve
                grasp.segment = paired_transport(grasp, m, solver, early, other, source, out,
                                                 switch_at_lift=args.compare_grasp_slip=='mm-to-alpha', hybrid=hybrid)
                meta.update(lp_objective=args.compare_grasp_slip, paired_transport_objectives=['alpha','mm'])
                if hybrid:
                    meta['paired_hybrid'] = 'Jacobi DAT at prediction and corrections 1–4, spatial dual at correction 5; each final objective paired separately'
            if args.from_start_grasp:
                from grasp_slip import from_start_transport
                alternate = None
                if args.switch_closure_after is not None:
                    price = args.closure_price_pulse or ('mm' if args.from_start_grasp=='alpha' else 'alpha')
                    alternate = FrankaSpatial(solver,m,metadata,library,library=spatial_library,ratio_probe={'alpha':0,'cloth-mm':1,'rigid-mm':2,'mm':3}[price])
                    if args.closure_price_pulse:
                        meta['single_frame_price'] = price
                    j.solve = early.solve
                    meta['alternate_objective_after_frame'] = args.switch_closure_after
                grasp.segment = from_start_transport(grasp, m, solver, early, hybrid, out, trace_left=args.trace_left_closure,
                                                     trace_right=args.trace_right_closure, switch=args.switch_closure_after, alternate=alternate, pulse=bool(args.closure_price_pulse), mechanism=args.trace_price_mechanism, left_response=args.left_response_check, control_source=args.replay_closure_controls, crossing_rhs=args.crossing_rhs)
                meta.update(dat_solver='Jacobi DAT + final dual' if hybrid else 'full spatial dual',
                            lp_objective=args.from_start_grasp.split('-')[-1], start_frame=0)
            prefix = 420 if grasp is not None else (None if args.audit_two_folds else 300)
            if args.trace_price_mechanism:
                prefix = 105
            fr.run_replanned(out, m, meta, reference, sim, ctrl, 2., table_force=grasp,
                             feedforward_preload=True, prefix_frames=prefix, prefix_trace=trace)
            if args.velocity and args.audit_grasp_final == 'ordinary':
                (out/'simplex.json').write_text(json.dumps(early.device.stats.numpy().tolist()))
            return
        if args.velocity:
            mdata = json.loads(str(read(fr.SOURCE/'model.npz')['metadata']))
            if args.switch_grasp_at is not None:
                from spatial_live import switch_grasp
                switch_grasp(sim, m, mdata, ctrl, library, baseline, args.switch_grasp_at,
                             args.scalar_prefix, args.prefix_reference, out, args.spatial_calls, args.trace_pads_until, args.spatial_points, args.scalar_call_reference, args.spatial_axis, args.omit_response_keys, args.direct_grasp, args.edge_audit, args.edge_heights_from, args.edge_columns, args.cloth_floor_delta, args.dat_row_replay, args.finger_pulse_n, spatial_library=spatial_library)
                return
            candidate = FrankaSpatial(sim.solvers[0],m,mdata,library,args.tie_rigid,args.tie_cloth,args.scalar_slide,library=spatial_library, fem_dominance=args.fem_dominance)
            try:
                if args.table_force_n is not None:
                    from table_force import TableForce
                    if args.bilateral_support:
                        from supported_grasp import SupportedGrasp
                        experiment = SupportedGrasp(m,sim,ctrl,args.table_force_n,out,compliant=args.compliant_wrist)
                    else:
                        experiment = TableForce(m,sim,ctrl,args.table_force_n,out,args.table_force_effort,roll=args.table_force_roll,right_support=args.right_support_n)
                    if args.bare_table:
                        from empty_table_grasp import observe
                        observe(sim,ctrl,reference,experiment,out,args.bare_table)
                        return
                    if args.trace_table_wrench:
                        from table_wrench import WrenchTrace
                        experiment.wrench = WrenchTrace(sim, m, out)
                    if args.frames==180:
                        end = 180 + args.support_settle_frames
                        if args.support_settle_frames:
                            experiment.hold_frames = args.support_settle_frames
                        run=sim.capture_run(controller=ctrl,record=end)
                        if args.replay_support_input:
                            from support_accuracy import replay
                            replay(sim, ctrl, run, experiment, args.replay_support_input, args.support_window, out, reference if args.feedback_support_window else None)
                            return
                        status = experiment.segment(run,reference,1,end)
                        if args.record_support_input:
                            from support_accuracy import save
                            save(ctrl,run,status,out)
                            return
                        if args.bilateral_support and args.table_force_n == 0:
                            np.savez_compressed(out/'control-prefix.npz', q=run.records[0].positions.numpy(), pose=run.records[0].poses.numpy())
                        if args.bilateral_support and args.table_force_n and not experiment.ready_to_lift:
                            raise RuntimeError("Grasp ended without completing supported closure; see supported-grasp.json")
                        if status["error"] or status["completed"] != end:
                            raise RuntimeError(f"Grasp trajectory stopped at {status}")
                    else:
                        fr.run_replanned(out,m,meta,reference,sim,ctrl,table_force=experiment)
                elif args.clearance_case:
                    from floor_clearance import observe
                    observe(sim,ctrl,m,out,hold=args.clearance_case=="hold-before-crossing")
                elif args.trace_first_grasp and args.trace_pads_until:
                    from grasp_pad_trace import trace_natural
                    trace_natural(sim,ctrl,args.trace_first_grasp,args.trace_pads_until,out,args.pad_friction_window,args.friction_pad)
                elif args.trace_first_grasp:
                    from spatial_live import trace_first_grasp
                    trace_first_grasp(sim,ctrl,candidate,args.trace_first_grasp,out)
                elif args.frames == 1260:
                    fr.run_replanned(out,m,meta,reference,sim,ctrl,args.finger_preload_n,True,fixed_motion=args.surface_gap_motion,feedforward_preload=use_surface_gap,trace_trial_frame=args.trace_trial_frame,trace_candidate=candidate)
                else:
                    run = sim.capture_run(controller=ctrl)
                    run.launch(args.frames)
                    status = run.result()
                    (out/'run.json').write_text(json.dumps(status,indent=2))
                    if status['error'] or status['completed'] != args.frames:
                        raise RuntimeError(f"Franka velocity run stopped: {status}")
            finally:
                if candidate.device.stats.numpy()[0] == 1:
                    save_capacity_input(candidate, out)
                (out/'simplex.json').write_text(json.dumps(dict(stats=candidate.device.stats.numpy().tolist(),
                                    retained_endpoints=int(candidate.selected_count.item()),
                                    reserved_bytes=candidate.capacity_bytes),indent=2))
            return
        if args.frozen or args.control:
            sx=SharedSimplex(j,baseline)
            j.solve=sx.solve
        if args.frozen:
            folder=ROOT/'build/checks/fixed-outer-replay-20261120/fold-simplex-1'
            ctrl.targets.copy_(read(folder/'motion.npz')['joint_targets'].astype(np.float32))
            run=sim.capture_run(controller=ctrl,record=1260)
            run.launch(1134)
            assert run.result()['error']==0
            frozen=read(FR/'pairs-1135.npz')
            candidate=Scalar(j,m,library)
            class Captured(Exception): pass
            def sample():
                qa,qt=j.rigid.anchor.numpy()[0],j.rigid.trial.numpy()[0]
                np.testing.assert_array_equal(qa,frozen['anchor'])
                np.testing.assert_array_equal(qt,frozen['trial'])
                candidate.solve()
                status=j.integration.status.numpy()[0].tolist()
                if status[2]: raise RuntimeError((status,candidate.solver.stats.numpy()))
                a=np.r_[0.,j.JointPrevious.numpy()[0]]
                meta_model=json.loads(str(read(fr.SOURCE/'model.npz')['metadata']))
                w=weights(meta_model,qt.astype(float)-qa)
                expected=json.loads(args.frozen.read_text())['tolerances']['0.1']
                progress=w@a/w.sum()
                np.testing.assert_allclose(progress,expected['body'],atol=1e-6)
                poly=joint_rows(meta_model,qa.astype(float),qt.astype(float),.0001,.01)[2]
                soft=j.integration.factors.numpy()[0,:j.soft_count]
                sw=m.data.particle_mass[:j.soft_count]*(frozen['chord'][:j.soft_count].astype(float)**2).sum(1)
                np.testing.assert_allclose(sw@soft/sw.sum(),expected['cloth'],atol=1e-6)
                result=dict(body=progress,cloth=sw@soft/sw.sum(),accepted=errors(poly,a),a=a.tolist(),
                            rows=int(j.Rows.item()),simplex_stats=candidate.solver.stats.numpy().tolist())
                (out/'sample.json').write_text(json.dumps(result,indent=2))
                raise Captured
            j.solve=sample
            try:run._frame()
            except Captured:pass
            assert (out/'sample.json').is_file()
        else:
            if not args.control:
                candidate=Scalar(j,m,library)
                from spatial_live import bind_final_dual
                model_data = json.loads(str(read(fr.SOURCE/'model.npz')['metadata']))
                final_dual = bind_final_dual(sim.solvers[0], m, model_data, library, spatial_library)
            grasp = None
            if timed_grasp:
                from supported_grasp import SupportedGrasp
                grasp = SupportedGrasp(m,sim,ctrl,12.,out,compliant=True,timed=True)
                grasp.hold_frames = 600
            try:
                fr.run_replanned(out,m,meta,reference,sim,ctrl,args.finger_preload_n,True,table_force=grasp,
                                 fixed_motion=args.surface_gap_motion, feedforward_preload=use_surface_gap)
            finally:
                if not args.control:
                    (out/'simplex.json').write_text(json.dumps(dict(scalar=candidate.solver.stats.numpy().tolist(),
                                                                    final_dual=final_dual.device.stats.numpy().tolist())))


if __name__=='__main__':
    main()
