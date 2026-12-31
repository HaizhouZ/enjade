"""Rigid component layouts, used by kernels and their runtime owners."""

from enum import IntEnum

from enjade.core.fields.spec import BodyPhaseId, SurfacePhaseId, TransitionPhaseId


class SurfacePhase(IntEnum):
    TRIAL = SurfacePhaseId.TRIAL
    ANCHOR = SurfacePhaseId.ANCHOR
    CURVE = SurfacePhaseId.CURVE


class BodyPhase(IntEnum):
    BEGIN = BodyPhaseId.BEGIN
    TRIAL = BodyPhaseId.TRIAL
    MOTION = BodyPhaseId.MOTION
    ANCHOR = BodyPhaseId.ANCHOR
    COMMIT = BodyPhaseId.COMMIT


class TransitionPhase(IntEnum):
    TRIAL = TransitionPhaseId.TRIAL
    TRIAL_BIND = TransitionPhaseId.TRIAL_BIND
    ANCHOR_BIND = TransitionPhaseId.ANCHOR_BIND
    ANCHOR_ACCEPT = TransitionPhaseId.ANCHOR_ACCEPT
    COMMIT = TransitionPhaseId.COMMIT


class JointPhase(IntEnum):
    INITIALIZE = 0
    BEGIN = 1
    PREPARE = 2
    DUAL = 3
    COMMIT = 4
