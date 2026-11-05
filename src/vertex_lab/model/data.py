from enum import IntEnum

"""Rigid component layouts, used by kernels and their runtime owners."""


class SurfacePhase(IntEnum):
    TRIAL = 0
    ANCHOR = 1
    CURVE = 2


class BodyPhase(IntEnum):
    BEGIN = 0
    TRIAL = 1
    MOTION = 2
    ANCHOR = 3
    COMMIT = 4


class TransitionPhase(IntEnum):
    TRIAL = BodyPhase.TRIAL
    TRIAL_BIND = 5
    ANCHOR_BIND = BodyPhase.MOTION
    ANCHOR_ACCEPT = BodyPhase.ANCHOR
    COMMIT = BodyPhase.COMMIT


class JointPhase(IntEnum):
    INITIALIZE = 0
    BEGIN = 1
    PREPARE = 2
    DUAL = 3
    COMMIT = 4
    BEGIN_CONTINUE = 5
