# Tangent local solve at its own compliance — experiment only

2026-11-12 user asks to resume slip diagnosis and repair after159, keeping
physical histories, current budget, full contacts, no copied normal derivatives,
no controller tuning. No production adoption of this candidate is authorized.

Evidence136 mixed both tangent law and100/sn scale. New candidate keeps native
physical-force FB normal bitwise on identical inputs. Tangent uses its OWN
diagonal compliance st and existing dimensionless factor.01, never sn or Kn.
Freeze radius R=mu*max(history_fn,0), as current FB tangent does. History center
is its physical ft. Define Q=diag(.01*st) and solve exactly the local convex
proximal subproblem min_{||f||<=R} g^T f + .5(f-ft)^T Q(f-ft).
This is an experimental replacement of the frozen radial FB tangent update by
a Coulomb proximal update; do not call it identical regularized FB algebra.
Unregularized sticking/sliding roots agree; finite iterates need not.

Let c=Q*ft-g. Interior f=Q^-1 c; otherwise f_j=c_j/(Q_j+tau), where tau>=0
makes norm(f)=R. Bound tau in[0,norm(c)/R], solve32fixed bisections onGPU.
Use F=f and PSD tangent quadratic upper bound diag(1/(Q_j+tau)). The exact
active derivative is this matrix minus PSD rank-one term; no normal derivative
is copied. Use native contact-frame rotation; normal force,normal curvature,
native damping,episode,force recovery/projection,search schedule remain unchanged.
Assembly/search/recovery all use the same complete candidateF/H.
AtR=0 tangentF/H=0. Positive compliance is required; invalid rows follow native
no-compliance behavior, not a new denominator floor.

Before trajectories check independentCPU localKKT againstGPU, cone feasibility,
static/sliding roots, directional derivative and upper-boundPSD, native normal
unchanged. Fixed current rigid/cloth clamp25/80% loads,300frames,5x10,dt1/120,
ordinaryDAT,affine bodies,fullVT/EE,target,currentAOT,retainedhistory,no cap/decay.
Native/disabled80% controls permodel must be bitwise equal before candidate.
Pin model,source,AOT,initialstates,commands; queuedGPU observations only.
Report material relative motion, coverage,preload,late drift and videos. No
Franka until this smallcase and existing sandwich physical gates pass.
