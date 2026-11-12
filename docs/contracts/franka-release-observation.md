# Franka first-grasp release observation

Diagnostic only, authorized 2026-11-12. No candidate physics or production change.

Replay the restored production entry with its frozen model and recorded controller,
5 outer × 10 PCG, native FB/no decay, current AOT, full VT/EE and existing DAT/search.
Observe frames 240–370 before solving each prepared outer and after DAT acceptance.
Queue read-only GPU copies and finger/cloth row gathering on the same stream;
export only after stepping. Observe both VT and EE rows by their vertex owners,
without filtering the solver. Abort observation acceptance on buffer overflow.

Compare every trajectory field of the 420-frame prefix with original run189.
No changed budget, source, force history, response, control or baseline to obtain
matching results. A mismatch must be recorded; never attach a changed trace to
old motion as if it were the same. Separate physical motion from recovered-force
values. Preserve raw observations, input/settings/AOT evidence, and unresolved
causal limits. Native controls have no observation installed.

Second-grasp diagnosis (2026-11-12): the same read-only observer may select a
CLI BEGIN/END window in the authorized state-based-controller run. Keep that
controller, model, AOT, and budget fixed. Compare the new trajectory against its
unobserved predecessor; if they diverge, diagnose the new trace on its own and
never attach its force values to the predecessor's motion. Coverage of a finger
prism is geometric overlap, not true contact area or a physical pass criterion.
