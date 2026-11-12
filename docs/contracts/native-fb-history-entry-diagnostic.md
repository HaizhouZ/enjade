# Native FB frame-entry diagnostic

This is an isolated diagnostic under the authorized migration goal, not a
production rule or a change to the production history contract.

The successful historical seed experiment initialized the FB solve multiplier
to zero at frame entry while retaining physical force for friction. The current
native candidate instead carries its separate solve multiplier across frames.
Compare these two choices without a nonlinear inverse or any change to physical
history. This does not change the positional target initial guess.

The fixed first420-frame Franka diagnosis runs native AL/disabled controls,
unchanged native FB, a disabled entry hook, and two repetitions of the hook that
zeros only the mesh/plane solve-multiplier arrays immediately before the first
outer. All other outer transitions, physical force history, bulk response,
friction, search, DAT, RF and5x10 remain unchanged. The disabled FB hook must
match the unchanged native FB trajectory bitwise; the unchanged FB prefix must
match the already completed full native run. Failure stops the diagnosis.

Use the existing automated Franka entry point. This is a causal diagnostic of
the failed grasp, not Franka acceptance and not authorization to install a
frame-reset production policy. Retain every run and its actual settings/AOT.
