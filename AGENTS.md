# Current workspace constraints

Read `docs/records/contact-vibration-handoff.md` before contact-vibration work.
Existing uncommitted edits span multiple tasks: do not reset or clean them.

## Test and AOT selection

- Current contact-investigation executable allowlist is in `experiments/contact/README.md`.
  Only its listed entry points may be used for that investigation. Do not execute
  archived scripts or recreate old result-folder launchers.
- Use `build/native/artifacts` and `build/native/pcg_artifacts` for current checks.
  Historical AOT builds were retired. Do not restore them as implicit fallbacks.
- Keep each run in a fresh output directory. Record actual model, initial state,
  solver settings and loaded AOT. A completed run is not a physical acceptance.
- Do not run the full regression suite for small experimental changes. Other
  unit tests remain available after checking relevance and current interfaces.
- A new experiment must state its intervention and prove its disabled control
  matches native. Keep complete VT/EE coverage. Do not change the baseline or
  iteration budget to obtain a passing result.
- Do not run Franka acceptance before the sandwich cases pass. Do not treat
  old point-only or feature-addback results as a complete-contact solution.

These rules do not prevent a user from explicitly requesting a different test.
