# RF in BSR + burst

Authorized2026-10-13: the native RF wrapper and its standalone action/update/reduction execution path are removed. BSR + burst is the sole PCG backend. The mathematical recurrence remains [residual forwarding](../math/residual-forwarding-experiment.md).

Each physical step resets history to zero. Each outer assembles current A, force f and block inverse M once at the existing trial/anchor linearization points. Reevaluate Ae from current BSR; seed with e(eᵀf)/(eᵀAe), then apply the existing projected PCG recurrence for inner-1 updates. Zero history has a zero seed. Save the rho-scaled next unfinished direction, not displacement or old residual. Fixed DOFs stay zero. Retain FP32 arithmetic, body residual mask2^-40 against the original RHS preconditioned norm, and full6x6 rigid preconditioning. Soft-only worlds do not acquire the body convergence mask.

With RF disabled explicitly, the same burst consumes zero history and executes inner ordinary PCG updates. There is no separate native solver. World reductions remain independent and cooperative-grid barriers resolve every scalar dependency. Diagnostic failures reject state publication; there is no fallback or regularization. Mutable history/residual/workspace participate in capture/reset. Absolute outer stopping consumes freshly assembled RHS, never the leftover inner residual.

Validate the recurrence and invalid-curvature cases independently, then dynamic coupled scenarios and whole-step timing. Numerical differences from changed accumulation order must be reported; backend replacement does not imply bitwise agreement with removed native PCG.
