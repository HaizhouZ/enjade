# Measuring solver cost

The unit of work for a batch is one completed physical step in one world.
A graph launch can request several steps and worlds can stop independently.
For a measured interval $T$ seconds and $n_w$ successful steps in world $w$,

$$
\text{environment steps per second}=\frac{\sum_w n_w}{T}.
$$

Count completions before resetting each episode clock. The minimum clock
reported by `run.result()` is a common prefix, so it cannot recover the
total after staggered resets. `sim.fps` measures the most recent synchronous
batch step and has a different denominator.

## Work per outer iteration

The critical path includes prediction, each outer update and final commit.
The outer update includes search and assembly, the [linear solve](residual-forwarding-experiment.md),
force recovery and [geometric acceptance](dual-state-dat.md).
Use the number of actual iterations for each world. When residual forwarding
is enabled, include the seed operation in addition to the ordinary updates
reported by the inner counter.

Distinguish material incidences, live contact rows and candidate pairs.
They drive different stages. Reserved capacity can affect storage and
initialization even when few rows are live. In the block sparse solver a
contact contributes to assembly. The repeated PCG matrix action traverses
the assembled blocks, so counting a fresh contact evaluation per inner
update would overstate the work.

## Estimating time

For a kernel phase $p$, let $I_p$ be the instructions issued and
$Q_{p,l}$ the bytes transferred at memory level $l$. A simple estimate
for comparing layouts is

$$
\widehat t_p =
\max\left(\frac{I_p}{P_{\rm issue}},\,
\max_l\frac{Q_{p,l}}{B_l}\right)+E_p+W_p.
$$

$P_{\rm issue}$ is the effective issue rate, $B_l$ the effective bandwidth,
$E_p$ exposed dependency latency and $W_p$ barrier waiting. Use consistent
rates to avoid counting stalls twice. This estimate needs hardware
measurements. Requested bytes, cache sectors and device memory traffic
are distinct quantities. Concurrent phases contribute through the
schedule's critical path.

For a proposed change that stages one three-component single-precision
vector per contact, the minimum payload written is $12\sum_w C_w$ bytes
for $C_w$ rows in world $w$. Compare the work saved at repeated consumers
with the added stores, loads and synchronization. A faster individual
kernel can still lengthen the complete step.

## Controlling the episode distribution

Random resets can change the fraction of time a robot spends in free fall.
For a matched comparison, choose a period $P$ dividing the measurement
length and pre-advance each world by $o_w$ steps. The age just before the
reset decision at step $t$ is

$$
a_{tw}=1+((t-1+o_w)\bmod P).
$$

Reset when $a_{tw}=P$. Each world then visits every age equally often.
Compare zero offsets with shuffled offsets. This holds the per-world
trajectory and number of restarts fixed while changing which steps
execute together.

**Implementation.** `execution/scheduler/execution.py` exposes iteration
counters through `Simulation.execution_report()`. In the repository,
`experiments/contact/maximal_scalar/g1_reset.py` implements the random
and matched G1 windows. The masks are prepared before timing. The GPU
interval includes graph replay, trajectory recording, per-step device
status copies and resets. It excludes scene construction, pre-advancement
and host verification.
