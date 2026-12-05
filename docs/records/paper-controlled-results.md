# Frozen-input DAT comparisons

Historical GPU measurements. These results exclude collision search and do not measure end-to-end simulation throughput.

The carrier and necklace comparisons use the same frozen trial and contact rows for both solvers. Native rigid Jacobi is timed at the first sweep count reaching 99% of the HiGHS objective. The scheduled LP was faster on 23 of 24 carrier trials. On the six paired velocity fields for each necklace pose, inequality elimination produced a feasible upper corner in all twelve trials. Mean per-trial median GPU times (LP / Jacobi) were 0.384 / 0.895 ms for the U shape and 0.383 / 1.517 ms for the straight chain.

A separate certificate-before-Jacobi control attained the HiGHS objective on all twelve necklace inputs, with every original contact row within tolerance. Mean per-seed median time after search was 0.062 ms (U) and 0.054 ms (straight). This outcome credits inequality elimination; none of these inputs required simplex pivots.
