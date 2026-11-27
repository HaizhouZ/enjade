# Sparse inverse pivot row experiment

Test adjacent materialized columns in small row-major panels for large components. Keep basis algebra, division order, selection and FP32 publication unchanged. Use the existing inverse arena and only select panel allocation when it can fit every possible materialized column including panel padding. Validate complete solves on frozen 1012 and the six calls of frame 460. Adoption depends on measured end-to-end cost, not isolated row replay.
