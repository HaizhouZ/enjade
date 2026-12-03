"""Use the hybrid entries from Simulation's preflighted AOT bindings."""
from functools import lru_cache

from vertex_lab.aot.dispatch import programs


@lru_cache(maxsize=1)
def hybrid_programs():
    return programs().solver._hybrid_dat
