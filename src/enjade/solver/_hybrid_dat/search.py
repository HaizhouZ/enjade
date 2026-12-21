"""Coordinate-box variants of the shared DAT search kernels."""
from enjade.aot.declarations import kernel_exports
from enjade.contact import dat_search

refit_leaves, refit_wide, group_query = dat_search.search_launchers(body_box=True)
refit_leaves.__module__ = refit_wide.__module__ = group_query.__module__ = __name__


def aot_exports():
    return kernel_exports("solver_hybrid_dat_search", refit_leaves, refit_wide, group_query)


def aot_arguments(function, choices):
    return dat_search.aot_arguments(getattr(dat_search, function.__name__), choices)
