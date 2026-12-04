"""Coordinate-box variants of the shared DAT search kernels."""
from vertex_lab.aot.declarations import kernel_exports
from vertex_lab.contact import dat_search

refit, group_query, query_grow_small = dat_search.search_launchers(body_box=True)
refit.__module__ = group_query.__module__ = query_grow_small.__module__ = __name__


def aot_exports():
    return kernel_exports("solver_hybrid_dat_search", refit, group_query, query_grow_small)


def aot_arguments(function, choices):
    return dat_search.aot_arguments(getattr(dat_search, function.__name__), choices)
