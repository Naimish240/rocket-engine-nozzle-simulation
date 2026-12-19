"""CPU budget: how many processors the CFD may use, and how they are split.

Mission settings (``cfd`` block):

``cpus``               total CPUs nozzleopt may use: an integer, or "auto" for all of this
                       machine's logical CPUs (``cores`` is accepted as an older alias)
``concurrent_cases``   how many independent CFD cases run at the same time; the CPU budget
                       is split evenly between them (each gets ``cpus // concurrent_cases``)
``min_cells_per_cpu``  a case only uses as many MPI ranks as it has cells for:
                       ranks = min(its CPU share, cells // min_cells_per_cpu). Small 2D meshes
                       run *slower* when over-decomposed. Set 0 to always use the full share.

Each case's Docker container is limited to its CPU share (``docker run --cpus``), so the
budget holds even with other work on the machine.
"""
from __future__ import annotations

import os


def machine_cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        return os.cpu_count() or 1


def cpu_budget(cfd: dict) -> int:
    raw = cfd.get("cpus", cfd.get("cores", "auto"))
    if raw in (None, "auto", "all"):
        return machine_cpus()
    n = int(raw)
    if n < 1:
        raise ValueError("cfd.cpus must be >= 1 (or \"auto\")")
    return n


def concurrent_cases(cfd: dict) -> int:
    n = int(cfd.get("concurrent_cases", 1))
    if n < 1:
        raise ValueError("cfd.concurrent_cases must be >= 1")
    return min(n, cpu_budget(cfd))


def cpus_per_case(cfd: dict) -> int:
    return max(1, cpu_budget(cfd) // concurrent_cases(cfd))


def mpi_ranks(cfd: dict, n_cells: int, cpus: int | None = None) -> int:
    """MPI ranks for one case of ``n_cells`` cells given its CPU share."""
    share = cpus or cpus_per_case(cfd)
    per = int(cfd.get("min_cells_per_cpu", cfd.get("cells_per_core", 15000)))
    if per <= 0:
        return share
    return max(1, min(share, n_cells // per))


def describe(cfd: dict) -> str:
    b, c = cpu_budget(cfd), concurrent_cases(cfd)
    per = int(cfd.get("min_cells_per_cpu", cfd.get("cells_per_core", 15000)))
    rule = "all of its share" if per <= 0 else f"1 MPI rank per {per} cells"
    return (f"{b} CPUs (machine has {machine_cpus()}), {c} case(s) at a time, "
            f"{cpus_per_case(cfd)} CPU(s) per case, {rule}")
