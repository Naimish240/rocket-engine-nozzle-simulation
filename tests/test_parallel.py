"""CPU budget and MPI rank selection."""
import json

import pytest

from nozzleopt.parallel import concurrent_cases, cpu_budget, cpus_per_case, machine_cpus, mpi_ranks


def test_budget_auto_and_aliases():
    assert cpu_budget({"cpus": "auto"}) == machine_cpus()
    assert cpu_budget({"cores": 3}) == 3          # older name still works
    assert cpu_budget({"cpus": 8, "cores": 2}) == 8
    with pytest.raises(ValueError):
        cpu_budget({"cpus": 0})


def test_split_between_concurrent_cases():
    cfd = {"cpus": 8, "concurrent_cases": 3}
    assert concurrent_cases(cfd) == 3
    assert cpus_per_case(cfd) == 2
    assert concurrent_cases({"cpus": 2, "concurrent_cases": 5}) == 2  # never more cases than CPUs


def test_ranks_follow_mesh_size_and_can_be_forced():
    cfd = {"cpus": 8, "min_cells_per_cpu": 15000}
    assert mpi_ranks(cfd, 4000) == 1          # small 2D mesh: serial
    assert mpi_ranks(cfd, 50000) == 3
    assert mpi_ranks(cfd, 500000) == 8        # capped by the CPU share
    assert mpi_ranks(dict(cfd, min_cells_per_cpu=0), 4000) == 8


def test_mission_maps_old_names(tmp_path):
    from nozzleopt.mission import load_mission
    d = json.loads(open("missions/smoke_test.json").read())
    d["cfd"].pop("cpus", None)
    d["cfd"].update({"cores": 2, "cells_per_core": 0})
    f = tmp_path / "m.json"
    f.write_text(json.dumps(d))
    m = load_mission(f)
    assert m.cfd["cpus"] == 2 and m.cfd["min_cells_per_cpu"] == 0
