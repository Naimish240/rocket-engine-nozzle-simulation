"""Mission / design-space configuration (JSON)."""
from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .ambient import AmbientModel
from .geometry import ChamberSpec

OBJECTIVES = ("average_isp", "impulse", "burnout_velocity", "burnout_altitude")
TOPOLOGIES = ("conical", "rao_bell", "truncated_ideal", "dual_bell", "aerospike", "custom")

DEFAULT_LOSSES = {
    "separation_pressure_ratio": 0.4,   # Summerfield: separation when p_wall < k * p_a
    "aerospike_efficiency": 0.98,       # truncation / base losses of the plug
    "dual_bell_transition_loss": 0.01,  # aspiration drag of the separated extension
}

DEFAULT_CFD = {
    "enabled": True,
    "docker_image": "opencfd/openfoam-default:2112",
    "cpus": "auto",                  # total CPUs to use (int or "auto" = all); see parallel.py
    "concurrent_cases": 1,           # independent cases run at once; the CPUs are split between them
    "min_cells_per_cpu": 15000,      # MPI ranks per case = min(CPU share, cells // this); 0 = full share
    "finalists_per_topology": 1,
    "ambient_points": "endpoints",   # "all" | "endpoints" | N | [times s (function) / indices]
    "mesh": "coarse",                # coarse | medium | fine | {"cells_per_throat_radius": N}
    "flow_throughs": 1.5,
    "max_courant": 0.3,
    "wedge_angle_deg": 5.0,
    "far_radius_factor": 3.5,        # or "auto": sized from the fully expanded jet
    "shock_cells": 2,                # with "auto" plume length: shock cells to fit in the box
       # radial extent of the plume box / exit radius
    "plume_length_factor": 6.0,      # or "auto"     # plume box length / exit diameter
    "min_ambient_pressure_Pa": 1000.0,
    "turbulence_intensity": 0.05,
    "average_last_fraction": 0.3,
    "end_time_s": None,              # override the automatic end time
    "n_writes": 10,
    "cleanup": True,                 # delete time dirs / mesh after post-processing + render
    "paraview": "pvbatch",           # pvbatch executable used for rendering
    "video": {"enabled": True, "frames": 60, "fps": 12, "resolution": [1920, 800], "keep_frames": False},
}


def _expand(spec):
    """A design-space entry is a scalar, a list, or {"min","max","n"[,"log"]}."""
    if isinstance(spec, dict):
        f = np.geomspace if spec.get("log") else np.linspace
        return [float(v) for v in f(spec["min"], spec["max"], int(spec["n"]))]
    if isinstance(spec, list):
        return [float(v) if isinstance(v, (int, float)) else v for v in spec]
    return [spec]


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


@dataclass
class Mission:
    name: str
    description: str
    fuel: object
    oxidizer: object
    of_ratio: float
    pc: float
    Tc_override: float | None
    chamber: ChamberSpec
    sizing: dict
    ambient: AmbientModel
    objective: str
    constraints: dict
    losses: dict
    design_space: dict
    cfd: dict
    source: Path | None = None
    raw: dict = field(default_factory=dict)

    @property
    def output_dir(self) -> Path:
        root = Path(self.raw.get("output_root", "simulations/rhocentralfoam_cases"))
        return root / _slug(self.name)

    def designs(self):
        """Yield (topology, params) for every point of the design space."""
        for topo, space in self.design_space.items():
            if topo not in TOPOLOGIES:
                raise ValueError(f"design_space: unknown topology '{topo}'. Use one of {TOPOLOGIES}")
            keys = list(space)
            # an inline contour is one value (a list of points), not a list of choices
            vals = [[space[k]] if k == "contour" else _expand(space[k]) for k in keys]
            for combo in itertools.product(*vals):
                yield topo, dict(zip(keys, combo))


def load_mission(path) -> Mission:
    path = Path(path)
    d = json.loads(path.read_text())
    prop = d["propellants"]
    ch = d.get("chamber", {})
    if "ambient" in d:
        amb = AmbientModel.from_json(d["ambient"])
    elif "trajectory" in d:  # shorthand for {"mode": "points"}
        amb = AmbientModel.from_json({"mode": "points", "points": d["trajectory"]})
    else:
        raise ValueError("mission needs an 'ambient' block")
    objective = d.get("objective", "average_isp")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}")
    if objective in ("burnout_velocity", "burnout_altitude") and not (amb.mode == "function" and amb.vehicle):
        raise ValueError(f"objective '{objective}' needs ambient mode 'function' with a 'vehicle'")
    user_cfd = dict(d.get("cfd", {}))
    if "cores" in user_cfd:  # older name
        user_cfd.setdefault("cpus", user_cfd.pop("cores"))
    if "cells_per_core" in user_cfd:
        user_cfd.setdefault("min_cells_per_cpu", user_cfd.pop("cells_per_core"))
    cfd = {**DEFAULT_CFD, **user_cfd}
    from .parallel import cpu_budget, concurrent_cases
    cpu_budget(cfd), concurrent_cases(cfd)  # validate early
    cfd["video"] = {**DEFAULT_CFD["video"], **d.get("cfd", {}).get("video", {})}
    m = Mission(
        name=d["name"],
        description=d.get("description", ""),
        fuel=prop["fuel"],
        oxidizer=prop["oxidizer"],
        of_ratio=float(prop["of_ratio"]),
        pc=float(ch["pressure_Pa"]),
        Tc_override=ch.get("temperature_K"),
        chamber=ChamberSpec(
            contraction_ratio=float(ch.get("contraction_ratio", 3.0)),
            L_star=float(ch.get("L_star_m", 1.0)),
            convergent_half_angle_deg=float(ch.get("convergent_half_angle_deg", 30.0)),
        ),
        sizing=d["sizing"],
        ambient=amb,
        objective=objective,
        constraints=d.get("constraints", {}),
        losses={**DEFAULT_LOSSES, **d.get("losses", {})},
        design_space=d["design_space"],
        cfd=cfd,
        source=path,
        raw=d,
    )
    if "ambient_ramp" in cfd:
        from .ramp import validate
        validate(m)
    return m
