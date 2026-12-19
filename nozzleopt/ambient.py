"""Ambient-pressure models: what the nozzle exhausts into.

Three modes, selected by ``"ambient": {"mode": ...}`` in the mission JSON:

``constant``
    One fixed ambient state (test stand, sea level, vacuum-ish upper stage).

``function``
    Ambient pressure (and optionally temperature) given as a SymPy expression that is
    re-evaluated at every time step of the burn.  Available symbols:

    ======== ==========================================================
    t        time since ignition [s]
    h        altitude [m]                (needs ``vehicle`` or ``altitude_m``)
    v        vertical velocity [m/s]     (needs ``vehicle``)
    m        vehicle mass [kg]           (needs ``vehicle``)
    F        thrust of ONE thrust chamber at this ambient pressure [N]
    F_total  F * number of chambers [N]
    mdot     mass flow of one chamber [kg/s]
    ======== ==========================================================

    plus functions ``std_p(h)``, ``std_T(h)``, ``std_rho(h)`` (US Standard
    Atmosphere 1976) and anything SymPy knows (exp, log, sin, Piecewise, Max, ...).

    Because ``F`` depends on the ambient pressure through the nozzle and the ambient
    pressure may depend on ``F`` (directly, or through ``h`` and ``v`` of a vehicle
    that the nozzle is pushing), each step is closed with a short fixed-point
    iteration.  Altitude is either prescribed (``"altitude_m": "<expr in t>"``) or
    integrated from a 1-DOF vertical ascent with the ``vehicle`` block.

``points``
    An explicit list of ``{"pressure_Pa"|"altitude_m", "weight"}`` states.

Every mode produces a list of :class:`Sample`; their weights are used to average Isp.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

import numpy as np

from .atmosphere import atmosphere

G0 = 9.80665
SYMBOLS = ("t", "h", "v", "m", "F", "F_total", "mdot")


def _std_p(h):
    return np.vectorize(lambda x: atmosphere(max(float(x), 0.0))[0])(h)


def _std_T(h):
    return np.vectorize(lambda x: atmosphere(max(float(x), 0.0))[1])(h)


def _std_rho(h):
    return _std_p(h) / (287.053 * _std_T(h))


_NUMERIC = {"std_p": _std_p, "std_T": _std_T, "std_rho": _std_rho}


class Expression:
    """A SymPy expression of the ambient symbols, compiled with lambdify."""

    def __init__(self, text):
        import sympy as sp
        from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                                convert_xor)

        self.text = str(text)
        syms = {s: sp.Symbol(s, real=True) for s in SYMBOLS}
        funcs = {name: sp.Function(name) for name in _NUMERIC}
        local = {**syms, **funcs}
        self.expr = parse_expr(self.text, local_dict=local,
                               transformations=standard_transformations + (convert_xor,))
        free = {str(s) for s in self.expr.free_symbols}
        unknown = free - set(SYMBOLS)
        if unknown:
            raise ValueError(f"ambient expression '{self.text}': unknown symbols {sorted(unknown)}; "
                             f"allowed: {SYMBOLS}")
        self.uses = free
        self._f = sp.lambdify([syms[s] for s in SYMBOLS], self.expr, modules=[_NUMERIC, "numpy"])

    def __call__(self, **kw) -> float:
        args = [kw.get(s, 0.0) for s in SYMBOLS]
        return float(self._f(*args))

    def __repr__(self):
        return f"Expression({self.text!r})"


@dataclass
class Sample:
    label: str
    pressure: float
    temperature: float
    weight: float
    t: float | None = None
    h: float | None = None
    v: float | None = None
    m: float | None = None


@dataclass
class Vehicle:
    initial_mass: float
    engines: int = 1
    drag_area: float = 0.0  # Cd * A_ref [m^2]
    initial_altitude: float = 0.0
    initial_velocity: float = 0.0
    propellant_mass: float | None = None  # if set, burn time = propellant / (engines * mdot)


@dataclass
class AmbientModel:
    mode: str
    samples_fixed: list = field(default_factory=list)  # constant / points
    pressure: Expression | None = None
    temperature: Expression | None = None
    altitude: Expression | None = None
    burn_time: float = 0.0
    steps: int = 200
    vehicle: Vehicle | None = None
    fixed_point_iterations: int = 4

    # ------------------------------------------------------------------ parse
    @classmethod
    def from_json(cls, d: dict) -> "AmbientModel":
        mode = d.get("mode", "constant")
        if mode == "constant":
            p, T = _state(d)
            return cls("constant", [Sample(d.get("label", f"{p / 1e3:g} kPa"), p, T, 1.0)])
        if mode == "points":
            pts = []
            for pt in d["points"]:
                p, T = _state(pt)
                lab = pt.get("label") or (f"{pt['altitude_m'] / 1e3:g} km" if "altitude_m" in pt
                                          else f"{p / 1e3:g} kPa")
                pts.append(Sample(lab, p, T, float(pt.get("weight", 1.0))))
            w = sum(s.weight for s in pts)
            for s in pts:
                s.weight /= w
            return cls("points", pts)
        if mode == "function":
            veh = None
            if "vehicle" in d:
                v = d["vehicle"]
                veh = Vehicle(float(v["initial_mass_kg"]), int(v.get("engines", 1)),
                              float(v.get("drag_coefficient", 0.0)) * float(v.get("reference_area_m2", 0.0)),
                              float(v.get("initial_altitude_m", 0.0)), float(v.get("initial_velocity_m_s", 0.0)),
                              float(v["propellant_mass_kg"]) if "propellant_mass_kg" in v else None)
            m = cls("function",
                    pressure=Expression(d["pressure_Pa"]),
                    temperature=Expression(d["temperature_K"]) if "temperature_K" in d else None,
                    altitude=Expression(d["altitude_m"]) if "altitude_m" in d else None,
                    burn_time=float(d.get("burn_time_s", 0.0)),
                    steps=int(d.get("time_steps", 200)),
                    vehicle=veh,
                    fixed_point_iterations=int(d.get("fixed_point_iterations", 4)))
            if not m.burn_time and not (veh and veh.propellant_mass):
                raise ValueError("function ambient needs burn_time_s or vehicle.propellant_mass_kg")
            needs = set(m.pressure.uses) | (m.temperature.uses if m.temperature else set())
            if needs & {"h"} and not (m.vehicle or m.altitude):
                raise ValueError("ambient expression uses h: give 'altitude_m' (expr of t) or a 'vehicle'")
            if needs & {"v", "m"} and not m.vehicle:
                raise ValueError("ambient expression uses v or m: a 'vehicle' block is required")
            return m
        raise ValueError(f"ambient mode must be constant | function | points, got '{mode}'")

    # --------------------------------------------------------------- helpers
    def vehicle_step(self, h, v, mass, F, mdot, dt):
        """1-DOF vertical ascent over ``dt``: explicit Euler, semi-implicit for h.

        ``F`` and ``mdot`` are per thrust chamber; the vehicle has ``engines`` of them.
        """
        veh = self.vehicle
        rho = _std_rho(h).item()
        drag = 0.5 * rho * v * abs(v) * veh.drag_area
        acc = (F * veh.engines - drag) / mass - G0
        v += acc * dt
        h = max(h + v * dt, 0.0)
        mass -= mdot * veh.engines * dt
        if mass <= 0:
            raise ValueError("vehicle mass went negative: check burn_time_s / initial_mass_kg")
        return h, v, mass

    def _env(self, t, h, v, mass, F, mdot):
        engines = self.vehicle.engines if self.vehicle else 1
        return dict(t=t, h=h, v=v, m=mass, F=F, F_total=F * engines, mdot=mdot)

    def pressure_at(self, t, h, v, mass, F, mdot):
        """Ambient pressure for a given vehicle/engine state (function mode)."""
        if self.altitude is not None:
            h = self.altitude(t=t)
        return max(self.pressure(**self._env(t, h, v, mass, F, mdot)), 0.0)

    def temperature_at(self, t, h, v, mass, F, mdot):
        if self.altitude is not None:
            h = self.altitude(t=t)
        if self.temperature is not None:
            return self.temperature(**self._env(t, h, v, mass, F, mdot))
        return _std_T(h).item() if (self.vehicle or self.altitude) else 288.15

    # --------------------------------------------------------------- evaluate
    def schedule(self, engine) -> tuple[list, dict]:
        """Evaluate the ambient history for one nozzle design.

        ``engine(pa) -> (thrust_N, mdot_kg_s)`` is the nozzle's performance law.
        Returns (samples, mission summary).
        """
        if self.mode != "function":
            return [Sample(**vars(s)) for s in self.samples_fixed], {}
        n = self.steps
        veh = self.vehicle
        burn_time = self.burn_time
        if veh and veh.propellant_mass:
            burn_time = veh.propellant_mass / (veh.engines * engine(1e5)[1])
        dt = burn_time / n
        h = veh.initial_altitude if veh else 0.0
        v = veh.initial_velocity if veh else 0.0
        mass = veh.initial_mass if veh else 0.0
        engines = veh.engines if veh else 1
        out = []
        pa = None
        impulse = 0.0
        for i in range(n + 1):
            t = i * dt
            if self.altitude is not None:
                h = self.altitude(t=t)
            # close the pa <-> F loop with fixed-point iteration
            if pa is None:
                pa = _std_p(h).item() if veh or self.altitude else 101325.0
            for _ in range(self.fixed_point_iterations):
                F, mdot = engine(pa)
                env = dict(t=t, h=h, v=v, m=mass, F=F, F_total=F * engines, mdot=mdot)
                pa_new = max(self.pressure(**env), 0.0)
                if abs(pa_new - pa) <= 1e-6 * max(pa, 1.0):
                    pa = pa_new
                    break
                pa = pa_new
            F, mdot = engine(pa)
            Ta = self.temperature_at(t, h, v, mass, F, mdot)
            if not (isfinite(pa) and isfinite(Ta)):
                raise ValueError(f"ambient expression gave a non-finite value at t={t:g} s")
            w = dt if 0 < i < n else 0.5 * dt  # trapezoidal time weights
            out.append(Sample(f"t={t:.1f}s", pa, Ta, w, t, h, v, mass if veh else None))
            if i < n:
                impulse += F * w
                if veh:
                    h, v, mass = self.vehicle_step(h, v, mass, F, mdot, dt)
        W = sum(s.weight for s in out)
        for s in out:
            s.weight /= W
        summary = {"burn_time_s": burn_time, "impulse_per_chamber_Ns": impulse}
        if veh:
            summary.update({"burnout_altitude_m": h, "burnout_velocity_m_s": v,
                            "burnout_mass_kg": mass})
        return out, summary


def _state(d):
    if "altitude_m" in d:
        p, T = atmosphere(float(d["altitude_m"]))
        return p, float(d.get("temperature_K", T))
    return float(d["pressure_Pa"]), float(d.get("temperature_K", 288.15))
