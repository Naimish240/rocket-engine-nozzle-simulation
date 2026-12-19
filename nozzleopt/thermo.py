"""Combustion-product thermophysics.

Pipeline (mirrors the approach in Shornikov's RD-107 study, automated):

1. Chamber equilibrium: the propellant pair at a given O/F and chamber pressure is
   equilibrated with Cantera using the NASA Glenn species database (C/H/O/N gas
   species).  The chamber temperature is found from an enthalpy balance with the
   liquid propellant heats of formation (or taken from the mission file).
2. The chamber composition is frozen (no reactions in the nozzle, as in the article)
   and its mixture cp(T), h(T), s(T) are fitted to OpenFOAM's ``janaf`` 7-coefficient
   form over 200-1000 K and 1000-6000 K.
3. Mixture viscosity is fitted to a Sutherland law using GRI-3.0 transport data.

The resulting :class:`FrozenGas` is used both by the quasi-1D screening model and to
write ``constant/thermophysicalProperties`` so that 1D and CFD share the same gas.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

R_UNIV = 8314.462618  # J/(kmol K)
P_REF = 1.0e5  # Pa, standard-state pressure of the NASA/JANAF data
ATOMIC_MASS = {"C": 12.011, "H": 1.008, "O": 15.999, "N": 14.007}


@dataclass(frozen=True)
class Propellant:
    name: str
    formula: dict  # element -> atoms per formula unit
    hf: float  # J/kmol, enthalpy of formation at storage condition (liquid)
    note: str = ""

    @property
    def molar_mass(self) -> float:
        return sum(ATOMIC_MASS[e] * n for e, n in self.formula.items())

    @property
    def h_mass(self) -> float:
        return self.hf / self.molar_mass


# Heats of formation of the condensed propellants as listed in NASA CEA's thermo.inp
# (liquid at normal boiling point for cryogens, 298 K for storables).
PROPELLANTS = {
    "RP-1": Propellant("RP-1", {"C": 1.0, "H": 1.9423}, -24717.7e3, "kerosene, CEA RP-1"),
    "LOX": Propellant("LOX", {"O": 2.0}, -12979.0e3, "O2(L) at 90.17 K"),
    "LH2": Propellant("LH2", {"H": 2.0}, -9012.0e3, "H2(L) at 20.27 K"),
    "LCH4": Propellant("LCH4", {"C": 1.0, "H": 4.0}, -89233.0e3, "CH4(L) at 111.6 K"),
    "C2H5OH": Propellant("C2H5OH", {"C": 2.0, "H": 6.0, "O": 1.0}, -277510.0e3, "ethanol(L)"),
    "MMH": Propellant("MMH", {"C": 1.0, "H": 6.0, "N": 2.0}, 54200.0e3, "CH3NHNH2(L)"),
    "UDMH": Propellant("UDMH", {"C": 2.0, "H": 8.0, "N": 2.0}, 48300.0e3, "(CH3)2NNH2(L)"),
    "N2O4": Propellant("N2O4", {"N": 2.0, "O": 4.0}, -19564.0e3, "N2O4(L)"),
}


def get_propellant(spec) -> Propellant:
    """Look up a propellant by name, or build one from a dict in the mission file."""
    if isinstance(spec, str):
        try:
            return PROPELLANTS[spec]
        except KeyError as exc:
            raise ValueError(
                f"unknown propellant '{spec}'. Known: {sorted(PROPELLANTS)}; or give "
                '{"name":..., "formula": {"C":..}, "hf_J_per_mol": ..}'
            ) from exc
    return Propellant(spec["name"], dict(spec["formula"]), float(spec["hf_J_per_mol"]) * 1e3)


def _nasa_gas():
    import cantera as ct

    species = [
        s
        for s in ct.Species.list_from_file("nasa_gas.yaml")
        if set(s.composition) <= set(ATOMIC_MASS) and "+" not in s.name and "-" not in s.name
    ]
    return ct.Solution(thermo="ideal-gas", species=species)


@dataclass
class ChamberState:
    T: float
    p: float
    composition: dict  # species -> mole fraction (trimmed)
    molar_mass: float
    of_ratio: float
    h_reactants: float  # J/kg


def chamber_equilibrium(fuel, oxidizer, of_ratio: float, pc: float, T_override=None,
                        trim: float = 1e-5) -> ChamberState:
    """Adiabatic (or fixed-T) chemical equilibrium in the combustion chamber."""
    fuel, oxidizer = get_propellant(fuel), get_propellant(oxidizer)
    gas = _nasa_gas()
    mf, mo = 1.0 / (1.0 + of_ratio), of_ratio / (1.0 + of_ratio)
    elements: dict[str, float] = {}
    for prop, m in ((fuel, mf), (oxidizer, mo)):
        n = m / prop.molar_mass
        for e, c in prop.formula.items():
            elements[e] = elements.get(e, 0.0) + n * c
    h_target = mf * fuel.h_mass + mo * oxidizer.h_mass

    def residual(T):
        gas.TPX = T, pc, elements
        gas.equilibrate("TP")
        return gas.enthalpy_mass - h_target

    T = float(T_override) if T_override else brentq(residual, 1000.0, 5500.0, xtol=0.05)
    gas.TPX = T, pc, elements
    gas.equilibrate("TP")
    comp = {n: x for n, x in zip(gas.species_names, gas.X) if x > trim}
    s = sum(comp.values())
    comp = {k: v / s for k, v in comp.items()}
    M = sum(x * gas.molecular_weights[gas.species_index(k)] for k, x in comp.items())
    return ChamberState(T, pc, comp, M, of_ratio, h_target)


@dataclass
class FrozenGas:
    """Frozen-composition ideal gas described by OpenFOAM janaf + sutherland data."""

    molar_mass: float  # kg/kmol
    low: np.ndarray  # 7 janaf coefficients, Tlow..Tcommon
    high: np.ndarray  # 7 janaf coefficients, Tcommon..Thigh
    As: float
    Ts: float
    Pr: float
    Tlow: float = 200.0
    Tcommon: float = 1000.0
    Thigh: float = 6000.0
    fit_error: float = 0.0
    composition: dict = field(default_factory=dict)

    @property
    def R(self) -> float:
        return R_UNIV / self.molar_mass

    def _c(self, T):
        T = np.asarray(T, dtype=float)
        return np.where(T[..., None] < self.Tcommon, self.low, self.high), T

    def cp(self, T):
        a, T = self._c(T)
        return self.R * (a[..., 0] + T * (a[..., 1] + T * (a[..., 2] + T * (a[..., 3] + T * a[..., 4]))))

    def h(self, T):
        a, T = self._c(T)
        return self.R * T * (a[..., 0] + T * (a[..., 1] / 2 + T * (a[..., 2] / 3 + T * (a[..., 3] / 4 + T * a[..., 4] / 5)))) + self.R * a[..., 5]

    def s0(self, T):
        a, T = self._c(T)
        return self.R * (a[..., 0] * np.log(T) + T * (a[..., 1] + T * (a[..., 2] / 2 + T * (a[..., 3] / 3 + T * a[..., 4] / 4))) + a[..., 6])

    def gamma(self, T):
        cp = self.cp(T)
        return cp / (cp - self.R)

    def mu(self, T):
        return self.As * np.sqrt(T) / (1.0 + self.Ts / T)

    # ------------------------------------------------------------------ OpenFOAM
    def openfoam_mixture_dict(self) -> str:
        fmt = lambda a: "(" + " ".join(f"{v:.9e}" for v in a) + ")"
        comp = ", ".join(f"{k} {v:.4f}" for k, v in sorted(self.composition.items(), key=lambda kv: -kv[1])[:8])
        return f"""mixture
{{
    // Frozen chamber composition (mole fractions): {comp}
    specie
    {{
        molWeight       {self.molar_mass:.5f};
    }}
    thermodynamics
    {{
        Tlow            {self.Tlow:g};
        Thigh           {self.Thigh:g};
        Tcommon         {self.Tcommon:g};
        highCpCoeffs    {fmt(self.high)};
        lowCpCoeffs     {fmt(self.low)};
    }}
    transport
    {{
        As              {self.As:.6e};
        Ts              {self.Ts:.4f};
        Pr              {self.Pr:.4f};
    }}
}}"""


def _fit_range(T, cp_R, h_RT_anchor, s_R_anchor, T_anchor):
    S = 1000.0  # scale T for conditioning, then map back
    A = np.vstack([(T / S) ** k for k in range(5)]).T
    a = np.linalg.lstsq(A, cp_R, rcond=None)[0] / S ** np.arange(5)
    Ta = T_anchor
    h_poly = Ta * (a[0] + Ta * (a[1] / 2 + Ta * (a[2] / 3 + Ta * (a[3] / 4 + Ta * a[4] / 5))))
    a5 = h_RT_anchor * Ta - h_poly
    s_poly = a[0] * np.log(Ta) + Ta * (a[1] + Ta * (a[2] / 2 + Ta * (a[3] / 3 + Ta * a[4] / 4)))
    a6 = s_R_anchor - s_poly
    return np.array([*a, a5, a6])


def fit_frozen_gas(chamber: ChamberState, Tcommon: float = 1000.0) -> FrozenGas:
    """Fit janaf + Sutherland coefficients for the frozen chamber composition."""
    import cantera as ct

    gas = _nasa_gas()
    X = np.zeros(gas.n_species)
    for k, x in chamber.composition.items():
        X[gas.species_index(k)] = x

    def mix(T):
        gas.TP = T, P_REF
        cp = X @ gas.standard_cp_R
        h = X @ gas.standard_enthalpies_RT
        nz = X > 0
        s = X @ gas.standard_entropies_R - np.sum(X[nz] * np.log(X[nz]))
        return cp, h, s

    lo = np.linspace(200.0, Tcommon, 60)
    hi = np.linspace(Tcommon, 6000.0, 120)
    cp_lo = np.array([mix(t)[0] for t in lo])
    cp_hi = np.array([mix(t)[0] for t in hi])
    _, hA, sA = mix(Tcommon)
    low = _fit_range(lo, cp_lo, hA, sA, Tcommon)
    high = _fit_range(hi, cp_hi, hA, sA, Tcommon)

    # Transport: GRI-3.0 mixture-averaged viscosity for the species it knows
    tr = ct.Solution("gri30.yaml")
    Xt = {k: v for k, v in chamber.composition.items() if k in tr.species_names}
    Ts_grid = np.linspace(400.0, 4000.0, 30)
    mus, Prs = [], []
    for t in Ts_grid:
        tr.TPX = t, chamber.p, Xt
        mus.append(tr.viscosity)
        Prs.append(tr.cp_mass * tr.viscosity / tr.thermal_conductivity)
    mus = np.array(mus)
    # mu = As*T^1.5/(T+Ts)  ->  T^1.5/mu = T/As + Ts/As
    slope, icpt = np.polyfit(Ts_grid, Ts_grid**1.5 / mus, 1)
    As, Ts = 1.0 / slope, icpt / slope

    g = FrozenGas(chamber.molar_mass, low, high, As, Ts, float(np.mean(Prs)),
                  Tcommon=Tcommon, composition=dict(chamber.composition))
    err = np.max(np.abs(np.concatenate([g.cp(lo) / g.R - cp_lo, g.cp(hi) / g.R - cp_hi]) /
                        np.concatenate([cp_lo, cp_hi])))
    g.fit_error = float(err)
    return g
