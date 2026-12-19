"""Quasi-1D frozen isentropic nozzle flow for a variable-cp gas.

All quantities are computed with the same janaf fit that OpenFOAM uses, so the
screening model and the CFD differ only in multidimensional / viscous effects.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from .thermo import FrozenGas

G0 = 9.80665


@dataclass
class IsentropicTable:
    """Supersonic-branch table of p, T, u, M, area ratio for one chamber state."""

    pc: float
    Tc: float
    p: np.ndarray
    T: np.ndarray
    u: np.ndarray
    M: np.ndarray
    eps: np.ndarray  # A/A*
    G_star: float  # throat mass flux [kg/m^2/s]
    T_star: float
    p_star: float
    sub: dict | None = None  # subsonic branch: p, T, u, eps (eps decreasing to 1)

    @property
    def c_star(self) -> float:
        return self.pc / self.G_star

    def at_eps(self, eps: float) -> dict:
        """State at supersonic area ratio ``eps``."""
        if eps < 1.0:
            raise ValueError("area ratio must be >= 1")
        le = np.log(self.eps)
        f = lambda arr: float(np.interp(np.log(eps), le, arr))
        return {"p": float(np.exp(f(np.log(self.p)))), "T": f(self.T), "u": f(self.u), "M": f(self.M)}

    def at_eps_subsonic(self, eps: float) -> dict:
        """State at subsonic area ratio ``eps`` (converging section / chamber)."""
        e = self.sub["eps"][::-1]  # increasing
        le = np.log(np.clip(eps, e[0], e[-1]))
        f = lambda arr: float(np.interp(le, np.log(e), np.asarray(arr)[::-1]))
        return {"p": f(self.sub["p"]), "T": f(self.sub["T"]), "u": f(self.sub["u"])}

    def eps_at_p(self, p: float) -> float:
        """Supersonic area ratio at which the static pressure equals ``p``."""
        lp = np.log(self.p[::-1])
        return float(np.exp(np.interp(np.log(p), lp, np.log(self.eps[::-1]))))

    def cf(self, eps: float, pa: float) -> float:
        """Ideal (1D, no losses) thrust coefficient."""
        s = self.at_eps(eps)
        return (self.G_star * s["u"] + (s["p"] - pa) * eps) / self.pc


def isentropic_table(gas: FrozenGas, pc: float, Tc: float, n: int = 600,
                     p_min_ratio: float = 1e-6) -> IsentropicTable:
    s0c = gas.s0(Tc)
    hc = gas.h(Tc)
    ratios = np.geomspace(0.999, p_min_ratio, n)
    T = np.empty(n)
    for i, r in enumerate(ratios):
        target = s0c + gas.R * np.log(r)  # s0(T) - R ln(p/pc) = s0(Tc)
        T[i] = brentq(lambda t: gas.s0(t) - target, 20.0, Tc)
    p = pc * ratios
    u = np.sqrt(np.maximum(2.0 * (hc - gas.h(T)), 0.0))
    rho = p / (gas.R * T)
    G = rho * u
    i_star = int(np.argmax(G))
    # refine the throat with a parabola through the peak
    j = np.clip(i_star, 1, n - 2)
    lr = np.log(ratios[j - 1:j + 2])
    c = np.polyfit(lr, G[j - 1:j + 2], 2)
    lr_star = -c[1] / (2 * c[0])
    G_star = float(np.polyval(c, lr_star))
    p_star = float(pc * np.exp(lr_star))
    T_star = float(np.interp(lr_star, lr[::-1], T[j - 1:j + 2][::-1]))
    a = np.sqrt(gas.gamma(T) * gas.R * T)
    sup = slice(i_star, None)
    sub = {"p": p[:i_star], "T": T[:i_star], "u": u[:i_star],
           "eps": np.maximum(G_star / np.maximum(G[:i_star], 1e-30), 1.0)}
    return IsentropicTable(pc, Tc, p[sup], T[sup], u[sup], (u / a)[sup],
                           np.maximum(G_star / G[sup], 1.0), G_star, T_star, p_star, sub)


# --------------------------------------------------------------------------- losses
def divergence_factor(exit_angle_deg: float) -> float:
    """Malina's conical-source divergence efficiency (1 + cos a)/2."""
    return 0.5 * (1.0 + np.cos(np.radians(exit_angle_deg)))


def separated_cf(tab: IsentropicTable, eps: float, pa: float, k_sep: float, lam: float):
    """Thrust coefficient with Summerfield-type free-shock separation.

    If the wall pressure would fall below ``k_sep * pa`` the flow separates there;
    downstream wall is assumed to sit at ambient pressure (no contribution).
    Returns (cf, separated?, effective area ratio).
    """
    pe = tab.at_eps(eps)["p"]
    if pa <= 0 or pe >= k_sep * pa:
        return lam * tab.cf(eps, pa), False, eps
    eps_sep = max(1.0, tab.eps_at_p(k_sep * pa))
    return lam * tab.cf(eps_sep, pa), True, eps_sep
