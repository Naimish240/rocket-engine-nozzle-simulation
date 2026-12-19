"""Parametric thrust-chamber / nozzle wall geometry for every topology.

Coordinates: x along the engine axis (x = 0 at the throat, or at the cowl lip for the
aerospike), r radial; SI units.  Each builder returns a geometry object that the
quasi-1D model and the blockMesh writer both consume.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import asin, atan, cos, pi, radians, sin, sqrt, tan, degrees

import numpy as np

from .moc import (area_ratio, ideal_contour, mach_from_area_ratio, prandtl_meyer)

RD_DOWN = 0.382  # downstream throat radius of curvature / Rt (Rao)
RD_UP = 1.5  # upstream throat radius of curvature / Rt

# Approximate Rao thrust-optimised parabola angles, digitised from the classic
# theta_n / theta_e charts (Rao 1960; Huzel & Huang 1992, Fig. 4-16).
_RAO_EPS = np.array([3.5, 5, 10, 20, 30, 40, 50, 100])
_RAO = {  # length fraction: (theta_n row, theta_e row) [deg]
    0.6: ([25.0, 26.5, 30.0, 33.0, 34.5, 35.5, 36.0, 38.0], [18.0, 17.5, 16.5, 15.5, 15.0, 14.5, 14.0, 13.0]),
    0.7: ([23.0, 24.5, 28.0, 31.0, 32.5, 33.5, 34.0, 36.0], [14.0, 13.5, 12.0, 11.0, 10.5, 10.0, 9.8, 9.0]),
    0.8: ([21.5, 23.0, 26.0, 28.5, 30.0, 31.0, 31.5, 33.5], [11.5, 10.5, 9.0, 8.0, 7.5, 7.2, 7.0, 6.5]),
    0.9: ([20.0, 21.0, 23.5, 26.0, 27.0, 28.0, 28.5, 30.0], [9.0, 8.0, 7.0, 6.0, 5.5, 5.2, 5.0, 4.5]),
    1.0: ([19.0, 20.0, 22.0, 24.0, 25.0, 26.0, 26.5, 28.0], [7.5, 6.5, 5.5, 4.5, 4.0, 3.8, 3.5, 3.0]),
}


def rao_angles(eps: float, length_fraction: float):
    """(theta_n, theta_e) in degrees, bilinear in (log eps, length fraction)."""
    fr = np.array(sorted(_RAO))
    lf = float(np.clip(length_fraction, fr[0], fr[-1]))
    le = np.log(np.clip(eps, _RAO_EPS[0], _RAO_EPS[-1]))
    rows_n = [np.interp(le, np.log(_RAO_EPS), _RAO[f][0]) for f in fr]
    rows_e = [np.interp(le, np.log(_RAO_EPS), _RAO[f][1]) for f in fr]
    return float(np.interp(lf, fr, rows_n)), float(np.interp(lf, fr, rows_e))


def cone15_length(Rt: float, eps: float) -> float:
    return (Rt * (sqrt(eps) - 1) + RD_DOWN * Rt * (1 / cos(radians(15)) - 1)) / tan(radians(15))


def _arc(cx, cy, R, a0, a1, n):
    a = np.linspace(a0, a1, n)
    return cx + R * np.sin(a), cy - R * np.cos(a)


def _bezier(p0, p1, p2, n):
    t = np.linspace(0, 1, n)[:, None]
    pts = (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)
    return pts[:, 0], pts[:, 1]


@dataclass
class ChamberSpec:
    contraction_ratio: float = 3.0
    L_star: float = 1.0  # characteristic length [m]
    convergent_half_angle_deg: float = 30.0
    fillet_ratio: float = 0.5  # cylinder/cone fillet radius / chamber radius


@dataclass
class BellGeometry:
    """Single-throat nozzle: wall r(x) from injector face (x_in) to exit."""

    topology: str
    params: dict
    Rt: float
    x: np.ndarray
    r: np.ndarray
    x_cyl_end: float  # end of the cylindrical chamber section
    exit_angle_deg: float
    eps: float
    meta: dict = field(default_factory=dict)

    @property
    def Rc(self):
        return float(self.r[0])

    @property
    def Re(self):
        return float(self.r[-1])

    @property
    def x_in(self):
        return float(self.x[0])

    @property
    def x_exit(self):
        return float(self.x[-1])

    @property
    def length(self):  # throat to exit
        return self.x_exit

    @property
    def exit_diameter(self):
        return 2 * self.Re


@dataclass
class AerospikeGeometry:
    """Annular-throat truncated plug nozzle (x = 0 at the cowl lip)."""

    topology: str
    params: dict
    Rt_equiv: float  # radius of a circle with the throat area
    re: float  # cowl lip radius
    plug_x: np.ndarray  # plug wall from throat to base
    plug_r: np.ndarray
    duct_inlet_plug: tuple
    duct_inlet_cowl: tuple
    nu_e: float  # throat inclination (rad)
    eps: float
    meta: dict = field(default_factory=dict)

    @property
    def Re(self):
        return self.re

    @property
    def x_base(self):
        return float(self.plug_x[-1])

    @property
    def r_base(self):
        return float(self.plug_r[-1])

    @property
    def length(self):
        return self.x_base

    @property
    def exit_diameter(self):
        return 2 * self.re

    @property
    def x_in(self):
        return min(self.duct_inlet_plug[0], self.duct_inlet_cowl[0])


# --------------------------------------------------------------------- chamber
def _chamber(Rt: float, ch: ChamberSpec, n=40):
    """Wall from the injector face to the throat (x <= 0)."""
    Rc = Rt * sqrt(ch.contraction_ratio)
    tc = radians(ch.convergent_half_angle_deg)
    ax, ar = _arc(0.0, Rt + RD_UP * Rt, RD_UP * Rt, -tc, 0.0, n)  # upstream throat arc
    xa, ra = ax[0], ar[0]
    rf = ch.fillet_ratio * Rc
    while True:
        r_t = Rc - rf * (1 - cos(tc))
        if r_t > ra or rf < 1e-6 * Rc:
            break
        rf *= 0.5
    x_t = xa - (r_t - ra) / tan(tc)
    x_f = x_t - rf * sin(tc)
    fx, fr = _arc(x_f, Rc - rf + rf, rf, 0.0, tc, n)  # centre (x_f, Rc-rf)
    fr = Rc - rf + rf * np.cos(np.linspace(0.0, tc, n))
    xs = np.concatenate([fx, ax])
    rs = np.concatenate([fr, ar])
    # chamber volume up to the throat -> cylinder length from L*
    V_conv = float(np.trapz(pi * rs ** 2, xs))
    Vc = ch.L_star * pi * Rt ** 2
    L_cyl = max((Vc - V_conv) / (pi * Rc ** 2), 0.5 * Rc)
    x_in = x_f - L_cyl
    xs = np.concatenate([[x_in], xs])
    rs = np.concatenate([[Rc], rs])
    return xs, rs, x_f


def _join(xc, rc, xd, rd):
    x = np.concatenate([xc, xd])
    r = np.concatenate([rc, rd])
    keep = np.concatenate([[True], np.diff(x) > 1e-9 * max(1.0, abs(x[-1]))])
    return x[keep], r[keep]


# --------------------------------------------------------------- divergent parts
def _throat_arc_down(Rt, theta, n=25):
    return _arc(0.0, Rt + RD_DOWN * Rt, RD_DOWN * Rt, 0.0, theta, n)


def conical(Rt, eps, half_angle_deg=15.0, chamber=ChamberSpec(), n=60) -> BellGeometry:
    a = radians(half_angle_deg)
    Re = Rt * sqrt(eps)
    ax, ar = _throat_arc_down(Rt, a)
    xe = ax[-1] + (Re - ar[-1]) / tan(a)
    lx = np.linspace(ax[-1], xe, n)[1:]
    lr = ar[-1] + (lx - ax[-1]) * tan(a)
    xc, rc, xf = _chamber(Rt, chamber)
    x, r = _join(xc, rc, np.concatenate([ax, lx]), np.concatenate([ar, lr]))
    return BellGeometry("conical", {"area_ratio": eps, "half_angle_deg": half_angle_deg},
                        Rt, x, r, xf, half_angle_deg, eps)


def _rao_divergent(Rt, eps, length_fraction, n=80):
    tn, te = rao_angles(eps, length_fraction)
    Re = Rt * sqrt(eps)
    ax, ar = _throat_arc_down(Rt, radians(tn))
    N = (ax[-1], ar[-1])
    L = length_fraction * cone15_length(Rt, eps)
    E = (L, Re)
    m1, m2 = tan(radians(tn)), tan(radians(te))
    c1, c2 = N[1] - m1 * N[0], E[1] - m2 * E[0]
    qx = (c2 - c1) / (m1 - m2)
    Q = (qx, m1 * qx + c1)
    bx, br = _bezier(N, Q, E, n)
    return np.concatenate([ax, bx[1:]]), np.concatenate([ar, br[1:]]), tn, te


def rao_bell(Rt, eps, length_fraction=0.8, chamber=ChamberSpec()) -> BellGeometry:
    dx, dr, tn, te = _rao_divergent(Rt, eps, length_fraction)
    xc, rc, xf = _chamber(Rt, chamber)
    x, r = _join(xc, rc, dx, dr)
    return BellGeometry("rao_bell", {"area_ratio": eps, "length_fraction": length_fraction},
                        Rt, x, r, xf, te, eps, {"theta_n_deg": tn, "theta_e_deg": te})


_MOC_CACHE: dict = {}


def truncated_ideal(Rt, eps, design_area_ratio_factor=2.0, gamma=1.2,
                    chamber=ChamberSpec()) -> BellGeometry:
    eps_d = eps * design_area_ratio_factor
    Md = mach_from_area_ratio(eps_d, gamma)
    key = (round(Md, 4), round(gamma, 4))
    if key not in _MOC_CACHE:
        try:
            _MOC_CACHE[key] = ideal_contour(Md, gamma)
        except (ValueError, ZeroDivisionError) as exc:
            raise RuntimeError(f"MOC kernel failed for design area ratio {eps_d:g} (M={Md:.2f}); "
                               "keep eps * design_area_ratio_factor below ~60") from exc
    ic = _MOC_CACHE[key]
    # rescale to the *requested* exit radius using the contour's own exit radius
    xs, ys, ts = ic.truncate_at_radius(sqrt(eps) * ic.y[-1] / sqrt(area_ratio(ic.M_exit, gamma)))
    xs, ys = xs * Rt, ys * Rt
    ys[-1] = Rt * sqrt(eps)
    xc, rc, xf = _chamber(Rt, chamber)
    x, r = _join(xc, rc, xs, ys)
    return BellGeometry("truncated_ideal",
                        {"area_ratio": eps, "design_area_ratio_factor": design_area_ratio_factor},
                        Rt, x, r, xf, degrees(ts[-1]), eps,
                        {"design_mach": ic.M_exit, "gamma_moc": gamma,
                         "theta_attach_deg": degrees(ic.theta_B), "moc_mass_error": ic.mass_error})


def dual_bell(Rt, base_area_ratio, extension_area_ratio, extension_angle_deg=None,
              base_length_fraction=0.8, chamber=ChamberSpec(), n=40) -> BellGeometry:
    if extension_area_ratio <= base_area_ratio:
        raise ValueError("dual bell: extension area ratio must exceed the base area ratio")
    bx, br, tn, te = _rao_divergent(Rt, base_area_ratio, base_length_fraction)
    th_ext = extension_angle_deg if extension_angle_deg is not None else te + 4.0
    if th_ext <= te:
        raise ValueError("dual bell: extension angle must exceed base exit angle (inflection)")
    Re2 = Rt * sqrt(extension_area_ratio)
    x2 = bx[-1] + (Re2 - br[-1]) / tan(radians(th_ext))
    ex = np.linspace(bx[-1], x2, n)[1:]
    er = br[-1] + (ex - bx[-1]) * tan(radians(th_ext))
    xc, rc, xf = _chamber(Rt, chamber)
    x, r = _join(xc, rc, np.concatenate([bx, ex]), np.concatenate([br, er]))
    return BellGeometry("dual_bell",
                        {"base_area_ratio": base_area_ratio, "extension_area_ratio": extension_area_ratio,
                         "extension_angle_deg": th_ext},
                        Rt, x, r, xf, th_ext, extension_area_ratio,
                        {"x_inflection": float(bx[-1]), "theta_e_base_deg": te, "theta_n_deg": tn})


# --------------------------------------------------------------------- aerospike
def aerospike(Rt, eps, truncation_fraction=0.25, gamma=1.2, chamber=ChamberSpec(),
              n=80) -> AerospikeGeometry:
    """Angelino (1964) approximate ideal plug contour, truncated with a flat base."""
    At = pi * Rt ** 2
    re = sqrt(eps * At / pi)
    Me = mach_from_area_ratio(eps, gamma)
    nu_e = prandtl_meyer(Me, gamma)
    Ms = np.concatenate([[1.0], np.geomspace(1.0005, Me, n - 1)])
    xs, rs = [], []
    for M in Ms:
        mu = asin(1 / M)
        alpha = nu_e - prandtl_meyer(M, gamma) + mu
        AR = area_ratio(M, gamma)
        r = re * sqrt(max(1 - AR * sin(alpha) / (eps * sin(mu)), 0.0))
        x = (re - r) * cos(alpha) / sin(alpha)
        xs.append(x); rs.append(r)
    xs, rs = np.array(xs), np.array(rs)
    x_full = xs[-1]
    x_base = xs[0] + truncation_fraction * (x_full - xs[0])
    keep = xs < x_base
    r_base = float(np.interp(x_base, xs, rs))
    px = np.append(xs[keep], x_base)
    pr = np.append(rs[keep], r_base)
    # Annular converging duct upstream of the inclined throat, aligned with the
    # throat flow direction (-nu_e) and sized for the chamber contraction ratio.
    Tp, Tc = np.array([px[0], pr[0]]), np.array([0.0, re])
    d = np.array([-cos(nu_e), sin(nu_e)])  # upstream direction
    nrm = (Tc - Tp) / np.linalg.norm(Tc - Tp)
    L_duct = 2.0 * np.linalg.norm(Tc - Tp) * sqrt(chamber.contraction_ratio)

    def inlet_area(w):
        A, B = Tp + L_duct * d - w * nrm, Tc + L_duct * d + w * nrm
        seg = B - A
        # area of the conical frustum swept by segment AB, normal to the duct axis d
        return pi * (A[1] + B[1]) * abs(seg[0] * d[1] - seg[1] * d[0]) / 1.0

    from scipy.optimize import brentq
    target = chamber.contraction_ratio * At
    w = brentq(lambda w: inlet_area(w) - target, -0.45 * np.linalg.norm(Tc - Tp), 50 * re)
    Ip, Ic = Tp + L_duct * d - w * nrm, Tc + L_duct * d + w * nrm
    return AerospikeGeometry("aerospike", {"area_ratio": eps, "truncation_fraction": truncation_fraction},
                             Rt, re, px, pr, tuple(Ip), tuple(Ic), nu_e, eps,
                             {"design_mach": Me, "gamma": gamma, "full_length": float(x_full - xs[0]),
                              "base_radius": r_base})


def _read_contour(spec, base_dir=None):
    """Contour points (x/Rt, r/Rt) from an inline list or a CSV file (two columns)."""
    if isinstance(spec, str):
        from pathlib import Path
        path = Path(spec)
        if not path.is_absolute() and base_dir is not None and not path.exists():
            path = Path(base_dir) / path
        rows = []
        for line in path.read_text().splitlines():
            parts = line.replace(";", ",").split(",")
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except (ValueError, IndexError):
                continue  # header / comment lines
        pts = np.array(rows)
    else:
        pts = np.array(spec, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
        raise ValueError("custom contour needs at least 3 (x, r) points")
    return pts


def custom(Rt, contour, chamber=ChamberSpec(), base_dir=None) -> BellGeometry:
    """User-designed divergent section.

    ``contour``: points (x/Rt, r/Rt) from the throat (0, 1) to the exit, normalised by
    the throat radius so the same shape can be re-sized by the thrust requirement.
    The chamber and converging section are generated as for every other topology.
    """
    pts = _read_contour(contour, base_dir)
    pts = pts[np.argsort(pts[:, 0])]
    if abs(pts[0, 0]) > 1e-6 or abs(pts[0, 1] - 1.0) > 1e-3:
        raise ValueError("custom contour must start at the throat, (x/Rt, r/Rt) = (0, 1)")
    if np.any(np.diff(pts[:, 0]) <= 0) or np.any(np.diff(pts[:, 1]) < -1e-9):
        raise ValueError("custom contour must have increasing x and non-decreasing r")
    dx, dr = pts[:, 0] * Rt, pts[:, 1] * Rt
    exit_angle = degrees(atan((dr[-1] - dr[-2]) / (dx[-1] - dx[-2])))
    eps = float(pts[-1, 1] ** 2)
    xc, rc, xf = _chamber(Rt, chamber)
    x, r = _join(xc, rc, dx, dr)
    label = contour if isinstance(contour, str) else "inline"
    return BellGeometry("custom", {"contour": label}, Rt, x, r, xf, exit_angle, eps,
                        {"n_points": len(pts)})


def build(topology: str, Rt: float, params: dict, chamber: ChamberSpec, gamma: float,
          base_dir=None):
    p = dict(params)
    if topology == "conical":
        return conical(Rt, p["area_ratio"], p.get("half_angle_deg", 15.0), chamber)
    if topology == "rao_bell":
        return rao_bell(Rt, p["area_ratio"], p.get("length_fraction", 0.8), chamber)
    if topology == "truncated_ideal":
        return truncated_ideal(Rt, p["area_ratio"], p.get("design_area_ratio_factor", 2.0), gamma, chamber)
    if topology == "dual_bell":
        return dual_bell(Rt, p["base_area_ratio"], p["extension_area_ratio"],
                         p.get("extension_angle_deg"), p.get("base_length_fraction", 0.8), chamber)
    if topology == "aerospike":
        return aerospike(Rt, p["area_ratio"], p.get("truncation_fraction", 0.25), gamma, chamber)
    if topology == "custom":
        return custom(Rt, p.get("contour") or p["contour_file"], chamber, base_dir)
    raise ValueError(f"unknown topology '{topology}'")
