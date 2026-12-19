"""Axisymmetric method of characteristics: ideal (uniform-exit) nozzle contours.

Calorically perfect gas with an *effective* gamma (taken from the frozen gas fit).
Lengths are normalised by the throat radius.

Procedure (Zucrow & Hoffman, "Gas Dynamics" vol. 2, ch. 16):

* Kernel: the downstream throat circle of radius ``rho_d`` is the initial-expansion
  contour.  Starting from a short initial C- line just downstream of the throat,
  C- characteristics are marched from successive wall points (where the C+ from the
  previous line meets the arc) down to the axis, until the axis Mach number reaches
  the design exit Mach number at point E.  The wall point B of that last C- line is
  the attachment (inflection) point.
* Transition region: bounded by the last kernel C- line BE and the straight final
  C+ line from E (uniform flow, M = Me, theta = 0).  The flow field is filled in
  with C+/C- intersections and the wall is located on each C- line by requiring
  the mass flow between the axis and the wall to equal the throat mass flow.

The kernel mass flow is checked against the sonic throat mass flow (reported as
``mass_error``) to validate the characteristic network.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import asin, atan, cos, pi, radians, sin, sqrt, tan

import numpy as np
from scipy.optimize import brentq


def prandtl_meyer(M: float, g: float) -> float:
    a = sqrt((g + 1) / (g - 1))
    b = sqrt(max(M * M - 1.0, 0.0))
    return a * atan(b / a) - atan(b)


def inverse_prandtl_meyer(nu: float, g: float) -> float:
    if nu <= 0:
        return 1.0 + 1e-9
    return brentq(lambda M: prandtl_meyer(M, g) - nu, 1.0, 200.0, xtol=1e-12)


def area_ratio(M: float, g: float) -> float:
    return (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M * M)) ** ((g + 1) / (2 * (g - 1)))


def mach_from_area_ratio(eps: float, g: float) -> float:
    return brentq(lambda M: area_ratio(M, g) - eps, 1.0 + 1e-9, 100.0)


def _rhoV(M: float, g: float) -> float:
    """Mass flux normalised by rho0 * a0."""
    f = 1 + (g - 1) / 2 * M * M
    return M * f ** (-0.5) * f ** (-1 / (g - 1))


@dataclass
class Pt:
    x: float
    y: float
    th: float
    nu: float
    M: float
    mu: float


class _MOC:
    def __init__(self, g):
        self.g = g

    def pt(self, x, y, th, nu):
        M = inverse_prandtl_meyer(nu, self.g)
        return Pt(x, y, th, nu, M, asin(min(1.0, 1.0 / M)))

    @staticmethod
    def qm(p):  # C- source coefficient 1/(sqrt(M^2-1) - cot(theta))
        if abs(p.th) < 1e-12:
            return 0.0
        d = sqrt(p.M * p.M - 1) - 1 / tan(p.th)
        return 1.0 / d if abs(d) > 1e-9 else 0.0

    @staticmethod
    def qp(p):  # C+ source coefficient 1/(sqrt(M^2-1) + cot(theta))
        if abs(p.th) < 1e-12:
            return 0.0
        d = sqrt(p.M * p.M - 1) + 1 / tan(p.th)
        return 1.0 / d if abs(d) > 1e-9 else 0.0

    @staticmethod
    def _src(q, dy, y):
        return q * dy / y if y > 1e-12 else 0.0

    def interior(self, a, b, iters=2):
        """New point downstream of ``a`` (along C-) and ``b`` (along C+)."""
        sm, sp = tan(a.th - a.mu), tan(b.th + b.mu)
        qa, qb, ya, yb = self.qm(a), self.qp(b), a.y, b.y
        p = None
        for _ in range(iters + 1):
            x = (b.y - a.y + sm * a.x - sp * b.x) / (sm - sp)
            y = a.y + sm * (x - a.x)
            km = a.th + a.nu + self._src(qa, y - a.y, ya)
            kp = b.th - b.nu - self._src(qb, y - b.y, yb)
            p = self.pt(x, y, 0.5 * (km + kp), max(0.5 * (km - kp), 1e-9))
            sm = tan(0.5 * (a.th + p.th) - 0.5 * (a.mu + p.mu))
            sp = tan(0.5 * (b.th + p.th) + 0.5 * (b.mu + p.mu))
            qa, qb = 0.5 * (self.qm(a) + self.qm(p)), 0.5 * (self.qp(b) + self.qp(p))
            ya, yb = 0.5 * (a.y + p.y), 0.5 * (b.y + p.y)
        return p

    def axis(self, a):
        sm = tan(a.th - a.mu)
        x = a.x - a.y / sm
        nu = a.th + a.nu - self.qm(a)
        p = self.pt(x, 0.0, 0.0, max(nu, 1e-9))
        sm = tan(0.5 * (a.th - a.mu - p.mu))
        p.x = a.x - a.y / sm
        return p

    def wall_arc(self, b, rho, th_max, iters=2):
        """C+ from ``b`` meets the throat circle (centre (0, 1+rho), radius rho)."""
        sp, qb, yb = tan(b.th + b.mu), self.qp(b), b.y
        p = None
        for _ in range(iters + 1):
            f = lambda x: (1 + rho - sqrt(rho * rho - x * x)) - (b.y + sp * (x - b.x))
            x_max = rho * sin(th_max)
            if f(x_max) > 0:
                return None  # C+ passes beyond the end of the arc
            x = brentq(f, max(b.x, 0.0), x_max)
            y = 1 + rho - sqrt(rho * rho - x * x)
            th = asin(x / rho)
            kp = b.th - b.nu - self._src(qb, y - b.y, yb)
            p = self.pt(x, y, th, max(th - kp, 1e-9))
            sp = tan(0.5 * (b.th + p.th) + 0.5 * (b.mu + p.mu))
            qb, yb = 0.5 * (self.qp(b) + self.qp(p)), 0.5 * (b.y + p.y)
        return p

    def inverse_wall(self, line, x, y, th, iters=3):
        """Wall point at a prescribed location: trace its C+ back to ``line``."""
        p_w = None
        mu_w = None
        for _ in range(iters + 1):
            def miss(a, b, t):
                px, py = a.x + t * (b.x - a.x), a.y + t * (b.y - a.y)
                pth, pmu = a.th + t * (b.th - a.th), a.mu + t * (b.mu - a.mu)
                ang = pth + pmu if mu_w is None else 0.5 * (pth + pmu + th + mu_w)
                return y - (py + tan(ang) * (x - px))
            found = None
            for i in range(len(line) - 1):
                a, b = line[i], line[i + 1]
                fa, fb = miss(a, b, 0.0), miss(a, b, 1.0)
                if fa * fb <= 0:
                    t = brentq(lambda t: miss(a, b, t), 0.0, 1.0) if fa != fb else 0.0
                    found = (a, b, t)
                    break
            if found is None:
                return None
            a, b, t = found
            P = self.pt(a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
                        a.th + t * (b.th - a.th), a.nu + t * (b.nu - a.nu))
            q = self.qp(P) if p_w is None else 0.5 * (self.qp(P) + self.qp(p_w))
            yb = P.y if p_w is None else 0.5 * (P.y + y)
            kp = P.th - P.nu - self._src(q, y - P.y, yb)
            p_w = self.pt(x, y, th, max(th - kp, 1e-9))
            mu_w = p_w.mu
        return p_w, found

    def resample(self, line, n):
        """Re-distribute a characteristic line (wall -> axis) to ``n`` points."""
        s = np.concatenate([[0.0], np.cumsum([np.hypot(line[i + 1].x - line[i].x, line[i + 1].y - line[i].y)
                                              for i in range(len(line) - 1)])])
        su = np.linspace(0.0, s[-1], n)
        f = lambda attr: np.interp(su, s, [getattr(p, attr) for p in line])
        xs, ys, ths, nus = f("x"), f("y"), f("th"), f("nu")
        out = [self.pt(xs[i], ys[i], ths[i], nus[i]) for i in range(n)]
        out[0], out[-1] = line[0], line[-1]
        return out

    def backward(self, a, b, iters=2):
        """Point upstream of ``b`` on its C- and downstream of ``a`` on a C+."""
        sp, sm = tan(a.th + a.mu), tan(b.th - b.mu)
        qa, qb, ya, yb = self.qp(a), self.qm(b), a.y, b.y
        p = None
        for _ in range(iters + 1):
            x = (b.y - a.y + sp * a.x - sm * b.x) / (sp - sm)
            y = a.y + sp * (x - a.x)
            kp = a.th - a.nu - self._src(qa, y - a.y, ya)
            km = b.th + b.nu - self._src(qb, b.y - y, yb)
            p = self.pt(x, y, 0.5 * (km + kp), max(0.5 * (km - kp), 1e-9))
            sp = tan(0.5 * (a.th + p.th) + 0.5 * (a.mu + p.mu))
            sm = tan(0.5 * (b.th + p.th) - 0.5 * (b.mu + p.mu))
            qa, qb = 0.5 * (self.qp(a) + self.qp(p)), 0.5 * (self.qm(b) + self.qm(p))
            ya, yb = 0.5 * (a.y + p.y), 0.5 * (b.y + p.y)
        return p

    def seg_flux(self, p, q):
        """Mass flow (normalised, full 2*pi) crossing the segment p->q."""
        th = 0.5 * (p.th + q.th)
        rv = 0.5 * (_rhoV(p.M, self.g) + _rhoV(q.M, self.g))
        dx, dy = q.x - p.x, q.y - p.y
        return rv * (cos(th) * dy - sin(th) * dx) * 2 * pi * 0.5 * (p.y + q.y)


@dataclass
class IdealContour:
    x: np.ndarray  # wall, from throat (x=0, y=1) to exit; normalised by Rt
    y: np.ndarray
    theta: np.ndarray  # wall angle [rad]
    M_exit: float
    gamma: float
    theta_B: float  # attachment (max wall) angle [rad]
    mass_error: float  # kernel mass flow vs. sonic throat, relative

    def truncate_at_radius(self, r_exit: float):
        """Truncated ideal contour ending at radius ``r_exit`` (normalised)."""
        if r_exit >= self.y[-1]:
            return self.x, self.y, self.theta
        i = int(np.searchsorted(self.y, r_exit))
        f = (r_exit - self.y[i - 1]) / (self.y[i] - self.y[i - 1])
        xe = self.x[i - 1] + f * (self.x[i] - self.x[i - 1])
        te = self.theta[i - 1] + f * (self.theta[i] - self.theta[i - 1])
        return (np.append(self.x[:i], xe), np.append(self.y[:i], r_exit),
                np.append(self.theta[:i], te))


def ideal_contour(M_exit: float, gamma: float, rho_d: float = 0.382, n_char: int = 25,
                  n_transition: int = 60, theta_init_deg: float = 0.25,
                  theta_max_deg: float = 60.0, dtheta_deg: float = 0.1) -> IdealContour:
    m = _MOC(gamma)
    g = gamma
    # ---- initial C- line just downstream of the throat (2D corner approximation)
    th1 = radians(theta_init_deg)
    wx, wy = rho_d * sin(th1), 1 + rho_d - rho_d * cos(th1)
    M1 = inverse_prandtl_meyer(th1, g)
    slope = tan(th1 - asin(1 / M1))
    line = []
    for j in range(n_char):
        y = wy * (1 - j / (n_char - 1))
        th = th1 * y / wy
        line.append(m.pt(wx + (y - wy) / slope, y, th, 2 * th1 - th))
    wall = [Pt(0.0, 1.0, 0.0, 0.0, 1.0, pi / 2), line[0]]

    # ---- kernel: prescribed wall points along the throat arc (inverse wall process)
    th_max = radians(theta_max_deg)
    th_w = th1
    dth = radians(dtheta_deg)
    while True:
        th_w += dth
        if th_w > th_max:
            raise RuntimeError("throat arc exhausted before reaching exit Mach; "
                               "increase theta_max_deg")
        res = m.inverse_wall(line, rho_d * sin(th_w), 1 + rho_d - rho_d * cos(th_w), th_w)
        if res is None:
            raise RuntimeError("MOC: wall C+ does not intersect the previous C- line")
        w, (a, b, t) = res
        i0 = line.index(b)  # C+ from line[i0:] cross the new C- line
        new = [w]
        for j in range(i0, len(line)):
            try:
                pnew = m.interior(new[-1], line[j])
            except (ValueError, ZeroDivisionError):
                continue  # degenerate crossing near the axis: skip this C+
            if 0.0 < pnew.y < new[-1].y:
                new.append(pnew)
        new.append(m.axis(new[-1]))
        line = m.resample(new, n_char) if len(new) != n_char else new
        wall.append(w)
        if line[-1].M >= M_exit:
            break

    E, B = line[-1], line[0]
    Me = E.M
    BE = line[::-1]  # axis -> wall
    mdot = sum(m.seg_flux(BE[i], BE[i + 1]) for i in range(len(BE) - 1))
    mdot_throat = _rhoV(1.0, g) * pi
    mass_error = mdot / mdot_throat - 1.0

    # ---- transition region
    rv_e = _rhoV(Me, g)
    Re = sqrt(mdot / (rv_e * pi))
    mu_e = asin(1 / Me)
    nu_e = prandtl_meyer(Me, g)
    prev = BE
    tw = []
    for k in range(1, n_transition + 1):
        yq = Re * k / n_transition
        q = Pt(E.x + yq / tan(mu_e), yq, 0.0, nu_e, Me, mu_e)
        # march up this C- line, locating the wall streamline by mass conservation;
        # stop one point beyond the wall (points outside the nozzle are not needed)
        col = [q]
        cum = rv_e * pi * yq * yq
        found = None
        for j in range(1, len(prev)):
            try:
                col.append(m.backward(prev[j], col[j - 1]))
            except (ValueError, ZeroDivisionError):
                break
            f = abs(m.seg_flux(col[j - 1], col[j]))
            if cum + f >= mdot:
                t = (mdot - cum) / f if f > 0 else 0.0
                a, b = col[j - 1], col[j]
                found = (a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.th + t * (b.th - a.th))
                break
            cum += f
        if found is None:
            b = col[-1]
            found = (b.x, b.y, b.th)
        if len(col) < 2:
            col.append(prev[1])
        if k == n_transition:
            found = (q.x, q.y, 0.0)
        tw.append(found)
        prev = col

    xs = [p.x for p in wall] + [t[0] for t in tw]
    ys = [p.y for p in wall] + [t[1] for t in tw]
    ts = [p.th for p in wall] + [t[2] for t in tw]
    # enforce monotone x / y (numerical noise in the transition lattice)
    X, Y, T = [xs[0]], [ys[0]], [ts[0]]
    for x, y, t in zip(xs[1:], ys[1:], ts[1:]):
        if x > X[-1] and y >= Y[-1]:
            X.append(x); Y.append(y); T.append(t)
    return IdealContour(np.array(X), np.array(Y), np.array(T), Me, g, B.th, mass_error)
