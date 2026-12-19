"""Fast checks of the physics building blocks (no OpenFOAM needed)."""
from math import sqrt

import numpy as np
import pytest

from nozzleopt import geometry as geo
from nozzleopt.ambient import AmbientModel, Expression
from nozzleopt.atmosphere import atmosphere
from nozzleopt.mesh import build_mesh
from nozzleopt.mission import DEFAULT_CFD
from nozzleopt.moc import area_ratio, ideal_contour, mach_from_area_ratio
from nozzleopt.quasi1d import isentropic_table
from nozzleopt.thermo import FrozenGas, chamber_equilibrium, fit_frozen_gas


def test_standard_atmosphere():
    assert atmosphere(0)[0] == pytest.approx(101325, rel=1e-6)
    assert atmosphere(11000)[0] == pytest.approx(22700, rel=1e-3)  # geometric altitude
    assert atmosphere(11000)[1] == pytest.approx(216.77, abs=0.05)
    assert atmosphere(20000)[1] == pytest.approx(216.65, abs=0.05)


def _const_gamma_gas(gamma=1.25, M=22.0):
    cp_R = gamma / (gamma - 1)
    c = np.array([cp_R, 0, 0, 0, 0, 0, 0.0])
    return FrozenGas(M, c.copy(), c.copy(), 1e-6, 100.0, 0.7)


def test_quasi1d_matches_constant_gamma_theory():
    g = 1.25
    tab = isentropic_table(_const_gamma_gas(g), 5e6, 3500.0, n=2000)
    assert tab.p_star / 5e6 == pytest.approx((2 / (g + 1)) ** (g / (g - 1)), rel=2e-3)
    for eps in (4.0, 15.0, 40.0):
        M = mach_from_area_ratio(eps, g)
        p_theory = (1 + (g - 1) / 2 * M * M) ** (-g / (g - 1))
        assert tab.at_eps(eps)["p"] / 5e6 == pytest.approx(p_theory, rel=1e-2)


def test_rd107_chamber_equilibrium():
    ch = chamber_equilibrium("RP-1", "LOX", 2.51, 5.85e6)
    assert 3500 < ch.T < 3750
    assert ch.molar_mass == pytest.approx(23.2, abs=0.6)  # literature 23-25 g/mol
    gas = fit_frozen_gas(ch)
    assert gas.fit_error < 1e-3


@pytest.mark.parametrize("eps,gamma", [(9.0, 1.24), (25.0, 1.2), (50.0, 1.23)])
def test_moc_ideal_contour_conserves_mass(eps, gamma):
    c = ideal_contour(mach_from_area_ratio(eps, gamma), gamma)
    assert abs(c.mass_error) < 0.02
    assert c.y[-1] == pytest.approx(sqrt(area_ratio(c.M_exit, gamma)), rel=0.015)
    assert np.all(np.diff(c.x) > 0)


def test_rao_angles_monotone_in_length():
    tn6, te6 = geo.rao_angles(20, 0.6)
    tn9, te9 = geo.rao_angles(20, 0.9)
    assert tn6 > tn9 and te6 > te9


@pytest.mark.parametrize("topo,params", [
    ("conical", {"area_ratio": 15, "half_angle_deg": 15}),
    ("rao_bell", {"area_ratio": 20, "length_fraction": 0.8}),
    ("truncated_ideal", {"area_ratio": 20, "design_area_ratio_factor": 1.5}),
    ("dual_bell", {"base_area_ratio": 8, "extension_area_ratio": 20}),
    ("aerospike", {"area_ratio": 20, "truncation_fraction": 0.25}),
    ("custom", {"contour": [[0, 1], [0.2, 1.05], [1.0, 1.5], [3.0, 2.5], [5.0, 3.0]]}),
])
def test_geometry_and_mesh(topo, params):
    g = geo.build(topo, 0.05, params, geo.ChamberSpec(), 1.23)
    assert g.exit_diameter == pytest.approx(2 * 0.05 * sqrt(g.eps), rel=1e-6)
    bm = build_mesh(g, 12, DEFAULT_CFD)
    assert 500 < bm.n_cells < 50000
    assert "inlet" in bm.patches and "outlet" in bm.patches


def test_expression_sandbox():
    e = Expression("std_p(h) * exp(-t/10) + 0.01*F")
    assert e(h=0, t=0, F=100.0) == pytest.approx(101326.0)
    with pytest.raises(ValueError):
        Expression("x + t")


def test_function_ambient_thrust_coupling_converges():
    # back pressure depends on thrust, thrust depends on back pressure: F = 1e5 - 0.5*pa
    amb = AmbientModel.from_json({"mode": "function", "pressure_Pa": "1000 + 0.1*F",
                                  "burn_time_s": 1.0, "time_steps": 4, "fixed_point_iterations": 30})
    samples, _ = amb.schedule(lambda pa: (1e5 - 0.5 * pa, 1.0))
    pa = samples[-1].pressure
    assert pa == pytest.approx(1000 + 0.1 * (1e5 - 0.5 * pa), rel=1e-6)


def test_vehicle_ascent_climbs():
    amb = AmbientModel.from_json({"mode": "function", "pressure_Pa": "std_p(h)", "burn_time_s": 60,
                                  "time_steps": 60, "vehicle": {"initial_mass_kg": 1000, "engines": 1}})
    samples, summary = amb.schedule(lambda pa: (20000.0, 5.0))
    assert summary["burnout_altitude_m"] > 5000
    assert samples[-1].pressure < samples[0].pressure
