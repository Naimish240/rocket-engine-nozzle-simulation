"""Ambient-ramp building blocks: far-field editing and the stage plan."""
from math import ceil, exp, log
from types import SimpleNamespace

import pytest

from nozzleopt.ramp import plan, ramp_config, set_far_field

P_FILE = """
boundaryField
{
    inlet
    {
        type            totalPressure;
        p0              uniform 5850000;
        value           uniform 5800000;
    }
    outlet
    {
        type            waveTransmissive;
        field           p;
        fieldInf        101325;
        lInf            4.7;
        value           nonuniform List<scalar> 3(101000 101200 101325);
    }
    outlet_r
    {
        type            fixedValue;
        value           uniform 101325;
    }
    entrain
    {
        type            fixedValue;
        value           uniform 101325;
    }
}
"""

T_FILE = """
boundaryField
{
    outlet
    {
        type            inletOutlet;
        inletValue      uniform 288.15;
        value           nonuniform List<scalar> 2(300 310);
    }
    outlet_r
    {
        type            inletOutlet;
        inletValue      uniform 288.15;
        value           uniform 288.15;
    }
}
"""


def test_set_far_field_pressure_only_touches_ambient_values():
    new, n = set_far_field(P_FILE, "p", 50000.0)
    assert n == 3
    assert "fieldInf        50000;" in new
    assert new.count("uniform 50000;") == 2  # both fixedValue sides
    assert "p0              uniform 5850000;" in new  # chamber inlet untouched
    assert "nonuniform List<scalar> 3(101000 101200 101325)" in new  # outlet field untouched


def test_set_far_field_temperature():
    new, n = set_far_field(T_FILE, "T", 230.0)
    assert n == 2
    assert new.count("inletValue      uniform 230;") == 2
    assert "nonuniform List<scalar> 2(300 310)" in new


def _fake(pts, **ramp):
    m = SimpleNamespace(cfd={"min_ambient_pressure_Pa": 1000.0, "ambient_ramp": ramp})
    rec = {"points": pts}
    info = {"u_exit_m_s": 3000.0, "exit_radius_m": 0.4, "x_exit_m": 1.0, "x_in_m": -0.5, "x_end_m": 6.0}
    return m, rec, info


def test_plan_segments_and_contiguous_stages():
    tau = 10.0
    pts = [{"t": float(t), "pa": 101325 * exp(-t / tau), "Ta": 280.0, "h": 100.0 * t, "v": 10.0 * t,
            "m": 1e5 - t, "thrust": 2e5, "isp": 300.0} for t in range(0, 21)]
    m, rec, info = _fake(pts, from_t=0, to_t=20)
    rp = plan(m, rec, info)
    expected_n = ceil(log(exp(20 / tau)) / ramp_config(m.cfd)["max_pressure_step_per_flow_through"] - 1e-9)
    assert rp["segments"] == expected_n
    st = rp["stages"]
    assert st[0]["kind"] == "settle" and st[-1]["kind"] == "hold" and len(st) == expected_n + 2
    for a, b in zip(st[:-1], st[1:]):
        assert b["tau_start"] == pytest.approx(a["tau_end"])
    assert st[-1]["pa_1d"] == pytest.approx(101325 * exp(-2.0), rel=1e-3)
    assert sum(s["dt_mission"] for s in st) == pytest.approx(20.0)
    assert not rp["warnings"]


def test_plan_warns_when_too_few_segments_and_floors_pressure():
    pts = [{"t": float(t), "pa": 101325 * exp(-t), "Ta": 250.0, "h": None, "v": None, "m": None,
            "thrust": 1.0, "isp": 1.0} for t in range(0, 11)]
    m, rec, info = _fake(pts, segments=2)
    rp = plan(m, rec, info)
    assert rp["warnings"]
    assert rp["stages"][-1]["pa_1d"] == pytest.approx(1000.0)  # min_ambient_pressure_Pa floor


def test_ramp_config_rejects_unknown_keys():
    with pytest.raises(ValueError):
        ramp_config({"ambient_ramp": {"segmnets": 4}})


def test_set_ambient_updates_fields_and_force_reference(tmp_path):
    from nozzleopt.ramp import set_ambient
    (tmp_path / "system").mkdir()
    (tmp_path / "system" / "controlDict").write_text(
        "functions\n{\n    engineForce\n    {\n        type forces;\n        pRef            101325;\n    }\n}\n")
    for t in ("0.001", "0.002"):
        d = tmp_path / t
        d.mkdir()
        (d / "p").write_text(P_FILE)
        (d / "T").write_text(T_FILE)
    assert set_ambient(tmp_path, 60000.0, 250.0) == 5  # 3 p patches + 2 T patches, latest time only
    assert "pRef            60000;" in (tmp_path / "system" / "controlDict").read_text()
    assert "fieldInf        60000;" in (tmp_path / "0.002" / "p").read_text()
    assert "fieldInf        101325;" in (tmp_path / "0.001" / "p").read_text()
