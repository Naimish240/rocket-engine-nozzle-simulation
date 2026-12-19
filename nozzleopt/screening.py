"""Stage 1: quasi-1D screening of every design in the mission's design space."""
from __future__ import annotations

import json
from dataclasses import dataclass
from math import pi, sqrt

import numpy as np

from . import geometry as geo
from .mission import Mission
from .quasi1d import G0, IsentropicTable, divergence_factor, isentropic_table, separated_cf
from .thermo import FrozenGas, chamber_equilibrium, fit_frozen_gas


@dataclass
class GasModel:
    chamber: object
    gas: FrozenGas
    table: IsentropicTable
    gamma_eff: float  # effective constant gamma for MOC / Angelino / waveTransmissive


def gas_model(m: Mission) -> GasModel:
    ch = chamber_equilibrium(m.fuel, m.oxidizer, m.of_ratio, m.pc, m.Tc_override)
    gas = fit_frozen_gas(ch)
    tab = isentropic_table(gas, m.pc, ch.T)
    # effective gamma that reproduces the 1D pressure ratio at eps ~ 20
    s = tab.at_eps(20.0)
    from .moc import area_ratio
    from scipy.optimize import brentq
    from math import log

    def resid(g):
        # isentropic p/pc at the Mach number giving eps=20 for this gamma
        from .moc import mach_from_area_ratio
        M = mach_from_area_ratio(20.0, g)
        return log((1 + (g - 1) / 2 * M * M) ** (-g / (g - 1))) - log(s["p"] / m.pc)

    g_eff = brentq(resid, 1.05, 1.67)
    return GasModel(ch, gas, tab, g_eff)


def cf_point(g, tab: IsentropicTable, pa: float, losses: dict):
    """Thrust coefficient of geometry ``g`` at ambient pressure ``pa``.

    Returns (cf, mode string).
    """
    k = losses["separation_pressure_ratio"]
    if g.topology == "aerospike":
        pe = tab.at_eps(g.eps)["p"]
        eta = losses["aerospike_efficiency"]
        if pa > pe:  # altitude compensation: free jet boundary adapts to ambient
            eps_eff = max(1.0, tab.eps_at_p(pa))
            return eta * tab.cf(eps_eff, pa), "adapted"
        return eta * tab.cf(g.eps, pa), "underexpanded"
    if g.topology == "dual_bell":
        e1 = g.params["base_area_ratio"]
        lam2 = divergence_factor(g.exit_angle_deg)
        p2 = tab.at_eps(g.eps)["p"]
        if pa <= 0 or p2 >= k * pa:
            return lam2 * tab.cf(g.eps, pa), "extension_attached"
        lam1 = divergence_factor(g.meta["theta_e_base_deg"])
        cf, sep, _ = separated_cf(tab, e1, pa, k, lam1)
        return cf * (1 - losses["dual_bell_transition_loss"]), "base_mode" + ("_separated" if sep else "")
    lam = divergence_factor(g.exit_angle_deg)
    cf, sep, _ = separated_cf(tab, g.eps, pa, k, lam)
    return cf, "separated" if sep else "attached"


def evaluate(m: Mission, gm: GasModel, topology: str, params: dict) -> dict:
    tab = gm.table
    # shape is scale-free: size the throat from the CF at the sizing condition
    base = m.source.parent if m.source else None
    g1 = geo.build(topology, 1.0, params, m.chamber, gm.gamma_eff, base)
    if "throat_radius_m" in m.sizing:
        Rt = float(m.sizing["throat_radius_m"])
    else:
        if "at_altitude_m" in m.sizing:
            from .atmosphere import atmosphere
            pa_ref = atmosphere(m.sizing["at_altitude_m"])[0]
        else:
            pa_ref = float(m.sizing.get("at_pressure_Pa", 0.0))
        cf_ref, _ = cf_point(g1, tab, pa_ref, m.losses)
        Rt = sqrt(float(m.sizing["thrust_N"]) / (cf_ref * m.pc) / pi)
    g = geo.build(topology, Rt, params, m.chamber, gm.gamma_eff, base)
    At = pi * Rt ** 2
    mdot = m.pc * At / tab.c_star

    def engine(pa):
        return cf_point(g, tab, pa, m.losses)[0] * m.pc * At, mdot

    samples, mission_summary = m.ambient.schedule(engine)
    rec = {"topology": topology, "params": params, "Rt": Rt, "eps": g.eps,
           "length_m": g.length, "exit_diameter_m": g.exit_diameter, "mdot": mdot, "points": []}
    isp_avg = thrust_avg = 0.0
    for a in samples:
        cf, mode = cf_point(g, tab, a.pressure, m.losses)
        isp = cf * tab.c_star / G0
        rec["points"].append({"label": a.label, "t": a.t, "h": a.h, "v": a.v, "m": a.m, "pa": a.pressure,
                              "Ta": a.temperature, "weight": a.weight, "cf": cf, "isp": isp,
                              "thrust": cf * m.pc * At, "mode": mode})
        isp_avg += a.weight * isp
        thrust_avg += a.weight * cf * m.pc * At
    rec["isp_avg"] = isp_avg
    rec["thrust_avg"] = thrust_avg
    rec["mission"] = mission_summary
    rec["score"] = {
        "average_isp": isp_avg,
        "impulse": mission_summary.get("impulse_per_chamber_Ns", thrust_avg),
        "burnout_velocity": mission_summary.get("burnout_velocity_m_s"),
        "burnout_altitude": mission_summary.get("burnout_altitude_m"),
    }[m.objective]
    c = m.constraints
    viol = []
    if "max_exit_diameter_m" in c and g.exit_diameter > c["max_exit_diameter_m"] * (1 + 1e-9):
        viol.append(f"exit diameter {g.exit_diameter:.3f} m > {c['max_exit_diameter_m']}")
    if "max_length_m" in c and g.length > c["max_length_m"] * (1 + 1e-9):
        viol.append(f"length {g.length:.3f} m > {c['max_length_m']}")
    rec["feasible"] = not viol
    rec["violations"] = viol
    rec["meta"] = g.meta
    return rec, g


def design_id(rec: dict) -> str:
    p = rec["params"]
    short = {"area_ratio": "e", "half_angle_deg": "a", "length_fraction": "lf",
             "design_area_ratio_factor": "df", "base_area_ratio": "e1",
             "extension_area_ratio": "e2", "extension_angle_deg": "ax",
             "truncation_fraction": "tf", "base_length_fraction": "blf"}
    def fmt(k, v):
        if isinstance(v, (int, float)):
            return f"{short.get(k, k)}{v:g}"
        if isinstance(v, str):
            from pathlib import Path
            return Path(v).stem
        return "inline"
    parts = [fmt(k, v) for k, v in p.items()]
    return rec["topology"] + "_" + "_".join(parts)


def run_screening(m: Mission, log=print):
    gm = gas_model(m)
    log(f"chamber: T = {gm.chamber.T:.0f} K, M = {gm.chamber.molar_mass:.2f} kg/kmol, "
        f"c* = {gm.table.c_star:.0f} m/s, gamma_eff = {gm.gamma_eff:.4f}, "
        f"janaf fit error = {100 * gm.gas.fit_error:.2f} %")
    records, geoms = [], {}
    for topo, params in m.designs():
        try:
            rec, g = evaluate(m, gm, topo, params)
        except (ValueError, RuntimeError) as exc:
            log(f"  skipped {topo} {params}: {exc}")
            continue
        rec["id"] = design_id(rec)
        records.append(rec)
        geoms[rec["id"]] = g
    records.sort(key=lambda r: (not r["feasible"], -r["score"]))
    for i, r in enumerate(records):
        r["rank_1d"] = i + 1
    return gm, records, geoms


def select_finalists(m: Mission, records):
    n = int(m.cfd["finalists_per_topology"])
    out = []
    for topo in dict.fromkeys(r["topology"] for r in records):
        best = [r for r in records if r["topology"] == topo and r["feasible"]][:n]
        out.extend(best)
    return out


def write_screening(m: Mission, gm: GasModel, records, outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "screening.csv", "w") as f:
        f.write(f"rank,id,topology,feasible,score[{m.objective}],isp_avg_s,isp_min_s,isp_max_s,"
                "thrust_avg_N,Rt_m,eps,length_m,exit_diameter_m,violations\n")
        for r in records:
            isps = [p["isp"] for p in r["points"]]
            f.write(f"{r['rank_1d']},{r['id']},{r['topology']},{r['feasible']},{r['score']:.4g},"
                    f"{r['isp_avg']:.2f},{min(isps):.2f},{max(isps):.2f},{r['thrust_avg']:.1f},"
                    f"{r['Rt']:.5f},{r['eps']:.3f},{r['length_m']:.4f},{r['exit_diameter_m']:.4f},"
                    f"\"{'; '.join(r['violations'])}\"\n")
    summary = {
        "mission": m.name,
        "objective": m.objective,
        "ambient_mode": m.ambient.mode,
        "chamber": {"T_K": gm.chamber.T, "p_Pa": m.pc, "molar_mass": gm.chamber.molar_mass,
                    "composition": gm.chamber.composition, "c_star": gm.table.c_star,
                    "gamma_eff": gm.gamma_eff, "janaf_fit_error": gm.gas.fit_error},
        "designs": [dict(r, points=_thin(r["points"])) for r in records],
    }
    (outdir / "screening.json").write_text(json.dumps(summary, indent=2, default=float))


def _thin(points, n=40):
    if len(points) <= n:
        return points
    idx = np.unique(np.linspace(0, len(points) - 1, n).round().astype(int))
    return [points[i] for i in idx]
