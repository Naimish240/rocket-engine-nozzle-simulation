"""Ambient-pressure ramp in a single CFD run, optionally coupled two-way to the vehicle.

A real ascent changes the ambient pressure over tens of seconds, while the nozzle flow
settles in about a millisecond. The ramp therefore uses *time compression*: the CFD run is
split into stages, and between stages the far-field ambient (``fieldInf`` of the
waveTransmissive pressure condition, and the far-field temperature) is stepped to its
next value. Each stage is long enough (``segment_near_field_flow_throughs``) for the nozzle
and the near plume to settle, so every stage is a quasi-steady snapshot. The whole
run, played back, shows the plume opening up as the vehicle climbs.

Stages:  settle (p_a at from_t)  ->  N ramp segments  ->  hold (p_a at to_t)

Coupling
--------
``one_way``   p_a for each segment comes from the design's own 1D trajectory.
``two_way``   after each segment the CFD thrust and mass flow (averaged over the last
              ``segment_average_fraction`` of the segment) advance the vehicle over the
              segment's mission time span (mass, drag, gravity), then the mission's
              ambient expression is evaluated with the new altitude/velocity/mass/thrust
              to give the next p_a.  The trajectory is then driven by the CFD itself.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from math import ceil, log
from pathlib import Path

import numpy as np

G0 = 9.80665
FAR_PATCHES = ("outlet", "outlet_r", "entrain")

DEFAULT_RAMP = {
    "coupling": "two_way",                      # two_way | one_way
    "from_t": 0.0,                              # mission time window [s]
    "to_t": None,                               # None = end of burn
    "segments": "auto",                         # or an integer
    "max_pressure_step_per_flow_through": 0.10,  # |d ln p_a| allowed per segment (auto)
    "segment_near_field_flow_throughs": 1.5,    # CFD length of each segment
    "settle_flow_throughs": 1.5,                # whole-domain flow-throughs before the ramp
    "hold_flow_throughs": 1.0,                  # whole-domain flow-throughs at the end
    "segment_average_fraction": 0.5,            # thrust is averaged over this tail of a segment
    "vehicle_substep_s": 0.25,                  # mission-time step for the vehicle update
    "box_pressure_margin": 0.8,                 # size the plume box for margin * min p_a
}


def ramp_config(cfd: dict) -> dict:
    user = dict(cfd.get("ambient_ramp") or {})
    user.pop("status", None)
    user.pop("estimate_on_this_machine", None)
    unknown = set(user) - set(DEFAULT_RAMP)
    if unknown:
        raise ValueError(f"cfd.ambient_ramp: unknown keys {sorted(unknown)}; allowed {sorted(DEFAULT_RAMP)}")
    c = {**DEFAULT_RAMP, **user}
    if c["coupling"] not in ("one_way", "two_way"):
        raise ValueError("cfd.ambient_ramp.coupling must be 'one_way' or 'two_way'")
    return c


def validate(m) -> None:
    """Check that a mission with cfd.ambient_ramp can be ramped."""
    c = ramp_config(m.cfd)
    if m.ambient.mode != "function":
        raise ValueError("cfd.ambient_ramp needs ambient mode 'function' (a pressure history to follow)")
    if c["to_t"] is not None and c["to_t"] <= c["from_t"]:
        raise ValueError("cfd.ambient_ramp: to_t must be larger than from_t")


# ------------------------------------------------------------------------- planning
@dataclass
class Stage:
    kind: str           # settle | segment | hold
    index: int
    tau_start: float    # CFD time window [s]
    tau_end: float
    t_mission: float    # mission time at the start of the stage [s]
    dt_mission: float   # mission time covered (0 for settle / hold)
    pa_1d: float        # ambient from the 1D trajectory at t_mission (floored)
    Ta_1d: float


def _interp(points, key, t):
    ts = np.array([p["t"] for p in points])
    vs = np.array([p[key] if p.get(key) is not None else np.nan for p in points], dtype=float)
    return float(np.interp(t, ts, vs))


def plan(m, rec, case_info: dict, frames: int = 60) -> dict:
    """Build the stage schedule for one design from its 1D trajectory and its case."""
    c = ramp_config(m.cfd)
    pts = rec["points"]
    t_end = pts[-1]["t"]
    t0 = float(c["from_t"])
    t1 = float(c["to_t"]) if c["to_t"] is not None else t_end
    t1 = min(t1, t_end)
    floor = float(m.cfd["min_ambient_pressure_Pa"])
    window = [p for p in pts if t0 <= p["t"] <= t1]
    ln_p = np.log([max(p["pa"], floor) for p in window])
    tv = float(np.sum(np.abs(np.diff(ln_p)))) if len(ln_p) > 1 else 0.0
    if c["segments"] == "auto":
        n = int(np.clip(ceil(tv / c["max_pressure_step_per_flow_through"]), 2, 400))
    else:
        n = int(c["segments"])
    max_step = tv / n
    warnings = []
    if max_step > 1.5 * c["max_pressure_step_per_flow_through"]:
        warnings.append(f"pressure changes by up to {100 * max_step:.0f} % per segment; the plume may lag "
                        f"the ambient (raise 'segments' for quasi-steady snapshots)")

    u_e = case_info["u_exit_m_s"]
    De = 2 * case_info["exit_radius_m"]
    t_near = (case_info["x_exit_m"] - case_info["x_in_m"] + 3 * De) / u_e
    t_dom = (case_info["x_end_m"] - case_info["x_in_m"]) / u_e
    tau_seg = c["segment_near_field_flow_throughs"] * t_near
    tau_settle = c["settle_flow_throughs"] * t_dom
    tau_hold = c["hold_flow_throughs"] * t_dom
    # OpenFOAM only writes on its write grid, so put every stage boundary on that grid
    # (otherwise each restart re-runs from the previous write). The grid spacing divides
    # a segment into an integer number of writes, chosen to give about ``frames`` frames.
    total_est = tau_settle + n * tau_seg + tau_hold
    per_seg = max(1, int(round(frames * tau_seg / total_est)))
    dt_w = tau_seg / per_seg
    tau_settle = max(1, ceil(tau_settle / dt_w - 1e-9)) * dt_w
    tau_hold = max(1, ceil(tau_hold / dt_w - 1e-9)) * dt_w
    dt = (t1 - t0) / n

    stages = []

    def add(kind, idx, a, b, tm, dtm):
        pa = max(_interp(pts, "pa", tm), floor)
        stages.append(Stage(kind, idx, a, b, tm, dtm, pa, _interp(pts, "Ta", tm)))

    add("settle", 0, 0.0, tau_settle, t0, 0.0)
    for k in range(n):
        a = tau_settle + k * tau_seg
        add("segment", k + 1, a, a + tau_seg, t0 + k * dt, dt)
    a = tau_settle + n * tau_seg
    add("hold", n + 1, a, a + tau_hold, t1, 0.0)
    return {
        "config": c, "from_t": t0, "to_t": t1, "segments": n, "total_log_pressure_change": tv,
        "max_log_pressure_step": max_step, "near_field_flow_through_s": t_near,
        "domain_flow_through_s": t_dom, "cfd_end_time_s": stages[-1].tau_end,
        "write_interval_s": dt_w, "n_writes": int(round(stages[-1].tau_end / dt_w)),
        "min_pressure_1d_Pa": float(np.exp(ln_p.min())) if len(ln_p) else floor,
        "warnings": warnings, "stages": [asdict(s) for s in stages],
        "start_state": {"h": _interp(pts, "h", t0) if pts[0].get("h") is not None else 0.0,
                        "v": _interp(pts, "v", t0) if pts[0].get("v") is not None else 0.0,
                        "m": _interp(pts, "m", t0) if pts[0].get("m") is not None else 0.0},
        "engine_1d": {"pa": [p["pa"] for p in pts], "thrust": [p["thrust"] for p in pts],
                      "isp": [p["isp"] for p in pts]},
        "trajectory_1d": [{k: p.get(k) for k in ("t", "h", "v", "m", "pa", "thrust", "isp")} for p in pts],
    }


def ramp_box_pressure(m, rec) -> float:
    """Pressure to size the plume box for (lowest ambient of the window, with margin)."""
    c = ramp_config(m.cfd)
    t0 = float(c["from_t"])
    t1 = float(c["to_t"]) if c["to_t"] is not None else rec["points"][-1]["t"]
    window = [p["pa"] for p in rec["points"] if t0 <= p["t"] <= t1] or [rec["points"][-1]["pa"]]
    return max(min(window) * c["box_pressure_margin"], float(m.cfd["min_ambient_pressure_Pa"]))


# ----------------------------------------------------------------- case-side scripts
RAMP_TOOLS = """#!/bin/bash
# Generated by nozzleopt: building blocks of an ambient-ramp run.
#   ./ramp_tools.sh prepare           mesh + initial fields (+ decomposePar)
#   ./ramp_tools.sh segment <endTime> run rhoCentralFoam from the latest time to endTime
#   ./ramp_tools.sh finish            reconstructPar
# The ambient is changed between segments by nozzleopt (python -m nozzleopt case <dir>).
cd "${0%/*}" || exit 1
mkdir -p logs
LOG_EVERY=${LOG_EVERY:-100}
thin_log() {
    awk -v n="$LOG_EVERY" '/^Time = /{k++} /ExecutionTime/{ex=$0}
        k==0 || k%n==1 || /FOAM|rror|arning|nan|^End|^#|^--> |sigFpe|xception/ {print; fflush()} END{print ex}'
}
NP=$(foamDictionary -entry numberOfSubdomains -value system/decomposeParDict)
MPI_FLAGS=""
mpirun --version 2>/dev/null | grep -q "Open MPI" && MPI_FLAGS="--oversubscribe"

case "$1" in
  prepare)
    blockMesh > logs/blockMesh.log 2>&1 || { echo "blockMesh failed"; exit 1; }
    checkMesh > logs/checkMesh.log 2>&1
    rm -rf 0 && cp -r 0.orig 0
    setFields > logs/setFields.log 2>&1 || { echo "setFields failed"; exit 1; }
    if [ "$NP" -gt 1 ]; then decomposePar -force > logs/decomposePar.log 2>&1; fi
    echo "... prepared"
    ;;
  segment)
    foamDictionary -entry endTime -set "$2" system/controlDict > /dev/null
    if [ "$NP" -gt 1 ]; then
        mpirun $MPI_FLAGS -np "$NP" rhoCentralFoam -parallel 2>&1 | thin_log >> logs/rhoCentralFoam.log
    else
        rhoCentralFoam 2>&1 | thin_log >> logs/rhoCentralFoam.log
    fi
    exit ${PIPESTATUS[0]}
    ;;
  finish)
    if [ "$NP" -gt 1 ]; then reconstructPar > logs/reconstructPar.log 2>&1 && rm -rf processor*; fi
    echo "... finished"
    ;;
  *) echo "usage: $0 prepare | segment <endTime> | finish"; exit 1 ;;
esac
"""


def write_ramp_files(case: Path, ramp_plan: dict):
    (case / "ramp.json").write_text(json.dumps(ramp_plan, indent=2, default=float))
    (case / "ramp_tools.sh").write_text(RAMP_TOOLS)
    (case / "ramp_tools.sh").chmod(0o755)


# --------------------------------------------------------- far-field ambient update
def _latest_time_dirs(case: Path):
    roots = sorted(case.glob("processor*")) or [case]
    out = []
    for r in roots:
        times = []
        for d in r.iterdir():
            if d.is_dir():
                try:
                    times.append((float(d.name), d))
                except ValueError:
                    pass
        if times:
            out.append(max(times)[1])
    return out


def _patch_block(text: str, patch: str):
    """(start, end) of a patch's {...} block inside boundaryField, or None."""
    mt = re.search(r"\n\s*" + re.escape(patch) + r"\s*\n\s*\{", text)
    if not mt:
        return None
    i = mt.end() - 1
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return i, j + 1
    return None


def set_far_field(text: str, field: str, value: float) -> tuple[str, int]:
    """Set the ambient value of the far-field patches in a field file's text.

    p: ``fieldInf`` (waveTransmissive outlet), ``value`` (fixedValue sides), ``p0`` (totalPressure);
    T: ``inletValue`` (inletOutlet) and ``T0`` (totalTemperature).
    Returns (new text, number of patches changed).
    """
    keys = ([("fieldInf", f"{value:.8g}"), ("p0", f"uniform {value:.8g}")] if field == "p" else
            [("inletValue", f"uniform {value:.8g}"), ("T0", f"uniform {value:.8g}")])
    changed = 0
    for patch in FAR_PATCHES:
        blk = _patch_block(text, patch)
        if not blk:
            continue
        a, b = blk
        body = text[a:b]
        hit = 0
        if field == "p" and re.search(r"\btype\s+fixedValue;", body):  # fixed ambient sides
            body, n = re.subn(r"(\n\s*value\s+)uniform[^;]+;", lambda mm: mm.group(1) + f"uniform {value:.8g};",
                              body, count=1)
            hit += n
        for key, fmt in keys:
            body, n = re.subn(r"(\n\s*" + key + r"\s+)[^;]+;", lambda mm: mm.group(1) + fmt + ";", body, count=1)
            hit += n
        if hit:
            text = text[:a] + body + text[b:]
            changed += 1
    return text, changed


def set_ambient(case: Path, pa: float, Ta: float) -> int:
    """Write the new far-field ambient into the latest time directory (all processors)."""
    n = 0
    for d in _latest_time_dirs(case):
        for field, val in (("p", pa), ("T", Ta)):
            f = d / field
            if f.exists():
                new, k = set_far_field(f.read_text(), field, val)
                f.write_text(new)
                n += k
    if n == 0:
        raise RuntimeError(f"could not find far-field patches to update in {case}")
    # the engine force integral is relative to pRef = ambient: the wall + injector surface is
    # open at the exit, so pRef must follow p_a for the thrust to be right
    cd = case / "system" / "controlDict"
    txt, k = re.subn(r"(\n\s*pRef\s+)[^;]+;", lambda mm: mm.group(1) + f"{pa:.8g};", cd.read_text())
    if k != 1:
        raise RuntimeError("could not update pRef of the engineForce function object")
    cd.write_text(txt)
    return n


# ------------------------------------------------------------------ orchestration
def run_ramp(case: Path, image: str, native: bool = False, log=print) -> dict:
    """Run (or resume) the staged ambient ramp of ``case``; returns the ramp state."""
    from . import post, runner
    from .mission import load_mission

    case = case.resolve()
    info = json.loads((case / "case.json").read_text())
    rp = json.loads((case / "ramp.json").read_text())
    c = rp["config"]
    two_way = c["coupling"] == "two_way"
    amb = load_mission(info["mission_file"]).ambient if two_way else None
    eng = rp["engine_1d"]
    order = np.argsort(eng["pa"])
    pa_grid = np.array(eng["pa"])[order]

    def thrust_1d(pa):
        return float(np.interp(pa, pa_grid, np.array(eng["thrust"])[order]))

    def isp_1d(pa):
        return float(np.interp(pa, pa_grid, np.array(eng["isp"])[order]))

    state_file = case / "ramp_state.json"
    if state_file.exists():
        st = json.loads(state_file.read_text())
        log(f"    resuming ramp after stage {st['done']} of {len(rp['stages']) - 1}")
    else:
        st = {"done": -1, "vehicle": dict(rp["start_state"]), "last_F": None, "last_mdot": None,
              "pa": rp["stages"][0]["pa_1d"], "Ta": rp["stages"][0]["Ta_1d"], "rows": []}
    floor = float(info["cfd"]["min_ambient_pressure_Pa"])
    for w in rp["warnings"]:
        log(f"    warning: {w}")
    log(f"    ramp: {rp['segments']} segments, mission t {rp['from_t']:g} -> {rp['to_t']:g} s, "
        f"CFD end time {rp['cfd_end_time_s'] * 1e3:.2f} ms ({c['coupling']})")

    with runner.Session(case, image, native, log) as sess:
        if st["done"] < 0 and not (case / "constant" / "polyMesh").exists():
            sess.run("./ramp_tools.sh prepare")
        for stage in rp["stages"]:
            k = stage["index"]
            if k <= st["done"]:
                continue
            veh = st["vehicle"]
            # ---- ambient for this stage
            if stage["kind"] == "settle":
                pa, Ta = stage["pa_1d"], stage["Ta_1d"]
            elif two_way:
                F = st["last_F"] if st["last_F"] is not None else thrust_1d(st["pa"])
                md = st["last_mdot"] or 0.0
                pa = max(amb.pressure_at(stage["t_mission"], veh["h"], veh["v"], veh["m"], F, md), floor)
                Ta = amb.temperature_at(stage["t_mission"], veh["h"], veh["v"], veh["m"], F, md)
            else:
                pa, Ta = stage["pa_1d"], stage["Ta_1d"]
            if k > 0 and (abs(pa - st["pa"]) > 1e-9 * st["pa"] or abs(Ta - st["Ta"]) > 1e-9):
                set_ambient(case, pa, Ta)
            st["pa"], st["Ta"] = pa, Ta
            log(f"    stage {k:3d}/{len(rp['stages']) - 1} {stage['kind']:7s} mission t = {stage['t_mission']:7.2f} s"
                f"  p_a = {pa / 1e3:8.3f} kPa  T_a = {Ta:6.1f} K  -> CFD t = {stage['tau_end'] * 1e3:.3f} ms")
            sess.run(f"./ramp_tools.sh segment {stage['tau_end']:.12g}")
            # ---- measure the quasi-steady thrust at the end of the stage
            span = stage["tau_end"] - stage["tau_start"]
            w = post.window(case, stage["tau_end"] - c["segment_average_fraction"] * span, stage["tau_end"])
            st["last_F"], st["last_mdot"] = w["thrust_N"], w["mdot_kg_s"]
            row = {"stage": k, "kind": stage["kind"], "tau_start": stage["tau_start"],
                   "tau_end": stage["tau_end"], "t_mission": stage["t_mission"],
                   "dt_mission": stage["dt_mission"], "pa": pa, "Ta": Ta,
                   "h": veh["h"], "v": veh["v"], "m": veh["m"],
                   "thrust_cfd": w["thrust_N"], "mdot_cfd": w["mdot_kg_s"], "isp_cfd": w["isp_s"],
                   "unsteadiness": w["unsteadiness"], "thrust_1d": thrust_1d(pa), "isp_1d": isp_1d(pa)}
            st["rows"].append(row)
            log(f"              thrust {w['thrust_N'] / 1e3:9.2f} kN (1D {row['thrust_1d'] / 1e3:9.2f})"
                f"  Isp {w['isp_s']:6.1f} s (1D {row['isp_1d']:6.1f})  mdot {w['mdot_kg_s']:7.2f} kg/s")
            # ---- advance the vehicle over this segment's mission time
            if stage["kind"] == "segment":
                if two_way and amb.vehicle:
                    n_sub = max(1, int(ceil(stage["dt_mission"] / c["vehicle_substep_s"])))
                    h, v, mm = veh["h"], veh["v"], veh["m"]
                    for _ in range(n_sub):
                        h, v, mm = amb.vehicle_step(h, v, mm, w["thrust_N"], w["mdot_kg_s"],
                                                    stage["dt_mission"] / n_sub)
                    st["vehicle"] = {"h": h, "v": v, "m": mm}
                else:
                    t_next = stage["t_mission"] + stage["dt_mission"]
                    tr = rp["trajectory_1d"]
                    st["vehicle"] = {key: _interp(tr, key, t_next) if tr[0].get(key) is not None else 0.0
                                     for key in ("h", "v", "m")}
            st["done"] = k
            state_file.write_text(json.dumps(st, indent=2, default=float))
        sess.run("./ramp_tools.sh finish")
    write_history(case, rp, st)
    return st


def write_history(case: Path, rp: dict, st: dict):
    """ramp_history.csv + trajectory plot (CFD-coupled vs 1D)."""
    rows = st["rows"]
    cols = ["stage", "kind", "t_mission", "pa", "Ta", "h", "v", "m", "thrust_cfd", "thrust_1d",
            "isp_cfd", "isp_1d", "mdot_cfd", "unsteadiness", "tau_start", "tau_end"]
    with open(case / "ramp_history.csv", "w") as f:
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[k]) if isinstance(r[k], str) else f"{r[k]:.8g}" for k in cols) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = rp["from_t"], rp["to_t"]
    pad = 0.05 * (hi - lo)
    tr = [p for p in rp["trajectory_1d"] if lo - pad <= p["t"] <= hi + pad]  # plot the ramp window
    t1 = [p["t"] for p in tr]
    tc = [r["t_mission"] for r in rows]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    ax[0, 0].plot(t1, [p["pa"] / 1e3 for p in tr], "C0-", label="1D trajectory")
    ax[0, 0].plot(tc, [r["pa"] / 1e3 for r in rows], "C3o-", ms=3, label=f"CFD ramp ({rp['config']['coupling']})")
    ax[0, 0].set_ylabel("ambient p_a [kPa]")
    ax[0, 0].legend()
    if tr[0].get("h") is not None:
        ax[0, 1].plot(t1, [p["h"] / 1e3 for p in tr], "C0-")
        ax[0, 1].plot(tc, [r["h"] / 1e3 for r in rows], "C3o-", ms=3)
    ax[0, 1].set_ylabel("altitude [km]")
    ax[1, 0].plot(t1, [p["thrust"] / 1e3 for p in tr], "C0-")
    ax[1, 0].plot(tc, [r["thrust_cfd"] / 1e3 for r in rows], "C3o-", ms=3)
    ax[1, 0].set_ylabel("thrust per chamber [kN]")
    ax[1, 1].plot(t1, [p["isp"] for p in tr], "C0-")
    ax[1, 1].plot(tc, [r["isp_cfd"] for r in rows], "C3o-", ms=3)
    ax[1, 1].set_ylabel("Isp [s]")
    for a in ax[1]:
        a.set_xlabel("mission time [s]")
    for a in ax.flat:
        a.grid(alpha=0.3)
        a.set_xlim(lo - pad, hi + pad)
    fig.suptitle("Ambient ramp: CFD-coupled stages vs the 1D trajectory")
    fig.tight_layout()
    fig.savefig(case.parent / "screenshots" / "ramp_trajectory.png", dpi=130)
    plt.close(fig)
