"""CFD post-processing: thrust, mass flow and Isp from the function-object output.

Thrust follows from a momentum balance over the engine interior:

    F = -F_x(gas on inlet + walls, relative to p_a) + mdot * u_inlet

The first term is the ``forces`` function object on the injector face (``inlet``)
and all engine walls; the second removes the inlet momentum that the boundary
condition supplies (a real injector adds almost none).  Wedge values are scaled by
360 / wedge angle.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

G0 = 9.80665


def _read_dat(path: Path):
    """Read an OpenFOAM .dat file (comments '#', vectors in parentheses)."""
    rows = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        vals = line.replace("(", " ").replace(")", " ").split()
        try:
            rows.append([float(v) for v in vals])
        except ValueError:
            continue
    return np.array(rows)


def _files(case: Path, fo: str, fname: str):
    """All history files of a function object, oldest first.

    A restart writes ``<fo>/<startTime>/<name>.dat``; if that folder already exists (a
    run restarted from the same time) OpenFOAM writes ``<name>_<startTime>.dat`` beside it.
    Ordering by modification time makes the newest run win where restarts overlap.
    """
    stem, ext = fname.rsplit(".", 1)
    hits = [h for h in (case / "postProcessing" / fo).glob(f"*/{stem}*.{ext}")
            if h.name == fname or h.name.startswith(stem + "_")]
    return sorted(hits, key=lambda h: h.stat().st_mtime)


def _find(case: Path, fo: str, fname: str):
    hits = _files(case, fo, fname)
    if not hits:
        raise FileNotFoundError(f"no postProcessing/{fo}/*/{fname} in {case}")
    return np.vstack([d for d in (_read_dat(h) for h in hits) if d.size])


def _header(case: Path, fo: str, fname: str):
    for hit in _files(case, fo, fname):
        for line in hit.read_text().splitlines():
            if line.startswith("#") and "Time" in line:
                return line.lstrip("#").split()
    return []


def _latest(a):
    """Sort by time; where a restart re-ran a stretch, keep the later (re-run) samples."""
    rev = a[::-1]
    _, idx = np.unique(rev[:, 0], return_index=True)
    return rev[idx]


def histories(case: Path):
    """Time histories (t, thrust [N], inlet mdot [kg/s]) for the full 360 deg engine.

    Restarted runs (e.g. ambient-ramp segments) write one postProcessing folder per
    start time; they are concatenated and de-duplicated on t.
    """
    info = json.loads((case / "case.json").read_text())
    scale = 360.0 / info["wedge_angle_deg"]
    F = _find(case, "engineForce", "force.dat")
    hdr = [h.strip("()") for h in _header(case, "engineForce", "force.dat")]
    ix = hdr.index("total_x") if "total_x" in hdr else 1
    mf = _find(case, "inletMassFlow", "surfaceFieldValue.dat")
    uin = _find(case, "inletVelocity", "surfaceFieldValue.dat")
    F, mf, uin = _latest(F), _latest(mf), _latest(uin)
    keep = F[:, 0] > 0
    t = F[keep, 0]
    fx = F[keep, ix] * scale
    # the function objects do not write on identical steps: align everything on t
    mdot = -np.interp(t, mf[:, 0], mf[:, 1]) * scale  # phi < 0 at an inlet
    ux = np.interp(t, uin[:, 0], uin[:, 1])
    return t, -fx + mdot * ux, mdot


def window(case: Path, t0: float, t1: float) -> dict:
    """Mean thrust, mass flow and Isp over CFD time [t0, t1]."""
    t, thrust, mdot = histories(case)
    sel = (t >= t0) & (t <= t1)
    if not sel.any():
        raise RuntimeError(f"no force samples between t = {t0:g} and {t1:g} s")
    T, m = float(np.mean(thrust[sel])), float(np.mean(mdot[sel]))
    return {"thrust_N": T, "mdot_kg_s": m, "isp_s": T / (m * G0),
            "unsteadiness": float(np.std(thrust[sel]) / abs(T))}


def analyse(case: Path) -> dict:
    info = json.loads((case / "case.json").read_text())
    scale = 360.0 / info["wedge_angle_deg"]
    t, thrust, mdot = histories(case)
    win = t >= t[-1] * (1 - info["average_last_fraction"])
    T_avg = float(np.mean(thrust[win]))
    m_avg = float(np.mean(mdot[win]))
    isp = T_avg / (m_avg * G0)
    res = {
        "case": info["label"], "design_id": info["design_id"], "topology": info["topology"],
        "ambient_Pa": info["ambient"]["pressure_Pa"], "thrust_N": T_avg, "mdot_kg_s": m_avg,
        "isp_cfd_s": isp, "isp_1d_s": info["isp_1d_s"],
        "isp_ratio_cfd_1d": isp / info["isp_1d_s"],
        "thrust_unsteadiness": float(np.std(thrust[win]) / abs(T_avg)),
        "sim_time_s": float(t[-1]),
    }
    try:
        out = _find(case, "outletMassFlow", "surfaceFieldValue.dat")
        out = _latest(out)
        res["outlet_mdot_kg_s"] = float(np.mean(np.interp(t[win], out[:, 0], out[:, 1])) * scale)
    except FileNotFoundError:
        pass
    (case / "performance.json").write_text(json.dumps(res, indent=2))
    _plot_history(case, t, thrust, mdot, win, res)
    return res


def _plot_history(case, t, thrust, mdot, win, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    ax[0].plot(t * 1e3, thrust / 1e3, "C0")
    ax[0].axhline(res["thrust_N"] / 1e3, color="C3", ls="--", label=f"avg {res['thrust_N'] / 1e3:.1f} kN")
    ax[0].axvspan(t[win][0] * 1e3, t[-1] * 1e3, color="0.9")
    ax[0].set_ylabel("thrust [kN]")
    ax[0].legend()
    ax[1].plot(t * 1e3, mdot, "C1")
    ax[1].set_ylabel("inlet mdot [kg/s]")
    ax[1].set_xlabel("time [ms]")
    fig.suptitle(f"{res['case']}: Isp = {res['isp_cfd_s']:.1f} s (1D {res['isp_1d_s']:.1f} s)")
    fig.tight_layout()
    fig.savefig(case.parent / "screenshots" / "thrust_history.png", dpi=130)
    plt.close(fig)
