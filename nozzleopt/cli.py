"""Command-line controller.

    python -m nozzleopt screen  missions/<mission>.json          # 1D screening only
    python -m nozzleopt run     missions/<mission>.json          # screening + CFD of the finalists
    python -m nozzleopt run     missions/<mission>.json --generate-only
    python -m nozzleopt case    simulations/.../<case_folder>    # (re)run one generated case
    python -m nozzleopt render  simulations/.../<case_folder>    # re-render a case that still has data
    python -m nozzleopt thermo  missions/<mission>.json          # chamber equilibrium + janaf fit
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

from . import post, render, report, runner
from .case import write_case
from .mission import load_mission
from .screening import run_screening, select_finalists, write_screening


def _slug(s):
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", s).strip("_")


def _log(msg):
    print(msg, flush=True)


def _cfd_samples(m, rec):
    """Ambient samples (from this design's own history) to run CFD at."""
    from .ambient import Sample

    pts = rec["points"]
    sel = m.cfd["ambient_points"]
    if m.ambient.mode == "constant" or len(pts) == 1:
        idx = [0]
    elif sel == "all":
        idx = list(range(len(pts)))
    elif sel == "endpoints":
        idx = [0, len(pts) - 1]
    elif isinstance(sel, int):
        idx = sorted({round(i * (len(pts) - 1) / max(sel - 1, 1)) for i in range(sel)})
    elif isinstance(sel, list) and m.ambient.mode == "function":  # times in seconds
        idx = sorted({min(range(len(pts)), key=lambda i: abs(pts[i]["t"] - t)) for t in sel})
    else:
        idx = [int(i) for i in sel]
    out = []
    for i in idx:
        p = pts[i]
        lab = p["label"] if m.ambient.mode != "function" else f"t{p['t']:.0f}s"
        out.append(Sample(lab, p["pa"], p["Ta"], p["weight"], p.get("t"), p.get("h"), p.get("v")))
    return out


def cmd_thermo(args):
    from .screening import gas_model
    m = load_mission(args.mission)
    gm = gas_model(m)
    print(f"{m.fuel} / {m.oxidizer}  O/F = {m.of_ratio}  Pc = {m.pc / 1e6:.3f} MPa")
    print(f"Tc = {gm.chamber.T:.1f} K   M = {gm.chamber.molar_mass:.3f} kg/kmol   "
          f"c* = {gm.table.c_star:.1f} m/s   gamma_eff = {gm.gamma_eff:.4f}")
    for k, v in sorted(gm.chamber.composition.items(), key=lambda kv: -kv[1])[:12]:
        print(f"   {k:8s} {v:.4f}")
    print(gm.gas.openfoam_mixture_dict())


def cmd_screen(args, m=None):
    m = m or load_mission(args.mission)
    out = m.output_dir / "results"
    _log(f"== {m.name}: 1D screening ({m.ambient.mode} ambient, objective {m.objective})")
    t0 = time.time()
    gm, records, geoms = run_screening(m, log=_log)
    write_screening(m, gm, records, out)
    report.screening_plots(m, records, out)
    feas = [r for r in records if r["feasible"]]
    _log(f"   {len(records)} designs evaluated ({len(feas)} feasible) in {time.time() - t0:.0f} s")
    for r in feas[:10]:
        _log(f"   #{r['rank_1d']:3d} {r['id']:42s} score {r['score']:10.4g}   Isp avg {r['isp_avg']:6.1f} s")
    _log(f"   results: {out}")
    return gm, records, geoms


def cmd_run(args):
    m = load_mission(args.mission)
    if args.cores:
        m.cfd["cores"] = args.cores
    if args.ambient_points is not None:
        m.cfd["ambient_points"] = json.loads(args.ambient_points) if args.ambient_points[0] in "[0123456789" \
            else args.ambient_points
    if args.no_cleanup:
        m.cfd["cleanup"] = False
    for item in args.set or []:  # --set cfd.flow_throughs=3  --set losses.separation_pressure_ratio=0.3
        key, _, val = item.partition("=")
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        section, _, name = key.partition(".")
        target = {"cfd": m.cfd, "losses": m.losses, "constraints": m.constraints}.get(section)
        if target is None or not name:
            sys.exit(f"--set {item}: use cfd.<key>, losses.<key> or constraints.<key>")
        target[name] = val
    gm, records, geoms = cmd_screen(args, m)
    finalists = select_finalists(m, records)
    if args.only:
        finalists = [r for r in finalists if r["topology"] in args.only.split(",")]
    _log(f"== CFD finalists: {', '.join(r['id'] for r in finalists)}")
    if not m.cfd["enabled"]:
        _log("   cfd.enabled = false: stopping after screening")
        return
    if "ambient_ramp" in m.cfd:
        for r in finalists:
            case = _write_ramp_case(m, gm, r, geoms[r["id"]])
            if not args.generate_only:
                _run_ramp_one(case, m.cfd, args.native)
        return
    results = []
    for r in finalists:
        for smp in _cfd_samples(m, r):
            label = _slug(f"{r['id']}__{smp.label}")
            root = m.output_dir / label
            case = write_case(root, m, gm, r, geoms[r["id"]], smp, m.cfd, label)
            info = json.loads((case / "case.json").read_text())
            _log(f"  -> {label}: {info['cells']} cells, p_a = {info['ambient']['pressure_Pa']:.0f} Pa, "
                 f"end time {info['end_time_s']:.3g} s")
            if args.generate_only:
                continue
            results.append(_run_one(case, m.cfd, args.native))
    if results:
        rows = report.ranking(m, finalists, results, m.output_dir / "results")
        _log(f"== ranking (written to {m.output_dir / 'results' / 'ranking.md'})")
        for i, x in enumerate(rows, 1):
            corr = f"{x['isp_avg_corrected']:.1f}" if x["isp_avg_corrected"] else "-"
            _log(f"   {i}. {x['id']:42s} Isp avg 1D {x['isp_avg_1d']:6.1f}  corrected {corr}")


def _run_one(case: Path, cfd: dict, native=False):
    wall = runner.run_case(case, cfd["docker_image"], log=_log, native=native)
    res = post.analyse(case)
    res["wall_time_s"] = wall
    (case / "performance.json").write_text(json.dumps(res, indent=2))
    _log(f"    Isp CFD {res['isp_cfd_s']:.1f} s vs 1D {res['isp_1d_s']:.1f} s, thrust {res['thrust_N'] / 1e3:.1f} kN "
         f"({wall / 60:.1f} min)")
    render.render_case(case, cfd, log=_log)
    if cfd.get("cleanup", True):
        runner.cleanup(case, log=_log)
    return res


def _write_ramp_case(m, gm, r, g):
    """One CFD case per design that follows the ambient history (cfd.ambient_ramp)."""
    from . import ramp
    from .ambient import Sample

    c = ramp.ramp_config(m.cfd)
    pts = r["points"]
    t0 = float(c["from_t"])
    pick = lambda key: ramp._interp(pts, key, t0) if pts[0].get(key) is not None else None
    smp = Sample(f"t{t0:g}s", pick("pa"), pick("Ta"), 1.0, t0, pick("h"), pick("v"), pick("m"))
    label = _slug(f"{r['id']}__ramp_{c['coupling']}")
    root = m.output_dir / label
    box_p = ramp.ramp_box_pressure(m, r)
    cfd = dict(m.cfd)
    case = write_case(root, m, gm, r, g, smp, cfd, label, size_pressure=box_p)
    frames = max(int(cfd["n_writes"]), int(cfd["video"].get("frames", 0)))
    rp = ramp.plan(m, r, json.loads((case / "case.json").read_text()), frames)
    # rewrite with the full ramp length; the write grid puts every stage end on a write
    cfd["end_time_s"] = rp["cfd_end_time_s"]
    cfd["n_writes"] = rp["n_writes"]
    cfd["video"] = dict(cfd["video"], frames=0)
    case = write_case(root, m, gm, r, g, smp, cfd, label, size_pressure=box_p)
    rp = ramp.plan(m, r, json.loads((case / "case.json").read_text()), frames)
    ramp.write_ramp_files(case, rp)
    info = json.loads((case / "case.json").read_text())
    info["ramp"] = True
    (case / "case.json").write_text(json.dumps(info, indent=2, default=float))
    (case / "instructions.md").write_text(
        (case / "instructions.md").read_text() +
        "\n## Ambient ramp\n\nThis case follows the ambient history in stages (see `ramp.json`). "
        "Run it with `python -m nozzleopt case <this folder>/..` (resumes from `ramp_state.json`). "
        "`./ramp_tools.sh prepare | segment <endTime> | finish` are the building blocks.\n")
    _log(f"  -> {label}: {info['cells']} cells, plume box sized for {box_p / 1e3:.2f} kPa, "
         f"{rp['segments']} segments, CFD end time {rp['cfd_end_time_s'] * 1e3:.2f} ms")
    for w in rp["warnings"]:
        _log(f"     warning: {w}")
    return case


def _run_ramp_one(case: Path, cfd: dict, native=False):
    from . import ramp
    t0 = time.time()
    st = ramp.run_ramp(case, cfd["docker_image"], native=native, log=_log)
    rows = st["rows"]
    _log(f"    ramp done in {(time.time() - t0) / 60:.1f} min: p_a {rows[0]['pa'] / 1e3:.1f} -> "
         f"{rows[-1]['pa'] / 1e3:.2f} kPa, Isp {rows[0]['isp_cfd']:.1f} -> {rows[-1]['isp_cfd']:.1f} s")
    render.render_case(case, cfd, log=_log)
    if cfd.get("cleanup", True):
        runner.cleanup(case, log=_log)


def _case_dir(path):
    p = Path(path)
    return p / "case" if (p / "case").is_dir() else p


def cmd_case(args):
    case = _case_dir(args.case)
    info = json.loads((case / "case.json").read_text())
    cfd = info["cfd"]
    if (case / "ramp.json").exists():
        if args.keep:
            cfd["cleanup"] = False
        _run_ramp_one(case, cfd, args.native)
        return
    if args.cores:
        cfd["cores"] = args.cores
        (case / "system" / "decomposeParDict").write_text(
            (case / "system" / "decomposeParDict").read_text().replace(
                next(l for l in (case / "system" / "decomposeParDict").read_text().splitlines()
                     if l.startswith("numberOfSubdomains")), f"numberOfSubdomains  {args.cores};"))
    if args.keep:
        cfd["cleanup"] = False
    _run_one(case, cfd, args.native)


def cmd_render(args):
    case = _case_dir(args.case)
    info = json.loads((case / "case.json").read_text())
    if not runner.time_dirs(case)[1:]:
        sys.exit("no solution time directories left in this case (cleaned up?); re-run it with --keep")
    out = render.render_case(case, info["cfd"], log=_log)
    if args.cleanup and out:
        runner.cleanup(case, log=_log)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nozzleopt", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("thermo", help="chamber equilibrium and OpenFOAM janaf fit")
    p.add_argument("mission")
    p.set_defaults(func=cmd_thermo)
    p = sub.add_parser("screen", help="1D screening of the whole design space")
    p.add_argument("mission")
    p.set_defaults(func=cmd_screen)
    p = sub.add_parser("run", help="screening + rhoCentralFoam CFD of the finalists")
    p.add_argument("mission")
    p.add_argument("--generate-only", action="store_true", help="write the cases but do not run them")
    p.add_argument("--only", help="comma-separated topologies to run CFD for")
    p.add_argument("--cores", type=int)
    p.add_argument("--native", action="store_true", help="use a locally sourced OpenFOAM instead of Docker")
    p.add_argument("--ambient-points", help='override cfd.ambient_points, e.g. endpoints, all, 3, "[0, 60]"')
    p.add_argument("--no-cleanup", action="store_true", help="keep the solution data of every case")
    p.add_argument("--set", action="append", metavar="SECTION.KEY=VALUE",
                   help="override a mission value, e.g. --set cfd.flow_throughs=3 --set cfd.mesh=fine")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser("case", help="run (or re-run / resume an ambient ramp of) one generated case folder")
    p.add_argument("case")
    p.add_argument("--cores", type=int)
    p.add_argument("--keep", action="store_true", help="do not delete the solution data afterwards")
    p.add_argument("--native", action="store_true")
    p.set_defaults(func=cmd_case)
    p = sub.add_parser("render", help="re-render a case with ParaView (needs its time directories)")
    p.add_argument("case")
    p.add_argument("--cleanup", action="store_true", help="delete the solution data after a successful render")
    p.set_defaults(func=cmd_render)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
