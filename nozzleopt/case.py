"""Write a complete rhoCentralFoam case (0.orig, constant, system, allrun.sh, ...)."""
from __future__ import annotations

import json
from math import pi, sqrt
from pathlib import Path

import numpy as np

from .geometry import AerospikeGeometry
from .mesh import build_mesh, foam_header, resolution

FIELDS = ("p", "T", "U", "k", "epsilon", "nut", "alphat")
FAR = ("outlet", "outlet_r", "entrain")
AMBIENT = ("outlet_r", "entrain")  # open sides of the plume box


def _field_file(name, cls, dims, internal, patches):
    body = [foam_header(cls, "0", name), f"dimensions      {dims};\n\n",
            f"internalField   {internal};\n\nboundaryField\n{{\n"]
    for patch, bc in patches.items():
        body.append(f"    {patch}\n    {{\n")
        body += [f"        {line}\n" for line in bc.strip().splitlines()]
        body.append("    }\n")
    body.append("}\n")
    return "".join(body)


def write_fields(case: Path, walls, s):
    """``s`` holds pc, Tc, pa, Ta, gamma, k/epsilon values and far-field lengths."""
    d = case / "0.orig"
    d.mkdir(parents=True, exist_ok=True)
    wedge = {"front": "type wedge;", "back": "type wedge;"}

    def wt(lInf):
        return (f"type waveTransmissive;\nfield p;\nphi phi;\nrho rho;\npsi thermo:psi;\n"
                f"gamma {s['gamma']:.5f};\nfieldInf {s['pa']:.6g};\nlInf {lInf:.6g};\nvalue uniform {s['pa']:.6g};")

    def io(v):
        return f"type inletOutlet;\ninletValue uniform {v:.6g};\nvalue uniform {v:.6g};"

    # Open sides of the plume box: ambient static pressure held fixed, flow free to enter
    # or leave. (waveTransmissive + zeroGradient U let the far field drain after the
    # start-up blast; totalPressure, as in the LadenburgJet tutorial, hit invalid states
    # when the blast reached it.) The downstream face stays non-reflecting.
    def tp():
        return f"type fixedValue;\nvalue uniform {s['pa']:.6g};"

    def tt():
        return io(s["Ta"])

    lin = {"outlet": s["lInf_axial"], "outlet_r": s["lInf_radial"], "entrain": s["lInf_radial"]}
    spec = {
        "p": ("volScalarField", "[1 -1 -2 0 0 0 0]", f"uniform {s['pa']:.6g}",
              {"inlet": (f"type totalPressure;\np0 uniform {s['pc']:.6g};\nU U;\nphi phi;\nrho rho;\n"
                         f"psi thermo:psi;\ngamma {s['gamma_c']:.5f};\nvalue uniform {s['pc']:.6g};"),
               **{w: "type zeroGradient;" for w in walls},
               "outlet": wt(lin["outlet"]), **{f: tp() for f in AMBIENT}}),
        "T": ("volScalarField", "[0 0 0 1 0 0 0]", f"uniform {s['Ta']:.6g}",
              {"inlet": (f"type totalTemperature;\nT0 uniform {s['Tc']:.6g};\nU U;\nphi phi;\n"
                         f"psi thermo:psi;\ngamma {s['gamma_c']:.5f};\nvalue uniform {s['Tc']:.6g};"),
               **{w: "type zeroGradient;" for w in walls},
               "outlet": io(s["Ta"]), **{f: tt() for f in AMBIENT}}),
        "U": ("volVectorField", "[0 1 -1 0 0 0 0]", "uniform (0 0 0)",
              {"inlet": "type zeroGradient;", **{w: "type noSlip;" for w in walls},
               # zero-gradient on the downstream face (supersonic plume leaves there; clamping
               # local backflow with inletOutlet made the shock-compressed edge diverge)
               "outlet": "type zeroGradient;",
               **{f: "type pressureInletOutletVelocity;\nvalue uniform (0 0 0);" for f in AMBIENT}}),
        "k": ("volScalarField", "[0 2 -2 0 0 0 0]", f"uniform {s['k_amb']:.6g}",
              {"inlet": f"type fixedValue;\nvalue uniform {s['k_in']:.6g};",
               **{w: f"type kqRWallFunction;\nvalue uniform {s['k_amb']:.6g};" for w in walls},
               **{f: io(s["k_amb"]) for f in FAR}}),
        "epsilon": ("volScalarField", "[0 2 -3 0 0 0 0]", f"uniform {s['eps_amb']:.6g}",
                    {"inlet": f"type fixedValue;\nvalue uniform {s['eps_in']:.6g};",
                     **{w: f"type epsilonWallFunction;\nvalue uniform {s['eps_amb']:.6g};" for w in walls},
                     **{f: io(s["eps_amb"]) for f in FAR}}),
        "nut": ("volScalarField", "[0 2 -1 0 0 0 0]", "uniform 0",
                {"inlet": "type calculated;\nvalue uniform 0;",
                 **{w: "type nutkWallFunction;\nvalue uniform 0;" for w in walls},
                 **{f: "type calculated;\nvalue uniform 0;" for f in FAR}}),
        "alphat": ("volScalarField", "[1 -1 -1 0 0 0 0]", "uniform 0",
                   {"inlet": "type calculated;\nvalue uniform 0;",
                    **{w: "type compressible::alphatWallFunction;\nPrt 0.85;\nvalue uniform 0;" for w in walls},
                    **{f: "type calculated;\nvalue uniform 0;" for f in FAR}}),
    }
    for name, (cls, dims, internal, patches) in spec.items():
        (d / name).write_text(_field_file(name, cls, dims, internal, {**patches, **wedge}))


def _system(case: Path, s, walls, cores, meta):
    sysd = case / "system"
    fo_every = max(1, int(s["fo_interval"]))
    patches = " ".join(["inlet"] + walls)
    (sysd / "controlDict").write_text(foam_header("dictionary", "system", "controlDict") + f"""application     rhoCentralFoam;

startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {s['end_time']:.12g};
deltaT          1e-9;

writeControl    adjustableRunTime;
writeInterval   {s['end_time'] / s['n_writes']:.12g};
purgeWrite      0;
writeFormat     ascii;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   8;
runTimeModifiable true;

adjustTimeStep  yes;
maxCo           {s['max_courant']};
maxDeltaT       1e-5;

functions
{{
    // net force of the gas on the engine (inlet = injector face + walls), wedge only
    engineForce
    {{
        type            forces;
        libs            (forces);
        executeControl  timeStep;
        executeInterval {fo_every};
        writeControl    timeStep;
        writeInterval   {fo_every};
        log             false;
        patches         ({patches});
        rho             rho;
        p               p;
        pRef            {s['pa']:.6g};
        CofR            (0 0 0);
    }}
    inletMassFlow
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        executeControl  timeStep;
        executeInterval {fo_every};
        writeControl    timeStep;
        writeInterval   {fo_every};
        log             false;
        writeFields     false;
        regionType      patch;
        name            inlet;
        operation       sum;
        fields          (phi);
    }}
    inletVelocity
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        executeControl  timeStep;
        executeInterval {fo_every};
        writeControl    timeStep;
        writeInterval   {fo_every};
        log             false;
        writeFields     false;
        regionType      patch;
        name            inlet;
        operation       areaAverage;
        fields          (U);
    }}
    outletMassFlow
    {{
        $inletMassFlow;
        regionType      patch;
        name            outlet;
    }}
    Mach
    {{
        type            MachNo;
        libs            (fieldFunctionObjects);
        executeControl  writeTime;
        writeControl    writeTime;
    }}
}}
""")
    (sysd / "fvSchemes").write_text(foam_header("dictionary", "system", "fvSchemes") + """fluxScheme      Kurganov;

ddtSchemes
{
    default         Euler;
}

gradSchemes
{
    default         Gauss linear;
}

divSchemes
{
    default         none;
    div(tauMC)      Gauss linear;
    div(phi,k)      Gauss upwind;
    div(phi,epsilon) Gauss upwind;
    div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes
{
    default         Gauss linear corrected;
}

interpolationSchemes
{
    default         linear;
    reconstruct(rho) vanLeer;
    reconstruct(U)  vanLeerV;
    reconstruct(T)  vanLeer;
}

snGradSchemes
{
    default         corrected;
}

wallDist
{
    method          meshWave;
}
""")
    (sysd / "fvSolution").write_text(foam_header("dictionary", "system", "fvSolution") + """solvers
{
    "(rho|rhoU|rhoE)"
    {
        solver          diagonal;
    }

    U
    {
        solver          smoothSolver;
        smoother        GaussSeidel;
        nSweeps         2;
        tolerance       1e-09;
        relTol          0.01;
    }

    e
    {
        $U;
        tolerance       1e-10;
        relTol          0.01;
    }

    "(k|epsilon)"
    {
        $U;
        tolerance       1e-08;
        relTol          0.01;
    }
}
""")
    (sysd / "decomposeParDict").write_text(foam_header("dictionary", "system", "decomposeParDict") +
                                           f"numberOfSubdomains  {cores};\n\nmethod          scotch;\n")
    x0, r0, r1 = meta["chamber_box"]
    slabs = s.get("slabs") or [(x0, meta["x_throat"], s["pc"], s["Tc"], 0.0)]
    regions = "".join(f"""    boxToCell
    {{
        box ({xa:.8g} -{r1:.6g} -{r1:.6g}) ({xb:.8g} {r1:.6g} {r1:.6g});
        fieldValues
        (
            volScalarFieldValue p {p:.6g}
            volScalarFieldValue T {T:.6g}
            volVectorFieldValue U ({u:.6g} 0 0)
            volScalarFieldValue k {s['k_in']:.6g}
            volScalarFieldValue epsilon {s['eps_in']:.6g}
        );
    }}
""" for xa, xb, p, T, u in slabs)
    (sysd / "setFieldsDict").write_text(foam_header("dictionary", "system", "setFieldsDict") + f"""// Initial state: ambient everywhere, the engine interior filled slab-by-slab with the
// quasi-1D isentropic solution (subsonic up to the throat, supersonic beyond), so the
// solver starts near the running state instead of from a chamber blow-down.
defaultFieldValues
(
    volScalarFieldValue p {s['pa']:.6g}
    volScalarFieldValue T {s['Ta']:.6g}
    volVectorFieldValue U (0 0 0)
);

regions
(
{regions});
""")


def _constant(case: Path, gas):
    cd = case / "constant"
    cd.mkdir(parents=True, exist_ok=True)
    (cd / "thermophysicalProperties").write_text(
        foam_header("dictionary", "constant", "thermophysicalProperties") + """thermoType
{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       sutherland;
    thermo          janaf;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleInternalEnergy;
}

""" + gas.openfoam_mixture_dict() + "\n")
    (cd / "turbulenceProperties").write_text(
        foam_header("dictionary", "constant", "turbulenceProperties") + """simulationType  RAS;

RAS
{
    RASModel        kEpsilon;
    turbulence      on;
    printCoeffs     on;
}
""")


ALLRUN = """#!/bin/bash
# Generated by nozzleopt. Run from anywhere: ./allrun.sh
# (needs an OpenFOAM v2112 environment, e.g. `python -m nozzleopt case <dir>` runs it in Docker)
cd "${0%/*}" || exit 1
mkdir -p logs

echo "... creating mesh"
blockMesh > logs/blockMesh.log 2>&1 || { echo "blockMesh failed, see logs/blockMesh.log"; exit 1; }
echo "... mesh created"

echo "... checking mesh validity"
checkMesh > logs/checkMesh.log 2>&1
echo "... mesh validity verified"

echo "... initialising fields (quasi-1D solution inside the engine, ambient elsewhere)"
rm -rf 0 && cp -r 0.orig 0
setFields > logs/setFields.log 2>&1 || { echo "setFields failed"; exit 1; }

# The solver prints residuals every time step (~1.3 kB/step); keep the header, every
# LOG_EVERY-th step, and anything that looks like a problem. Thrust/mass-flow histories
# are recorded separately by the function objects, so nothing is lost.
LOG_EVERY=${LOG_EVERY:-100}
thin_log() {
    awk -v n="$LOG_EVERY" '/^Time = /{k++} /ExecutionTime/{ex=$0}
        k==0 || k%n==1 || /FOAM|rror|arning|nan|^End|^#|^--> |sigFpe|xception/ {print; fflush()} END{print ex}'
}

NP=$(foamDictionary -entry numberOfSubdomains -value system/decomposeParDict)
MPI_FLAGS=""
mpirun --version 2>/dev/null | grep -q "Open MPI" && MPI_FLAGS="--oversubscribe"

if [ "$NP" -gt 1 ]; then
    echo "... setting up parallel processing on $NP cores"
    decomposePar -force > logs/decomposePar.log 2>&1
    echo "... starting simulation"
    mpirun $MPI_FLAGS -np "$NP" rhoCentralFoam -parallel 2>&1 | thin_log > logs/rhoCentralFoam.log
    STATUS=${PIPESTATUS[0]}
    echo "... reconstructing simulation results"
    reconstructPar > logs/reconstructPar.log 2>&1
    rm -rf processor*
else
    echo "... starting simulation"
    rhoCentralFoam 2>&1 | thin_log > logs/rhoCentralFoam.log
    STATUS=${PIPESTATUS[0]}
fi
[ $STATUS -eq 0 ] || { echo "rhoCentralFoam failed, see logs/rhoCentralFoam.log"; exit $STATUS; }
echo "... exiting"
"""

ALLCLEAN = """#!/bin/bash
cd "${0%/*}" || exit 1
rm -rf 0 [1-9]* 0.[0-9]* processor* postProcessing logs constant/polyMesh
"""


def write_case(root: Path, m, gm, rec, g, sample, cfd: dict, label: str, size_pressure=None) -> Path:
    """Write ``<root>/case``, ``<root>/geometry`` and ``<root>/screenshots``."""
    case = root / "case"
    if case.exists():
        import shutil
        shutil.rmtree(case)
    (case / "system").mkdir(parents=True)
    (root / "geometry").mkdir(exist_ok=True)
    (root / "screenshots").mkdir(exist_ok=True)

    N = resolution(cfd)
    pa_cfd = max(sample.pressure, float(cfd["min_ambient_pressure_Pa"]))
    # the plume box is sized for size_pressure (the lowest pressure of an ambient ramp)
    jet = jet_scales(gm.table, g, max(size_pressure or pa_cfd, float(cfd["min_ambient_pressure_Pa"])))
    cfd = dict(cfd)
    if cfd["plume_length_factor"] == "auto":  # enough plume box for N shock cells
        cfd["plume_length_factor"] = float(np.clip(
            cfd.get("shock_cells", 2) * jet["shock_cell_length_m"] / g.exit_diameter + 1.0,
            4.0, cfd.get("max_plume_length_factor", 40.0)))
    if cfd["far_radius_factor"] == "auto":  # room for the fully expanded jet to bloom
        cfd["far_radius_factor"] = float(np.clip(3.0 * jet["jet_diameter_m"] / g.exit_diameter + 1.5,
                                                 3.5, cfd.get("max_far_radius_factor", 15.0)))
    bm = build_mesh(g, N, cfd)
    bm.write(case / "system" / "blockMeshDict")

    pa = max(sample.pressure, float(cfd["min_ambient_pressure_Pa"]))
    tab = gm.table
    Rt = rec["Rt"]
    At = pi * Rt ** 2
    # inlet turbulence from the low-speed chamber flow
    rho_c = m.pc / (gm.gas.R * gm.chamber.T)
    A_in = m.chamber.contraction_ratio * At
    u_in = rec["mdot"] / (rho_c * A_in)
    D_h = 2 * sqrt(A_in / pi)
    k_in = 1.5 * (cfd["turbulence_intensity"] * u_in) ** 2
    eps_in = 0.09 ** 0.75 * k_in ** 1.5 / (0.07 * D_h)
    k_amb = 1.0
    eps_amb = 0.09 ** 0.75 * k_amb ** 1.5 / (0.1 * g.exit_diameter)
    u_e = tab.at_eps(min(g.eps, tab.eps[-1]))["u"]
    domain = bm.meta["x_end"] - g.x_in
    end_time = cfd["end_time_s"] or cfd["flow_throughs"] * domain / u_e
    frames = int(cfd.get("video", {}).get("frames", 0)) if cfd.get("video", {}).get("enabled", True) else 0
    slabs = _isentropic_slabs(g, tab) if not isinstance(g, AerospikeGeometry) else None
    s = {
        "slabs": slabs, "gamma_c": float(gm.gas.gamma(gm.chamber.T)),
        "pc": m.pc, "Tc": gm.chamber.T, "pa": pa, "Ta": sample.temperature,
        "gamma": float(gm.gas.gamma(1500.0)), "gamma_a": float(gm.gas.gamma(max(sample.temperature, 200.0))),
        "k_in": k_in, "eps_in": eps_in, "k_amb": k_amb, "eps_amb": eps_amb,
        "lInf_axial": bm.meta["x_end"] - bm.meta["x_exit"], "lInf_radial": bm.meta["R_far"],
        "end_time": end_time, "n_writes": max(int(cfd["n_writes"]), frames),
        "max_courant": cfd["max_courant"], "fo_interval": 10,
    }
    write_fields(case, bm.meta["walls"], s)
    _constant(case, gm.gas)
    # MPI ranks: this case's share of cfd.cpus, but no more than its mesh can use well
    from .parallel import cpus_per_case, mpi_ranks
    share = cpus_per_case(cfd)
    cores = mpi_ranks(cfd, bm.n_cells, share)
    _system(case, s, bm.meta["walls"], cores, bm.meta)
    (case / "allrun.sh").write_text(ALLRUN)
    (case / "allclean.sh").write_text(ALLCLEAN)
    (case / "allrun.sh").chmod(0o755)
    (case / "allclean.sh").chmod(0o755)
    (case / "case.foam").write_text("")

    info = {
        "label": label, "design_id": rec["id"], "topology": rec["topology"], "params": rec["params"],
        "wedge_angle_deg": cfd["wedge_angle_deg"], "cells": bm.n_cells, "mpi_ranks": cores, "cpus_allotted": share, "cells_per_throat_radius": N,
        "ambient": {"label": sample.label, "pressure_Pa": pa, "requested_pressure_Pa": sample.pressure,
                    "temperature_K": sample.temperature, "t_s": sample.t, "altitude_m": sample.h},
        "chamber": {"pressure_Pa": m.pc, "temperature_K": gm.chamber.T},
        "Rt_m": Rt, "At_m2": At, "eps": g.eps, "exit_radius_m": g.Re, "length_m": g.length,
        "x_in_m": g.x_in, "u_exit_m_s": u_e,
        # projected area of the engine's open exit: thrust changes by (pRef - p_a) * this
        "open_area_m2": (pi * (g.re ** 2 - g.r_base ** 2)) if isinstance(g, AerospikeGeometry) else pi * g.Re ** 2, "mission_file": str(m.source.resolve()) if m.source else None,
        "x_exit_m": bm.meta["x_exit"], "x_end_m": bm.meta["x_end"], "R_far_m": bm.meta["R_far"],
        "end_time_s": end_time, "average_last_fraction": cfd["average_last_fraction"],
        "cfd": cfd,
        "jet": jet,
        "isp_1d_s": float(np.interp(pa, *zip(*sorted((p["pa"], p["isp"]) for p in rec["points"])))),
    }
    (case / "case.json").write_text(json.dumps(info, indent=2, default=float))
    (case / "instructions.md").write_text(_instructions(info, s))
    _write_geometry(root / "geometry", g)
    return case


def jet_scales(tab, g, pa):
    """Fully expanded jet Mach number / diameter and shock-cell length at ambient ``pa``.

    The jet expands (or is compressed) to the ambient pressure: its area ratio is the
    isentropic one at p = pa, and the shock-cell spacing follows Prandtl's estimate
    L_s = 1.306 D_j sqrt(M_j^2 - 1).
    """
    eps_j = max(1.0, tab.eps_at_p(pa))
    Mj = tab.at_eps(eps_j)["M"]
    Dj = g.exit_diameter * sqrt(eps_j / g.eps)
    return {"fully_expanded_mach": Mj, "jet_diameter_m": Dj,
            "shock_cell_length_m": 1.306 * Dj * sqrt(max(Mj * Mj - 1.0, 0.0)),
            "exit_pressure_ratio": tab.at_eps(g.eps)["p"] / pa}


def _isentropic_slabs(g, tab, n_conv=12, n_div=30):
    """Axial slabs (x0, x1, p, T, u) of the quasi-1D solution inside a bell nozzle."""
    Rt = g.Rt
    area = lambda x: (np.interp(x, g.x, g.r) / Rt) ** 2
    out = []
    st = tab.at_eps_subsonic(area(g.x_in))
    out.append((g.x_in - 1.0, g.x_cyl_end, st["p"], st["T"], st["u"]))
    edges = np.linspace(g.x_cyl_end, 0.0, n_conv + 1)
    for xa, xb in zip(edges[:-1], edges[1:]):
        st = tab.at_eps_subsonic(max(area(0.5 * (xa + xb)), 1.0))
        out.append((xa, xb, st["p"], st["T"], st["u"]))
    edges = np.linspace(0.0, g.x_exit, n_div + 1)
    for xa, xb in zip(edges[:-1], edges[1:]):
        st = tab.at_eps(max(area(0.5 * (xa + xb)), 1.0))
        out.append((xa, xb, st["p"], st["T"], st["u"]))
    return out


def _instructions(info, s):
    return f"""# Running Instructions: {info['label']}

Design `{info['design_id']}` ({info['topology']}), ambient {info['ambient']['label']}
(p_a = {info['ambient']['pressure_Pa']:.1f} Pa, T_a = {info['ambient']['temperature_K']:.1f} K),
{info['cells']} cells, {info['wedge_angle_deg']} deg wedge, end time {s['end_time']:.4g} s.

With OpenFOAM v2112 sourced (or inside the `opencfd/openfoam-default:2112` container):

1. Create the mesh with `blockMesh`
2. Check the mesh validity with `checkMesh`
3. Copy the initial conditions with `cp -r 0.orig 0`
4. Initialise the engine interior with the quasi-1D solution with `setFields`
5. Set the number of MPI ranks in `system/decomposeParDict` (written from `cfd.cpus`)
6. Set up the case for parallel processing by running `decomposePar`
7. Run the simulation in parallel with `mpirun -np <core_count> rhoCentralFoam -parallel`
8. Merge the simulation outputs with `reconstructPar`
9. Open `case.foam` in ParaView (or load `state.pvsm` after `python -m nozzleopt render`)

`./allrun.sh` does steps 1-8 and writes a `logs` folder; `./allclean.sh` resets the case.
From the repository root, `python -m nozzleopt case <this folder>/..` runs it in Docker and post-processes it.
"""


def _write_geometry(gdir: Path, g):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.2))
    if isinstance(g, AerospikeGeometry):
        rows = [("plug", x, r) for x, r in zip(g.plug_x, g.plug_r)]
        ax.plot(g.plug_x, g.plug_r, "k-", lw=2, label="plug")
        ax.plot(g.plug_x, -g.plug_r, "k-", lw=2)
        Ip, Ic = g.duct_inlet_plug, g.duct_inlet_cowl
        for sgn in (1, -1):
            ax.plot([Ic[0], 0.0], [sgn * Ic[1], sgn * g.re], "C3-", lw=2)
            ax.plot([Ip[0], g.plug_x[0]], [sgn * Ip[1], sgn * g.plug_r[0]], "k-", lw=2)
            ax.plot([g.x_base, g.x_base], [0, sgn * g.r_base], "k-", lw=2)
        rows += [("cowl", Ic[0], Ic[1]), ("cowl", 0.0, g.re), ("duct_inlet_plug", *Ip)]
    else:
        rows = [("wall", x, r) for x, r in zip(g.x, g.r)]
        ax.plot(g.x, g.r, "k-", lw=2)
        ax.plot(g.x, -g.r, "k-", lw=2)
    ax.axhline(0, color="0.6", lw=0.8, ls="-.")
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("r [m]")
    ax.set_title(f"{g.topology}  " + ", ".join(
        f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}" for k, v in g.params.items()))
    fig.tight_layout()
    fig.savefig(gdir / "contour.png", dpi=150)
    plt.close(fig)
    with open(gdir / "contour.csv", "w") as f:
        f.write("part,x_m,r_m\n")
        f.writelines(f"{p},{x:.8g},{r:.8g}\n" for p, x, r in rows)
