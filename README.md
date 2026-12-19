# rocket-engine-nozzle-simulation

OpenFOAM turbulent compressible flow simulation of liquid rocket engine nozzles, with an automated pipeline that picks the best nozzle topology for a given set of mission parameters.

> This project was originally done in '22 as a part of my Bachelor's thesis, but I subsequently lost the laptop and harddrive I had my code and results on, so I recreated it both from memory and leveraging Claude to convert my scripts into a library that can be used to generate and run cases, instead of having to manually hard-code them one by one. When I ran this back then, I used the SASTRA University HPC, where I was allocated 20 IBM Power9 CPU cores, 64 GB RAM and 4 TB disk space.

## **Abstract**

The nozzle is where a liquid rocket engine turns chamber enthalpy into thrust. The right shape depends on the mission: a sea-level test stand, a first stage climbing through the atmosphere, and a vacuum upper stage all want different nozzles. This project is an end-to-end tool for that trade study.

A mission is described in a JSON file:
- the propellant pair (from a library, or any custom fuel defined by its elements and heat of formation)
- chamber conditions and thrust
- the ambient pressure the engine exhausts into
- envelope constraints
- the nozzle design space to search

The tool then does the following:
1. Computes the **chamber equilibrium** with Cantera and the NASA Glenn thermodynamic database, then fits **OpenFOAM `janaf` heat-capacity polynomials** and **Sutherland viscosity** for the frozen combustion products. This avoids the classic mistake of using cp ≈ 1030 J/kg K for the exhaust; see the reference article below.
2. Generates wall contours for five nozzle **topologies**: conical, Rao thrust-optimised bell, truncated ideal contour (from a method-of-characteristics solver), dual bell, and truncated annular aerospike. A sixth, **`custom`**, takes your own wall contour (a CSV or inline points, in throat radii), so you can design a nozzle yourself and put it through the same 1D + CFD pipeline.
3. **Screens** every design with a quasi-1D model that uses the same gas, over the mission's ambient-pressure history, including flow separation, dual-bell mode switching and aerospike altitude compensation.
4. Writes a complete 5° axisymmetric-wedge **rhoCentralFoam** case (k-ε RAS) for the finalists of each topology, runs it in the official OpenFOAM Docker image, and extracts thrust, mass flow and Isp from the wall forces.
5. Renders a **ParaView** animation of each run (Mach number on top, temperature mirrored below), then deletes the bulky solution data.
6. Ranks the topologies on the mission objective, with the CFD results correcting the 1D model.

The ambient pressure can be:
- **(a) constant**: a test stand, sea level, or near-vacuum.
- **(b) any mathematical function (SymPy)**: of time, altitude, velocity, vehicle mass and the engine's own thrust, evaluated at every time step. With a `vehicle` block, the tool integrates a vertical ascent separately for each nozzle candidate, so a nozzle with more sea-level thrust climbs faster and sees lower pressure sooner. With a thrust-dependent expression it can model, for example, an altitude test cell whose diffuser back-pressure rises with thrust.

## **General Instructions**

### 1. Install (once)

```sh
# Python side: Python 3.10 + the 2022-pinned requirements (Cantera, SymPy, NumPy/SciPy, matplotlib)
python3.10 -m venv venv && source venv/bin/activate      # or: conda create -n nozzleopt python=3.10
pip install -r requirements.txt

# CFD side: the official OpenFOAM v2112 image (about 1 GB)
docker pull opencfd/openfoam-default:2112

# Post-processing: ParaView (pvbatch) + ffmpeg for the videos
sudo apt install paraview ffmpeg
```

You don't need a local OpenFOAM install. Every case runs inside the container as your own user. If you do have OpenFOAM v2112 sourced, add `--native` to skip Docker.

### 2. Run a mission

```sh
python -m nozzleopt thermo missions/rd107_soyuz_first_stage.json   # chamber composition, Tc, c*, janaf fit (seconds)
python -m nozzleopt screen missions/rd107_soyuz_first_stage.json   # 1D screening of the whole design space (~1 min)
python -m nozzleopt run    missions/rd107_soyuz_first_stage.json   # screening + CFD + videos + ranking
```

Useful flags for `run`:

| flag | what it does |
|---|---|
| `--only rao_bell,aerospike` | CFD only for these topologies |
| `--generate-only` | write the OpenFOAM cases but don't run them |
| `--cpus 2` | total CPUs the CFD may use (overrides `cfd.cpus`); see *Parallel runs* below |
| `--concurrent 2` | run this many cases at the same time, splitting the CPUs between them |
| `--native` | use a locally sourced OpenFOAM instead of Docker |
| `--ambient-points "[0, 60]"` | which moments of the ambient history get a CFD run |
| `--set cfd.flow_throughs=3` | override any `cfd.`, `losses.` or `constraints.` value without editing the JSON (repeatable) |

Re-run or re-render a single generated case:

```sh
python -m nozzleopt case   simulations/rhocentralfoam_cases/<mission>/<case_folder> --keep   # keep the solution data
python -m nozzleopt case   simulations/rhocentralfoam_cases/<mission>/<case_folder> --cpus 4 --min-cells-per-cpu 0   # force 4 MPI ranks
python -m nozzleopt render simulations/rhocentralfoam_cases/<mission>/<case_folder>          # needs the time dirs
```

Every case is also a plain OpenFOAM case. As in the ventilation project, you can `cd` into its `case/` folder and run `./allrun.sh` (with OpenFOAM sourced) or follow its `instructions.md` step by step. Running `allrun.sh` also produces a `logs` folder for debugging, and `./allclean.sh` resets the case.

### 3. Look at the results

* `simulations/rhocentralfoam_cases/<mission>/results/`
  * `screening.csv` / `screening.json`: every design with its 1D score, Isp history and constraint violations
  * `screening_score_vs_eps.png`, `best_per_topology_isp.png`, `ambient_history.png`
  * `ranking.md` / `ranking.json`: the final topology ranking, the CFD runs, and the CFD/1D Isp ratio for each
* `simulations/rhocentralfoam_cases/<mission>/<case>/screenshots/`: the `.mp4` video, `Ma.png`, `T.png`, `p.png`, `U.png` and `thrust_history.png`
* `.../<case>/case/state.pvsm`: ParaView state. Load it with *File -> Load State*; after a cleanup, re-run the case with `--keep` first.

### Designing your own nozzle

Use the `custom` topology. The contour runs from the throat `(0, 1)` to the exit in units of the throat radius: x must increase and r must not decrease. The tool adds the chamber and converging section, sizes the throat for your thrust, and the exit area ratio is `r_exit²`. See `missions/contours/hand_designed_bell_e12.csv` and `missions/custom_nozzle_design.json`. To study one nozzle rather than search a family, give the design space a single point.

### Parallel runs (MPI)

The CPU budget lives in the mission's `cfd` block (or `--cpus` / `--concurrent` on the command line):

| setting | meaning |
|---|---|
| `cpus` | total CPUs nozzleopt may use: an integer, or `"auto"` for every logical CPU of the machine (`cores` still works as an older name) |
| `concurrent_cases` | how many independent CFD cases run at the same time; each gets `cpus // concurrent_cases` CPUs |
| `min_cells_per_cpu` | a case uses `min(its CPU share, cells / min_cells_per_cpu)` MPI ranks (default 15000); `0` uses its full share |

When a case gets more than one rank, `allrun.sh` (and `ramp_tools.sh` for ramps) runs `decomposePar` (scotch), then `mpirun -np N rhoCentralFoam -parallel` (with `--oversubscribe` under Open MPI), then `reconstructPar`. The number of ranks is written to `system/decomposeParDict`. Each case's Docker container is limited to its CPU share (`docker run --cpus`), so the budget holds even with other work on the machine. Stopping a run (Ctrl-C or `kill`) also stops its container.

Which setting to use:
- **Small 2D meshes** (the coarse presets, 2–10k cells) scale poorly with MPI, so it's usually faster to run several cases at once with one CPU each. For example, a laptop with `cpus: 4, concurrent_cases: 4` runs 4 finalists side by side.
- **Big meshes** (`fine`, the large plume boxes of low-pressure or ramp cases, 30k+ cells) benefit from MPI. Give one case all the CPUs (`concurrent_cases: 1`) and let `min_cells_per_cpu` choose the ranks, or force them with `0`.
- **On an HPC node** (e.g. 20 cores), run natively without Docker: `python -m nozzleopt run mission.json --native --cpus 20 --concurrent 5` gives 5 cases × 4 CPUs each.

### Simulation duration and disk space

The simulated time is **not fixed**. Set it per mission in the `cfd` block:

* `"end_time_s": 0.004` sets an explicit end time, or
* leave `end_time_s` out and the tool uses `flow_throughs  x  (domain length) / (exit velocity)` (default 1.5 flow-throughs). This scales automatically with engine size.

**Lower ambient pressure needs a bigger box and a longer run.** The jet expands to the ambient pressure: its fully expanded Mach number M_j and diameter D_j grow, and so does the shock-cell spacing (Prandtl: L_s ≈ 1.306 D_j √(M_j² − 1)). With `"plume_length_factor": "auto"` and `"far_radius_factor": "auto"`, the tool sizes the plume box to fit `shock_cells` cells and the end time follows from the box length. For the RD-107 Rao bell (De = 0.79 m) on a coarse mesh, with 2 shock cells and 3 flow-throughs:

| p_a | p_e/p_a | M_j | D_j/D_e | L_s/D_e | box (D_e) | cells | simulated time | wall time here |
|---|---|---|---|---|---|---|---|---|
| 101 kPa | 0.24 (overexpanded) | 3.1 | 0.60 | 2.3 | 5.6 | 3.4k | 5.9 ms | ~0.5-1 h |
| 30 kPa | 0.82 | 3.8 | 0.93 | 4.5 | 9.9 | 5.3k | 9.3 ms | ~1.3-2 h |
| 10 kPa | 2.5 (underexpanded) | 4.5 | 1.40 | 8.0 | 16.9 | 9.3k | 14.7 ms | ~4-6 h |
| 1 kPa | 25 | 6.1 | 3.3 | 26 | 40 (capped) | 32k | 33 ms | ~1 day+ |

Near vacuum the first shock cell alone is about 26 exit diameters long. Either set `"shock_cells": 0.5` to look at the near-field bloom, or use more CPUs (`cfd.cpus`) and a coarser mesh.

### Ambient ramp: the plume through a changing atmosphere (`cfd.ambient_ramp`)

A normal CFD run holds p_a constant. With an `ambient_ramp` block (function-mode missions only), each finalist gets **one** CFD run that follows the ambient history:

```jsonc
"ambient_ramp": {
  "coupling": "two_way",          // two_way: CFD thrust drives the vehicle; one_way: p_a from the 1D trajectory
  "from_t": 0, "to_t": 40,        // mission-time window [s] (to_t null = end of burn)
  "segments": "auto",             // or N; auto keeps |d ln p_a| <= max_pressure_step_per_flow_through per segment
  "max_pressure_step_per_flow_through": 0.10,
  "segment_near_field_flow_throughs": 1.5,   // CFD length of each segment (nozzle + 3 De)
  "settle_flow_throughs": 1.5, "hold_flow_throughs": 1.0,   // whole-domain flow-throughs before / after
  "segment_average_fraction": 0.5             // thrust averaged over this tail of each segment
}
```

How it runs:
1. **Settle** at p_a(from_t).
2. **N segments:** before each one, nozzleopt rewrites the far-field ambient (side pressure and temperature, outlet `fieldInf`) in the latest time folder, and the solver continues from there.
3. After each segment, the averaged CFD thrust and mass flow advance the vehicle over that segment's mission time (mass, drag, gravity), and your ambient expression gives the next p_a. That's the two-way coupling.
4. **Hold** at the final pressure.

This is *time compression*: tens of seconds of mission become tens of milliseconds of CFD. It's valid because the nozzle flow re-settles within about one flow-through after each pressure step. The plume box is sized for the lowest pressure in the window.

Outputs: `ramp_history.csv` (each stage: mission time, altitude, velocity, mass, p_a, CFD and 1D thrust and Isp), `screenshots/ramp_trajectory.png` (CFD-coupled stages over the 1D trajectory), and the video with mission time, altitude and p_a on each frame. Interrupted runs resume with `python -m nozzleopt case <case folder>` (state in `ramp_state.json`). `./ramp_tools.sh prepare | segment <endTime> | finish` are the building blocks.

Cost on a desktop: `ramp_test_methalox_liftoff.json` (101 -> ~60 kPa, 3.3k cells, ~18 ms of CFD) takes about 2 hours. `two_way_ascent_ramp_100s.json` (100 s, down to the 1 kPa floor) needs ~30k cells and ~170 ms of CFD, roughly a week, so use a workstation. A literal 100 s at real time would need about 7 x 10^8 explicit time steps (about a year and 1 TB), so time compression is the only practical route.

The solver log is thinned to every 100th time step (set `LOG_EVERY` to change it). Thrust and mass-flow histories are recorded separately by function objects.

With `"cleanup": true` (the default), each case's time directories, mesh and processor folders are deleted once thrust and Isp have been extracted and the video rendered. A case then shrinks from hundreds of MB to under 1 MB. The setup (`0.orig`, `constant`, `system`), logs, force histories, `case.json`, `performance.json`, video and screenshots are kept, so any case can be re-run.

## **Mission files**

All inputs live in one JSON file. Annotated reference:

```jsonc
{
  "name": "my_engine",                               // output folder name
  "propellants": {
    "fuel": "RP-1",                                  // library: RP-1, LH2, LCH4, C2H5OH, MMH, UDMH (+ LOX, N2O4 oxidisers)
    // or a custom fuel: element counts and heat of formation per "formula unit"
    // "fuel": {"name": "ethanol75", "formula": {"C": 3.256, "H": 12.544, "O": 3.016}, "hf_J_per_mol": -848500},
    "oxidizer": "LOX",
    "of_ratio": 2.5
  },
  "chamber": {
    "pressure_Pa": 7e6,
    "temperature_K": null,                           // null = adiabatic flame temperature from equilibrium
    "contraction_ratio": 3.0, "L_star_m": 1.0, "convergent_half_angle_deg": 30
  },
  "sizing": {"thrust_N": 50000, "at_altitude_m": 0}, // or "at_pressure_Pa", or {"throat_radius_m": 0.03}

  // (a) constant ambient
  "ambient": {"mode": "constant", "pressure_Pa": 101325, "temperature_K": 288.15},

  // (b) ambient as a function: any SymPy expression in
  //     t, h, v, m, F (thrust of one chamber), F_total, mdot  +  std_p(h), std_T(h), std_rho(h)
  // "ambient": {
  //   "mode": "function",
  //   "pressure_Pa": "std_p(h)",                    // e.g. "1500 + 0.02*F + 99825*exp(-t/1.5)"
  //   "temperature_K": "std_T(h)",
  //   "altitude_m": "0.5*25*t**2",                  // EITHER a prescribed altitude law ...
  //   "vehicle": {"initial_mass_kg": 5.6e5, "propellant_mass_kg": 4.1e5,   // ... OR a 1-DOF ascent
  //               "engines": 9, "drag_coefficient": 0.35, "reference_area_m2": 10.5},
  //   "burn_time_s": 160, "time_steps": 160
  // },
  // (c) explicit points: {"mode": "points", "points": [{"altitude_m": 0, "weight": 1}, {"pressure_Pa": 2e4, "weight": 2}]}

  "objective": "average_isp",                        // average_isp | impulse | burnout_velocity | burnout_altitude
  "constraints": {"max_exit_diameter_m": 0.8, "max_length_m": 1.3},
  "losses": {"separation_pressure_ratio": 0.4, "aerospike_efficiency": 0.98, "dual_bell_transition_loss": 0.01},

  "design_space": {                                  // each value: a number, a list, or {"min", "max", "n"[, "log"]}
    "conical":         {"area_ratio": {"min": 6, "max": 30, "n": 9}, "half_angle_deg": [12, 15, 18]},
    "rao_bell":        {"area_ratio": [10, 20], "length_fraction": [0.6, 0.8, 0.9]},
    "truncated_ideal": {"area_ratio": [10, 20], "design_area_ratio_factor": [1.5, 2.0]},
    "dual_bell":       {"base_area_ratio": [8, 10], "extension_area_ratio": [20, 25], "extension_angle_deg": [12]},
    "aerospike":       {"area_ratio": [10, 20], "truncation_fraction": [0.2, 0.3]},
    "custom":          {"contour_file": ["contours/my_bell.csv"]}   // or {"contour": [[0, 1], [0.3, 1.1], ..., [8, 3.5]]}
  },

  "cfd": {
    "cpus": 2,                                       // total CPUs for CFD (int, or "auto" = all of this machine's)
    "concurrent_cases": 1,                           // cases run at the same time; cpus are split between them
    "min_cells_per_cpu": 15000,                      // MPI ranks per case = min(CPU share, cells / this); 0 = full share
    "finalists_per_topology": 1,
    "ambient_points": "endpoints",                   // "all" | "endpoints" | N | [times in s] (function) / [indices]
    "mesh": "coarse",                                // coarse (16 cells/Rt) | medium (24) | fine (40) | {"cells_per_throat_radius": N}
    "end_time_s": null, "flow_throughs": 1.5, "max_courant": 0.3,
    "far_radius_factor": 3.5, "plume_length_factor": 6.0,   // or "auto" (sized from the fully expanded jet)
    "shock_cells": 2,                                // with "auto": how many shock cells to fit in the plume box
    "min_ambient_pressure_Pa": 1000,
    "video": {"enabled": true, "frames": 60, "fps": 12, "resolution": [1920, 800]},
    "cleanup": true, "paraview": "pvbatch", "docker_image": "opencfd/openfoam-default:2112"
  }
}
```

### Sample missions

| file | ambient mode | what it shows |
|---|---|---|
| `smoke_test.json` | constant | pipeline check: one small Rao bell, coarse mesh, 0.6 ms |
| `sea_level_test_stand_rp1_lox.json` | (a) constant 101.3 kPa | 50 kN RP-1/LOX on a test stand; separation limits the expansion ratio |
| `upper_stage_lh2_lox_vacuum.json` | (a) constant ~vacuum | RL10-class LH2/LOX; bells vs. cones under an interstage envelope |
| `rd107_soyuz_first_stage.json` | (b) `std_p(h)` + vehicle ascent | RD-107 chamber (the reference article) on a Soyuz-like first stage |
| `methalox_booster_ascent.json` | (b) `std_p(h)` + vehicle ascent | 9-engine LCH4/LOX booster ranked by **burnout velocity** |
| `altitude_test_cell_hypergolic.json` | (b) `1500 + 0.02*F + …exp(-t/1.5)` | UDMH/N2O4 in a pumped-down test cell whose back-pressure depends on **thrust** |
| `custom_propellant_ethanol_lox.json` | (b) prescribed `altitude_m(t)` | **custom fuel** (75 % ethanol/water, V-2 style) defined by elements + ΔHf |
| `custom_nozzle_design.json` | (a) constant 30 kPa | **your own nozzle**: a hand-drawn bell (`missions/contours/`) against a cone and the Rao optimum; automatic plume box |
| `ramp_test_methalox_liftoff.json` | (b) + `cfd.ambient_ramp` | **two-way ambient ramp, short**: first 40 s of the methalox ascent in one CFD run, CFD thrust driving the climb (~2 h) |
| `two_way_ascent_ramp_100s.json` | (b) + `cfd.ambient_ramp` | **two-way ambient ramp, full**: first 100 s of the ascent (~1 week on a desktop) |

## **Procedure**

Our pipeline for each mission is:

- First, we solve the chamber equilibrium (Cantera, NASA Glenn species) at the given O/F and chamber pressure. Its temperature comes from an enthalpy balance with the liquid propellants' heats of formation (CEA values), unless the mission fixes it.
- Next, we freeze the chamber composition and fit OpenFOAM `janaf` coefficients (200-1000-6000 K) and a Sutherland law (GRI-3.0 transport) for it.
- Then, we build a quasi-1D isentropic table for that variable-cp gas (throat, c*, p/T/u/M against area ratio).
- After that, we generate every design in the design space. Rao bells use digitised θn/θe charts. Truncated ideal contours come from our own axisymmetric MOC (circular-arc throat kernel, mass-traced transition region, about 1 % mass-balance error). The aerospike uses Angelino's approximate plug contour with an annular duct.
- We then size the throat from the thrust requirement and evaluate the design along its ambient history: Summerfield separation, dual-bell mode switching, aerospike altitude compensation, and for function ambients, the coupled vehicle ascent.
- Next, we pick the best feasible design of each topology and write a blockMesh wedge case for each requested ambient sample: multi-block, graded towards the throat and walls, with the plume box downstream.
- Then, we run `blockMesh -> checkMesh -> setFields -> decomposePar -> rhoCentralFoam -> reconstructPar` in the OpenFOAM container.
- After that, we compute thrust from the `forces` function object on the injector face and walls, plus an inlet-momentum correction, then Isp from the inlet mass flow. Both are averaged over the last 30 % of the run.
- Then, we open the case in ParaView (`pvbatch`), slice the wedge, mirror it, and save the animation frames, last-time screenshots and `state.pvsm`. ffmpeg encodes the frames into an mp4.
- Finally, we delete the solution data and rank the topologies, using the 1D objective corrected by the CFD/1D Isp ratio.

### Boundary conditions

| patch | p | U | T | k / ε | nut / alphat |
|---|---|---|---|---|---|
| `inlet` (injector face) | fixedValue Pc | zeroGradient | fixedValue Tc | fixedValue (5 % intensity) | calculated |
| `nozzle` / `plug` / `cowl` / `base` | zeroGradient | noSlip | zeroGradient | wall functions | wall functions |
| `outlet` (downstream face) | waveTransmissive (fieldInf p_a, lInf = box length) | zeroGradient | inletOutlet T_a | inletOutlet | calculated |
| `outlet_r`, `entrain` (open sides) | fixedValue p_a | pressureInletOutletVelocity | inletOutlet T_a | inletOutlet | calculated |
| `front` / `back` | wedge | wedge | wedge | wedge | wedge |

## **Folder Setup**

```
rocket-engine-nozzle-simulation
├── missions/                         sample mission JSON files
├── requirements.txt                  pinned Python 3.10 dependencies (spring 2022)
├── nozzleopt/                        the controller (`python -m nozzleopt ...`)
│   ├── thermo.py                     Cantera equilibrium, janaf + Sutherland fit, propellant library
│   ├── quasi1d.py                    variable-cp isentropic nozzle flow, losses, separation
│   ├── moc.py                        axisymmetric method of characteristics (ideal contours)
│   ├── geometry.py                   conical / Rao / TIC / dual-bell / aerospike contours
│   ├── ambient.py                    constant / SymPy-function / points ambient + vehicle ascent
│   ├── ramp.py                       ambient ramp in one CFD run (time compression, two-way coupling)
│   ├── screening.py                  1D design-space screening
│   ├── mesh.py                       blockMeshDict wedge generator
│   ├── case.py                       OpenFOAM case writer (0.orig, constant, system, allrun.sh)
│   ├── runner.py                     Docker runner + cleanup
│   ├── post.py                       thrust / mdot / Isp from function objects
│   ├── paraview_render.py            pvbatch script (animation, screenshots, state.pvsm)
│   ├── render.py, report.py, cli.py
├── tests/                            pytest checks of the physics building blocks
├── simulations/rhocentralfoam_cases/<mission>/
│   ├── results/                      screening + ranking tables and plots
│   └── <design>__<ambient>/
│       ├── case
│       │   ├── 0.orig/               p U T k epsilon nut alphat
│       │   ├── constant/             thermophysicalProperties, turbulenceProperties
│       │   ├── system/               blockMeshDict, controlDict, fvSchemes, fvSolution,
│       │   │                         decomposeParDict, setFieldsDict
│       │   ├── allrun.sh, allclean.sh, instructions.md, case.foam, case.json
│       │   ├── logs/, postProcessing/, performance.json, state.pvsm
│       ├── geometry/                 contour.csv, contour.png
│       └── screenshots/              <case>.mp4, Ma.png, T.png, p.png, U.png, thrust_history.png
└── reports/                          thesis report / slides
```

## **Dependencies**

This project makes use of the following software:
- OpenFOAM (v2112, `opencfd/openfoam-default:2112` Docker image)
- Docker
- Python (3.10) with Cantera (2.6.0), SymPy (1.10.1), NumPy (1.22.3), SciPy (1.8.0), matplotlib (3.5.1), see `requirements.txt`
- ParaView (5.11, `pvbatch`)
- ffmpeg

## **Limitations**

* Frozen chemistry: the composition is fixed at its chamber value, as in the reference article. Shifting equilibrium would raise Isp slightly; recombination after the throat is the main source of the article's ~10 % exit-velocity overestimate.
* The ambient gas is modelled as combustion products (single-species solver), not air.
* Coarse 2D RANS with wall functions is meant for *ranking* topologies. Use `"mesh": "fine"` and a longer `end_time_s` for absolute numbers.
* The CFD far field cannot hold a true vacuum; `min_ambient_pressure_Pa` (default 1 kPa) floors it.
* Rao angles come from digitised charts. The MOC uses an effective constant γ fitted to the 1D gas.