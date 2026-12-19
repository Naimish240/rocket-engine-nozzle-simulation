# Running Instructions: dual_bell_e118_e225__t0s

Design `dual_bell_e118_e225` (dual_bell), ambient t0s
(p_a = 101325.0 Pa, T_a = 288.1 K),
3454 cells, 5.0 deg wedge, end time 0.009555 s.

With OpenFOAM v2112 sourced (or inside the `opencfd/openfoam-default:2112` container):

1. Create the mesh with `blockMesh`
2. Check the mesh validity with `checkMesh`
3. Copy the initial conditions with `cp -r 0.orig 0`
4. Initialise the engine interior with the quasi-1D solution with `setFields`
5. Set number of CPU cores in `system/decomposeParDict`
6. Set up the case for parallel processing by running `decomposePar`
7. Run the simulation in parallel with `mpirun -np <core_count> rhoCentralFoam -parallel`
8. Merge the simulation outputs with `reconstructPar`
9. Open `case.foam` in ParaView (or load `state.pvsm` after `python -m nozzleopt render`)

`./allrun.sh` does steps 1-8 and writes a `logs` folder; `./allclean.sh` resets the case.
From the repository root, `python -m nozzleopt case <this folder>/..` runs it in Docker and post-processes it.
