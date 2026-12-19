# Running Instructions: conical_e40_a15__t0s

Design `conical_e40_a15` (conical), ambient t0s
(p_a = 101399.2 Pa, T_a = 288.1 K),
4272 cells, 5.0 deg wedge, end time 0.002708 s.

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
