# 01: Run plan

```
Write PLAN.md for <study>: pseudopotentials (fully relativistic, norm-conserving, semicore; md5), basis
(paoflow-genbasis-ps, configuration), cell and magnetic configuration (species for inequivalent spins, angle1/angle2),
scf grid and smearing, nscf grid (wedge or full, nbnd, CG), interpolation grids for the convergence (e.g. 32^3, 48^3,
64^3), temperature, decompositions (modern, ACA in spheres of radius <r> below the touching radius, Loewdin Lambda or
not), and the beyond-PBE runs (U and J values as a scan at fixed U - J). Give the cost of every run on <machine>
(scale from the Fe numbers of AGENT_WORKFLOW.md by orbitals^2-3 and k-points) and the order of the runs. Do not launch
anything.
```

**Check:** every run has settings and a cost; U and J are a scan, not a single value; the plan says which number each
run decides.
