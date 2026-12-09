# 02: DFT runs and the magnetic ground state

```
Write the pw.x inputs of PLAN.md into runs/<case>/ (from the Fe kit validation/orbital_magnetization_tutorial/
fe_campaign/pbe: structure, species, magnetization and direction changed). Show me the inputs and the cost. After my
go, run the scf; check the ground state (read_pw_magnetization: total and absolute magnetization, the site moments,
the direction) and compare the spin moment with experiment. Copy the save to scf.save, then run the nscf (wedge,
diagonalization='cg') and check that every k-point converged.
```

**Check:** the ground-state table (total, absolute, site moments, direction) against experiment; the nscf converged;
nothing outside runs/<case>/ was written.
