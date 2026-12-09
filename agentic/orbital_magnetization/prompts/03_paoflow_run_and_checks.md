# 03: PAOFLOW run and its checks

```
Copy templates/om_driver_template.py to runs/<case>/om_driver.py; fill SAVEDIR, BASISPATH, OUTPUT (a new
output_<label>), NFFT, SPHERE_RADIUS, INTER_SITE, NELEC and SETTINGS from PLAN.md. Show me the constants and the
cost; after my go run it (mpirun -np <N>). Then write tables/checks.csv: projectability of the bands near E_F, PAO vs
DFT bands at the nscf points, <sigma> of om_run.json vs read_pw_magnetization, the Fermi level shift, closure and
transverse of every curve, the inter-site operator line of the log, the sum of the atom spins. Print describe().
```

**Check:** every check has a number and a pass/fail; the values are quoted per atom, parallel to the spin moment.
