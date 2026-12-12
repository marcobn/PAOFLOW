# 20: Electron-phonon masses of the orbits (1 + λ_orbit)

**When:** a dense-q Eliashberg run with the Fermi-surface coupling (`fs_coupling.npz`) exists for the same structure.

```
Calculated mass enhancement of the orbits of <pyskeaf run with orbit outlines (verbose=True)>, from
<path/to/fs_coupling.npz> (k-grid <nk>, q-grid <nq>, smearing <...>, Fermi window <...>).
1. Check the inputs: nk = nq; the Fermi window is wider than the smearing widths; the PAO band indices of the sheets
   (mass_enhancement.sheet_band_indices) match the bands of the coupling file.
2. mass_enhancement.enhanced_masses(skeaf_dir, fs_coupling, alat_bohr=<...>, sym_rots=<PAOFLOW.elphon.elph_bloch.read_nscf(save)['s_cryst']>,
   weight='cyclotron'); write_mass_table to projects/<system>/. Compare the band masses from the velocity with
   pyskeaf's dA/dE masses.
3. Report lambda_orbit per sheet and direction, its spread, and the isotropic lambda of the same run.
4. If LK masses exist, compare m_LK/m_band with 1 + lambda_orbit branch by branch (secure branches only).
If the coupling comes from a coarse grid, say so: the numbers are provisional.
```

**Check:** the band masses agree with pyskeaf's; the grids and window of the coupling run are stated; provisional numbers are labelled.
