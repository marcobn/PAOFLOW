# Orbital magnetization fixtures

bcc Fe, PBE, fully relativistic (12x12x12 nscf save, no interpolation), from the `main.py` that
paoflow-gen writes for the `orbital_magnetization` property (7 December 2026): method 'modern',
EMIN, EMAX, NE = -1, 1, 201; every tenth chemical potential kept.

- `orbital_magnetization.dat`, `orbital_magnetization_aca_shells.dat`: the default file names.
- `om_lowdin.dat`, `om_lowdin_aca_shells.dat`: the same run with `inter_site=True` (16 columns),
  renamed to test the recognition of custom names by the first header line.

The grid is far from converged: the values test the file formats, not the physics.
