"""BoltzTraP2 on a Quantum ESPRESSO nscf run: bands on a k path and constant-tau transport.

Usage: python boltztrap2_si.py <dir with data-file-schema.xml> <kpath.pwscf> <label> <multiplier>

Writes bt2_<label>_bands.dat (eV, absolute; one row per k point of the path) and
bt2_<label>_transport.dat (mu in eV absolute, sigma_xx/tau in S/(m s), S_xx in V/K,
kappa_xx/tau in W/(m K s)) at 300 K. The multiplier is the number of star functions per input
k point (btp2 interpolate -m, default 5); the DOS histogram has 5 meV bins.
"""

import sys

import numpy as np
from BoltzTraP2 import bandlib as BL
from BoltzTraP2 import dft as BTP
from BoltzTraP2 import fite, sphere, units

savedir, kpath_file, label = sys.argv[1:4]
MULTIPLIER = int(sys.argv[4])
BIN = 0.005 * units.eV  # width of the DOS histogram bins
WINDOW = 0.4  # Ha below and above the Fermi level: the bands kept for the fit
TEMPERATURE = 300.0

data = BTP.DFTData(savedir, derivatives=False)
data.bandana(emin=data.fermi - WINDOW, emax=data.fermi + WINDOW)
equivalences = sphere.get_equivalences(data.atoms, data.magmom, len(data.kpoints) * MULTIPLIER)
coeffs = fite.fitde3D(data, equivalences)
lattvec = data.get_lattvec()  # columns are the lattice vectors, bohr

# Band path: Cartesian k in 2 pi / alat (as PAOFLOW writes it for pw.x) to crystal coordinates,
# k_i = a_i . k / (2 pi).
path = np.loadtxt(kpath_file, skiprows=2)[:, :3]
alat = np.linalg.norm(lattvec[:, 0]) * np.sqrt(2.0)  # fcc: |a_1| = alat / sqrt(2)
bands = fite.getBands(path @ lattvec / alat, equivalences, lattvec, coeffs)[0]
np.savetxt(f'bt2_{label}_bands.dat', bands.T / units.eV, fmt='%14.8f')

# Transport, as btp2 integrate does it: bands on the FFT grid of the star functions, a histogram
# DOS and transport DOS, then the Fermi integrals at each chemical potential.
eband, vvband, _ = fite.getBTPbands(equivalences, coeffs, lattvec)
epsilon, dos, vvdos, _ = BL.BTPDOS(eband, vvband, npts=int(np.ptp(eband) / BIN))
temperatures = np.array([TEMPERATURE])
mur = epsilon[np.abs(epsilon - data.fermi) < 0.15]  # chemical potentials, Ha
_, L0, L1, L2, _ = BL.fermiintegrals(
    epsilon, dos, vvdos, mur=mur, Tr=temperatures, dosweight=data.dosweight
)
sigma, seebeck, kappa, _ = BL.calc_Onsager_coefficients(
    L0, L1, L2, mur, temperatures, data.get_volume()
)
np.savetxt(
    f'bt2_{label}_transport.dat',
    np.column_stack([mur / units.eV, sigma[0, :, 0, 0], seebeck[0, :, 0, 0], kappa[0, :, 0, 0]]),
    header=f'T = {TEMPERATURE} K, {len(data.kpoints)} k points, {len(equivalences)} star functions,'
    f' {epsilon.size} bins\nmu (eV, absolute)  sigma_xx/tau (S/m/s)  S_xx (V/K)  kappa_xx/tau (W/m/K/s)',
)
print(label, 'fermi (eV)', data.fermi / units.eV, 'bands kept', data.ebands.shape[0])
