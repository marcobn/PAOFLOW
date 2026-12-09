"""PAOFLOW on the Si case: convergence of the constant-tau transport tensors, and the band path
with the Wigner-Seitz interpolation.

Usage: mpirun -np N python paoflow_si_convergence.py   (run by run.sh, in its work folder)

For each interpolated k grid and each smearing (adaptive Gaussian, or none: the Fermi-Dirac
derivative alone) writes output_<smearing>_<n>/sigma*_0.dat, Seebeck*_0.dat and kappa*_0.dat at
300 K on a 2 meV grid of chemical potentials. output_wigner_seitz_64 holds the tensors with the
Wigner-Seitz interpolation on the 64x64x64 grid (no smearing), and output_from_24 holds the bands and the transport
tensors (72x72x72 grid, no smearing) of the Hamiltonian built from the 24x24x24 nscf run.
"""

from PAOFLOW import PAOFLOW

GRIDS = (24, 48, 64)
EMIN, EMAX, NE = -3.0, 2.2, 2601


def hamiltonian(
    outputdir: str, smearing: str | None, savedir: str = 'silicon.save'
) -> PAOFLOW.PAOFLOW:
    p = PAOFLOW.PAOFLOW(
        savedir=savedir, outputdir=outputdir, smearing=smearing, npool=4, verbose=False
    )
    p.projections(basispath='BASIS_PS/', configuration='standard')
    p.projectability(pthr=0.95)
    p.pao_hamiltonian()
    return p


# Band path of the case with the shortest-image Fourier sum instead of the FFT-grid sum
p = hamiltonian('output_wigner_seitz', 'gauss')
p.bands(ibrav=2, nk=2000, fname='bands', interpolation='wigner_seitz')
p.finish_execution()

for n in GRIDS:
    for smearing in ('gauss', None):
        p = hamiltonian(f'output_{smearing}_{n}', smearing)
        p.interpolated_hamiltonian(nfft1=n, nfft2=n, nfft3=n)
        p.pao_eigh()
        p.gradient_and_momenta()
        if smearing is not None:
            p.adaptive_smearing()
        p.transport(tmin=300.0, tmax=300.0, nt=1, emin=EMIN, emax=EMAX, ne=NE)
        p.finish_execution()

# Transport from the 12x12x12 run with the Wigner-Seitz interpolation on the mesh
p = hamiltonian('output_wigner_seitz_64', None)
p.interpolated_hamiltonian(nfft1=64, nfft2=64, nfft3=64, interpolation='wigner_seitz')
p.pao_eigh()
p.gradient_and_momenta()
p.transport(tmin=300.0, tmax=300.0, nt=1, emin=EMIN, emax=EMAX, ne=NE)
p.finish_execution()

# The same from the 24x24x24 nscf run that BoltzTraP2 is also given: bands, then transport
p = hamiltonian('output_from_24', None, savedir='nscf24/silicon.save')
p.bands(ibrav=2, nk=2000, fname='bands')
p.interpolated_hamiltonian(nfft1=72, nfft2=72, nfft3=72)
p.pao_eigh()
p.gradient_and_momenta()
p.transport(tmin=300.0, tmax=300.0, nt=1, emin=EMIN, emax=EMAX, ne=NE)
p.finish_execution()
