from PAOFLOW import PAOFLOW

savedir = 'silicon.save'


def interpolate(name, path_route, mesh_route):
    """Bands and transport of the case, with one choice of lattice vectors, in output_<name>/."""
    paoflow = PAOFLOW.PAOFLOW(savedir=savedir, outputdir=f'output_{name}', verbose=False)
    paoflow.projections(configuration='standard')
    paoflow.projectability(pthr=0.95)
    paoflow.pao_hamiltonian()
    paoflow.bands(ibrav=2, nk=500, fname='bands', interpolation=path_route)
    paoflow.interpolated_hamiltonian(nfft1=24, nfft2=24, nfft3=24, interpolation=mesh_route)
    paoflow.pao_eigh()
    paoflow.gradient_and_momenta()
    paoflow.adaptive_smearing()
    paoflow.transport(tmin=300.0, tmax=300.0, nt=1, emin=-12.0, emax=2.2, ne=1000)
    paoflow.finish_execution()


# The box of lattice vectors centred on the origin
interpolate('default', 'fft_grid', 'zero_padding')

# The shortest image of every lattice vector
interpolate('wigner_seitz', 'wigner_seitz', 'wigner_seitz')

# The shortest image of every bond
interpolate('wigner_seitz_pairs', 'wigner_seitz_pairs', 'wigner_seitz_pairs')
