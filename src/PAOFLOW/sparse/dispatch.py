"""Route :class:`PAOFLOW.PAOFLOW` methods to the active engine.

``PAOFLOW`` is the only driver; ``self._engine`` is a
:class:`~PAOFLOW.sparse.engine.SparseEngine` under ``sparse=True``, else ``None``. Each public
method declares one role:

- ``@sparse_override``: the engine's same-name method (or a registered property class, see
  :mod:`PAOFLOW.sparse.properties`) replaces the dense body.
- ``@sparse_shared``: same code in both modes (DFT input stages before any bond list exists,
  bookkeeping).
- ``@sparse_base_cell``: a base-cell ``H(R)`` transform; the bond list is scattered into a dense
  ``HRs``, the dense body runs, and the result is re-truncated with ``sparse_config``. Only
  before doubling and interpolation.
- unmarked: dense-only; :func:`sparse_aware` makes it raise in a sparse run with the reason in
  :data:`DENSE_ONLY_REASONS` rather than fail later on a missing dense array.

In a dense run the wrappers only test ``self._engine``, so the dense pipeline is unchanged.
"""

import functools
import inspect

_ROLE = '_sparse_role'


def sparse_override(method):
    """Run the engine's method of the same name when the run is sparse."""
    name = method.__name__

    @functools.wraps(method)
    def routed(self, *args, **kwargs):
        if getattr(self, '_engine', None) is None:
            return method(self, *args, **kwargs)
        return getattr(self._engine, name)(*args, **kwargs)

    setattr(routed, _ROLE, 'override')
    return routed


def sparse_shared(method):
    """Mark a method whose body is correct in both modes."""
    setattr(method, _ROLE, 'shared')
    return method


def sparse_base_cell(method=None, *, modifies=True):
    """Run a base-cell ``H(R)`` transformation through the dense body.

    Use bare or as ``@sparse_base_cell(modifies=False)`` for methods that only read ``HRs``
    (writers), which keeps the bond list instead of rebuilding it. See
    ``SparseEngine.run_base_cell``.
    """
    if method is None:
        return functools.partial(sparse_base_cell, modifies=modifies)
    name = method.__name__

    @functools.wraps(method)
    def routed(self, *args, **kwargs):
        if getattr(self, '_engine', None) is None:
            return method(self, *args, **kwargs)
        return self._engine.run_base_cell(
            name, lambda: method(self, *args, **kwargs), modifies=modifies
        )

    setattr(routed, _ROLE, 'base_cell')
    return routed


_TO_DENSE = (
    'call to_dense() after pao_hamiltonian() or load_sparse_hamiltonian() (base cell, before '
    'doubling or interpolation), or restart a dense run (sparse=False) with '
    'load_sparse_hamiltonian().'
)

_PHONON = 'it drives finite-displacement DFT runs and their force constants, not H(R); ' + _TO_DENSE

_FAT_BANDS = (
    'it gathers on rank 0 the eigenvectors v_k that bands() stores for every path point and sums '
    '|<mu|n,k>|^2 over the selected orbitals; the sparse path pass keeps no v_k '
    '(site_projected_bands streams its weights per point instead, which is not written for the '
    'orbital selections); ' + _TO_DENSE
)

DENSE_ONLY_REASONS = {
    'coupled_optical_response': (
        'it builds the periodic parts of the Bloch functions from the PAO basis on the FFT grid '
        'of the cell and Wigner-Seitz interpolates the dense HRs for a GMRES density response '
        'over all bands; ' + _TO_DENSE
    ),
    'peierls_field': (
        'it multiplies the dense HRs by Peierls phases, and a periodic cell needs a magnetic '
        'supercell (doubling first), where a sparse run has no HRs: the phases would have to be '
        'applied per bond of the doubled bond list, which is not written; ' + _TO_DENSE
    ),
    'self_consistent_spin': (
        'its self-consistency loop diagonalizes H(k) of the whole grid from the dense HRs at '
        'every iteration and updates the on-site exchange field in HRs; ' + _TO_DENSE
    ),
    'special_displacement': 'it builds ZG supercells for DFT runs from the phonon workflow; '
    + _PHONON,
    'spin_susceptibility': (
        'it differentiates the magnetization of self_consistent_spin(), which is dense-only; '
        + _TO_DENSE
    ),
    'paw_spin_orbit': (
        'it re-reads the DFT wavefunctions, builds the dense (2 nawf, 2 nawf) PAW spin-orbit '
        'operator on the whole k grid and adds it to the spinor HRs of spinor_basis(), which is '
        'dense-only; build the spinor Hamiltonian in a dense run, save_sparse_hamiltonian(), and '
        'load_sparse_hamiltonian() in the sparse one.'
    ),
    'spinor_basis': (
        'it doubles nawf by rewriting HRs in block-ordered spinors, and the sparse run keeps the '
        'band count of the scalar basis (through the base-cell round trip, Si gave 18 of its 36 '
        'bands); build the spinor Hamiltonian in a dense run, save_sparse_hamiltonian(), and '
        'load_sparse_hamiltonian() in the sparse one.'
    ),
    'sscha_setup': _PHONON,
    'sscha_population': _PHONON,
    'sscha_minimize': _PHONON,
    'sscha_hessian': _PHONON,
    'sscha_force_constants': _PHONON,
    'sscha_status': _PHONON,
    'stoner_parameters': (
        'it groups the PAO shells from the orbital count of the dense HRs and integrates the '
        'LSDA spin kernel over the charge density; it feeds self_consistent_spin(), which is '
        'dense-only; ' + _TO_DENSE
    ),
    'z2_invariant': (
        'it writes the dense HRs as an _hr.dat file for Z2Pack/tbmodels, which track the Wannier '
        'charge centres themselves; ' + _TO_DENSE
    ),
    'restart_dump': (
        'it pickles the DataController, which does not hold the bond list or the engine '
        'state; save the base cell with save_sparse_hamiltonian() and restart with '
        'load_sparse_hamiltonian() instead.'
    ),
    'restart_load': (
        'a pickled DataController carries no bond list; restart with load_sparse_hamiltonian().'
    ),
    'memory_check': (
        'it estimates the dense O(nawf^2 nk) arrays, which a sparse run never forms; the '
        'sparse log prints the bond-list size and the doubling pre-flight projection instead.'
    ),
    'minimal': 'it is archival and disabled in the dense pipeline as well.',
    'mirror_chern_number': (
        'it rotates the dense HRs into mirror sectors and hands them to Z2Pack/tbmodels as '
        '_hr.dat files; ' + _TO_DENSE
    ),
    'nonlinear_optics': (
        'it Wigner-Seitz interpolates the dense HRs on its own k-grid and sums r_nm and its '
        'generalized derivative over all PAO bands; ' + _TO_DENSE
    ),
    'trim_non_projectable_bands': (
        'it slices the stored dense pksp/E_k of a dense mesh; the sparse mesh keeps only the '
        'bands of attr["bnd"] in the first place.'
    ),
    'phonon_setup': 'the phonon workflow drives finite-displacement DFT runs, not H(R); '
    + _TO_DENSE,
    'phonons': 'the phonon workflow drives finite-displacement DFT runs, not H(R); ' + _TO_DENSE,
    'born_charges': 'Born charges come from finite-field DFT runs, not H(R); ' + _TO_DENSE,
    'ir_spectrum': 'it is built on the phonon workflow (DFT force constants); ' + _TO_DENSE,
    'raman_spectrum': 'it is built on the phonon workflow (DFT force constants); ' + _TO_DENSE,
    'vibrational_dielectric': 'it is built on the phonon workflow (DFT force constants); '
    + _TO_DENSE,
    'quasi_harmonic': 'it is built on the phonon workflow (DFT force constants); ' + _TO_DENSE,
    'electron_phonon': (
        'it combines the phonon workflow with the dense deformation potentials of HRs; ' + _TO_DENSE
    ),
    'greens': (
        'it solves (E + i eta - H(k))^-1 as dense (nawf, nawf) blocks for every k-point of the '
        'stored dense Hksp and keeps the dense G_loc (and G_k) per energy; ' + _TO_DENSE
    ),
    'orbital_projected_bands': _FAT_BANDS,
    'character_projected_bands': _FAT_BANDS,
    'species_orbital_projected_bands': _FAT_BANDS,
    'hoti_characterize': (
        'it rotates the dense HRs into the lm basis and diagonalizes H(k) over all PAO bands at '
        'the C_n-invariant momenta to count the rotation eigenvalues of the nelec occupied '
        'states; ' + _TO_DENSE
    ),
    'orbital_chern_number': (
        'it rotates the dense HRs into the lm basis and diagonalizes H(k) over all PAO bands on '
        'an nk x nk mesh to project L_z onto the nelec occupied states; ' + _TO_DENSE
    ),
    'spin_chern_number': (
        'it rotates the dense HRs into the lm basis and diagonalizes H(k) over all PAO bands on '
        'an nk x nk mesh to project S_z onto the nelec occupied states; ' + _TO_DENSE
    ),
    'remove_semicore': (
        'it Fourier transforms the dense HRs to H(k) on the whole grid, projects it onto the '
        'valence orbitals and shrinks nawf and every per-orbital array (basis, Sj, Lj, naw, '
        'shells), while the bond list and its orbital map are built for the full basis; '
        + _TO_DENSE
    ),
    'supercell_Hamiltonian': (
        'it builds the dense HRs of the supercell on rank 0 ((N nawf)^2 per stored vector, and a '
        'dense Dnm of 3 (N nawf)^2 floats), which a sparse run never forms; for 2^n repetitions '
        'doubling_Hamiltonian() doubles the bond list instead, otherwise ' + _TO_DENSE
    ),
}
"""Why each dense-only method has no sparse counterpart, and the way out."""


def _dense_only(method):
    name = method.__name__

    @functools.wraps(method)
    def guarded(self, *args, **kwargs):
        if getattr(self, '_engine', None) is not None:
            reason = DENSE_ONLY_REASONS.get(name)
            if reason is None:
                reason = 'it has no sparse implementation yet; ' + _TO_DENSE
            raise NotImplementedError(
                'PAOFLOW.%s is dense-only, and this run was built with sparse=True: %s'
                % (name, reason)
            )
        return method(self, *args, **kwargs)

    setattr(guarded, _ROLE, 'dense')
    return guarded


def sparse_aware(cls):
    """Class decorator: guard every unmarked public method as dense-only."""
    for name, attr in list(vars(cls).items()):
        if name.startswith('_') or not inspect.isfunction(attr) or hasattr(attr, _ROLE):
            continue
        setattr(cls, name, _dense_only(attr))
    return cls


def call_dense(host, name, *args, **kwargs):
    """Call the dense body of a routed method on ``host``, bypassing the engine.

    For engine methods that extend the dense stage rather than replace it
    (the base-cell ``pao_hamiltonian``, the Boltzmann stack in ``transport``).
    """
    return getattr(type(host), name).__wrapped__(host, *args, **kwargs)
