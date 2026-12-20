import numpy as np

from .sparse.dispatch import sparse_aware, sparse_base_cell, sparse_override, sparse_shared
from .records.recorder import recorded


@recorded
@sparse_aware
class PAOFLOW:
    """Post-processing engine for Pseudo-Atomic Orbital (PAO) electronic structure calculations.

    ``PAOFLOW`` reads the output of a plane-wave DFT code (Quantum ESPRESSO or VASP),
    projects the Bloch eigenstates onto a compact PAO basis, and exposes a high-level
    Python API for a broad range of electronic, topological, and transport properties.
    All heavy numerics are MPI-parallelised through ``mpi4py`` and optionally distributed
    across k-point pools to keep per-process memory bounded.

    Typical workflow
    ----------------
    ::

        from PAOFLOW import PAOFLOW

        pf = PAOFLOW(workpath='./', savedir='prefix.save', outputdir='output')
        pf.projections()           # build PAO projections (or read_atomic_proj_QE)
        pf.projectability()        # drop low-projectability bands
        pf.pao_hamiltonian()       # construct H(R) and H(k) in the PAO basis
        pf.interpolated_hamiltonian()  # Fourier-interpolate onto a denser k-grid
        pf.pao_eigh()              # diagonalise → E(k), v(k)
        pf.gradient_and_momenta()  # ∇_k H, momentum matrix
        pf.dos()                   # density of states / projected DOS
        pf.transport()             # Boltzmann transport tensors
        pf.finish_execution()      # print timings and memory usage

    Parameters (constructor)
    ------------------------
    workpath : str, default ``'./'``
        Path to the working directory.
    outputdir : str, default ``'output'``
        Name of the output sub-directory created under ``workpath``.
        When this directory already contains BXSF files and no readable DFT
        data are available, PAOFLOW initializes for a PySKEAF-only calculation.
    inputfile : str, optional
        Path to an XML input file that configures the run.
    savedir : str, optional
        Path to the QE ``.save`` directory (required when not using ``inputfile``).
    model : dict, optional
        Parameters for building the Hamiltonian from a tight-binding model instead
        of a DFT calculation.  Must contain at least the key ``'label'``.
    npool : int, default 1
        Number of k-point pools.  Increasing ``npool`` distributes k-point work
        across MPI ranks and reduces per-process memory.
    smearing : str, optional
        Global smearing type for BZ integration (``None``, ``'m-p'``, or ``'gauss'``).
    save_overlaps : bool, default ``False``
        Retain the wavefunction overlap matrices ``Sks`` in the ``DataController``
        after Hamiltonian construction.  Required for ACBN0.
    acbn0 : bool, default ``False``
        Orthogonalise the PAO Hamiltonian using the ACBN0 procedure.
    verbose : bool, default ``False``
        Enable detailed debugging output.
    restart : bool, default ``False``
        Resume from a previously saved ``.json`` dump (see :meth:`restart_dump`).
    dft : str, default ``'QE'``
        DFT back-end: ``'QE'`` (Quantum ESPRESSO) or ``'VASP'``.
    header_style : str, default ``'color'``
        header style ``'color'`` (large banner) or ``'minimal'`` (small title)
    sparse : bool, default ``False``
        Run on the sparse engine (:mod:`PAOFLOW.sparse`): from ``pao_hamiltonian``
        on, H(R) is a thresholded bond list and no O(nawf² · nk) array is formed.
        ``False`` keeps the dense pipeline.
    sparse_config : dict or None, default ``None``
        Options of the sparse engine, only accepted with ``sparse=True``, e.g.
        ``sparse_config={'bond_order': 24}``.  ``None`` or ``{}`` takes every
        default.  Unknown keys raise.  The options:

        - ``'hopping_threshold'`` (float, eV): drop H(R) elements smaller than this;
          1e-3 when no real-space cutoff is given.  Splits symmetry-protected
          degeneracies, so it is exclusive with ``'rcut'`` and ``'bond_order'``.
        - ``'rcut'`` (float, Bohr): keep whole atom-pair blocks up to this bond
          length instead; preserves the crystal symmetry.
        - ``'bond_order'`` (int): the same cutoff as a count of neighbour shells
          (1 = nearest neighbours); exclusive with ``'rcut'``.
        - ``'hk_solver'`` (``'auto'``, ``'sparse'`` or ``'dense'``, default
          ``'auto'``): eigensolver used at each k-point.
        - ``'nev'`` (int): bands solved per k-point.  By default it is derived
          before every pass: the window reaches from the bottom of the
          spectrum to the highest property ``emax`` plus the margin that
          property needs (four adaptive-smearing widths for DoS-like
          properties, 10 kT at ``tmax`` for transport and doping), capped at
          the well-projected top, and the bands below it are counted at a few
          probe k-points.  Give it to skip that probe or fix the count.
        - ``'interior_window'`` (dict): solve only the states inside an energy
          window.  ``{}`` places it around the property ranges of each pass,
          with the same margins; ``{'elo': -3.0, 'ehi': 3.0}`` (eV) fixes it.
          Properties that need the states below the window are skipped with
          a warning.  Exclusive with ``'nev'``.

        Full semantics: :class:`~PAOFLOW.sparse.config.SparseConfig`.
        Methods with a sparse implementation keep their names and arguments;
        ``pao_eigh``, ``gradient_and_momenta`` and ``adaptive_smearing`` become
        optional (they are fused into the mesh pass the first property runs);
        dense-only methods raise, with the reason, until :meth:`to_dense`.
        Sparse-only features live under :attr:`sparse`: ``with pao.sparse.fused():``
        computes several properties in one pass, and ``pao.sparse.H`` is the bond list.

    Key attributes
    --------------
    data_controller : DataController
        Central data store; all arrays (``HRs``, ``Hks``, ``E_k``, …) and
        scalar attributes live in its ``data_arrays`` and ``data_attributes``
        dictionaries.

    comm, rank, size : MPI communicator and process identifiers.

    Methods — PAO Hamiltonian
    -------------------------
    projections(\\**kw)
        Compute PAO projections from pseudopotential or all-electron basis sets,
        replacing ``projwfc.x``.
    read_atomic_proj_QE()
        Read pre-computed projections from QE's ``atomic_proj.xml``.
    projectability(pthr, shift, k_weights)
        Identify and optionally shift low-projectability bands.
    pao_hamiltonian(shift_type, insulator, write_binary, expand_wedge, symmetrize, …)
        Build the real-space Hamiltonian ``H(R)`` (stored as ``HRs``) and the
        k-space Hamiltonian ``H(k)`` (stored as ``Hks``).
    add_external_fields(Efield, Bfield, HubbardU)
        Apply electric field, Zeeman (exchange-like, eV), or Hubbard-U corrections to ``HRs``.
    spinor_basis()
        Rewrite a spin-degenerate or collinear ``HRs`` in block-ordered spinors.
    magnetic_field(field, spin, orbital, g_s, orbital_angular_momentum)
        Uniform field (T) on site: the spin and atomic orbital Zeeman terms mu_B (L + g_s S).B.
    peierls_field(field, flux_quanta, plane)
        Uniform field coupled to the hoppings (Peierls phases, Landau gauge).
    stoner_parameters(density)
        Stoner integrals of the PAO shells from the LSDA spin kernel (eV per mu_B).
    self_consistent_spin(field, nk, smearing, degauss, stoner, seed, …)
        On-site LSDA (Stoner) mean field: the enhanced spin response or the ordered moment.
    spin_susceptibility(field, nk, smearing, degauss, methods, …)
        Uniform static spin susceptibility: bare, on-site Stoner and the LSDA kernel on the grid.
    write_Hamiltonian(fname)
        Dump ``HRs`` in the Z2Pack format.

    Methods — Hamiltonian manipulation
    ------------------------------------
    interpolated_hamiltonian(nfft1, nfft2, nfft3, reshift_Ef)
        Fourier-interpolate onto a denser k-grid via zero-padding, producing ``Hksp``.
    doubling_Hamiltonian(nx, ny, nz)
        Double the supercell in one or more directions.
    cutting_Hamiltonian(x, y, z)
        Trim periodic images from ``HRs`` along selected axes.
    adhoc_spin_orbit(naw, phi, theta, lambda_p, lambda_d, soc_strengh, soc_species)
        Add phenomenological spin-orbit coupling to ``HRs`` without a DFT+SOC run.

    Methods — Band structure and eigenvalues
    -----------------------------------------
    bands(ibrav, band_path, high_sym_points, spin_orbit, fname, nk)
        Compute and write the band structure along a high-symmetry path.
    pao_eigh(bval)
        Diagonalise ``Hksp`` to obtain eigenvalues ``E_k`` and eigenvectors ``v_k``.
    gradient_and_momenta(band_curvature)
        Compute ∇_k H (``dHksp``) and the momentum matrix ``pksp``.  Optionally
        compute the band-curvature tensor.
    adaptive_smearing(smearing, afac, min_width, max_width)
        Compute adaptive smearing widths ``deltakp`` for BZ integration (optional floor and cap).
    effective_mass(emin, emax, ne)
        Calculate effective mass tensor components along kx, ky, kz.

    Methods — Spectral and spatial quantities
    -------------------------------------------
    dos(do_dos, do_pdos, delta, emin, emax, ne)
        Total and projected density of states (supports adaptive smearing).
    density(nr1, nr2, nr3)
        Real-space electron density on a uniform grid.
    fermi_surface(fermi_up, fermi_dw)
        Extract the Fermi surface within an energy window.
    pyskeaf(fermi_energy, num_interpolation, b_field, azimuthal, polar, ...)
        Calculate quantum-oscillation frequencies from SKEAF-compatible BXSF bands.
    spin_texture(fermi_up, fermi_dw)
        Map the spin expectation value ⟨S⟩ across the Fermi surface.
    wave_function_projection(dimension)
        Site-projected wave-function weights.
    site_projected_bands(site_proj)
        Band structure weighted by on-site probability density.
    ipr(fname)
        Inverse participation ratio (IPR) of PAO eigenstates.
    doping(tmin, tmax, nt, delta, emin, emax, ne, doping_conc, core_electrons, fname)
        Chemical potential as a function of carrier doping and temperature.
    charge_neutral_fermi_level(temperature, nk, nelec, doping, kblock, symmetry, interpolation)
        Charge-neutral (or doped) Fermi level of the PAO bands relative to the DFT one, by
        electron counting on the bands of the run or on a grid interpolated from HRs.

    Methods — Topology and Berry physics
    ----------------------------------------
    topology(eff_mass, Berry, spin_Hall, spin_orbit, spol, ipol, jpol)
        Berry curvature, effective mass, and spin Berry curvature along the
        k-path (the Pfaffian Z2 it writes is legacy: use Z2Pack or berry_phase flows).
    orbital_moment(degeneracy_tol)
        Orbital magnetic moment m_n(k) of the Bloch states on the grid (mu_B).
    orbital_magnetization(emin, emax, ne, temperature, degeneracy_tol, fname)
        Orbital magnetization per cell against the chemical potential (modern theory).
    berry_phase(kspace_method, berry_path, high_sym_points, …)
        Berry/Zak phase via the discretized product formula (Resta 1994).
    anomalous_Hall(do_ac, emin, emax, fermi_up, fermi_dw, ne, delta, a_tensor)
        Anomalous Hall conductivity (and optionally magnetic circular dichroism).
    spin_Hall(twoD, do_ac, emin, emax, ne, delta, fermi_up, fermi_dw, s_tensor, …)
        Spin Hall conductivity and spin circular dichroism.
    rashba_edelstein(emin, emax, ne, temps, twoD, lt, st, …)
        Rashba–Edelstein (inverse spin galvanic effect) tensor.
    find_weyl_points(symmetrize, test_rad, search_grid)
        Locate Weyl nodes in the BZ via Chern-number integration.
    spin_operator(spin_orbit, sh_l, sh_j)
        Build the spin operator matrix ``Sj`` in the PAO basis.

    Methods — Transport
    --------------------
    transport(tmin, tmax, nt, emin, emax, ne, scattering_channels, …)
        Boltzmann semi-classical transport tensors (conductivity, Seebeck, thermal
        conductivity) over a temperature and energy grid.
    dielectric_tensor(delta, intrasmear, emin, emax, ne, d_tensor, degauss)
        Frequency-dependent real and imaginary parts of the dielectric tensor.
    jdos(delta, emin, emax, ne, jdos_smeartype)
        Joint density of states.

    Methods — Utilities
    --------------------
    print_data_keys()
        Print all keys stored in the DataController dictionaries.
    memory_check()
        Estimate peak memory usage in GBytes.
    restart_dump(fname_prefix)
        Pickle the current DataController state for later resumption.
    restart_load(fname_prefix)
        Restore a previously pickled DataController state.
    report_module_time(mname)
        Print wall-clock time elapsed since the last timer reset.
    finish_execution()
        Print total run time and (if verbose) aggregate memory usage across ranks.
    to_dense()
        Continue a ``sparse=True`` run on the dense pipeline, on the same object.

    Notes
    -----
    - The ``DataController`` (``self.data_controller``) is the single source of
      truth for all intermediate results.  Its ``data_arrays`` dict holds NumPy
      arrays (e.g. ``HRs``, ``E_k``, ``pksp``); ``data_attributes`` holds scalar
      configuration values (e.g. ``nawf``, ``nspin``, ``nkpnts``).
    - Each public method guards its core computation in a ``try/except`` block and
      calls ``self.report_exception`` on failure.  Setting
      ``abort_on_exception = True`` in the DataController attributes causes the
      exception to be re-raised immediately.
    - MPI barriers are inserted automatically at the start and end of every
      timed module via :meth:`report_module_time`.
    """

    data_controller = None

    comm = rank = size = None

    start_time = reset_time = None

    # Overestimate factor for guessing memory requirements
    gb_fudge_factor = 4.0

    # Function container for ErrorHandler's method
    report_exception = None

    # SparseEngine when built with sparse=True, else None (see PAOFLOW.sparse.dispatch)
    _engine = None

    @sparse_shared
    def print_data_keys(self):
        """
        Print's out the keys do the data_controller dictionaries, "arrays" and "attributes".
        Each stores the respective data required for the various calculation PAOFLOW can perform.

        Arguments:
            None

        Returns:
            None
        """
        if self.rank == 0:
            self.data_controller.print_data()
        self.comm.Barrier()

    def __init__(
        self,
        workpath='./',
        outputdir='output',
        inputfile=None,
        savedir=None,
        model=None,
        npool=1,
        smearing=None,
        save_overlaps=False,
        acbn0=False,
        verbose=False,
        restart=False,
        dft='QE',
        header_style='color',
        unfold_kpoints=False,
        sparse=False,
        sparse_config=None,
    ):
        """
        Initialize the PAOFLOW class, either with a save directory with required QE output or with an xml inputfile
        Arguments:
            workpath (str): Path to the working directory
            outputdir (str): Name of the output directory (created in the working directory path)
            inputfile (str): (optional) Name of the xml inputfile
            savedir (str): QE .save directory or VASP directory
                For 'VASP', the default location for POTCAR is savedir.
                Or specify environmental variable $PAOFLOW_POTCAR_DIR
            model (dict): Dictionary with 'label' key and parameters to build Hamiltonian from TB model
            npool (int): The number of pools to use. Increasing npool may reduce memory requirements.
            smearing (str): Smearing type (None, m-p, gauss)
            save_overlaps (bool): If True the wavefunction overlaps will be saved to the DataController
            acbn0 (bool): If True the Hamiltonian will be Orthogonalized after construction
            verbose (bool): False supresses debugging output
            restart (bool): True if the run is being restarted from a .json data dump.
            dft (str): 'QE' or 'VASP'
            unfold_kpoints (bool): The QE nscf was run with ``K_POINTS automatic`` (Gamma-centred) and
                holds only the irreducible wedge: expand its k-points, eigenvalues and wavefunctions
                to the full grid by symmetry, so that projections and the PAO Hamiltonian
                (``expand_wedge=False``) are those of a full-grid nscf. Needed by the
                electron-phonon vertex, which requires the projections at every k. QE only
            sparse (bool): True runs on the sparse engine, False (default) on the dense pipeline
            sparse_config (dict or None): Options of the sparse engine (only with sparse=True), e.g. {'bond_order': 24} or {'bond_order': 8, 'interior_window': {}}; None takes the defaults
        Returns:
            None
        """
        from time import time

        from mpi4py import MPI

        from .DataController import DataController
        from .sparse.config import SparseConfig
        from .utils.header import header

        if not isinstance(sparse, bool):
            hint = (
                ' Pass sparse=True and the options as sparse_config=%r.' % (sparse,)
                if isinstance(sparse, dict)
                else ''
            )
            raise TypeError(
                'sparse= takes True or False; got %r.%s' % (type(sparse).__name__, hint)
            )
        if not sparse and sparse_config is not None:
            raise ValueError(
                'sparse_config= was given but sparse=False: set sparse=True to run on the '
                'sparse engine, or drop sparse_config.'
            )
        sparse = SparseConfig.parse(sparse_config) if sparse else None

        # -------------------------------
        # Initialize Parallel Execution
        # -------------------------------
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        # -----------------
        # Print Header
        # Initialize Time
        # --------------
        if self.rank == 0:
            header(style=header_style)
            self.start_time = self.reset_time = time()

        # Initialize Data Controller
        self.data_controller = DataController(
            workpath,
            outputdir,
            inputfile,
            model,
            savedir,
            npool,
            smearing,
            save_overlaps,
            acbn0,
            verbose,
            restart,
            dft,
            unfold_kpoints=unfold_kpoints,
        )

        self.report_exception = self.data_controller.report_exception
        # what a restart needs to rebuild the session without a JSON dump
        # (see load_sparse_hamiltonian)
        self._session = dict(
            workpath=workpath, outputdir=outputdir, npool=npool, smearing=smearing, verbose=verbose
        )

        if not restart:
            # Data Attributes
            attr = self.data_controller.data_attributes

            attr['scipyfft'] = True

        # Report execution information
        if self.rank == 0:
            if restart:
                print('Run starting from Restart data.')
            else:
                if attr.get('bxsf_only', False):
                    print('PySKEAF-only execution using BXSF files in %s' % attr['opath'])
                elif self.size == 1:
                    print('Serial execution')
                else:
                    print(
                        'Parallel execution on %d processors and %d pool'
                        % (self.size, attr['npool'])
                        + ('' if attr['npool'] == 1 else 's')
                    )

        # Do memory checks
        if (
            sparse is None
            and model is None
            and not restart
            and self.rank == 0
            and not attr.get('bxsf_only', False)
        ):
            gbyte = self.memory_check()
            print('Estimated maximum array size: %.2f GBytes\n' % (gbyte))

        if sparse is not None:
            from .sparse.engine import SparseEngine

            self._engine = SparseEngine(self, sparse)

        self.report_module_time('Initialization')

    @property
    def sparse(self):
        """The sparse engine, for features that exist only in sparse mode
        (fused, the bond list H)."""
        if self._engine is None:
            raise RuntimeError(
                'This run is dense: build it with PAOFLOW(..., sparse=True) (options in '
                'sparse_config={...}) to use the sparse engine.'
            )
        return self._engine

    @sparse_shared
    def to_dense(self):
        """
        Continue a sparse run on the dense pipeline.

        Scatters the base-cell bond list into a dense 'HRs' (plus 'Hks' and 'Dnm'),
        leaving the DataController as dense 'pao_hamiltonian' would with the truncated
        model, and drops the sparse engine: every later call on this object runs the
        dense code, so every dense property becomes available.

        Call after 'pao_hamiltonian' or 'load_sparse_hamiltonian' and before
        'doubling_Hamiltonian', 'interpolated_hamiltonian' or the first solve.

        Returns:
            None
        """
        self.sparse.release_to_dense()
        self._engine = None

    @sparse_shared
    def report_module_time(self, mname):
        from time import time

        self.comm.Barrier()

        if self.rank == 0:
            # White spacing between module name and reported time
            spaces = 35
            lmn = len(mname)
            if len(mname) > spaces:
                print('DEBUG: Please use a shorter module tag.')
                self.comm.Abort()

            # Format string and print
            lms = spaces - lmn
            dt = time() - self.reset_time
            print('%s in: %s %8.3f sec' % (mname, lms * ' ', dt), flush=True)
            self.reset_time = time()

    def restart_dump(self, fname_prefix='paoflow_dump'):
        """
        Saves the necessary information to restart a PAOFLOW run from any step in calculation.

        Arguments:
            fname_prefix (str): Prefix of the filenames which will be written. Files are written to the directory housing the python script which instantiates PAOFLOW, unless otherwise specified in this argument.

        Returns:
            None
        """
        from pickle import HIGHEST_PROTOCOL, dump

        fname = fname_prefix + '_%d' % self.rank + '.json'

        arry, attr = self.data_controller.data_dicts()
        with open(fname, 'wb') as f:
            dump([arry, attr], f, HIGHEST_PROTOCOL)

        self.report_module_time('Restart DUMP')

    def restart_load(self, fname_prefix='paoflow_dump'):
        """
        Loads the previously dumped save files and populates the DataController with said data.

        Arguments:
            fname_prefix (str): Prefix of the filenames which will be written. Files are written to the directory housing the python script which instantiates PAOFLOW, unless otherwise specified in this argument.

        Returns:
            None
        """
        from os.path import exists
        from pickle import load

        fname = fname_prefix + '_%d' % self.rank + '.json'
        if not exists(fname):
            print('Restart file named %s does not exist.' % fname)
            raise OSError('File: %s not found.' % fname)

        arry, attr = None, None
        with open(fname, 'rb') as f:
            arry, attr = load(f)

        if self.size != attr['mpisize']:
            print('Restarted runs must use the same number of cores as the original run.')
            raise ValueError('Number of processors does not match that of the previous run.')

        self.data_controller.data_arrays = arry
        self.data_controller.data_attributes = attr

        self.report_module_time('Restart LOAD')

    def memory_check(self):
        """
        Estimate PAOFLOW's memory requirements with a "fudge factor" defined above

        Arguments:
            None

        Returns:
            gbyte (float): Estimated number of Gigabytes required in memory for PAOFLOW to run.
        """
        dxdydz = 3
        B_to_GB = 1.0e-9
        ff = self.gb_fudge_factor
        bytes_per_complex = 128 // 8
        arry, attr = self.data_controller.data_dicts()
        nd1, nd2, nd3 = attr['nk1'], attr['nk2'], attr['nk3']
        spins, num_wave_functions = attr['nspin'], attr['nawf']
        return (
            num_wave_functions**2
            * (nd1 * nd2 * nd3)
            * spins
            * dxdydz
            * bytes_per_complex
            * ff
            * B_to_GB
        )

    @sparse_override
    def finish_execution(self):
        """
        Finish the PAOFLOW execution. Print out run time and maximum memory usage

        Arguments:
            None

        Returns:
            None
        """
        import resource
        from time import time

        from mpi4py import MPI

        if self.rank == 0:
            tt = time() - self.start_time
            print('Total CPU time =%s%8.3f sec' % (25 * ' ', tt))
            # The run record (paoflow_outputs.json) is marked finished by the @recorded wrapper
            # of this method (records/recorder.py).

        verbose = self.data_controller.data_attributes['verbose']

        if verbose:
            # Add up memory usage from each core.  ru_maxrss is in kilobytes on
            # Linux but in bytes on macOS/BSD.
            import sys

            to_gb = 1024.0**3 if sys.platform == 'darwin' else 1024.0**2
            mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            mem = np.array([mem], dtype=float)
            mem0 = np.zeros(1, dtype=float) if self.rank == 0 else None
            self.comm.Reduce(mem, mem0, op=MPI.SUM, root=0)

            if self.rank == 0:
                print('Memory usage on rank 0:  %6.4f GB' % (mem[0] / to_gb))
                print('Maximum concurrent memory usage:  %6.4f GB' % (mem0[0] / to_gb))

    @sparse_shared
    def projections(
        self,
        configuration=None,
        basispath=None,
        internal=None,
        pseudo_orbitals='auto',
        r_box=None,
        n_points=2000,
        save_basis=False,
        plain_overlap=False,
    ):
        """
        Calculate the projections on the atomic basis provided by the pseudopotential or
        on the all-electron internal basis sets.
        Replaces projwfc.

        Parameters
        ----------
        basispath : str, optional
            Directory containing the per-element ``BASIS/<elem>/*.dat``
            files of the augmenting shells (the shipped all-electron tables or the
            ``BASIS_PS`` of ``paoflow-genbasis-ps``). Without it the augmenting shells of
            ``'standard'``, ``'extended'`` and of a dict are generated at run time from the
            pseudopotentials of the run (UPF files for QE, POTCAR datasets for VASP): the
            shells the pseudopotential carries as pseudo-orbitals as stored, the others as
            eigenstates of the pseudo-atom in a box selected by the ghost filter of
            :mod:`PAOFLOW.basis_gen` (``projection.radial_shell_basis``). This is the route
            for VASP input, whose PAW datasets are read from ``potcar_dir`` (see the
            constructor).
        configuration : dict, str, or None, optional
            How to build the projection basis:

            * ``'minimal'`` — use the pseudo-atomic wavefunctions
              shipped in each species' UPF file (smooth, matches the
              default QE projwfc behaviour). This is internal = False
              Spans the valence bands well; conduction states need
              "standard", "extended" or an explicit
              configuration dict.
            * ``'standard'`` — AE basis built from ``basispath``: the
              minimal valence set augmented with (a) the next missing
              angular-momentum channel at ``nmax`` (e.g. ``3D`` for
              Si) and (b) ``(n+1)L`` for each occupied shell — see
              :func:`PAOFLOW.inputs.basis_presets.standard_augmentation`.
              Provides a moderate set of conduction states without the
              full "extended" polarization.
            * ``'extended'`` — AE basis built from ``basispath``: the
              UPF valence shells plus a generous rule-based set of
              polarization shells (see
              :func:`PAOFLOW.inputs.basis_presets.extended_augmentation`).
            * ``dict`` — explicit per-element mapping
              ``{element: spec}``.  Each ``spec`` may be a list of shell
              labels (``['3S', '3P', '4S']`` — used verbatim) or a preset
              name string (``'standard'``, ``'extended'`` …) resolved for
              that element.  This lets you ask for a curated preset on
              some species while hand-picking orbitals on others, e.g.
              ``{'Ga': 'standard', 'As': ['4S', '4P', '3D']}``.  Consumed
              by the AE-only builder.
              Backwards-compatible with previous releases.
            * ``None`` — keep whatever is already stored in
              ``arry['configuration']`` (legacy behaviour).
        internal: for backward compatibility only, not used
        pseudo_orbitals : {'auto', True, False}, optional
            Take the shells that the pseudopotential provides as pseudo-orbitals (``PP_PSWFC``
            of a UPF, bound reference states of a POTCAR dataset) from the pseudopotential and
            only the remaining shells of the configuration from the tables of ``basispath``
            (or from the generator without it). ``'auto'`` does so for ultrasoft / PAW
            pseudopotentials (the stored pseudo-orbitals are the only radial functions
            consistent with their augmented metric; all-electron tables project PAW semicore
            bands poorly) and keeps the pure table basis for norm-conserving ones; ``True`` /
            ``False`` force either choice (``False`` with the generator route solves every
            shell in the box). Not with the ``'minimal'`` preset (already the pseudo-orbital
            basis). With spin-orbit coupling a fully relativistic UPF gives each ``j`` block
            its own pseudo-orbital; scalar ones (POTCAR) fill both blocks, as scalar tables do.
        r_box : float, optional
            Generator route only: radius of the confining box of the radial solver (bohr),
            default ``min(r_max of the mesh, 10)``.
        n_points : int, optional
            Generator route only: mesh size of the radial solver.
        save_basis : bool, optional
            Generator route only: write the generated radial functions to
            ``outputdir/BASIS_PS/<elem>/<shell>.dat`` (the table format) for inspection.
        plain_overlap : bool, optional
            Skip the augmented metric of ultrasoft / PAW pseudopotentials and project with the
            plain plane-wave overlap after re-orthonormalising the bands (the behaviour before
            October 2026, approximate: symmetry breaking at a few k-points, inflated
            projectabilities). A warning is printed whenever the plain overlap is used with
            augmented pseudopotentials, for this or any other reason.
        """

        from .inputs.basis_presets import (
            resolve_configuration,
            resolve_configuration_dict,
        )
        from .projection.do_atwfc_proj import (
            build_aewfc_basis,
            build_pswfc_basis_all,
            calc_proj_and_ovlp_k,
            calc_proj_k,
        )
        from .utils.communication import gather_full, scatter_full

        arry, attr = self.data_controller.data_dicts()

        if basispath is not None:
            attr['basispath'] = basispath

        preset = None
        if configuration is not None:
            if isinstance(configuration, str):
                preset = configuration.lower()
                arry['configuration'] = resolve_configuration(self.data_controller, configuration)
                if attr.get('verbose') and self.rank == 0:
                    print("Resolved configuration preset '%s':" % configuration)
                    for elem, shells in arry['configuration'].items():
                        print('  %-3s : %s' % (elem, ', '.join(shells)))
            elif isinstance(configuration, dict):
                # Per-element dict: each value may be an explicit list of
                # shells or a preset name ('standard', 'extended', ...), so
                # the user can ask for a curated preset on some species
                # while hand-picking orbitals on others.
                arry['configuration'] = resolve_configuration_dict(
                    self.data_controller, configuration
                )
                preset = 'dict'
                if attr.get('verbose') and self.rank == 0:
                    print('Resolved configuration dict:')
                    for elem, shells in arry['configuration'].items():
                        print('  %-3s : %s' % (elem, ', '.join(shells)))
            else:
                raise TypeError(
                    'configuration must be a dict, a preset string '
                    "('minimal', 'standard' or 'extended'), or None; got %r"
                    % type(configuration).__name__
                )

        # Dispatch to the correct basis builder.
        #   'minimal'  -> pseudo PSWFC from UPF (smooth, matches QE bands).
        #   'standard' -> AE basis from BASIS/ (valence + same-L next-n
        #                 polarization shells; ~2× minimal).
        #   'extended' -> AE basis from BASIS/ (valence + generous
        #                 rule-based polarization shells).
        if preset == None or preset == 'minimal':
            basis, arry['shells'] = build_pswfc_basis_all(self.data_controller)
        elif not attr.get('basispath'):
            # generator route: the shells of the configuration from the pseudopotentials
            from .projection.radial_shell_basis import build_generated_basis

            if attr.get('verbose') and self.rank == 0:
                print('Basis generated from the pseudopotentials (no table directory)')
            basis, arry['shells'] = build_generated_basis(
                self.data_controller,
                prefer_pswfc=pseudo_orbitals in ('auto', True),
                r_box=r_box,
                n_points=n_points,
                save_basis=save_basis,
            )
        else:
            use_pseudo = pseudo_orbitals
            if use_pseudo == 'auto':
                from .inputs.pseudopotentials import load_pseudopotentials
                from .projection.augmentation import is_augmented

                try:
                    use_pseudo = any(
                        is_augmented(data)
                        for data in load_pseudopotentials(self.data_controller).values()
                    )
                except FileNotFoundError:
                    if attr.get('dft') != 'VASP':
                        raise
                    # no POTCAR datasets: tables only, and the plain overlap below (warning
                    # printed by build_augmentation)
                    use_pseudo = False
            if use_pseudo:
                from .inputs.basis_presets import minimal_shells_from_upf
                from .projection.do_atwfc_proj import build_basis_from_sources
                from .projection.radial_shell_basis import build_mixed_basis_with_tables

                pseudo_labels = {}
                for elem in arry['configuration']:
                    available = {
                        lbl.upper() for lbl in minimal_shells_from_upf(self.data_controller, elem)
                    }
                    pseudo_labels[elem] = [
                        lbl for lbl in arry['configuration'][elem] if lbl.upper() in available
                    ]
                if attr.get('verbose') and self.rank == 0:
                    for elem, labels in pseudo_labels.items():
                        print('  %-3s: %s from the pseudopotential pseudo-orbitals, %s from %s' % (
                            elem, ', '.join(labels) or 'nothing',
                            ', '.join(l for l in arry['configuration'][elem] if l not in labels) or 'nothing',
                            attr.get('basispath')))  # fmt: skip
                if attr.get('dftSO', False):
                    # spin-orbit: the j-resolved pseudo-orbitals of fully relativistic UPFs
                    # (scalar ones duplicated into the j blocks), tables j-resolved when available
                    basis, arry['shells'] = build_mixed_basis_with_tables(
                        self.data_controller, pseudo_labels
                    )
                else:
                    basis, arry['shells'] = build_basis_from_sources(
                        self.data_controller, pseudo_labels
                    )
            else:
                basis, arry['shells'] = build_aewfc_basis(self.data_controller)

        # Expose the per-orbital atomic-basis records (r, wfc, l, m, atom,
        # tau, label) so that downstream modules can reconstruct the
        # actual PAO radial functions used by the projection.  Required
        # by ``hamiltonian.nonlocal_velocity.load_pao_orbitals`` (position
        # dipoles) when the production run uses an AE / extended basis that
        # does not match the UPF pswfc set.
        arry['atomic_basis'] = basis

        # Ultrasoft / PAW pseudopotentials: the projections, the overlap of the atomic
        # orbitals and the orthonormality of the bands are all taken in the augmented
        # metric S = 1 + sum q_ij |beta_i><beta_j| (None for norm-conserving sets and VASP).
        from .projection.augmentation import build_augmentation, plain_overlap_warning

        arry['augmentation'] = None if plain_overlap else build_augmentation(self.data_controller)
        if arry['augmentation'] is not None and self.rank == 0 and attr.get('verbose'):
            print(
                'Ultrasoft / PAW pseudopotentials: projections in the augmented %smetric '
                '(%d projectors)'
                % ('spinor ' if arry['augmentation'].spin_orbit else '', arry['augmentation'].nproj)
            )
        if arry['augmentation'] is None and self.rank == 0:
            plain_overlap_warning(self.data_controller, requested=plain_overlap)

        nkpnts = len(arry['kpnts'])
        nbnds = attr['nbnds']
        nspin = attr['nspin']
        natwfc = len(basis)
        attr['nawf'] = natwfc

        arry['Dnm'] = np.empty((attr['nawf'], attr['nawf'], 3))
        for i in range(3):
            for n in range(attr['nawf']):
                for m in range(attr['nawf']):
                    arry['Dnm'][n, m, i] = basis[n]['tau'][i] - basis[m]['tau'][i]

        # When the ACBN0 flag is active we need to collect the true non-orthogonal
        # atomic-orbital overlap S(k) in addition to the projections so that:
        #   1. do_non_ortho can produce the correct H = S^{1/2} H_orth S^{1/2}, and
        #   2. kovp.npy contains the genuine S(k) for the ACBN0 density-matrix and
        #      generalised eigenproblem in ACBN0.Dk / ACBN0._eigh_all_k.
        # For non-ACBN0 runs the overhead of computing the overlap is unnecessary, so
        # we keep the old single-return code path.
        acbn0_active = bool(arry.get('acbn0', False) or attr.get('acbn0', False))

        # Scatter the k-points with scatter_full, not load_balancing: the two
        # agree only for npool == 1, and this partition has to match the one
        # build_Hks and DataController.full_projections use.
        k_local = scatter_full(np.arange(nkpnts, dtype=int), attr['npool'])
        nk_local = k_local.size
        Unewaux = np.zeros((nk_local, nbnds, natwfc, nspin), dtype=complex)

        if acbn0_active:
            # Accumulate the per-k overlap; for nspin>1 both spin channels share
            # the same atomic-orbital geometry so a single overlap per k suffices.
            Skaux = np.zeros((nk_local, natwfc, natwfc), dtype=complex)
            for ispin in range(nspin):
                for ikl in range(nk_local):
                    ik = int(k_local[ikl])
                    proj_k, Sk = calc_proj_and_ovlp_k(self.data_controller, basis, ik, ispin)
                    Unewaux[ikl, :, :, ispin] = proj_k
                    if ispin == 0:  # overlap is spin-independent
                        Skaux[ikl] = Sk
        else:
            for ispin in range(nspin):
                for ikl in range(nk_local):
                    Unewaux[ikl, :, :, ispin] = calc_proj_k(
                        self.data_controller, basis, int(k_local[ikl]), ispin
                    )

        # Keep U scattered over k-points: replicating it on every rank is the
        # dominant memory cost for large systems.  Use
        # DataController.full_projections() to assemble it on demand.
        arry['U_local'] = Unewaux
        arry['basis'] = basis

        if arry['augmentation'] is not None and nk_local > 0:
            # One sanity check of the projectors and charges: the stored bands must be
            # orthonormal in the augmented metric (QE's S-orthonormalisation).
            from .projection.augmentation import k_plus_g_vectors
            from .projection.do_atwfc_proj import read_dft_wfc

            gkspace, wfc = read_dft_wfc(
                self.data_controller, int(k_local[0]), 0, orthonormalize=False
            )
            beta = arry['augmentation'].beta(k_plus_g_vectors(gkspace))
            ovp = arry['augmentation'].overlap(wfc['wfc'], wfc['wfc'], beta)
            deviation = float(np.abs(ovp - np.eye(ovp.shape[0])).max())
            if deviation > 1.0e-3:
                hint = (
                    ' (VASP: the POTCAR datasets must be those of the run, which must use '
                    'LREAL = .FALSE., the reciprocal-space projectors)'
                    if attr.get('dft') == 'VASP'
                    else ''
                )
                print(
                    'WARNING (rank %d): <psi|S|psi> deviates from the identity by %.1e at '
                    'k-point %d: check the pseudopotential files of the save directory%s'
                    % (self.rank, deviation, int(k_local[0]) + 1, hint)
                )
            elif self.rank == 0 and attr.get('verbose'):
                print('<psi|S|psi> - 1 at k-point %d: %.1e' % (int(k_local[0]) + 1, deviation))

        if acbn0_active:
            # Gather the distributed per-k overlaps on rank 0 and store as
            # arry['Sks'] with shape (natwfc, natwfc, nkpnts) so that
            # do_build_pao_hamiltonian's do_non_ortho call (and write_Hk_acbn0)
            # pick it up transparently.  The ACBN0 loader in ACBN0.read_ham_data
            # expects kovp.npy ravelled in C order from (natwfc, natwfc, nkpnts).
            Snew = gather_full(Skaux, attr['npool'])
            del Skaux
            if self.rank == 0:
                # Reorder to (natwfc, natwfc, nkpnts) expected by do_non_ortho
                arry['Sks'] = np.ascontiguousarray(np.moveaxis(Snew, 0, 2))
            del Snew
            self.data_controller.broadcast_single_array('Sks')

        self.report_module_time('Projections')

    @sparse_shared
    def read_atomic_proj_QE(self):
        """
        Read the wavefunctions and overlaps from atomic-proj.xml, written by Quantum Espresso
        in the .save directory specified in PAOFLOW's constructos. They are saved to the
        DataController's arrays dictionary with keys 'U' and 'Sks', respectively.
        """
        from os.path import exists, join

        from .inputs.read_upf import UPF
        from .projection.do_atwfc_proj import build_pswfc_basis_all

        arry, attr = self.data_controller.data_dicts()
        fpath = attr['fpath']
        if exists(join(fpath, 'atomic_proj.xml')):
            from .inputs.read_QE_xml import parse_qe_atomic_proj

            if attr['acbn0'] and not attr['save_overlaps']:
                if self.rank == 0:
                    print(
                        'WARNING: ACBN0 requires wavefunction overlaps. Setting save_overlaps to True.'
                    )
                attr['save_overlaps'] = True
            parse_qe_atomic_proj(self.data_controller, join(fpath, 'atomic_proj.xml'))
        else:
            raise Exception('atomic_proj.xml was not found.\n')

        # arry['lchia'] = {}  # no longer needed remove soon arry['shells'] is enough
        arry['jchia'] = {}
        arry['shells'] = {}
        for at, pseudo in arry['species']:
            fname = join(attr['fpath'], pseudo)
            if exists(fname):
                upf = UPF(fname)
                arry['shells'][at] = upf.shells
                arry['jchia'][at] = upf.jchia
                # arry['lchia'][at] = upf.lchia  # no longer needed remove soon
            else:
                raise Exception('Pseudopotential not found: %s' % fname)

        # Silencing verbose for a moment
        verbose_status = attr['verbose']
        if verbose_status == True:
            attr['verbose'] = False
        basis, _ = build_pswfc_basis_all(self.data_controller)
        # Restoring verbose
        if verbose_status == True:
            attr['verbose'] = True

        arry['Dnm'] = np.empty((attr['nawf'], attr['nawf'], 3))
        for i in range(3):
            for n in range(attr['nawf']):
                for m in range(attr['nawf']):
                    arry['Dnm'][n, m, i] = basis[n]['tau'][i] - basis[m]['tau'][i]

        arry['basis'] = basis

    @sparse_shared
    def projectability(self, pthr=0.95, shift='auto', k_weights=False):
        """
        Calculate the Projectability Matrix to determine how many states need to be shifted

        Arguments:
            pthr (float): The minimum allowed projectability for high projectability states
            shift (str or float): If 'auto' the shift will be automatic. Otherwise the shift will be the value of 'shift'
            k_weights (bool): Average the projectability with the BZ weights of the k-points (``kpnts_wght``)
                instead of the plain mean over the stored k-points.  On an irreducible-wedge nscf this gives the
                full-grid band count and 'auto' shift (use it with ``pao_hamiltonian(expand_wedge=True)``); on a full
                grid it changes nothing.  Default False (the plain mean).

        Returns:
            None
        """
        from .projection.do_projectability import do_projectability

        attr = self.data_controller.data_attributes

        if 'pthr' not in attr:
            attr['pthr'] = pthr
        if 'shift' not in attr:
            attr['shift'] = shift
        attr['projectability_k_weights'] = bool(k_weights)

        try:
            do_projectability(self.data_controller)
        except Exception as e:
            self.report_exception('projectability')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Projectability')

    @sparse_override
    def pao_hamiltonian(
        self,
        shift_type: int = 1,
        insulator: bool = False,
        write_binary: bool = False,
        expand_wedge: bool = True,
        symmetrize: bool = False,
        thresh: float = 1.0e-6,
        max_iter: int = 16,
        filtered_states: str = 'keep',
        window_margin: float = 0.3,
    ) -> None:
        """Construct the PAO tight-binding Hamiltonian.

        Parameters
        ----------
        shift_type : int
            Shift type: 0 (PRB 2013), 1 (PRB 2016), 2 (no shift).
        insulator : bool
            Mark the system as an insulator.
        write_binary : bool
            Write the Hamiltonian in binary form.
        expand_wedge : bool
            Expand an irreducible-wedge k-grid to the full grid.
        symmetrize : bool
            Symmetrize the Hamiltonian (``pao_sym``).
        thresh : float
            Convergence threshold of the symmetrization.
        max_iter : int
            Iterations of the symmetrization.
        filtered_states : {'keep', 'window'}
            How the band sums of the responses treat the filtered states, the eigenstates that
            the projectability filter puts at the shift :math:`\\kappa`. ``'keep'`` (default):
            every PAO state enters every band sum, as before December 2026. ``'window'``: the
            terms that depend on the energy of the filtered states stop at the window top
            :math:`W = \\kappa -` ``window_margin``: the spin and orbital currents become
            :math:`J_W = \\tfrac12(O P_W v + v P_W O)` (``spin_Hall``, ``orbital_Hall``,
            ``kubo_response``, ``kubo_optical_response``, ``linear_response``), the orbital moment
            sums its intermediate states below :math:`W` (``orbital_moment``,
            ``orbital_magnetization``), and the optical pairs (the AC Hall conductivities,
            ``kubo_optical_response``, ``nonlinear_optics``) stop there. The geometric terms
            (the anomalous Hall conductivity, the intrinsic term of the static charge current,
            the Berry curvature, the band curvature, the generalized derivative of the
            non-linear optics) keep every state. Read by every later step, dense and sparse.
        window_margin : float
            Distance (eV) of the window top below the shift, with ``filtered_states='window'``.

        Returns
        -------
        None
            Populates the DataController with ``HRs`` and ``Hks``; stores the attributes
            ``filtered_states`` and ``window_margin``.

        Raises
        ------
        ValueError
            Unknown ``filtered_states``, a negative ``window_margin``, or ``'window'`` with
            ``shift_type=2`` (the filtered states then sit at zero energy, inside the spectrum).

        Notes
        -----
        The PAO Hamiltonian is :math:`H = AEA^\\dagger + \\kappa Q`. Its filtered states have a
        geometry but no energy: the velocity between a projectable state and a filtered one is
        :math:`v_{nq} = (\\kappa - E_n)\\langle n|\\partial q\\rangle`, so a term of a band sum grows,
        decays or stays constant with :math:`\\kappa` according to the powers of :math:`\\kappa` it
        carries. ``'window'`` removes the dependence on :math:`\\kappa` of the growing and decaying
        terms. At the automatic shift it changes the orbital Hall conductivity of MoS2 by -26 %,
        its valley orbital moment by -10 % and the spin Hall conductivity of Pt by +3.5 %
        (``docs/internals/response-engine.md``).
        """
        from .hamiltonian.do_build_pao_hamiltonian import (
            do_build_pao_hamiltonian,
            do_Hks_to_HRs,
        )
        from .response.kubo_operators import FILTERED_STATES
        from .utils.get_K_grid_fft import get_K_grid_fft

        # Data Attributes and Arrays
        arrays, attr = self.data_controller.data_dicts()

        if filtered_states not in FILTERED_STATES:
            raise ValueError(
                f'filtered_states={filtered_states!r}: choose one of {", ".join(FILTERED_STATES)}'
            )
        if float(window_margin) < 0.0:
            raise ValueError(f'window_margin must be >= 0 eV, got {window_margin}')
        if filtered_states == 'window' and attr.get('shift_type', shift_type) == 2:
            raise ValueError(
                "filtered_states='window' needs a shift: with shift_type=2 the filtered states "
                'sit at zero energy, inside the spectrum'
            )
        attr['filtered_states'] = filtered_states
        attr['window_margin'] = float(window_margin)

        if insulator:
            attr['insulator'] = True
        if 'shift_type' not in attr:
            attr['shift_type'] = shift_type
        if 'write_binary' not in attr:
            attr['write_binary'] = write_binary

        attr['symm_thresh'] = thresh
        attr['symmetrize'] = symmetrize
        attr['symm_max_iter'] = max_iter
        attr['expand_wedge'] = expand_wedge
        #  Skip open_grid when all k-points are included (no symmetry)
        #  Note expand_wedge is still required for VASP even not using symmetry.
        #  This is because we need find_equiv_k() in paosym to have the correct k-point ordering.

        if attr['symmetrize'] and attr['acbn0']:
            if self.rank == 0:
                print(
                    'WARNING: Non-ortho is currently not supported with pao_sym. Use nosym=.true., noinv=.true.'
                )

        try:
            do_build_pao_hamiltonian(self.data_controller)
            # Hks stays on rank 0: every consumer either guards on rank 0 or goes
            # through DataController.full_hamiltonian_k().

        except Exception as e:
            self.report_exception('pao_hamiltonian')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Building Hks')

        # Done with U and Sks
        for key in ('U', 'U_local'):
            if key in arrays:
                del arrays[key]

        try:
            do_Hks_to_HRs(self.data_controller)

            ### PARALLELIZATION
            self.data_controller.broadcast_single_array('HRs')

            get_K_grid_fft(self.data_controller)
        except Exception as e:
            self.report_exception('pao_hamiltonian')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('k -> R')

    def minimal(self, first_band=None, R=False):
        from .projection.do_minimal import do_minimal

        raise Exception('ONLY FOR ARCHIVAL PUTPOSES - DO NOT USE')
        do_minimal(self.data_controller, first_band)
        if R:
            from .hamiltonian.do_build_pao_hamiltonian import do_Hks_to_HRs

            do_Hks_to_HRs(self.data_controller)
            self.data_controller.broadcast_single_array('HRs')

    @sparse_base_cell
    def add_external_fields(self, Efield=[0.0], Bfield=[0.0], HubbardU=[0.0]):
        """
        Add External Fields and Corrections to the Hamiltonian 'HRs'

        Arguments:
            Efield (ndarray): uniform electric field (V/A); each orbital is shifted by -E.tau at
                its own centre
            Bfield (ndarray): Zeeman energy (eV): adds -B.S on site, lowering the spin parallel to
                B (an exchange field; a physical field B_T is -g mu_B B_T: use magnetic_field for
                tesla and the orbital term). Needs a spinor basis (fully relativistic, adhoc
                spin-orbit, spinful models, or spinor_basis()); the spin operator is built if
                missing; a collinear run (nspin = 2) takes B along z only
            HubbardU (ndarray or dict): Hubbard corrections, -U_n / 2 on each orbital (eV), in the
                order of the basis (a shorter list covers the first orbitals and leaves the
                others alone); or a dict of manifolds, {'Al-3p': 0.1, 'P-3p': 2.31}, resolved
                on the internal projection basis of the run

        Returns:
            None

        Each call applies only the fields passed to it (before 16 Nov 2026 a later call
        re-applied every field stored by earlier ones); the arrays 'Efield', 'Bfield' and
        'HubbardU' hold the totals applied so far. Call it before interpolated_hamiltonian, on
        'HRs'.
        """
        arry, attr = self.data_controller.data_dicts()

        efield = np.array(Efield, dtype=float) if any(v != 0.0 for v in Efield) else np.zeros(3)
        bfield = np.array(Bfield, dtype=float) if any(v != 0.0 for v in Bfield) else np.zeros(3)
        if isinstance(HubbardU, dict):
            from .hamiltonian.add_ext_field import hubbard_shifts_from_labels

            hubbard = hubbard_shifts_from_labels(arry, HubbardU) if HubbardU else None
            hubbard = hubbard if hubbard is not None and hubbard.any() else None
        else:
            hubbard = np.array(HubbardU, dtype=float) if any(v != 0.0 for v in HubbardU) else None

        try:
            if hubbard is not None:
                nawf = arry['HRs'].shape[0]
                if hubbard.size > nawf:
                    raise ValueError(
                        'HubbardU has %d values for %d orbitals' % (hubbard.size, nawf)
                    )
                hubbard = np.concatenate([hubbard, np.zeros(nawf - hubbard.size)])
            if efield.any() or bfield.any() or hubbard is not None:
                from .hamiltonian.add_ext_field import add_ext_field

                if bfield.any() and arry['HRs'].shape[-1] == 1 and 'Sj' not in arry:
                    if not attr.get('dftSO', False):
                        raise ValueError(
                            'Bfield needs a spinor basis: this run is spin-degenerate (call '
                            'spinor_basis() first)'
                        )
                    self.spin_operator(adhoc_SO=attr.get('adhoc_SO', False))
                add_ext_field(
                    self.data_controller,
                    efield=efield,
                    bfield=bfield,
                    hubbard_u=np.zeros(arry['HRs'].shape[0]) if hubbard is None else hubbard,
                )
                arry['Efield'] = np.asarray(arry['Efield'], dtype=float) + efield
                arry['Bfield'] = np.asarray(arry['Bfield'], dtype=float) + bfield
                if hubbard is not None:
                    previous = np.asarray(arry['HubbardU'], dtype=float)
                    arry['HubbardU'] = hubbard if not previous.any() else previous + hubbard
                if self.rank == 0 and attr['verbose']:
                    print('External Fields Added')
        except Exception as e:
            self.report_exception('add_external_fields')
            if attr['abort_on_exception']:
                raise e

        self.comm.Barrier()

    def _on_rank0(self, work):
        """Run ``work()`` on rank 0 and broadcast its (small) result; an exception there is raised on every rank."""
        out, err = None, None
        if self.rank == 0:
            try:
                out = work()
            except Exception as e:  # re-raised below on every rank, so that no rank waits forever
                err = e
        err = self.comm.bcast(err, root=0)
        if err is not None:
            raise err
        return self.comm.bcast(out, root=0)

    def _write_json(self, fname, obj):
        if self.rank == 0:
            import json
            import os

            opath = self.data_controller.data_attributes['opath']
            os.makedirs(opath, exist_ok=True)
            with open(os.path.join(opath, fname), 'w') as f:
                json.dump(obj, f, indent=1)

    def bond_function(
        self,
        nocc=None,
        nsemi=None,
        nbonds=2,
        qfac=2.0,
        sp_shells=None,
        gap_threshold=0.1,
        window=1.0,
        fname='bond_function.json',
    ):
        r"""
        Self-interaction (ww|ww) of the occupied bond function of a tetrahedral sp semiconductor (sACBN0).

        The four occupied bond functions of a diamond or zinc-blende cell are built from the PAO orbitals: Bloch
        functions in the projected Löwdin gauge of the occupied sp projector, rebuilt on plane waves and Fourier
        transformed over the k grid to the supercell; (ww|ww) is their Coulomb self-interaction with the
        potential cut at 0.45 of the shortest supercell vector (:mod:`PAOFLOW.acbn0_bond`). Call it after
        pao_hamiltonian, on a QE run with the internal projections (``projections(basispath=...,
        configuration='standard' or 'extended')``) and a full, unshifted n x n x n grid; the bond U of
        :meth:`bond_hubbard` does not change it.

        Arguments:
            nocc (int): occupied PAO bands; default nelec / 2
            nsemi (int): semicore bands below the four occupied sp bands; default nocc - 4
            nbonds (int): bond functions built (1-4; by symmetry they have the same self-interaction)
            qfac (float): plane-wave cutoff of the density, q_max / sqrt(ecutwfc); 2 holds |w|^2 without
                aliasing
            sp_shells (dict): {element: (s label, p label)} of the bond hybrids; default the valence ns, np
                shells (n the period: Si 3S 3P, Ga 4S 4P)
            gap_threshold (float): sp gap (eV) below which the occupied bond projector at a grid k is spanned by
                the four states of largest bond character instead of the occupied sp bands (PBE Ge at Gamma)
            window (float): those states are searched up to this many eV above band nocc-1
            fname (str): json report written in the output directory (None: no file)

        Returns:
            dict: the report, on every rank; 'wwww_bare_eV' is (ww|ww) in eV, also stored in the attribute
            'bond_wwww'
        """
        from .acbn0_bond import BondGrid, bond_function, default_occupations

        arry, attr = self.data_controller.data_dicts()
        info = None
        try:
            if 'HRs' not in arry:
                raise KeyError('bond_function needs HRs: call pao_hamiltonian() first')
            if attr.get('basispath') is None:
                raise ValueError(
                    'bond_function needs the radial tables of the basis: projections(basispath=..., '
                    "configuration='standard' or 'extended')"
                )
            nocc, nsemi = default_occupations(attr, nocc, nsemi)

            def work():
                g = BondGrid(arry, attr, nocc, nsemi, sp_shells)
                PB, fixed, gapmin = g.bond_projector(gap_threshold, window)
                out = bond_function(
                    g, PB, attr['ecutwfc'], attr['ecutrho'], attr['basispath'], nbonds=nbonds, qfac=qfac,
                    Sks=arry.get('Sks'), kpnts=arry.get('kpnts'), log=print if attr['verbose'] else None,
                )  # fmt: skip
                out.update({'min sp gap on grid': gapmin, 'k fixed by bond character': fixed})
                return out

            info = self._on_rank0(work)
            attr['bond_wwww'] = info['wwww_bare_eV']
            if fname:
                self._write_json(fname, info)
            if self.rank == 0:
                print('Bond function: (ww|ww) = %.4f eV' % info['wwww_bare_eV'])
        except Exception as e:
            self.report_exception('bond_function')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Bond function')
        return info

    def bond_hubbard(
        self,
        U,
        nocc=None,
        nsemi=None,
        midgap='auto',
        sp_shells=None,
        gap_threshold=0.1,
        window=1.0,
        fname='bond_u.json',
    ):
        r"""
        Occupied-bond Hubbard correction of a tetrahedral sp semiconductor (sACBN0 bond U), added to 'HRs'.

        The Hubbard manifold is the four occupied bond functions of the cell; the Dudarev term with n_b = 1 is the
        scissor dV(k) = -U P_B(k) / 2 on the occupied sp projector P_B, brought back to H(R) on the DFT grid: the
        occupied sp bands go down by U / 2 and the eigenvectors do not change (:mod:`PAOFLOW.acbn0_bond`). Call it
        after pao_hamiltonian and before interpolated_hamiltonian, on a full, unshifted n x n x n grid of a
        diamond or zinc-blende crystal.

        Arguments:
            U (float): bond U (eV); :meth:`bond_acbn0` finds it self-consistently, U = (ww|ww) / eps_1(0)
            nocc (int): occupied PAO bands; default nelec / 2
            nsemi (int): semicore bands below the four occupied sp bands; default nocc - 4
            midgap (bool or 'auto'): put the energy zero at mid-gap of the corrected grid bands; 'auto' does it
                when pw.x ran with smearing (its Fermi level then sits at the conduction edge); use it with
                dielectric_tensor(intraband=False)
            sp_shells, gap_threshold, window: as in :meth:`bond_function`
            fname (str): json report written in the output directory (None: no file)

        Returns:
            dict: the report, on every rank (also the attribute 'bond_hubbard')
        """
        from .acbn0_bond import BondGrid, add_to_hrs, default_occupations, resolve_midgap

        arry, attr = self.data_controller.data_dicts()
        info = None
        try:
            if 'HRs' not in arry:
                raise KeyError('bond_hubbard needs HRs: call it after pao_hamiltonian()')
            nocc, nsemi = default_occupations(attr, nocc, nsemi)
            mid = resolve_midgap(attr, midgap)

            def work():
                g = BondGrid(arry, attr, nocc, nsemi, sp_shells)
                PB, fixed, gapmin = g.bond_projector(gap_threshold, window)
                arry['bond_dV'], shift, gap = g.scissor(U, PB, mid)
                return {'U': float(U), **g.info(), 'midgap': mid, 'min sp gap on grid (U = 0)': gapmin,
                        'k fixed by bond character': fixed, 'zero shift (eV)': float(shift),
                        'gap on grid (eV)': float(gap)}  # fmt: skip

            info = self._on_rank0(work)
            self.data_controller.broadcast_single_array('bond_dV')
            add_to_hrs(arry['HRs'], arry.pop('bond_dV'))
            attr['bond_hubbard'] = info
            if fname:
                self._write_json(fname, info)
            if self.rank == 0 and attr['verbose']:
                print(
                    'Bond U = %.4f eV added; gap on the grid %.4f eV'
                    % (U, info['gap on grid (eV)'])
                )
        except Exception as e:
            self.report_exception('bond_hubbard')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Bond Hubbard U')
        return info

    def bond_acbn0(
        self,
        U_start=None,
        eps_start=None,
        wwww=None,
        nocc=None,
        nsemi=None,
        nfft=24,
        emax=16.0,
        ne=None,
        delta=0.1,
        floor=None,
        midgap='auto',
        tol=0.01,
        maxiter=10,
        reference=True,
        ibrav=None,
        nk=801,
        nbonds=2,
        qfac=2.0,
        sp_shells=None,
        gap_threshold=0.1,
        window=1.0,
    ):
        r"""
        Self-consistent bond U of a tetrahedral sp semiconductor, U = (ww|ww) / eps_1(0) (sACBN0).

        (ww|ww) is the self-interaction of the occupied bond function (:meth:`bond_function`) and eps_1(0) the
        electronic dielectric constant of the corrected bands (independent particles, position dipoles, the mean
        of the diagonal components), which depends on U through the gap. Each run adds the bond U of
        :meth:`bond_hubbard` to the DFT 'HRs' and follows the optics pipeline: (bands along the path of ibrav,)
        interpolated_hamiltonian(nfft), pao_eigh, gradient_and_momenta(position_dipoles=True),
        adaptive_smearing, dielectric_tensor(d_tensor='diag'). The first run is the DFT reference (U = 0); the
        second starts from U_start, from (ww|ww) / eps_start, or from (ww|ww) / eps_1(0) of the reference; then
        U_out = (ww|ww) / eps_1(0)[U_in] is iterated with a guarded secant until |U_out - U_in| < tol. Every
        run writes to <output directory>/bond_<tag>_<U>; loop.json and bond_function.json go to the output
        directory. Only PAOFLOW runs: the DFT ground state is not recomputed. Call it after pao_hamiltonian, on a
        full, unshifted n x n x n grid with the internal projections (as for :meth:`bond_function`).

        Arguments:
            U_start (float): U of the first corrected run (eV)
            eps_start (float): or eps_1(0) that gives it, U_start = (ww|ww) / eps_start (e.g. experiment)
            wwww (float): (ww|ww) in eV, if known; default computed by :meth:`bond_function`
            nocc, nsemi (int): as in :meth:`bond_function`
            nfft (int): interpolation grid of the optics (nfft^3)
            emax, ne, delta: energy range (eV), points (default emax * 80 + 1) and broadening of
                dielectric_tensor
            floor (float): minimum adaptive width (eV); default PAOFLOW's (the energy step). eps_1(0) does not
                depend on it
            midgap (bool or 'auto'): as in :meth:`bond_hubbard`; with it the Drude term is left out
            tol (float): convergence threshold on U (eV)
            maxiter (int): corrected runs after the first
            reference (bool): run the DFT reference (U = 0) first; needed when neither U_start nor eps_start is
                given
            ibrav (int): also write the bands along the standard path of this Bravais lattice (and the path
                gap in loop.json); nk points on the path
            nbonds, qfac, sp_shells, gap_threshold, window: as in :meth:`bond_function`

        Returns:
            dict: the loop report, on every rank: 'U_sc' (eV), 'converged', 'wwww_eV' and the levels of every
            run in 'runs'. On return the arrays are those of the last run (U = U_sc) after its
            dielectric_tensor: interpolated Hamiltonian, eigenvalues, momenta and adaptive widths, as for any
            property computed next on that grid.
        """
        import os

        from .acbn0_bond import (
            BondGrid,
            add_to_hrs,
            bond_function,
            default_occupations,
            path_gap,
            propose,
            read_dielectric,
            resolve_midgap,
        )

        arry, attr = self.data_controller.data_dicts()
        res = None
        try:
            if 'HRs' not in arry:
                raise KeyError('bond_acbn0 needs HRs: call pao_hamiltonian() first')
            if wwww is None and attr.get('basispath') is None:
                raise ValueError(
                    'bond_acbn0 needs the radial tables of the basis for (ww|ww): projections(basispath=..., '
                    "configuration='standard' or 'extended'), or pass wwww"
                )
            if not reference and U_start is None and eps_start is None:
                raise ValueError(
                    'bond_acbn0: give U_start or eps_start, or run the reference (U = 0)'
                )
            nocc, nsemi = default_occupations(attr, nocc, nsemi)
            mid = resolve_midgap(attr, midgap)
            ne = int(emax * 80) + 1 if ne is None else int(ne)
            base = attr['opath']
            HRs0 = arry['HRs']  # never changed in place: each run corrects a copy
            # the state every run starts from (the pipeline caches arrays, e.g. 'velkp_bare', and resets nk1..3)
            arrays0 = {k: v for k, v in arry.items() if k != 'HRs'}
            attr0 = dict(attr)
            grid = {}

            def setup():
                g = BondGrid(arry, attr, nocc, nsemi, sp_shells)
                PB, fixed, gapmin = g.bond_projector(gap_threshold, window)
                grid.update(g=g, PB=PB)
                out = {
                    **g.info(),
                    'min sp gap on grid (U = 0)': gapmin,
                    'k fixed by bond character': fixed,
                }
                if wwww is None:
                    bf = bond_function(
                        g, PB, attr['ecutwfc'], attr['ecutrho'], attr['basispath'], nbonds=nbonds, qfac=qfac,
                        log=print if attr['verbose'] else None,
                    )  # fmt: skip
                    bf.update({'min sp gap on grid': gapmin, 'k fixed by bond character': fixed})
                    os.makedirs(base, exist_ok=True)
                    import json

                    with open(os.path.join(base, 'bond_function.json'), 'w') as f:
                        json.dump(bf, f, indent=1)
                    out.update({'wwww_eV': bf['wwww_bare_eV'], 'spread_A2': bf['spread_A2']})
                else:
                    out['wwww_eV'] = float(wwww)
                return out

            res = self._on_rank0(setup)
            W = res['wwww_eV']
            res.update({'midgap': mid, 'nfft': int(nfft), 'floor': floor, 'tol': tol, 'runs': []})
            if self.rank == 0:
                print('Bond ACBN0: (ww|ww) = %.4f eV' % W)

            def run(U, tag):
                def correction():
                    dV, shift, gap = grid['g'].scissor(U, grid['PB'], mid)
                    arry['bond_dV'] = dV
                    return {'zero shift (eV)': float(shift), 'gap on grid (eV)': float(gap)}

                for key in [k for k in arry if k not in arrays0]:
                    del arry[key]
                arry.update(arrays0)
                attr.clear()
                attr.update(attr0)
                lv = self._on_rank0(correction)
                arry['HRs'] = HRs0.copy()
                self.data_controller.broadcast_single_array('bond_dV')
                add_to_hrs(arry['HRs'], arry.pop('bond_dV'))
                attr['opath'] = os.path.join(base, 'bond_%s_%.4f' % (tag, U))
                if self.rank == 0:
                    os.makedirs(attr['opath'], exist_ok=True)
                self.comm.Barrier()
                if ibrav is not None:
                    self.bands(ibrav=ibrav, nk=nk, fname='bands')
                self.interpolated_hamiltonian(nfft1=nfft, nfft2=nfft, nfft3=nfft)
                self.pao_eigh()
                self.gradient_and_momenta(position_dipoles=True)
                self.adaptive_smearing()
                if floor is not None:  # read by dielectric_tensor
                    attr['adaptive_smearing_floor'] = float(floor)
                self.dielectric_tensor(
                    emax=emax, ne=ne, d_tensor='diag', delta=delta, intraband=not mid
                )

                def levels():
                    row = {'tag': tag, 'U_in': float(U), **lv, **read_dielectric(attr['opath'])}
                    if ibrav is not None:
                        row.update(path_gap(attr['opath'], nocc))
                    row['U_out'] = W / row['eps1(0)']
                    return row

                row = self._on_rank0(levels)
                res['runs'].append(row)
                attr['opath'] = base
                self._write_json('loop.json', res)
                if self.rank == 0:
                    print('Bond ACBN0 %s: U_in %.4f  eps1(0) %.4f  U_out %.4f eV'
                          % (tag, U, row['eps1(0)'], row['U_out']))  # fmt: skip
                return row

            pts = []
            if reference:
                r = run(0.0, 'dft')
                if U_start is None and eps_start is None:
                    pts.append((r['U_in'], r['U_out']))
            U = (
                U_start
                if U_start is not None
                else W / eps_start
                if eps_start is not None
                else pts[-1][1]
            )
            r = run(U, 'start')
            pts.append((r['U_in'], r['U_out']))
            for it in range(maxiter):
                if abs(r['U_out'] - r['U_in']) < tol:
                    break
                r = run(propose(pts), 'sc%d' % it)
                pts.append((r['U_in'], r['U_out']))
            res['converged'] = bool(abs(r['U_out'] - r['U_in']) < tol)
            res['U_sc'] = r['U_in']
            attr['opath'] = base
            attr['bond_wwww'] = W
            attr['bond_acbn0'] = {'U_sc': res['U_sc'], 'converged': res['converged'], 'wwww_eV': W}
            self._write_json('loop.json', res)
            if self.rank == 0:
                print('Bond ACBN0: U = %.4f eV (%s)' % (res['U_sc'], 'converged' if res['converged'] else
                                                         'not converged'))  # fmt: skip
        except Exception as e:
            self.report_exception('bond_acbn0')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Bond ACBN0')
        return res

    def spinor_basis(self):
        """
        Rewrite the Hamiltonian in block-ordered spinors (all orbitals spin up, then spin down)

        A spin-degenerate run (nspin = 1 without spin-orbit coupling) becomes diag(H, H), a
        collinear one (nspin = 2) diag(H_up, H_dn), with nspin = 1. Every band then holds one
        electron, and magnetic fields (magnetic_field, add_external_fields(Bfield=...)) can point
        in any direction. Sj is set to sigma/2 x 1; Dnm, Hks and Lj are doubled. Call it on
        'HRs', before interpolated_hamiltonian.

        Arguments:
            None

        Returns:
            None
        """
        from .hamiltonian.magnetic_field import spinor_basis

        arry, attr = self.data_controller.data_dicts()
        try:
            if isinstance(arry.get('shells'), dict) and not attr.get('dftSO', False):
                # orbital labels of the scalar basis (orb_atom), for orbital_operator afterwards
                self.data_controller.build_arrays_adhoc_soc()
            spinor_basis(self.data_controller)
        except Exception as e:
            self.report_exception('spinor_basis')
            if self.data_controller.data_attributes['abort_on_exception']:
                raise e
        self.report_module_time('Spinor basis')

    @sparse_override
    def magnetic_field(
        self,
        field,
        spin=True,
        orbital=True,
        g_s=None,
        orbital_angular_momentum=None,
    ):
        """
        Add a uniform magnetic field (tesla) on site: mu_B (L + g_s S) . B

        The spin and the atomic orbital Zeeman terms, with the physical sign (the magnetic moment
        -mu_B (L + g_s S) lines up with B). L is the orbital angular momentum of every PAO shell
        (orbital_operator: fully relativistic and adhoc spin-orbit runs, and scalar runs); the
        coupling of the itinerant motion to the vector potential is peierls_field, the orbital
        moment of the Bloch states orbital_moment. A spin-degenerate run is first rewritten in
        spinors (spinor_basis); a collinear run (nspin = 2) takes B along z only. Call it on
        'HRs', before interpolated_hamiltonian; each call adds its field, and the array
        'magnetic_field' holds the total (T). Sparse run: supported at the base cell (before
        doubling_Hamiltonian) for spinor and collinear bases; a spin-degenerate basis raises,
        since spinor_basis is dense-only.

        Arguments:
            field (array_like): Cartesian field (T), shape (3,)
            spin (bool): include g_s mu_B S . B
            orbital (bool): include mu_B L . B
            g_s (float): spin g-factor (default: the free-electron 2.00231930436)
            orbital_angular_momentum (ndarray): (3, n, n) L matrices (units of hbar) of the current
                basis (n = nawf) or of one spin block (n = nawf / 2), for bases whose orbitals
                PAOFLOW cannot label (models)

        Returns:
            ndarray: the on-site term added (eV), shape (nawf, nawf, nspin)
        """
        from .hamiltonian.magnetic_field import ELECTRON_SPIN_G_FACTOR, onsite_magnetic_field

        arry, attr = self.data_controller.data_dicts()
        field = np.asarray(field, dtype=float).reshape(3)
        g_s = ELECTRON_SPIN_G_FACTOR if g_s is None else float(g_s)
        term = None
        try:
            nspin = arry['HRs'].shape[-1]
            if orbital and orbital_angular_momentum is not None:
                lmat = np.asarray(orbital_angular_momentum, dtype=complex)
                nawf = arry['HRs'].shape[0]
                if lmat.shape == (3, nawf // 2, nawf // 2) and attr.get('dftSO', False):
                    lmat = np.stack([np.kron(np.eye(2), lmat[a]) for a in range(3)])
                arry['Lj'] = lmat
            elif orbital and 'Lj' not in arry:
                self._orbital_operator_for_fields()
            if nspin == 1 and not attr.get('dftSO', False):
                self.spinor_basis()
            elif nspin == 1 and 'Sj' not in arry:
                self.spin_operator(adhoc_SO=attr.get('adhoc_SO', False))
            term = onsite_magnetic_field(
                self.data_controller, field, g_s=g_s, spin=spin, orbital=orbital
            )
            arry['magnetic_field'] = (
                np.asarray(arry.get('magnetic_field', np.zeros(3)), dtype=float) + field
            )
        except Exception as e:
            self.report_exception('magnetic_field')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Magnetic field')
        return term

    def peierls_field(self, field=None, flux_quanta=None, plane=(0, 1)):
        """
        Couple a uniform magnetic field to the hoppings: Peierls phases (orbital motion, vector potential)

        Every hopping <i,0|H|j,R> takes the phase (e/hbar) int A.dl along the straight line between
        the orbital centres, in the Landau gauge of the plane (a_p, a_q); the field points along the
        third lattice vector a_r. A periodic cell along a_p must hold an integer number of flux
        quanta (a magnetic supercell, doubling_Hamiltonian); a ribbon or a flake (open along a_p,
        cutting_Hamiltonian) takes any field. Together with magnetic_field (spin and atomic orbital
        Zeeman terms on site) it is the full coupling of the PAO Hamiltonian to B. Call it on 'HRs',
        before interpolated_hamiltonian; each call adds its flux.

        Arguments:
            field (float): field along a_r (T), or
            flux_quanta (float): flux through the cell a_p x a_q in units of h/e
            plane (tuple of int): the lattice directions (p, q) of the cyclotron orbits

        Returns:
            float: the flux quanta per cell applied
        """
        from .hamiltonian.peierls import flux_quanta_per_cell, peierls_phases

        arry, attr = self.data_controller.data_dicts()
        flux = None
        try:
            if (field is None) == (flux_quanta is None):
                raise ValueError('give either field (T) or flux_quanta')
            if flux_quanta is None:
                flux = flux_quanta_per_cell(field, arry['a_vectors'], attr['alat'], tuple(plane))
            else:
                flux = float(flux_quanta)
            peierls_phases(self.data_controller, flux, tuple(plane))
            if 'Hks' in arry and np.shape(arry['Hks']) == np.shape(arry['HRs']):
                arry['Hks'] = np.fft.fftn(arry['HRs'], axes=(2, 3, 4))
            attr['peierls_flux_quanta'] = attr.get('peierls_flux_quanta', 0.0) + flux
        except Exception as e:
            self.report_exception('peierls_field')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Peierls phases')
        return flux

    @sparse_override
    def orbital_moment(self, degeneracy_tol: float = 1.0e-6) -> None:
        """
        Orbital magnetic moment m_n(k) of every Bloch state on the interpolated grid (mu_B)

        m_n = -i (e / 2 hbar) <grad u_n| x (H - e_n) |grad u_n>, from the velocity matrices of
        gradient_and_momenta (with the Dnm term), for an electron: a state circulating
        counter-clockwise about z has m_z < 0, and its energy in a field is e_n - m_n . B to first
        order (the itinerant part of the band g-factor; the atomic part is magnetic_field's L).
        States closer than degeneracy_tol are left out of each other's sums: inside a degenerate
        group the per-band values depend on the basis, their sum does not. With
        pao_hamiltonian(filtered_states='window') the intermediate states of the moment stop at
        the window top (the Berry curvature keeps every state). Call it after pao_eigh
        and gradient_and_momenta. Sparse run: supported while nawf <= dense_n_max (the sums run
        over every state); the arrays cover the bands of 'E_k'.

        Arguments:
            degeneracy_tol (float): degeneracy threshold (eV)

        Returns:
            None: arrays 'orbital_moment' and 'berry_curvature_vector', shape (nk, nbnd, 3, nspin)
            on the local k-points (mu_B, bohr^2)
        """
        from .response.kubo_operators import states_in_window, window_top
        from .response.orbital_moment import moment_and_curvature

        arry, attr = self.data_controller.data_dicts()
        try:
            energies, momenta = arry['E_k'], arry['pksp']
            nk, nb, nspin = energies.shape
            top = window_top(self.data_controller)
            moment = np.zeros((nk, nb, 3, nspin))
            curvature = np.zeros((nk, nb, 3, nspin))
            for ispin in range(nspin):
                for ik in range(nk):
                    moment[ik, :, :, ispin], curvature[ik, :, :, ispin] = moment_and_curvature(
                        energies[ik, :, ispin],
                        momenta[ik, :, :nb, :nb, ispin],
                        degeneracy_tol,
                        states_in_window(energies[ik, :, ispin], top),
                    )
            arry['orbital_moment'], arry['berry_curvature_vector'] = moment, curvature
        except Exception as e:
            self.report_exception('orbital_moment')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Orbital moment')

    @sparse_base_cell(modifies=False)
    def orbit_spin_splitting(
        self,
        outline_file: str,
        band: int,
        fermi_energy: float = 0.0,
        g_s: float | None = None,
        max_points: int | None = 400,
        newton_steps: int = 2,
        degeneracy_tol: float = 1.0e-4,
        fname: str | None = None,
    ) -> list[dict]:
        r"""Spin splitting (g*, R_s) of quantum-oscillation orbits from the zero-field Hamiltonian.

        For every orbit of a pyskeaf orbit-outline file the Kramers pair of ``band`` is followed
        around the orbit: the Zeeman matrix of the pair (spin, atomic orbital moment and the
        itinerant orbital moment of the Bloch states) and the parallel transport of the pair give
        the phase that separates the two spin-split Landau-level sequences, hence
        :math:`g^*m^*/m_e`, :math:`g^*` and the spin reduction factor :math:`R_s` of the first
        harmonic, without a field in the Hamiltonian. Every level of the Zeeman matrix is reported
        (``spin``, ``spin_atomic``, ``total``), as the adiabatic phase (local splitting accumulated
        along the orbit, what the areas of field-split Fermi surfaces give) and with the
        non-Abelian Berry transport (``*_prop``).

        Parameters
        ----------
        outline_file : str
            A pyskeaf orbit-outline file in 1/Angstrom (``qo_EF_<E>_orbitoutlines_invAng_<n>.out``,
            written by :meth:`pyskeaf` with ``verbose=True``); each block carries its field
            direction.
        band : int
            Band of the orbits, 1-based as in the ``BAND:`` line of the BXSF file (either member of
            the Kramers pair).
        fermi_energy : float, optional
            Energy of the orbits (eV, relative to the Fermi level of ``HRs``).
        g_s : float, optional
            Spin g-factor (default the free-electron value).
        max_points : int or None, optional
            Resample every contour to this many points equally spaced in arc length (``None``
            keeps the pyskeaf points).
        newton_steps : int, optional
            In-plane Newton steps that put the points on the energy contour of the PAO bands.
        degeneracy_tol : float, optional
            Bands closer than this (eV) to the pair are left out of the itinerant moment.
        fname : str, optional
            Table written in the output directory (default ``orbit_spin_splitting_<band>.dat``).

        Returns
        -------
        list of dict
            One record per orbit (on every rank): field angles, frequency (kT), ``m_star``, and per
            level ``gm_*``, ``g_*``, ``Rs_*``, ``gm_*_prop``, ``g_*_prop``, ``absRs_*_prop``; the
            Berry phase of the pair (``berry_phase_mean``, ``berry_rotation``) and the checks
            ``max_pair_splitting_meV``, ``max_energy_error_meV``.

        Raises
        ------
        KeyError
            Without ``HRs`` (call after :meth:`pao_hamiltonian` and before
            :meth:`interpolated_hamiltonian`, or with ``free_HRs=False``).
        ValueError
            After :meth:`magnetic_field` (the pair must be degenerate).
        NotImplementedError
            For a collinear run (``nspin = 2``): call :meth:`spinor_basis` first.

        Notes
        -----
        The theory and the conventions are in :mod:`PAOFLOW.topology.orbit_spin_splitting`. The
        itinerant moment uses the velocity of the atomic gauge on the orbital centres (no
        intra-atomic dipoles), so it is the inter-site circulation and the intra-atomic part is
        the :math:`\mathbf L` of :meth:`magnetic_field`. A scalar (spin-degenerate) band has
        :math:`g^* = g_s` by construction. The orbits are distributed over the MPI ranks. Sparse:
        supported at the base cell (reads ``HRs`` only).
        """
        import os

        from .hamiltonian.bloch_derivatives import (
            bloch_terms_from_HRs,
            orbital_positions_from_data,
        )
        from .hamiltonian.magnetic_field import ELECTRON_SPIN_G_FACTOR, zeeman_matrix
        from .topology.orbit_spin_splitting import (
            BOHR_IN_ANGSTROM,
            LEVELS,
            contour_points,
            field_direction,
            orbit_spin_splitting,
            read_orbit_outlines,
            resample_closed_contour,
            splitting_summary,
        )

        arry, attr = self.data_controller.data_dicts()
        records: list[dict] = []
        try:
            if 'HRs' not in arry:
                raise KeyError(
                    "orbit_spin_splitting needs 'HRs': call it after pao_hamiltonian() and before "
                    'interpolated_hamiltonian() (or with free_HRs=False)'
                )
            if np.any(np.asarray(arry.get('magnetic_field', np.zeros(3)), dtype=float) != 0.0):
                raise ValueError('orbit_spin_splitting needs the zero-field Hamiltonian')
            if arry['HRs'].shape[-1] != 1:
                raise NotImplementedError(
                    'orbit_spin_splitting of a collinear run: call spinor_basis() first'
                )
            spinor = bool(attr.get('dftSO', False))
            g_value = ELECTRON_SPIN_G_FACTOR if g_s is None else float(g_s)
            if spinor:
                if 'Lj' not in arry:
                    try:
                        self._orbital_operator_for_fields()
                    except ValueError:
                        if self.rank == 0:
                            print('orbit_spin_splitting: no orbital operator, atomic L left out')
                if 'Sj' not in arry:
                    self.spin_operator(adhoc_SO=attr.get('adhoc_SO', False))
            positions = orbital_positions_from_data(self.data_controller)
            if positions is None:
                if self.rank == 0:
                    print('orbit_spin_splitting: no orbital centres, all orbitals at the origin')
                positions = np.zeros((attr['nawf'], 3))
            a_vectors = np.asarray(arry['a_vectors'], dtype=float)
            lattice_bohr = float(attr['alat']) * a_vectors
            positions_bohr = positions @ lattice_bohr
            terms = bloch_terms_from_HRs(arry['HRs'], a_vectors, attr['alat'], positions, 0)
            outlines = read_orbit_outlines(outline_file)

            local = []
            for index in range(self.rank, len(outlines), self.size):
                outline = outlines[index]
                n_hat = field_direction(outline.azimuthal_deg, outline.polar_deg)
                points = contour_points(outline) * BOHR_IN_ANGSTROM
                if max_points:
                    points = resample_closed_contour(points, int(max_points))
                zeeman_spin = zeeman_atomic = None
                if spinor:
                    zeeman_spin = zeeman_matrix(arry, n_hat, g_value, True, False)[:, :, 0]
                    if 'Lj' in arry:
                        zeeman_atomic = zeeman_matrix(arry, n_hat, g_value, False, True)[:, :, 0]
                splitting = orbit_spin_splitting(
                    terms, zeeman_spin, zeeman_atomic, positions_bohr, lattice_bohr, points,
                    n_hat, int(band) - 1, spinor=spinor, fermi_energy=fermi_energy,
                    g_s=g_value, newton_steps=newton_steps, degeneracy_tol=degeneracy_tol,
                )  # fmt: skip
                record = dict(
                    azimuthal=outline.azimuthal_deg,
                    polar=outline.polar_deg,
                    frequency_kT=outline.frequency_kT,
                    outline_frequency_kT=outline.outline_frequency_kT,
                    slice=outline.slice_index,
                )
                record.update(splitting_summary(splitting))
                local.append((index, record))
            gathered = self.comm.gather(local, root=0)
            if self.rank == 0:
                records = [r for _, r in sorted(item for part in gathered for item in part)]
                columns = ['azimuthal', 'polar', 'frequency_kT', 'm_star'] + [
                    f'{kind}_{level}{suffix}'
                    for level in LEVELS
                    for kind, suffix in (('g', ''), ('Rs', ''), ('g', '_prop'), ('absRs', '_prop'))
                ] + ['berry_phase_mean', 'berry_rotation', 'max_pair_splitting_meV',
                     'max_energy_error_meV', 'npoints']  # fmt: skip
                name = fname or f'orbit_spin_splitting_{int(band)}.dat'
                with open(os.path.join(attr['opath'], name), 'w') as table:
                    table.write('# ' + ' '.join(columns) + '\n')
                    for record in records:
                        table.write(' '.join(f'{float(record[c]):.6g}' for c in columns) + '\n')
            records = self.comm.bcast(records, root=0)
        except Exception as e:
            self.report_exception('orbit_spin_splitting')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Orbit spin splitting')
        return records

    @sparse_override
    def orbital_magnetization(
        self,
        emin=-1.0,
        emax=1.0,
        ne=201,
        temperature=0.0,
        degeneracy_tol=1.0e-6,
        fname='orbital_magnetization',
        method='itinerant',
        sphere_radius=None,
        orbital_angular_momentum=None,
        inter_site=False,
    ):
        """
        Orbital magnetization per cell against the chemical potential (mu_B)

        Itinerant part (Berry-phase formula of the modern theory with the velocity of
        gradient_and_momenta): M(mu) = (g / N_k) sum_nk [f_nk m_nk + (e / hbar) w_nk Omega_nk],
        w = kT ln(1 + exp((mu - e)/kT)) (= (mu - e) theta(mu - e) at T = 0), g = 2 for
        spin-degenerate bands, 1 otherwise. In the gap of a Chern insulator dM/dmu = (e/h) C times
        the cell area (Streda). With point orbitals (models) it is the whole orbital magnetization.

        In a basis of atomic orbitals the circulation inside each atom is the atom-centred moment
        -mu_B <L> of the on-site blocks ('aca', the atom-centred approximation of all-electron
        codes); 'modern' adds it to the itinerant part. The itinerant part must then come from
        the velocity of the orbital centres, gradient_and_momenta(position_dipoles=False): the
        intra-atomic dipoles would count part of the atomic circulation a second time. By default
        L is that of the atomic orbitals and the terms that couple the angular momentum about one
        atom to the orbitals of another are left out; inter_site=True takes the angular momentum of
        the Löwdin orbitals about their centres from two-centre tables
        (hamiltonian/orbital_angular_momentum.py), and the atom-centred part splits into the
        dressed on-site part (same-atom blocks, the 'aca' column) and the inter-site part
        (docs/internals/magnetic-fields.md).

        Call it after pao_eigh and gradient_and_momenta (it calls orbital_moment if needed).
        Writes <fname>.dat: mu, M (the method's total), the atom-centred part, the moment term
        sum f m and the Berry term sum w Omega (three components each; zero when not computed),
        and with inter_site the inter-site part; with an atom-centred part also
        <fname>_aca_shells.dat (per atom and shell). The parts are kept in
        arrays['orbital_magnetization_parts']. Sparse run: 'itinerant' only, while
        nawf <= dense_n_max; the moments are computed in the same mesh pass. With
        pao_hamiltonian(filtered_states='window') the moment term sums its intermediate states
        below the window top (orbital_moment); the Berry term keeps every state.

        Arguments:
            emin, emax, ne: the chemical potentials (eV, relative to the Fermi level of 'E_k')
            temperature (float): electronic temperature (K); 0 gives step occupations
            degeneracy_tol (float): see orbital_moment
            method (str): 'itinerant' (default), 'aca' or 'modern' (= aca + itinerant)
            sphere_radius (float or dict): restrict the atom-centred moment to spheres of this
                radius (bohr; a dict maps species to radii), with the radial densities of the
                projection basis: the muffin-tin ACA. None (default) keeps the whole orbital.
            orbital_angular_momentum (array (3, nawf, nawf)): L in the orbital basis, for models
                (DFT runs build it with orbital_operator)
            inter_site (bool): the angular momentum of the Löwdin orbitals with the inter-site
                terms (DFT runs with norm-conserving pseudopotentials; not with sphere_radius)

        Returns:
            tuple: chemical potentials (ne,) and M (ne, 3) in mu_B per cell
        """
        from mpi4py import MPI

        from .response.orbital_moment import (
            atomic_moments,
            magnetization_terms,
            occupations_and_grand_weights,
            sphere_weights,
        )

        arry, attr = self.data_controller.data_dicts()
        chemical = np.linspace(emin, emax, ne)
        total = np.zeros((ne, 3))
        try:
            if method not in ('itinerant', 'aca', 'modern'):
                raise ValueError(f"method must be 'itinerant', 'aca' or 'modern', not {method!r}")
            itinerant, atomic = method != 'aca', method != 'itinerant'
            if itinerant and atomic and attr.get('velocity_dipoles', False):
                raise ValueError(
                    "method='modern' needs the velocity of the orbital centres: the position dipoles "
                    'would count the circulation inside the atoms twice. Call '
                    'gradient_and_momenta(position_dipoles=False) before it.'
                )
            if sphere_radius is not None and not atomic:
                raise ValueError("sphere_radius applies to the atom-centred part ('aca', 'modern')")
            if inter_site and not atomic:
                raise ValueError("inter_site applies to the atom-centred part ('aca', 'modern')")
            if inter_site and (sphere_radius is not None or orbital_angular_momentum is not None):
                raise ValueError(
                    'inter_site builds L from the projection basis: no sphere_radius or '
                    'orbital_angular_momentum with it'
                )
            if itinerant and 'orbital_moment' not in arry:
                self.orbital_moment(degeneracy_tol)
            energies = arry['E_k']
            nk, nb, nspin = energies.shape
            spin_factor = 2.0 if (nspin == 1 and not attr.get('dftSO', False)) else 1.0
            kT = 8.617333262e-5 * float(temperature)

            # blocks of the atom-centred moment: every (atom, shell), then every atom
            labels, blocks, weights, shells, band_local = [], [], np.ones(0), None, None
            if atomic:
                if 'v_k' not in arry:
                    raise RuntimeError('the atom-centred moment needs the eigenvectors of pao_eigh')
                if orbital_angular_momentum is not None:
                    lmat = np.asarray(orbital_angular_momentum, dtype=complex)
                elif inter_site:
                    if not arry.get('atomic_basis'):
                        raise ValueError('inter_site needs the projection basis of a DFT run')
                    lmat, band_local = self._lowdin_angular_momentum(nb)
                else:
                    self._orbital_operator_for_fields()
                    lmat = np.asarray(arry['Lj'])
                try:
                    from .hamiltonian.stoner import shell_groups

                    shells = shell_groups(arry, attr)
                except (KeyError, ValueError):
                    shells = None  # a model: one block, the whole basis
                if shells is None:
                    if sphere_radius is not None or inter_site:
                        raise ValueError(
                            'sphere_radius and inter_site need the radial functions of a '
                            'projection basis'
                        )
                    labels, blocks, weights = ['all'], [np.arange(lmat.shape[-1])], np.ones(1)
                else:
                    atoms = list(dict.fromkeys(s['atom'] for s in shells))
                    species = {s['atom']: s['species'] for s in shells}
                    labels = [
                        f'{s["species"]}{atoms.index(s["atom"]) + 1}:{s["label"]}' for s in shells
                    ]
                    blocks = [np.asarray(s['orbitals']) for s in shells]
                    if sphere_radius is None:
                        weights = np.ones(len(shells))
                    else:
                        weights = np.array([
                            sphere_weights([s], sphere_radius[s['species']] if isinstance(sphere_radius, dict)
                                           else float(sphere_radius))[0]
                            for s in shells
                        ])  # fmt: skip
                    # the whole on-site block of each atom keeps L between shells of equal l
                    shell_blocks = list(blocks)
                    for a, atom in enumerate(atoms):
                        labels.append(f'{species[atom]}{a + 1}')
                        blocks.append(np.concatenate([b for s, b in zip(shells, shell_blocks, strict=True)
                                                      if s['atom'] == atom]))  # fmt: skip
                    weights = np.append(weights, np.ones(len(atoms)))

            nblocks = len(blocks)
            # moment term, Berry term, Löwdin L with the inter-site terms, blocks
            local = np.zeros((3 + nblocks, ne, 3))
            for ispin in range(nspin):
                for ik in range(nk):
                    e = energies[ik, :, ispin]
                    if itinerant:
                        m_term, b_term = magnetization_terms(
                            e,
                            arry['orbital_moment'][ik, :, :, ispin],
                            arry['berry_curvature_vector'][ik, :, :, ispin],
                            chemical,
                            kT,
                        )
                        local[0] += m_term
                        local[1] += b_term
                    if atomic:
                        occupation, _ = occupations_and_grand_weights(e, chemical, kT)
                        moments = atomic_moments(arry['v_k'][ik, :, :nb, ispin], lmat, blocks)
                        local[3:] += np.einsum('mn,bnc->bmc', occupation, moments)
                        if band_local is not None:
                            local[2] -= occupation @ band_local[ik, :, :, ispin]
            parts = np.zeros_like(local)
            self.comm.Allreduce(local, parts, op=MPI.SUM)
            parts *= spin_factor / self.comm.allreduce(nk, op=MPI.SUM)
            moment_term, berry_term = parts[0], parts[1]
            block_parts = parts[3:] * weights[:, None, None]
            if not atomic:
                aca = np.zeros((ne, 3))
            elif shells is None:
                aca = block_parts[0]
            elif sphere_radius is None:
                aca = block_parts[len(shells) :].sum(axis=0)  # the atoms' whole on-site blocks
            else:
                aca = block_parts[: len(shells)].sum(axis=0)  # shell by shell, each in its sphere
            # with inter_site: the whole local moment minus its same-atom (dressed on-site) part
            inter = parts[2] - aca if band_local is not None else np.zeros((ne, 3))
            total = aca + inter + moment_term + berry_term
            arry['orbital_magnetization_parts'] = {
                'mu': chemical, 'total': total, 'aca': aca, 'inter_site': inter,
                'moment_term': moment_term, 'berry_term': berry_term,
                'blocks': dict(zip(labels, block_parts, strict=True)), 'method': method,
                'sphere_radius': sphere_radius, 'inter_site_terms': bool(inter_site),
            }  # fmt: skip
            if self.rank == 0:
                import os

                columns = [chemical, total, aca, moment_term, berry_term]
                header = (
                    'mu (eV)   M_x M_y M_z   ACA_x ACA_y ACA_z   sum f m (x y z)   '
                    'sum w Omega (x y z)'
                )
                note = ''
                if inter_site:
                    columns.append(inter)
                    header += '   inter-site (x y z)'
                    note = '; L of the Löwdin orbitals, ACA = their same-atom blocks'
                np.savetxt(
                    os.path.join(attr['opath'], fname + '.dat'),
                    np.column_stack(columns),
                    header=f'method {method}; mu_B per cell{note}\n{header}',
                )
                if atomic:
                    np.savetxt(
                        os.path.join(attr['opath'], fname + '_aca_shells.dat'),
                        np.column_stack([chemical] + [block_parts[b] for b in range(nblocks)]),
                        header=(
                            f'atom-centred moment -mu_B <L> per block (x y z each), sphere radius '
                            f'{sphere_radius}{note}\nmu (eV)   ' + '   '.join(labels)
                        ),
                    )
        except Exception as e:
            self.report_exception('orbital_magnetization')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Orbital magnetization')
        return chemical, total

    def stoner_parameters(self, density='auto', verbose=True):
        """
        Stoner integrals of the PAO shells from the LSDA spin kernel (eV per mu_B)

        I_gg' = -2 int r^2 dr R_g^2 R_g'^2 f_s(n) / 4 pi, with the radial functions of the projection
        basis, a valence plus core density and the LSDA spin kernel f_s (Slater exchange + PW92
        correlation); the exchange splitting of shell g is sum_g' I_gg' m_g' (Janak's convention:
        Stoner criterion I N(E_F) > 1, N per spin). Needs the projection basis (DFT runs); for
        models pass shells and stoner to self_consistent_spin. The on-site model leaves out the
        bond (off-diagonal) part of the magnetization density and its self-consistent shape: for
        Pd, Pt and Fe its effective I is about 2/3 of the full LSDA one (spin_susceptibility with
        'alda', docs/internals/spin-response.md).

        Arguments:
            density (str): 'crystal' (QE's charge density, spherically averaged about the atom; the
                free-atom tail makes the integrals of diffuse shells diverge), 'atomic' (the
                pseudopotential's atomic density) or 'auto' (crystal when the save holds
                charge-density.dat)
            verbose (bool): print the table

        Returns:
            tuple: the shells (list of dict) and the matrix (ngroups, ngroups)
        """
        from .hamiltonian.stoner import (
            crystal_densities,
            shell_groups,
            species_densities,
            stoner_matrix,
        )

        arry, attr = self.data_controller.data_dicts()
        groups, matrix = None, None
        try:
            groups = shell_groups(arry, attr)
            if density == 'auto':
                import os

                found = os.path.isfile(os.path.join(attr.get('fpath', ''), 'charge-density.dat'))
                density = 'crystal' if found else 'atomic'
            if density not in ('crystal', 'atomic'):
                raise ValueError(f"density must be 'crystal', 'atomic' or 'auto', not {density!r}")
            densities = (crystal_densities if density == 'crystal' else species_densities)(
                self.data_controller
            )
            matrix = stoner_matrix(groups, densities)
            arry['stoner_shells'], arry['stoner_matrix'] = groups, matrix
            if verbose and self.rank == 0:
                print(f'Stoner integrals (eV per mu_B, {density} density), diagonal per shell:')
                for g, group in enumerate(groups):
                    print(
                        f'  {group["species"]:>3s} {group["label"]:>3s} (l = {group["l"]}): {matrix[g, g]:.4f}'
                    )
        except Exception as e:
            self.report_exception('stoner_parameters')
            if attr['abort_on_exception']:
                raise e
        return groups, matrix

    def self_consistent_spin(
        self,
        field=(0.0, 0.0, 0.0),
        nk=(16, 16, 16),
        smearing='marzari-vanderbilt',
        degauss=0.2721,
        stoner=None,
        shells=None,
        spin=True,
        orbital=False,
        g_s=None,
        seed=None,
        mixing=0.5,
        tol=1.0e-7,
        max_iter=300,
        update_hamiltonian=True,
        linear=False,
    ):
        """
        Self-consistent spin response to a uniform field: the LSDA exchange field in the Stoner mean field

        Solves H(k) + mu_B (L + g_s S).B - sum_g h_g . S_g with h_g = sum_g' I_gg' (m_g' - m0_g')
        self-consistently on a k-grid, m_g the spin moment of shell g and m0 its value without field
        (a magnetic DFT Hamiltonian already holds its exchange splitting). In the linear regime this
        is the RPA-Stoner enhancement chi = chi0 / (1 - I chi0); with seed it finds a Stoner
        instability (the solution returned is checked to be stable). A spin-degenerate run is first
        rewritten in spinors. Call it on 'HRs', before interpolated_hamiltonian.

        Arguments:
            field (array_like): field (T), Cartesian
            nk (tuple): k-grid of the self-consistency
            smearing (str): 'marzari-vanderbilt', 'gaussian' or 'fermi-dirac'
            degauss (float): smearing width (eV; QE's degauss in Ry times 13.6057)
            stoner (float or ndarray): None computes stoner_parameters; a float is one I (eV) on the
                d shells (or on every shell when there are no d shells); an array the full matrix
            shells (list of dict): the shells ('orbitals' index arrays), for models
            spin, orbital (bool): Zeeman terms of the field (orbital needs Lj)
            g_s (float): spin g-factor
            seed (array_like): initial moments (ngroups, 3) on top of m0, to probe an instability
            mixing, tol, max_iter: the loop (Anderson mixing after a linear warm-up)
            update_hamiltonian (bool): add the field and the converged exchange term to 'HRs'
            linear (bool): stay on the solution connected to m0 (Anderson mixing from the start, no
                stability check): the linear response, negative across a Stoner instability

        Returns:
            dict: 'moments' (ngroups, 3, mu_B), 'total_moment' (3,), 'reference', 'mu', 'converged',
            'stable', 'iterations', 'shells'
        """
        from .hamiltonian.magnetic_field import ELECTRON_SPIN_G_FACTOR, add_onsite, zeeman_matrix
        from .hamiltonian.stoner import bloch_hamiltonians, solve_spin_response

        arry, attr = self.data_controller.data_dicts()
        result = None
        try:
            if orbital and 'Lj' not in arry:
                self._orbital_operator_for_fields()
            nspin = arry['HRs'].shape[-1]
            if nspin == 1 and not attr.get('dftSO', False):
                self.spinor_basis()
            elif nspin == 1 and 'Sj' not in arry:
                self.spin_operator(adhoc_SO=attr.get('adhoc_SO', False))
            if shells is None:
                from .hamiltonian.stoner import shell_groups

                if stoner is None and 'stoner_matrix' not in arry:
                    self.stoner_parameters(verbose=attr.get('verbose', False))
                # the orbitals of the current basis (both spinor components after spinor_basis);
                # the shells keep the order of stoner_parameters
                shells = shell_groups(arry, attr)
            if stoner is None:
                matrix = np.asarray(arry['stoner_matrix'], dtype=float)
            elif np.ndim(stoner) == 0:
                d_shells = [g for g, group in enumerate(shells) if group.get('l') == 2]
                chosen = d_shells if d_shells else list(range(len(shells)))
                matrix = np.zeros((len(shells), len(shells)))
                matrix[chosen, chosen] = float(stoner)
            else:
                matrix = np.asarray(stoner, dtype=float)
            g_s = ELECTRON_SPIN_G_FACTOR if g_s is None else float(g_s)
            onsite = zeeman_matrix(arry, np.asarray(field, dtype=float), g_s, spin, orbital)
            comm = self.comm if self.size > 1 else None
            from .hamiltonian.orbital_centres import orbital_centres_bohr

            # pair-resolved Wigner-Seitz interpolation, as the grid response and the optics
            lattice = float(attr['alat']) * np.asarray(arry['a_vectors'], dtype=float)
            positions = orbital_centres_bohr(arry, attr) @ np.linalg.inv(lattice)
            hk = bloch_hamiltonians(np.asarray(arry['HRs']), tuple(nk), comm,
                                    np.asarray(arry['a_vectors'], dtype=float), float(attr['alat']), positions)  # fmt: skip
            result = solve_spin_response(
                hk, onsite, shells, matrix, arry.get('Sj'), float(attr['nelec']), float(degauss),
                smearing, mixing, tol, max_iter, None if seed is None else np.asarray(seed, dtype=float),
                check_stability=not linear, warmup=0 if linear else 30, comm=comm,
            )  # fmt: skip
            result['total_moment'] = result['moments'].sum(axis=0)
            result['shells'] = shells
            if update_hamiltonian:
                add_onsite(self.data_controller, onsite + result['exchange'])
                arry['spin_moments'] = result['moments']
            if self.rank == 0 and attr.get('verbose', False):
                print(f"self-consistent spin: total moment {np.round(result['total_moment'], 6)} mu_B, "
                      f"converged {result['converged']}, stable {result['stable']}, {result['iterations']} iterations")  # fmt: skip
        except Exception as e:
            self.report_exception('self_consistent_spin')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Self-consistent spin')
        return result

    def spin_susceptibility(
        self,
        field=10.0,
        nk=(16, 16, 16),
        smearing='marzari-vanderbilt',
        degauss=0.2721,
        methods=('bare', 'stoner'),
        stoner=None,
        shells=None,
        g_s=None,
        direction=(0.0, 0.0, 1.0),
        alda_options=None,
        fname='spin_susceptibility',
    ):
        """
        Uniform static spin susceptibility chi = dM/dh per cell (mu_B per eV)

        M is the spin moment per cell, h = g_s mu_B B / 2 the half Zeeman splitting; symmetric fields
        +-B along direction. methods: 'bare' (frozen Hamiltonian, the Pauli + Van Vleck chi0),
        'stoner' (self_consistent_spin: on-site LSDA mean field, linear), 'alda' (the LSDA spin kernel on
        the real-space grid of the crystal, response.spin_response; collinear spin-degenerate runs
        with the internal basis). A negative chi is a Stoner instability: the reference state is
        unstable (self_consistent_spin with a seed finds the ordered moment). The Hamiltonian is
        left as it was (but in spinors). Writes <fname>.dat.

        Arguments:
            field (float): |B| (T)
            nk, smearing, degauss, stoner, shells, g_s: as self_consistent_spin
            methods (sequence of str): any of 'bare', 'stoner', 'alda'
            direction (array_like): field direction
            alda_options (dict): keyword arguments of spin_response.static_spin_susceptibility

        Returns:
            dict: chi per method (mu_B/eV), 'enhancement' (chi / chi_bare), 'h' (eV)
        """
        from .hamiltonian.magnetic_field import BOHR_MAGNETON_EV_PER_TESLA, ELECTRON_SPIN_G_FACTOR

        attr = self.data_controller.data_attributes
        g_s = ELECTRON_SPIN_G_FACTOR if g_s is None else float(g_s)
        unit = np.asarray(direction, dtype=float) / np.linalg.norm(direction)
        h = 0.5 * g_s * BOHR_MAGNETON_EV_PER_TESLA * float(field)
        out = {'h': h, 'field': float(field)}
        try:
            # the grid response needs the spin-degenerate Hamiltonian: before the others make spinors
            for method in sorted(methods, key=lambda name: name != 'alda'):
                if method == 'alda':
                    from .response.spin_response import static_spin_susceptibility

                    comm = self.comm if self.size > 1 else None
                    grid = static_spin_susceptibility(self.data_controller, nk=nk, smearing=smearing, degauss=degauss,
                                                      comm=comm, **(alda_options or {}))  # fmt: skip
                    out['alda'], out['alda_bare'] = grid['chi'], grid['chi_bare']
                    self.report_module_time('Spin response on the grid (ALDA)')
                    continue
                moments = []
                for sign in (1.0, -1.0):
                    res = self.self_consistent_spin(
                        field=sign * float(field) * unit, nk=nk, smearing=smearing, degauss=degauss,
                        stoner=0.0 if method == 'bare' else stoner, shells=shells,
                        update_hamiltonian=False, g_s=g_s, linear=True,
                    )  # fmt: skip
                    moments.append(float(res['total_moment'] @ unit))
                # a field along +B raises the spins along +B: the spin moment n_up - n_down falls
                out[method] = -(moments[0] - moments[1]) / (2.0 * h)
            if 'bare' in out:
                out['enhancement'] = {
                    m: out[m] / out['bare'] for m in ('stoner', 'alda') if m in out
                }
            if self.rank == 0:
                import os

                with open(os.path.join(attr['opath'], fname + '.dat'), 'w') as handle:
                    handle.write(
                        f'# uniform static spin susceptibility dM/dh (mu_B per eV per cell); B = {field} T, h = {h:.6e} eV\n'
                    )
                    for method in methods:
                        handle.write(f'{method:8s} {out[method]: .8e}\n')
        except Exception as e:
            self.report_exception('spin_susceptibility')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Spin susceptibility')
        return out

    def _orbital_operator_for_fields(self):
        """Build Lj with orbital_operator when the basis carries the labels it needs."""
        arry, attr = self.data_controller.data_dicts()
        fully_relativistic = attr.get('dftSO', False) and not attr.get('adhoc_SO', False)
        if attr.get('adhoc_SO', False):
            ready = 'orb_atom' in arry
        elif fully_relativistic:
            ready = 'jchia' in arry or isinstance(arry.get('shells'), dict)
        else:
            ready = isinstance(arry.get('shells'), dict) and 'atoms' in arry
        if not ready:
            raise ValueError(
                'the orbital angular momentum of this basis is unknown (a model?): pass '
                'orbital=False, or orbital_angular_momentum=(Lx, Ly, Lz)'
            )
        self._atomic_orbital_operator(adhoc_SO=attr.get('adhoc_SO', False))
        if 'Lj' not in arry:
            raise ValueError('orbital_operator did not build Lj for this basis')

    def _lowdin_angular_momentum(self, nb, kblock=2048):
        """Angular momentum of the Löwdin orbitals on this rank's k-points.

        Returns the dressed on-site operator (3, n, n), the k-average of the same-atom blocks of
        Lambda(k) over the whole grid, and the band expectations <u_nk|Lambda(k)|u_nk>,
        (nk_local, nb, 3, nspin). Prints the largest difference between the S = 1 limit of the
        tables and arrays['Lj'] (the basis check).
        """
        from mpi4py import MPI

        from .hamiltonian.orbital_angular_momentum import (
            angular_momentum_on_grid,
            atomic_angular_momentum_operator,
            same_site_mask,
        )
        from .utils.communication import scatter_full_indices

        arry, attr = self.data_controller.data_dicts()
        kgrid = np.asarray(arry['kgrid'])
        nk_total = kgrid.shape[1]
        if attr.get('mpisize', 1) > 1:
            kgrid = kgrid[:, scatter_full_indices(nk_total, attr['npool'], self.size, self.rank)]
        vectors = arry['v_k']
        nk, n, nspin = vectors.shape[0], vectors.shape[1], vectors.shape[3]
        if kgrid.shape[1] != nk:
            raise ValueError(f'v_k holds {nk} k-points, the grid slice {kgrid.shape[1]}')
        atomic = atomic_angular_momentum_operator(self.data_controller)
        if atomic.shape[-1] != n:
            raise ValueError(f'the PAO basis has {atomic.shape[-1]} orbitals, v_k {n}')
        mask = same_site_mask(arry['_NL_pao_catalog'], attr)
        on_site = np.zeros((3, n, n), dtype=complex)
        band = np.zeros((nk, nb, 3, nspin))
        for start in range(0, nk, kblock):
            stop = min(start + kblock, nk)
            local = angular_momentum_on_grid(self.data_controller, kgrid[:, start:stop])
            on_site += np.where(mask, local, 0.0).sum(axis=0)
            for ispin in range(nspin):
                v = vectors[start:stop, :, :nb, ispin]
                band[start:stop, :, :, ispin] = np.real(
                    np.einsum('kin,kcin->knc', v.conj(), local @ v[:, None])
                )
        total = np.zeros_like(on_site)
        self.comm.Allreduce(on_site, total, op=MPI.SUM)
        total /= nk_total
        total = 0.5 * (total + np.conj(np.transpose(total, (0, 2, 1))))
        try:
            self._orbital_operator_for_fields()
            deviation = float(np.abs(atomic - np.asarray(arry['Lj'])).max())
        except (KeyError, ValueError):
            deviation = None
        arry['orbital_magnetization_lowdin_check'] = deviation
        if self.rank == 0 and deviation is not None:
            print(f'  inter-site L: max |L(S = 1) - Lj| = {deviation:.2e}')
        return total, band

    @sparse_base_cell(modifies=False)
    def write_Hamiltonian(self, fname: str = 'hamiltonian.dat') -> None:
        """Write the real-space Hamiltonian in the Wannier90 ``_hr.dat`` format.

        Parameters
        ----------
        fname : str, optional
            File name, in the output directory.

        Returns
        -------
        None
            Writes ``fname``: the matrix elements :math:`H_{\\mu\\nu}(\\mathbf{R})` (eV) on the
            lattice vectors of the k mesh, which ``tbmodels.Model.from_wannier_files`` reads (the
            tight-binding models of Z2Pack, :meth:`find_weyl_points`, :meth:`mirror_chern_number`).
            Beside it, the Wannier90 files of the same seedname (``hamiltonian.dat`` and
            ``z2pack_hr.dat`` give ``hamiltonian`` and ``z2pack``): ``<seedname>.win`` with the
            cell, the atoms and one projection per orbital, and ``<seedname>_centres.xyz`` with
            the orbital centres (:mod:`PAOFLOW.writers.wannier90`). With them tbmodels places
            each orbital on its atom (``win_file=``, ``xyz_file=``).
        """
        try:
            self.data_controller.write_HRs(fname)
        except Exception as e:
            self.report_exception('write_Hamiltonian')
            if self.data_controller.data_attributes['abort_on_exception']:
                raise e
        self.report_module_time('write_Hamiltonian')

    @sparse_override
    def save_sparse_hamiltonian(
        self,
        fname: str = 'sparse_hamiltonian.npz',
        hopping_threshold: float | None = None,
        bond_order: int | None = None,
        rcut: float | None = None,
    ) -> None:
        """Save ``HRs`` as a sparse Hamiltonian archive, complete unless a truncation is given.

        Parameters
        ----------
        fname : str, optional
            File name of the archive; a relative name goes to the output directory.
        hopping_threshold : float, optional
            Drop the elements whose magnitude is at most this value (eV) in every spin channel.
            Default: 0, every non-zero element is kept and the archive is exact. A positive
            value breaks the crystal symmetry, so it cannot be combined with ``bond_order`` or
            ``rcut``.
        bond_order : int, optional
            Keep the bonds up to this neighbour shell (1 = nearest neighbours).
        rcut : float, optional
            Bond-length cutoff in bohr; cannot be combined with ``bond_order``.

        Returns
        -------
        None
            Writes the archive (:mod:`PAOFLOW.sparse.io`): the kept matrix elements as a
            labelled bond list with the geometry and run metadata needed to restart from it,
            densely or with ``sparse=True``. ``HRs`` is left untouched, so the run continues
            unchanged.

        Raises
        ------
        ValueError
            If ``rcut`` is given with ``bond_order``, or a positive ``hopping_threshold`` with
            either of them.

        Notes
        -----
        Call it after ``pao_hamiltonian`` and before ``interpolated_hamiltonian``, ``pao_eigh``
        or any doubling: only the base-cell ``HRs`` can be saved.

        Sparse: supported. In a ``sparse=True`` run the bond list was already truncated by
        ``sparse_config`` and is saved as it is; the three truncation arguments are refused.
        """
        from .sparse.bridge import sparsify
        from .sparse.config import resolve_threshold
        from .sparse.io import write_sparse_hamiltonian

        attr = self.data_controller.data_attributes
        if rcut is not None and bond_order is not None:
            raise ValueError(
                'save_sparse_hamiltonian: give either rcut (Bohr) or bond_order (shells), not both.'
            )
        # fail on every rank before the rank-0 conversion
        # None means exact here (0), not the 1e-3 eV default of the sparse engine
        threshold = resolve_threshold(
            0.0 if hopping_threshold is None else hopping_threshold,
            rcut,
            bond_order,
            'hopping_threshold',
        )

        try:
            if self.rank == 0:
                H = sparsify(self.data_controller, threshold, rcut=rcut, bond_order=bond_order)
                path = write_sparse_hamiltonian(self.data_controller, H, fname)
                if attr['verbose']:
                    print('Sparse Hamiltonian written to %s' % path)
                    print(H.stats_line())
        except Exception as e:
            self.report_exception('save_sparse_hamiltonian')
            if attr['abort_on_exception']:
                raise e

        self.comm.Barrier()
        self.report_module_time('save_sparse_hamiltonian')

    @sparse_override
    def load_sparse_hamiltonian(self, fname='sparse_hamiltonian.npz'):
        """
        Restart the dense pipeline from a sparse Hamiltonian archive.

        Reads an archive written by 'save_sparse_hamiltonian' (dense or sparse run),
        restores the geometry, orbital map and run attributes, and scatters the
        bond list into a dense 'HRs' (PAOFLOW.sparse.bridge.densify). Replaces
        the input stages ('projections', 'projectability', 'pao_hamiltonian');
        every dense property can follow. The model is the truncated one stored in
        the file, and its truncation is printed.

        Use on an instance created with restart=True. Every rank reads the file.

        Arguments:
            fname (str): Archive path; relative names that do not exist are looked up in outputdir

        Returns:
            None

        """
        from os.path import exists, isabs, join

        from .sparse.bridge import archive_Dnm, densify, init_restart_session
        from .sparse.io import read_sparse_hamiltonian, restore_data_controller

        if self.data_controller.data_attributes is None:
            init_restart_session(self.data_controller, self.comm, **self._session)
        attr = self.data_controller.data_attributes

        try:
            path = fname
            if not isabs(fname) and not exists(fname):
                path = join(attr['opath'], fname)
            H, bundle = read_sparse_hamiltonian(path)
            restore_data_controller(self.data_controller, bundle)
            densify(self.data_controller, H, archive_Dnm(bundle))

            if self.rank == 0:
                report = H.drop_report
                if bundle['bond_order'] is not None:
                    cut = 'bond_order = %d (r_c = %.3f Bohr)' % (
                        bundle['bond_order'],
                        bundle['cutoff_radius'],
                    )
                elif bundle['cutoff_radius'] is not None:
                    cut = 'r_c = %.3f Bohr' % bundle['cutoff_radius']
                else:
                    cut = 'no real-space cutoff'
                print('Loaded truncated Hamiltonian from %s' % path)
                print(
                    '  %d bonds, threshold = %.1e eV, %s, eig_bound = %.3e eV'
                    % (H.nnz, bundle['threshold'], cut, report.get('eig_bound', float('nan')))
                )
        except Exception as e:
            self.report_exception('load_sparse_hamiltonian')
            if attr['abort_on_exception']:
                raise e

        self.comm.Barrier()
        self.report_module_time('load_sparse_hamiltonian')

    @sparse_override
    def bands(
        self,
        ibrav: int | None = None,
        band_path: str | None = None,
        high_sym_points: dict | None = None,
        adhoc_SO: bool = False,
        fname: str = 'bands',
        nk: int = 500,
        write_QE_path: bool = False,
        interpolation: str = 'fft_grid',
    ) -> None:
        """Compute the electronic band structure along a path.

        Parameters
        ----------
        ibrav : int, optional
            Crystal structure (following the specifications of QE); selects the default path.
        band_path : str, optional
            A string representing the band path to follow.
        high_sym_points : dict, optional
            Symbols of the high-symmetry points as keys and length-3 arrays with their positions as values.
        adhoc_SO : bool, optional
            If True the calculation includes relativistic spin-orbit coupling.
        fname : str, optional
            File name for the band output.
        nk : int, optional
            Number of k-points along the path (high-symmetry points are currently included twice).
        write_QE_path : bool, optional
            If True generates the k-path in tpiba to run QE bands.
        interpolation : {'fft_grid', 'wigner_seitz', 'wigner_seitz_pairs'}, optional
            Fourier sum of ``HRs`` off the DFT mesh. ``'fft_grid'`` (default) sums over the FFT grid
            as stored; ``'wigner_seitz'`` gives every grid vector its shortest image in the supercell
            lattice, as Wannier interpolation does, and is the more accurate when the real-space
            Hamiltonian has not decayed at the edge of the supercell. ``'wigner_seitz_pairs'``
            chooses the image of every orbital pair by the length of its bond (wannier90
            ``use_ws_distance``): with several atoms per cell the bands then keep the symmetry
            operations that move one atom onto another. It needs one orbital centre per orbital
            (QE runs after ``projections`` and models; not after ``doubling_Hamiltonian`` or
            ``adhoc_spin_orbit``). All reproduce the DFT mesh.

        Returns
        -------
        None
            Stores ``E_k`` and ``v_k`` on the path in the data controller and writes the bands to
            ``fname``.
        """
        from .spectrum.do_bands import do_bands, set_band_path
        from .utils.communication import gather_full

        arrays, attr = self.data_controller.data_dicts()
        set_band_path(self.data_controller, ibrav, band_path, high_sym_points, nk, write_QE_path)
        if 'adhoc_SO' not in attr:
            attr['adhoc_SO'] = adhoc_SO
        # Prepare HRs for band computation with spin-orbit coupling
        try:
            do_bands(self.data_controller, interpolation=interpolation)
            if self.rank == 0 and 'nkpnts' in attr and arrays['kq'].shape[1] == attr['nkpnts']:
                print('WARNING: The bands kpath and nscf calculations have the same size.')
                print(
                    "Spin Texture calculation should be performed after 'pao_eigh' to ensure integration across the entire BZ.\n"
                )

            E_kp = gather_full(arrays['E_k'], attr['npool'])
            self.data_controller.write_bands(fname, E_kp)
            E_kp = None
        except Exception as e:
            self.report_exception('bands')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Bands')

    @sparse_base_cell
    def adhoc_spin_orbit(
        self,
        naw=[1],
        phi=0.0,
        theta=0.0,
        lambda_p=[0.0],
        lambda_d=[0.0],
        lambda_f=[0.0],
        soc_strengh={},
        soc_species=True,
        soc_shell_weights=None,
    ):
        """
        Include spin-orbit coupling

        Arguments:
            theta (float)             :  Spin orbit angle
            phi (float)               :  Spin orbit azimuthal angle
            soc_strengh(dict)         :  p and d orbitals SOC strengh for each species
            If soc_species = False
            lambda_p (list of floats) :  p orbitals SOC strengh for each atom
            lambda_d (list of float)  :  d orbitals SOC strengh for each atom
            lambda_f (list of float)  :  f orbitals SOC strengh for each atom
            soc_shell_weights (dict, optional):

                Per-shell SOC weights for the ``'generic'`` builder
                (extended bases).  Keyed by species symbol, value is a
                list of bool or float of the same length as
                ``arry['shells'][species]``.  ``None`` (default) uses
                the builder's intrinsic ``1/k**2`` occurrence-index
                falloff for each l > 0 channel (valence weight 1,
                1st augmentation 0.25, 2nd 0.111, ...).

        Returns:
            None

        """

        # IMPLEMENT HERE< AUTOMATIC SHELLS AND SOC strenght CALLING {"M":[0,0,0,1,0,0]}
        from .hamiltonian.do_spin_orbit import do_spin_orbit_H
        from .SocFitter import build_automatic_adhoc_soc
        from .utils.soc_header import soc_header

        arry, attr = self.data_controller.data_dicts()
        attr['adhoc_SO'] = True

        if 'phi' not in attr:
            attr['phi'] = phi
        if 'theta' not in attr:
            attr['theta'] = theta
        if soc_strengh == {}:
            soc_header()
            soc_strengh, soc_shell_weights = build_automatic_adhoc_soc(self)
        if soc_species == True:
            lambda_p = []
            lambda_d = []
            lambda_f = []
            for i in range(len(arry['atoms'])):
                vals = soc_strengh[arry['atoms'][i]]
                lambda_p.append(vals[0] if len(vals) > 0 else 0.0)
                lambda_d.append(vals[1] if len(vals) > 1 else 0.0)
                lambda_f.append(vals[2] if len(vals) > 2 else 0.0)
            arry['lambda_p'] = lambda_p
            arry['lambda_d'] = lambda_d
            arry['lambda_f'] = lambda_f
        else:
            if 'lambda_p' not in arry:
                arry['lambda_p'] = lambda_p[:]
            if 'lambda_d' not in arry:
                arry['lambda_d'] = lambda_d[:]
            if 'lambda_f' not in arry:
                arry['lambda_f'] = lambda_f[:]
        if soc_shell_weights is not None:
            arry['soc_shell_weights'] = soc_shell_weights

        self.data_controller.build_arrays_adhoc_soc()

        # Check if the pseudo potential or internal basis configuraton is implemented
        if len(arry['orb_pseudo']) == attr['natoms']:
            nawf = attr['nawf']
            # add SOC
            do_spin_orbit_H(self.data_controller)
            # Rezising
            attr['bnd'] *= 2
            attr['dftSO'] = True
            attr['nspin'] = 1
            attr['nawf'] = arry['HRs'].shape[0]

            if 'Dnm' in arry:
                Dnm_double = np.empty((attr['nawf'], attr['nawf'], 3))
            for i in range(3):
                Dnm_double[0:nawf, 0:nawf, i] = arry['Dnm'][:, :, i]
                Dnm_double[nawf : 2 * nawf, nawf : 2 * nawf, i] = arry['Dnm'][:, :, i]
                Dnm_double[0:nawf, nawf : 2 * nawf, i] = arry['Dnm'][:, :, i]
                Dnm_double[nawf : 2 * nawf, 0:nawf, i] = arry['Dnm'][:, :, i]
            arry['Dnm'] = Dnm_double
            Dnm_double = None

            # for write Hamiltonian
            if 'Hks' in arry:
                del arry['Hks']
            arry['Hks'] = np.fft.fftn(arry['HRs'], axes=(2, 3, 4))
        else:
            self.report_module_time('adhoc_spin_orbit')
            raise (
                NotImplementedError(
                    'Pseudo potential or internal basis configuration not implemented'
                )
            )

        self.report_module_time('adhoc_spin_orbit')

    @sparse_base_cell
    def j_to_lm_hamiltonian(self, shells=None, check_unitary=True):
        """
        Rotate the fully-relativistic Hamiltonian from the J basis to the lm basis.

        Fully-relativistic QE calculations (dftSO=True) build the Hamiltonian in
        the coupled total-angular-momentum basis |j, m_j>. This rotates the
        real-space Hamiltonian 'HRs' into the QE real-spherical-harmonic (lm)
        basis, in the same [spin-up block][spin-down block] ordering produced by
        'adhoc_spin_orbit', so the orbital character (s/p/d, m) becomes well
        defined and the orbital-resolved band routines can be used.

        'HRs' and 'Hks' are transformed in place and the per-orbital 'basis' is
        rebuilt for the lm basis. Call after 'pao_hamiltonian' and before
        'bands'. Only s, p, d shells are implemented.

        Arguments:
            shells (list of int): Flat shell list (0=s, 1=p, 2=d) in the
                Hamiltonian's atom/shell order. None (default) builds it from
                'atoms' and 'shells'. Pass explicitly if the dimension check
                fails (e.g. a different atom/shell order or extra channels).
            check_unitary (bool): Verify the transformation matrix is unitary.

        Returns:
            None
        """
        from .hamiltonian.do_j_to_lm import j_to_lm_hamiltonian as _j_to_lm

        arry, attr = self.data_controller.data_dicts()

        if 'HRs' not in arry:
            if self.rank == 0:
                print(
                    'j_to_lm_hamiltonian requires the real-space Hamiltonian '
                    "'HRs'; run 'pao_hamiltonian' first."
                )
            return

        if self.rank == 0 and not attr.get('dftSO', False):
            print(
                'WARNING: j_to_lm_hamiltonian is intended for fully-relativistic '
                '(dftSO) Hamiltonians written in the J basis.'
            )

        try:
            _j_to_lm(self.data_controller, shells=shells, check_unitary=check_unitary)
        except Exception as e:
            self.report_exception('j_to_lm_hamiltonian')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('j_to_lm_hamiltonian')

    def mirror_chern_number(
        self,
        nbnd_occ='auto',
        z2pack=True,
        is_lm=False,
        symprec=1e-2,
        surface_kwargs=None,
        gap_check=True,
        auto_tighten=True,
        z2_fallback=True,
        verbose=True,
    ):
        """
        Mirror Chern number C_M of a 2D material (horizontal mirror sigma_h),
        using Z2Pack for the sector Chern numbers.

        In the lm basis the horizontal mirror is the constant operator
        M_z = P_site (x) diag(eta_z) (x) diag(-i_up, +i_down); this rotates the
        Hamiltonian to the lm basis, auto-detects the sigma_h atom permutation from
        the relaxed coordinates, verifies [H(k), M_z] = 0, splits H into the +-i
        eigen-sectors and computes each sector's Chern number, giving
        C_M = (C_{+i} - C_{-i})/2 and nu = C_M mod 2.  A centrosymmetric layer with
        no sigma_h falls back to the Z2 index over half the BZ.  Call after
        'pao_hamiltonian' (fully-relativistic run); run serially.  Requires the
        optional 'z2pack' and 'tbmodels' packages.

        Arguments:
            nbnd_occ (int|'auto'): number of occupied bands ('auto' = nelec).
            z2pack (bool): run the Z2Pack Chern step (else only write sectors).
            is_lm (bool): True if 'HRs' is already in the lm basis.
            symprec (float): sigma_h detection tolerance (fractional).
            surface_kwargs (dict): overrides for z2pack.surface.run (always win).
            gap_check (bool): report the min direct / indirect gap.
            auto_tighten (bool): tighten the Z2Pack sampling for a small direct
                gap (< 0.20 eV), e.g. lower min_neighbour_dist / move_tol and
                densify the loops; only for keys not set in surface_kwargs.
            z2_fallback (bool): compute Z2 when no sigma_h is found.
            verbose (bool): print progress.

        Returns:
            dict: sigma_h, glide, perm, z0, tau, residual, nawf, nocc, gap,
                  C_plus, C_minus, C_M, nu, nu_z2 (None where not computed).
        """
        from .topology.do_mirror_chern import do_mirror_chern

        arry, attr = self.data_controller.data_dicts()
        result = None
        if 'HRs' not in arry:
            if self.rank == 0:
                print("mirror_chern_number requires 'HRs'; run 'pao_hamiltonian' first.")
            return None
        try:
            result = do_mirror_chern(
                self.data_controller,
                nbnd_occ=nbnd_occ,
                z2pack=z2pack,
                is_lm=is_lm,
                symprec=symprec,
                surface_kwargs=surface_kwargs,
                gap_check=gap_check,
                auto_tighten=auto_tighten,
                z2_fallback=z2_fallback,
                verbose=verbose,
            )
        except Exception as e:
            self.report_exception('mirror_chern_number')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('mirror_chern_number')
        return result

    def z2_invariant(
        self,
        nbnd_occ: int | str = 'auto',
        k3_planes: tuple[float, ...] = (0.0,),
        surface_kwargs: dict | None = None,
    ) -> dict | None:
        """Z2 index of the occupied bands from the Wannier charge centres (Z2Pack).

        Parameters
        ----------
        nbnd_occ : int or 'auto', optional
            Number of occupied bands (``'auto'``: the number of electrons).
        k3_planes : tuple of float, optional
            Time-reversal-invariant planes ``k3 = const`` (crystal units): ``(0.0,)`` for a 2D
            layer with vacuum along ``c``, ``(0.0, 0.5)`` for a 3D crystal.
        surface_kwargs : dict, optional
            Overrides of the ``z2pack.surface.run`` sampling (``pos_tol``, ``iterator``, ...).

        Returns
        -------
        dict or None
            ``nocc``, ``planes`` and ``z2`` (one index per plane); None on an error with
            ``abort_on_exception`` off. Writes ``z2_HRs.dat`` and ``z2_wcc_k3_<k3>.dat`` (the
            Wannier charge centres along the pumping parameter).

        Notes
        -----
        Needs spin-orbit coupling (fully relativistic save or :meth:`adhoc_spin_orbit`) and the
        optional ``z2pack`` and ``tbmodels`` packages; call after :meth:`pao_hamiltonian`. For a 3D
        crystal the indices of the planes :math:`k_3 = 0` and :math:`k_3 = 1/2` are two of the
        weak indices; their sum (mod 2) with those of the other directions gives the strong one.
        """
        from .topology.z2_invariant import do_z2_invariant

        attr = self.data_controller.data_attributes
        result = None
        try:
            result = do_z2_invariant(
                self.data_controller,
                nbnd_occ=nbnd_occ,
                k3_planes=tuple(k3_planes),
                surface_kwargs=surface_kwargs,
            )
            if self.rank == 0:
                for k3, z2 in zip(result['planes'], result['z2']):
                    print(
                        'Z2 invariant (k3 = %g, %d occupied bands): %d' % (k3, result['nocc'], z2)
                    )
        except Exception as e:
            self.report_exception('z2_invariant')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('z2_invariant')
        return result

    @sparse_override
    def wave_function_projection(self, dimension=3):
        """
        Marcio, can you write something here please?
        Please check the argument descriptions also, I half guessed.

        Arguments:
            dimension (int): Dimensionality of the system

        Returns:
            None
        """
        from .topology.do_wave_function_site_projection import (
            wave_function_site_projection,
        )

        try:
            wave_function_site_projection(self.data_controller)
        except Exception as e:
            self.report_exception('wave_function_projection')
            if self.data_controller.data_attributes['abort_on_exception']:
                raise e

        self.report_module_time('wave_function_projection')

    @sparse_override
    def site_projected_bands(self, site_proj: list[int] = [0]) -> None:
        """Weight of chosen atoms in every state of the band path (site-projected bands).

        Parameters
        ----------
        site_proj : list of int, optional
            Atoms to project on, 0-based in the order of the save (or of the model).

        Returns
        -------
        None
            Writes ``site-projected-bands_<spin>.dat``: k-point index along the path, band energy
            (eV) and the weight of the chosen atoms, band after band.

        Notes
        -----
        The weight of state :math:`n\\mathbf{k}` is
        :math:`\\sum_{\\mu \\in \\mathrm{sites}} |\\langle \\mu | n\\mathbf{k} \\rangle|^2`
        over the PAO orbitals of the chosen atoms (both spin blocks with ad hoc spin-orbit). Call it
        after :meth:`bands`, which leaves the eigenvectors of the path.
        """

        from .spectrum.do_site_projected_bands import site_projeted_bands

        arry, attr = self.data_controller.data_dicts()

        arry['site_proj'] = np.atleast_1d(np.asarray(site_proj, dtype=int))

        if 'naw' not in arry:
            self.data_controller.build_arrays_adhoc_soc()

        try:
            site_projeted_bands(self.data_controller)
        except Exception as e:
            self.report_exception('site_projeted_bands')
            if self.data_controller.data_attributes['abort_on_exception']:
                raise e

        self.report_module_time('site_projeted_bands')

    @sparse_override
    def doubling_Hamiltonian(self, nx: int, ny: int, nz: int) -> None:
        """Real-space Hamiltonian of a supercell made by doubling the cell along its lattice vectors.

        Parameters
        ----------
        nx : int
            Number of doublings along the first lattice vector: the supercell holds ``2**nx``
            copies of the cell along it. 0 leaves the direction alone.
        ny : int
            Number of doublings along the second lattice vector.
        nz : int
            Number of doublings along the third lattice vector.

        Returns
        -------
        None
            ``HRs``, ``tau``, ``atoms``, ``a_vectors`` and the per-atom arrays (``naw``, ``sh``,
            ``nl``, the spin operator, the ad hoc spin-orbit strengths) describe the supercell, on
            every rank.

        Notes
        -----
        Each doubling along :math:`\\mathbf{a}_i` builds the Hamiltonian of the cell
        :math:`(\\mathbf{a}_i \\to 2\\mathbf{a}_i)` from the blocks of the original one,

        .. math::

            H'(\\mathbf{R}') = \\begin{pmatrix}
                H(2\\mathbf{R}') & H(2\\mathbf{R}' + \\mathbf{a}_i) \\\\
                H(2\\mathbf{R}' - \\mathbf{a}_i) & H(2\\mathbf{R}')
            \\end{pmatrix},

        so the bands of the supercell are those of the cell folded into the smaller Brillouin
        zone. Call it after :meth:`pao_hamiltonian` (and after :meth:`adhoc_spin_orbit`), before
        the band structure and the interpolation; the k mesh of ``HRs`` is kept, so the supercell
        samples a denser k grid of the original crystal.
        """
        from .hamiltonian.do_doubling import doubling_HRs

        arrays, attributes = self.data_controller.data_dicts()
        attributes['nx'], attributes['ny'], attributes['nz'] = nx, ny, nz

        try:
            if self.rank == 0:
                doubling_HRs(self.data_controller)

            array_list = [
                'HRs',
                'naw',
                'Dnm',
                'a_vectors',
                'tau',
                'atoms',
                'sh',
                'nl',
                'Sj',
                'lambda_p',
                'lambda_d',
                'orb_pseudo',
            ]

            for arry in array_list:
                has_key = self.comm.bcast((arry in arrays) if self.rank == 0 else None, root=0)
                if not has_key:
                    continue

                if self.rank == 0:
                    try:
                        arry_type = arrays[arry].dtype

                        if arry_type == 'float64':
                            bcast_mode = 'float'
                        elif arry_type == 'complex128':
                            bcast_mode = 'complex'
                        elif arry_type == 'int32':
                            bcast_mode = 'int'
                        else:
                            bcast_mode = 'list'
                    except AttributeError:
                        bcast_mode = 'list'
                else:
                    bcast_mode = None

                bcast_mode = self.comm.bcast(bcast_mode, root=0)
                if bcast_mode == 'float':
                    self.data_controller.broadcast_single_array(arry, dtype=float)
                elif bcast_mode == 'complex':
                    self.data_controller.broadcast_single_array(arry)
                elif bcast_mode == 'int':
                    self.data_controller.broadcast_single_array(arry, dtype=int)
                else:
                    self.data_controller.broadcast_single_list(arry)

            attr_list = [
                'nawf',
                'natoms',
                'nelec',
                'nbnds',
                'bnd',
                'omega',
            ]
            for attr in attr_list:
                if attr in attributes:
                    self.data_controller.broadcast_attribute(attr)

        except Exception as e:
            self.report_exception('doubling_Hamiltonian')
            if attributes['abort_on_exception']:
                raise e

        self.report_module_time('doubling_Hamiltonian')

    @sparse_base_cell
    def cutting_Hamiltonian(self, x=False, y=False, z=False):
        """
        Marcio, can you write something here please?

        Arguments:
            x (bool): If True, cut along the first dimension
            y (bool): If True, cut along the second dimension
            z (bool): If True, cut along the third dimension

        Returns:
            None
        """
        arry, attr = self.data_controller.data_dicts()

        try:
            if x:
                for i in range(attr['nk1'] - 1, 0, -1):
                    arry['HRs'] = np.delete(arry['HRs'], i, 2)
            if y:
                for i in range(attr['nk2'] - 1, 0, -1):
                    arry['HRs'] = np.delete(arry['HRs'], i, 3)
            if z:
                for i in range(attr['nk3'] - 1, 0, -1):
                    arry['HRs'] = np.delete(arry['HRs'], i, 4)

            _, _, attr['nk1'], attr['nk2'], attr['nk3'], _ = arry['HRs'].shape
            attr['nkpnts'] = attr['nk1'] * attr['nk2'] * attr['nk3']
        except Exception as e:
            self.report_exception('cutting_Hamiltonian')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('cutting_Hamiltonian')

    @sparse_shared
    def spin_operator(self, adhoc_SO=False, sh_l=None, sh_j=None):
        """
        Calculate the Spin Operator for calculations involving spin
          Requires: None
          Yeilds: 'Sj'

        Arguments:
            adhoc_SO (bool): If True the calculation includes relativistic spin orbit coupling
            fnscf (string): Filename for the QE nscf inputfile, from which to read shell data
            sh (list of ints): The Shell levels
            nl (list of ints): The Shell level occupations

        Returns:
            None

        In a sparse run it must be called at the base cell (before
        'doubling_Hamiltonian', which then doubles 'Sj'), and 'Sj' is stored as
        three CSR matrices.
        """
        arrays, attr = self.data_controller.data_dicts()

        if self._engine is not None:
            self._engine.require_base_cell('spin_operator')
        if adhoc_SO:
            attr['adhoc_SO'] = adhoc_SO
        if ('sh_l' not in arrays and 'sh_j' not in arrays) and not adhoc_SO:
            if sh_l is None and sh_j is None:
                sh = arrays['shells']
                shells, jchia = [], []
                for i, a in enumerate(arrays['atoms']):
                    ash = []
                    for v in sh[a]:
                        ash += [v, v] if v == 0 else [v]
                    shells += ash[::2]
                    for l in ash[::2]:
                        jchia += [0.5, 0.5] if l == 0 else [l - 0.5, l + 0.5]
                arrays['sh_j'] = np.array(jchia)[::2]
                arrays['sh_l'] = np.array(shells)
            else:
                arrays['sh_l'], arrays['sh_j'] = sh_l, sh_j
        try:
            nawf = attr['nawf']

            # Compute spin operators
            # Pauli matrices (x,y,z)
            Sj = np.zeros((3, nawf, nawf), dtype=complex)
            sP = 0.5 * np.array(
                [
                    [[0.0, 1.0], [1.0, 0.0]],
                    [[0.0, -1.0j], [1.0j, 0.0]],
                    [[1.0, 0.0], [0.0, -1.0]],
                ]
            )
            if attr['adhoc_SO']:
                # Spin operator matrix  in the basis of |l,m,s,s_z> (TB SO)
                # for spol in range(3):
                #     if spol == 2:  # Sz
                #         for i in range(nawf // 2):
                #             Sj[spol, i, i] = sP[spol][0, 0]
                #             Sj[spol, i, i + 1] = sP[spol][0, 1]
                #         for i in range(nawf // 2, nawf):
                #             Sj[spol, i, i - 1] = sP[spol][1, 0]
                #             Sj[spol, i, i] = sP[spol][1, 1]
                #     else:  # Sx and Sy
                #         for i in range(nawf // 2):
                #             Sj[spol, i, i + (nawf // 2 - 1)] = sP[spol][0, 0]
                #             Sj[spol, i, i + 1 + (nawf // 2 - 1)] = sP[spol][0, 1]
                #         for i in range(nawf // 2, nawf):
                #             Sj[spol, i, i - 1 - (nawf // 2 - 1)] = sP[spol][1, 0]
                #             Sj[spol, i, i - (nawf // 2 - 1)] = sP[spol][1, 1]

                Sj = np.zeros((3, nawf, nawf), dtype=complex)
                sP = 0.5 * np.array(
                    [
                        [[0.0, 1.0], [1.0, 0.0]],
                        [[0.0, -1.0j], [1.0j, 0.0]],
                        [[1.0, 0.0], [0.0, -1.0]],
                    ]
                )
                for spol in range(3):
                    for i in range(nawf // 2):
                        i_up = i
                        i_dn = nawf // 2 + i
                        Sj[spol, i_up, i_up] = sP[spol][0, 0]
                        Sj[spol, i_up, i_dn] = sP[spol][0, 1]
                        Sj[spol, i_dn, i_up] = sP[spol][1, 0]
                        Sj[spol, i_dn, i_dn] = sP[spol][1, 1]
            else:
                from .topology.clebsch_gordan import clebsch_gordan

                # Spin operator matrix  in the basis of |j,m_j,l,s> (full SO)
                for spol in range(3):
                    Sj[spol, :, :] = clebsch_gordan(nawf, arrays['sh_l'], arrays['sh_j'], spol)

            arrays['Sj'] = Sj
            if self._engine is not None:
                from .sparse.operators import to_sparse_operator

                arrays['Sj'] = to_sparse_operator(Sj)
        except Exception as e:
            self.report_exception('spin_operator')
            if attr['abort_on_exception']:
                raise e

    @sparse_shared
    def orbital_operator(
        self,
        adhoc_SO: bool = False,
        method: str = 'atomic',
        radii: dict | None = None,
        l_max: int = 7,
    ) -> None:
        r"""Orbital angular momentum operator of the orbital currents.

        ``method='atomic'`` (default) is the on-site :math:`\mathbf L` of the atomic orbitals,
        assigned to the Löwdin orbitals: ``arrays['Lj']`` (:math:`L = J - S` with spin-orbit from
        the DFT run, the :math:`l`-blocks of the ad-hoc spin-orbit basis, or the real harmonics of
        a scalar basis). ``method='sphere'`` is the angular momentum about every atom inside a
        sphere, projected on the PAO space, which does not depend on the basis
        (:mod:`~PAOFLOW.hamiltonian.sphere_angular_momentum`): it depends on k and is used by
        the orbital currents and densities of ``orbital_Hall``, ``kubo_response`` and
        ``kubo_optical_response``. ``arrays['Lj']`` stays the atomic operator, the one of
        ``orbital_moment``, ``orbital_magnetization``, ``magnetic_field`` and
        ``orbit_spin_splitting``, which are defined by it; ``orbital_texture``,
        ``rashba_edelstein(orbital=True)`` and ``berry_curvature(orbital_Hall=True)`` raise with
        the sphere operator.

        Parameters
        ----------
        adhoc_SO : bool, optional
            The ad-hoc spin-orbit basis.
        method : {'atomic', 'sphere'}, optional
            The operator of the orbital currents.
        radii : dict, optional
            ``method='sphere'``: ``{species: radius}`` in bohr. The species not given take the
            touching spheres that split every bond where the densities of the free atoms (UPF or
            POTCAR) cross: half the bond between equal atoms, more of it on the side of the
            larger atom. The spheres must not overlap.
        l_max : int, optional
            ``method='sphere'``: largest angular momentum of the one-centre expansions of the
            orbitals of the neighbours (at most 7; the error falls by about 5 per unit of
            ``l_max``).

        Raises
        ------
        ValueError
            An unknown ``method``, overlapping spheres or a radius that is not positive.
        NotImplementedError
            ``method='sphere'`` with ultrasoft data (no all-electron partial waves) or with
            PAW and spin-orbit coupling.

        Notes
        -----
        In a sparse run it must be called at the base cell (before ``doubling_Hamiltonian``,
        which then doubles ``Lj``); ``Lj`` is stored as three CSR matrices, and the sphere
        operator is built per k-point while the orbital basis fits ``dense_n_max``.

        .. math::

            L^{\rm sph}(\mathbf k) = S(\mathbf k)^{-1/2}\Big[\sum_{\mathbf R}
                e^{i\mathbf k\cdot\mathbf R}\langle\varphi_{\mathbf 0}|\sum_{a}
                \theta_a\,(\mathbf r - \boldsymbol\tau_a)\times\mathbf p\,
                |\varphi_{\mathbf R}\rangle\Big] S(\mathbf k)^{-1/2}
        """
        from .hamiltonian.sphere_angular_momentum import (
            ORBITAL_OPERATOR_METHODS,
            build_sphere_operator_setup,
            drop_orbital_operator_geometry,
        )

        arrays, attr = self.data_controller.data_dicts()
        if method not in ORBITAL_OPERATOR_METHODS:
            raise ValueError(
                f'orbital_operator: method must be one of {ORBITAL_OPERATOR_METHODS}, got {method!r}'
            )
        self._atomic_orbital_operator(adhoc_SO)
        drop_orbital_operator_geometry(arrays)
        arrays.pop('_LS_setup', None)
        attr['orbital_operator'] = method
        if method == 'sphere':
            setup = build_sphere_operator_setup(self.data_controller, radii=radii, l_max=l_max)
            arrays['_LS_setup'] = setup
            if self.rank == 0 and attr.get('verbose'):
                shown = {}
                for site, radius in zip(setup.pao_catalog.sites, setup.expansions.radii):
                    shown.setdefault(site.label, float(radius))
                print(
                    'Orbital operator in the atomic spheres (bohr): '
                    + ', '.join(f'{label} {radius:.3f}' for label, radius in shown.items())
                    + f'; l_max {l_max}'
                )

    def _atomic_orbital_operator(self, adhoc_SO: bool = False) -> None:
        """Build ``arrays['Lj']``, the on-site angular momentum of the atomic orbitals."""
        from .topology.j_matrix import build_L_from_orb, build_orb_list_and_indices, j_matrix

        arrays, attr = self.data_controller.data_dicts()

        if self._engine is not None:
            self._engine.require_base_cell('orbital_operator')
        if adhoc_SO:
            attr['adhoc_SO'] = adhoc_SO

        try:
            if attr['adhoc_SO'] == True:
                orb_list, atom_indices = build_orb_list_and_indices(arrays['orb_atom'])
                if 2 * len(orb_list) != attr['nawf']:
                    raise ValueError(
                        'orbital_operator: %d orbital labels for an ad-hoc spin-orbit basis of %d spin '
                        'orbitals (shells %s)' % (len(orb_list), attr['nawf'], arrays.get('shells'))
                    )
                arrays['Lj'] = np.zeros((3, attr['nawf'], attr['nawf']), dtype=complex)

                for spol in range(3):
                    L, _ = build_L_from_orb(arrays['orb_atom'], spol)
                    arrays['Lj'][spol, 0 : len(orb_list), 0 : len(orb_list)] = L
                    arrays['Lj'][
                        spol, len(orb_list) : 2 * len(orb_list), len(orb_list) : 2 * len(orb_list)
                    ] = L

            elif not attr['dftSO']:
                # Scalar (no spin-orbit) basis: L in the real harmonics |l,m> of every shell
                # (restored 14 Nov 2026; the orbital Hall effect needs no spin-orbit coupling).
                self.data_controller.build_arrays_adhoc_soc()
                orb_list, atom_indices = build_orb_list_and_indices(arrays['orb_atom'])
                if len(orb_list) != attr['nawf']:
                    raise ValueError(
                        'orbital_operator: the shells of %s have no real-harmonic table '
                        '(%d of %d orbitals labelled)'
                        % (arrays['atoms'], len(orb_list), attr['nawf'])
                    )
                arrays['Lj'] = np.zeros((3, attr['nawf'], attr['nawf']), dtype=complex)
                for spol in range(3):
                    L, _ = build_L_from_orb(arrays['orb_atom'], spol)
                    arrays['Lj'][spol] = L

            else:
                if 'Sj' not in arrays:
                    self.spin_operator(adhoc_SO=False)
                # Compute Total Angular Momentum operators
                Jj = np.zeros((3, attr['nawf'], attr['nawf']), dtype=complex)
                for spol in range(3):
                    Jj[spol, :, :] = j_matrix(self.data_controller, spol)
                # Compute Orbital Angular Momentum operators L = J - S
                if self._engine is None:
                    arrays['Lj'] = Jj - arrays['Sj']
                else:
                    from .sparse.operators import to_dense_operator

                    arrays['Lj'] = Jj - to_dense_operator(arrays['Sj'])

            if self._engine is not None:
                from .sparse.operators import to_sparse_operator

                arrays['Lj'] = to_sparse_operator(arrays['Lj'])
        except:
            self.report_exception('angular_momentum_operator')
            if attr['abort_on_exception']:
                self.comm.Abort()

    @sparse_override
    def topology(
        self,
        eff_mass=False,
        Berry=False,
        spin_Hall=False,
        adhoc_SO=False,
        spol=None,
        ipol=None,
        jpol=None,
    ):
        """
        Calculate the Band Topology along the k-path 'kq'

        Arguments:
            eff_mass (bool): If True calculate the Effective Mass Tensor
            Berry (bool): If True calculate the Berry Curvature
            spin_Hall (bool): If True calculate Spin Hall Conductivity (and the legacy Pfaffian
                Z2 in Z2.dim; use Z2Pack, e.g. mirror_chern_number, or berry_phase flows instead)
            adhoc_SO (bool): If True the calculation includes spin_orbit effects for topology.
            spol (int): Spin polarization
            ipol (int): In plane dimension 1
            jpol (int): In plane dimension 2

        Returns:
            None
        """
        from .topology.do_topology import do_topology
        # Compute Z2 invariant, velocity, momentum and Berry curvature and spin Berry
        # curvature operators along the path in the IBZ from do_topology_calc

        arrays, attr = self.data_controller.data_dicts()

        if 'Berry' not in attr:
            attr['Berry'] = Berry
        if 'eff_mass' not in attr:
            attr['eff_mass'] = eff_mass
        if 'spin_Hall' not in attr:
            attr['spin_Hall'] = spin_Hall
        if 'adhoc_SO' not in attr:
            attr['adhoc_SO'] = adhoc_SO

        attr['spol'] = spol
        attr['ipol'] = ipol
        attr['jpol'] = jpol

        if attr['spol'] is None or attr['ipol'] is None or attr['jpol'] is None:
            if self.rank == 0:
                print("Must specify 'spol', 'ipol', and 'jpol'")
            quit()

        if spin_Hall and 'Sj' not in arrays:
            self.spin_operator(adhoc_SO=attr['adhoc_SO'])

        try:
            do_topology(self.data_controller)
        except Exception as e:
            self.report_exception('topology')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Band Topology')

        arrays.pop('R', None)
        arrays.pop('idx', None)
        arrays.pop('Rfft', None)
        arrays.pop('R_wght', None)

    @sparse_override
    def interpolated_hamiltonian(
        self,
        nfft1: int = 0,
        nfft2: int = 0,
        nfft3: int = 0,
        reshift_Ef: bool = False,
        free_HRs: bool = True,
        interpolation: str = 'zero_padding',
    ) -> None:
        """Fourier-interpolate the PAO Hamiltonian onto a denser k-grid.

        Parameters
        ----------
        nfft1, nfft2, nfft3 : int, optional
            Size of the interpolated grid along each reciprocal vector; 0 (default) doubles the
            DFT mesh along that direction.
        reshift_Ef : bool, optional
            Recompute the Fermi energy on the interpolated grid and subtract it from ``Hksp``.
        free_HRs : bool, optional
            Release ``HRs`` once it has been interpolated. It is replicated on every rank, so
            keeping it roughly doubles the peak footprint of this step. Set False only when calling
            ``topology`` or ``berry_phase`` afterwards without an intervening ``pao_eigh`` (which
            frees it regardless).
        interpolation : {'zero_padding', 'wigner_seitz', 'wigner_seitz_pairs'}, optional
            How the real-space grid of ``HRs`` is mapped to lattice vectors off the DFT mesh.
            ``'zero_padding'`` (default) keeps the parallelepiped of grid vectors and splits the
            Nyquist planes; ``'wigner_seitz'`` gives every grid vector its shortest image in the
            supercell lattice, as Wannier interpolation does. Both reproduce the DFT mesh exactly
            and cost one FFT per orbital pair; the Wigner-Seitz choice is the more accurate when
            ``HRs`` has not decayed at the edge of the supercell. It needs a grid that holds every
            image (about 1.5 times the DFT mesh for fcc and bcc lattices, twice the default) and
            raises otherwise. ``'wigner_seitz_pairs'`` chooses the image of every orbital pair by the
            length of its bond, which keeps the symmetry operations that move one atom onto another
            (same cost; needs one orbital centre per orbital, see :meth:`bands`).

        Returns
        -------
        None
            Stores ``Hksp`` (distributed over the k-points) and the new grid sizes in the data
            controller.
        """
        from .hamiltonian.do_double_grid import do_double_grid
        from .spectrum.do_Efermi import E_Fermi
        from .utils.communication import gather_scatter
        from .utils.get_K_grid_fft import get_K_grid_fft

        arrays, attr = self.data_controller.data_dicts()

        try:
            if 'HRs' not in arrays:
                raise KeyError('HRs')

            nawf = attr['nawf']
            nko1, nko2, nko3 = attr['nk1'], attr['nk2'], attr['nk3']

            # Automatically doubles grid in any direction with unspecified nfft value
            if nfft1 == 0:
                nfft1 = 2 * nko1
            if nfft2 == 0:
                nfft2 = 2 * nko2
            if nfft3 == 0:
                nfft3 = 2 * nko3

            attr['nfft1'], attr['nfft2'], attr['nfft3'] = nfft1, nfft2, nfft3

            # Adjust 'npool' if arrays exceed MPI maximum
            int_max = 2147483647
            temp_pool = int(
                np.ceil(float(nawf**2 * nfft1 * nfft2 * nfft3 * 3 * attr['nspin']) / float(int_max))
            )
            if temp_pool > attr['npool']:
                if self.rank == 0:
                    print('Warning: %s too low. Setting npool to %s' % (attr['npool'], temp_pool))
                attr['npool'] = temp_pool

            # Fourier interpolation on extended grid (zero padding)
            do_double_grid(self.data_controller, interpolation=interpolation)
            # do_double_grid has taken its scattered copy; the replicated original is
            # dead weight through the gather_scatter peak below.
            if free_HRs and 'HRs' in arrays:
                del arrays['HRs']
            snawf, _, _, _, nspin = arrays['Hksp'].shape
            arrays['Hksp'] = np.reshape(arrays['Hksp'], (snawf, attr['nkpnts'], nspin))
            arrays['Hksp'] = gather_scatter(arrays['Hksp'], 1, attr['npool'])

            snktot = arrays['Hksp'].shape[1]
            if reshift_Ef:
                Hksp = arrays['Hksp'].reshape((nawf, nawf, snktot, nspin))
                Ef = E_Fermi(Hksp, self.data_controller, parallel=True)
                dinds = np.diag_indices(nawf)
                Hksp[dinds[0], dinds[1]] -= Ef
                arrays['Hksp'] = np.moveaxis(Hksp, 2, 0)
            else:
                arrays['Hksp'] = np.reshape(
                    np.moveaxis(arrays['Hksp'], 0, 1), (snktot, nawf, nawf, nspin)
                )

            get_K_grid_fft(self.data_controller)

            # Report new memory requirements
            if self.rank == 0:
                gbyte = self.memory_check()
                if attr['verbose']:
                    print('Performing Fourier interpolation on a larger grid.')
                    print(
                        'd : nk -> nfft\n1 : %d -> %d\n2 : %d -> %d\n3 : %d -> %d'
                        % (nko1, nfft1, nko2, nfft2, nko3, nfft3)
                    )
                print('New estimated maximum array size: %.2f GBytes' % gbyte)

        except Exception as e:
            self.report_exception('interpolated_hamiltonian')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time(
            'R -> k with Zero Padding'
            if interpolation == 'zero_padding'
            else 'R -> k with Wigner-Seitz images'
        )

    @sparse_override
    def pao_eigh(self, bval=0):
        """
        Calculate the Eigen values and vectors of k-space Hamiltonian 'Hksp'
        Populates DataController with 'E_k' and 'v_k'

        Arguments:
            bval (int): Top valence band number (nelec/2) to correctly shift Eigenvalues

        Returns:
            None
        """
        from .spectrum.do_eigh import do_pao_eigh
        from .utils.communication import gather_full, scatter_full

        arrays, attr = self.data_controller.data_dicts()

        if 'bval' not in attr:
            attr['bval'] = bval

        # HRs and Hks are replaced with Hksp
        if 'HRs' in arrays:
            del arrays['HRs']

        try:
            if 'Hksp' not in arrays:
                if self.rank == 0:
                    nktot = attr['nkpnts']
                    nawf, _, nk1, nk2, nk3, nspin = arrays['Hks'].shape
                    arrays['Hks'] = np.moveaxis(
                        np.reshape(arrays['Hks'], (nawf, nawf, nktot, nspin), order='C'),
                        2,
                        0,
                    )
                else:
                    arrays['Hks'] = None
                arrays['Hksp'] = scatter_full(arrays['Hks'], attr['npool'])
                del arrays['Hks']

            do_pao_eigh(self.data_controller)

            ### PARALLELIZATION
            ## DEV: Sample RunTime Here
            ## DEV: Parallelize search for amax & subtract for all processes.
            if 'HubbardU' in arrays and arrays['HubbardU'].any() != 0.0:
                arrays['E_k'] = gather_full(arrays['E_k'], attr['npool'])
                if self.rank == 0:
                    if attr['verbose']:
                        print('Shifting Eigenvalues to top of valence band.')
                    valence_top = np.amax(arrays['E_k'][:, attr['bval'], :])
                    arrays['E_k'] -= valence_top
                    # the shift stays in the DFT energy zero: the window of the filtered
                    # states (response.kubo_operators.window_top) subtracts the new zero
                    attr['eigenvalue_offset'] = float(valence_top)
                self.comm.Barrier()
                self.data_controller.broadcast_attribute('eigenvalue_offset')
                arrays['E_k'] = scatter_full(arrays['E_k'], attr['npool'])
        except Exception as e:
            self.report_exception('pao_eigh')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Eigenvalues')

    @sparse_override
    def gradient_and_momenta(
        self,
        band_curvature=False,
        nonlocal_velocity=None,
        nonlocal_velocity_inject=None,
        nonlocal_velocity_sign=None,
        position_dipoles=None,
        position_dipole_level='full',
        dipole_curvature='derivative',
    ):
        """
        Calculate the gradient of the k-space Hamiltonian and momentum operator.

        Arguments:
          band_curvature (bool): also compute the band curvature.
          position_dipoles (bool or None): add the position dipoles of the PAO
          orbitals to the velocity operator, ``dHksp -= i[H, d(k)]``
          (:meth:`position_dipole_correction`), the term that completes the
          commutator ``i[H, r]`` when the position operator is no longer reduced
          to the orbital centres.  ``None`` falls back to
          ``attr['position_dipoles']``; if that is unset, the dipoles are on for
          internal projections of a QE run (:meth:`projections`, whose radial
          tables they need) and off otherwise (projwfc, VASP, models).  When the
          default turns them on and they cannot be built for the basis (e.g. a
          doubled cell), a warning is printed and the run goes on without them;
          ``True`` raises instead.
          position_dipole_level (str): ``'full'`` (Löwdin-orthogonalised basis)
          or ``'intra-atomic'`` (on-site blocks only).
          dipole_curvature (str): with the dipoles on, the form of the Berry
          curvature of the charge and spin currents (:meth:`anomalous_Hall`,
          :meth:`spin_Hall`, ``linear_response('ahc'/'shc')``, the intrinsic term
          of :meth:`kubo_response`).  ``'derivative'`` (default): the products of
          the dipoles over the PAO states are replaced by the k-derivative of
          ``d(k)`` (Wang, Yates, Souza and Vanderbilt, PRB 74, 195118 (2006)),
          which keeps the curvature of the eigenvectors and an integer Chern
          number; exact for the charge current and for a conserved spin.
          ``'kubo'``: the Kubo products of the dipole velocity, whose truncation
          to the PAO space breaks that integer (the form before 15 Dec 2026).
          No effect without dipoles, on the orbital current, the orbital moment
          and the optical responses (docs/internals/response-engine.md, step 2e).
          nonlocal_velocity, nonlocal_velocity_inject, nonlocal_velocity_sign:
          the non-local pseudopotential velocity correction was removed in
          October 2026 (it double counted ``V_NL``, already inside the PAO
          Hamiltonian).  Any value other than ``None``/``False`` raises
          ``ValueError`` pointing to ``position_dipoles``.

        Returns:
          None
        """
        import numpy as np

        from .hamiltonian.do_gradient import do_gradient
        from .hamiltonian.do_momentum import do_momentum
        from .hamiltonian.position_dipoles import drop_position_dipole_geometry
        from .response.kubo_operators import DIPOLE_CURVATURE_FORMS
        from .utils.communication import gather_scatter

        arrays, attr = self.data_controller.data_dicts()
        if dipole_curvature not in DIPOLE_CURVATURE_FORMS:
            raise ValueError(
                f'dipole_curvature must be one of {DIPOLE_CURVATURE_FORMS}, got {dipole_curvature!r}'
            )
        attr['dipole_curvature'] = dipole_curvature
        drop_position_dipole_geometry(arrays)

        try:
            snktot, nawf, _, nspin = arrays['Hksp'].shape

            for ik in range(snktot):
                for ispin in range(nspin):
                    # make sure Hksp is hermitian (it should be)
                    arrays['Hksp'][ik, :, :, ispin] = (
                        np.conj(arrays['Hksp'][ik, :, :, ispin].T) + arrays['Hksp'][ik, :, :, ispin]
                    ) / 2.0

            arrays['Hksp'] = np.reshape(arrays['Hksp'], (snktot, nawf**2, nspin))
            arrays['Hksp'] = np.moveaxis(gather_scatter(arrays['Hksp'], 1, attr['npool']), 0, 1)
            snawf, _, nspin = arrays['Hksp'].shape
            arrays['Hksp'] = np.reshape(
                arrays['Hksp'], (snawf, attr['nk1'], attr['nk2'], attr['nk3'], nspin)
            )

            do_gradient(self.data_controller)

            if not band_curvature:
                # No more need for k-space Hamiltonian
                del arrays['Hksp']

            ### PARALLELIZATION
            # gather dHksp on nawf*nawf and scatter on k points
            arrays['dHksp'] = np.reshape(arrays['dHksp'], (snawf, attr['nkpnts'], 3, nspin))
            arrays['dHksp'] = np.moveaxis(gather_scatter(arrays['dHksp'], 1, attr['npool']), 0, 2)
            arrays['dHksp'] = np.reshape(arrays['dHksp'], (snktot, 3, nawf, nawf, nspin), order='C')

            for nk in range(snktot):
                for i in range(3):
                    for s in range(nspin):
                        arrays['dHksp'][nk, i, :, :, s] = (
                            arrays['dHksp'][nk, i, :, :, s]
                            + np.conj(arrays['dHksp'][nk, i, :, :, s].T)
                        ) / 2.0
            if band_curvature:
                from .spectrum.do_band_curvature import do_band_curvature

                do_band_curvature(self.data_controller)
                # No more need for k-space Hamiltonian
                del arrays['Hksp']

        except Exception as e:
            self.report_exception('gradient_and_momenta')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Gradient')

        if (
            nonlocal_velocity
            or nonlocal_velocity_inject
            or nonlocal_velocity_sign is not None
            or attr.get('nonlocal_velocity')
        ):
            raise ValueError(
                'The non-local pseudopotential velocity correction was removed in October 2026: '
                'the PAO velocity i[H, r] already contains V_NL and the term double counted it. '
                'Use gradient_and_momenta(position_dipoles=True) instead '
                '(docs/internals/position-dipoles.md).'
            )
        attr['velocity_dipoles'] = False  # read by orbital_magnetization(method='modern')
        if position_dipoles is None:
            position_dipoles = attr.get('position_dipoles')
        automatic = position_dipoles is None
        if automatic:
            # internal projections of a QE run: the PAO radial tables of the basis are at hand
            dipoles_enabled = bool(arrays.get('atomic_basis')) and attr.get('dft', 'QE') == 'QE'
        else:
            dipoles_enabled = bool(position_dipoles)
        if dipoles_enabled:
            if 'velkp_bare' not in arrays:
                # the bare group velocities for the adaptive smearing (see above)
                do_momentum(self.data_controller)
                nb = arrays['pksp'].shape[2]
                bdiag = np.arange(nb)
                arrays['velkp_bare'] = np.ascontiguousarray(arrays['pksp'][:, :, bdiag, bdiag, :])
            applied = self.position_dipole_correction(
                level=position_dipole_level, strict=not automatic
            )
            attr['velocity_dipoles'] = bool(applied)
            if automatic and applied and self.rank == 0 and attr.get('verbose'):
                print(
                    'Position dipoles added to the velocity (internal projections; '
                    'gradient_and_momenta(position_dipoles=False) switches them off)'
                )

        ### DEV: Proposed to remove this and calculate pksp or velkp when required
        # Compute the momentum operator p_n,m(k) (and kinetic energy operator)
        do_momentum(self.data_controller)
        self.report_module_time('Momenta')

    @sparse_override
    def position_dipole_correction(
        self,
        *,
        level: str = 'full',
        q_max: float = 20.0,
        n_q: int = 600,
        pao_tol: float = 1.0e-3,
        inject: bool = True,
        strict: bool = True,
    ) -> bool:
        r"""Position dipoles of the PAO orbitals in the velocity operator.

        Builds :math:`\mathbf d(\mathbf k)` of the Löwdin-orthonormal PAO basis
        (:mod:`PAOFLOW.hamiltonian.position_dipoles`) on the FFT k-grid and adds
        :math:`-\,i[H(\mathbf k), \mathbf d(\mathbf k)]` to ``arrays['dHksp']``
        (which is minus the velocity), so that the momenta of
        :meth:`gradient_and_momenta` and everything built on them
        (:meth:`dielectric_tensor`, :meth:`anomalous_Hall`, :meth:`spin_Hall`, ...)
        carry the full commutator :math:`i[H, \mathbf r]` instead of the
        orbital-centre approximation.  Scalar-relativistic, ad-hoc spin-orbit and
        fully relativistic ``(j, m_j)`` bases are handled
        (:func:`~PAOFLOW.hamiltonian.position_dipoles.position_dipoles_on_grid`).

        Parameters
        ----------
        level : {'full', 'intra-atomic'}, optional
            Löwdin-orthogonalised basis (default) or on-site blocks only.
        q_max, n_q, pao_tol : optional
            Radial-table parameters.
        inject : bool, optional
            ``False`` only builds the tables (``'_PD_tables'``) without touching ``dHksp``.
        strict : bool, optional
            ``True`` (default): a failure is reported and raised (``abort_on_exception``).
            ``False`` (the automatic default of :meth:`gradient_and_momenta`): a failure on any
            rank prints a warning and leaves ``dHksp`` unchanged on every rank.

        Returns
        -------
        bool
            Whether the dipoles were built (and injected). Modifies ``arrays['dHksp']`` in
            place; caches the tables under ``'_PD_tables'`` / ``'_PD_on_site'`` and the PAO
            catalog under ``'_NL_pao_catalog'``. When injected, also stores the table
            parameters (``'_PD_params'``, from which the geometric terms rebuild
            :math:`\mathbf d(\mathbf k)` and its curl for the derivative form, see
            :meth:`gradient_and_momenta`) and sets ``attr['velocity_dipoles']``.

        Notes
        -----
        The PAO Hamiltonian already contains the non-local pseudopotential, so
        with the dipoles the commutator is complete (Si: 0.99--1.01 of the exact
        plane-wave :math:`\varepsilon`).  The former non-local correction, which
        double counted it (0.87 with both terms), was removed in October 2026.

        Sparse run: supported at the base cell (the tables describe the atoms of the DFT
        run); the term is added per k-point to the ``dH/dk`` of the interband properties of
        the mesh passes. The path properties keep the bare gradient, as in the dense pipeline.
        """
        import numpy as np

        from .hamiltonian.position_dipoles import (
            drop_position_dipole_geometry,
            inject_dipole_velocity_into_dHksp,
            position_dipoles_on_grid,
        )

        arry, attr = self.data_controller.data_dicts()
        drop_position_dipole_geometry(arry)
        try:
            if 'E_k' not in arry or 'v_k' not in arry:
                raise RuntimeError('position_dipole_correction needs pao_eigh before it.')

            def _build(kgrid_slice):
                return position_dipoles_on_grid(
                    self.data_controller,
                    kgrid_slice,
                    level=level,
                    q_max=q_max,
                    n_q=n_q,
                    pao_tol=pao_tol,
                )

            from .utils.communication import scatter_full_indices

            if attr.get('mpisize', 1) > 1:
                # every rank builds the dipoles of the k-points it holds in the scatter_full layout
                # of the k-distributed arrays: no gather of the nk x 3 x nawf^2 array on one rank
                kgrid = np.asarray(arry['kgrid'])
                mine = scatter_full_indices(kgrid.shape[1], attr['npool'], self.size, self.rank)
                local = np.ascontiguousarray(_build(kgrid[:, mine]))
            else:
                local = _build(arry['kgrid'])
            n = arry['dHksp'].shape[2]
            if inject and local.shape[1:] != (3, n, n):
                raise ValueError(
                    'the dipoles of the PAO basis (%d orbitals) do not match dHksp (%d)'
                    % (local.shape[-1], n)
                )

            failure = None
        except Exception as e:
            if strict:
                self.report_exception('position_dipole_correction')
                if attr.get('abort_on_exception', True):
                    raise e
                return False
            failure = e
        if not strict:
            from mpi4py import MPI

            if self.comm.allreduce(failure is not None, op=MPI.LOR):
                if self.rank == 0:
                    print(
                        'Warning: position dipoles skipped (%s); the velocity keeps the '
                        'orbital-centre approximation' % (failure or 'failed on another rank')
                    )
                return False
        try:
            if inject:
                inject_dipole_velocity_into_dHksp(arry['dHksp'], arry['E_k'], arry['v_k'], local)
                # the derivative form of the geometric terms rebuilds d(k) with these tables
                arry['_PD_params'] = dict(level=level, q_max=q_max, n_q=n_q, pao_tol=pao_tol)
                attr['velocity_dipoles'] = True
        except Exception as e:
            self.report_exception('position_dipole_correction')
            if attr.get('abort_on_exception', True):
                raise e
            return False

        self.report_module_time('Position dipoles')
        return True

    @sparse_override
    def adaptive_smearing(
        self,
        smearing: str = 'gauss',
        afac: float | None = None,
        min_width: float | None = None,
        max_width: float | None = None,
    ) -> None:
        """
        Calculate the Adaptive Smearing parameters
        Populates DataController with 'deltakp' and 'deltakp2'

        Arguments:
            smearing (str): Smearing type (m-p and gauss)
            afac   (float): Smearing control. Small values (<0.01) are equivalent to no smearing
            min_width (float): Lower bound of the widths in eV (None, the default: no floor). The
                Yates widths vanish at the band extrema and are tiny on flat bands; a state
                narrower than the energy grid of a later dos(), doping() or transport() call drops
                out of the sums, so a floor at or above that grid spacing restores the count
            max_width (float): Upper bound of the widths in eV (None, the default: no cap)

        Returns:
            None
        """
        from .spectrum.do_adaptive_smearing import do_adaptive_smearing

        arrays, attr = self.data_controller.data_dicts()

        attr['smearing'] = smearing
        if smearing != 'gauss' and smearing != 'm-p':
            raise ValueError(
                "Smearing type %s not supported.\nSmearing types are 'gauss' and 'm-p'"
                % str(smearing)
            )
        try:
            do_adaptive_smearing(
                self.data_controller, smearing, afac, min_width=min_width, max_width=max_width
            )
        except Exception as e:
            self.report_exception('adaptive_smearing')
            if attr['abort_on_exception']:
                raise e
        self.report_module_time('Adaptive Smearing')

    @sparse_override
    def dos(
        self,
        do_dos: bool = True,
        do_pdos: bool = True,
        delta: float = 0.01,
        emin: float = -10.0,
        emax: float = 2.0,
        ne: int = 1000,
        pdos_method: str = 'atomic',
        radii: dict | None = None,
        l_max: int = 4,
    ) -> None:
        r"""Density of states and projected density of states.

        With adaptive smearing (``adaptive_smearing``) the widths are the adaptive ones,
        otherwise a Gaussian of width ``delta``.

        Parameters
        ----------
        do_dos : bool, optional
            Write the density of states, ``dos_<spin>.dat`` (``dosdk`` with adaptive widths).
        do_pdos : bool, optional
            Write the projected density of states.
        delta : float, optional
            Gaussian width (eV) without adaptive smearing.
        emin, emax : float, optional
            Energy range (eV); ``emax`` is clipped to the shift of the non-projectable states.
        ne : int, optional
            Number of energies in ``[emin, emax]``.
        pdos_method : {'atomic', 'sphere'}, optional
            ``'atomic'``: the weight of every Löwdin orbital, ``<atom>_<orbital>_pdos_<spin>.dat``
            and ``pdos_sum_<spin>.dat``. ``'sphere'``: the charge of the states inside a sphere
            about every atom, resolved by angular momentum ``l``, as in all-electron codes:
            ``<atom>_<l>_sphere_pdos_<spin>.dat``, ``interstitial_sphere_pdos_<spin>.dat`` (the
            rest, outside the spheres and ``l > l_max`` inside) and ``sphere_pdos_sum_<spin>.dat``
            (``pdosdk`` in the names with adaptive widths). It does not depend on the basis; the
            atomic weights do, with diffuse shells (Notes).
        radii : dict, optional
            ``{species: radius}`` in bohr for ``pdos_method='sphere'``. The species not given
            take the touching spheres that split every bond where the densities of the free atoms
            cross (as ``orbital_operator``); the spheres do not overlap. Rank 0 prints the
            electrons of the occupied states in every sphere, by ``l``, and in the interstitial.
        l_max : int, optional
            Largest ``l`` of the sphere PDOS (0 to 7).

        Returns
        -------
        None

        Raises
        ------
        ValueError
            For a ``pdos_method`` other than ``'atomic'`` and ``'sphere'``.

        Notes
        -----
        The atomic PDOS of state :math:`n\mathbf k` on orbital :math:`i` is :math:`|v_{in}|^2`,
        its weight on the Löwdin orbital. With diffuse shells the Löwdin orbitals share the
        overlap charge of the bonds: in Si with an spd basis the 3D orbitals take 27% of the
        valence norm, against 2% of d character inside the spheres
        (``validation/orbital_sphere_operator_2026-12-15``). The sphere PDOS projects the states
        themselves,

        .. math::

            g_{al}(E) = \frac{1}{N_k}\sum_{n\mathbf k} \sum_{M}\int_0^{R_a} r^2 dr\,
                |\psi_{n\mathbf k; a,lM}(r)|^2\,\delta(E - \varepsilon_{n\mathbf k}),

        from the one-centre expansions of the orbitals about every atom
        (:mod:`~PAOFLOW.spectrum.sphere_pdos`; PAW adds the one-centre charge of the partial
        waves). It needs the radial tables of the PAO basis (internal projections or the UPF
        orbitals) and the cell of the DFT run (no ``doubling_Hamiltonian``); ultrasoft data
        without all-electron partial waves and fully relativistic PAW runs raise.
        Sparse: supported; the sphere PDOS builds :math:`S(\mathbf k)^{-1/2}` per k-point,
        within ``dense_n_max``.
        """
        from .spectrum.sphere_pdos import PDOS_METHODS

        if pdos_method not in PDOS_METHODS:
            raise ValueError(f'pdos_method must be one of {PDOS_METHODS}, got {pdos_method!r}')
        arrays, attr = self.data_controller.data_dicts()

        if 'smearing' not in attr:
            attr['smearing'] = None

        try:
            if do_pdos and pdos_method == 'sphere':
                from .spectrum.sphere_pdos import write_sphere_pdos

                write_sphere_pdos(
                    self.data_controller, emin, emax, ne, delta, radii=radii, l_max=l_max
                )
                do_pdos = False
            if attr['smearing'] is None:
                if do_dos:
                    from .spectrum.do_dos import do_dos

                    do_dos(self.data_controller, emin, emax, ne, delta)
                if do_pdos:
                    from .spectrum.do_pdos import do_pdos

                    do_pdos(self.data_controller, emin, emax, ne, delta)
            else:
                if 'deltakp' not in arrays:
                    if do_dos:
                        from .spectrum.do_dos import do_dos

                        do_dos(self.data_controller, emin, emax, ne, delta)
                    if do_pdos:
                        from .spectrum.do_pdos import do_pdos

                        do_pdos(self.data_controller, emin, emax, ne, delta)
                else:
                    if do_dos:
                        from .spectrum.do_dos import do_dos_adaptive

                        do_dos_adaptive(self.data_controller, emin, emax, ne)
                    if do_pdos:
                        from .spectrum.do_pdos import do_pdos_adaptive

                        do_pdos_adaptive(self.data_controller, emin, emax, ne)
        except Exception as e:
            self.report_exception('dos')
            if attr['abort_on_exception']:
                raise e

        mname = 'DoS%s' % (
            '' if attr['smearing'] is None or 'deltakp' not in arrays else ' (Adaptive Smearing)'
        )
        self.report_module_time(mname)

    @sparse_override
    def density(self, nr1=48, nr2=48, nr3=48):
        """
        Calculate the Electron Density in real space

        Arguments:
            nr1,nr2,nr3: real space grid

        Returns:
            None
        """
        from .hamiltonian.do_real_space import do_density

        do_density(self.data_controller, nr1, nr2, nr3)

        self.report_module_time('Density')

    def trim_non_projectable_bands(self):
        arrays, attributes = self.data_controller.data_dicts()

        bnd = attributes['nawf'] = attributes['bnd']

        arrays['E_k'] = arrays['E_k'][:, :bnd]
        arrays['pksp'] = arrays['pksp'][:, :, :bnd, :bnd]
        if 'deltakp' in arrays:
            arrays['deltakp'] = arrays['deltakp'][:, :bnd]
            arrays['deltakp2'] = arrays['deltakp2'][:, :bnd]

    @sparse_override
    def fermi_surface(self, fermi_up=1.0, fermi_dw=-1.0):
        """
        Calculate the Fermi Surface

        Arguments:
            fermi_up (float): The upper limit of the occupied energy range
            fermi_dw (float): The lower limit of the occupied energy range

        Returns:
            None
        """
        from .topology.do_fermisurf import do_fermisurf

        attr = self.data_controller.data_attributes

        # Use THIS routine's own energy window. (Previously guarded by
        # `if 'fermi_up' not in attr`, which meant the first module called in a
        # session locked fermi_up/fermi_dw in the shared attr dict and every later
        # module silently inherited it -- e.g. orbital_texture before orbital_Hall
        # changed the Hall bxsf window. Set unconditionally so each call is honoured.)
        attr['fermi_up'] = fermi_up
        attr['fermi_dw'] = fermi_dw

        try:
            do_fermisurf(self.data_controller)
        except Exception as e:
            self.report_exception('fermi_surface')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Fermi Surface')

    @sparse_shared
    def pyskeaf(
        self,
        fermi_energy=0.0,
        num_interpolation=100,
        b_field='non_principal',
        azimuthal=0.0,
        polar=0.0,
        num_angles=1,
        minimum_frequency=0.0,
        frequency_tolerance=0.01,
        orbit_tolerance=0.05,
        allow_wall_orbits=True,
        bands='all',
        verbose=False,
        n_jobs=1,
        angle_timeout=None,
        **unknown_options,
    ):
        """Calculate quantum-oscillation frequencies with pyskeaf.

        Use single-band, SKEAF-compatible BXSF files created by
        :meth:`fermi_surface`, or initialize PAOFLOW with only ``outputdir``
        when existing BXSF files are already present there. Custom files may
        be selected by their extensionless names.

        Parameters
        ----------
        fermi_energy : float, tuple of float, or list of float, default 0.0
            Fermi energy in eV. A scalar runs one energy. A Python tuple or
            list supplies the explicit energies to scan. Values are converted
            to Rydberg internally.
        num_interpolation : int, default 100
            Number of interpolated points per reciprocal-cell side.
        b_field : {'b1', 'b2', 'b3', 'non_principal', 'rotation'}
            Magnetic-field direction. Two-element ``azimuthal`` and ``polar``
            values automatically select ``'rotation'``.
        azimuthal, polar : float or pair of float
            Azimuthal (theta) and polar (phi) angles in degrees. Scalars
            select one orientation; pairs define the endpoints of a rotation.
        num_angles : int, default 1
            Number of equally spaced orientations in a rotation. Scalar
            angles always imply one orientation.
        minimum_frequency : float, default 0.0
            Minimum reported extremal frequency in kT.
        frequency_tolerance : float, default 0.01
            Maximum fractional frequency difference used when averaging.
        orbit_tolerance : float, default 0.05
            Maximum fractional reciprocal-cell distance used when averaging.
        allow_wall_orbits : bool, default True
            Include extrema close to supercell walls.
        bands : 'all', int, str, or sequence, default 'all'
            ``'all'`` selects every ``Fermi_surf_band_*.bxsf`` file. Integers
            select standard PAOFLOW band suffixes. Strings select custom BXSF
            stems, with the ``.bxsf`` extension optional.
        verbose : bool, default False
            Also write short, long, and orbit-outline diagnostic files. The
            physical ``qo_EF_<energy>_freqvsangle_*.out`` files are always
            written.
        n_jobs : int, default 1
            Number of parallel worker processes used for the angle sweep.
            Ignored under MPI, which distributes angles across ranks instead.
            Capped at the available cores otherwise.
        angle_timeout : float or None, default None
            Seconds allowed for any single angle when ``n_jobs`` exceeds 1.
            ``None`` waits indefinitely. Set it above the expected per-angle
            runtime to turn a stalled worker into a ``TimeoutError`` instead of
            an unbounded hang.

        Returns
        -------
        list of PAOFLOW.pyskeaf.runner.BXSFRun
            Per-energy, per-band calculation or skip results, ordered first by
            Fermi energy and then by the selected bands.
        """
        import math
        from numbers import Integral, Real
        from pathlib import Path

        from .pyskeaf.config import RYDBERG_IN_EV, SkeafConfig
        from .pyskeaf.results import fermi_energy_filename_token
        from .pyskeaf.runner import run_paoflow_bxsf_files

        attr = self.data_controller.data_attributes

        usage = (
            'Correct PAOFLOW.pyskeaf() format:\n'
            '  paoflow.pyskeaf(\n'
            '      fermi_energy=0.0,  # eV; or explicit values as '
            '(-0.01, 0.0, 0.2, 1.0) or [-0.01, 0.0, 0.2, 1.0]\n'
            '      num_interpolation=100,  # integer >= 2\n'
            "      b_field='non_principal',  # 'b1', 'b2', 'b3', "
            "'non_principal', or 'rotation'\n"
            '      azimuthal=0.0,  # degrees; scalar or two-value pair\n'
            '      polar=0.0,  # degrees; scalar or two-value pair\n'
            '      num_angles=1,  # integer; >= 2 for a rotation\n'
            '      minimum_frequency=0.0,  # kT; nonnegative\n'
            '      frequency_tolerance=0.01,  # positive\n'
            '      orbit_tolerance=0.05,  # positive\n'
            '      allow_wall_orbits=True,  # bool\n'
            "      bands='all',  # or 1, 'custom_name', or "
            "(1, 8, 'custom_name')\n"
            '      verbose=False,  # bool\n'
            '      n_jobs=1,  # parallel workers for the angle sweep\n'
            '      angle_timeout=None,  # seconds per angle, or None\n'
            '  )\n'
            'For rotation, provide two values for both azimuthal and polar; '
            "b_field is then set to 'rotation' automatically. BXSF filename "
            'extensions are optional in bands.'
        )

        def _input_error(exception_type, message):
            return exception_type(f'{message}\n\n{usage}')

        if unknown_options:
            names = ', '.join(sorted(unknown_options))
            raise _input_error(
                TypeError,
                f'Unknown pyskeaf option(s): {names}.',
            )

        def _real(value, name):
            if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
                raise _input_error(TypeError, f'{name} must be a real number.')
            result = float(value)
            if not math.isfinite(result):
                raise _input_error(ValueError, f'{name} must be finite.')
            return result

        def _fermi_energy_values(value):
            if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
                values = (_real(value, 'fermi_energy'),)
            elif isinstance(value, (tuple, list)):
                values = tuple(
                    _real(item, f'fermi_energy[{index}]') for index, item in enumerate(value)
                )
            else:
                raise _input_error(
                    TypeError,
                    'fermi_energy must be a real number or an explicit Python '
                    'tuple/list of real numbers.',
                )
            if not values:
                raise _input_error(
                    ValueError,
                    'fermi_energy must contain at least one value.',
                )
            tokens = [fermi_energy_filename_token(item) for item in values]
            if len(tokens) != len(set(tokens)):
                raise _input_error(
                    ValueError,
                    'fermi_energy values must produce distinct output filename values.',
                )
            return values

        def _real_values(value, name):
            if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
                return (_real(value, name),)
            try:
                values = tuple(value)
            except TypeError as error:
                raise _input_error(
                    TypeError,
                    f'{name} must be a real number or a pair of real numbers.',
                ) from error
            if len(values) != 2 or any(
                not isinstance(item, Real) or isinstance(item, (bool, np.bool_)) for item in values
            ):
                raise _input_error(
                    TypeError,
                    f'{name} must be a real number or a pair of real numbers.',
                )
            return tuple(_real(item, name) for item in values)

        azimuthal_values = _real_values(azimuthal, 'azimuthal')
        polar_values = _real_values(polar, 'polar')
        if len(azimuthal_values) != len(polar_values):
            raise _input_error(
                ValueError,
                'azimuthal and polar must both be scalars or both be two-element pairs.',
            )

        if not isinstance(num_interpolation, Integral) or isinstance(
            num_interpolation, (bool, np.bool_)
        ):
            raise _input_error(TypeError, 'num_interpolation must be an integer.')
        if num_interpolation < 2:
            raise _input_error(ValueError, 'num_interpolation must be at least 2.')
        if not isinstance(num_angles, Integral) or isinstance(num_angles, (bool, np.bool_)):
            raise _input_error(TypeError, 'num_angles must be an integer.')
        if not isinstance(allow_wall_orbits, (bool, np.bool_)):
            raise _input_error(TypeError, 'allow_wall_orbits must be True or False.')
        if not isinstance(verbose, (bool, np.bool_)):
            raise _input_error(TypeError, 'verbose must be True or False.')
        if angle_timeout is not None:
            angle_timeout = _real(angle_timeout, 'angle_timeout')
            if angle_timeout <= 0.0:
                raise _input_error(ValueError, 'angle_timeout must be positive or None.')

        fermi_energies = _fermi_energy_values(fermi_energy)
        minimum_frequency = _real(minimum_frequency, 'minimum_frequency')
        frequency_tolerance = _real(frequency_tolerance, 'frequency_tolerance')
        orbit_tolerance = _real(orbit_tolerance, 'orbit_tolerance')
        if minimum_frequency < 0.0:
            raise _input_error(ValueError, 'minimum_frequency cannot be negative.')
        if frequency_tolerance <= 0.0:
            raise _input_error(ValueError, 'frequency_tolerance must be positive.')
        if orbit_tolerance <= 0.0:
            raise _input_error(ValueError, 'orbit_tolerance must be positive.')

        field_map = {
            'b1': 'a',
            'b2': 'b',
            'b3': 'c',
            'non_principal': 'n',
            'rotation': 'r',
        }
        field_name = str(b_field).lower()
        if field_name not in field_map:
            raise _input_error(
                ValueError,
                f'b_field must be one of {tuple(field_map)}, got {b_field!r}.',
            )

        rotating = len(azimuthal_values) == 2
        if rotating:
            field_name = 'rotation'
            if num_angles < 2:
                raise _input_error(
                    ValueError,
                    'num_angles must be at least 2 for a rotation calculation.',
                )
        else:
            if field_name == 'rotation':
                raise _input_error(
                    ValueError,
                    "b_field='rotation' requires two-element azimuthal and polar values.",
                )
            num_angles = 1

        config_options = dict(
            numint=int(num_interpolation),
            theta=math.radians(azimuthal_values[0]),
            phi=math.radians(polar_values[0]),
            hvd=field_map[field_name],
            min_extfreq=minimum_frequency,
            freq_same_frac=frequency_tolerance,
            avg_same_frac=orbit_tolerance,
            allow_ext_near_walls=allow_wall_orbits,
            theta_start=math.radians(azimuthal_values[0]),
            theta_end=math.radians(azimuthal_values[-1]),
            phi_start=math.radians(polar_values[0]),
            phi_end=math.radians(polar_values[-1]),
            num_rots=int(num_angles),
            n_jobs=n_jobs,
            angle_timeout=angle_timeout,
        )

        output_path = Path(attr['opath'])

        def _standard_band_number(path):
            stem = path.stem
            prefix = 'Fermi_surf_band_'
            suffix = stem[len(prefix) :] if stem.startswith(prefix) else ''
            return (0, int(suffix)) if suffix.isdigit() else (1, stem)

        if isinstance(bands, str) and bands.lower() == 'all':
            paths = sorted(output_path.glob('Fermi_surf_band_*.bxsf'), key=_standard_band_number)
            filenames = [path.name for path in paths]
        else:
            selections = bands if isinstance(bands, (list, tuple, set)) else (bands,)
            filenames = []
            for selection in selections:
                if isinstance(selection, Integral) and not isinstance(selection, (bool, np.bool_)):
                    if selection < 1:
                        raise _input_error(
                            ValueError,
                            'PAOFLOW band numbers must be positive integers.',
                        )
                    filename = f'Fermi_surf_band_{int(selection)}.bxsf'
                elif isinstance(selection, (str, Path)):
                    selected_path = Path(selection)
                    filename = (
                        selected_path.name
                        if selected_path.suffix.lower() == '.bxsf'
                        else f'{selected_path.name}.bxsf'
                    )
                else:
                    raise _input_error(
                        TypeError,
                        'Each bands entry must be an integer or a BXSF filename stem.',
                    )
                filenames.append(filename)

        if not filenames:
            raise FileNotFoundError(
                'No Fermi_surf_band_*.bxsf files found in PAOFLOW output directory '
                f'{output_path}. '
                'Run paoflow.fermi_surface() first or select custom BXSF files.'
            )
        if len(filenames) != len(set(filenames)):
            raise _input_error(ValueError, 'bands contains duplicate BXSF selections.')

        def report_progress(item, fermi_energy_ev):
            if self.rank != 0:
                return
            message = 'calculated' if item.calculated else f'skipped - {item.skipped_reason}'
            print(
                f'{item.path.name} at Fermi energy {fermi_energy_ev:.6f} eV: {message}',
                flush=True,
            )

        results = []
        try:
            for fermi_energy_ev in fermi_energies:
                config = SkeafConfig(
                    fermi_energy=fermi_energy_ev / RYDBERG_IN_EV,
                    **config_options,
                )
                energy_results = run_paoflow_bxsf_files(
                    config,
                    input_dir=output_path,
                    filenames=filenames,
                    output_dir=output_path,
                    write_auxiliary_files=verbose,
                    progress_callback=lambda item, energy=fermi_energy_ev: report_progress(
                        item, energy
                    ),
                )
                results.extend(energy_results)
        except Exception as error:
            self.report_exception('pyskeaf')
            if attr['abort_on_exception']:
                raise error

        self.report_module_time('Quantum Oscillations')
        return results

    @sparse_override
    def spin_texture(self, fermi_up=1.0, fermi_dw=-1.0):
        """
        Calculate the Spin Texture

        Arguments:
            fermi_up (float): The upper limit of the occupied energy range
            fermi_dw (float): The lower limit of the occupied energy range

        Returns:
            None
        """
        from .topology.do_spin_texture import do_spin_texture

        arry, attr = self.data_controller.data_dicts()

        # Use THIS routine's own energy window. (Previously guarded by
        # `if 'fermi_up' not in attr`, which meant the first module called in a
        # session locked fermi_up/fermi_dw in the shared attr dict and every later
        # module silently inherited it -- e.g. orbital_texture before orbital_Hall
        # changed the Hall bxsf window. Set unconditionally so each call is honoured.)
        attr['fermi_up'] = fermi_up
        attr['fermi_dw'] = fermi_dw

        try:
            if attr['nspin'] == 1:
                if 'Sj' not in arry:
                    self.spin_operator()
                do_spin_texture(self.data_controller)
                self.report_module_time('Spin Texture')
            else:
                if self.rank == 0:
                    print('Cannot compute spin texture with nspin=2')
        except Exception as e:
            self.report_exception('spin_texture')
            if attr['abort_on_exception']:
                raise e

        self.comm.Barrier()

    @sparse_override
    def berry_curvature(self, spin_Hall=False, orbital_Hall=False, spol=None, ipol=None, jpol=None):
        """
        Calculate the Berry Curvature along the k-path 'kq'

        Arguments:
            curvature (string) : A string with the Hall effect to be calculated. Charge, spin or orbital.
            spol (int): Spin polarization
            ipol (int): In plane dimension 1
            jpol (int): In plane dimension 2

        Returns:
            None
        """

        from .topology.do_berry_curvature import do_berry_curvature
        # velocity, momentum and charge, spin or orbital Berry curvature and
        # curvature operators along the path in the IBZ from do_topology_calc

        arrays, attr = self.data_controller.data_dicts()

        attr['spol'] = spol
        attr['ipol'] = ipol
        attr['jpol'] = jpol

        if attr['spol'] is None or attr['ipol'] is None or attr['jpol'] is None:
            if self.rank == 0:
                print("Must specify 'spol', 'ipol', and 'jpol'")
            quit()

        if spin_Hall == True:
            attr['curvature'] = 'Spin'
            if 'Sj' not in arrays:
                self.spin_operator(adhoc_SO=attr['adhoc_SO'])
            arrays['Oj'] = arrays['Sj']
            try:
                do_berry_curvature(self.data_controller)
            except Exception as e:
                self.report_exception(attr['curvature'] + ' Berry curvature')
                if attr['abort_on_exception']:
                    raise e

        if orbital_Hall == True:
            from .hamiltonian.sphere_angular_momentum import require_atomic_orbital_operator

            require_atomic_orbital_operator(attr, 'berry_curvature(orbital_Hall=True)')
            attr['curvature'] = 'Orbital'
            if 'Lj' not in arrays:
                self.orbital_operator(adhoc_SO=attr['adhoc_SO'])
            arrays['Oj'] = arrays['Lj']
            try:
                do_berry_curvature(self.data_controller)
            except Exception as e:
                self.report_exception(attr['curvature'] + ' Berry curvature')
                if attr['abort_on_exception']:
                    raise e

        self.report_module_time(attr['curvature'] + ' Berry Curvature')

        del arrays['R']
        del arrays['idx']
        del arrays['Rfft']
        del arrays['R_wght']

    @sparse_override
    def spin_Hall(
        self,
        twoD=False,
        do_ac=False,
        emin=-1.0,
        emax=1.0,
        ne=501,
        delta=0.05,
        fermi_up=1.0,
        fermi_dw=-1.0,
        s_tensor=None,
        shc_proj=None,
    ):
        """
        Calculate the Spin Hall Conductivity
          Currently this module does not possess the "spin_orbit" capability of do_topology, because I(Frank) do not know what this modification entails.
          Thus, do_spin_orbit defaults to False here. If anybody needs the spin_orbit capability here, please contact me and we'll sort it out.
          With pao_hamiltonian(filtered_states='window') the spin current is
          J_W = (S P_W v + v P_W S) / 2 and the sums (DC and AC) stop at the window top.

        Arguments:
            twoD (bool): True to output in 2D units of Ohm^-1, neglecting the sample height in the z direction
            do_ac (bool): True to calculate the Spic Circular Dichroism
            emin (float): The minimum energy in the range
            emax (float): The maximum energy in the range
            ne (float): The number of energy increments
            delta (float) : small imaginary part added to the eigenvalue difference
            fermi_up (float): The upper limit of the occupied energy range
            fermi_dw (float): The lower limit of the occupied energy range
            s_tensor (list): List of tensor elements to calculate (e.g. To calculate xxx and zxy use [[0,0,0],[0,1,2]])
            shc_proj (list of int): atoms (0-based, in the order of the save) whose orbitals the spin
                current operator is projected on, (P j_s + j_s P) / 2: the contribution of a layer
                or a site; None gives the whole cell

        Returns:
            None
        """
        from .projection.projection_operator import (
            do_projection_operator,
            orbital_array,
        )
        from .response.do_Hall import do_spin_Hall, hall_settings

        arrays, attr = self.data_controller.data_dicts()
        hall_settings(
            self.data_controller, 's_tensor', s_tensor, emin, emax, ne, delta, fermi_up, fermi_dw
        )

        if shc_proj is not None:
            arrays['shc_proj'] = np.array(shc_proj)

        if 'Sj' not in arrays:
            self.spin_operator(adhoc_SO=attr['adhoc_SO'])

        try:
            if shc_proj == None:
                P = np.eye(attr['nawf'])
                do_spin_Hall(self.data_controller, twoD, do_ac, P)
            else:
                if 'naw' not in arrays:
                    arrays['naw'] = orbital_array(self.data_controller)
                P = do_projection_operator(self.data_controller, arrays['shc_proj'])
                do_spin_Hall(self.data_controller, twoD, do_ac, P)

        except Exception as e:
            self.report_exception('spin_Hall')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Spin Hall Conductivity')

    @sparse_override
    def orbital_texture(self, fermi_up=1.0, fermi_dw=-1.0):
        """
        Calculate the Orbital Texture

        Arguments:
            fermi_up (float): The upper limit of the occupied energy range
            fermi_dw (float): The lower limit of the occupied energy range

        Returns:
            None
        """
        from .topology.do_orbital_texture import do_orbital_texture

        arry, attr = self.data_controller.data_dicts()

        # Use THIS routine's own energy window. (Previously guarded by
        # `if 'fermi_up' not in attr`, which meant the first module called in a
        # session locked fermi_up/fermi_dw in the shared attr dict and every later
        # module silently inherited it -- e.g. orbital_texture before orbital_Hall
        # changed the Hall bxsf window. Set unconditionally so each call is honoured.)
        attr['fermi_up'] = fermi_up
        attr['fermi_dw'] = fermi_dw
        from .hamiltonian.sphere_angular_momentum import require_atomic_orbital_operator

        require_atomic_orbital_operator(attr, 'orbital_texture')

        try:
            if attr['nspin'] == 1:
                if 'Lj' not in arry:
                    self.orbital_operator()
                do_orbital_texture(self.data_controller)
                self.report_module_time('Orbital Texture')
            else:
                if self.rank == 0:
                    print('Cannot compute orbital texture with nspin=2')
        except Exception as e:
            self.report_exception('orbital_texture')
            if attr['abort_on_exception']:
                raise e

        self.comm.Barrier()

    @sparse_override
    def orbital_Hall(
        self,
        twoD=False,
        do_ac=False,
        emin=-1.0,
        emax=1.0,
        ne=501,
        delta=0.05,
        fermi_up=1.0,
        fermi_dw=-1.0,
        o_tensor=None,
        ohc_proj=None,
    ):
        """
        Calculate the Orbital Hall Conductivity

        With pao_hamiltonian(filtered_states='window') the orbital current is
        J_W = (L P_W v + v P_W L) / 2 and the sums (DC and AC) stop at the window top.

        Arguments:
            twoD (bool): True to output in 2D units of Ohm^-1, neglecting the sample height in the z direction
            do_ac (bool): True to calculate the Orbital Circular Dichroism
            emin (float): The minimum energy in the range
            emax (float): The maximum energy in the range
            ne (float): The number of energy increments
            delta (float) : small imaginary part added to the eigenvalue difference
            fermi_up (float): The upper limit of the occupied energy range
            fermi_dw (float): The lower limit of the occupied energy range
            o_tensor (list): List of tensor elements to calculate (e.g. To calculate xxx and zxy use [[0,0,0],[0,1,2]])

        Returns:
            None
        """

        from .projection.projection_operator import (
            do_projection_operator,
            orbital_array,
        )
        from .response.do_Hall import do_orbital_Hall, hall_settings

        arrays, attr = self.data_controller.data_dicts()
        hall_settings(
            self.data_controller, 'o_tensor', o_tensor, emin, emax, ne, delta, fermi_up, fermi_dw
        )

        if ohc_proj is not None:
            arrays['ohc_proj'] = np.array(ohc_proj)

        if 'Lj' not in arrays:
            self.orbital_operator(adhoc_SO=attr['adhoc_SO'])

        try:
            if ohc_proj == None:
                P = np.eye(attr['nawf'])
                do_orbital_Hall(self.data_controller, twoD, do_ac, P)
            else:
                if 'naw' not in arrays:
                    arrays['naw'] = orbital_array(self.data_controller)
                P = do_projection_operator(self.data_controller, arrays['ohc_proj'])
                do_orbital_Hall(self.data_controller, twoD, do_ac, P)

        except Exception as e:
            self.report_exception('orbital_Hall')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Orbital Hall Conductivity')

    @sparse_override
    def conductivity(self, delta=0.01, emin=-10.0, emax=2.0, ne=1000, cond_tensor=None):
        from .response.do_conductivity import do_conductivity

        arrays, attr = self.data_controller.data_dicts()

        if cond_tensor is not None:
            arrays['cond_tensor'] = np.array(cond_tensor)

        for i in range(arrays['cond_tensor'].shape[0]):
            ipol = arrays['cond_tensor'][i, 0]
            jpol = arrays['cond_tensor'][i, 1]

            do_conductivity(self.data_controller, emin, emax, ne, delta, ipol, jpol)

        self.report_module_time('Conductivity')

    @sparse_override
    def rashba_edelstein(
        self,
        emin=-2,
        emax=2,
        ne=500,
        delta=0.05,
        temps=0.0,
        reg=1e-30,
        twoD=False,
        lt=1.0,
        st=1.0,
        write_to_file=True,
        intra_band=False,
        spin=True,
        orbital=False,
        ree_tensor=None,
        ree_proj=None,
    ):
        """
        Calculate the Rashba-Edelstein tensor

        Arguments:
            emin (float): The minimum energy in the range
            emax (float): The maximum energy in the range
            ne (float): The number of energy increments in [emin,emax]
            delta (float) : small imaginary part added to the eigenvalue difference
            temps (float): Smearing temperature in eV
            reg (float): The regularization number that is applicable only for materials with band gap (in the order of 1e-30)
            twoD (bool): set True for two dimnesional materials
            lt (float): The lattice height of the twoD structure (in cm)
            st (float): The structure 'effectivce' thickness of the twoD structure (in cm)
            write_to_file (bool): Set True to write tensors to file
            intra_band (bool): Set True to calculate intra-band contributions
            spin (bool): Set True to include spin in the calculation. If True, 'Sj' will be calculated if not already present in the DataController
            orbital (bool): Set True to include orbital contributions in the calculation. If True, 'L' will be calculated if not already present in the DataController
            ree_tensor (list): List of tensor elements to calculate (e.g. To calculate xxx and zxy use [[0,0,0],[0,1,2]])

        Returns:
            None
        """
        from .projection.projection_operator import (
            do_projection_operator,
            orbital_array,
        )
        from .response.do_rashba_edelstein import do_rashba_edelstein, do_rashba_edelstein_intra

        arrays, attr = self.data_controller.data_dicts()

        # expose the unit-defining factors to do_rashba_edelstein_intra so its
        # output uses the SAME chi = -hbar*kai/(jc*e*a0) normalization (and 2D
        # rescale) as do_rashba_edelstein.
        attr['ree_reg'] = reg
        attr['ree_twoD'] = twoD
        attr['ree_lt'] = lt
        attr['ree_st'] = st

        ene = np.linspace(emin, emax, ne)

        if spin == True and 'Sj' not in arrays:
            self.spin_operator(adhoc_SO=attr['adhoc_SO'])
        if orbital == True:
            from .hamiltonian.sphere_angular_momentum import require_atomic_orbital_operator

            require_atomic_orbital_operator(attr, 'rashba_edelstein(orbital=True)')
        if orbital == True and 'Lj' not in arrays:
            self.orbital_operator(adhoc_SO=attr['adhoc_SO'])

        P = np.eye(attr['nawf'])

        try:
            if intra_band == True:
                if ree_tensor is not None:
                    arrays['ree_tensor'] = np.array(ree_tensor)

                if spin is True:
                    if 'Sj' not in arrays:
                        self.spin_operator(adhoc_SO=attr['adhoc_SO'])

                    for i in range(arrays['ree_tensor'].shape[0]):
                        ipol = arrays['ree_tensor'][i, 0]
                        spol = arrays['ree_tensor'][i, 1]

                        if ree_proj == None:
                            P = np.eye(attr['nawf'])
                            do_rashba_edelstein_intra(
                                self.data_controller,
                                'spin',
                                ene,
                                delta,
                                ipol,
                                spol,
                                arrays['Sj'],
                                P,
                            )
                        else:
                            arrays['ree_proj'] = np.array(ree_proj)
                            if 'naw' not in arrays:
                                arrays['naw'] = orbital_array(self.data_controller)
                            P = do_projection_operator(self.data_controller, arrays['ree_proj'])
                            do_rashba_edelstein_intra(
                                self.data_controller,
                                'spin',
                                ene,
                                delta,
                                ipol,
                                spol,
                                arrays['Sj'],
                                P,
                            )
                if orbital is True:
                    if 'Lj' not in arrays:
                        self.orbital_operator(adhoc_SO=attr['adhoc_SO'])

                    for i in range(arrays['ree_tensor'].shape[0]):
                        ipol = arrays['ree_tensor'][i, 0]
                        spol = arrays['ree_tensor'][i, 1]

                        if ree_proj == None:
                            P = np.eye(attr['nawf'])
                            do_rashba_edelstein_intra(
                                self.data_controller,
                                'orbital',
                                ene,
                                delta,
                                ipol,
                                spol,
                                arrays['Lj'],
                                P,
                            )
                        else:
                            arrays['ree_proj'] = np.array(ree_proj)
                            if 'naw' not in arrays:
                                arrays['naw'] = orbital_array(self.data_controller)
                            P = do_projection_operator(self.data_controller, arrays['ree_proj'])
                            do_rashba_edelstein_intra(
                                self.data_controller,
                                'orbital',
                                ene,
                                delta,
                                ipol,
                                spol,
                                arrays['Lj'],
                                P,
                            )

            else:
                if spin == True:
                    self.spin_texture(fermi_up=emax, fermi_dw=emin)
                    do_rashba_edelstein(
                        self.data_controller,
                        ene,
                        temps,
                        reg,
                        twoD,
                        lt,
                        st,
                        write_to_file,
                        arrays['sktxt'],
                        '',
                    )
                if orbital == True:
                    self.orbital_texture(fermi_up=emax, fermi_dw=emin)
                    do_rashba_edelstein(
                        self.data_controller,
                        ene,
                        temps,
                        reg,
                        twoD,
                        lt,
                        st,
                        write_to_file,
                        arrays['oktxt'],
                        'orbital_',
                    )

        except Exception as e:
            self.report_exception('rashba_edelstein')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Rashba_Edelstein')

    @sparse_override
    def anomalous_Hall(
        self,
        do_ac: bool = False,
        emin: float = -1.0,
        emax: float = 1.0,
        fermi_up: float = 1.0,
        fermi_dw: float = -1.0,
        ne: int = 501,
        delta: float = 0.05,
        a_tensor: list | np.ndarray | None = None,
        twoD: bool = False,
    ) -> None:
        """
        Calculate the Anomalous Hall Conductivity

        With pao_hamiltonian(filtered_states='window') the Berry curvature keeps every state (it
        does not depend on the shift) and the pairs of the MCD (do_ac) stop at the window top.

        Arguments:
            twoD (bool): True for the sheet conductivity in units of e^2/hbar (area of the first
                two lattice vectors) instead of S/cm
            do_ac (bool): True to calculate the Magnetic Circular Dichroism
            emin (float): The minimum energy in the range
            emax (float): The maximum energy in the range
            ne (float): The number of energy increments
            delta (float) : small imaginary part added to the eigenvalue difference
            fermi_up (float): The upper limit of the occupied energy range
            fermi_dw (float): The lower limit of the occupied energy range
            a_tensor (list): List of tensor elements to calculate (e.g. To calculate xx and yz use [[0,0],[1,2]])

        Returns:
            None
        """
        from .response.do_Hall import do_anomalous_Hall, hall_settings

        attr = self.data_controller.data_attributes
        hall_settings(
            self.data_controller, 'a_tensor', a_tensor, emin, emax, ne, delta, fermi_up, fermi_dw
        )

        try:
            do_anomalous_Hall(self.data_controller, do_ac, twoD=twoD)
        except Exception as e:
            self.report_exception('anomalous_Hall')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Anomalous Hall Conductivity')

    @sparse_override
    def effective_mass(self, emin=-1.0, emax=1.0, ne=1000):
        """
        Calculate effective mass components for kx,ky and kz

        Arguments:
            tmin (float): The minimum temperature in the range
            tmax (float): The maximum temperature in the range
            nt (float): The number of temperature increments
            emin (float): The minimum energy in the range
            emax (float): The maximum energy in the range
            ne (float): The number of energy increments

        Returns:
            None
        """
        from .spectrum.do_effective_mass import do_effective_mass

        _, attr = self.data_controller.data_dicts()

        try:
            do_effective_mass(self.data_controller)

        except Exception as e:
            self.report_exception('effective_mass')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Effective mass')

    def _charge_neutral_records(
        self,
        nk: tuple | list,
        temperatures: float | tuple | list | np.ndarray,
        nelec: float | tuple | list | None = None,
        doping: float = 0.0,
        HRs: np.ndarray | None = None,
        hopping_cutoff: float | None = None,
        kblock: int = 256,
        caller: str = 'charge_neutral_fermi_level',
        symmetry: bool | np.ndarray = True,
        interpolation: str | None = None,
        run_bands: bool = False,
    ) -> list[dict]:
        """Charge-neutral levels of the PAO bands on the grid ``nk``.

        The work of :meth:`charge_neutral_fermi_level`, shared with the response methods that use
        or check the level.

        Parameters
        ----------
        nk : sequence of int
            Dense grid of the count.
        temperatures : float or sequence of float
            Electronic temperatures (K).
        nelec : float or pair of float, optional
            Electrons per cell held by the PAO bands (summed over a pair); default
            ``attr['nelec']``, checked against the count at the DFT Fermi level.
        doping : float, optional
            Extra electrons per cell (negative for holes).
        HRs : ndarray, optional
            The real-space Hamiltonian to count (default ``arrays['HRs']``).
        hopping_cutoff : float, optional
            As :func:`PAOFLOW.hamiltonian.bloch_derivatives.bloch_terms_from_HRs`.
        kblock : int, optional
            k-points per diagonalisation block.
        caller : str, optional
            Method name stored with the records.
        symmetry : bool or ndarray ``(nops, 3, 3)``, optional
            ``True``: count on the irreducible wedge of the unitary operations of
            ``arrays['sym_rot']`` (when they leave the bands invariant); an array: these
            operations on fractional k; ``False``: the full grid.
        interpolation : str, optional
            The bands of ``HRs`` counted (:func:`PAOFLOW.spectrum.fermi_level.charge_neutral_levels`).
        run_bands : bool, optional
            Count the bands of the run, ``arrays['E_k']`` on the grid ``nk`` (after ``pao_eigh``),
            instead of interpolating ``HRs``.

        Returns
        -------
        list of dict
            The records of :func:`PAOFLOW.spectrum.fermi_level.charge_neutral_levels`, also
            appended to ``attr['charge_neutral_fermi_level']`` (written to the output manifest) and
            printed on rank 0.
        """
        from .hamiltonian.bloch_derivatives import orbital_positions_from_data
        from .spectrum.fermi_level import charge_neutral_levels, charge_neutral_levels_from_bands

        arrays, attr = self.data_controller.data_dicts()
        if run_bands:
            energies = np.asarray(arrays['E_k'])
            spin_factor = 2.0 if (energies.shape[-1] == 1 and not attr.get('dftSO', False)) else 1.0
            electrons = float(attr['nelec']) if nelec is None else float(np.sum(nelec))
            records = charge_neutral_levels_from_bands(
                energies, tuple(int(n) for n in nk),
                np.atleast_1d(np.asarray(temperatures, dtype=float)), electrons, spin_factor,
                doping=float(doping), comm=self.comm, check_nelec=nelec is None,
            )  # fmt: skip
            return self._store_charge_neutral_records(records, caller)
        if HRs is None:
            if 'HRs' not in arrays:
                raise KeyError(
                    "the charge-neutral Fermi level needs 'HRs': call it after pao_hamiltonian()"
                )
            HRs = arrays['HRs']
        nspin = np.shape(HRs)[-1]
        spin_factor = 2.0 if (nspin == 1 and not attr.get('dftSO', False)) else 1.0
        electrons = float(attr['nelec']) if nelec is None else float(np.sum(nelec))
        operations = None
        if symmetry is True and arrays.get('sym_rot') is not None:
            operations = np.asarray(arrays['sym_rot'], dtype=float)
            if arrays.get('sym_TR') is not None:
                operations = operations[~np.asarray(arrays['sym_TR'], dtype=bool)]
        elif symmetry is not True and symmetry is not False and symmetry is not None:
            operations = np.asarray(symmetry, dtype=float)
        records = charge_neutral_levels(
            HRs, np.asarray(arrays['a_vectors'], dtype=float), float(attr['alat']),
            orbital_positions_from_data(self.data_controller), tuple(int(n) for n in nk),
            np.atleast_1d(np.asarray(temperatures, dtype=float)), electrons, spin_factor,
            doping=float(doping), comm=self.comm, kblock=int(kblock),
            hopping_cutoff=hopping_cutoff, check_nelec=nelec is None,
            symmetry_operations_cryst=operations, interpolation=interpolation,
        )  # fmt: skip
        return self._store_charge_neutral_records(records, caller)

    def _store_charge_neutral_records(self, records: list[dict], caller: str) -> list[dict]:
        """Append the level records to ``attr['charge_neutral_fermi_level']`` and print them.

        Parameters
        ----------
        records : list of dict
            Records of :func:`PAOFLOW.spectrum.fermi_level.charge_neutral_levels`.
        caller : str
            Method name stored with the records.

        Returns
        -------
        list of dict
            The records, each with ``method`` set (printed on rank 0).
        """
        attr = self.data_controller.data_attributes
        stored = attr.setdefault('charge_neutral_fermi_level', [])
        for record in records:
            record['method'] = caller
            stored.append(record)
            if self.rank == 0:
                state = (
                    'no band overlap at the electron count on this grid: intrinsic level'
                    if record['gapped'] else 'bands overlap at the electron count'
                )  # fmt: skip
                print(
                    'Charge-neutral Fermi level at %g K on the %s grid (%d k-points, bands %s): '
                    '%+.2f meV relative to the DFT Fermi level (%s; %.4f electrons at the DFT '
                    'level, %.4f in the cell%s)'
                    % (
                        record['temperature_k'], 'x'.join(str(n) for n in record['nk']),
                        record['k_points'], record['bands'], 1000.0 * record['fermi_level_ev'],
                        state, record['electrons_at_dft_level'], record['electrons'],
                        ', doping %+g' % record['doping'] if record['doping'] else '',
                    ),
                    flush=True,
                )  # fmt: skip
        return records

    @sparse_base_cell(modifies=False)
    def charge_neutral_fermi_level(
        self,
        temperature: float | tuple | list = 300.0,
        nk: tuple | list | None = None,
        nelec: float | None = None,
        doping: float = 0.0,
        kblock: int = 256,
        symmetry: bool = True,
        interpolation: str | None = None,
    ) -> float | np.ndarray | None:
        r"""Chemical potential at which the PAO bands hold the electrons of the crystal.

        PAOFLOW energies are relative to the Fermi level of the DFT run, which carries that run's
        smearing and k-grid.  This method counts the electrons of the PAO bands on a dense grid at
        the electronic temperature of a calculation and returns the charge-neutral level (or the
        level of a doped crystal) relative to the DFT one.  The bands must be those the
        calculation that uses the level sums over: off the DFT mesh each interpolation gives other
        bands (silicon, 12³ to 24³: up to 0.17 eV between zero padding and Wigner-Seitz sums; bcc
        Fe, 12³ to 32³: the levels differ by 2.7 meV), see ``interpolation``.  In metals
        with a large density of states at :math:`E_F` the two differ by a few meV; in semimetals
        and small-pocket metals by tens of meV (TaAs +74 meV at 300 K, CoSi -19 meV at 10 K, both
        with Marzari-Vanderbilt 0.27 eV in the DFT run).  Pass the result as ``fermi_energy``, or
        use ``fermi_energy='neutral'`` in :meth:`nonlinear_optics` and
        :meth:`coupled_optical_response`.  An nscf run recomputes the DFT Fermi level on its own
        grid: Al with a 12³ nscf after a 16³ scf (Marzari-Vanderbilt 0.27 eV) puts it 104 meV
        below the scf one, and the charge-neutral level of the PAO bands is +116 meV (48³).

        Parameters
        ----------
        temperature : float or sequence of float, optional
            Electronic temperature (K); 0 is evaluated at 1 K.
        nk : sequence of int, optional
            Dense grid of the count.  Default: four times the grid of ``HRs`` per axis.  The level of a semimetal converges slowly with the grid
            (TaAs at 10 K: +94 / +94 / +85 meV on 40³ / 60³ / 80³).
        nelec : float, optional
            Electrons per cell held by the PAO bands (default ``attr['nelec']``, the DFT valence).
            Pass it when the basis leaves out shells of the DFT valence (semicore states).
        doping : float, optional
            Extra electrons per cell (negative for holes); :meth:`doping` takes a carrier density
            on the stored grid instead.
        kblock : int, optional
            k-points per diagonalisation block (memory ``kblock * nawf^2`` complex numbers).
        symmetry : bool, optional
            Count on the irreducible wedge of the unitary point-group operations of the DFT run
            (orbit sizes as weights), if they leave the bands invariant on the grid of ``HRs`` and
            map ``nk`` onto itself; otherwise, or with ``False``, on the full grid.  Only the
            pair-resolved Wigner-Seitz bands keep the point group off the DFT mesh: the other
            interpolations are always counted on the full grid.
        interpolation : {None, 'zero_padding', 'wigner_seitz', 'wigner_seitz_pairs'}, optional
            The bands counted.  ``None`` (default): after :meth:`pao_eigh` (``HRs`` freed), the
            bands of the run, ``E_k`` on its grid, which :meth:`dos`, :meth:`transport`, the Hall
            and Berry methods and :meth:`orbital_magnetization` sum over (``nk`` must then be
            ``None`` or that grid); before, the pair-resolved Wigner-Seitz sums of ``HRs`` on
            ``nk``, the bands of :meth:`nonlinear_optics` and :meth:`coupled_optical_response`.
            A name of :meth:`interpolated_hamiltonian`: the bands that interpolation gives on
            ``nk`` (call before it, with its grid as ``nk``); ``'zero_padding'`` is its default.

        Returns
        -------
        float, ndarray or None
            :math:`\mu` (eV, relative to the DFT Fermi level) on every rank: a float for one
            temperature, an array for a sequence (``None`` on failure when ``abort_on_exception``
            is off).  The records (temperature, level, electrons at the
            DFT level, grid, whether the bands have a gap on the grid, the bands counted) are
            appended to ``attr['charge_neutral_fermi_level']`` and written to
            ``paoflow_outputs.json``.

        Raises
        ------
        KeyError
            Without ``HRs`` or the bands of :meth:`pao_eigh` (call after :meth:`pao_hamiltonian`),
            or with an ``interpolation`` after :meth:`pao_eigh` has freed ``HRs``.
        ValueError
            If the bands hold, at the DFT Fermi level, more than 0.5 electrons per cell more or
            fewer than ``nelec`` (pass the electrons the basis holds); for an unknown
            ``interpolation``; after :meth:`pao_eigh`, for an ``nk`` other than the grid of the run
            or bands shifted to the top of the valence band (Hubbard corrections of
            :meth:`add_external_fields`).

        Notes
        -----
        :math:`\mu(T)` solves

        .. math::

            \frac{s}{N_k}\sum_{n\mathbf k} f\!\left(\frac{\varepsilon_{n\mathbf k}-\mu}{k_BT}\right)
            = N_\mathrm{el} + \delta N,

        with :math:`s` the spin factor and :math:`\delta N` the doping, written as a balance of the
        electrons in the conduction-indexed bands and the holes in the valence-indexed ones
        (:func:`PAOFLOW.spectrum.fermi_level.solve_charge_neutral_level`), exact in a gap at any
        temperature: an insulator gives its intrinsic level.  Eigenvalues only, distributed over
        the MPI ranks.  The bands of ``HRs`` are diagonalised block by block on ``nk`` (or its
        irreducible wedge): the zero padding of :meth:`interpolated_hamiltonian` as a Bloch sum
        over the parallelepiped of lattice vectors with the Nyquist planes split
        (:func:`PAOFLOW.hamiltonian.wigner_seitz.zero_padding_images`), the Wigner-Seitz choices
        over their images.  The bands of the run are counted as they are
        (:func:`PAOFLOW.spectrum.fermi_level.charge_neutral_levels_from_bands`), at no cost.

        Sparse: supported at the base cell (the bond list is scattered into a dense ``HRs`` for
        the count), before doubling and interpolation; a sparse run does not count its ``E_k``,
        which holds only the bands it solved.
        """
        arrays, attr = self.data_controller.data_dicts()
        try:
            if interpolation not in (None, 'zero_padding', 'wigner_seitz', 'wigner_seitz_pairs'):
                raise ValueError(
                    "interpolation must be None, 'zero_padding', 'wigner_seitz' or "
                    "'wigner_seitz_pairs', not %r" % (interpolation,)
                )
            dense = getattr(self, '_engine', None) is None
            if interpolation is None and dense and 'HRs' not in arrays and 'E_k' in arrays:
                grid = tuple(int(attr[key]) for key in ('nk1', 'nk2', 'nk3'))
                if nk is not None and tuple(int(n) for n in nk) != grid:
                    raise ValueError(
                        'after pao_eigh() the count runs on the bands of the run, grid %s, not '
                        'nk = %s: call it before interpolated_hamiltonian() with an '
                        'interpolation to count another grid' % (grid, tuple(nk))
                    )
                if 'HubbardU' in arrays and np.any(np.asarray(arrays['HubbardU']) != 0.0):
                    raise ValueError(
                        'E_k is referred to the top of the valence band (Hubbard corrections), '
                        'not to the DFT Fermi level: call charge_neutral_fermi_level() before '
                        'interpolated_hamiltonian()'
                    )
                records = self._charge_neutral_records(
                    grid, temperature, nelec=nelec, doping=doping, run_bands=True
                )
            else:
                if 'HRs' not in arrays:
                    raise KeyError(
                        "charge_neutral_fermi_level needs 'HRs' or the bands of pao_eigh(): call "
                        'it after pao_hamiltonian() and before interpolated_hamiltonian() (or '
                        'keep free_HRs=False), or after pao_eigh() without an interpolation.'
                    )
                if nk is None:
                    nk = tuple(4 * int(n) for n in np.shape(arrays['HRs'])[2:5])
                records = self._charge_neutral_records(
                    nk, temperature, nelec=nelec, doping=doping, kblock=kblock,
                    symmetry=symmetry, interpolation=interpolation,
                )  # fmt: skip
        except Exception as e:
            self.report_exception('charge_neutral_fermi_level')
            if attr['abort_on_exception']:
                raise e
            return None
        self.report_module_time('Charge-neutral Fermi level')
        levels = np.array([record['fermi_level_ev'] for record in records])
        return float(levels[0]) if np.ndim(temperature) == 0 else levels

    @sparse_override
    def doping(
        self,
        tmin: float = 300,
        tmax: float = 300,
        nt: int = 1,
        delta: float = 0.01,
        emin: float = -1.0,
        emax: float = 1.0,
        ne: int = 1000,
        doping_conc: float | None = None,
        core_electrons: float = 0.0,
        fname: str = 'doping_',
    ) -> np.ndarray:
        """Chemical potential of a doped crystal at each temperature.

        Parameters
        ----------
        tmin, tmax : float, optional
            Temperature range (K).
        nt : int, optional
            Number of temperatures in ``[tmin, tmax]``.
        delta : float, optional
            Gaussian width of the DOS (eV) when the run has no adaptive smearing
            (``smearing=None``).
        emin, emax : float, optional
            Energy window of the DOS (eV, relative to the PAOFLOW zero). It must hold every
            valence band, or ``core_electrons`` must count the electrons below it. ``emax`` is
            clipped at the shift, as in :meth:`dos`; until 16 Dec 2026 the μ solve read a DOS
            on the clipped grid against the unclipped energies when ``emax`` was above the shift
            without adaptive smearing.
        ne : int, optional
            Number of energies; the spacing must resolve ``delta`` (below ``delta / 3``).
        doping_conc : float, optional
            Carrier concentration (cm⁻³): negative for electrons (n type), positive for holes
            (p type). None keeps the value of an earlier call (0 at first).
        core_electrons : float, optional
            Electrons per cell in the bands below ``emin``.
        fname : str, optional
            Prefix of the output file.

        Returns
        -------
        ndarray, shape (nt,)
            :math:`\\mu(T)` (eV), on every rank. Also writes ``<fname><n|p><|doping_conc|>.dat``:
            temperature and :math:`\\mu`.

        Notes
        -----
        :math:`\\mu(T)` solves
        :math:`\\int g(E) f(E; \\mu, T)\\,dE = N_\\mathrm{elec} - n\\,\\Omega` with the DOS
        :math:`g` of the full k grid (call after :meth:`pao_eigh`), :math:`n` the carrier
        concentration and :math:`\\Omega` the cell volume. :math:`g` sums the spin channels of a
        collinear run and counts two electrons per state of spin-degenerate bands, one per state
        of spinor bands (spin-orbit runs) and of each collinear channel; before 11 Dec 2026 it
        was the last channel with weight two (GitHub issue #210).
        """
        from .boltzmann.do_doping import do_doping
        from .spectrum.do_dos import do_dos, do_dos_adaptive, dos_energy_grid

        arrays, attr = self.data_controller.data_dicts()

        if 'delta' not in attr:
            attr['delta'] = delta
        # An explicit doping_conc always wins; otherwise keep a stored value (or 0).
        if doping_conc is not None:
            attr['doping_conc'] = doping_conc
        elif 'doping_conc' not in attr:
            attr['doping_conc'] = 0.0
        if 'core_electrons' not in attr:
            attr['core_electrons'] = core_electrons

        # the grid of do_dos / do_dos_adaptive (clipped at the shift), on which do_doping reads the DOS
        ene = dos_energy_grid(attr, emin, emax, ne)
        temps = np.linspace(tmin, tmax, nt)
        if attr['smearing'] == None:
            do_dos(self.data_controller, emin, emax, ne, delta)
        else:
            do_dos_adaptive(self.data_controller, emin, emax, ne)
        mu = do_doping(self.data_controller, temps, ene, fname)

        self.report_module_time('Doping')
        return mu

    @sparse_shared
    def doped_transport(
        self,
        doping_conc: float,
        tmin: float = 300.0,
        tmax: float = 300.0,
        nt: int = 1,
        delta: float = 0.01,
        emin: float = -10.0,
        emax: float = 2.0,
        ne: int = 4000,
        core_electrons: float = 0.0,
        scattering_channels: list | None = None,
        tau_dict: dict | None = None,
        fname: str = 'doped_transport_',
    ) -> np.ndarray:
        """Boltzmann transport of a doped semiconductor along its temperature curve.

        Parameters
        ----------
        doping_conc : float
            Carrier concentration (cm⁻³): negative for electrons (n type), positive for holes.
        tmin, tmax : float, optional
            Temperature range (K).
        nt : int, optional
            Number of temperatures.
        delta, emin, emax, ne, core_electrons : optional
            DOS of the carrier count, as in :meth:`doping`.
        scattering_channels : list, optional
            Relaxation-time models combined by Matthiessen's rule, as in :meth:`transport`:
            built-in names (``'acoustic'``, ``'optical'``, ``'polar_optical'``,
            ``'polar_acoustic'``, ``'impurity'``), ``TauModel`` or ``ScatteringChannel`` objects.
            Empty: the constant-relaxation-time tensors (per second of relaxation time).
        tau_dict : dict, optional
            Material parameters of the built-in models (:mod:`PAOFLOW.boltzmann.do_tau_models`).
            ``doping_conc`` and, unless given, ``Ef`` (the polar-optical screening, set to
            :math:`|\\mu(T)|` at each temperature) are filled in.
        fname : str, optional
            Prefix of the output file.

        Returns
        -------
        ndarray, shape (nt, 9)
            Rows ``T, mu, sigma_xx, sigma_yy, sigma_zz, rho, S_xx, S_yy, S_zz``, on every rank:
            conductivity in S/m (S/(m s) without channels), resistivity
            :math:`\\rho = 3 / \\mathrm{tr}\\,\\sigma` in Ω cm (Ω cm s without channels), Seebeck
            coefficient in µV/K. Also writes them to ``<fname><n|p><|doping_conc|>.dat`` and
            :meth:`doping` writes :math:`\\mu(T)`.

        Notes
        -----
        :meth:`doping` gives :math:`\\mu(T)`; :meth:`transport` then evaluates the tensors at
        that single chemical potential, one temperature at a time. Call after
        :meth:`gradient_and_momenta` (and :meth:`adaptive_smearing` for the adaptive kernel).

        Sparse run: supported, outside ``sparse.fused()`` (inside it :meth:`doping` returns
        before its pass, so there is no :math:`\\mu(T)` to hand to :meth:`transport`).
        """
        from os.path import join

        arrays, attr = self.data_controller.data_dicts()
        if self._engine is not None and self._engine._fusing is not None:
            raise RuntimeError(
                'doped_transport cannot be queued in sparse.fused(): it needs the chemical '
                'potentials doping() returns before it calls transport(); call it outside the block'
            )
        if attr['nspin'] != 1:
            raise ValueError(
                'doped_transport needs one spin channel (spin-degenerate or spin-orbit run); '
                'call doping and transport per channel for a collinear magnet'
            )
        channels = list(scattering_channels or [])
        params = dict(tau_dict or {})
        params.setdefault('doping_conc', doping_conc)
        fixed_ef = 'Ef' in params
        temps = np.linspace(tmin, tmax, nt)
        mu = self.doping(
            tmin=tmin, tmax=tmax, nt=nt, delta=delta, emin=emin, emax=emax, ne=ne,
            doping_conc=doping_conc, core_electrons=core_electrons,
        )  # fmt: skip
        rows = np.zeros((nt, 9))
        for i, (temp, mu_t) in enumerate(zip(temps, mu)):
            if not fixed_ef:
                params['Ef'] = abs(float(mu_t))
            self.transport(
                tmin=temp, tmax=temp, nt=1, emin=mu_t, emax=mu_t, ne=1,
                scattering_channels=channels, tau_dict=params, save_tensors=True,
                write_to_file=False,
            )  # fmt: skip
            sigma = np.diag(arrays['sigma'][:, :, 0])
            seebeck = np.diag(arrays['S'][:, :, 0]) * 1.0e6
            rho = 3.0e2 / np.sum(sigma) if np.sum(sigma) != 0.0 else np.inf
            rows[i] = [temp, mu_t, *sigma, rho, *seebeck]
        if self.rank == 0:
            name = '%s%s%s.dat' % (fname, 'n' if doping_conc < 0 else 'p', np.abs(doping_conc))
            header = (
                'T (K), mu (eV), sigma_xx, sigma_yy, sigma_zz (S/m; S/(m s) without scattering '
                'channels), rho (Ohm cm), S_xx, S_yy, S_zz (muV/K); doping %g cm^-3' % doping_conc
            )
            np.savetxt(join(attr['opath'], name), rows, fmt='%14.6e', header=header)
        self.report_module_time('Doped transport')
        return rows

    @sparse_override
    def transport(
        self,
        tmin=300.0,
        tmax=300.0,
        nt=1,
        emin=-2.0,
        emax=2.0,
        ne=500,
        scattering_channels=[],
        scattering_weights=[],
        tau_dict=None,
        do_hall=False,
        write_to_file=True,
        save_tensors=False,
    ):
        """
        Calculate the Transport Properties

        Arguments:
            tmin (float): The minimum temperature in the range
            tmax (float): The maximum temperature in the range
            nt (float): The number of temperatures to evaluate in [tmin,tmax]
            emin (float): The minimum energy in the range
            emax (float): The maximum energy in the range
            ne (float): The number of energy increments in [emin,emax]
            fit (bool): fit paoflow output to experiments
            scattering_channels (list): Built-in model names, TauModel objects and/or
                ScatteringChannel objects (PAOFLOW.boltzmann.scattering_channels, e.g.
                TransportSpectralChannel.from_npz('output/eliashberg.npz') for
                electron-phonon scattering in metals, ResidualResistivity, FermiLiquidRate),
                combined by Matthiessen's rule
            scattering_weights (list): List of coefficients weighting components of the harmonic sum when computing tau
            tau_dict (dict): Parameters of the built-in models; a dict passed here replaces any
                stored one (None keeps it)
            do_hall (bool): Set True to calculate hall coefficient
            write_to_file (bool): Set True to write tensors to file
            save_tensors (bool): Set True to save the tensors into the data controller

        Returns:
            None
        """
        from .boltzmann.do_transport import do_transport

        arrays, attr = self.data_controller.data_dicts()
        if tau_dict is not None:
            attr['tau_dict'] = tau_dict
        elif 'tau_dict' not in attr:
            attr['tau_dict'] = {}

        ene = np.linspace(emin, emax, ne)
        temps = np.linspace(tmin, tmax, nt)
        sc, sw = scattering_channels, scattering_weights
        try:
            bnd = attr['bnd']
            if 'pksp' in arrays:
                velkp = np.zeros((arrays['pksp'].shape[0], 3, bnd, attr['nspin']))
                for n in range(bnd):
                    velkp[:, :, n, :] = np.real(arrays['pksp'][:, :, n, n, :])
            elif 'velkp' in arrays:
                velkp = np.ascontiguousarray(arrays['velkp'][:, :, :bnd, :])

            do_transport(
                self.data_controller,
                temps,
                ene,
                velkp,
                sc,
                sw,
                do_hall,
                write_to_file,
                save_tensors,
            )

        except Exception as e:
            self.report_exception('transport')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Transport')

    @sparse_override
    def dielectric_tensor(
        self,
        delta=0.1,
        intrasmear=0.05,
        emin=0.0,
        emax=10.0,
        ne=501,
        d_tensor=None,
        degauss=0.1,
        emissivity=False,
        emis_angles=(0.0, 30.0, 60.0),
        emis_ntheta=90,
        emis_temperature=300.0,
        intraband=True,
        temperature=None,
    ):
        r"""Compute the frequency-dependent dielectric tensor.

        Evaluates :math:`\varepsilon_{\alpha\beta}(\omega) =
        \varepsilon_1 + i\varepsilon_2` in the independent-particle
        (RPA, no local-field) approximation using the Drude-Lorentz form
        of Quantum ESPRESSO's ``epsilon.x`` (Calandra & Mauri / QE
        manual, ``epsilon.x`` user guide, eq. 8):

        * Interband (:math:`n \neq n'`): prefactor :math:`8\pi e^2/(\Omega N_k m^2)`.
        * Intraband / Drude (metals only): prefactor :math:`4\pi e^2/(\Omega N_k m^2)`,
          i.e. one half of the interband prefactor. PAOFLOW applies a
          single common normalization built for the interband case and
          rescales the intraband contribution internally by ``1/2`` —
          see ``response/do_epsilon.py``.

        Outputs (written by ``data_controller``):

        * ``epsi_<a><b>.dat`` — :math:`\varepsilon_2(\omega)` (imag part)
        * ``epsr_<a><b>.dat`` — :math:`\varepsilon_1(\omega)` (real part)
        * ``ieps_<a><b>.dat`` — :math:`\varepsilon(i\omega)`, the Kramers-Kronig
          transform onto the imaginary frequency axis
        * ``eels_<a><b>.dat`` — :math:`-\mathrm{Im}\,\varepsilon^{-1}(\omega)`,
          electron energy-loss function. **Only written for diagonal pairs**
          (``ipol == jpol``); the EELS = :math:`\varepsilon_2/(\varepsilon_1^2+\varepsilon_2^2)`
          formula is not physically meaningful for off-diagonal components.
        * ``nref_<a><a>.dat``, ``kref_<a><a>.dat`` — real (refractive index)
          and imaginary (extinction coefficient) parts of the complex
          refractive index :math:`\tilde n = n + i\kappa`, with
          :math:`\tilde n^2 = \varepsilon`. **Diagonal pairs only**
          (Option A: per principal axis; off-diagonal complex permittivity
          requires tensor diagonalisation).
        * ``alpha_<a><a>.dat`` — absorption coefficient
          :math:`\alpha = 2\omega\kappa/c` (1/m). **Diagonal pairs only**.
        * ``refl_<a><a>.dat`` — normal-incidence reflectivity
          :math:`R = ((n-1)^2+\kappa^2)/((n+1)^2+\kappa^2)`. **Diagonal pairs only**.

        **Emissivity** (written only when ``emissivity=True``, diagonal pairs):

        * ``refl_th<deg>_<a><a>.dat`` — Fresnel directional reflectivity
          :math:`R(\theta, \omega)`, polarization-averaged over s and p
          waves, at each incidence angle in ``emis_angles``.
        * ``emis_th<deg>_<a><a>.dat`` — directional emissivity
          :math:`\varepsilon(\theta, \omega) = 1 - R(\theta, \omega)`
          (Kirchhoff's law, opaque medium).
        * ``emish_<a><a>.dat`` — spectral hemispherical emissivity
          :math:`\varepsilon(\omega) = 2\int_0^{\pi/2}\varepsilon(\theta,\omega)
          \cos\theta\sin\theta\,d\theta`.
        * ``emist_<a><a>.dat`` — total hemispherical emissivity
          :math:`\varepsilon(T)`, the Planck-weighted spectral average, as a
          two-column (temperature, emissivity) file.

        On rank 0 the f-sum-rule plasmon frequency
        :math:`\omega_p = \sqrt{(2/\pi)\int_0^{\omega_{\max}}\omega\varepsilon_2 d\omega}`
        is printed per diagonal component and can be compared against the
        equivalent value from ``epsilon.x``.

        Parameters
        ----------
        delta : float, optional
            Interband broadening :math:`\Gamma` (eV). QE input
            ``intersmear``. Default 0.1.
        intrasmear : float, optional
            Intraband Drude broadening :math:`\eta` (eV). QE input
            ``intrasmear``. Default 0.05.
        intraband : bool, optional
            Include the intraband (Drude) term of metals (default ``True``).
        temperature : float, optional
            Electronic temperature (K) of the occupations: Fermi-Dirac
            occupations at this temperature, with the chemical potential
            re-determined on the interpolated grid so that the electron count
            of the DFT-smearing occupations is conserved, replace the
            ``smearing``/``degauss`` ones in the interband sum and in the
            Drude weight (thermal emission of hot metals, Williams-Lax cells
            at the lattice temperature).  ``None`` (default) keeps the DFT
            smearing.
            ``False`` gives the interband dielectric function, to be combined
            with an ab initio (extended) Drude term
            (:func:`PAOFLOW.response.drude.extended_drude_dielectric`).
        emin, emax : float, optional
            Frequency window (eV).
        ne : int, optional
            Number of frequency samples in ``[emin, emax]``.
        d_tensor : list or {'all', 'diag', 'offdiag'}, optional
            Tensor components to compute. ``None`` or ``'all'`` keeps the run's
            list (all nine by default), ``'diag'`` -> ``[[0,0],[1,1],[2,2]]``,
            ``'offdiag'`` -> the six off-diagonal pairs, or pass an explicit
            list such as ``[[0,0],[1,2]]``. Default (None): ``'diag'``.
        degauss : float, optional
            Fermi-Dirac smearing width (eV) used to evaluate occupations
            and (for metals) the Drude :math:`-\partial f/\partial E`
            delta-function approximation. Should match the QE SCF/NSCF
            smearing for direct benchmarks.
        emissivity : bool, optional
            If ``True``, additionally compute the Fresnel directional
            reflectivity, spectral hemispherical emissivity, and total
            hemispherical emissivity from the diagonal complex refractive
            index (see Outputs). Default ``False``.
        emis_angles : sequence of float, optional
            Incidence angles (degrees, relative to the surface normal) at
            which the directional reflectivity/emissivity are tabulated.
            Only used when ``emissivity=True``. Default ``(0, 30, 60)``.
        emis_ntheta : int, optional
            Number of polar-angle samples in :math:`[0, \pi/2]` for the
            hemispherical integral. Only used when ``emissivity=True``.
            Default 90.
        emis_temperature : float or sequence of float, optional
            Temperature(s) in kelvin at which the Planck-weighted total
            hemispherical emissivity is evaluated. Only used when
            ``emissivity=True``. Default 300 K.

            .. note::

               The total emissivity integral is taken over the supplied
               ``[emin, emax]`` grid only. The Planck weight peaks near
               :math:`k_B T`, so for a meaningful :math:`\varepsilon(T)` the
               window should start near zero and resolve the thermally
               relevant low-energy range; otherwise the truncated integral
               underestimates :math:`\varepsilon(T)`.

        Returns
        -------
        None
            Files are written through ``data_controller``.

        Notes
        -----
        Benchmarked against ``epsilon.x`` on Si (insulator) and Al fcc
        (metal); the case ``examples/cases/si_optics`` has the ``epsilon.x``
        input of Si (``eps.in``). Plasmon frequencies agree to within a
        few percent on a converged 16x16x16 k-grid.

        **Adaptive interband broadening** (Yates *et al.*, Phys. Rev. B
        **75**, 195121 (2007)): if :meth:`adaptive_smearing` has been called
        before this method (so the per-:math:`(k,n,m)` widths ``deltakp2``
        are present), the fixed scalar ``delta`` broadening is replaced by
        the local :math:`\eta_{nm}(\mathbf{k}) = \alpha\,
        |\nabla_k(E_n-E_m)|\,\delta k` in the interband Lorentzian. The width
        is floored by ``attr['adaptive_smearing_floor']`` (default: the
        frequency-grid spacing ``(emax-emin)/(ne-1)``) so every Lorentzian is
        at least one bin wide -- this removes single-point divergences where
        bands are locally parallel while keeping sharp van Hove singularities.
        Raise the floor (e.g. to the fixed ``delta``) for a smoother, purely
        additive broadening. The fixed-smearing path is used otherwise.
        Example::

            pf.gradient_and_momenta()
            pf.adaptive_smearing(smearing='gauss')   # builds deltakp/deltakp2
            pf.dielectric_tensor(d_tensor='diag')    # uses adaptive eta_nm
        """

        from .response.do_epsilon import dielectric_settings, do_dielectric_tensor

        attr = self.data_controller.data_attributes
        dielectric_settings(
            self.data_controller,
            delta,
            intrasmear,
            d_tensor,
            degauss,
            emissivity,
            emis_angles,
            emis_ntheta,
            emis_temperature,
            intraband,
            temperature,
        )

        # -----------------------------------------------
        # Compute dielectric tensor (Re and Im epsilon)
        # -----------------------------------------------
        try:
            ene = np.linspace(emin, emax, ne)
            do_dielectric_tensor(self.data_controller, ene)
        except Exception as e:
            self.report_exception('dielectric_tensor')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Dielectric Tensor')

    def nonlinear_optics(
        self,
        nk,
        emin=0.0,
        emax=4.0,
        ne=401,
        eta=0.05,
        shift_current=True,
        injection_current=True,
        second_harmonic=True,
        components='all',
        scissor=0.0,
        temperature=0.0,
        fermi_energy=None,
        smearing='gauss',
        adaptive_smearing=None,
        degeneracy_tol=1.0e-2,
        twoD=False,
        slab_height=None,
        orbital_positions=None,
        nelec=None,
        kblock=128,
        hopping_cutoff=None,
        shg_bin=None,
        position_dipoles=False,
        symmetry=True,
        molecule=False,
        coupling=None,
        coupling_options=None,
        complement_shift=30.0,
        shg_terms=False,
        fermi_surface='auto',
        relaxation_time=None,
        coherence_damping=1.0,
    ):
        r"""Second-order optical responses: shift and injection currents, second-harmonic generation.

        Evaluates, on a uniform ``nk`` grid interpolated from the real-space PAO Hamiltonian
        ``HRs`` (Wigner-Seitz interpolation, no stored k-grid tensors), the band energies, the
        interband position matrix :math:`r^a_{nm} = -i v^a_{nm}/\omega_{nm}`, its generalized
        derivative :math:`r^b_{nm;a}` (sum rule over all PAO bands, exact in the tight-binding
        approximation) and the velocity differences, and from them

        * the **shift current** :math:`\sigma^{abc}(\omega)` (normal, T-even) and the magnetic
          shift current (T-odd), :math:`J^a = \sigma^{abc}E^b(\omega)E^c(-\omega)`
          (+ :math:`\sigma_M^{abc}\,\mathrm{Im}[E^bE^{c*}]`);
        * the **injection currents** :math:`dJ^a/dt = \eta_M^{abc}\mathrm{Re}[E^bE^{c*}]
          + \eta_C^{abc}\mathrm{Im}[E^bE^{c*}]` (magnetic, T-odd; circular, T-even);
        * the **SHG susceptibility** :math:`\chi^{abc}(-2\omega;\omega,\omega)`,
          :math:`P^a(2\omega) = \epsilon_0\chi^{abc}E^bE^c`, in the low-frequency convergent
          form of Chen *et al.* (2022) (Rashkeev 1998 / Wang 2017 with the T-odd term).

        Call it after :meth:`pao_hamiltonian` (and :meth:`add_external_fields`) and before
        :meth:`interpolated_hamiltonian` or :meth:`pao_eigh`, which release ``HRs``.

        With ``pao_hamiltonian(filtered_states='window')`` the resonant and virtual pairs of the
        independent-particle and density-matrix engines stop at the window top (for a molecule
        with ``complement_shift``, at most the moved complement minus the margin), while
        :math:`r^b_{nm;a}` keeps its sum over every state
        (:func:`~PAOFLOW.response.nonlinear_optics.restrict_to_window`). The coupled response
        (``coupling``) does not follow the window.

        Outputs (written by ``data_controller``, two columns: photon energy (eV), value):

        * ``shift_<abc>.dat``, ``shiftm_<abc>.dat`` -- :math:`\mu`\ A/V\ :sup:`2`
          (2D: nm :math:`\mu`\ A/V\ :sup:`2`);
        * ``injectc_<abc>.dat``, ``injectm_<abc>.dat`` -- A V\ :sup:`-2` s\ :sup:`-1`
          (2D: nm A V\ :sup:`-2` s\ :sup:`-1`);
        * ``shgr_<abc>.dat``, ``shgi_<abc>.dat``, ``shga_<abc>.dat`` -- Re, Im and
          :math:`|\chi|` in pm/V (2D: pm\ :sup:`2`/V).

        With ``nspin = 2`` the files hold the sum of the two channels and ``_0`` / ``_1``
        suffixed copies hold each channel.

        **Metals** (a metallic channel, or ``fermi_surface=True``): the SHG and the zero-frequency
        photocurrent come from the density-matrix equations of motion
        (:mod:`PAOFLOW.response.density_matrix_response`), which keep the Fermi-surface terms
        (nonlinear Drude, Berry-curvature dipole) next to the Fermi-sea ones; the shift and injection
        files keep the :math:`\delta`-function formulas with metallic occupations (Pauli blocking).
        Extra outputs: ``pcr_<abc>.dat`` and ``pci_<abc>.dat`` (:math:`\mu`\ A/V\ :sup:`2`), real
        and imaginary parts of :math:`\sigma^{abc}(0;\omega,-\omega)`,
        :math:`J^a = \mathrm{Re}\,\sigma\,\mathrm{Re}[E^bE^{c*}] - \mathrm{Im}\,\sigma\,\mathrm{Im}[E^bE^{c*}]`,
        with the channels in ``pcr_<channel>_<abc>.dat`` / ``pci_...`` (``fermi_sea_inter``: shift,
        :math:`\tau^0`; ``fermi_sea_intra``: injection, :math:`\propto\tau`; ``fermi_surface_mixed``:
        Berry-curvature dipole, :math:`\propto\tau`; ``fermi_surface_drude``: :math:`\propto\tau^2`),
        and the SHG channels in ``shgtr_<channel>_<abc>.dat`` / ``shgti_...``. A metal needs an
        electronic ``temperature`` (the Fermi-surface terms vanish with step occupations);
        ``fermi_energy`` defaults to 0, the DFT Fermi level, and the run counts the electrons of the
        bands on ``nk`` at ``temperature`` (:meth:`charge_neutral_fermi_level`) and warns when the
        charge-neutral level differs from it by more than max(5 meV, kT/2);
        ``fermi_energy='neutral'`` uses that level.

        Parameters
        ----------
        nk : sequence of int
            Dense k-grid ``(n1, n2, n3)`` (``(n1, n2, 1)`` for 2D).
        emin, emax, ne : float, float, int
            Photon-energy grid (eV).
        eta : float
            Width of the :math:`\delta` functions (shift, injection) and imaginary part added
            to every SHG resonance denominator (eV).
        shift_current, injection_current, second_harmonic : bool
            Responses to compute.
        components : 'all', 'diag', or sequence of ``'abc'`` strings / index triples
            Tensor components (``a``: current or polarisation direction; ``b, c``: fields).
        scissor : float
            Rigid shift of the conduction bands (eV) in the resonance energies and in the
            explicit :math:`1/\omega_{mn}` factors; the matrix elements keep the DFT eigenvectors.
        temperature : float
            Electronic temperature (K); 0 gives step occupations (``nelec`` / spin factor bands).
        fermi_energy : float or 'neutral', optional
            Chemical potential (eV) for finite temperatures or metals. PAOFLOW Hamiltonians are
            referred to the Fermi level, so 0.0 is the DFT Fermi level. ``'neutral'``: the
            charge-neutral level of the bands on ``nk`` at ``temperature``
            (:meth:`charge_neutral_fermi_level`; band-index occupations for an insulator at 0 K).
            Default: band-index occupations at 0 K, the mid-gap at finite T, for insulators; 0.0
            for a metallic channel with the Fermi-surface terms (with a warning if the
            charge-neutral level is elsewhere), which raises without it otherwise (and a scissor
            raises for a metal).
        smearing : {'gauss', 'lorentz'}
            Shape of the :math:`\delta` functions.
        adaptive_smearing : float, optional
            Yates prefactor ``a`` of the per-pair widths :math:`a|\mathbf v_n - \mathbf v_m|\Delta k`,
            floored at ``eta``.
        degeneracy_tol : float
            Pairs closer than this (eV) are skipped in :math:`r` and in the band sums (10 meV:
            the nearly degenerate pairs of DFT-derived Hamiltonians otherwise leak numerical
            asymmetries into symmetry-forbidden components).
        twoD : bool
            Multiply the responses by the slab height (sheet responses).
        slab_height : float, optional
            Height of the 2D cell (bohr; default :math:`|\mathbf a_3|`).
        orbital_positions : ndarray ``(nawf, 3)``, optional
            Orbital centres in crystal coordinates (default: from the PAO basis, or from the
            model's ``tau`` and ``naw``).
        nelec : float, optional
            Electrons per cell (default ``attr['nelec']``).
        kblock : int
            k-points per block.
        hopping_cutoff : float, optional
            Drop real-space cells with ``max |H(n)|`` below it (eV).
        shg_bin : float, optional
            Bin of the SHG transition-energy histograms (eV; default ``eta / 5``).
        position_dipoles : bool or {'full', 'intra-atomic'}, optional
            Go beyond the tight-binding position operator: the Löwdin position dipoles of
            the PAO basis (:func:`~PAOFLOW.hamiltonian.position_dipoles.position_dipole_operator`,
            internal projections, scalar-relativistic) enter :math:`r` and :math:`r_{;a}`.
            ``True`` is the ``'full'`` level. Default ``False`` (tight-binding approximation).
        symmetry : bool or array_like, optional
            Reduce the dense grid to its irreducible wedge with the point-group operations of
            the crystal and symmetrise the tensors once at the end (exact for the covariant
            integrands; GaAs: 24 times fewer k-points). ``True`` uses the operations read from
            Quantum ESPRESSO (``arrays['sym_rot']``, the time-reversal-combined ones excluded)
            and does nothing when they are absent (models, VASP); an array ``(nops, 3, 3)`` of
            Cartesian matrices is accepted instead (they must be lattice symmetries). ``False``
            runs the full grid.
        molecule : bool, optional
            A molecule in a vacuum box: the Gamma point only (``nk`` ignored), no injection
            current, all 27 components, and the molecular quantities of
            :mod:`PAOFLOW.response.molecular_nlo` written as ``beta_T_r_<abc>`` / ``beta_T_i_<abc>``
            (Taylor hyperpolarizability, a.u., electrons: :math:`\beta_T = -2\epsilon_0\Omega\chi`),
            ``beta_molecular.dat`` (:math:`\beta_\parallel` along the ground-state dipole,
            :math:`\beta_{\rm HRS}`, depolarisation ratio) and ``dmudt_<abc>`` (the shift response
            per molecule, the rate of change of the dipole under illumination).  The run warns
            when orbital pairs couple across more than 0.45 of the box (minimum-image violation)
            or when the Hamiltonian has a k-grid.  With ``nspin = 2`` the channels are occupied
            by their own electron counts (``nelec`` may be a pair).
        coupling : {None, 'none', 'monopole', 'hartree', 'hartree+alda'}, optional
            Molecules only: also solve the coupled (self-consistent) second-order response
            (:mod:`PAOFLOW.response.coupled_response`), in which the induced Hartree potential of the
            response density (and, with ``'hartree+alda'``, the adiabatic-LDA kernel) screens the
            field: the local-field correction that the independent-particle response above lacks.
            ``'monopole'`` uses the atomic monopoles (self-consistent-charge form, Hubbard
            parameters of :data:`~PAOFLOW.response.coupled_response.HUBBARD_U_HA`), ``'hartree'``
            the density on the real-space grid with a cutoff Coulomb kernel (needs the internal
            PAO basis). The validated molecule setting is the pseudo-atomic basis of the run's
            pseudopotentials (``paoflow-genbasis-ps``, ``projections(basispath='BASIS_PS',
            configuration='extended')``) with ``coupling='hartree+alda'`` (PNA: $\beta_\parallel$
            at 1064 nm 1 105 a.u. against 1 072 ± 44 measured, $\alpha$ 114 against ~100).  Writes ``beta_coupled.dat`` (photon energy, :math:`\beta_\parallel`,
            :math:`\beta_{\rm HRS}` and the depolarisation ratio, independent-particle and
            coupled) and ``beta_coupled_static.dat``; the results carry the ``'coupled'`` key.
        complement_shift : float or None, optional
            Molecules only: energy of the PAO complement (the ``nawf - bnd`` states that the
            projectability filter puts at the shift) in eV above the HOMO, applied to the
            Gamma Hamiltonian before the response (:func:`~PAOFLOW.response.molecular_nlo.reshift_complement`).
            The automatic shift of ``projectability`` sits just above the last projected band and
            over-screens the response; 30 eV reproduces the measured polarizability and
            hyperpolarizability of PNA. ``None`` keeps the Hamiltonian as built.
        shg_terms : bool, optional
            Also split the SHG susceptibility into its terms
            (:data:`~PAOFLOW.response.nonlinear_optics.SHG_TERMS`: the interband three-band term and
            the intraband two-band terms, each resonant at :math:`\omega` or :math:`2\omega`, the
            intraband ones split into generalized-derivative, velocity-difference and T-odd parts;
            they sum to the total). Writes ``shgtr_<term>_<abc>.dat`` and ``shgti_<term>_<abc>.dat``
            (real and imaginary parts, units of ``shgr``); the results carry ``'shg_terms'``. Costs a
            second binning of the SHG weights.
        fermi_surface : {'auto', True, False}, optional
            Use the density-matrix engine with the Fermi-surface terms for the SHG and the
            zero-frequency photocurrent. ``'auto'`` switches it on for a metallic channel (bands at
            the band-index cut overlap on the coarse grid, or a non-integer filling); ``True`` also
            for an insulator (the photocurrent split by channel, e.g. of a doped semiconductor
            with ``fermi_energy`` in a band). Insulators are unchanged with ``'auto'``.
        relaxation_time : float or callable, optional
            Intraband relaxation time :math:`\tau` (fs) of the density-matrix engine: a constant,
            or a function of the band energy (eV -> fs, vectorised), e.g. electron-phonon rates.
            Default: :math:`\gamma = \hbar/\tau` = ``eta``.
        coherence_damping : float, optional
            Damping of the second-order interband coherences of the density-matrix engine, in units
            of ``eta`` (metals, ``fermi_surface``). 1 (default): one dephasing rate ``eta`` for every
            coherence, so two-photon (2ω) resonances have width ``eta`` as in the insulator path;
            2: adiabatic switching (every second-order denominator carries :math:`2i\eta`), equal
            to the velocity-gauge Kubo response at any ``eta``. The two agree as ``eta`` → 0; at
            finite ``eta`` they differ only where the result is broadening-dominated (2ω
            resonances, low-energy SHG of semimetals). Insulators (the δ-function path) ignore it.
        coupling_options : dict, optional
            ``energies_ev`` (photon energies of the coupled solve, default ``[0, emax/2]``),
            ``eta_ev`` (default ``eta``), ``hubbard_u`` (``{species: U (Hartree)}``), ``grid``
            (``'coarse'`` (default), ``'full'`` or ``(n1, n2, n3)``), ``static_step`` (finite-field step, a.u.),
            ``tol`` (GMRES tolerance), ``n_threads`` (thread pool over the solves of each
            rank); the solves are also distributed over the MPI ranks.

        Returns
        -------
        dict
            The spectra (``'energy_ev'``, ``'components'``, ``'shift'``, ``'shiftm'``,
            ``'injectc'``, ``'injectm'``, ``'shg'``) summed over the spin channels, and the run
            metadata (``'nocc'``, ``'gap_ev'``, ``'direct_gap_ev'``, ...); ``None`` on failure
            when ``abort_on_exception`` is off.

        Notes
        -----
        Units and conventions follow :mod:`PAOFLOW.response.nonlinear_optics`; see
        ``docs/internals/nonlinear-optics.md`` for the formulas, the sign of the curvature term
        in the sum rule, the histogram scheme of the SHG and the validation on GaAs and
        tight-binding models.
        """
        import numpy as np

        from .hamiltonian.bloch_derivatives import orbital_positions_from_data
        from .response.density_matrix_response import channel_band_edges, density_matrix_spectra
        from .response.nonlinear_optics import (
            channel_electron_counts,
            nonlinear_optical_spectra,
            write_nonlinear_outputs,
        )

        arrays, attr = self.data_controller.data_dicts()
        total = None
        try:
            if 'HRs' not in arrays:
                raise KeyError(
                    "nonlinear_optics needs 'HRs': call it after pao_hamiltonian() and before "
                    'interpolated_hamiltonian() / pao_eigh() (or keep free_HRs=False).'
                )
            if molecule:
                if tuple(int(n) for n in nk) != (1, 1, 1) and self.rank == 0:
                    print(
                        'Nonlinear optics: molecule=True evaluates the Gamma point only (nk ignored)'
                    )
                nk = (1, 1, 1)
                injection_current = False
                components = 'all'
            want = tuple(
                name
                for name, flag in (
                    ('shift', shift_current),
                    ('injection', injection_current),
                    ('shg', second_harmonic),
                )
                if flag
            )
            if not want:
                raise ValueError('nothing to compute: enable at least one response')
            HRs = arrays['HRs']
            at = np.asarray(arrays['a_vectors'], dtype=float)
            alat = float(attr['alat'])
            volume = float(attr['omega']) if 'omega' in attr else alat**3 * abs(np.linalg.det(at))
            nspin = HRs.shape[-1]
            spin_factor = 2.0 if (nspin == 1 and not attr.get('dftSO', False)) else 1.0
            if nspin == 2:
                # one electron count per channel (the total would occupy nelec bands in each)
                nelec_channel = channel_electron_counts(HRs, nelec)
            else:
                nelec_channel = [float(attr['nelec']) if nelec is None else float(nelec)]
            if molecule and tuple(HRs.shape[2:5]) != (1, 1, 1) and self.rank == 0:
                print(
                    'WARNING: molecule=True with a %s k-grid Hamiltonian: the results are those '
                    'of the periodic array of boxes, not of an isolated molecule'
                    % 'x'.join(str(int(n)) for n in HRs.shape[2:5])
                )
            # window of the filtered states (pao_hamiltonian(filtered_states='window')), in the
            # energy zero of HRs
            from .response.kubo_operators import window_top

            nlo_window = window_top(self.data_controller, energy_zero='HRs')
            if molecule and complement_shift is not None and tuple(HRs.shape[2:5]) == (1, 1, 1):
                from .response.molecular_nlo import reshift_complement

                nocc_shift = [
                    int(round(float(nelec_channel[s]) / spin_factor)) for s in range(nspin)
                ]
                HRs = np.array(HRs, dtype=complex)
                HRs[:, :, 0, 0, 0, :], moved = reshift_complement(
                    HRs[:, :, 0, 0, 0, :], int(attr['bnd']), nocc_shift, float(complement_shift)
                )
                if nlo_window is not None:
                    # the complement now sits at the moved energy
                    margin = float(attr.get('window_margin', 0.3))
                    nlo_window = min(nlo_window, min(float(m[1]) for m in moved) - margin)
                if self.rank == 0 and attr.get('verbose', False):
                    print(
                        'Nonlinear optics (molecule): %d complement states moved from %s to %s eV '
                        '(%.1f eV above the HOMO)'
                        % (
                            HRs.shape[0] - int(attr['bnd']),
                            ', '.join('%.2f' % m[0] for m in moved),
                            ', '.join('%.2f' % m[1] for m in moved),
                            float(complement_shift),
                        ),
                        flush=True,
                    )
            positions = (
                np.asarray(orbital_positions, dtype=float)
                if orbital_positions is not None
                else orbital_positions_from_data(self.data_controller)
            )
            if positions is None and self.rank == 0:
                print(
                    'WARNING: no orbital positions found; all orbitals are placed at the origin '
                    '(pass orbital_positions for a multi-site cell).'
                )
            energy = np.linspace(emin, emax, ne)
            slab = None
            if twoD:
                slab = float(slab_height) if slab_height else alat * float(np.linalg.norm(at[2]))
            ops_cryst = None
            if symmetry is not False and symmetry is not None:
                from .utils.point_groups import fractional_k_from_cartesian

                if symmetry is True:
                    if 'sym_rot' in arrays and arrays['sym_rot'] is not None:
                        rot = np.asarray(arrays['sym_rot'], dtype=float)
                        keep = np.ones(rot.shape[0], dtype=bool)
                        if 'sym_TR' in arrays and arrays['sym_TR'] is not None:
                            keep = ~np.asarray(arrays['sym_TR'], dtype=bool)
                        ops_cryst = rot[keep]
                    elif self.rank == 0 and attr.get('verbose', False):
                        print('Nonlinear optics: no symmetry operations found, full grid')
                else:
                    cart = np.asarray(symmetry, dtype=float).reshape(-1, 3, 3)
                    ops_cryst = fractional_k_from_cartesian(
                        cart, np.asarray(arrays['b_vectors'], dtype=float)
                    )
            dipoles = None
            if position_dipoles:
                from .hamiltonian.position_dipoles import position_dipole_operator

                level = position_dipoles if isinstance(position_dipoles, str) else 'full'
                dipoles = position_dipole_operator(
                    self.data_controller, np.asarray(arrays['b_vectors'], dtype=float), alat,
                    level=level,
                )  # fmt: skip
                if self.rank == 0 and attr.get('verbose', False):
                    print('Nonlinear optics: position dipoles (%s) in r and r_{;a}' % level)
            # metals: the density-matrix engine (Fermi-surface terms) for the SHG and the photocurrent
            edges = [
                channel_band_edges(
                    HRs,
                    at,
                    alat,
                    positions,
                    nelec_channel[ispin],
                    spin_factor,
                    ispin,
                    hopping_cutoff,
                )  # fmt: skip
                for ispin in range(nspin)
            ]
            metallic = any(e['metallic'] for e in edges)
            if fermi_surface not in ('auto', True, False):
                raise ValueError("fermi_surface must be 'auto', True or False")
            use_eom = metallic if fermi_surface == 'auto' else bool(fermi_surface)
            if isinstance(fermi_energy, str) and fermi_energy != 'neutral':
                raise ValueError("fermi_energy must be a number, None or 'neutral'")
            neutral_requested = isinstance(fermi_energy, str)
            dft_level_default = fermi_energy is None and use_eom and metallic
            mu = None if neutral_requested else fermi_energy
            neutral_level = None
            if (neutral_requested or dft_level_default) and not (
                use_eom and float(temperature) <= 0.0
            ):
                from .spectrum.fermi_level import neutral_level_differs

                try:
                    neutral_level = self._charge_neutral_records(
                        nk, float(temperature), nelec=nelec, HRs=HRs,
                        hopping_cutoff=hopping_cutoff, kblock=int(kblock),
                        caller='nonlinear_optics',
                        symmetry=(ops_cryst if ops_cryst is not None else False),
                    )[0]['fermi_level_ev']  # fmt: skip
                except (KeyError, ValueError) as error:
                    if neutral_requested:
                        raise
                    if self.rank == 0:
                        print('Note: charge-neutral Fermi level not checked (%s)' % error)
                if neutral_level is None:
                    pass
                elif neutral_requested and (metallic or float(temperature) > 0.0):
                    mu = neutral_level
                elif dft_level_default and neutral_level_differs(neutral_level, temperature):
                    if self.rank == 0:
                        print(
                            'WARNING: fermi_energy is the DFT Fermi level (0.0), but the bands are '
                            'charge neutral at %+.1f meV (%g K, %s grid): the DFT Fermi level '
                            'carries the smearing and the k-grid of the DFT run (an nscf run '
                            "recomputes it on its own grid). Pass fermi_energy='neutral' to use "
                            'the charge-neutral level, or an explicit value.'
                            % (1000.0 * neutral_level, float(temperature),
                               'x'.join(str(int(n)) for n in nk)),
                            flush=True,
                        )  # fmt: skip
            if use_eom:
                if molecule:
                    raise ValueError('molecule=True is for insulators: set fermi_surface=False')
                if metallic and mu is None:
                    mu = 0.0  # PAOFLOW Hamiltonians are referred to the DFT Fermi level
                if float(temperature) <= 0.0:
                    raise ValueError(
                        'the Fermi-surface terms need a smooth occupation: pass the electronic '
                        'temperature (K), e.g. temperature=300'
                    )
                if self.rank == 0:
                    tau_text = (
                        'gamma = eta' if relaxation_time is None
                        else ('tau(e)' if callable(relaxation_time)
                              else 'tau = %g fs' % float(relaxation_time))
                    )  # fmt: skip
                    print(
                        'Nonlinear optics: %s channel, density-matrix engine with the Fermi-surface '
                        'terms (Fermi energy %.3f eV, %g K, %s)'
                        % ('metallic' if metallic else 'insulating', 0.0 if mu is None else mu,
                           float(temperature), tau_text)
                    )  # fmt: skip
            want_delta = tuple(w for w in want if not (use_eom and w == 'shg'))
            per_spin = []
            for ispin in range(nspin):
                common = dict(
                    components=components, eta=eta, scissor=scissor, temperature=temperature,
                    fermi_energy=mu, degeneracy_tol=degeneracy_tol, spin_factor=spin_factor,
                    ispin=ispin, kblock=kblock, hopping_cutoff=hopping_cutoff,
                    position_dipoles=dipoles, symmetry_ops_cryst=ops_cryst, comm=self.comm,
                    progress=bool(attr.get('verbose', False)), window_top=nlo_window,
                )  # fmt: skip
                args = (HRs, at, alat, volume, positions, nelec_channel[ispin], nk, energy)
                result = None
                if want_delta:
                    result = nonlinear_optical_spectra(
                        *args, smearing=smearing, adaptive_smearing=adaptive_smearing, want=want_delta,
                        shg_bin=shg_bin, shg_terms=bool(shg_terms), **common,
                    )  # fmt: skip
                if use_eom:
                    eom_kwargs = dict(
                        common,
                        relaxation_time=relaxation_time,
                        adaptive_smearing=adaptive_smearing,
                        coherence_damping=float(coherence_damping),
                    )
                    if 'shg' in want:
                        shg = density_matrix_spectra(*args, response='shg', **eom_kwargs)
                        result = result if result is not None else dict(shg)
                        result['shg'] = shg['shg']
                        result['shg_terms'] = shg['channels']
                    if 'shift' in want or 'injection' in want:
                        dc = density_matrix_spectra(*args, response='dc', **eom_kwargs)
                        result = result if result is not None else dict(dc)
                        result['photocurrent'] = dc['dc']
                        result['photocurrent_channels'] = dc['channels']
                per_spin.append(result)
            total = dict(per_spin[0])
            if nspin == 2:
                for key in ('shift', 'shiftm', 'injectc', 'injectm', 'shg', 'photocurrent'):
                    if key in total:
                        total[key] = per_spin[0][key] + per_spin[1][key]
                for key in ('shg_terms', 'photocurrent_channels'):
                    if key in total:
                        total[key] = {
                            term: per_spin[0][key][term] + per_spin[1][key][term]
                            for term in per_spin[0][key]
                        }
                for ispin, result in enumerate(per_spin):
                    write_nonlinear_outputs(
                        self.data_controller, result, slab, suffix='_%d' % ispin
                    )
            if molecule:
                from .response.molecular_nlo import ionic_charges_from_data, molecular_summary

                pos_bohr = positions @ at * alat
                nocc_channels = [
                    int(round(float(nelec_channel[s]) / spin_factor)) for s in range(nspin)
                ]
                ionic = ionic_charges_from_data(self.data_controller)
                if ionic is None and self.rank == 0:
                    print(
                        'WARNING: no ionic charges (basis list / UPF files): the ground-state dipole '
                        'is the electronic part only and beta_parallel is origin-dependent'
                    )
                mol = molecular_summary(
                    total, HRs[:, :, 0, 0, 0, :], pos_bohr, positions, volume, nocc_channels,
                    spin_factor, ionic=ionic,
                )  # fmt: skip
                violations = mol.pop('minimum_image_violations')
                total.update(mol)
                if 'beta_parallel_au' in total:  # collective writers (barrier inside): every rank
                    self.data_controller.write_file_row_col(
                        'beta_molecular.dat', energy, total['beta_parallel_au'].real
                    )
                    self.data_controller.write_file_row_col(
                        'beta_hrs.dat', energy, total['beta_hrs_au']
                    )
                    self.data_controller.write_file_row_col(
                        'beta_depolarization.dat', energy, total['depolarization_ratio']
                    )
                if self.rank == 0:
                    if violations:
                        worst = max(violations, key=lambda v: v[2])
                        print(
                            'WARNING: %d orbital pairs couple across more than 0.45 of the box '
                            '(largest |H_ij| %.3f eV between orbitals %d and %d at %.2f of a '
                            'lattice vector): enlarge the box, the minimum-image operators are '
                            'not exact' % (len(violations), worst[2], worst[0], worst[1], worst[3])
                        )
            if molecule and coupling and coupling != 'none':
                import os

                from .response.coupled_response import coupled_molecule
                from .response.molecular_nlo import beta_parallel, hrs_quantities

                opts = dict(coupling_options or {})
                energies_c = np.atleast_1d(
                    np.asarray(opts.pop('energies_ev', [0.0, 0.5 * emax]), dtype=float)
                )
                eta_c = float(opts.pop('eta_ev', eta))
                coupled = {}
                for name in ('none', coupling):  # collective: the solves are split over the ranks
                    coupled[name] = coupled_molecule(
                        self.data_controller, HRs, pos_bohr, dipoles, nocc_channels,
                        spin_factor, name, eta_c, energies_c, scissor_ev=scissor,
                        progress=bool(attr.get('verbose', False)), comm=self.comm, **opts,
                    )  # fmt: skip
                mu = np.asarray(total['dipole_ebohr'], dtype=float)
                for name, res in coupled.items():
                    tensor = np.moveaxis(res['beta_T'], 0, -1)  # (3, 3, 3, ne)
                    res['beta_parallel_au'] = beta_parallel(tensor, mu)
                    hrs = hrs_quantities(tensor)
                    res['beta_hrs_au'] = hrs['beta_hrs']
                    res['depolarization_ratio'] = hrs['depolarization_ratio']
                    if 'beta_T_static' in res:
                        res['beta_parallel_static_au'] = float(
                            beta_parallel(res['beta_T_static'], mu)
                        )
                        res['beta_hrs_static_au'] = float(
                            hrs_quantities(res['beta_T_static'])['beta_hrs']
                        )
                total['coupled'] = coupled
                ipa, cpl = coupled['none'], coupled[coupling]
                table = np.stack(
                    [
                        energies_c,
                        ipa['beta_parallel_au'].real, cpl['beta_parallel_au'].real,
                        ipa['beta_parallel_au'].imag, cpl['beta_parallel_au'].imag,
                        ipa['beta_hrs_au'], cpl['beta_hrs_au'],
                        ipa['depolarization_ratio'], cpl['depolarization_ratio'],
                    ],
                    axis=1,
                )  # fmt: skip
                if self.rank == 0:
                    np.savetxt(
                        os.path.join(attr['opath'], 'beta_coupled.dat'), table,
                        header='photon energy (eV); beta_parallel re (independent-particle, %s); '
                        'beta_parallel im (ipa, %s); beta_HRS (ipa, %s); depolarisation ratio '
                        '(ipa, %s); a.u., Taylor convention' % ((coupling,) * 4),
                        fmt='%.6e',
                    )  # fmt: skip
                    if 'beta_parallel_static_au' in cpl:
                        with open(
                            os.path.join(attr['opath'], 'beta_coupled_static.dat'), 'w'
                        ) as fh:
                            fh.write(
                                '# finite-field static beta (a.u., Taylor): beta_parallel '
                                'beta_HRS, independent-particle then %s\n%.6e %.6e\n%.6e %.6e\n'
                                % (
                                    coupling,
                                    ipa['beta_parallel_static_au'], ipa['beta_hrs_static_au'],
                                    cpl['beta_parallel_static_au'], cpl['beta_hrs_static_au'],
                                )
                            )  # fmt: skip
                    ratio = np.abs(cpl['beta_parallel_au']) / np.maximum(
                        np.abs(ipa['beta_parallel_au']), 1.0e-300
                    )
                    print(
                        'Nonlinear optics (molecule, coupled %s): beta_parallel at %s eV: '
                        'independent-particle %s, coupled %s a.u. (ratio %s); static finite-field '
                        '%s -> %s'
                        % (
                            coupling, np.round(energies_c, 3),
                            np.round(ipa['beta_parallel_au'].real, 1),
                            np.round(cpl['beta_parallel_au'].real, 1), np.round(ratio, 3),
                            (
                                '%.1f' % ipa['beta_parallel_static_au']
                                if 'beta_parallel_static_au' in ipa
                                else 'skipped'
                            ),
                            (
                                '%.1f' % cpl['beta_parallel_static_au']
                                if 'beta_parallel_static_au' in cpl
                                else 'skipped'
                            ),
                        ),
                        flush=True,
                    )  # fmt: skip
            written = write_nonlinear_outputs(self.data_controller, total, slab)
            attr['nonlinear_optics'] = {
                'nk': tuple(int(n) for n in nk), 'eta_ev': float(eta), 'scissor_ev': float(scissor),
                'components': list(total['components']), 'nocc': int(total['nocc']),
                'gap_ev': float(total['gap_ev']), 'twoD': bool(twoD), 'slab_height_bohr': slab,
                'position_dipoles': (level if position_dipoles else False),
                'symmetry': total.get('symmetry'), 'molecule': bool(molecule),
                'coupling': (coupling if molecule else None),
                'complement_shift_ev': (complement_shift if molecule else None),
                'shg_terms': bool(shg_terms and 'shg' in want),
                'fermi_surface': bool(use_eom), 'metallic': bool(metallic),
                'fermi_energy_ev': mu, 'temperature_k': float(temperature),
                'fermi_energy_source': (
                    'neutral' if neutral_requested
                    else ('dft' if dft_level_default
                          else ('given' if fermi_energy is not None else 'band_index'))
                ),
                'charge_neutral_fermi_level_ev': neutral_level,
                'relaxation_time_fs': (
                    'callable' if callable(relaxation_time)
                    else (None if relaxation_time is None else float(relaxation_time))
                ),
                'coherence_damping': (float(coherence_damping) if use_eom else None),
            }  # fmt: skip
            if self.rank == 0 and molecule and 'beta_T_au' in total:
                i0 = int(np.argmin(np.abs(energy)))
                tensor_label = ', '.join(
                    '%s %.1f' % (c, total['beta_T_au'][ic, i0].real)
                    for ic, c in enumerate(total['components'])
                    if abs(total['beta_T_au'][ic, i0].real)
                    > 1.0e-3 * np.abs(total['beta_T_au'][:, i0]).max()
                )
                print(
                    'Nonlinear optics (molecule): dipole (%.3f, %.3f, %.3f) e bohr = %.2f D; at %.2f eV '
                    'beta_T (a.u., Taylor, electrons): %s; beta_parallel %.1f, beta_HRS %.1f, '
                    'depolarisation ratio %.2f'
                    % (*total['dipole_ebohr'], np.linalg.norm(total['dipole_ebohr']) * 2.541746, energy[i0], tensor_label,
                       total['beta_parallel_au'][i0].real, total['beta_hrs_au'][i0],
                       total['depolarization_ratio'][i0])
                )  # fmt: skip
            if self.rank == 0:
                sym = total.get('symmetry')
                print(
                    'Nonlinear optics: %d occupied bands, %s, '
                    'scissor %.3f eV, %d k-points%s, %s; wrote %d files'
                    % (total['nocc'],
                       ('metallic: bands %d and %d overlap by %.3f eV' % (
                           edges[0]['nocc'], edges[0]['nocc'] + 1,
                           edges[0]['vbm'] - edges[0]['cbm'])
                        if metallic else 'gap %.3f eV (direct %.3f eV)' % (
                            total['gap_ev'], total['direct_gap_ev'])),
                       scissor,
                       int(np.prod(nk)),
                       (' (%d irreducible, %d operations)' % (sym['k_irreducible'], sym['operations'])
                        if sym else ''),
                       ', '.join(want), len(written))
                )  # fmt: skip
        except Exception as e:
            self.report_exception('nonlinear_optics')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Nonlinear Optics')
        return total

    def coupled_optical_response(
        self,
        nk,
        kernels='all',
        dielectric=True,
        emin=0.0,
        emax=5.0,
        ne=51,
        second_harmonic=False,
        shg_energies=(0.1,),
        components=('xyz',),
        directions='x',
        eta=0.1,
        scissor=0.0,
        lrc_alpha=0.2,
        bootstrap_alpha=None,
        position_dipoles=True,
        degeneracy_tol=1.0e-4,
        cache_gb=8.0,
        low_memory=False,
        fermi_energy=None,
        temperature=0.0,
        relaxation_time=None,
    ):
        r"""Dielectric function and SHG of a crystal with local fields and exchange-correlation kernels.

        The macroscopic response of the self-consistent (TDDFT-level) equation of motion of the
        density matrix in the PAO basis, at a series of nested kernel levels: independent
        particles, + local fields (the G ≠ 0 Hartree potential of the induced density), + ALDA,
        + a long-range kernel :math:`-\alpha/q^2` on top of Hartree + ALDA (the empirical LRC
        :math:`\alpha` or the RPA bootstrap, two alternatives). The difference between two levels
        is what that term does to the response. Call it right after ``pao_hamiltonian()`` (it
        interpolates ``HRs`` on the dense grid itself) with the internal projections.

        Parameters
        ----------
        nk : tuple of int
            Dense k-grid (the full grid: the induced density breaks the point group).
        kernels : 'all', str or sequence of str, optional
            Levels of :data:`~PAOFLOW.response.coupled_crystal.CRYSTAL_KERNELS`: ``'none'``,
            ``'hartree'``, ``'hartree+alda'``, ``'hartree+alda+lrc'``,
            ``'hartree+alda+bootstrap'``.
        dielectric : bool, optional
            Compute :math:`\epsilon_M(\omega)` on ``np.linspace(emin, emax, ne)`` (eV).
        emin, emax : float, optional
        ne : int, optional
        second_harmonic : bool, optional
            Compute :math:`\chi^{(2)}(-2\omega;\omega,\omega)` at ``shg_energies`` (eV, fundamental).
        shg_energies : sequence of float, optional
        components : 'all', 'diag' or sequence, optional
            SHG tensor components, as in :meth:`nonlinear_optics`.
        directions : str or sequence, optional
            Field directions of the dielectric tensor: ``'x'``, ``'xyz'``, ``'diag'`` or a list of
            0, 1, 2. One direction is enough for cubic crystals.
        eta : float, optional
            Broadening (eV), the same :math:`i\eta` in every resonance.
        scissor : float, optional
            Rigid shift of the conduction bands (eV).
        lrc_alpha : float, optional
            :math:`\alpha` of the LRC level (Botti *et al.* 2004: 0.2 for GaAs).
        bootstrap_alpha : float, optional
            :math:`\alpha` of the bootstrap level; default from the static independent-particle
            and local-field constants, :math:`4\pi\,\epsilon_M^{-1}(0)/[\epsilon_{\rm IPA}(0) - 1]`.
        position_dipoles : bool or {'full', 'intra-atomic'}, optional
            Löwdin position dipoles in the interband position matrix (default on: the
            validated setting; they make the result independent of the basis).
        degeneracy_tol : float, optional
            Bands closer than it are treated as degenerate (eV).
        cache_gb : float, optional
            Memory per rank for the cached periodic-part tables on the cell grid.
        low_memory : bool, optional
            Store the periodic parts and their tables in single precision (half the memory;
            slower per k-point on some machines).

        Returns
        -------
        dict
            Of :func:`~PAOFLOW.response.coupled_crystal.coupled_optical_spectra`: ``'epsilon'``
            and ``'chi'`` per level, ``'static_epsilon'``, ``'alpha_lrc'``, ``'alpha_boot'``;
            ``None`` on failure when ``abort_on_exception`` is off. Writes
            ``cepsr_<tag>_<bb>.dat``, ``cepsi_<tag>_<bb>.dat``, ``cshgr/cshgi/cshga_<tag>_<abc>.dat``
            (``<tag>``: ``ipa``, ``lf``, ``alda``, ``lrc``, ``boot``) and ``coupled_response.dat``,
            and stores the run parameters in ``attr['coupled_optical_response']``.

        Raises
        ------
        KeyError
            Without ``HRs`` (call after ``pao_hamiltonian()``).
        ValueError
            Without the internal projections (the periodic parts come from the PAO basis
            functions) or for an unknown kernel level.
        NotImplementedError
            For spin-polarised or spin-orbit runs (one spin channel only), and for the second
            order of a metal.

        Metals (bands at the band-index cut overlap): the occupations are Fermi-Dirac at
        ``fermi_energy`` and ``temperature`` (K, required), and the
        intraband (Drude) density :math:`i f'\,\mathbf v\cdot\mathbf E/(\omega + i\gamma)` adds to
        the response (its current to the macroscopic polarization, its density to the local
        fields); :math:`\gamma = \hbar/` ``relaxation_time`` (fs; constant or a function of the
        band energy), or ``eta``. ``kernels='all'`` means ``none``, ``hartree``, ``hartree+alda``
        for a metal (the long-range kernels are for insulators); no static point.
        ``fermi_energy`` defaults to 0, the DFT Fermi level; the run then counts the electrons of
        the bands on ``nk`` at ``temperature`` (:meth:`charge_neutral_fermi_level`) and warns when
        the charge-neutral level differs by more than max(5 meV, kT/2).
        ``fermi_energy='neutral'`` uses that level (an insulating channel keeps its band-index
        occupations).

        Notes
        -----
        Validated on GaAs (norm-conserving, pseudo-atomic extended basis, position dipoles,
        scissor 0.86 eV): :math:`\epsilon_\infty` 11.28 / 10.30 / 10.73 / 11.71 (bootstrap) /
        12.51 (LRC) at 32³ against the measured 10.9, and the E₁ and E₂ peak heights within
        2 and 4 % at the bootstrap level; see ``docs/internals/nonlinear-optics.md``. Each level
        is a GMRES solve per energy and direction (several per SHG energy); the cost per k-point
        and matrix-vector product is that of a few FFTs of the cell grid. With ultrasoft or PAW
        pseudopotentials the periodic parts lack the augmentation charge (a warning is printed).
        """
        import numpy as np

        from .response import coupled_crystal as cc
        from .response.nonlinear_optics import parse_components

        arrays, attr = self.data_controller.data_dicts()
        results = None
        try:
            if 'HRs' not in arrays:
                raise KeyError(
                    "coupled_optical_response needs 'HRs': call it after pao_hamiltonian() and "
                    'before interpolated_hamiltonian() / pao_eigh() (or keep free_HRs=False).'
                )
            if 'basis' not in arrays:
                raise ValueError(
                    'coupled_optical_response needs the internal projections '
                    '(projections(basispath=..., configuration=...)): the periodic parts of the '
                    'Bloch functions are built from the PAO basis functions'
                )
            if attr.get('dftSO', False) or arrays['HRs'].shape[-1] != 1:
                raise NotImplementedError(
                    'coupled_optical_response: one spin channel without spin-orbit coupling only'
                )
            if arrays.get('augmentation') is not None and self.rank == 0:
                print(
                    'WARNING: ultrasoft / PAW pseudopotentials: the periodic parts of the coupled '
                    'response lack the augmentation charge (validated with norm-conserving ones)'
                )
            if isinstance(kernels, str):
                levels = list(cc.CRYSTAL_KERNELS) if kernels == 'all' else [kernels]
            else:
                levels = list(kernels)
            axis = {'x': 0, 'y': 1, 'z': 2}
            if isinstance(directions, str):
                dirs = (0, 1, 2) if directions == 'diag' else tuple(axis[c] for c in directions)
            else:
                dirs = tuple(int(b) for b in directions)
            comps = parse_components(components)
            dtype = np.complex64 if low_memory else np.complex128
            verbose = bool(attr.get('verbose', False)) and self.rank == 0
            from .hamiltonian.bloch_derivatives import orbital_positions_from_data
            from .response.density_matrix_response import channel_band_edges

            spin_factor = 1.0 if attr.get('dftSO', False) else 2.0  # as build_crystal_channel
            metallic = channel_band_edges(
                arrays['HRs'], np.asarray(arrays['a_vectors'], dtype=float), float(attr['alat']),
                orbital_positions_from_data(self.data_controller), float(attr['nelec']), spin_factor,
            )['metallic']  # fmt: skip
            if isinstance(fermi_energy, str) and fermi_energy != 'neutral':
                raise ValueError("fermi_energy must be a number, None or 'neutral'")
            neutral_requested = isinstance(fermi_energy, str)
            dft_level_default = fermi_energy is None and metallic
            mu = None if neutral_requested else fermi_energy
            neutral_level = None
            if neutral_requested or (dft_level_default and float(temperature) > 0.0):
                from .spectrum.fermi_level import neutral_level_differs

                try:
                    neutral_level = self._charge_neutral_records(
                        nk, float(temperature), caller='coupled_optical_response'
                    )[0]['fermi_level_ev']
                except (KeyError, ValueError) as error:
                    if neutral_requested:
                        raise
                    if self.rank == 0:
                        print('Note: charge-neutral Fermi level not checked (%s)' % error)
                if neutral_level is None:
                    pass
                elif neutral_requested and metallic:
                    mu = neutral_level
                elif dft_level_default and neutral_level_differs(neutral_level, temperature):
                    if self.rank == 0:
                        print(
                            'WARNING: fermi_energy is the DFT Fermi level (0.0), but the bands are '
                            'charge neutral at %+.1f meV (%g K, %s grid): the DFT Fermi level '
                            'carries the smearing and the k-grid of the DFT run (an nscf run '
                            "recomputes it on its own grid). Pass fermi_energy='neutral' to use "
                            'the charge-neutral level, or an explicit value.'
                            % (1000.0 * neutral_level, float(temperature),
                               'x'.join(str(int(n)) for n in nk)),
                            flush=True,
                        )  # fmt: skip
            if metallic:
                mu = 0.0 if mu is None else mu
                if kernels == 'all':
                    levels = list(cc.CRYSTAL_KERNELS[:3])
                if self.rank == 0:
                    print(
                        'Coupled optical response: metallic channel, Drude term at %.3f eV, %g K '
                        '(levels %s)' % (mu, float(temperature), ', '.join(levels))
                    )
            grid = np.linspace(emin, emax, int(ne))
            if metallic:
                grid = grid[grid > 0.0]  # the Drude term has no static limit
            channel = cc.build_crystal_channel(
                self.data_controller, tuple(int(n) for n in nk), scissor_ev=scissor,
                position_dipoles=position_dipoles, degeneracy_tol=degeneracy_tol,
                coeff_dtype=dtype, comm=self.comm, progress=verbose,
                fermi_energy=mu, temperature=temperature, relaxation_time=relaxation_time,
            )  # fmt: skip
            results = cc.coupled_optical_spectra(
                channel, levels,
                dielectric_energies_ev=(grid if dielectric else None),
                shg_energies_ev=(list(shg_energies) if second_harmonic else None),
                components=comps, directions=dirs, eta_ev=eta, lrc_alpha=lrc_alpha,
                alpha_boot=bootstrap_alpha, cache_gb=cache_gb, cache_dtype=dtype, progress=verbose,
            )  # fmt: skip
            written = cc.write_coupled_outputs(self.data_controller, results)
            attr['coupled_optical_response'] = {
                'nk': tuple(int(n) for n in nk), 'levels': levels, 'eta_ev': float(eta),
                'scissor_ev': float(scissor), 'alpha_lrc': results['alpha_lrc'],
                'alpha_boot': results['alpha_boot'], 'position_dipoles': position_dipoles,
                'static_epsilon': dict(results['static_epsilon']),
                'metallic': bool(metallic), 'fermi_energy_ev': mu,
                'fermi_energy_source': (
                    'neutral' if neutral_requested
                    else ('dft' if dft_level_default
                          else ('given' if fermi_energy is not None else 'band_index'))
                ),
                'charge_neutral_fermi_level_ev': neutral_level,
                'temperature_k': float(temperature),
                'relaxation_time_fs': (
                    'callable' if callable(relaxation_time)
                    else (None if relaxation_time is None else float(relaxation_time))
                ),
            }  # fmt: skip
            if self.rank == 0:
                static = ', '.join(
                    '%s %.3f' % (cc.KERNEL_TAGS[level], value)
                    for level, value in results['static_epsilon'].items()
                )
                print(
                    'Coupled optical response: %d k-points, %d orbitals, grid %s, levels %s; static '
                    'eps_%s %s%s; wrote %d files'
                    % (int(np.prod(nk)), channel.n, 'x'.join(str(n) for n in channel.nr),
                       ', '.join(cc.KERNEL_TAGS[level] for level in levels), 'xyz'[dirs[0]] * 2,
                       static or '(no static point)',
                       ('; bootstrap alpha %.4f' % results['alpha_boot']
                        if 'hartree+alda+bootstrap' in levels else ''),
                       len(written))
                )  # fmt: skip
        except Exception as e:
            self.report_exception('coupled_optical_response')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Coupled Optical Response')
        return results

    @sparse_shared
    def jdos(
        self,
        delta: float = 0.1,
        emin: float = 0.0,
        emax: float = 10.0,
        ne: int = 501,
        jdos_smeartype: str = 'gauss',
    ) -> None:
        """Joint density of states: the number of vertical transitions at each photon energy.

        Parameters
        ----------
        delta : float, optional
            Broadening of each transition (eV), used unless a broadening is already set.
        emin : float, optional
            Lowest photon energy (eV).
        emax : float, optional
            Highest photon energy (eV).
        ne : int, optional
            Number of photon energies between ``emin`` and ``emax``.
        jdos_smeartype : str, optional
            Line shape of a transition: ``'gauss'`` or ``'lorentz'``.

        Returns
        -------
        None
            Writes ``jdos.dat`` (``jdos_0.dat`` and ``jdos_1.dat`` for a collinear magnet): photon
            energy and JDOS, normalized as a distribution of the transitions.

        Notes
        -----
        .. math::

            J(\\omega) \\propto \\sum_{nm\\mathbf{k}} w_{\\mathbf{k}} (f_{n\\mathbf{k}}
            - f_{m\\mathbf{k}}) \\, \\delta(E_{m\\mathbf{k}} - E_{n\\mathbf{k}} - \\hbar\\omega)

        over the eigenvalues, k-points and weights of the DFT save (all its bands), not the PAO
        bands: the interpolation does not change it, and a model, which has no save, cannot use it.
        """
        from .response.do_epsilon import do_jdos

        _, attr = self.data_controller.data_dicts()
        if 'delta' not in attr:
            attr['delta'] = delta

        try:
            ene = np.linspace(emin, emax, ne)
            do_jdos(self.data_controller, ene, jdos_smeartype)
        except Exception as e:
            self.report_exception('joint density of states')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Joint density of states')

    @sparse_base_cell(modifies=False)
    def find_weyl_points(
        self,
        symmetrize: bool | None = None,
        test_rad: float = 0.01,
        search_grid: list[int] = [8, 8, 8],
    ) -> None:
        """Search the Brillouin zone for Weyl points: touchings of the highest occupied band and the
        next one.

        Parameters
        ----------
        symmetrize : bool, optional
            Expand the candidates to their symmetry images (the symmetry operations of the save).
            None keeps the setting of :meth:`pao_hamiltonian`.
        test_rad : float, optional
            Radius of the sphere of the chirality check (fractional units); the check uses 0.005.
        search_grid : list of int, optional
            Number of boxes along each reciprocal vector for the gap minimisation.

        Returns
        -------
        None
            Writes ``weyl_points.dat``: each point in Cartesian coordinates (2π/alat), its
            chirality (the Chern number on a small sphere, ``?`` without Z2Pack) and its energy.

        Notes
        -----
        The gap :math:`E_{N+1}(\\mathbf{k}) - E_N(\\mathbf{k})` (:math:`N` the number of electrons)
        is minimised from every box of the search grid; minima below the tolerance are candidates.
        With the optional ``z2pack`` and ``tbmodels`` packages each candidate gets the Chern number
        of the occupied bands on a sphere around it, read from the ``hamiltonian.dat`` that
        :meth:`write_Hamiltonian` writes: call that first.

        Sparse run: supported at the base cell only (before ``doubling_Hamiltonian``,
        ``interpolated_hamiltonian`` and the properties); the search runs on the dense ``H(R)``
        rebuilt from the bond list.
        """
        from .topology.do_find_Weyl import find_weyl

        try:
            if symmetrize is not None:
                self.data_controller.data_attributes['symmetrize'] = symmetrize
            find_weyl(self.data_controller, test_rad, search_grid)

        except Exception as e:
            self.report_exception('pao_hamiltonian')
            if self.data_controller.data_attributes['abort_on_exception']:
                raise e

        self.report_module_time('Weyl Search')

    @sparse_override
    def ipr(self, fname='ipr'):
        r"""
        Compute the inverse partiticipation ratio (IPR) from PAO eigenstates

        .. math::

            \text{IPR}_{nk} = \frac{\sum_n |v_{nk}|^4}{(\sum_n |v_{nk}|^2)^2}

        where n is the band index and k the k-point

        The final shape is (nspin,nkpts,nbands,3),
        where the last axis gives: 0 as the k-point coordinate,
        1 the band energy, and
        2 the inverse partition ratio

        The result in saved to a ipr.npy file.
        To open the file one should use:
        `ipr = np.load('ipr.npy')`

        """

        from os.path import join

        from .response.do_ipr import inverse_participation_ratio

        arry, attr = self.data_controller.data_dicts()

        try:
            arry['ipr'] = inverse_participation_ratio(self.data_controller)
            if self.rank == 0:
                np.save(join(attr['opath'], fname + '.npy'), arry['ipr'])

        except Exception as e:
            self.report_exception('ipr')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Inverse Participation Ratio (IPR)')

    @sparse_override
    def berry_phase(
        self,
        kspace_method='path',
        berry_path=None,
        high_sym_points=None,
        kpath_funct=None,
        nk1=100,
        nk2=100,
        closed=True,
        method='berry',
        sub=None,
        occupied=True,
        kradius=None,
        kcenter=[0.0, 0.0, 0.0],
        kxlim=(-0.5, 0.5),
        kylim=(-0.5, 0.5),
        eigvals=False,
        fname='berry_phase',
        contin=False,
    ):
        """
        Compute the Berry phase using the discretized formula.
        See R. Resta, Rev. Mod. Phys. 66, 899 (1994) and R. Resta, J. Phys.: Condens. Matter 22, 123201 (2010)

        Arguments:
            kspace_method (str): method used to sample the BZ:
                                 \\*'path': 1D path along the BZ;
                                 \\*'track': 1D path along x direction for several points in the y direction;
                                 \\*'circle': circular path around a k-point, given center and radius;
                                 \\*'square': retangular region with nk1 points along x and nk2 points along y. Region defined given x and y start and end points or full BZ.

            berry_path (str): A string representing the band path to follow. The first and last k-point must not be the same.
            berry_high_sym_points (dictionary): A dictionary with symbols of high symmetry points as keys and length 3 numpy arrays containg the location of the symmetry points as values.
            nk (int): Number of k-points to include in the path
            closed (bool, optional): whether or not to include the connection of the last and first points in the loop
            method (str, {'berry','zak'}): 'berry' uses the eigenvectors of H(k) in PAOFLOW's lattice gauge
                (H(k + G) = H(k)): invariants are right, positions lack the orbital centres. 'zak' uses the
                cell-centred states exp(-2 pi i k.s_n) c_n(k) (s_n the crystal coordinates of orbital n) and
                closes the loop with the state at k_0 + G: across the zone, phase / 2 pi is the Wannier
                centre along the loop. See J. Zak, Phys. Rev. Lett. 62, 2747 (1989)

            sub (None or list of int, optional): index of selected bands to calculate the Berry phase
            occupied (bool, optional): calculate the Berry phase over all occupied bands (if set to True, sub is set to None):
                the lowest nelec / spin factor bands (nelec electrons; spin factor 2 without spin-orbit
                coupling for nspin = 1, else 1; nspin = 2: the bands of channel 0 below the Fermi level)
            kxlim (tuple, float): start and end points in x direction for sampling the BZ, used when kspace_method='square' .
            kylim (tuple, float): start and end points in y direction for sampling the BZ, used when kspace_method='square' .
            eigvals (bool, optional): return and write the eigenphases of the loop (the hybrid Wannier
                centres x 2 pi) to <fname>.dat ('path': one row; 'track': one row per transverse point)
            eigvecs (bool, optional): write overlap matrix eigenvectors
            save_prd (bool, optional): save overlap matrix
            fname (str, optional): filename to save the berry phase results
            contin (bool, optional): make berry phase continuous by fixing 2pi shifts

        Returns:
            Berry/Zak phase

        """
        from .topology.do_berry_phase import berry_phase_settings, do_berry_phase

        attr = self.data_controller.data_attributes

        berry_phase_settings(
            self.data_controller,
            kspace_method=kspace_method,
            berry_path=berry_path,
            high_sym_points=high_sym_points,
            kpath_funct=kpath_funct,
            nk1=nk1,
            nk2=nk2,
            closed=closed,
            method=method,
            sub=sub,
            occupied=occupied,
            kradius=kradius,
            kcenter=kcenter,
            kxlim=kxlim,
            kylim=kylim,
            eigvals=eigvals,
            fname=fname,
            contin=contin,
        )

        try:
            do_berry_phase(self)

        except Exception as e:
            self.report_exception('berry_phase')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Berry phase')

    def phonon_setup(
        self,
        supercell_matrix,
        primitive_matrix=None,
        displacement_distance=0.01,
        q_mesh=None,
        q_path=None,
    ):
        """Initialise the phonopy interface (Stage 0: structure bridge).

        Converts the PAOFLOW structure into a ``phonopy`` unit cell, stores the
        phonon configuration on the ``DataController`` and creates the
        :class:`phonopy.Phonopy` object reused by subsequent phonon stages.

        Arguments:
            supercell_matrix: Supercell used for the finite-displacement
                force constants.  Accepts a scalar (isotropic diagonal),
                a length-3 sequence (anisotropic diagonal) or a 3x3 matrix.
            primitive_matrix (optional): Primitive-cell transformation passed
                to phonopy.  May be ``None``, ``'auto'`` or a 3x3 matrix.
            displacement_distance (float): Atomic displacement amplitude in
                Angstrom used to generate displaced supercells.
            q_mesh (optional): Default q-point mesh for DOS / thermal
                properties (used in later stages).
            q_path (optional): Default q-point path for the phonon dispersion
                (used in later stages).

        Returns:
            None
        """
        from .phonon.do_phonopy import init_phonopy

        arry, attr = self.data_controller.data_dicts()

        attr['phonon_supercell_matrix'] = supercell_matrix
        attr['phonon_primitive_matrix'] = primitive_matrix
        attr['phonon_displacement_distance'] = displacement_distance
        attr['phonon_q_mesh'] = q_mesh
        arry['phonon_q_path'] = q_path

        try:
            init_phonopy(self.data_controller)
        except Exception as e:
            self.report_exception('phonon_setup')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Phonon Setup')

    def phonons(
        self,
        supercell_matrix=None,
        primitive_matrix=None,
        displacement_distance=None,
        forces=None,
        phonon_dir='phonon',
        pp_dir=None,
        prefix=None,
        kgrid=None,
        ibrav=None,
        hubbard_file=None,
        hubbard_card=None,
        nac=False,
        born_file=None,
        born=None,
        dielectric=None,
        q_path=None,
        q_labels=None,
        q_npoints=101,
        mesh=None,
        do_bands=True,
        do_dos=True,
        do_thermal=False,
        t_min=0.0,
        t_max=1000.0,
        t_step=10.0,
        units='THz',
        fname='phonon',
    ):
        """Harmonic phonons via phonopy finite displacements (Stage 1).

        The routine operates in two phases:

        1. **Generate** (``forces=None``): build the phonopy object, create the
           displaced supercells and write a complete, ready-to-run Quantum
           ESPRESSO ``pw.x`` SCF input for each one
           (``<outputdir>/<phonon_dir>/supercell-NNN.in``).  Run ``pw.x`` on
           every input, then call this method again with ``forces=...``.

        2. **Analyse** (``forces`` provided): assemble the second-order force
           constants and compute the requested harmonic properties.

        Arguments:
            supercell_matrix: Supercell for the finite displacements (scalar,
                length-3 or 3x3).  Required on the first call; reused
                afterwards.
            primitive_matrix (optional): phonopy primitive transformation
                (``None`` -> identity, ``'auto'`` or a 3x3 matrix).
            displacement_distance (float, optional): Displacement amplitude in
                Bohr (default 0.01).
            forces: Force source for the analysis phase.  ``None`` -> only
                write the displaced-supercell inputs; ``'qe'`` -> harvest forces
                from ``supercell-NNN.out`` in ``phonon_dir``; a path string ->
                ingest an external ``FORCE_SETS``; an array
                ``(ndisp, natoms, 3)`` (Ry/au) -> use directly.
            phonon_dir (str): Sub-directory (under ``outputdir``) for the
                displaced supercells and ``FORCE_SETS``.
            pp_dir (str, optional): Pseudopotential directory written into the
                QE inputs (default: the DFT ``.save`` path).
            prefix (str, optional): QE ``prefix`` for the supercell runs.
            kgrid (optional): Explicit Monkhorst-Pack grid for the supercell
                (default: unit-cell grid scaled by the supercell multiplicity).
            ibrav (int, optional): Quantum ESPRESSO Bravais lattice index used
                to derive the default high-symmetry dispersion path when
                ``q_path`` is ``None`` (the QE ``.save`` does not record it).
            hubbard_file (str, optional): Path to a ``pw.x`` input whose
                new-style ``HUBBARD`` card is read and appended to every
                displaced-supercell input so the forces reflect the DFT+U
                electronic structure.  Only on-site ``U`` (manifold) parameters
                are kept; intersite ``V`` lines (cell-specific atom indices) are
                dropped.
            hubbard_card (str, optional): Explicit ``HUBBARD`` card text
                (overrides ``hubbard_file``).
            nac (bool): Apply the non-analytical term correction (LO-TO
                splitting near Gamma).  Requires ``born_file`` or both ``born``
                and ``dielectric``.
            born_file (str, optional): Path to a phonopy ``BORN`` file with the
                dielectric tensor and Born effective charges; takes precedence
                over ``born``/``dielectric`` when given.
            born (array_like, optional): Born effective charges
                ``(natom_prim, 3, 3)`` in units of the elementary charge.
            dielectric (array_like, optional): ``(3, 3)`` high-frequency
                dielectric tensor.
            q_path (optional): Dispersion path as a sequence of segments in
                fractional reciprocal coordinates; ``None`` -> path derived from
                ``ibrav`` (or automatic seekpath path if ``ibrav`` is unset).
            q_labels (optional): Tick labels matching ``q_path``.
            q_npoints (int): q-points per path segment.
            mesh (optional): q-mesh for DOS / thermal properties (default
                ``[20, 20, 20]``).
            do_bands, do_dos, do_thermal (bool): Properties to compute.
            t_min, t_max, t_step (float): Temperature grid (K) for thermal
                properties.
            units (str): Frequency units for outputs, ``'THz'`` or ``'cm-1'``.
            fname (str): Output filename prefix.

        Returns:
            None
        """
        from .phonon.do_phonopy import (
            attach_nac,
            compute_phonon_bands,
            compute_phonon_dos,
            compute_thermal_properties,
            generate_displacements,
            init_phonopy,
            produce_force_constants,
        )
        from .phonon.io import (
            harvest_qe_forces,
            ingest_force_sets,
            read_hubbard_card,
            write_displaced_supercells,
            write_force_sets,
        )

        arry, attr = self.data_controller.data_dicts()

        if supercell_matrix is not None:
            attr['phonon_supercell_matrix'] = supercell_matrix
        if primitive_matrix is not None:
            attr['phonon_primitive_matrix'] = primitive_matrix
        if displacement_distance is not None:
            attr['phonon_displacement_distance'] = displacement_distance
        if mesh is not None:
            attr['phonon_q_mesh'] = mesh
        if ibrav is not None:
            attr['ibrav'] = ibrav

        if hubbard_card is None and hubbard_file is not None:
            hubbard_card = read_hubbard_card(hubbard_file, include_v=False)

        try:
            # Deterministic rebuild: same structure + distance + supercell yield
            # the same displacement ordering, so a later analysis call lines up
            # with the inputs written in the generation phase.
            init_phonopy(self.data_controller)
            generate_displacements(self.data_controller)

            if forces is None:
                paths = write_displaced_supercells(
                    self.data_controller,
                    phonon_dir=phonon_dir,
                    pp_dir=pp_dir,
                    prefix=prefix,
                    kgrid=kgrid,
                    hubbard_card=hubbard_card,
                )
                if self.rank == 0:
                    print(
                        'Wrote %d displaced-supercell QE inputs. Run pw.x on each, '
                        "then re-call phonons(forces='qe')." % len(paths)
                    )
                self.report_module_time('Phonons (write inputs)')
                return

            if isinstance(forces, str) and forces.lower() == 'qe':
                harvest_qe_forces(self.data_controller, phonon_dir=phonon_dir)
                produce_force_constants(self.data_controller)
            elif isinstance(forces, str):
                ingest_force_sets(self.data_controller, forces)
                produce_force_constants(self.data_controller)
            else:
                produce_force_constants(self.data_controller, forces=forces)

            write_force_sets(self.data_controller, phonon_dir=phonon_dir)

            if nac:
                attach_nac(
                    self.data_controller,
                    born=born,
                    dielectric=dielectric,
                    born_file=born_file,
                )

            if do_bands:
                compute_phonon_bands(
                    self.data_controller,
                    q_path=q_path,
                    q_labels=q_labels,
                    npoints=q_npoints,
                    units=units,
                    fname=fname,
                )
            if do_dos:
                compute_phonon_dos(self.data_controller, mesh=mesh, units=units, fname=fname)
            if do_thermal:
                compute_thermal_properties(
                    self.data_controller,
                    mesh=mesh,
                    t_min=t_min,
                    t_max=t_max,
                    t_step=t_step,
                    fname=fname,
                )

        except Exception as e:
            self.report_exception('phonons')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Phonons')

    def born_charges(
        self,
        supercell_matrix=None,
        primitive_matrix=None,
        method='dfpt',
        forces=None,
        phonon_dir='phonon',
        pp_dir=None,
        prefix=None,
        outdir=None,
        kgrid=None,
        field_strength=0.001,
        nberrycyc=3,
        hubbard_file=None,
        hubbard_card=None,
        enforce_sum_rule=True,
        symmetrize=True,
    ):
        """Born effective charges and epsilon_inf (Stage 2b).

        Computes the macroscopic Born effective charge tensors and the
        high-frequency (clamped-ion) dielectric tensor, and writes a phonopy
        ``BORN`` file usable by :meth:`phonons` (``nac=True``, ``born_file=...``)
        for the LO-TO splitting.  Two back-ends are available:

        * ``method='dfpt'`` (default): a single Gamma-point ``ph.x`` run
          (``epsil=.true., trans=.false.``) gives both tensors directly.  Fast
          and accurate, but unavailable for DFT+U / hybrid functionals.
        * ``method='field'``: finite electric-field (``lelfield``) runs on the
          primitive cell (central differences of forces and polarization).
          Slower, but works whenever ``ph.x`` cannot be used.

        The routine operates in two phases:

        1. **Generate** (``forces=None``): build the phonopy object and write
           the QE input(s).  For ``method='dfpt'`` this is a single
           ``ph_epsil.in``; for ``method='field'`` it is seven primitive-cell
           ``field-*.in`` SCF inputs.  Run QE on the input(s), then re-call with
           ``forces='qe'``.

        2. **Analyse** (``forces='qe'``): parse the results, impose the acoustic
           sum rule, symmetrize, and write the ``BORN`` file.

        Arguments:
            supercell_matrix: Supercell used to build the phonopy object (only
                the primitive cell is used here); reused from a previous phonon
                call when omitted.
            primitive_matrix (optional): phonopy primitive transformation.
            method (str): ``'dfpt'`` (``ph.x``) or ``'field'`` (``lelfield``).
            forces: ``None`` -> write the QE input(s) only; ``'qe'`` -> harvest
                the QE output(s) and write ``BORN``.
            phonon_dir (str): Sub-directory (under ``outputdir``) for the QE
                runs and the ``BORN`` file.
            pp_dir (str, optional): Pseudopotential directory (``method='field'``
                QE inputs).
            prefix (str, optional): QE ``prefix``.  For ``method='dfpt'`` this
                defaults to the DFT ``.save`` prefix so ``ph.x`` reuses the
                existing self-consistent save.
            outdir (str, optional): QE ``outdir`` for ``method='dfpt'`` (default:
                the directory containing the DFT ``.save``).
            kgrid (optional): Monkhorst-Pack grid for the primitive cell
                (``method='field'``; default: the unit-cell grid).
            field_strength (float): ``efield_cart`` magnitude in QE atomic units
                (``method='field'``; 1 a.u. = 36.3609e10 V/m).
            nberrycyc (int): Berry-phase cycles per SCF step (``method='field'``).
            hubbard_file (str, optional): Path to a ``pw.x`` input whose
                new-style ``HUBBARD`` card is appended to the ``method='field'``
                QE inputs (on-site ``U`` only; intersite ``V`` dropped).  The
                ``method='dfpt'`` route instead reuses the Hubbard setup stored
                in the existing ``.save``.
            hubbard_card (str, optional): Explicit ``HUBBARD`` card text
                (overrides ``hubbard_file``).
            enforce_sum_rule (bool): Impose ``sum_k Z*_k = 0``.
            symmetrize (bool): Symmetrize the Born and dielectric tensors.

        Returns:
            None
        """
        from .phonon.do_born_charges import compute_born_and_epsilon
        from .phonon.do_phonopy import generate_displacements, init_phonopy
        from .phonon.io import read_hubbard_card, write_field_inputs, write_ph_epsil_input

        arry, attr = self.data_controller.data_dicts()

        method = str(method).lower()
        if method not in ('dfpt', 'field'):
            raise ValueError("born_charges method must be 'dfpt' or 'field'.")

        if supercell_matrix is not None:
            attr['phonon_supercell_matrix'] = supercell_matrix
        if primitive_matrix is not None:
            attr['phonon_primitive_matrix'] = primitive_matrix

        if hubbard_card is None and hubbard_file is not None:
            hubbard_card = read_hubbard_card(hubbard_file, include_v=False)

        try:
            init_phonopy(self.data_controller)
            generate_displacements(self.data_controller)

            if forces is None:
                if method == 'dfpt':
                    path = write_ph_epsil_input(
                        self.data_controller,
                        phonon_dir=phonon_dir,
                        prefix=prefix,
                        outdir=outdir,
                    )
                    if self.rank == 0:
                        print(
                            'Wrote ph.x input %s. Run ph.x on it, then re-call '
                            "born_charges(method='dfpt', forces='qe')." % path
                        )
                else:
                    paths = write_field_inputs(
                        self.data_controller,
                        field_strength=field_strength,
                        phonon_dir=phonon_dir,
                        pp_dir=pp_dir,
                        prefix=prefix,
                        kgrid=kgrid,
                        nberrycyc=nberrycyc,
                        hubbard_card=hubbard_card,
                    )
                    if self.rank == 0:
                        print(
                            'Wrote %d lelfield QE inputs. Run pw.x on each, then '
                            "re-call born_charges(method='field', forces='qe')." % len(paths)
                        )
                self.report_module_time('Born Charges (write inputs)')
                return

            if isinstance(forces, str) and forces.lower() == 'qe':
                compute_born_and_epsilon(
                    self.data_controller,
                    method=method,
                    phonon_dir=phonon_dir,
                    enforce_sum_rule=enforce_sum_rule,
                    symmetrize=symmetrize,
                    write_born=True,
                )
            else:
                raise ValueError(
                    "born_charges forces must be None (write inputs) or 'qe' "
                    '(harvest the QE output).'
                )

        except Exception as e:
            self.report_exception('born_charges')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Born Charges')

    def ir_spectrum(
        self,
        supercell_matrix=None,
        primitive_matrix=None,
        forces='qe',
        phonon_dir='phonon',
        born_file=None,
        born=None,
        dielectric=None,
        freq_min=None,
        freq_max=None,
        npoints=2000,
        gamma=4.0,
        units='cm-1',
        fname='phonon',
    ):
        """Infrared spectrum from Born charges and zone-centre eigenvectors (Stage 3).

        For each zone-centre mode the *mode effective charge vector*
        ``Zbar_v,a = sum_k,b Z*_k,a,b e_v,k,b / sqrt(M_k)`` is formed from the
        Born effective charges, the (mass-weighted) Gamma-point eigenvectors and
        the atomic masses; the IR intensity is ``I_v = sum_a |Zbar_v,a|^2``.  A
        Lorentzian broadening of each mode yields the continuous spectrum.  The
        transverse-optical eigenvectors at exactly Gamma are used, so the
        non-analytical (LO-TO) correction is not required.

        The harmonic force constants are rebuilt deterministically from the
        displaced-supercell forces (as in :meth:`phonons`), and the Born charges
        are taken from ``born``/``born_file`` or from a preceding
        :meth:`born_charges` call.

        Arguments:
            supercell_matrix: Supercell used to build the phonopy object;
                reused from a previous phonon call when omitted.
            primitive_matrix (optional): phonopy primitive transformation.
            forces: Force source for the harmonic force constants, as in
                :meth:`phonons` (``'qe'`` -> harvest ``supercell-NNN.out``; a
                path -> ingest ``FORCE_SETS``; an array -> use directly).
            phonon_dir (str): Sub-directory (under ``outputdir``) with the
                displaced supercells / ``FORCE_SETS`` and the ``BORN`` file.
            born_file (str, optional): Path to a phonopy ``BORN`` file with the
                Born effective charges; takes precedence over ``born``.
            born (array_like, optional): Born effective charges
                ``(natom_prim, 3, 3)`` in units of the elementary charge.
            dielectric (array_like, optional): ``(3, 3)`` high-frequency
                dielectric tensor (read alongside ``born_file``; unused by the
                oscillator strengths).
            freq_min, freq_max (float, optional): Frequency-axis limits of the
                broadened spectrum (in ``units``).
            npoints (int): Number of points on the broadened-spectrum grid.
            gamma (float): Lorentzian full width at half maximum (in ``units``).
            units (str): Frequency units for outputs, ``'cm-1'`` or ``'THz'``.
            fname (str): Output filename prefix; writes ``<fname>_ir_modes.dat``
                and ``<fname>_ir_spectrum.dat``.

        Returns:
            None
        """
        from .phonon.do_ir_raman import compute_ir_spectrum
        from .phonon.do_phonopy import (
            generate_displacements,
            init_phonopy,
            produce_force_constants,
        )
        from .phonon.io import harvest_qe_forces, ingest_force_sets

        arry, attr = self.data_controller.data_dicts()

        if supercell_matrix is not None:
            attr['phonon_supercell_matrix'] = supercell_matrix
        if primitive_matrix is not None:
            attr['phonon_primitive_matrix'] = primitive_matrix

        try:
            init_phonopy(self.data_controller)
            generate_displacements(self.data_controller)

            if isinstance(forces, str) and forces.lower() == 'qe':
                harvest_qe_forces(self.data_controller, phonon_dir=phonon_dir)
                produce_force_constants(self.data_controller)
            elif isinstance(forces, str):
                ingest_force_sets(self.data_controller, forces)
                produce_force_constants(self.data_controller)
            else:
                produce_force_constants(self.data_controller, forces=forces)

            compute_ir_spectrum(
                self.data_controller,
                born=born,
                dielectric=dielectric,
                born_file=born_file,
                freq_min=freq_min,
                freq_max=freq_max,
                npoints=npoints,
                gamma=gamma,
                units=units,
                fname=fname,
            )

        except Exception as e:
            self.report_exception('ir_spectrum')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('IR Spectrum')

    def _raman_cell_epsilon(
        self,
        savedir,
        workpath,
        basispath,
        configuration='extended',
        pthr=0.95,
        position_dipoles=True,
        nfft=None,
        e_static=0.05,
        eps_outdir='eps',
        energies=None,
        lifetime=0.1,
        e_window=None,
        e_ne=None,
        return_static=False,
    ):
        """Dielectric tensor of one displaced cell via the PAO pipeline.

        Mirrors the standard PAOFLOW optical workflow (internal projections ->
        PAO Hamiltonian -> velocity with position dipoles -> dielectric tensor)
        on the displaced-cell SCF save.

        When ``energies`` is ``None`` the static ``(3, 3)`` dielectric tensor
        (``epsilon_1`` at ``omega -> 0``) is returned (non-resonant Raman).
        Otherwise the **complex** dielectric tensor is evaluated on a frequency
        grid spanning ``energies`` (with a finite ``lifetime`` broadening) and
        the interpolated value at each requested photon energy (eV) is returned,
        stacked as ``(len(energies), 3, 3)`` (resonance Raman).  When
        ``return_static`` is ``True`` (only meaningful with ``energies``), the
        static tensor is harvested from the same grid (its ``omega -> 0`` row)
        and the method returns the tuple ``(stack, static)`` -- letting the
        ``method='all'`` workflow obtain both spectra from a single SCF/optics
        run per cell.
        """
        from .phonon.io import read_epsilon_at, read_static_epsilon

        _, attr = self.data_controller.data_dicts()
        pf = type(self)(
            workpath=workpath,
            outputdir=eps_outdir,
            savedir=savedir,
            smearing=attr.get('smearing', 'gauss'),
            npool=attr.get('npool', 1),
            verbose=False,
        )
        pf.projections(basispath=basispath, configuration=configuration)
        pf.projectability(pthr=pthr)
        pf.pao_hamiltonian()
        if nfft is not None:
            pf.interpolated_hamiltonian(nfft1=nfft[0], nfft2=nfft[1], nfft3=nfft[2])
        pf.pao_eigh()
        pf.gradient_and_momenta(position_dipoles=position_dipoles)
        pf.adaptive_smearing()

        d_tensor = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]]
        if energies is None:
            pf.dielectric_tensor(emin=0.0, emax=e_static, ne=2, d_tensor=d_tensor)
            _, pat = pf.data_controller.data_dicts()
            return read_static_epsilon(pat['opath'], nspin=int(pat.get('nspin', 1)))

        energies = np.atleast_1d(np.asarray(energies, dtype=float))
        grid_max = float(e_window) if e_window else float(np.max(energies)) * 1.25 + 5.0 * lifetime
        grid_ne = (
            int(e_ne)
            if e_ne
            else max(201, int(np.ceil(grid_max / max(lifetime / 4.0, 1.0e-3))) + 1)
        )
        pf.dielectric_tensor(delta=lifetime, emin=0.0, emax=grid_max, ne=grid_ne, d_tensor=d_tensor)
        _, pat = pf.data_controller.data_dicts()
        nspin = int(pat.get('nspin', 1))
        stack = np.stack([read_epsilon_at(pat['opath'], energy=e, nspin=nspin) for e in energies])
        if return_static:
            return stack, read_static_epsilon(pat['opath'], nspin=nspin)
        return stack

    def raman_spectrum(
        self,
        supercell_matrix=None,
        primitive_matrix=None,
        forces='qe',
        phonon_dir='phonon',
        raman_dir='raman',
        delta=0.05,
        nbnd=None,
        basispath=None,
        configuration='extended',
        pthr=0.95,
        position_dipoles=True,
        nfft=None,
        e_static=0.05,
        method='static',
        lifetime=0.1,
        e_window=None,
        e_ne=None,
        dielectric_callback=None,
        laser_nm=None,
        temperature=300.0,
        freq_min=None,
        freq_max=None,
        npoints=2000,
        gamma=4.0,
        units='cm-1',
        fname='phonon',
        generate=None,
    ):
        """Raman spectrum by finite differences of the dielectric tensor (Stage 4).

        Two flavours, selected with ``method``:

        * ``'static'`` (default) -- **non-resonant (Placzek)** Raman from the
          finite-difference derivative of the *static* dielectric tensor
          (``omega -> 0``).  The Raman tensor is real.
        * ``'resonance'`` -- **resonance Raman** from the derivative of the
          *complex* dielectric tensor evaluated at the laser frequency
          ``omega_L`` (set by ``laser_nm``).  In the independent-particle limit
          this is the Albrecht A+B sum (Franck-Condon and Herzberg-Teller
          captured together, since the finite difference differentiates the
          transition energies *and* the transition dipoles), with resonance
          enhancement as ``omega_L`` approaches the interband transitions.  The
          Raman tensor is complex and intensities use ``45|a|^2 + 7 gamma^2``.

        Two-phase workflow (identical for both flavours):

        * **generate** -- displace the primitive cell by ``+/-delta`` along each
          optical zone-centre eigenvector and write a ready-to-run ``pw.x`` SCF
          input per displacement under
          ``<raman_dir>/mode-NNN-{plus,minus}/<prefix>.scf.in``.  Run these SCF
          calculations (any tool); no NSCF/projwfc are needed.
        * **analyse** -- for every displaced cell run the PAOFLOW optical
          pipeline (internal projections -> dielectric tensor) to obtain the
          dielectric tensor (static, or at ``omega_L`` for resonance), build the
          Raman tensor ``R^v = (eps(+delta) - eps(-delta)) / (2 delta)`` per
          mode, and form the orientationally-averaged (powder) Stokes
          intensities.

        The phase is chosen automatically (``generate=None``): *analyse* when
        every displaced-cell SCF save is present, otherwise *generate*.  Pass
        ``generate=True``/``False`` to force a phase.

        Arguments:
            supercell_matrix, primitive_matrix: As in :meth:`phonons`; reused
                from a previous call when omitted.
            forces: Force source for the harmonic force constants, as in
                :meth:`phonons` (used to obtain the zone-centre eigenvectors).
            phonon_dir (str): Sub-directory with the displaced supercells /
                ``FORCE_SETS``.
            raman_dir (str): Sub-directory for the displaced primitive cells and
                their dielectric outputs.
            delta (float): Mass-weighted normal-coordinate displacement
                amplitude (Bohr*sqrt(amu) convention; the same value is used to
                finite-difference).
            nbnd (int, optional): Bands for the displaced SCF inputs (empty
                states are needed for the optical response).
            basispath (str, optional): Pseudo-atomic basis directory for the
                internal PAO projections in the analyse phase.
            configuration (str): PAO basis configuration (default ``'extended'``).
            pthr (float): Projectability threshold for the analyse phase.
            position_dipoles (bool): Add the PAO position dipoles to the velocity
                operator of the dielectric tensor (recommended; replaces the former
                non-local velocity correction).
            nfft (tuple, optional): Double-grid interpolation ``(n1, n2, n3)``.
            e_static (float): Upper energy (eV) of the 2-point grid used to read
                the static dielectric tensor (``epsilon_1`` at ``omega -> 0``;
                ``method='static'`` only).
            method (str): ``'static'`` (non-resonant), ``'resonance'`` (at the
                laser frequency), or ``'all'`` (both, harvested from a single
                optics run per displaced cell; the static spectrum is written to
                ``<fname>_static_raman_*.dat`` and each laser to
                ``<fname>_<nm>nm_raman_*.dat``).
            lifetime (float): Lorentzian lifetime broadening (eV) of the complex
                dielectric tensor in the resonance case (the ``delta`` of
                :meth:`dielectric_tensor`); keeps the response finite on
                resonance.
            e_window (float, optional): Upper energy (eV) of the per-cell
                dielectric grid in the resonance case (default: just above the
                largest laser energy).
            e_ne (int, optional): Number of grid points for the per-cell
                dielectric grid in the resonance case (default: chosen so the
                spacing resolves ``lifetime``).
            dielectric_callback (callable, optional): ``f(savedir, workpath) ->
                ndarray`` returning the dielectric tensor of a displaced cell --
                ``(3, 3)`` for ``method='static'`` or
                ``(len(laser_nm), 3, 3)`` (complex) for ``method='resonance'``.
                Overrides the built-in PAO pipeline.
            laser_nm (float or sequence, optional): Excitation wavelength(s) in
                nm.  Required for ``method='resonance'`` (sets ``omega_L`` and
                enables the ``(omega_L - omega_v)^4`` prefactor).  A sequence
                produces one spectrum per wavelength (a Raman *excitation
                profile*), each written to ``<fname>_<nm>nm_raman_*.dat``.
            temperature (float): Temperature (K) for the Bose ``(n+1)`` factor.
            freq_min, freq_max, npoints, gamma, units, fname: Spectrum grid and
                output options, as in :meth:`ir_spectrum`.  Writes
                ``<fname>_raman_modes.dat`` and ``<fname>_raman_spectrum.dat``.

        Returns:
            None
        """
        from .phonon.do_ir_raman import compute_raman_spectrum
        from .phonon.do_phonopy import (
            generate_displacements,
            init_phonopy,
            produce_force_constants,
        )
        from .phonon.io import (
            harvest_qe_forces,
            ingest_force_sets,
            raman_cell_dirs,
            write_raman_displaced_inputs,
        )

        arry, attr = self.data_controller.data_dicts()

        if supercell_matrix is not None:
            attr['phonon_supercell_matrix'] = supercell_matrix
        if primitive_matrix is not None:
            attr['phonon_primitive_matrix'] = primitive_matrix

        try:
            init_phonopy(self.data_controller)
            generate_displacements(self.data_controller)

            if isinstance(forces, str) and forces.lower() == 'qe':
                harvest_qe_forces(self.data_controller, phonon_dir=phonon_dir)
                produce_force_constants(self.data_controller)
            elif isinstance(forces, str):
                ingest_force_sets(self.data_controller, forces)
                produce_force_constants(self.data_controller)
            else:
                produce_force_constants(self.data_controller, forces=forces)

            # Decide phase: analyse when every displaced-cell save is present.
            run_analyse = generate is False
            if generate is None:
                from os.path import isdir

                try:
                    _, entries = raman_cell_dirs(self.data_controller, raman_dir=raman_dir)
                    run_analyse = bool(entries) and all(isdir(save) for _, _, _, save in entries)
                except FileNotFoundError:
                    run_analyse = False
            elif generate is True:
                run_analyse = False
            else:
                run_analyse = True

            if not run_analyse:
                write_raman_displaced_inputs(
                    self.data_controller,
                    delta,
                    raman_dir=raman_dir,
                    nbnd=nbnd,
                )
                if self.rank == 0 and attr.get('verbose', False):
                    print(
                        'Raman: displaced-cell SCF inputs written; run them, then re-run to analyse.'
                    )
                self.report_module_time('Raman Spectrum')
                return

            # --- analyse phase -------------------------------------------------
            phonon = arry['phonopy']
            nmodes = 3 * len(phonon.primitive)
            optical, entries = raman_cell_dirs(self.data_controller, raman_dir=raman_dir)

            # Laser wavelength(s) / photon energies for the resonance harvest.
            method_l = str(method).lower()
            if method_l not in ('static', 'resonance', 'all'):
                raise ValueError(
                    "raman_spectrum: method must be 'static', 'resonance' or 'all' "
                    '(got %r).' % method
                )
            want_static = method_l in ('static', 'all')
            want_resonance = method_l in ('resonance', 'all')

            if want_resonance:
                if laser_nm is None:
                    raise ValueError(
                        'raman_spectrum(method=%r) requires laser_nm=... '
                        '(the excitation wavelength(s) in nm).' % method_l
                    )
                laser_list = [float(x) for x in np.atleast_1d(laser_nm)]
                # E(eV) = h c / lambda, with h c = 1239.841984 eV*nm.
                res_energies = [1239.841984 / nm for nm in laser_list]
            else:
                laser_list = []
                res_energies = []

            if dielectric_callback is not None and method_l == 'all':
                raise ValueError(
                    'raman_spectrum: dielectric_callback is not supported with '
                    "method='all'; call method='static' and method='resonance' "
                    'separately with your callback instead.'
                )

            # One output channel per spectrum to produce.  Each carries its own
            # +/- dielectric arrays, the laser used for the Stokes prefactor and
            # the output basename.
            channels = []
            static_channel = None
            if want_static:
                # Bare Placzek for 'all'; pass the (scalar) laser through for a
                # plain static run to preserve the historical behaviour.
                static_laser = laser_nm if method_l == 'static' else None
                static_channel = {
                    'fname': fname + '_static' if method_l == 'all' else fname,
                    'laser': static_laser,
                    'plus': np.zeros((nmodes, 3, 3), dtype=float),
                    'minus': np.zeros((nmodes, 3, 3), dtype=float),
                }
                channels.append(static_channel)

            res_channels = []
            multi = method_l == 'all' or len(laser_list) > 1
            for i, nm in enumerate(laser_list):
                ch = {
                    'fname': '%s_%dnm' % (fname, int(round(nm))) if multi else fname,
                    'laser': nm,
                    'plus': np.zeros((nmodes, 3, 3), dtype=complex),
                    'minus': np.zeros((nmodes, 3, 3), dtype=complex),
                    'index': i,
                }
                channels.append(ch)
                res_channels.append(ch)

            computed = np.zeros(nmodes, dtype=bool)
            for v, sign, cell_dir, save in entries:
                res_stack = None
                stat = None
                if dielectric_callback is not None:
                    out = np.asarray(dielectric_callback(save, cell_dir))
                    if want_resonance:
                        res_stack = out[None, ...] if out.ndim == 2 else out
                    else:
                        stat = np.real(out)
                elif want_resonance:
                    if basispath is None:
                        raise ValueError(
                            'raman_spectrum analyse phase needs basispath=... '
                            '(or a dielectric_callback) for the internal PAO projections.'
                        )
                    out = self._raman_cell_epsilon(
                        save,
                        cell_dir,
                        basispath,
                        configuration=configuration,
                        pthr=pthr,
                        position_dipoles=position_dipoles,
                        nfft=nfft,
                        energies=res_energies,
                        lifetime=lifetime,
                        e_window=e_window,
                        e_ne=e_ne,
                        return_static=want_static,
                    )
                    if want_static:
                        res_stack, stat = out
                    else:
                        res_stack = out
                else:
                    if basispath is None:
                        raise ValueError(
                            'raman_spectrum analyse phase needs basispath=... '
                            '(or a dielectric_callback) for the internal PAO projections.'
                        )
                    stat = self._raman_cell_epsilon(
                        save,
                        cell_dir,
                        basispath,
                        configuration=configuration,
                        pthr=pthr,
                        position_dipoles=position_dipoles,
                        nfft=nfft,
                        e_static=e_static,
                    )

                key = 'plus' if sign == '+' else 'minus'
                if static_channel is not None and stat is not None:
                    static_channel[key][v] = np.real(stat)
                if res_stack is not None:
                    res_stack = np.asarray(res_stack)
                    for ch in res_channels:
                        ch[key][v] = res_stack[ch['index']]
                computed[v] = True

            for ch in channels:
                compute_raman_spectrum(
                    self.data_controller,
                    ch['plus'],
                    ch['minus'],
                    delta,
                    computed=computed,
                    laser_nm=ch['laser'],
                    temperature=temperature,
                    freq_min=freq_min,
                    freq_max=freq_max,
                    npoints=npoints,
                    gamma=gamma,
                    units=units,
                    fname=ch['fname'],
                )

        except Exception as e:
            self.report_exception('raman_spectrum')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Raman Spectrum')

    def vibrational_dielectric(
        self,
        supercell_matrix=None,
        primitive_matrix=None,
        forces='qe',
        phonon_dir='phonon',
        born_file=None,
        born=None,
        dielectric=None,
        gamma=4.0,
        freq_min=None,
        freq_max=None,
        npoints=2000,
        units='cm-1',
        emit_ev=True,
        emissivity=False,
        emis_angles=(0.0,),
        emis_ntheta=64,
        emis_temperature=(300.0,),
        outdir='vibdielectric',
        fname='phonon',
    ):
        """Vibrational (ionic) dielectric function eps(omega) (Stage 5).

        The polar zone-centre phonons add a lattice resonance to the electronic
        high-frequency dielectric tensor ``eps_inf``::

            eps_ab(w) = eps_inf_ab
                + (e^2 / (eps0 m_u V)) * sum_v Zbar_v,a Zbar_v,b
                                              / (w_v^2 - w^2 - i w gamma_v),

        where ``Zbar_v,a = sum_k,b Z*_k,a,b e_v,k,b / sqrt(M_k)`` is the mode
        effective charge vector (as in :meth:`ir_spectrum`) and
        ``S_v,ab = Zbar_v,a Zbar_v,b`` the mode-oscillator-strength tensor.  The
        static limit ``eps(0) = eps_inf + sum_v S_v / w_v^2`` (generalized
        Lyddane-Sachs-Teller) and, for a polar crystal, a reststrahlen band
        (``Re eps < 0`` between ``w_TO`` and ``w_LO``) follow directly.  Acoustic
        modes carry no dipole and do not contribute.

        The harmonic force constants are rebuilt from the displaced-supercell
        forces (as in :meth:`phonons`); the Born charges and ``eps_inf`` are
        taken from ``born``/``dielectric``/``born_file`` or from a preceding
        :meth:`born_charges` call.

        Arguments:
            supercell_matrix, primitive_matrix: As in :meth:`phonons`; reused
                from a previous call when omitted.
            forces: Force source for the harmonic force constants, as in
                :meth:`phonons` (``'qe'`` -> harvest ``supercell-NNN.out``; a
                path -> ingest ``FORCE_SETS``; an array -> use directly).
            phonon_dir (str): Sub-directory (under ``outputdir``) with the
                displaced supercells / ``FORCE_SETS`` and the ``BORN`` file.
            born_file (str, optional): Path to a phonopy ``BORN`` file providing
                the Born charges and ``eps_inf``.
            born (array_like, optional): Born effective charges
                ``(natom_prim, 3, 3)`` in units of the elementary charge.
            dielectric (array_like, optional): ``(3, 3)`` high-frequency
                dielectric tensor ``eps_inf``.
            gamma (float or array_like): Phonon linewidth(s) used as the
                Lorentzian damping (in ``units``); a scalar broadens every mode
                equally, an array gives a per-mode width.
            freq_min, freq_max (float, optional): Frequency-axis limits (in
                ``units``); defaults span 0 to just above the highest LO mode so
                the reststrahlen band is captured.
            npoints (int): Number of points on the frequency grid.
            units (str): Frequency units for inputs/outputs, ``'cm-1'`` or
                ``'THz'``.
            emit_ev (bool): Write the per-component ``eps{r,i}_<ab>.dat`` files
                with the frequency axis in eV (so they plot directly with
                :meth:`GPAO.plot_optical`); otherwise in ``units``.
            emissivity (bool): Also derive the reststrahlen (phonon) emissivity
                from ``eps(omega)`` via the Fresnel/Kirchhoff helpers in
                :mod:`PAOFLOW.response.do_epsilon` and write it under ``outdir``
                (directional ``refl_th*``/``emis_th*``, spectral hemispherical
                ``emish_*`` and Planck-weighted total ``emist_*``).
            emis_angles (array_like): Incidence angles (degrees) for the
                directional reflectivity/emissivity.
            emis_ntheta (int): Polar-angle samples for the hemispherical
                integral.
            emis_temperature (float or array_like): Temperature(s) (K) for the
                total hemispherical emissivity.
            outdir (str): Sub-directory (under ``outputdir``) for the
                per-component dielectric files.
            fname (str): Output basename; writes
                ``<fname>_vibdielectric_static.dat`` and the per-component
                ``eps{r,i}/eels/refl_<ab>.dat`` files under ``outdir``.

        Returns:
            None
        """
        from .phonon.do_phonopy import (
            generate_displacements,
            init_phonopy,
            produce_force_constants,
        )
        from .phonon.do_vibrational_dielectric import compute_vibrational_dielectric
        from .phonon.io import harvest_qe_forces, ingest_force_sets

        arry, attr = self.data_controller.data_dicts()

        if supercell_matrix is not None:
            attr['phonon_supercell_matrix'] = supercell_matrix
        if primitive_matrix is not None:
            attr['phonon_primitive_matrix'] = primitive_matrix

        try:
            init_phonopy(self.data_controller)
            generate_displacements(self.data_controller)

            if isinstance(forces, str) and forces.lower() == 'qe':
                harvest_qe_forces(self.data_controller, phonon_dir=phonon_dir)
                produce_force_constants(self.data_controller)
            elif isinstance(forces, str):
                ingest_force_sets(self.data_controller, forces)
                produce_force_constants(self.data_controller)
            else:
                produce_force_constants(self.data_controller, forces=forces)

            compute_vibrational_dielectric(
                self.data_controller,
                born=born,
                dielectric=dielectric,
                born_file=born_file,
                gamma=gamma,
                freq_min=freq_min,
                freq_max=freq_max,
                npoints=npoints,
                units=units,
                emit_ev=emit_ev,
                emissivity=emissivity,
                emis_angles=emis_angles,
                emis_ntheta=emis_ntheta,
                emis_temperature=emis_temperature,
                outdir=outdir,
                fname=fname,
            )

        except Exception as e:
            self.report_exception('vibrational_dielectric')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Vibrational Dielectric')

    def quasi_harmonic(
        self,
        supercell_matrix=None,
        primitive_matrix=None,
        displacement_distance=None,
        nvolumes=5,
        strain=0.02,
        forces=None,
        qha_dir='qha',
        pp_dir=None,
        prefix=None,
        kgrid=None,
        hubbard_card=None,
        hubbard_file=None,
        mesh=None,
        t_min=0.0,
        t_max=1000.0,
        t_step=10.0,
        eos='vinet',
        pressure=0.0,
        ibrav=None,
        q_path=None,
        q_labels=None,
        q_npoints=101,
        gruneisen_band=True,
        gruneisen_cutoff=None,
        units='THz',
        fname='qha',
    ):
        """Quasi-harmonic approximation over an isotropic volume scan (Stage 4).

        Combines the static DFT energy ``E(V)`` with the harmonic vibrational
        free energy ``F_vib(T, V)`` sampled at ``nvolumes`` isotropically
        strained cells to obtain the temperature-dependent equilibrium volume,
        thermal expansion, bulk modulus, Gibbs free energy, constant-pressure
        heat capacity and thermodynamic Gruneisen parameter.

        The routine operates in two phases:

        1. **Generate** (``forces=None``): build the strained cells and write,
           under ``<outputdir>/<qha_dir>/vol-NN/``, a static unit-cell SCF input
           (``scf.in``, for ``E(V)``) and the phonopy displaced supercells
           (``supercell-NNN.in``, for the phonons).  Run ``pw.x`` on every
           input, then re-call with ``forces='qe'``.

        2. **Analyse** (``forces='qe'``): harvest the energies and forces, build
           the force constants and thermal properties at each volume, and run
           the QHA.

        Arguments:
            supercell_matrix: Supercell for the finite displacements (scalar,
                length-3 or 3x3).  Required on the first call; reused afterwards.
            primitive_matrix (optional): phonopy primitive transformation.
            displacement_distance (float, optional): Displacement amplitude in
                Bohr (default 0.01).
            nvolumes (int): Number of sampled volumes, ``5`` (default) or ``3``.
                ``5`` uses the full equation-of-state QHA
                (:class:`phonopy.PhonopyQHA`); ``3`` uses a parabolic
                ``F(V; T)`` fit (a four-parameter EOS needs at least four
                points).
            strain (float): Maximum linear strain of the scan; the volumes span
                ``omega * (1 +/- strain)**3`` (default ``0.02``).
            forces: ``None`` -> write the QE inputs only; ``'qe'`` -> harvest the
                ``scf.out`` / ``supercell-NNN.out`` files and run the QHA.
            qha_dir (str): Sub-directory (under ``outputdir``) holding the
                per-volume ``vol-NN`` directories.
            pp_dir (str, optional): Pseudopotential directory written into the
                QE inputs (default: the DFT ``.save`` path).
            prefix (str, optional): QE ``prefix`` for the supercell runs.
            kgrid (optional): Explicit Monkhorst-Pack grid for the supercells
                (default: the unit-cell grid scaled by the supercell size).
            hubbard_file (str, optional): ``pw.x`` input whose new-style
                ``HUBBARD`` card is appended to every QE input (on-site ``U``
                only; intersite ``V`` dropped).
            hubbard_card (str, optional): Explicit ``HUBBARD`` card text
                (overrides ``hubbard_file``).
            mesh (optional): q-mesh for the per-volume thermal properties
                (default ``[20, 20, 20]``).
            t_min, t_max, t_step (float): Temperature grid (K).
            eos (str): Equation of state for the ``nvolumes=5`` route,
                ``'vinet'`` (default), ``'birch_murnaghan'`` or ``'murnaghan'``.
            pressure (float): External pressure (GPa) added as a ``pV`` term.
            ibrav (int, optional): Quantum ESPRESSO Bravais lattice index used to
                derive the default q-path for the mode-Grueneisen dispersion.
            q_path (optional): Explicit dispersion path (segments in fractional
                reciprocal coordinates) for the mode-Grueneisen band; ``None``
                derives it from ``ibrav``.
            q_labels (optional): Tick labels matching ``q_path``.
            q_npoints (int): q-points per path segment for the Grueneisen band.
            gruneisen_band (bool): Also compute the mode-Grueneisen parameters
                along the q-path (dispersion), written to
                ``<fname>_gruneisen_band.dat``.
            gruneisen_cutoff (float, optional): Frequency cutoff (in ``units``)
                below which the acoustic ``1/omega**2`` divergence of the mode
                Grueneisen parameter is masked near Gamma; ``None`` uses 1% of
                the maximum frequency, ``0`` disables the masking.
            units (str): Frequency units for the Grueneisen-band frequencies,
                ``'THz'`` (default) or ``'cm-1'``.
            fname (str): Output filename prefix; writes ``<fname>_ev.dat``,
                ``<fname>_volume.dat``, ``<fname>_thermal_expansion.dat``,
                ``<fname>_bulk_modulus.dat``, ``<fname>_gibbs.dat``,
                ``<fname>_heat_capacity.dat``, ``<fname>_gruneisen.dat`` and
                (when enabled) ``<fname>_gruneisen_band.dat``.

        Returns:
            None
        """
        from .phonon.do_qha import generate_qha_inputs, run_qha
        from .phonon.io import read_hubbard_card

        arry, attr = self.data_controller.data_dicts()

        if supercell_matrix is not None:
            attr['phonon_supercell_matrix'] = supercell_matrix
        if primitive_matrix is not None:
            attr['phonon_primitive_matrix'] = primitive_matrix
        if displacement_distance is not None:
            attr['phonon_displacement_distance'] = displacement_distance
        if mesh is not None:
            attr['phonon_q_mesh'] = mesh
        if ibrav is not None:
            attr['ibrav'] = ibrav

        if hubbard_card is None and hubbard_file is not None:
            hubbard_card = read_hubbard_card(hubbard_file, include_v=False)

        try:
            if forces is None:
                dirs = generate_qha_inputs(
                    self.data_controller,
                    nvolumes=nvolumes,
                    strain=strain,
                    qha_dir=qha_dir,
                    pp_dir=pp_dir,
                    prefix=prefix,
                    kgrid=kgrid,
                    hubbard_card=hubbard_card,
                )
                if self.rank == 0:
                    print(
                        'Wrote QHA inputs for %d volumes under %s. Run pw.x on '
                        'every scf.in and supercell-NNN.in, then re-call '
                        "quasi_harmonic(forces='qe')." % (len(dirs), qha_dir)
                    )
                self.report_module_time('Quasi-Harmonic (write inputs)')
                return

            if not (isinstance(forces, str) and forces.lower() == 'qe'):
                raise ValueError(
                    "quasi_harmonic forces must be None (write inputs) or 'qe' "
                    '(harvest the QE outputs).'
                )

            run_qha(
                self.data_controller,
                nvolumes=nvolumes,
                strain=strain,
                qha_dir=qha_dir,
                mesh=mesh,
                t_min=t_min,
                t_max=t_max,
                t_step=t_step,
                eos=eos,
                pressure=pressure,
                ibrav=ibrav,
                q_path=q_path,
                q_labels=q_labels,
                q_npoints=q_npoints,
                gruneisen_band=gruneisen_band,
                gruneisen_cutoff=gruneisen_cutoff,
                units=units,
                fname=fname,
            )

        except Exception as e:
            self.report_exception('quasi_harmonic')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Quasi-Harmonic')

    @sparse_base_cell(modifies=False)
    def arpes(self, experiment, self_energy=None, ispin=0, basis=None):
        """ARPES intensity map of the PAO Hamiltonian (:mod:`PAOFLOW.arpes`).

        Photoemission matrix elements of the PAO Bloch states with a plane-wave final
        state (chinook formalism, Day et al. 2019), the spectral function with an
        optional band-resolved self-energy, the Fermi factor and the resolution.
        Call after ``projections`` and ``pao_hamiltonian``. Sparse run: supported at the
        base cell only (before ``doubling_Hamiltonian``, ``interpolated_hamiltonian`` and the
        properties), on the dense ``H(R)`` rebuilt from the bond list.

        Arguments:
            experiment (PAOFLOW.arpes.ArpesExperiment): Photon energy, work function,
                inner potential, temperature, polarisation, energy window, momentum
                mesh or path, resolution, radial-function choice.
            self_energy (optional): ``None`` (bare bands), a constant ``-i Gamma``, a
                ``PAOFLOW.arpes.GridSelfEnergy``, an array ``(N, nb, nw)`` or a callable
                ``f(w, energies, kpoints, bands)`` such as
                ``PAOFLOW.elphon.self_energy.TabulatedSelfEnergy`` of a Fan-Migdal run.
            ispin (int): Spin channel of ``HRs``.
            basis (optional): A prepared ``PhotoemissionBasis`` (e.g. with slab depths or
                cross sections); default built from the projection basis.

        Returns:
            PAOFLOW.arpes.IntensityMap: Raw and broadened intensities, the window bands
            and their matrix-element weights; ``save`` writes an ``.npz`` file.
        """
        from .arpes import BlochHamiltonian, PhotoemissionBasis, simulate

        if basis is None:
            basis = PhotoemissionBasis.from_data_controller(self.data_controller)
        bloch = BlochHamiltonian.from_data_controller(self.data_controller, ispin=ispin)
        return simulate(experiment, basis, bloch, self_energy)

    def special_displacement(
        self,
        temperatures,
        supercell_matrix=None,
        force_constants_file=None,
        force_constants=None,
        force_constants_supercell=None,
        zg_dir='zg',
        pp_dir=None,
        prefix=None,
        kgrid=None,
        nbnd=None,
        hubbard_file=None,
        hubbard_card=None,
        niters=15000,
        error_thresh=0.05,
        seed=0,
        include_set_a=True,
        min_freq_thz=1.0e-3,
        reference=False,
    ):
        """Special displacement method (Zacharias-Giustino): one ZG supercell per temperature.

        Builds, for every temperature, the single supercell configuration whose
        clamped-ion properties equal the Williams-Lax thermal average to second
        order in the atomic displacements (Zacharias and Giustino, PRB 94, 075125
        (2016); PRR 2, 013357 (2020)), and writes one ``pw.x`` scf input per
        temperature under ``<outputdir>/<zg_dir>/`` with the manifest ``zg.json``
        and a ``<prefix>.npz`` holding the displacements and signs.  The phonons
        come from the force constants already on the controller (``phonons()``
        with forces) or from a ``q2r.x`` file.  After ``pw.x`` the ZG saves feed the
        thermal workflows (unfolded spectral functions, dielectric function).

        Arguments:
            temperatures: Temperatures in kelvin (a number or a sequence).
            supercell_matrix: Diagonal ZG supercell (scalar or three integers);
                default: the phonon supercell of the controller.
            force_constants_file (str, optional): ``q2r.x`` force constants of the
                unit cell, or ``'sscha'`` for the anharmonic force constants of
                :meth:`sscha_force_constants` at the SSCHA temperature; otherwise
                ``arry['phonopy']`` must carry force constants.
            force_constants (ndarray, optional): Explicit supercell force constants
                ``(natom_sc, natom_sc, 3, 3)`` in Ry/bohr^2 (phonopy layout), e.g. the
                thermal force constants of a displaced cell
                (:func:`~PAOFLOW.phonon.special_displacement.thermal_force_constants`,
                the anharmonic self-consistent iteration); takes precedence over
                ``force_constants_file``.
            force_constants_supercell (optional): Diagonal supercell the explicit
                force constants refer to (default ``supercell_matrix``).
            zg_dir (str): Sub-directory for the inputs (default ``'zg'``).
            pp_dir, prefix, kgrid, nbnd, hubbard_file, hubbard_card: As in
                :meth:`electron_phonon`.
            niters (int): Maximum number of sign permutations tried.
            error_thresh (float): Accepted relative error of the mean-square
                displacements (``ZG.x`` ``error_thresh``).
            seed (int): Seed of the permutations.
            include_set_a (bool): Include the time-reversal-invariant q-points.
            min_freq_thz (float): Modes below it are frozen.
            reference (bool): Also write the undisplaced supercell
                (``<prefix>_zg_ref.in``): the offset of the supercell bands from the
                primitive ones, to which the thermal shifts are referred.

        Returns:
            None (the configurations are stored as ``arry['zg_configurations']``).
        """
        import numpy as np

        from .phonon.io import read_hubbard_card
        from .phonon.special_displacement import (
            phonopy_from_q2r,
            phonopy_with_force_constants,
            reference_configuration,
            write_zg_inputs,
            zg_configuration,
        )
        from .phonon.structure import paoflow_to_phonopy

        arry, attr = self.data_controller.data_dicts()
        if hubbard_card is None and hubbard_file is not None:
            hubbard_card = read_hubbard_card(hubbard_file, include_v=False)
        try:
            if force_constants_file == 'sscha':
                force_constants_file = attr.get('sscha_force_constants_file')
                if not force_constants_file:
                    raise ValueError(
                        "force_constants_file='sscha' needs sscha_force_constants() first"
                    )
            if force_constants is not None:
                if force_constants_supercell is None:
                    force_constants_supercell = supercell_matrix or attr.get(
                        'phonon_supercell_matrix'
                    )
                if force_constants_supercell is None:
                    raise ValueError('force_constants needs force_constants_supercell')
                phonon = phonopy_with_force_constants(
                    paoflow_to_phonopy(self.data_controller),
                    force_constants_supercell,
                    force_constants,
                )
            elif force_constants_file is not None:
                phonon = phonopy_from_q2r(
                    paoflow_to_phonopy(self.data_controller), force_constants_file
                )
            else:
                phonon = arry.get('phonopy')
                if phonon is None or phonon.force_constants is None:
                    raise ValueError(
                        'special_displacement needs force constants: run phonons() with forces '
                        'or pass force_constants_file (q2r.x)'
                    )
            if supercell_matrix is None:
                supercell_matrix = attr.get('phonon_supercell_matrix')
            if supercell_matrix is None:
                raise ValueError('supercell_matrix is required')
            temps = np.atleast_1d(np.asarray(temperatures, dtype=float))
            configurations = [
                zg_configuration(
                    phonon,
                    supercell_matrix,
                    float(T),
                    niters=niters,
                    error_thresh=error_thresh,
                    seed=seed,
                    include_set_a=include_set_a,
                    min_freq_thz=min_freq_thz,
                )  # fmt: skip
                for T in temps
            ]
            if reference:
                configurations.append(reference_configuration(configurations[0]))
            arry['zg_configurations'] = configurations
            paths = write_zg_inputs(
                self.data_controller, configurations, zg_dir=zg_dir, pp_dir=pp_dir, prefix=prefix,
                kgrid=kgrid, nbnd=nbnd, hubbard_card=hubbard_card,
            )  # fmt: skip
            if self.rank == 0:
                for conf in configurations:
                    if conf['temperature_k'] is None:
                        print('Reference (undisplaced) supercell: %d atoms' % len(conf['cell']))
                        continue
                    print(
                        'ZG configuration at %7.2f K: %d atoms, error %.4f after %d attempts, '
                        'rms displacement %.4f bohr'
                        % (
                            conf['temperature_k'], len(conf['cell']), conf['error'], conf['attempts'],
                            float(np.sqrt(conf['msd_configuration'].sum(axis=1).mean())),
                        )
                    )  # fmt: skip
                print(
                    'Wrote %d ZG supercell inputs under %s. Run pw.x on each; the saves are '
                    'the input of the thermal workflows.' % (len(paths), zg_dir)
                )
            self.report_module_time('Special displacement (write inputs)')
        except Exception as e:
            self.report_exception('special_displacement')
            if attr.get('abort_on_exception', False):
                raise e

    # ------------------------------------------------------------------ SSCHA (anharmonic phonons)
    def _sscha_state(self) -> dict:
        """Progress of the SSCHA run (``<sscha_dir>/state.json``, written by the SSCHA methods)."""
        import json
        import os

        _, attr = self.data_controller.data_dicts()
        path = os.path.join(attr['sscha']['sscha_dir'], 'state.json')
        return json.load(open(path)) if os.path.isfile(path) else {}

    def _sscha_write_state(self, **values) -> None:
        """Update the progress file of the SSCHA run (rank 0)."""
        import json
        import os

        if self.rank != 0:
            return
        _, attr = self.data_controller.data_dicts()
        state = self._sscha_state()
        state.update(values)
        with open(os.path.join(attr['sscha']['sscha_dir'], 'state.json'), 'w') as handle:
            json.dump(state, handle, indent=1)

    def _sscha_matrices(self, population: int):
        """CellConstructor matrices of a population (``pop0`` = the starting matrices)."""
        import os

        from .phonon.sscha_bridge import require_sscha

        cc_phonons, _ = require_sscha()
        _, attr = self.data_controller.data_dicts()
        settings = attr['sscha']
        return cc_phonons.Phonons(
            os.path.join(settings['sscha_dir'], 'pop%d' % population, 'dyn'), settings['nqirr']
        )

    def _sscha_budget(self) -> dict:
        """Population budget and minimiser settings of ``attr['sscha']``, recorded in ``state.json``."""
        _, attr = self.data_controller.data_dicts()
        keys = (
            'population_sizes',
            'hessian_size',
            'min_step_dyn',
            'kong_liu_ratio',
            'meaningful_factor',
        )
        return {key: attr['sscha'][key] for key in keys}

    def _sscha_start_from(self, start_from: str, nqirr: int):
        """Matrices of ``start_from`` (an ``sscha_dir`` or a ``<dir>/dyn`` prefix) with ``nqirr`` stars."""
        import json
        import os

        from .phonon.sscha_bridge import dynamical_matrix_files, require_sscha

        cc_phonons, _ = require_sscha()
        prefix = start_from
        if os.path.isdir(start_from):
            state = json.load(open(os.path.join(start_from, 'state.json')))
            prefix = os.path.join(start_from, 'pop%d' % int(state['minimized']), 'dyn')
        if len(dynamical_matrix_files(prefix)) != nqirr:
            raise ValueError(
                'start_from %s: %d dynamical matrices, the supercell has %d irreducible q'
                % (start_from, len(dynamical_matrix_files(prefix)), nqirr)
            )
        return cc_phonons.Phonons(prefix, nqirr)

    def sscha_setup(
        self,
        temperature: float,
        supercell_matrix,
        harmonic_dynamical_matrices: str,
        sscha_dir: str = 'sscha',
        kgrid=None,
        population_sizes=(100, 100, 200, 200, 300, 300, 400, 400),
        hessian_size: int = 800,
        min_step_dyn: float = 0.05,
        kong_liu_ratio: float = 0.5,
        meaningful_factor: float = 1.0e-3,
        pp_dir: str | None = None,
        prefix: str | None = None,
        conv_thr: float = 1.0e-10,
        mixing_beta: float = 0.3,
        positive_definite: bool = True,
        electronic_temperature=None,
        start_from: str | None = None,
    ) -> None:
        """Prepare a stochastic self-consistent harmonic approximation (SSCHA) at one temperature.

        Parameters
        ----------
        temperature : float
            Ionic temperature (K).
        supercell_matrix : int or sequence of int
            Diagonal supercell of the configurations (scalar = isotropic); its q-points must be on
            the grid of ``harmonic_dynamical_matrices`` and include the instabilities to treat.
        harmonic_dynamical_matrices : str
            Path prefix ``<dir>/<prefix>.dyn`` of a ``ph.x`` q-grid run (``<prefix>.dyn0`` lists
            the grid): the starting point and the harmonic support of the interpolation.
        sscha_dir : str, optional
            Directory of the run (populations, matrices, ``state.json``); an existing run with the
            same temperature and supercell is continued.
        kgrid : sequence of int, optional
            k-grid of the supercell force runs (default: the parent grid divided by the supercell).
        population_sizes : sequence of int, optional
            Configurations per population (the last value repeats); at most ``len`` populations.
        hessian_size : int, optional
            Configurations of the final population of the free-energy Hessian.
        min_step_dyn, kong_liu_ratio, meaningful_factor : float, optional
            Minimisation step, smallest Kong-Liu effective-sample ratio, gradient threshold.
        pp_dir : str, optional
            ``pseudo_dir`` of the force runs (default: the save directory).
        prefix : str, optional
            Base pw.x prefix of the configurations (default: from the save directory).
        conv_thr, mixing_beta : float, optional
            Self-consistency of the force runs.
        positive_definite : bool, optional
            Make the imaginary harmonic frequencies positive in the starting matrices (needed for a
            harmonically unstable lattice).
        electronic_temperature : float or bool, optional
            Electrons of the force runs: ``None`` (default) keeps the occupations of the parent
            save; a temperature (K) uses Fermi-Dirac occupations at :math:`k_B T_e`; ``True`` sets
            :math:`T_e` equal to the ionic ``temperature`` (hot electrons in equilibrium with the
            lattice).
        start_from : str, optional
            Start from converged matrices of the same supercell instead of the harmonic ones: the
            ``sscha_dir`` of another run (its last minimised population, e.g. a neighbouring
            temperature of a scan) or a path prefix ``<dir>/dyn``. The harmonic matrices remain the
            support of :meth:`sscha_force_constants`.

        Returns
        -------
        None
            Stores the settings in ``attr['sscha']``; writes ``<sscha_dir>/start`` (harmonic
            matrices of the supercell q) and ``<sscha_dir>/pop0`` (starting matrices).

        Raises
        ------
        ValueError
            If ``start_from`` holds no matrices with the q-points of the supercell.

        Notes
        -----
        The force runs use PAOFLOW's supercell writer with the cutoffs and pseudopotentials of the
        parent save. Workflow: :meth:`sscha_population`, pw.x on its inputs,
        :meth:`sscha_minimize`, repeated to convergence; then :meth:`sscha_hessian` and
        :meth:`sscha_force_constants`; :meth:`sscha_status` tells which step is next.
        """
        import os

        import numpy as np

        from .phonon.io import _supercell_kgrid
        from .phonon.sscha_bridge import RY_TO_CM1, dynamical_matrix_files, starting_matrices

        arry, attr = self.data_controller.data_dicts()
        try:
            supercell = tuple(int(n) for n in np.broadcast_to(np.asarray(supercell_matrix), (3,)))
            sscha_dir = os.path.abspath(sscha_dir)
            if kgrid is None:
                kgrid = tuple(
                    int(n) for n in _supercell_kgrid(self.data_controller, np.diag(supercell))
                )
            if prefix is None:
                prefix = os.path.basename(os.path.normpath(attr['savedir'])).replace('.save', '')
            if electronic_temperature is True:
                electronic_temperature = float(temperature)
            elif electronic_temperature is False:
                electronic_temperature = None
            attr['sscha'] = dict(
                temperature=float(temperature), supercell=supercell,
                harmonic_prefix=os.path.abspath(harmonic_dynamical_matrices), sscha_dir=sscha_dir,
                kgrid=tuple(int(n) for n in kgrid), population_sizes=[int(n) for n in population_sizes],
                hessian_size=int(hessian_size), min_step_dyn=float(min_step_dyn),
                kong_liu_ratio=float(kong_liu_ratio), meaningful_factor=float(meaningful_factor),
                pp_dir=os.path.abspath(pp_dir or attr.get('fpath', '.')), prefix=prefix + '_sscha',
                conv_thr=float(conv_thr), mixing_beta=float(mixing_beta),
                electronic_temperature=None if electronic_temperature is None else float(electronic_temperature),
            )  # fmt: skip
            state = self._sscha_state() if os.path.isdir(sscha_dir) else {}
            if state and (
                state.get('temperature') != float(temperature)
                or tuple(state.get('supercell', ())) != supercell
                or state.get('electronic_temperature') != attr['sscha']['electronic_temperature']
            ):
                raise ValueError(
                    '%s holds the SSCHA run at %s K, supercell %s, electronic temperature %s: use another sscha_dir'
                    % (sscha_dir, state.get('temperature'), state.get('supercell'),
                       state.get('electronic_temperature'))
                )  # fmt: skip
            same = bool(state)
            if self.rank == 0:
                os.makedirs(sscha_dir, exist_ok=True)
                if not (same and os.path.isfile(os.path.join(sscha_dir, 'pop0', 'dyn1'))):
                    matrices, harmonic_cm1, start_cm1 = starting_matrices(
                        harmonic_dynamical_matrices, supercell, os.path.join(sscha_dir, 'start'),
                        positive_definite=positive_definite,
                    )  # fmt: skip
                    nqirr = len(dynamical_matrix_files(os.path.join(sscha_dir, 'start', 'dyn')))
                    if start_from is not None:
                        matrices = self._sscha_start_from(start_from, nqirr)
                        start_cm1 = np.sort(matrices.DiagonalizeSupercell()[0] * RY_TO_CM1)
                    os.makedirs(os.path.join(sscha_dir, 'pop0'), exist_ok=True)
                    matrices.save_qe(os.path.join(sscha_dir, 'pop0', 'dyn'))
                    state = dict(
                        temperature=float(temperature), supercell=list(supercell), nqirr=nqirr,
                        generated=0, minimized=0, converged=False, hessian_population=None,
                        electronic_temperature=attr['sscha']['electronic_temperature'],
                        **self._sscha_budget(),
                        start_from=None if start_from is None else os.path.abspath(start_from),
                        harmonic_cm1=[float(w) for w in harmonic_cm1[:9]],
                        start_cm1=[float(w) for w in start_cm1[:9]],
                    )  # fmt: skip
                    with open(os.path.join(sscha_dir, 'state.json'), 'w') as handle:
                        import json

                        json.dump(state, handle, indent=1)
                    print('SSCHA %g K, supercell %s: lowest harmonic %s cm-1 -> start %s cm-1' % (
                        temperature, 'x'.join(map(str, supercell)), np.round(harmonic_cm1[:6], 1),
                        np.round(start_cm1[3:9], 1)))  # fmt: skip
                else:
                    self._sscha_write_state(**self._sscha_budget())
                    print('SSCHA %g K: continuing %s (population %d generated, %d minimized)' % (
                        temperature, sscha_dir, state['generated'], state['minimized']))  # fmt: skip
            self.comm.Barrier()
            attr['sscha']['nqirr'] = int(self._sscha_state()['nqirr'])
        except Exception as e:
            self.report_exception('sscha_setup')
            if attr.get('abort_on_exception', False):
                raise e
        self.report_module_time('SSCHA setup')

    def sscha_population(self) -> dict | None:
        """Configurations of the next SSCHA population and their pw.x inputs.

        Returns
        -------
        dict or None
            ``population`` (index), ``inputs`` (the ``cfg_XXXX.in`` files to run with pw.x, outputs
            ``cfg_XXXX.out`` next to them) and ``hessian`` (True for the final population of the
            free-energy Hessian). A population that still waits for its forces is returned again,
            never regenerated; ``None`` after an error.

        Raises
        ------
        RuntimeError
            If the run has not converged within ``len(population_sizes)`` populations.

        Notes
        -----
        After convergence the next population (``hessian_size`` configurations) is drawn from the
        converged matrices for :meth:`sscha_hessian`.
        """
        import glob
        import os

        from .phonon.sscha_bridge import generate_population

        arry, attr = self.data_controller.data_dicts()
        result = None
        try:
            settings, state = attr['sscha'], self._sscha_state()
            if (
                state['generated'] > state['minimized']
            ):  # pending: never regenerate (outputs may exist)
                population = state['generated']
                inputs = sorted(
                    glob.glob(os.path.join(settings['sscha_dir'], 'pop%d' % population, 'cfg_*.in'))
                )
                hessian = state.get('hessian_population') == population
                if self.rank == 0:
                    print('SSCHA: population %d (%d configurations) waits for its forces, then %s' % (
                        population, len(inputs), 'sscha_hessian' if hessian else 'sscha_minimize'))  # fmt: skip
                return dict(population=population, inputs=inputs, hessian=hessian)
            hessian = bool(state['converged'])
            population = state['minimized'] + 1
            sizes = settings['population_sizes']
            if not hessian and population > len(sizes):
                raise RuntimeError('SSCHA not converged after %d populations' % len(sizes))
            size = (
                settings['hessian_size'] if hessian else sizes[min(population - 1, len(sizes) - 1)]
            )
            population_dir = os.path.join(settings['sscha_dir'], 'pop%d' % population)
            inputs = None
            if self.rank == 0:
                inputs = generate_population(
                    self.data_controller, self._sscha_matrices(population - 1), settings['temperature'],
                    size, population_dir, '%s_p%d' % (settings['prefix'], population), settings['pp_dir'],
                    settings['kgrid'], settings['conv_thr'], settings['mixing_beta'],
                    settings['electronic_temperature'],
                )  # fmt: skip
                print('SSCHA population %d: %d configurations in %s%s' % (
                    population, len(inputs), population_dir, ' (free-energy Hessian)' if hessian else ''))  # fmt: skip
            inputs = self.comm.bcast(inputs, root=0)
            self._sscha_write_state(
                generated=population, hessian_population=population if hessian else None
            )
            result = dict(population=population, inputs=inputs, hessian=hessian)
        except Exception as e:
            self.report_exception('sscha_population')
            if attr.get('abort_on_exception', False):
                raise e
        self.report_module_time('SSCHA population')
        return result

    def sscha_minimize(self, forces: str = 'qe') -> dict | None:
        """Read the forces of the last SSCHA population and minimise the free energy.

        Parameters
        ----------
        forces : {'qe'}, optional
            Source of the forces: the pw.x outputs ``cfg_XXXX.out`` of the population.

        Returns
        -------
        dict or None
            ``population``, ``converged``, ``free_energy_ry``, ``free_energy_error_ry``,
            ``kong_liu`` (final effective-sample ratio), ``size`` (configurations read) and
            ``lowest_cm1`` (lowest auxiliary frequencies); writes ``pop<p>/dyn*`` and
            ``pop<p>/summary.json``. ``None`` if there is nothing to minimise.

        Raises
        ------
        ValueError
            For an unknown ``forces``.
        RuntimeError
            If fewer than 95 % of the configurations finished.
        """
        import json
        import os

        import numpy as np

        from .phonon.sscha_bridge import load_population, minimise

        arry, attr = self.data_controller.data_dicts()
        result = None
        try:
            if forces != 'qe':
                raise ValueError("forces must be 'qe' (pw.x outputs), got %r" % forces)
            settings, state = attr['sscha'], self._sscha_state()
            population = state['generated']
            if population == 0 or population == state['minimized']:
                if self.rank == 0:
                    print('SSCHA: nothing to minimise (call sscha_population first)')
                return None
            if state.get('hessian_population') == population:
                if self.rank == 0:
                    print(
                        'SSCHA: population %d is the Hessian population: call sscha_hessian'
                        % population
                    )
                return None
            population_dir = os.path.join(settings['sscha_dir'], 'pop%d' % population)
            if self.rank == 0:
                ensemble = load_population(
                    self._sscha_matrices(population - 1), settings['temperature'], population_dir
                )
                out = minimise(
                    ensemble,
                    settings['min_step_dyn'],
                    settings['kong_liu_ratio'],
                    settings['meaningful_factor'],
                )
                out['matrices'].save_qe(os.path.join(population_dir, 'dyn'))
                result = dict(
                    population=population, converged=out['converged'], free_energy_ry=out['free_energy_ry'],
                    free_energy_error_ry=out['free_energy_error_ry'], kong_liu=out['kong_liu'],
                    size=len(ensemble.structures),
                    lowest_cm1=[float(w) for w in out['frequencies_cm1'][3:9]],
                )  # fmt: skip
                with open(os.path.join(population_dir, 'summary.json'), 'w') as handle:
                    json.dump(result, handle, indent=1)
                print('SSCHA population %d: converged %s, F = %.8f +- %.8f Ry, lowest auxiliary %s cm-1' % (
                    population, out['converged'], out['free_energy_ry'], out['free_energy_error_ry'],
                    np.round(result['lowest_cm1'][:3], 1)))  # fmt: skip
            result = self.comm.bcast(result, root=0)
            self._sscha_write_state(minimized=population, converged=bool(result['converged']))
            attr['sscha']['converged'] = bool(result['converged'])
        except Exception as e:
            self.report_exception('sscha_minimize')
            if attr.get('abort_on_exception', False):
                raise e
        self.report_module_time('SSCHA minimisation')
        return result

    def sscha_hessian(self, include_v4: bool = False) -> dict | None:
        """Free-energy Hessian of the converged SSCHA: the physical phonons and the stability verdict.

        Parameters
        ----------
        include_v4 : bool, optional
            Include the fourth-order term (the bubble term alone is the usual choice).

        Returns
        -------
        dict or None
            ``stable`` (no mode below -0.5 meV on the supercell grid) and ``lowest_cm1`` per q
            (``(q, frequency)`` pairs); writes ``<sscha_dir>/hessian/dyn*`` and sets
            ``attr['sscha']['stable']``. ``None`` before the Hessian population is computed.
        """
        import json
        import os

        from .phonon.sscha_bridge import (
            UNSTABLE_CM1,
            free_energy_hessian,
            load_population,
            lowest_frequencies,
        )

        arry, attr = self.data_controller.data_dicts()
        result = None
        try:
            settings, state = attr['sscha'], self._sscha_state()
            population = state.get('hessian_population')
            if not state.get('converged') or not population:
                if self.rank == 0:
                    print(
                        'SSCHA: the Hessian needs a converged run and its population (sscha_population)'
                    )
                return None
            if self.rank == 0:
                matrices = self._sscha_matrices(population - 1)
                ensemble = load_population(matrices, settings['temperature'],
                                           os.path.join(settings['sscha_dir'], 'pop%d' % population))  # fmt: skip
                hessian = free_energy_hessian(ensemble, include_v4=include_v4)
                os.makedirs(os.path.join(settings['sscha_dir'], 'hessian'), exist_ok=True)
                hessian.save_qe(os.path.join(settings['sscha_dir'], 'hessian', 'dyn'))
                lowest = lowest_frequencies(hessian)
                stable = all(w > UNSTABLE_CM1 for _, w in lowest)
                result = dict(
                    stable=stable, lowest_cm1=[(list(map(float, q)), w) for q, w in lowest]
                )
                with open(
                    os.path.join(settings['sscha_dir'], 'hessian', 'summary.json'), 'w'
                ) as handle:
                    json.dump(result, handle, indent=1)
                print('SSCHA %g K free-energy Hessian: lowest %.1f cm-1 -> %s' % (
                    settings['temperature'], min(w for _, w in lowest), 'stable' if stable else 'UNSTABLE'))  # fmt: skip
            result = self.comm.bcast(result, root=0)
            self._sscha_write_state(hessian_done=True, stable=bool(result['stable']))
            attr['sscha']['stable'] = bool(result['stable'])
        except Exception as e:
            self.report_exception('sscha_hessian')
            if attr.get('abort_on_exception', False):
                raise e
        self.report_module_time('SSCHA free-energy Hessian')
        return result

    def sscha_force_constants(self, matrices: str = 'auxiliary', fine_grid=None) -> dict | None:
        """Anharmonic force constants on the harmonic q-grid, for the phonon and electron-phonon steps.

        Parameters
        ----------
        matrices : {'auxiliary', 'hessian'}, optional
            ``'auxiliary'``: the converged SSCHA matrices (the Gaussian of the thermal ensemble: input
            of :meth:`special_displacement`); ``'hessian'``: the free-energy Hessian (the physical
            phonons: dispersions, electron-phonon coupling).
        fine_grid : sequence of int, optional
            Target q-grid (default: the grid of the harmonic ``ph.x`` run).

        Returns
        -------
        dict or None
            ``dynamical_matrices`` (path prefix ``<sscha_dir>/force_constants_<kind>/<prefix>.dyn``,
            the ``sscha_dynamical_matrices`` of ``ElphonSystem``), ``force_constants_file`` (QE
            ``flfrc``), ``lowest_cm1`` (lowest mode over the grid) and ``unstable_q`` (count below
            -0.5 meV). Sets ``attr['sscha_force_constants_file']`` (auxiliary) and
            ``attr['sscha_dynamical_matrices']``.

        Notes
        -----
        The anharmonic correction of the supercell grid is added to the harmonic matrices of the
        fine grid (:func:`~PAOFLOW.phonon.sscha_bridge.interpolate_correction`), so the result is
        exact on the supercell q and keeps the harmonic dispersion elsewhere.
        """
        import os

        from .phonon.sscha_bridge import (
            UNSTABLE_CM1,
            dynamical_matrix_files,
            interpolate_correction,
            lowest_frequencies,
            require_sscha,
            write_force_constants,
        )

        arry, attr = self.data_controller.data_dicts()
        result = None
        try:
            if matrices not in ('auxiliary', 'hessian'):
                raise ValueError("matrices must be 'auxiliary' or 'hessian', got %r" % matrices)
            settings, state = attr['sscha'], self._sscha_state()
            if not state.get('converged') or (
                matrices == 'hessian' and not state.get('hessian_done')
            ):
                raise RuntimeError('sscha_force_constants(%r) needs a converged run%s' % (
                    matrices, ' and sscha_hessian' if matrices == 'hessian' else ''))  # fmt: skip
            harmonic_prefix = settings['harmonic_prefix']
            grid_line = open(harmonic_prefix + '0').readline().split()
            fine_grid = tuple(int(n) for n in (fine_grid or grid_line[:3]))
            name = os.path.basename(harmonic_prefix)
            out_dir = os.path.join(settings['sscha_dir'], 'force_constants_%s' % matrices)
            prefix_out = os.path.join(out_dir, name)
            fc_path = os.path.join(settings['sscha_dir'], '%s_sscha_%s.fc' % (name[:-4], matrices))
            if self.rank == 0:
                cc_phonons, _ = require_sscha()
                source = os.path.join(settings['sscha_dir'], 'hessian', 'dyn') if matrices == 'hessian' else \
                    os.path.join(settings['sscha_dir'], 'pop%d' % state['minimized'], 'dyn')  # fmt: skip
                sscha_matrices = cc_phonons.Phonons(source, settings['nqirr'])
                harmonic_coarse = cc_phonons.Phonons(
                    os.path.join(settings['sscha_dir'], 'start', 'dyn'), settings['nqirr']
                )
                harmonic_fine = cc_phonons.Phonons(
                    harmonic_prefix, len(dynamical_matrix_files(harmonic_prefix))
                )
                fine = interpolate_correction(
                    sscha_matrices, harmonic_coarse, harmonic_fine, settings['supercell'], fine_grid
                )
                write_force_constants(fine, prefix_out, fine_grid, fc_path)
                lowest = [w for _, w in lowest_frequencies(fine)]
                result = dict(dynamical_matrices=prefix_out, force_constants_file=fc_path,
                              lowest_cm1=float(min(lowest)), unstable_q=int(sum(w < UNSTABLE_CM1 for w in lowest)))  # fmt: skip
                print('SSCHA %s force constants on %s: lowest %.1f cm-1, %d unstable q -> %s' % (
                    matrices, 'x'.join(map(str, fine_grid)), result['lowest_cm1'], result['unstable_q'], fc_path))  # fmt: skip
            result = self.comm.bcast(result, root=0)
            self._sscha_write_state(exported=sorted(set(state.get('exported', [])) | {matrices}))
            attr.setdefault('sscha_dynamical_matrices', {})[matrices] = result['dynamical_matrices']
            if matrices == 'auxiliary':
                attr['sscha_force_constants_file'] = result['force_constants_file']
        except Exception as e:
            self.report_exception('sscha_force_constants')
            if attr.get('abort_on_exception', False):
                raise e
        self.report_module_time('SSCHA force constants')
        return result

    def sscha_status(self, min_fraction: float = 0.95) -> dict | None:
        """Where the SSCHA run of :meth:`sscha_setup` stands and which step comes next.

        Parameters
        ----------
        min_fraction : float, optional
            Fraction of finished configurations a population needs before it is minimised (the
            threshold of :meth:`sscha_minimize`).

        Returns
        -------
        dict or None
            ``stage``, the next step: ``'generate'`` (:meth:`sscha_population`), ``'forces'`` (pw.x
            on ``missing``), ``'minimize'`` (:meth:`sscha_minimize`), ``'hessian'``
            (:meth:`sscha_hessian`), ``'export'`` (:meth:`sscha_force_constants`), ``'done'``, or
            ``'failed'`` (not converged within ``population_sizes``); ``population`` (pending or
            last minimised), ``inputs`` and ``missing`` (pw.x inputs of the pending population and
            those without a finished output), ``converged``, ``stable`` (``None`` before the
            Hessian), ``exported``, ``temperature``, ``electronic_temperature``, ``sscha_dir`` and
            ``history`` (the ``summary.json`` of every minimised population). ``None`` after an
            error.

        Notes
        -----
        Reads only files (``state.json``, the population folders,
        :func:`~PAOFLOW.phonon.sscha_bridge.run_status`), so a driver can call it at any time, e.g.
        from a scheduler job that decides what to submit next.
        """
        from .phonon.sscha_bridge import run_status

        arry, attr = self.data_controller.data_dicts()
        result = None
        try:
            settings = attr['sscha']
            result = run_status(settings['sscha_dir'], min_fraction=min_fraction)
            if self.rank == 0:
                print('SSCHA %g K: next step %s (population %d, %d of %d configurations missing)' % (
                    settings['temperature'], result['stage'], result['population'], len(result['missing']),
                    len(result['inputs'])))  # fmt: skip
        except Exception as e:
            self.report_exception('sscha_status')
            if attr.get('abort_on_exception', False):
                raise e
        return result

    def electron_phonon(
        self,
        supercell_matrix=None,
        displacement_distance=0.06,
        forces=None,
        elphon_dir='elphon',
        pp_dir=None,
        prefix=None,
        kgrid=None,
        hubbard_file=None,
        hubbard_card=None,
        configuration='standard',
        basispath=None,
        nbnd=None,
        is_plusminus='auto',
        displacement_mode='symmetry',
        nconfig=None,
        seed=0,
        pthr=0.95,
        shift_type=1,
        project_good_subspace=None,
        fixed_basis=True,
        locality_cutoff=None,
        ridge=1.0e-4,
    ):
        """Electron-phonon coupling via finite differences of the PAO H (Stage S7).

        Builds the electron-phonon matrix elements by finite-differencing the
        PAO Hamiltonian with respect to atomic displacements (frozen phonon in a
        supercell), reusing the projection / ``pao_hamiltonian`` pipeline and the
        phonon module's supercell machinery.

        The routine is two-phase:

        1. **Generate** (``forces=None``): initialise the phonon supercell,
           displace every atom of the reference primitive cell by
           ``+/- displacement_distance`` along x, y and z, and write one static
           ``pw.x`` SCF input per displaced supercell under
           ``<outputdir>/<elphon_dir>/`` (plus the reference ``supercell.in`` and
           a ``displacements.json`` manifest).  The displacement set is reduced
           by the crystal symmetry (via phonopy), so only the inequivalent
           displacements are computed (a single one for fcc metals).  Each
           displaced run gets a unique ``prefix`` so its ``.save`` survives, and
           ``nbnd`` is sized to the PAO projection basis of ``configuration``.
           Run ``pw.x`` on each, then re-call with ``forces='qe'``.

        2. **Analyse** (``forces='qe'``): rebuild the PAO Hamiltonian of every
           displaced supercell and central-difference to ``dV = dH/du`` (stored
           on the controller as ``elphon_dV``).  The ``g_mn^v(k, q)`` assembly
           and the derived properties land in the next stage.

        Arguments:
            supercell_matrix: Supercell for the displacements (scalar, length-3
                or 3x3). Required on the first call; reused afterwards.
            displacement_distance (float): Displacement amplitude in Bohr
                (default ``0.06``).
            forces: ``None`` -> write the displaced-supercell inputs; ``'qe'`` ->
                harvest and build ``dV``.
            elphon_dir (str): Sub-directory (under ``outputdir``) for the
                displaced supercells and the manifest.
            pp_dir (str, optional): Pseudopotential directory written into the QE
                inputs (default: the DFT ``.save`` path).
            prefix (str, optional): Base QE ``prefix`` for the supercell runs
                (each displacement appends ``_dispNNN``).
            kgrid (optional): Explicit Monkhorst-Pack grid for the supercells
                (default: the unit-cell grid scaled by the supercell size).
            hubbard_file (str, optional): ``pw.x`` input whose new-style
                ``HUBBARD`` card is appended to every input (on-site ``U`` only).
            hubbard_card (str, optional): Explicit ``HUBBARD`` card text
                (overrides ``hubbard_file``).
            configuration (str): PAO basis configuration (``'minimal'``,
                ``'standard'`` or ``'extended'``) that sizes ``nbnd`` and drives
                the analyse-phase projections.
            basispath (str, optional): Local PAO basis directory used by the
                analyse-phase projections.
            nbnd (int, optional): Explicit band count for the displaced-supercell
                SCF inputs (default: the PAO basis size for ``configuration``).
            is_plusminus ({'auto', True, False}): Passed to phonopy's
                displacement generation.  ``'auto'`` (default) keeps the
                symmetry-minimal set and takes forward differences against the
                reference supercell; ``True`` adds the explicit ``-`` for central
                differences.
            displacement_mode ({'symmetry', 'cartesian', 'random'}): ``'symmetry'``
                (default) uses phonopy's symmetry-reduced displacements (the full
                Cartesian tensor is reconstructed by the symmetry expansion);
                ``'cartesian'`` displaces every reference-cell atom explicitly
                along x, y and z (full Cartesian derivative directly, more runs);
                ``'random'`` displaces *every* supercell atom at once along a
                random direction in ``nconfig`` configurations (plus their ``-u``
                mirrors) and recovers the Cartesian derivatives of all atoms by
                local least squares in the analyse phase: the route for
                references without symmetry (thermally displaced cells, alloys).
            nconfig (int, optional): Number of random configurations
                (``'random'`` mode; ``2 * nconfig`` cells are written).
            seed (int): Seed of the random directions.
            pthr (float): Projectability threshold for the analyse phase.
            shift_type (int): Hamiltonian shift scheme for the analyse phase.
            project_good_subspace (bool, optional): Project the derivative onto
                the projectable subspace of the reference supercell before the
                fold. ``None`` (default) means ``not fixed_basis``: required with a
                moving basis, harmful with the fixed one (the projector is not
                smooth in k and the interpolated vertex overestimates lambda).
            fixed_basis (bool): Centre the PAO orbitals of every displaced
                supercell at the *reference* positions (default ``True``), so the
                finite difference is the matrix of ``dV/du`` in a fixed basis: the
                DFPT vertex in the PAO gauge up to projectability.  ``False``
                differentiates the hopping parameters of a basis that follows the
                atoms, which adds the basis-rotation term ``[H, dU]`` (off-diagonal
                elements ``(eps_n - eps_m) <m|dU|n>``) to the vertex.
            locality_cutoff (float, optional): ``'random'`` mode: radius (Bohr)
                around the two orbital sites of a Hamiltonian element within which
                atoms are fitted as unknowns; ``None`` (default) fits every element
                against all atoms (needs ``nconfig >= 3 * natoms`` for a full-rank
                fit).
            ridge (float): ``'random'`` mode: ridge regularisation relative to the
                mean diagonal of the normal equations (default ``1e-4``).

        Returns:
            None
        """
        from .elphon.do_elphon import generate_eph_inputs, run_eph
        from .phonon.io import read_hubbard_card

        arry, attr = self.data_controller.data_dicts()

        # Record the supercell so the analyse-phase helpers (assemble_eph_tensor,
        # eliashberg) can initialise phonopy without re-running the generate phase.
        if supercell_matrix is not None:
            attr['phonon_supercell_matrix'] = supercell_matrix

        if hubbard_card is None and hubbard_file is not None:
            hubbard_card = read_hubbard_card(hubbard_file, include_v=False)

        try:
            if forces is None:
                paths = generate_eph_inputs(
                    self.data_controller,
                    supercell_matrix=supercell_matrix,
                    displacement_distance=displacement_distance,
                    elphon_dir=elphon_dir,
                    pp_dir=pp_dir,
                    prefix=prefix,
                    kgrid=kgrid,
                    hubbard_card=hubbard_card,
                    configuration=configuration,
                    nbnd=nbnd,
                    is_plusminus=is_plusminus,
                    displacement_mode=displacement_mode,
                    nconfig=nconfig,
                    seed=seed,
                )
                if self.rank == 0:
                    print(
                        'Wrote %d displaced-supercell QE inputs for electron-phonon '
                        'under %s. Run pw.x on each, then re-call '
                        "electron_phonon(forces='qe')." % (len(paths), elphon_dir)
                    )
                self.report_module_time('Electron-Phonon (write inputs)')
                return

            run_eph(
                self.data_controller,
                elphon_dir=elphon_dir,
                configuration=configuration,
                basispath=basispath,
                pthr=pthr,
                shift_type=shift_type,
                project_good_subspace=project_good_subspace,
                fixed_basis=fixed_basis,
                locality_cutoff=locality_cutoff,
                ridge=ridge,
            )

        except Exception as e:
            self.report_exception('electron_phonon')
            if attr['abort_on_exception']:
                raise e

        self.report_module_time('Electron-Phonon')

    @sparse_override
    def linear_response(
        self,
        response: str = 'shc',
        gamma: float = 0.01,
        twoD: bool = False,
        t_odd: bool = False,
        full_chi2: bool = False,
        intraband: bool = False,
        interband: bool = False,
        s_tensor: list | np.ndarray | None = None,
        a_tensor: list | np.ndarray | None = None,
        eminH: float = -1.0,
        emaxH: float = 1.0,
        esize: int = 200,
        delta: float = 0.05,
    ) -> None:
        """Linear-response tensors of tutorial03 (Eqs. 1-5): spin Hall, Rashba-Edelstein, conductivity, AHC.

        Every branch is a limit of the Kubo-Bastin formula; :meth:`kubo_response` evaluates that formula
        in general (exact constant-broadening kernels, finite temperature, any operator). This method keeps
        the numbers of the tutorial03 forms.

        Parameters
        ----------
        response : {'shc', 'ree', 'cond', 'ahc'}
            Spin Hall conductivity, Rashba-Edelstein (spin density) response, charge conductivity or
            anomalous Hall conductivity.
        gamma : float
            Constant broadening of the Lorentzian spectral functions (eV), Eqs. 1, 2, 4, 5.
        twoD : bool
            Sheet values in units of e^2/hbar (the area of the first two lattice vectors replaces the
            volume); the file headers say so.
        t_odd : bool
            Compute the time-reversal-odd part (spin Hall: Fermi-surface Eq. 1; Rashba-Edelstein:
            Fermi-sea Eq. 3, or Eq. 2 with ``full_chi2``).
        full_chi2 : bool
            Fermi-sea term with finite ``gamma`` (Eq. 2) instead of the Berry-curvature limit (Eq. 3).
        intraband, interband : bool
            Only the intraband (Eq. 4) or interband (Eq. 5) part of the Fermi-surface term.
        s_tensor : array_like of int, shape ``(n, 3)``, optional
            Spin Hall components ``(spin, current, field)``, e.g. ``[[2, 0, 1]]`` for
            :math:`\\sigma^z_{xy}`. If omitted, the ``s_tensor`` of an earlier :meth:`spin_Hall` call
            (stored there as ``(current, field, spin)``) is reordered and used.
        a_tensor : array_like of int, shape ``(n, 2)``, optional
            Components ``(response, field)`` for 'ree', 'cond' and 'ahc'. If omitted, the ``a_tensor``
            of an earlier :meth:`anomalous_Hall` call is used.
        eminH, emaxH : float
            Chemical-potential window (eV); ``emaxH`` is capped at the projectability shift.
        esize : int
            Number of chemical potentials.
        delta : float
            Regulariser of the energy denominators of the Berry-curvature form (Eq. 3),
            :math:`(\\varepsilon_n-\\varepsilon_m)^2 + \\delta^2` (eV). Before 14 Nov 2026 it was fixed
            at 0.05.

        Returns
        -------
        None
            Writes ``SHC_*``, ``REE_*``, ``Cond_*`` or ``AHC_*`` files to the output directory and stores
            the tensors (``shc_tensor``, ``ree_tensor``) and settings in the DataController.

        Raises
        ------
        ValueError
            Unknown ``response``, or no tensor given and none stored by an earlier call.

        Notes
        -----
        Superseded by :meth:`kubo_response` (exact constant-broadening kernels for every term and
        observable, finite temperature); a ``FutureWarning`` says so. Signs relative to
        :meth:`kubo_response` (tests in ``tests/unit/response/test_kubo_bastin.py``):
        - 'cond' (Eqs. 1, 4, 5) and 'shc' (Eqs. 1, 2, 3) agree. The SHC includes the electron charge, as in
          Guo et al. 2008.
        - 'ree' (Eqs. 1, 2, 3) is opposite: it takes ``dHksp``, which is :math:`-\\hbar v`, as the velocity.
        - 'ahc' Eq. 3 (as :meth:`anomalous_Hall`), :math:`\\sum_n f_n\\Omega_n`, is opposite: it gives
          :math:`\\sigma_{xy}` for the magnetic moment along the spin axis of the run, matching Yao et al. 2004
          for Fe.
        - Eq. 2 of 'ahc' (``full_chi2``) agrees with the computed state, so ``full_chi2`` flips the sign of
          the AHC.
        See ``docs/internals/kubo-bastin.md``.
        """
        import warnings

        if self.rank == 0:
            warnings.warn(
                'linear_response keeps the tutorial03 equations; kubo_response evaluates the full '
                'Kubo-Bastin formula for every term and observable (see its sign notes)',
                FutureWarning,
                stacklevel=2,
            )
        arry, attr = self.data_controller.data_dicts()
        attr['response'] = response
        attr['gamma'] = gamma
        attr['twoD'] = twoD
        attr['eminH'] = eminH
        attr['emaxH'] = np.amin(np.array([attr['shift'], emaxH]))
        attr['esize'] = esize
        attr['intraband'] = intraband
        attr['interband'] = interband
        attr['t_odd'] = t_odd
        attr['full_chi2'] = full_chi2
        attr['lr_delta'] = delta

        from .response.linear_response_eqn1 import linear_response_tensors

        linear_response_tensors(arry, response, a_tensor, s_tensor)

        if response == 'shc' or response == 'ree':
            if 'Sj' not in arry:
                self.spin_operator()
        if 'deltakp' not in arry:
            if 'pksp' not in arry:
                self.gradient_and_momenta()
            self.adaptive_smearing()

        if response == 'shc':
            if t_odd:
                module = (
                    'linear_response_eqn245' if intraband or interband else 'linear_response_eqn1'
                )
            else:
                module = 'linear_response_eqn245' if full_chi2 else 'linear_response_eqn3'
        elif response == 'ree':
            if t_odd:
                module = 'linear_response_eqn245' if full_chi2 else 'linear_response_eqn3'
            else:
                module = (
                    'linear_response_eqn245' if intraband or interband else 'linear_response_eqn1'
                )
        elif response == 'cond':
            module = 'linear_response_eqn245' if intraband or interband else 'linear_response_eqn1'

        elif response == 'ahc':
            module = 'linear_response_eqn245' if full_chi2 else 'linear_response_eqn3'
        else:
            raise ValueError(f'Unknown response type: {response}')

        if module == 'linear_response_eqn245':
            from .response.linear_response_eqn245 import calc_chi
        elif module == 'linear_response_eqn1':
            from .response.linear_response_eqn1 import calc_chi
        else:
            from .response.linear_response_eqn3 import calc_chi

        calc_chi(self.data_controller)
        self.report_module_time('Linear response completed')
        self.comm.Barrier()

    @sparse_override
    def kubo_response(
        self,
        observable: str = 'charge_current',
        components: list | tuple = ('xy',),
        terms: list | tuple = ('total', 'surface', 'sea'),
        eta: float = 0.01,
        emin: float = -1.0,
        emax: float = 1.0,
        ne: int = 201,
        temperature: float = 0.0,
        regulariser: float = 0.0,
        projection: list | None = None,
        operator: np.ndarray | None = None,
        twoD: bool = False,
        write: bool = True,
        bands: int | None = None,
    ) -> dict:
        """Linear response to an electric field from the Kubo-Bastin formula at constant broadening.

        One formula for every observable and every term: conductivity, anomalous and spin/orbital
        Hall conductivities, Rashba-Edelstein (spin/orbital density), spin-orbit torque, or a user
        operator, as the full response or its Fermi-surface / Fermi-sea parts, at any temperature.

        Parameters
        ----------
        observable : str
            'charge_current', 'spin_current', 'orbital_current', 'spin_density', 'orbital_density',
            'spin_torque' or 'custom' (see :mod:`PAOFLOW.response.kubo_operators`).
        components : sequence
            Components as letters or indices, the field direction last: ``'xy'`` (current x, field
            y), ``'zxy'`` (spin z, current x, field y), ``'yx'`` (spin y, field x), ``'x'``
            (custom operator, field x).
        terms : sequence of str
            Any of 'total', 'surface', 'sea', 'surface_intraband', 'surface_interband' (exact at
            constant broadening) and 'intrinsic' (the clean limit of 'sea', i.e. the Berry-curvature
            form with the run's smearing or Fermi-Dirac occupations).
        eta : float
            Constant broadening :math:`\\eta = \\hbar/2\\tau` (eV).
        emin, emax : float
            Chemical-potential window (eV); ``emax`` is capped at the projectability shift.
        ne : int
            Number of chemical potentials.
        temperature : float
            Electronic temperature (K).
        regulariser : float
            :math:`\\delta` of the 'intrinsic' energy denominators (eV); 0.05 reproduces the
            ``do_Hall`` / tutorial03 Eq. 3 values (with the opposite sign, see Notes).
        projection : list, optional
            Orbital projection of the response operator, as ``shc_proj`` of :meth:`spin_Hall`.
        operator : ndarray, shape ``(nawf, nawf)``, optional
            The matrix of ``observable='custom'`` in the PAO basis.
        twoD : bool
            Sheet values (e^2/hbar) for the currents.
        write : bool
            Write ``kubo_<observable>_<component>.dat`` (mu and one column per term).
        bands : int, optional
            Number of bands, from the lowest, in the band sums. Default: the bands below the
            projectability shift of a DFT run (``bnd``; the bands above it are the shifted complement of
            the projection, not physical states), every band of a model. ``dielectric_tensor`` uses the
            same limit. With ``pao_hamiltonian(filtered_states='window')`` the default follows the
            kind of term instead: every state for the charge current (its intrinsic term is
            geometric), the states below the window top for the other observables, whose spin and
            orbital currents become :math:`J_W`.

        Returns
        -------
        dict
            ``{component: {'mu': ..., term: ...}}`` on every rank, in the unit of the observable
            (S/cm or e^2/hbar, (hbar/e) S/cm, hbar cm/V per cell, e a0 per cell).

        Raises
        ------
        ValueError
            Unknown observable, component or term, or a spin observable without a spinor basis.
        KeyError
            ``gradient_and_momenta`` has not run.

        Notes
        -----
        :math:`\\chi_{AB}(\\mu) = -2\\int f\\,\\mathrm{Im\\,Tr}[A\\,\\partial_\\varepsilon G^R
        \\hbar v_b\\,\\delta(\\varepsilon-H)]` per k-point, with :math:`G^R = (\\varepsilon - H +
        i\\eta)^{-1}`, split exactly into the Fermi-surface and Fermi-sea terms of Bonbien and Manchon
        and evaluated in closed form (:mod:`PAOFLOW.response.kubo_kernels`); finite temperatures
        follow from the exact thermal convolution of the :math:`T = 0` response.

        Sign: the Kubo-Bastin formula with :math:`\\hbar v = \\partial H/\\partial k` and the electron
        charge :math:`q = -|e|` (:math:`q^2` for the charge current, :math:`q` for every other
        observable), the conventions of Yao et al., PRL 92, 037204 (2004) and Guo et al., PRL 100,
        096401 (2008). Conductivity, spin and orbital Hall values carry the sign of
        :meth:`linear_response`, :meth:`spin_Hall` and :meth:`orbital_Hall`. Two older outputs differ.
        The Rashba-Edelstein routes of :meth:`linear_response` are opposite, because they take
        ``dHksp`` (:math:`-\\hbar v`) as the velocity. :meth:`anomalous_Hall` and tutorial03 Eq. 3 report
        :math:`\\sigma_{xy}` for the magnetic moment along QE's magnetization axis, whereas this method
        reports the computed state (QE's positive ``starting_magnetization`` puts the spins along +z, so
        the moment points along -z). Details: ``docs/internals/kubo-bastin.md``.

        Sparse run: supported while ``nawf <= dense_n_max`` (the kernels sum over every state of each
        k-point); the default band sums stop at the well-projected top (the shift minus
        ``shift_margin``), and ``emax`` is capped there.
        """
        from .projection.projection_operator import do_projection_operator, orbital_array
        from .response.kubo_bastin import kubo_bastin_response, write_kubo_response
        from .response.kubo_operators import OBSERVABLES

        arrays, attr = self.data_controller.data_dicts()
        if observable not in OBSERVABLES:
            raise ValueError(
                f'unknown observable {observable!r}; choose from {sorted(OBSERVABLES)}'
            )
        if 'dHksp' not in arrays:
            raise KeyError('kubo_response needs the velocities: run gradient_and_momenta first')
        base = OBSERVABLES[observable].base
        if base == 'Sj' and 'Sj' not in arrays:
            self.spin_operator(adhoc_SO=attr['adhoc_SO'])
        if base == 'Lj' and 'Lj' not in arrays:
            self.orbital_operator(adhoc_SO=attr['adhoc_SO'])
        projector = None
        if projection is not None:
            if 'naw' not in arrays:
                arrays['naw'] = orbital_array(self.data_controller)
            projector = do_projection_operator(self.data_controller, np.array(projection))
        if isinstance(components, str):
            components = [components]
        mu = np.linspace(emin, min(emax, attr['shift']), ne)

        results = kubo_bastin_response(
            self.data_controller,
            observable,
            components,
            mu,
            eta,
            terms=terms,
            temperature=temperature,
            regulariser=regulariser,
            projector=projector,
            operator=operator,
            two_dimensional=twoD,
            bands=bands,
        )
        if write:
            header = f'eta = {eta} eV; T = {temperature} K; regulariser = {regulariser} eV'
            write_kubo_response(self.data_controller, observable, results, twoD, header)
        self.report_module_time('Kubo-Bastin response')
        return results

    @sparse_override
    def kubo_optical_response(
        self,
        observable: str = 'charge_current',
        components: list | tuple = ('xx', 'xy'),
        terms: list | tuple = ('total', 'interband', 'intraband'),
        eta: float = 0.05,
        omega_min: float = 0.0,
        omega_max: float | None = None,
        nomega: int = 501,
        mu: float = 0.0,
        temperature: float = 0.0,
        degenerate_threshold: float = 1.0e-4,
        projection: list | None = None,
        operator: np.ndarray | None = None,
        twoD: bool = False,
        write: bool = True,
        bands: int | None = None,
    ) -> dict:
        """Frequency-dependent (optical) linear response from the Kubo-Greenwood formula.

        The optical counterpart of :meth:`kubo_response`, with the same observables, components, units
        and sign convention: optical conductivity and Hall conductivity (magneto-optics), AC spin and
        orbital Hall, AC Edelstein, spin-orbit torque, user operators.

        Parameters
        ----------
        observable : str
            As :meth:`kubo_response`.
        components : sequence
            As :meth:`kubo_response` (field direction last), e.g. ``['xx', 'xy']``.
        terms : sequence of str
            'total', 'interband' (transitions between bands) and 'intraband' (Drude term of the
            bands at the Fermi level, :math:`\\hbar/\\tau = 2\\eta`).
        eta : float
            Broadening (eV): the half-width of the transitions; the damping of the oscillators and
            of the Drude term is :math:`\\gamma = 2\\eta = \\hbar/\\tau`.
        omega_min, omega_max : float
            Photon-energy window (eV). The default ``omega_max`` is the energy range of the bands
            (capped at the projectability shift).
        nomega : int
            Number of photon energies.
        mu : float
            Chemical potential (eV, the energy zero of the run).
        temperature : float
            Electronic temperature (K); 0 uses the run's smearing for the occupations.
        degenerate_threshold : float
            Bands closer than this (eV) count as degenerate and enter the intraband term.
        projection : list, optional
            Orbital projection of the response operator, as ``shc_proj`` of :meth:`spin_Hall`.
        operator : ndarray, shape ``(nawf, nawf)``, optional
            The matrix of ``observable='custom'``.
        twoD : bool
            Sheet values (e^2/hbar) for the currents.
        write : bool
            Write ``kubo_optical_<observable>_<component>.dat`` (omega, Re and Im of every term).
        bands : int, optional
            Number of bands in the sums, as in :meth:`kubo_response` (default the bands below the
            projectability shift of a DFT run, every band of a model; with
            ``pao_hamiltonian(filtered_states='window')``, the states below the window top for every
            observable, the spin and orbital currents as :math:`J_W`).

        Returns
        -------
        dict
            ``{component: {'omega': ..., term: complex values}}`` on every rank.

        Raises
        ------
        ValueError
            Unknown observable, component or term, or a spin observable without a spinor basis.
        KeyError
            ``gradient_and_momenta`` has not run.

        Notes
        -----
        .. math::

            \\chi_{AB}(\\omega) = s_q\\Big[-i\\sum_{\\varepsilon_{mn}\\ne0}
            \\frac{(f_n-f_m)A_{nm}(\\hbar v_b)_{mn}\\,(\\varepsilon_{mn}+\\hbar\\omega)}
            {\\varepsilon_{mn}(\\varepsilon_{mn}^2-\\hbar^2\\omega^2-i\\gamma\\hbar\\omega)}
            + \\frac{i}{\\hbar\\omega+i\\gamma}\\sum_{\\varepsilon_{mn}=0}(-f'_n)A_{nm}(\\hbar v_b)_{mn}\\Big],

        :math:`\\varepsilon_{mn} = \\varepsilon_m-\\varepsilon_n`, :math:`\\gamma = 2\\eta`, summed over
        k-points with the unit factor of the observable. Each transition is a damped (Lorentz)
        oscillator, the lineshape of :meth:`dielectric_tensor` (``delta`` = :math:`2\\eta`) and
        epsilon.x: no absorption below the gap of an insulator, and at :math:`\\omega = 0` the
        interband Hall part equals the ``intrinsic`` term of :meth:`kubo_response` at any
        :math:`\\eta`. :math:`\\mathrm{Re}\\,\\sigma_{aa}` is the absorptive part; the Hall part is
        Eq. 7 of Yao et al., PRL 92, 037204 (2004), with the oscillator damping. The intraband part
        at :math:`\\omega = 0` is the Boltzmann limit of :meth:`kubo_response`. With
        :math:`\\varepsilon = 1 + i\\sigma/(\\varepsilon_0\\omega)` the charge-current response is the
        dielectric tensor of :meth:`dielectric_tensor`, plus its antisymmetric (Hall, MCD) part.

        Sign convention (as :meth:`kubo_response`): the Kubo formula with the electron charge
        :math:`q = -|e|` (:math:`s_q = +1` for the charge current, :math:`-1` otherwise); a magnet's
        response is that of the computed spin configuration (QE's positive ``starting_magnetization``
        puts the spins along +z, the moment along -z). The magneto-optical outputs of
        :meth:`anomalous_Hall` (``MCD*``) refer to the reversed moment.

        Sparse run: supported while ``nawf <= dense_n_max``, with ``omega_max`` given (its default
        needs the band range of the whole mesh before the pass); band sums as in
        :meth:`kubo_response`.
        """
        from mpi4py import MPI

        from .projection.projection_operator import do_projection_operator, orbital_array
        from .response.kubo_operators import OBSERVABLES
        from .response.kubo_optical import kubo_optical_response, write_kubo_optical_response

        arrays, attr = self.data_controller.data_dicts()
        if observable not in OBSERVABLES:
            raise ValueError(
                f'unknown observable {observable!r}; choose from {sorted(OBSERVABLES)}'
            )
        if 'dHksp' not in arrays:
            raise KeyError(
                'kubo_optical_response needs the velocities: run gradient_and_momenta first'
            )
        base = OBSERVABLES[observable].base
        if base == 'Sj' and 'Sj' not in arrays:
            self.spin_operator(adhoc_SO=attr['adhoc_SO'])
        if base == 'Lj' and 'Lj' not in arrays:
            self.orbital_operator(adhoc_SO=attr['adhoc_SO'])
        projector = None
        if projection is not None:
            if 'naw' not in arrays:
                arrays['naw'] = orbital_array(self.data_controller)
            projector = do_projection_operator(self.data_controller, np.array(projection))
        if isinstance(components, str):
            components = [components]
        if omega_max is None:
            top = self.comm.allreduce(float(np.max(arrays['E_k'])), op=MPI.MAX)
            bottom = self.comm.allreduce(float(np.min(arrays['E_k'])), op=MPI.MIN)
            omega_max = min(top, attr['shift']) - bottom
        omegas = np.linspace(omega_min, omega_max, nomega)

        results = kubo_optical_response(
            self.data_controller,
            observable,
            components,
            omegas,
            mu,
            eta,
            terms=terms,
            temperature=temperature,
            degenerate_threshold=degenerate_threshold,
            projector=projector,
            operator=operator,
            two_dimensional=twoD,
            bands=bands,
        )
        if write:
            header = f'eta = {eta} eV; mu = {mu} eV; T = {temperature} K'
            write_kubo_optical_response(self.data_controller, observable, results, twoD, header)
        self.report_module_time('Kubo-Greenwood optical response')
        return results
