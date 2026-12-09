# How to choose the lattice vectors of the Fourier interpolation

On this page you choose the lattice vectors on which PAOFLOW places the real-space Hamiltonian $H(\mathbf{R})$ when it interpolates the PAO Hamiltonian between the k-points of the DFT grid. By default it uses a box of lattice vectors centred on the origin. The `interpolation` argument of {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.bands` and {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.interpolated_hamiltonian` places each element instead at its shortest image, as Wannier interpolation does: the shortest image of its lattice vector, or of the bond it describes. The choice adds no approximation and costs about the same. It leaves the bands at the DFT k-points unchanged, and between them it changes the interpolation error, which shows in the band edges and in every property computed on the interpolated mesh.

:::{tip}
This page is built on the case [`si_bands_transport`](https://github.com/marcobn/PAOFLOW/tree/develop/examples/cases/si_bands_transport): open it in PAOFLOW Studio with *Examples…* → `si_bands_transport`, or copy it with `paoflow-gen --example si_bands_transport`. Download {download}`interpolation.py <fourier-interpolation/interpolation.py>` into the copy, or beside your own calculation, to run the bands and the transport of the case once per choice, each in `output_<choice>/`. Download {download}`figures.py <fourier-interpolation/figures.py>` to redraw the figures of this page from that run. It reads the output folders, the Fermi energy in `silicon.save`, and `bands.out`, the output of the DFT band run {download}`bands.in <projections/bands.in>`. To skip the QE runs, copy the case with `paoflow-gen --example si_bands_transport --with-data`. It extracts `bands.out` and `silicon.save` from `si_bands_transport-v1.tar.gz` of the release [case-data](https://github.com/marcobn/PAOFLOW/releases/tag/case-data). Then run `python interpolation.py > interpolation.log` in the copy, in about 2 minutes as one process.
:::

## The three choices

The DFT grid of $N_1\times N_2\times N_3$ k-points determines each element of $H(\mathbf{R})$ only up to a lattice vector of the Born–von Kármán supercell, the cell $N_1\mathbf{a}_1\times N_2\mathbf{a}_2\times N_3\mathbf{a}_3$. At the DFT k-points every choice of vector gives the same Hamiltonian. Between them, the element contributes with the phase of the vector it is placed at. Because the hoppings decay with distance, the true hopping is best represented by the shortest of the candidate vectors ([The shortest image of each lattice vector](../theory/fourier-interpolation.md#the-shortest-image-of-each-lattice-vector)). The box does not always hold that vector: it is a parallelepiped in crystal coordinates, so for an fcc lattice it holds vectors up to nearly twice as long as their shortest image.

| Choice | `bands()` | `interpolated_hamiltonian()` | Each element sits at | Symmetry between the DFT k-points |
| --- | --- | --- | --- | --- |
| Box (default) | `'fft_grid'` | `'zero_padding'` | its vector in the box $-N_i/2 \le n_i < N_i/2$ | can be lower than that of the crystal |
| Shortest image of the lattice vector | `'wigner_seitz'` | `'wigner_seitz'` | the shortest $\mathbf{R}$, shared equally among images of equal length | keeps the operations that leave every atom in place |
| Shortest image of the bond | `'wigner_seitz_pairs'` | `'wigner_seitz_pairs'` | the shortest bond from the atom of one orbital to the atom of the other | the full space group of the crystal |

With one atom per cell the last two choices are the same. With more, as in Si, only the bond images keep the operations that exchange the atoms: in the diamond structure, the fourfold rotations and the mirrors ([The shortest image of each bond](../theory/fourier-interpolation.md#the-shortest-image-of-each-bond)).

## Running the three choices

The workflow builds the PAO Hamiltonian of the case and runs the calls of the case's `main.py` that follow it, once per choice. The two calls that differ from `main.py` take the `interpolation` argument: the band path, with the value for `bands()`, and the $24\times24\times24$ mesh, with the value for `interpolated_hamiltonian()`. Every later call works on the interpolated mesh and needs no argument. The path has 500 points, those of the DFT band run in the case data, and the DOS is left out because the page does not use it.

```{literalinclude} fourier-interpolation/interpolation.py
:language: python
:end-before: '# The box of lattice vectors centred on the origin'
```

The first run uses the default, the box:

```{literalinclude} fourier-interpolation/interpolation.py
:language: python
:start-after: '# The box of lattice vectors centred on the origin'
:end-before: '# The shortest image of every lattice vector'
```

The second places each element at the shortest image of its lattice vector:

```{literalinclude} fourier-interpolation/interpolation.py
:language: python
:start-after: '# The shortest image of every lattice vector'
:end-before: '# The shortest image of every bond'
```

The third places it at the shortest image of the bond between the atoms of its two orbitals:

```{literalinclude} fourier-interpolation/interpolation.py
:language: python
:start-after: '# The shortest image of every bond'
```

## Bands against the DFT band run

The DFT band run computes the Kohn–Sham eigenvalues directly at 65 points of the path, and so measures the interpolation error where it lives, between the points of the DFT grid.

![Band structure of Si along the high-symmetry path of the fcc Brillouin zone for the box, the shortest images of lattice vectors and the shortest images of bonds, with the eigenvalues of the DFT band run, and below it the deviation of each choice from DFT for the four valence bands and the four lowest conduction bands](../../_static/images/howtos/fourier-interpolation/bands.png)

On the scale of the band structure the three choices coincide with each other and with DFT. The two lower panels, in the layout of the [band benchmark](../../benchmarks/bands.md), show the deviation of every band at each DFT point. In the valence bands the deviations of the box are the largest, up to several tens of meV of either sign, most of all on the segments from K to $\Gamma$ and from $\Gamma$ to L. In the conduction bands the three choices deviate by similar amounts. The next figure shows, on a logarithmic scale, the largest deviation over the bands at each point:

![Largest error of the PAO bands of Si against a DFT band run along the high-symmetry path of the fcc Brillouin zone, for the box, the shortest images of lattice vectors and the shortest images of bonds, separately for the four valence bands and the four lowest conduction bands](../../_static/images/howtos/fourier-interpolation/band_errors.png)

At the five points of the path that lie on the $12\times12\times12$ DFT grid, marked by triangles, the three choices agree with DFT to 0.1 meV, as the interpolation is exact there ([Exactness on the DFT grid](../theory/fourier-interpolation.md#exactness-on-the-dft-grid)). Between them, the shortest images reduce the largest valence-band error from 77 meV for the box to 25 meV for the images of lattice vectors and 23 meV for the images of bonds. Within 0.5 eV of the valence band maximum and of the conduction band minimum, the largest error falls from 23 meV to 6 and 7 meV. As a result the indirect gap on the path is 0.756 eV with either kind of image, as in DFT, and 0.746 eV with the box.

In the conduction bands the gain is smaller. Below 6 eV the largest error falls from 39 meV for the box to 25 meV for either kind of image, and above 6 eV every choice keeps errors of 77 to 87 meV, the images slightly more than the box. Placing the elements differently does not restore the hoppings that reach beyond the supercell, so there only a denser DFT grid reduces the error; the [band benchmark](../../benchmarks/bands.md) shows the effect of one.

## Transport on the interpolated mesh

The transport of the case is computed on the $24\times24\times24$ mesh, with the same adaptive smearing and constant relaxation time $\tau$ for each choice. The figure has the layout of the [transport benchmark](../../benchmarks/boltzmann-transport.md): the conductivity and the Seebeck coefficient of the three choices above, and below each the two kinds of image relative to the box, as a ratio for $\sigma$ and as a difference for $S$, which changes sign.

![Conductivity and Seebeck coefficient of Si at 300 K against chemical potential for the box, the shortest images of lattice vectors and the shortest images of bonds, and below each the two kinds of image relative to the box](../../_static/images/howtos/fourier-interpolation/transport.png)

The three curves differ only near the band edges. There the conductivity depends exponentially on the position of the band edge, which moves by several meV between the choices. At the valence band maximum the shortest images raise $\sigma_{xx}$ above that of the box by 8% for lattice vectors and 11% for bonds, and at the conduction band minimum they lower it by 11% and 8%. The Seebeck coefficients at the band edges differ by at most 6 $\mu$V/K. Inside the gap, shaded, the adaptive smearing dominates the result ([transport benchmark](../../benchmarks/boltzmann-transport.md)), so this region does not test the interpolation. The transport benchmark compares the results from the $12\times12\times12$ grid with a reference from a denser DFT grid, and finds the shortest images of lattice vectors the closer to it.

The choice also decides whether the conductivity tensor has the symmetry of the crystal. Si is cubic, so its three diagonal elements must be equal. Their spread at the valence band maximum is:

| | Box | `'wigner_seitz'` | `'wigner_seitz_pairs'` |
| --- | --- | --- | --- |
| $(\max - \min)/\mathrm{mean}$ of $\sigma_{xx}$, $\sigma_{yy}$, $\sigma_{zz}$ | 1.9% | 0.8% | below 0.01% |

The box and the images of lattice vectors break some of the operations of the crystal, and only the images of bonds keep them all.

## Choosing the interpolation

Pass `interpolation='wigner_seitz_pairs'` to both `bands()` and `interpolated_hamiltonian()`. It needs the atom that carries each orbital, which PAOFLOW does not have after {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.doubling_Hamiltonian` or {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.adhoc_spin_orbit`. Use `'wigner_seitz'` there.

The difference between the box and the shortest images is also a check on the DFT grid. Both choices hold the same $H(\mathbf{R})$, so when a property you need differs between them by more than its required precision, the hoppings have not decayed within the supercell, and the DFT grid is too coarse for that property. When the two agree, the result is independent of how the interpolation places the elements.

The choice applies to the band path of `bands()` and to the mesh of `interpolated_hamiltonian()`, and through the mesh to every property computed on it, such as the DOS, the transport and the dielectric function. The band paths of the Berry-phase and topology methods keep the box.

## Troubleshooting

| Message | Meaning | What to do |
| --- | --- | --- |
| `Wigner-Seitz interpolation: the grid ... cannot hold the Wigner-Seitz images of the ... mesh` | the interpolated mesh is too small to hold every image, so the band velocities would not be derivatives of the interpolated bands | use a mesh of at least the size the message names, about 1.5 times the DFT grid for fcc and bcc lattices; the default mesh, twice the DFT grid, is large enough |
| `interpolation='wigner_seitz_pairs' needs one centre per orbital` | the cell was doubled or spin–orbit coupling added after the projections | use `interpolation='wigner_seitz'` |
| `interpolation=... has no sparse implementation` | the sparse backend evaluates the box only | use the default, or a dense run |

## Where to go next

- [Fourier interpolation of the PAO Hamiltonian](../theory/fourier-interpolation.md): aliasing, the box and the shortest images, and why the images of bonds keep the symmetry.
- [Wigner–Seitz interpolation](../../internals/wigner-seitz-interpolation.md): how the images are found and placed on the mesh at the cost of one fast Fourier transform.
- [How to choose the projections onto the PAO basis](projections.md): the basis that sets the other part of the band error.
