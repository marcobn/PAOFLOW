# Band structure of silicon: PAOFLOW, BoltzTraP2 and Quantum ESPRESSO

This page compares two ways of interpolating the Kohn–Sham bands of silicon from a uniform k-mesh, PAOFLOW and BoltzTraP2, with the bands that Quantum ESPRESSO computes directly at every point of a path. From a $24\times24\times24$ mesh, the PAOFLOW valence bands deviate from Quantum ESPRESSO by 0.8 meV (root mean square) and those of BoltzTraP2 by 7.8 meV.

## What is compared

All three sets of bands come from one self-consistent calculation, that of the case [`si_bands_transport`](https://github.com/marcobn/PAOFLOW/tree/develop/examples/cases/si_bands_transport) (PBE, norm-conserving pseudopotential, 18 Ry cutoff):

| Bands | Input | How a band energy off the mesh is obtained |
| --- | --- | --- |
| Quantum ESPRESSO | the self-consistent density | a `bands` run of `pw.x` at each of the 2007 points of the path: the reference |
| PAOFLOW | a non-self-consistent run on a $24\times24\times24$ mesh, 18 bands | the Kohn–Sham states are projected on pseudo-atomic orbitals, and the resulting Hamiltonian is Fourier interpolated and diagonalised (see [Fourier interpolation](../learn/theory/fourier-interpolation.md#fourier-interpolation)) |
| BoltzTraP2 | the eigenvalues of the same run | each band, numbered by energy, is fitted by a smooth Fourier series of star functions that passes through the eigenvalues of the mesh |

The case itself uses a $12\times12\times12$ mesh. The comparison uses the denser mesh because BoltzTraP2 has only the eigenvalues to work with and is normally given a denser mesh than a PAOFLOW run needs. The path is that of the case, written for Quantum ESPRESSO by `bands(..., write_QE_path=True)`. BoltzTraP2 runs with five star functions per k-point, the default of `btp2 interpolate`; 60 star functions change the deviations below by less than 4 meV.

The energies of the three codes are on one absolute scale. The figure refers them to the valence band maximum, which is the zero of the PAOFLOW output.

## Deviation from Quantum ESPRESSO

![Band structure of silicon along a path through the Brillouin zone from Quantum ESPRESSO, PAOFLOW and BoltzTraP2, and below it the deviation of each interpolation from Quantum ESPRESSO for the four valence bands and the four lowest conduction bands](../_static/images/benchmarks/si-bands.png)

The top panel shows the four valence bands and the lowest conduction bands of Quantum ESPRESSO and of the two interpolations. The two lower panels show the difference of each interpolation from Quantum ESPRESSO, for the four valence bands and for the four lowest conduction bands. The table gives the root mean square and the largest value of these differences over the path, and the indirect gap on the path.

| Bands | Valence bands (meV) | Conduction bands (meV) | Gap (eV) |
| --- | --- | --- | --- |
| Quantum ESPRESSO, direct | | | 0.755 |
| PAOFLOW | 0.8, largest 6.2 | 4.6, largest 42.1 | 0.755 |
| BoltzTraP2 | 7.8, largest 70.3 | 31.4, largest 200.1 | 0.756 |

Both interpolations are exact at the points of the DFT mesh, so every deviation is an error between mesh points. The two codes differ in its size and in where it is largest.

BoltzTraP2 is least accurate where bands cross. A band numbered by energy has a kink at a crossing, and a smooth Fourier series reproduces a kink only with many terms. The largest deviations of BoltzTraP2 are therefore in the conduction bands, which cross near K, U and W, where they reach 200 meV. PAOFLOW interpolates the Hamiltonian matrix, whose elements are smooth through a crossing, and its largest deviation in the conduction bands is 42 meV.

The PAOFLOW deviation is an aliasing error: the hoppings of the PAO Hamiltonian have not decayed at the edge of the box of lattice vectors that the mesh gives (see [Aliasing](../learn/theory/fourier-interpolation.md#aliasing)). It falls quickly with the mesh: from the $12\times12\times12$ mesh of the case the valence deviation is 15.4 meV, against 0.8 meV here. For BoltzTraP2 the two numbers are 24.6 and 7.8 meV. On the $12\times12\times12$ mesh, placing each element of the Hamiltonian at the shortest image of its lattice vector (`interpolation='wigner_seitz'`, see [How to choose the lattice vectors of the Fourier interpolation](../learn/howtos/fourier-interpolation.md)) lowers the valence deviation to 4.2 meV and the error of the gap from 8 meV to 1 meV, but leaves that of the conduction bands at 12.8 meV, against 14.6 meV, because the hoppings missing beyond the supercell are not restored by placing the others differently.

## What this means for your calculation

The accuracy of the interpolated bands is set by the DFT mesh, and for silicon a $24\times24\times24$ mesh gives the valence bands to 1 meV. An error of a few meV in a band edge matters for transport, where it changes the conductivity near the edge by tens of percent (see the [transport benchmark](boltzmann-transport.md)). To check your own material, compare the results from two DFT meshes.

## Cost of the runs

Wall times of the runs behind the figure, on the machine of the [index page](index.md#codes-and-machine).

| Run | Code | Processes | Wall time |
| --- | --- | --- | --- |
| scf, then nscf on the $24\times24\times24$ mesh, shared by PAOFLOW and BoltzTraP2 | `pw.x` | 16 | 9 s |
| bands at the 2007 k-points of the path, the reference | `pw.x` | 16 | 35 s |
| bands on the path from the nscf run | PAOFLOW | 16 | 16 s |
| bands on the path from the nscf run, plus the transport of the [transport benchmark](boltzmann-transport.md) | BoltzTraP2 | 1 | 13 s |
