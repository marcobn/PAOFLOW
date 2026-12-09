# Boltzmann transport of silicon: PAOFLOW and BoltzTraP2

This page compares the conductivity, the Seebeck coefficient and the electronic thermal conductivity of silicon at 300 K from PAOFLOW and from BoltzTraP2, both in the constant relaxation time approximation and both from the same DFT calculation on a $24\times24\times24$ mesh. The conductivities agree within 5% and the Seebeck coefficients within 4 $\mu$V/K when the chemical potential $\mu$ lies inside a band. At the band edges the conductivities differ by 5 to 12%, because there the result depends exponentially on the position of the band edge. Near mid-gap BoltzTraP2 gives a thermal conductivity down to a quarter of that of PAOFLOW, because it cuts the Fermi window at $18.4\,k_BT$.

## What is compared

Both codes evaluate the same expressions, the moments of the transport distribution in [Boltzmann transport in the relaxation-time approximation](../learn/theory/boltzmann-transport.md#transport-moments), with a relaxation time $\tau$ that is the same for every state. They differ in the bands and velocities they are evaluated on and in how the sum over the Brillouin zone is done:

| | PAOFLOW | BoltzTraP2 |
| --- | --- | --- |
| Bands and velocities | the PAO Hamiltonian, Fourier interpolated to a $72^3$ mesh | each band fitted by star functions, 60 per DFT k-point |
| Sum over the Brillouin zone | at each eigenvalue, with the derivative of the Fermi function (`smearing=None`) | a histogram of the transport distribution with 5 meV bins, then the integral over the Fermi window, which is set to zero for $\lvert\varepsilon - \mu\rvert > 18.4\,k_BT$ |
| Approximations | constant $\tau$, rigid bands, 300 K | the same |

The DFT calculation is that of the case [`si_bands_transport`](https://github.com/marcobn/PAOFLOW/tree/develop/examples/cases/si_bands_transport), with the non-self-consistent run on a $24\times24\times24$ mesh instead of the $12\times12\times12$ mesh of the case. The results are functions of $\mu$, measured from the valence band maximum, and are divided by $\tau$. All tensors are cubic, and the page shows their $xx$ component.

The file `kappa` of PAOFLOW holds the thermal conductivity at zero field, $\kappa_0 = \kappa + T S^2 \sigma$ (see [Conductivity, Seebeck coefficient and thermal conductivity](../learn/theory/boltzmann-transport.md#conductivity-seebeck-coefficient-and-thermal-conductivity)). The comparison uses $\kappa = \kappa_0 - T S^2 \sigma$, the quantity at zero current that BoltzTraP2 writes.

## Agreement of the two codes

![Conductivity, Seebeck coefficient and electronic thermal conductivity of silicon at 300 K against chemical potential from PAOFLOW and BoltzTraP2, and below each the ratio or the difference of the two codes](../_static/images/benchmarks/si-transport.png)

The upper panels show $\sigma/\tau$, $S$ and $\kappa/\tau$ against $\mu$. The panel below each shows BoltzTraP2 relative to PAOFLOW: the ratio for $\sigma$ and $\kappa$, and the difference for $S$, which changes sign. The grey band is the gap. The table gives the values at six chemical potentials:

| $\mu$ (eV) | $\sigma/\tau$ (S m$^{-1}$ s$^{-1}$), PAOFLOW | BoltzTraP2 | Ratio | $S$ (mV/K), PAOFLOW | BoltzTraP2 | Ratio of $\kappa/\tau$ |
| --- | --- | --- | --- | --- | --- | --- |
| $-0.5$ | $1.57\times10^{20}$ | $1.63\times10^{20}$ | 1.04 | 0.019 | 0.021 | 1.02 |
| 0, valence band maximum | $2.22\times10^{18}$ | $2.10\times10^{18}$ | 0.95 | 0.239 | 0.257 | 0.87 |
| 0.2 | $1.29\times10^{15}$ | $1.14\times10^{15}$ | 0.89 | 0.876 | 0.900 | 0.86 |
| 0.6 | $7.54\times10^{15}$ | $6.82\times10^{15}$ | 0.90 | $-0.729$ | $-0.742$ | 0.92 |
| 0.755, conduction band minimum | $2.30\times10^{18}$ | $2.15\times10^{18}$ | 0.93 | $-0.241$ | $-0.252$ | 0.94 |
| 1.3 | $2.77\times10^{20}$ | $2.75\times10^{20}$ | 0.99 | $-0.025$ | $-0.026$ | 1.02 |

Inside the bands, for $\mu$ between $-1.0$ and $-0.1$ eV and between 0.9 and 1.6 eV, the ratio of the conductivities stays between 0.985 and 1.049 and the Seebeck coefficients differ by at most 3.6 $\mu$V/K.

From each band edge to 0.25 eV into the gap, BoltzTraP2 gives a conductivity 5 to 12% below that of PAOFLOW. In this range the carriers are in the Boltzmann tail of a band, and $\sigma \propto \exp(-|E_\mathrm{edge} - \mu|/k_BT)$ with $k_BT = 25.9$ meV. A shift of the band edge by 2.5 meV therefore changes $\sigma$ by 10%. Differences of this size are within the error of both interpolations on this mesh (see the [band benchmark](bands.md)), so the two results cannot be told apart at this level. The same sensitivity applies to any code that computes the transport of a non-degenerate semiconductor.

BoltzTraP2 depends little on the number of star functions: with 5 per k-point, the default of `btp2 interpolate`, the conductivities of the table change by less than 3%.

## Thermal conductivity near mid-gap

Between $\mu = 0.25$ and 0.5 eV the two codes differ by much more than at the band edges. The ratio of the thermal conductivities falls to 0.26 at $\mu = 0.44$ eV, that of the conductivities to 0.73 at 0.37 eV, and the Seebeck coefficients differ by up to 0.10 mV/K. This difference does not come from the bands. It comes from the Fermi window of BoltzTraP2.

The shape of $\kappa(\mu)$ in the gap, two minima with a maximum between them, is the bipolar thermal conductivity. With holes and electrons both present, an electron–hole pair carries the gap energy down the temperature gradient without a net current, and

$$
\kappa = \kappa_h + \kappa_e + T\,\frac{\sigma_h \sigma_e}{\sigma_h + \sigma_e}\,(S_h - S_e)^2 .
$$

The last term is largest where $\sigma_h = \sigma_e$, at $\mu = 0.38$ eV, and there it exceeds the other two by two orders of magnitude, because $S_h - S_e \approx (E_g + 5k_BT)/eT$ is 34 times $k_B/e$. The minima lie where it equals the thermal conductivity of the majority carrier, about 0.07 eV to either side.

At these chemical potentials every carrier is far from $\mu$: at mid-gap both band edges are 0.38 eV, or $14.6\,k_BT$, away. BoltzTraP2 sets the Fermi window $-\partial f^0/\partial\varepsilon$ to zero where the Fermi function differs from 0 or 1 by less than $10^{-8}$, that is for $|\varepsilon - \mu| > 18.4\,k_BT = 0.476$ eV. At mid-gap it then counts only the states within 0.1 eV of each band edge. The threshold is a constant of the BoltzTraP2 source (`_FD_THRESHOLD` in `fd.py`), not an option of `btp2` or an argument of its functions, so the comparison keeps BoltzTraP2 as it is distributed. The states it leaves out are the ones with the largest $|\varepsilon - \mu|$, which weigh most in the second moment, so $\kappa$ loses more than $\sigma$.

Each code can be tested against the expression above without reference to the other. Deep in the gap, $\sigma_h$ and $\sigma_e$ are exponential in $\mu$, $S_h$ and $S_e$ are linear in $\mu$ with slope $1/eT$, and $\kappa_h/\sigma_h$ and $\kappa_e/\sigma_e$ are constant, so the values of a code at $\mu = 0.15$ eV and at 0.60 eV fix every term:

| $\mu$ (eV) | $\kappa$ of PAOFLOW over its two-carrier value | $\kappa$ of BoltzTraP2 over its two-carrier value | $\sigma$ of BoltzTraP2 over its two-carrier value |
| --- | --- | --- | --- |
| 0.25 | 0.98 | 0.90 | 1.00 |
| 0.30 | 0.99 | 0.37 | 0.98 |
| 0.375 | 1.00 | 0.76 | 0.82 |
| 0.45 | 1.00 | 0.33 | 0.98 |
| 0.50 | 1.00 | 0.88 | 1.00 |

PAOFLOW follows the two-carrier expression within 2%, and its conductivity within 1%. BoltzTraP2 falls below it wherever a band edge lies further than about 0.3 eV from $\mu$. For a semiconductor with a gap above about 0.6 eV at 300 K, the conductivity and the thermal conductivity that BoltzTraP2 (version 26.3.1) gives near mid-gap are therefore too small. PAOFLOW evaluates the Fermi window at every eigenvalue, without a cutoff.

## What this means for your calculation

The agreement above is that of converged runs. Two settings of the case, which is built to run in a minute, change the result at the band edges and in the gap, and the pages on [Fourier interpolation](../learn/theory/fourier-interpolation.md#aliasing) and on [smearing](../learn/theory/boltzmann-transport.md#transport-distribution-and-smearing) explain why.

The first is the DFT mesh. From the $12\times12\times12$ mesh of the case and the default interpolation, the PAOFLOW conductivity is 20 to 23% below the result above at the valence band edge and 23 to 27% above it at the conduction band edge, where the interpolated conduction band minimum lies 8 meV too low. With the shortest images of the lattice vectors (`interpolation='wigner_seitz'`, see [How to choose the lattice vectors of the Fourier interpolation](../learn/howtos/fourier-interpolation.md)), the same mesh gives a conductivity within 3% of the result above at every chemical potential of the table. BoltzTraP2 from the $12\times12\times12$ mesh is 44% low at the valence band edge.

The second is the smearing. With adaptive Gaussian smearing, the Gaussian tails of the band-edge states reach into the gap, where the exact transport distribution vanishes, and add a conductivity that the thermal carriers do not have. Inside the bands the result is unchanged within 4%. At the valence band maximum the conductivity is 4.7 times too large and at $\mu = 0.2$ eV 460 times, and the Seebeck coefficient never exceeds 0.17 mV/K instead of 1.24 mV/K. For a semiconductor with $\mu$ at a band edge or in the gap, construct `PAOFLOW` with `smearing=None` and converge the interpolated mesh instead: the conductivity of silicon on a $48^3$ mesh is within 4% of that on a $64^3$ mesh, whereas on a $24^3$ mesh it is up to 39% lower.

## Cost of the runs

Wall times of the runs behind the curves, on the machine of the [index page](index.md#codes-and-machine).

| Run | Code | Processes | Wall time |
| --- | --- | --- | --- |
| scf, then nscf on the $24\times24\times24$ mesh, shared by both codes | `pw.x` | 16 | 9 s |
| transport tensors on a $72^3$ mesh, from the nscf run | PAOFLOW | 16 | 264 s |
| transport tensors with 60 star functions per k-point, from the nscf run | BoltzTraP2 | 1 | 140 s |
