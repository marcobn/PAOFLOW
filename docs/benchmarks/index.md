# Benchmarks

On these pages you see PAOFLOW results next to those of other codes that start from the same DFT calculation, so that you can judge the agreement without running the other codes yourself. Each page states where the codes agree, where they differ, by how much, and what controls the difference.

```{toctree}
:hidden:
:maxdepth: 1

bands
boltzmann-transport
landauer-transmission
```

| Property | System | Compared with | Agreement |
| --- | --- | --- | --- |
| [Band structure](bands.md) | Si | Quantum ESPRESSO at every k-point of the path, BoltzTraP2 | From a $24^3$ DFT mesh, the PAOFLOW valence bands deviate from Quantum ESPRESSO by 0.8 meV (root mean square) and those of BoltzTraP2 by 7.8 meV |
| [Boltzmann transport](boltzmann-transport.md), constant relaxation time | Si at 300 K | BoltzTraP2 | $\sigma/\tau$ within 5% and $S$ within 4 $\mu$V/K for a chemical potential inside the bands; 5 to 12% in $\sigma/\tau$ at the band edges. Near mid-gap BoltzTraP2 is lower, down to a quarter in $\kappa/\tau$, because it cuts the Fermi window at $18.4\,k_BT$ |
| [Landauer transmission](landauer-transmission.md) | Al wire, Al–H–Al junction | Quantum ESPRESSO (`pwcond.x`) | The channel numbers of the wire agree, and $T(E_F)$ of the junction within 3%. With short lead blocks PAOFLOW has windows of suppressed transmission that Quantum ESPRESSO does not have; with blocks of 8 to 10 atoms away from the hydrogen the curves agree within 0.02 |

## Codes and machine

| Code | Version |
| --- | --- |
| PAOFLOW | 4.0.0 |
| Quantum ESPRESSO `pw.x` | 7.4.1 |
| Quantum ESPRESSO `pwcond.x`, with its own `pw.x` runs | 6.5 |
| BoltzTraP2 | 26.3.1 |

Each page ends with the wall time of the runs behind its results. All runs were made on one node with an Intel Xeon Gold 6240R (24 cores, 2.4 GHz), one thread per process.
