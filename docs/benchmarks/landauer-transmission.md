# Landauer transmission of an Al wire and an Al–H–Al junction: PAOFLOW and Quantum ESPRESSO

This page compares the transmission $T(E)$ of a monatomic aluminium wire, perfect and with a hydrogen atom attached, from PAOFLOW and from the `pwcond.x` program of Quantum ESPRESSO. The two codes give the same number of channels for the perfect wire and transmissions at the Fermi energy of the junction that differ by 3%. The PAOFLOW curves also have energy windows in which the transmission is suppressed. These windows move when the length of the lead blocks changes, and Quantum ESPRESSO does not have them. A test in longer cells shows what removes them: lead blocks of eight to ten Al atoms, with at least four atoms of the perfect wire between the block and the atoms that the hydrogen displaces. The junction then agrees with Quantum ESPRESSO as closely as Quantum ESPRESSO agrees with itself when its cell changes.

## What is compared

Both codes start from the same self-consistent potentials and solve the same scattering problem, the transmission of Kohn–Sham electrons at zero bias, in two different ways:

| | PAOFLOW | Quantum ESPRESSO |
| --- | --- | --- |
| Method | Green's functions of the PAO Hamiltonian, with the leads as self-energies of semi-infinite chains of blocks | scattering states of the plane-wave Hamiltonian, matched to the Bloch states of the lead |
| Lead | the block of atoms at each end of the cell, repeated | a separate calculation of the wire, here the five-atom cell |
| Energy grid | 901 energies from $-7$ to 2 eV, broadening 0.5 meV | the same 901 energies |

The two systems are the cases [`al_bulk_landauer`](https://github.com/marcobn/PAOFLOW/tree/develop/examples/cases/al_bulk_landauer), a wire of five Al atoms per cell with 4.5 bohr between them, and [`alh_junction_landauer`](https://github.com/marcobn/PAOFLOW/tree/develop/examples/cases/alh_junction_landauer), eleven atoms with a hydrogen atom bonded to the middle of the wire. PAOFLOW runs the drivers of the two cases unchanged. The transmissions are per spin: those of Quantum ESPRESSO, which are summed over the two spins, are divided by two.

Three details of the Quantum ESPRESSO runs matter for the comparison:

- `pwcond.x` is that of Quantum ESPRESSO 6.5, because versions 7.4.1 and 7.6 stop with an error on the Al–H junction of their own examples. Its self-consistent runs are repeated with `pw.x` 6.5, whose total energies agree with those of version 7.4.1 to $10^{-8}$ Ry.
- `pwcond.x` measures energies from the Fermi energy of the self-consistent run, and PAOFLOW from that of the non-self-consistent run on a denser k-mesh along the wire. The `pwcond.x` curves are shifted to the PAOFLOW zero, by 33 meV for the wire and 0.3 meV for the junction.
- The two-dimensional basis of `pwcond.x` is set by `ewind = 1` Ry and `epsproj = 1e-3`. This basis is not converged to better than the agreement reported below: at 46 energies the runs were repeated with a larger one (`ewind = 4` Ry, `epsproj = 1e-5`), which away from the band edges changes the transmission of the junction by at most 0.025.

## The cell, the conductor and the lead blocks

![The cell of the DFT calculation with its periodic images, the device built from it with 3-atom lead blocks, and the device built from a cell of 30 Al atoms with 8-atom lead blocks](../_static/images/benchmarks/al-landauer-device.png)

The DFT calculation is periodic: its cell holds the hydrogen and a piece of wire on each side, and the hydrogen repeats along the wire (top row). The device of the transmission is not periodic. It has one hydrogen between two wires that go on forever, and PAOFLOW builds it from the Hamiltonian of the cell in two steps (middle row):

- The **conductor** is the whole cell, with every atom of it.
- Each **lead** is a chain of identical **lead blocks**. The block is the Hamiltonian of the first $n$ atoms of the cell (`LEAD_LAYERS` in the driver, `left_lead_layers` and `right_lead_layers` of `define_partition`). The coupling between one block and the next is that between the last $n$ atoms of the cell and the first $n$ atoms of its periodic image.

In this page "an $n$-atom block" is this choice of $n$, and "a cell of $N$ Al atoms" is the length of the DFT cell. The two are independent, except that the block must fit into the wire on one side of the hydrogen. A longer cell (bottom row) therefore allows longer blocks, and blocks that lie further from the hydrogen.

The device is the infinite wire with one hydrogen only if the block is a true repeat unit of the perfect wire. Two things can spoil this. Hoppings that reach beyond the neighbouring block are left out of the lead, so the block must be longer than the range of the hoppings. And the atoms of the block must be those of the perfect wire, so they must lie far enough from the hydrogen not to feel it.

## Transmission

![Transmission per spin against energy for the perfect Al wire and for the Al-H-Al junction, from Quantum ESPRESSO and from PAOFLOW with two lengths of the lead blocks](../_static/images/benchmarks/al-landauer.png)

### Perfect wire

The transmission of a perfect wire is the number of bands that cross the energy. Both codes give the same steps: one channel from $-6.5$ to $-1.35$ eV, a gap, two channels from $-0.36$ eV and three from 0.94 eV. The energies of the four steps differ by 3 to 33 meV between the codes, on grids of 10 meV spacing. On the plateaus, PAOFLOW is 0.2 to 0.5% below the integer.

With the five-atom cell as the block, PAOFLOW also has five dips in which the transmission falls below half the number of channels: at $-6.27$, $-5.50$, $-4.27$, $-0.14$ and 0.60 eV, each one or two grid points wide. With the cell doubled along the wire (`doubling_Hamiltonian`, a block of ten atoms) none of them remains. The largest dips left are to 0.91 of one channel at $-4.27$ eV and to 1.84 of two channels at 0.17 eV.

### Junction

At the Fermi energy the junction transmits 1.30 per spin in PAOFLOW and 1.34 in Quantum ESPRESSO (1.36 with the larger basis). Over the energies where a channel is open and that lie more than 50 meV from a band edge, the median difference between the two curves is 0.018.

The mean difference is larger, 0.072, because of windows in which PAOFLOW gives a transmission below half that of Quantum ESPRESSO: from $-6.44$ to $-6.13$ eV, from $-5.99$ to $-5.77$ eV, near $-3.71$ eV and from 0.24 to 0.35 eV. The second and the last have a peak beside them, 0.86 instead of 0.49 at $-6.0$ eV and 1.59 instead of 1.29 at 0.2 eV. The case takes the first and the last three atoms of the cell as the lead blocks. With four atoms the windows move, to $-6.07$, $-4.93$, $-3.09$, $-0.02$ and 1.15 eV. The fourth lies on the Fermi energy, where the transmission is then 0.001 instead of 1.34. The windows therefore belong to the leads and not to the junction.

## Lead blocks in longer cells

A block that is not a true repeat unit gives the lead a period of $n$ atoms instead of one. A wire with this longer period has gaps at the wavevectors $k = m\pi/(na)$, with $a$ the Al spacing and $m$ an integer, and inside such a gap the lead carries no current, whatever the junction does. For a band that starts at $E_0$ and is nearly parabolic the gaps lie at $E_0 + c\,(m/n)^2$. With $E_0 = -6.50$ eV and $c = 6.2$ eV, fitted to the dips of the five-atom wire, this gives $-5.81$ and $-3.74$ eV for 3-atom blocks and $-6.11$, $-4.95$ and $-3.01$ eV for 4-atom blocks, which are the windows of the junction above in the lowest band.

To find out what removes the windows, the junction was computed again in longer cells: 16, 22 and 30 Al atoms, with 7, 10 and 14 atoms of the perfect wire on each side of the hydrogen, against 4 in the case. The atoms at the hydrogen keep the positions of the case. A perfect wire in the cells of 22 and 30 atoms, computed in the same way as the junction, separates the effect of the block length from that of the hydrogen. Quantum ESPRESSO was run for the junctions of 16 and 22 Al atoms.

![Four panels of transmission per spin against energy, each beside a drawing of the devices it compares: the perfect wire with 5- and 10-atom blocks, the junction in a cell of 22 Al atoms with blocks next to and away from the hydrogen, the junction in the cells of 10 and 30 Al atoms, and the median over three block lengths](../_static/images/benchmarks/al-landauer-lead-blocks.png)

Beside each panel are the devices it compares, lettered A to I and drawn as in the section on the cell and the lead blocks, with one block of each lead; the text above each drawing gives the length of its cell and of its blocks. The legend names each PAOFLOW curve by its device, and the curve has the colour of the lead blocks of that device. The Quantum ESPRESSO curve of the three junction panels is that of the cell of 22 Al atoms.

The table gives the difference $|T_\mathrm{PAOFLOW} - T_\mathrm{QE}|$ over the energies where a channel is open and that lie more than 50 meV from a band edge (726 energies). The reference of every junction is Quantum ESPRESSO in the cell of 22 Al atoms. The distance of a block from the displaced Al is the number of atoms of the perfect wire between them.

| Cell | Lead block | Median | Mean | Largest | Energies with $T$ below half the reference |
| --- | --- | --- | --- | --- | --- |
| 10 Al (the case) | 3 atoms, 1 atom from the displaced Al | 0.024 | 0.076 | 1.32 | 65 |
| 22 Al | 6 atoms, 4 atoms from the displaced Al | 0.014 | 0.026 | 0.51 | 3 |
| 22 Al | 10 atoms, next to the displaced Al | 0.022 | 0.091 | 1.38 | 62 |
| 30 Al | 8 atoms, 6 atoms from the displaced Al | 0.016 | 0.022 | 0.35 | 0 |
| 30 Al | median of 6, 8 and 9 atoms | 0.016 | 0.023 | 0.13 | 0 |
| Quantum ESPRESSO, 10 Al | | 0.011 | 0.017 | 0.10 | 0 |
| Quantum ESPRESSO, 16 Al | | 0.012 | 0.017 | 0.12 | 0 |

**The block length alone.** In the perfect wire of 22 atoms, 3-atom blocks give windows from $-6.03$ to $-5.75$ eV, at $-3.72$ eV and from 0.25 to 0.35 eV. These are the windows of the junction of the case, with the same widths, so they come from the hoppings left out of the lead and not from the hydrogen. They shrink as the block grows: the largest dip below the number of channels is 2.0 for 3 atoms, 1.9 for 5, 0.56 for 8, 0.41 for 9 and 0.09 for 10 atoms (45 bohr).

**The distance from the hydrogen.** In each cell the agreement is best for a block of intermediate length and returns to that of the case when the block reaches the displaced Al atoms (second and third rows of the table). A longer block is therefore an improvement only while it stays away from the hydrogen. The cell of the case has no good choice: its longest block has four atoms and touches the displaced Al.

**What remains.** In the cell of 30 Al atoms the windows are gone, but dips of one grid point (10 meV) remain at the energies of the formula above, for 8-atom blocks at 0.48 eV ($m = 3$ of the second band). They are at other energies for another block length, so the median of the runs with 6-, 8- and 9-atom blocks has none of them (last panel of the figure). Its largest difference from Quantum ESPRESSO, 0.13, is near the bottom of the lowest band, where the Quantum ESPRESSO curves of two cells differ by 0.10 to 0.12. At the Fermi energy the median gives 1.35, and Quantum ESPRESSO 1.34, 1.27 and 1.32 in the cells of 10, 16 and 22 Al atoms.

**The broadening.** The broadening of the Green's functions (`delta`, 0.5 meV here) hides dips that are narrower than it. With 0.05 meV the run with 8-atom blocks has a dip at the Fermi energy, 0.72 instead of 1.34, at the energy of $m = 2$. The broadening also lowers the plateaus of a perfect wire in proportion to the length of the conductor: in the cell of 30 atoms they are 0.988, 1.955 and 2.963 with 0.5 meV and 0.999, 1.995 and 2.996 with 0.05 meV.

## What this means for your calculation

Before you trust a transmission curve of a junction, check its lead blocks. The test above supports four rules:

1. **Make the lead blocks long.** For this wire the windows are gone with blocks of 8 to 10 atoms (36 to 45 bohr); with 3 or 4 atoms (13.5 and 18 bohr) they are 0.1 to 0.3 eV wide. To find the length for your lead, compute a perfect lead in a cell as long as that of your junction with several block lengths, and compare the transmission with the number of bands at each energy. Any dip below the integer is a window in which the lead, and with it the junction, is not described.
2. **Keep the blocks away from the defect.** Here at least four atoms of the perfect wire lie between the block and the last displaced atom. With the first rule this asks for about 14 atoms of the perfect wire on each side of the hydrogen, and the case has 4. The cell of the case is therefore too short for a converged curve: it is kept as a small example, and its windows are those of its blocks.
3. **Compute two or three block lengths.** A feature that moves when the block length changes belongs to the leads. The median of the curves removes the dips that remain.
4. **Do not rely on one energy of one run.** A dip narrower than the broadening can lie at the energy you read, for instance the Fermi energy, without being visible in the curve.

With these rules the two codes agree on the transmission of the junction within about 0.02 (median 0.016), which is also the amount by which Quantum ESPRESSO changes with its basis and with the length of its cell.

Two things were not tested. The larger basis of `pwcond.x` was not run for the longer cells. And the leads were always cut from the cell of the junction: a lead taken from a separate calculation of the perfect wire, as in `pwcond.x`, would not need the long cell.

## Cost of the runs

Wall times of the runs for the cells of the two cases, on the machine of the [index page](index.md#codes-and-machine). Quantum ESPRESSO 6.5 ran as a serial program.

| Run | Code | Processes | Al wire | Al–H–Al junction |
| --- | --- | --- | --- | --- |
| scf, then nscf | `pw.x` 7.4.1 | 16 | 6.4 s | 12 s |
| transmission at 901 energies | PAOFLOW | 16 | 4.6 s | 5.4 s |
| scf | `pw.x` 6.5 | 1 | 4.9 s | 10 s |
| transmission at 901 energies | `pwcond.x` 6.5 | 1 | 509 s | 887 s |
