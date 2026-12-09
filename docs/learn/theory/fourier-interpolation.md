# Fourier interpolation of the PAO Hamiltonian

This page explains how PAOFLOW evaluates the PAO Hamiltonian between the k-points of the DFT grid, and what limits its accuracy there. It starts from the Hamiltonian $\tilde H(\mathbf{k})$ at the DFT k-points, built on [The PAO Hamiltonian from projected Kohn–Sham states](pao-hamiltonian.md), and follows it through two steps:

| Step | Method |
| --- | --- |
| Fourier transform to the real-space Hamiltonian $H(\mathbf{R})$ | {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.pao_hamiltonian` |
| Fourier interpolation on a path or a mesh, with the lattice vectors chosen by the `interpolation` argument | {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.bands`, {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.interpolated_hamiltonian` |

The other theory pages start from the interpolated Hamiltonian $\tilde H(\mathbf{k})$ built here.

## The real-space Hamiltonian

The real-space Hamiltonian is the discrete Fourier transform of $\tilde H(\mathbf{k})$ over the $N_k = N_1 N_2 N_3$ points of the $\Gamma$-centred DFT grid:

$$
H_{\alpha\beta}(\mathbf{R}) = \frac{1}{N_k} \sum_{\mathbf{k}} e^{-i\mathbf{k}\cdot\mathbf{R}}\, \tilde H_{\alpha\beta}(\mathbf{k}) ,
$$

for the $N_k$ lattice vectors $\mathbf{R} = n_1\mathbf{a}_1 + n_2\mathbf{a}_2 + n_3\mathbf{a}_3$ with $-\lfloor N_i/2\rfloor \le n_i \le \lceil N_i/2\rceil - 1$. These lattice vectors form a box centred on the origin. With the Bloch sums above, translation invariance gives $\langle\phi_{\alpha\mathbf{k}}|\hat H|\phi_{\beta\mathbf{k}}\rangle = \sum_\mathbf{R} e^{i\mathbf{k}\cdot\mathbf{R}}\langle\phi_{\alpha,\mathbf{0}}|\hat H|\phi_{\beta,\mathbf{R}}\rangle$. $H_{\alpha\beta}(\mathbf{R})$ is therefore the hopping from orbital $\beta$ in the cell at $\mathbf{R}$ to orbital $\alpha$ in the home cell, and $H(\mathbf{R})$ is an *ab initio* tight-binding model. Hermiticity of $\tilde H(\mathbf{k})$ gives $H(-\mathbf{R}) = H(\mathbf{R})^\dagger$.

### Aliasing

The construction above defines $\tilde H(\mathbf{k})$ at every $\mathbf{k}$, but the grid samples it at $N_k$ points only. The transform therefore returns a folded version of its true Fourier coefficients. To see how, write $\tilde H(\mathbf{k}) = \sum_{\mathbf{R}'} e^{i\mathbf{k}\cdot\mathbf{R}'} H^\infty(\mathbf{R}')$, with the sum over the whole lattice. Inserting this into the transform and using $N_k^{-1}\sum_\mathbf{k} e^{i\mathbf{k}\cdot(\mathbf{R}'-\mathbf{R})} = \sum_\mathbf{T} \delta_{\mathbf{R}',\mathbf{R}+\mathbf{T}}$, where $\mathbf{T} = m_1N_1\mathbf{a}_1 + m_2N_2\mathbf{a}_2 + m_3N_3\mathbf{a}_3$ runs over the lattice of the supercell, gives

$$
H(\mathbf{R}) = \sum_{\mathbf{T}} H^\infty(\mathbf{R} + \mathbf{T}) .
$$

Each element is the true hopping plus the hoppings to all periodic images of the Born–von Kármán supercell. $H(\mathbf{R})$ is a faithful tight-binding model when $H^\infty$ is negligible outside the box, that is, when the hoppings have decayed within half the supercell in each direction.

### Decay of the hoppings

How fast $H^\infty(\mathbf{R})$ decays is set by how smooth $\tilde H(\mathbf{k})$ is as a function of $\mathbf{k}$. Suppose $\tilde H(\mathbf{k})$ and its derivatives up to order $m-1$ are continuous and periodic. Integrating the Fourier integral by parts $m$ times then moves $m$ factors of $1/|\mathbf{R}|$ in front, and the hoppings decay at least as $|\mathbf{R}|^{-m}$. If $\tilde H(\mathbf{k})$ is analytic, they decay exponentially.

The physical reason for a fast decay is locality. The Kohn–Sham Hamiltonian is a local operator, and its matrix elements between orbitals centred on distant atoms fall off with their overlap. The PAO construction keeps this locality as long as the kept subspace varies smoothly with $\mathbf{k}$. It breaks it wherever the kept set changes:

- where a kept band crosses $\eta$ and is dropped;
- where the projectability of a kept state crosses half of `pthr`;
- where band $N_b$ is entangled with band $N_b + 1$, so that the lowest $N_b$ bands change character abruptly.

At such points $\tilde H(\mathbf{k})$ has a kink or a jump. The hoppings then acquire a power-law tail, and the tail folds back into the box as aliasing. The bands most affected are those near the change, which the automatic shift places at the top of the window.

## Fourier interpolation

The inverse transform evaluated at an arbitrary $\mathbf{k}$,

$$
\tilde H(\mathbf{k}) = \sum_{\mathbf{R}} e^{i\mathbf{k}\cdot\mathbf{R}}\, H(\mathbf{R}) ,
$$

with the sum over the box of lattice vectors, gives the PAO Hamiltonian between the grid points. Its eigenvalues $\varepsilon_{n\mathbf{k}}$ are the interpolated bands, and each k-point costs one $n_\mathrm{awf}\times n_\mathrm{awf}$ diagonalisation. Of its $n_\mathrm{awf}$ bands, those below $\eta$ follow the DFT bands.

### Exactness on the DFT grid

At a point $\mathbf{k}'$ of the DFT grid, inserting the forward transform gives $\sum_\mathbf{R} e^{i\mathbf{k}'\cdot\mathbf{R}} N_k^{-1}\sum_\mathbf{k} e^{-i\mathbf{k}\cdot\mathbf{R}}\tilde H(\mathbf{k}) = \tilde H(\mathbf{k}')$, because $N_k^{-1}\sum_\mathbf{R} e^{i(\mathbf{k}'-\mathbf{k})\cdot\mathbf{R}} = \delta_{\mathbf{k}\mathbf{k}'}$ on the grid. The interpolation thus returns the Hamiltonian it was built from, to rounding error, whatever the grid size and however slowly the hoppings decay.

Agreement between the PAO bands and the DFT eigenvalues at the grid points therefore tests the construction of the Hamiltonian (see [Accuracy at the DFT k-points](pao-hamiltonian.md#accuracy-at-the-dft-k-points)), not the interpolation. The interpolation error lives between the grid points, and it is the [aliasing](#aliasing) of the real-space Hamiltonian: the hoppings beyond the box are missing, and those folded into it carry the wrong phase. To measure it, compare with a DFT band calculation at k-points off the grid, or repeat the calculation on a denser DFT grid.

### Paths and meshes

PAOFLOW evaluates the sum in two ways:

| | {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.bands` | {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.interpolated_hamiltonian` |
| --- | --- | --- |
| k-points | the points of a path | a mesh of $M_1\times M_2\times M_3$ points, $N_\mathrm{mesh} = M_1M_2M_3$, with $M_i = 2N_i$ unless you set `nfft1`, `nfft2` and `nfft3` |
| Evaluation | the sum, directly at each point | $H(\mathbf{R})$ placed in a box of $M_1\times M_2\times M_3$ lattice vectors, filled with zeros outside the original one, then a fast Fourier transform |
| A coefficient on a face of the box, for even $N_i$ | kept at $n_i = -N_i/2$ | split equally between $n_i = -N_i/2$ and $n_i = +N_i/2$ |

The zeros of the mesh route add no information: the mesh samples the same interpolation more densely.

The two routes differ only in the last row. A lattice vector on the face $n_i = -N_i/2$ of the box and its image at $n_i = +N_i/2$ differ by the supercell vector $N_i\mathbf{a}_i$. On the DFT grid their phases are equal, so the grid cannot tell which of the two the coefficient belongs to. Splitting it equally keeps $\tilde H(\mathbf{k})$ Hermitian between grid points. Both routes agree on the DFT grid. Between grid points they differ by an amount set by the hoppings on the faces of the box, the same quantity that measures the aliasing. A visible difference between the band structure and the mesh eigenvalues therefore means that the DFT grid is too coarse for the range of the hoppings. Both routes use the box of lattice vectors by default; the next section replaces it with the shortest images.

### The shortest image of each lattice vector

The DFT grid fixes each coefficient $H(\mathbf{R})$ only up to a lattice vector $\mathbf{T}$ of the supercell, because $e^{i\mathbf{k}\cdot\mathbf{T}} = 1$ at every point of the grid. The box is one choice of the vector that carries the coefficient, and any other choice reproduces the DFT grid as exactly. Between the grid points the choice matters, because it sets the phase $e^{i\mathbf{k}\cdot\mathbf{R}}$ that the coefficient carries there.

The [aliasing](#aliasing) sum $H(\mathbf{R}) = \sum_\mathbf{T} H^\infty(\mathbf{R}+\mathbf{T})$ says which vector is best. Because the hoppings decay with distance, its largest term is usually the one across the shortest of the vectors $\mathbf{R}+\mathbf{T}$. Placing the coefficient at that shortest image gives it the phase of its dominant term. The box does not do this for a non-orthogonal lattice, because it is a parallelepiped in the coordinates $n_i$ and not a sphere. For an fcc lattice about a quarter of its vectors are longer than their shortest image, some by a factor close to two. A coefficient placed at such a vector oscillates between the grid points with the phase of a distant cell.

The shortest images of all coefficients fill the Wigner–Seitz cell of the supercell lattice. A coefficient whose vector lies on a face of that cell has several images of equal length, and it is shared equally among them:

$$
\tilde H(\mathbf{k}) = \sum_{\mathbf{R}} \frac{1}{d_\mathbf{R}} \sum_{\mathbf{T} \in \mathcal{W}(\mathbf{R})} e^{i\mathbf{k}\cdot(\mathbf{R}+\mathbf{T})}\, H(\mathbf{R}) ,
$$

where $\mathcal{W}(\mathbf{R})$ is the set of supercell vectors $\mathbf{T}$ that minimise $|\mathbf{R}+\mathbf{T}|$, and $d_\mathbf{R}$ is the number of them. The weights $1/d_\mathbf{R}$ of each coefficient sum to one, so the interpolation stays exact on the DFT grid. Since $\mathcal{W}(-\mathbf{R}) = -\mathcal{W}(\mathbf{R})$, it is also Hermitian. The equal split of the faces of the box, in the table above, follows the same logic inside the parallelepiped: images that the choice cannot rank share the coefficient. Wannier interpolation uses this choice for the same reason [1].

The choice changes the error between the grid points, not the information that $H(\mathbf{R})$ holds. When the hoppings have decayed well inside the box, the two choices give the same bands. When they have not, the shortest images bring the interpolation closer to the true $\tilde H(\mathbf{k})$, but the hoppings beyond the supercell remain missing, and only a denser DFT grid restores them.

The argument `interpolation='wigner_seitz'` of {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.bands` and {py:meth}`~PAOFLOW.PAOFLOW.PAOFLOW.interpolated_hamiltonian` evaluates this sum. On a mesh, the band velocities are derivatives of the same interpolation only if every image fits in the box of $M_1\times M_2\times M_3$ lattice vectors of the mesh. For fcc and bcc lattices that needs $M_i$ above about $1.5\,N_i$, which the default $M_i = 2N_i$ satisfies.

### The shortest image of each bond

With more than one atom in the cell, the size of a hopping is set by the length of the bond it describes, $|\mathbf{R} + \boldsymbol{\tau}_\beta - \boldsymbol{\tau}_\alpha|$, where $\boldsymbol{\tau}_\alpha$ is the position of the atom that carries orbital $\alpha$, and not by the length of the cell vector $\mathbf{R}$. Choosing the images by $|\mathbf{R}+\mathbf{T}|$ treats every atom as if it sat at the origin of the cell. The choice then keeps only the symmetry operations that leave every atom in place. It breaks those that move one atom onto another: in the diamond structure, the fourfold rotations and the mirrors, which exchange the two atoms and come with a fractional translation. Such an operation maps a bond onto a bond of the same length, but a cell vector onto one of a different length.

Choosing the images orbital pair by orbital pair, by the length of the bond, removes this dependence on the origin. The set $\mathcal{W}_{\alpha\beta}(\mathbf{R})$ then holds the supercell vectors $\mathbf{T}$ that minimise $|\mathbf{R} + \mathbf{T} + \boldsymbol{\tau}_\beta - \boldsymbol{\tau}_\alpha|$, and replaces $\mathcal{W}(\mathbf{R})$ in the sum above, with its own count $d_{\alpha\beta,\mathbf{R}}$. Every operation of the space group maps bonds onto bonds of equal length, so the interpolated bands keep the full symmetry of the crystal, provided the DFT grid has it too. This is the criterion of the `use_ws_distance` option of Wannier90 [2]. In a cell with one atom it reduces to the previous section.

The argument `interpolation='wigner_seitz_pairs'` of the same two methods evaluates it. It needs the atom of each orbital, which PAOFLOW does not have after the cell is doubled or spin–orbit coupling is added ad hoc.

## Used in

- [Band structure and density of states of silicon](../tutorials/tutorial01.ipynb): $H(\mathbf{R})$ of bulk Si, its bands, and their interpolation onto a $24\times24\times24$ mesh.
- [How to choose the projections onto the PAO basis](../howtos/projections.md): the exactness of the interpolation on the DFT grid.
- [How to choose the truncation of the sparse Hamiltonian](../howtos/sparse-truncation.md): how fast the hoppings decay.
- [How to choose the lattice vectors of the Fourier interpolation](../howtos/fourier-interpolation.md): the box against the shortest images of lattice vectors and of bonds, on the bands and the transport of Si.

## References

1. N. Marzari, A. A. Mostofi, J. R. Yates, I. Souza and D. Vanderbilt, Maximally localized Wannier functions: Theory and applications, *Rev. Mod. Phys.* 84, 1419 (2012).
2. G. Pizzi et al., Wannier90 as a community code: new features and applications, *J. Phys.: Condens. Matter* 32, 165902 (2020).
