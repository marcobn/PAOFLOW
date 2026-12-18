#!/usr/bin/env python3


from numpy import abs as absolute
from numpy import arange, array, complex128, cos, diag_indices, einsum, empty
from numpy import exp, full, outer, meshgrid, pi, prod, sqrt, stack, zeros

from numpy.linalg import eigh as batch_eigh
from scipy.linalg import eigh as dense_eigh

from scipy.constants import angstrom, epsilon_0, eV
from scipy.linalg import det, inv, norm


# def bands_bse(parameters):
def bands_bse(parameters, rlatv, blat, efermi, hamiltonian):
    ''' does the actual thing '''
    parameters = {
        'ktol': 1e-3,
        'lc': 1e0,
        'mshift': [float(), float(), float()],
        'nbandsc': 1,
        'nbandsv': 1,
        'nocpf': int(),
        'rk': float(),
        **parameters}
    ks = parameters['kpath_bse']['ks']
    ktol = parameters['ktol']
    lc = parameters['lc']
    meshtype = parameters['mesh_type']
    mshift = parameters['mshift']
    nc = parameters['nbandsc']
    nkpts = parameters['kpath_bse']['nkpts']
    nocpf = parameters['nocpf']
    nv = parameters['nbandsv']
    params_file = parameters['params_file']
    rk = parameters['rk']
    # efermi, rlatv, ffactor, hopmatrices, rvec = read_hamiltonian(params_file)
    blat, dim = recvec(rlatv), int(''.join(c for c in meshtype if c.isdigit()))
    vsize, adj = (array([norm(v) for v in blat])/(2*pi))[:dim], [1]*(3 - dim)
    ngrid = [int(max(1, int(rk*v + 1/2))) for v in vsize] + adj
    kpt = monkhorst_pack(ngrid, mshift, blat)
    i, c, v = arange(len(kpt)), arange(nv, nv + nc), arange(nv)
    ii, cc, vv = meshgrid(i, c, v, indexing='ij')
    stt = stack((ii.ravel(), cc.ravel(), vv.ravel()), axis=-1)
    qpath = kpathbse(blat, ks, nkpts)
    #evals, evecs = electronic_eigensystem(kpt, rvec, hopmatrices, ffactor)
    evals, evecs = batch_eigh(hamiltonian(kpt))
    energyk, vectork = select_bands(evals, evecs, efermi, nocpf, nc, nv)
    exk = empty((len(stt), len(qpath)))
    for i, q in enumerate(qpath[:, 1:]):
        qpt = monkhorst_pack(ngrid, mshift, blat, q)
        #evals, evecs = electronic_eigensystem(qpt, rvec, hopmatrices, ffactor)
        evals, evecs = batch_eigh(hamiltonian(qpt))
        energyq, vectorq = select_bands(evals, evecs, efermi, nocpf, nc, nv)
        exk[:, i] = bse_kq(
            energyk, energyq, kpt, ktol, lc, ngrid,
            q, rlatv, stt, vectork, vectorq)
    return qpath, exk


def save_bands_bse(qpath, exk, outfile):
    ''' saves the actual thing '''
    outfile.parent.mkdir(parents=True, exist_ok=True)
    with outfile.open('w') as file:
        for band in exk:
            for q, energy in zip(qpath[:, 0], band):
                print(f'{q:12.6f} {energy:12.6f}', file=file)
            print(file=file)
    return


def bse_kq(
    energyk, energyq, kpt, ktol, lc, ngrid, q, rlatv, stt, vectork, vectorq):
    ''' Return BSE eigenvalues for one q-vector.
        Array shapes: energy* (nk, nb), vector* (nk, nb, nw),
        kpt (nk, 3), q (3,), rlatv (3, 3), stt (nstates, 3). '''
    ik, cc, vv = stt.T
    cq, vk = vectorq[ik, cc, :], vectork[ik, vv, :]
    vcoulk = v2dt2_matrix(kpt[ik], kpt[ik], ngrid, rlatv, lc, ktol)
    hbse = vcoulk*(cq.conj()@cq.T)*(vk.conj()@vk.T)

    if norm(q) != 0:
        vcoulq = v2dt2_matrix(
            q[None, :], zeros((1, 3)), ngrid, rlatv, lc, ktol)[0, 0]
        c_v_same_state = einsum('ij,ij->i', cq.conj(), vk, optimize=True)
        hbse-= vcoulq*outer(c_v_same_state, c_v_same_state.conj())

    hbse[diag_indices(hbse.shape[0])] += energyq[ik, cc] - energyk[ik, vv]
    antiherm = norm(hbse - hbse.conj().T)/norm(hbse)

    if 1e-10 < antiherm:
        raise RuntimeError(f'BSE matrix not Hermitian enough: {antiherm:.3e}')

    hbse = (1/2)*(hbse + hbse.conj().T)

    return dense_eigh(
        hbse, eigvals_only=True, check_finite=False, overwrite_a=True)


def electronic_eigensystem(kpts, rvec, hopmatrices, ffactor):
    phase = exp(1j*(kpts@rvec.T))/ffactor[None, :]
    htb = einsum('kn,nab->kab', phase, hopmatrices, optimize=True)
    return batch_eigh(htb)


def select_bands(evals, evecs, efermi, nocpf, nc, nv):
    ''' Return selected band energies and eigenvectors. '''

    evals-= efermi
    nkpts, nbands = evals.shape

    if 0 < nocpf: nocps = full(nkpts, nocpf, dtype=int)
    else: nocps = (evals <= 0).sum(axis=1)

    energies = empty((nkpts, nc + nv))
    vectors = empty((nkpts, nc + nv, nbands), dtype=evecs.dtype)

    for i, nocp in enumerate(nocps):
        lo, hi = int(nocp - nv), int(nocp + nc)

        if lo < 0 or nbands < hi:
            raise RuntimeError(
                f'Invalid occupied-state window at k index {i}: '
                f'{nocp=}, {nv=}, {nc=}, {nbands=}')

        energies[i, :] = evals[i, lo:hi]
        vectors[i, :, :] = evecs[i, :, lo:hi].T

    return energies, vectors


def energy_vector(kpts, rvec, hopmatrices, ffactor, efermi, nocpf, nc, nv):
    ''' Return selected band energies and eigenvectors.

        kpts is (nk, 3); rvec is (nr, 3); hopmatrices is
        complex (nr, nw, nw). Returns (nk, nc+nv) energies and
        (nk, nc+nv, nw) vectors. '''
    phase = exp(1j*(kpts@rvec.T))/ffactor[None, :]
    htb = einsum('kn,nab->kab', phase, hopmatrices, optimize=True)
    evals, evecs = batch_eigh(htb)
    evals-= efermi

    if 0 < nocpf: nocps = full(len(kpts), nocpf, dtype=int)
    else: nocps = (evals <= 0).sum(axis=1)

    nbands = evals.shape[1]  
    energies = empty((len(kpts), nc + nv))
    vectors = empty((len(kpts), nc + nv, nbands), dtype=evecs.dtype)

    for i, nocp in enumerate(nocps):
        lo, hi = int(nocp - nv), int(nocp + nc)

        if lo < 0 or nbands < hi:
            raise RuntimeError(
                f'Invalid occupied-state window at k index {i}: '
                f'{nocp=}, {nv=}, {nc=}, {nbands=}')

        energies[i, :] = evals[i, lo:hi]
        vectors[i, :, :] = evecs[i, :, lo:hi].T

    return energies, vectors


def kpathbse(blat, ks, npts):
    ''' Generate Cartesian q-points along paired path segments.

        rlatv is (3, 3); ks contains fractional endpoint vectors.
        Returns an (len(ks)*npts/2, 4) array of distance and q-vector. '''
    nks = len(ks)
    kdis, kdistot = list(), float()
    kpt, ksaux = empty((int(nks*npts/2), 4)), [array(k)@blat for k in ks]

    for i in range(nks//2):
        d = norm(ksaux[2*i + 1] - ksaux[2*i])
        kdis.append(d)
        kdistot += d

    idx, kdisaux, kdis = int(), float(), array(kdis)/kdistot

    for j in range(nks//2):
        start, delta = ksaux[2*j], ksaux[2*j + 1] - ksaux[2*j]

        for i in range(npts):
            kpt[idx, 0]  = kdisaux + kdis[j]*i/(npts - 1)
            kpt[idx, 1:] =   start +   delta*i/(npts - 1)
            idx += 1

        kdisaux += kdis[j]

    return kpt


def monkhorst_pack(ngrid, shift, blat, q=None):
    '''Generate a shifted Cartesian Monkhorst-Pack mesh.

       ngrid and shift are length-3 sequences; 
       q is an optional Cartesian length-3 offset. '''
    mesh = meshgrid(*[arange(n)/n for n in ngrid], indexing='ij')
    frac = stack(mesh, axis=-1).reshape(-1, len(ngrid))
    kpt = (frac + shift)@blat
    return kpt + q if q is not None else kpt


def recvec(rlatv):
    ''' Return (3, 3) reciprocal-lattice matrix. '''
    return 2*pi*inv(rlatv).T


def read_hamiltonian(params_file):
    ''' Read tight-binding data from params_file.

    Returns efermi (float), rlatv (3, 3), ffactor (nr,),
    hopmatrices complex (nr, nw, nw), and rvec (nr, 3). '''
    lines = params_file.read_text().splitlines()
    efermi = float(lines[2].split('!')[0].strip())
    rlatv = array([
        list(map(float, lines[3].split())),
        list(map(float, lines[4].split())),
        list(map(float, lines[5].split()))])
    w90basis, nvec = int(lines[7].strip()), int(lines[8].strip())
    hopmatrices = empty((nvec, w90basis, w90basis), dtype=complex128)
    ffactor, line, rveci = list(), 9, list()

    while len(ffactor) < nvec:
        ffactor.extend(map(int, lines[line].split()))
        line += 1

    for i in range(nvec):
        for j in range(w90basis):
            for k in range(w90basis):
                tokens = lines[line].split()

                if j == 0 and k == 0:
                    rveci.append(list(map(int, tokens[:3])))

                hopmatrices[i, j, k] = complex(
                    float(tokens[5]), float(tokens[6]))
                line+= 1

    return efermi, rlatv, array(ffactor), hopmatrices, rveci@rlatv


def hamiltonian_from_file(params_file):
    '''
    bands_bse() needs to evaluate the electronic Hamiltonian at multiple sets
    of momentum points that aren't known when we read the file.
    
    The nested hamiltonian() function is a closure. It retains access to rvec, 
    hopmatrices, and ffactor even after hamiltonian_from_file() has returned.
    '''
    efermi, rlatv, ffactor, hopmatrices, rvec = read_hamiltonian(params_file)

    def hamiltonian(kpts):
        phase = exp(1j*(kpts@rvec.T))/ffactor[None, :]
        return einsum('kn,nab->kab', phase, hopmatrices, optimize=True)

    return rlatv, recvec(rlatv), efermi, hamiltonian


def v2dt2_matrix(kpt1, kpt2, ngrid, rlatv, lc, tolr):
    ''' Return the pairwise V2DT2 Coulomb matrix.

        kpt1 and kpt2 are Cartesian arrays shaped (n, 3) and (m, 3);
        the returned real array has shape (n, m). '''
    dk = kpt1[:, None, :] - kpt2[None, :, :]
    mod2 = einsum('...i,...i->...', dk, dk, optimize=True)
    out, mask = zeros(mod2.shape), tolr*tolr <= mod2

    if not mask.any(): return out

    qxy, qz = sqrt(dk[..., 0]**2 + dk[..., 1]** 2),  dk[..., 2]
    cic = -eV/(2*epsilon_0*angstrom)
    vbz = 1/(prod(ngrid)*absolute(det(rlatv)))
    out[mask] = (vbz*cic)/mod2[mask]*(
         1 - exp(-(1/2)*lc*qxy[mask])*cos((1/2)*lc*qz[mask]))

    return out

