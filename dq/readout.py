"""The matrix X at one step and the bin basis in which its diagonal vanishes.

Arrays carry a leading index over records.  `psi` is the normalised conditional
sensor state and `tangent` the Omega-derivative of the unnormalised state,
rescaled by the same factor.

For a two-level bin X = w . sigma, and every axis n perpendicular to w gives a
zero-diagonal basis.  We take the one closest to the photon-counting axis z.
Bins are written in the basis (|0>, |1>) with sigma_z = |0><0| - |1><1|, the
opposite sign to the paper; the resulting bases are the same.
"""

import numpy as np

from .model import PAULI

# Below this ||w|| (in units gamma = Omega = 1) X is zero to rounding, as at the
# first bin where the sensor cannot emit, and the bin is simply counted.
NEGLIGIBLE = 1e-12


def leak_generator(psi, tangent, K, dK, G_next=None):
    """X = W - beta R for each record, shape (M, 2, 2).

    G_next is the compensator G_{k+1}; None sets it to zero (greedy readout).
    """
    overlap = np.einsum('md,md->m', psi.conj(), tangent)
    dpsi = tangent - overlap.real[:, None] * psi
    branch = np.einsum('axy,my->max', K, psi)
    branch_tangent = (np.einsum('axy,my->max', K, dpsi)
                      + np.einsum('axy,my->max', dK, psi))
    if G_next is not None:
        branch_tangent = branch_tangent + np.einsum('xy,may->max', G_next, branch)

    R = np.einsum('mad,mbd->mab', branch, branch.conj())
    C = np.einsum('mad,mbd->mab', branch_tangent, branch.conj())
    W = (C - C.conj().transpose(0, 2, 1)) / 2j
    beta = np.einsum('maa->m', W).real
    return W - beta[:, None, None] * R


def bloch(X):
    """w with X = w . sigma, shape (M, 3)."""
    return 0.5 * np.einsum('mab,iba->mi', X, PAULI).real


def zero_diagonal_axis(w):
    """Unit axis perpendicular to w and closest to z, and its tilt from z."""
    length = np.linalg.norm(w, axis=1)[:, None]
    w_hat = np.divide(w, length, out=np.zeros_like(w), where=length > 0)

    n = -w_hat * w_hat[:, 2:3]                # z - (w_hat . z) w_hat
    n[:, 2] += 1.0
    n_length = np.linalg.norm(n, axis=1)
    degenerate = n_length < 1e-8              # w parallel to z: any axis works
    n[degenerate] = (1.0, 0.0, 0.0)
    n_length[degenerate] = 1.0
    n /= n_length[:, None]

    # Project again to recover the digits lost when w is nearly parallel to z.
    n -= np.einsum('mi,mi->m', n, w_hat)[:, None] * w_hat
    n /= np.linalg.norm(n, axis=1)[:, None]
    n[(length < NEGLIGIBLE).ravel()] = (0.0, 0.0, 1.0)

    tilt = np.arctan2(np.hypot(n[:, 0], n[:, 1]), np.abs(n[:, 2]))
    return n, tilt


def basis_from_axis(n):
    """E[m, j, a] = <a|e_j> for the eigenbasis of n . sigma."""
    theta = np.arctan2(np.hypot(n[:, 0], n[:, 1]), n[:, 2])
    phi = np.arctan2(n[:, 1], n[:, 0])
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    e = np.exp(1j * phi)
    E = np.empty((len(n), 2, 2), dtype=complex)
    E[:, 0, 0], E[:, 0, 1] = c, s * e
    E[:, 1, 0], E[:, 1, 1] = -s * e.conj(), c
    return E


def adaptive_basis(psi, tangent, K, dK, G_next=None):
    """Zero-diagonal basis of the next bin and its tilt from photon counting."""
    n, tilt = zero_diagonal_axis(bloch(leak_generator(psi, tangent, K, dK, G_next)))
    return basis_from_axis(n), tilt
