"""Displaced photon counting on a bin (Appendix E).

Displacing the bin mode by alpha and resolving the photon number n gives the
rank-one elements |c_n><c_n| with |c_n> = P_b D(alpha)^dag |n>.  Matching the
no-count vector |c_0> ~ |0> - alpha|1> to the target basis vector |e_0> of
readout.basis_from_axis fixes alpha = -tan(theta/2) exp(i phi), where (theta,
phi) are the polar angles of the axis in the conventions of readout.py.
"""

from math import factorial

import numpy as np

from .readout import bloch, leak_generator, zero_diagonal_axis


def alpha_from_axis(n):
    """Displacement amplitude for the unit axes n."""
    theta = np.arctan2(np.hypot(n[:, 0], n[:, 1]), n[:, 2])
    phi = np.arctan2(n[:, 1], n[:, 0])
    return -np.tan(theta / 2) * np.exp(1j * phi)


def displaced_amplitudes(alpha, n_max):
    """C[m, j, a] = <a|c_j> for j = 0..n_max, completed to an exact POVM.

    The outcomes n > n_max are replaced by the eigendecomposition of the
    residual 1 - sum_{n <= n_max} |c_n><c_n|.
    """
    a = np.asarray(alpha, dtype=complex).reshape(-1, 1)
    conj = a.conj()
    n = np.arange(n_max + 1)[None, :]
    pow_n = conj ** n
    pow_nm1 = np.zeros_like(pow_n)
    pow_nm1[:, 1:] = conj ** (n[:, 1:] - 1)
    root_fact = np.sqrt([float(factorial(j)) for j in range(n_max + 1)])[None, :]
    envelope = np.exp(-0.5 * np.abs(a) ** 2)

    C = np.empty((a.shape[0], n_max + 1, 2), dtype=complex)
    C[:, :, 0] = envelope * pow_n / root_fact
    C[:, :, 1] = envelope * (n * pow_nm1 - a * pow_n) / root_fact

    residue = np.eye(2)[None] - np.einsum('mja,mjb->mab', C, C.conj())
    residue = 0.5 * (residue + residue.conj().transpose(0, 2, 1))
    values, vectors = np.linalg.eigh(residue)
    values = np.clip(values, 0.0, None)
    extra = np.sqrt(values)[:, :, None] * vectors.transpose(0, 2, 1)
    return np.concatenate([C, extra], axis=1)


def displaced_counting(model, compensator, n_max):
    """Readout that realises the adaptive axis by displaced photon counting."""
    def basis(k, psi, tangent):
        X = leak_generator(psi, tangent, model.K, model.dK, compensator(k))
        n, _ = zero_diagonal_axis(bloch(X))
        return displaced_amplitudes(alpha_from_axis(n), n_max)
    return basis
