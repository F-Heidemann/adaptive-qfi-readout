"""Algorithm 1: a zero-diagonal basis of a traceless Hermitian matrix in any
dimension.  The two-level bins of the qubit example use the closed form in
readout.py instead."""

import numpy as np


def isotropic_vector(X):
    """Unit v with <v|X|v> = 0, from the extreme eigenvectors of X."""
    values, vectors = np.linalg.eigh(X)
    if values[-1] <= 0.0 or values[0] >= 0.0:      # X is zero up to rounding
        return vectors[:, 0]
    angle = np.arctan(np.sqrt(values[-1] / abs(values[0])))
    return np.cos(angle) * vectors[:, -1] + np.sin(angle) * vectors[:, 0]


def zero_diagonal_basis(X):
    """Unitary U whose columns satisfy <u_j|X|u_j> = 0 for all j."""
    X = np.asarray(X, dtype=complex)
    m = len(X)
    tol = 1e-10 * m * max(np.abs(X).max(), 1.0)
    if abs(np.trace(X)) > tol or np.abs(X - X.conj().T).max() > tol:
        raise ValueError('X must be Hermitian and traceless')
    basis = np.zeros((m, m), dtype=complex)
    frame = np.eye(m, dtype=complex)       # orthonormal basis of what remains
    for step in range(m - 1):
        local = isotropic_vector(frame.conj().T @ X @ frame)
        basis[:, step] = frame @ local
        helper = np.eye(len(local), dtype=complex)
        helper[:, 0] = local
        frame = frame @ np.linalg.qr(helper)[0][:, 1:]
    basis[:, m - 1] = frame[:, 0]
    return basis
