"""Monte Carlo sampling of measurement records.

A readout is a function basis(k, psi, tangent) returning the outcome vectors of
bin k+1 as E[m, j, a] = <a|e_j>, with sum_j |e_j><e_j| = 1 for every record m.
"""

from types import SimpleNamespace

import numpy as np

from .readout import adaptive_basis


def counting():
    """Photon counting."""
    def basis(k, psi, tangent):
        return np.broadcast_to(np.eye(2, dtype=complex), (len(psi), 2, 2))
    return basis


def zero_diagonal(model, compensator, tilts=None):
    """Adaptive readout with G_{k+1} = compensator(k), or None for greedy.

    If `tilts` is a list, the record-averaged tilt of each step is appended.
    """
    def basis(k, psi, tangent):
        E, tilt = adaptive_basis(psi, tangent, model.K, model.dK, compensator(k))
        if tilts is not None:
            tilts.append(float(tilt.mean()))
        return E
    return basis


def branches(model, E, psi, tangent):
    """Unnormalised states and tangents after each outcome, and probabilities."""
    M = np.einsum('mja,axy->mjxy', E.conj(), model.K)
    dM = np.einsum('mja,axy->mjxy', E.conj(), model.dK)
    child = np.einsum('mjxy,my->mjx', M, psi)
    child_tangent = (np.einsum('mjxy,my->mjx', M, tangent)
                     + np.einsum('mjxy,my->mjx', dM, psi))
    q = np.einsum('mjx,mjx->mj', child.conj(), child).real
    return child, child_tangent, q


def select(child, child_tangent, outcome):
    """Keep the sampled branch and rescale state and tangent together."""
    rows = np.arange(len(outcome))
    psi, tangent = child[rows, outcome], child_tangent[rows, outcome]
    norm = np.linalg.norm(psi, axis=1)[:, None]
    return psi / norm, tangent / norm


def sample(q, rng):
    """One outcome per record from the probabilities q[m, j]."""
    if q.shape[1] == 2:
        return (rng.random(len(q)) > q[:, 0] / q.sum(axis=1)).astype(int)
    cumulative = np.cumsum(q, axis=1)
    u = rng.random(len(q)) * cumulative[:, -1]
    return np.minimum((cumulative < u[:, None]).sum(axis=1), q.shape[1] - 1)


def records(model, n_steps, n_traj, basis, seed):
    """Yield the ensemble at k = 0..n_steps.

    Each item has psi and tangent after k measurements.  For k >= 1 it also has
    the step that led there: E, child, child_tangent, q, and the previous
    psi_before and tangent_before.
    """
    rng = np.random.default_rng(seed)
    psi = np.zeros((n_traj, 2), dtype=complex)
    psi[:, 0] = 1.0                                    # |g>
    tangent = np.zeros_like(psi)
    yield SimpleNamespace(k=0, psi=psi, tangent=tangent)
    for k in range(n_steps):
        E = basis(k, psi, tangent)
        child, child_tangent, q = branches(model, E, psi, tangent)
        before = psi, tangent
        psi, tangent = select(child, child_tangent, sample(q, rng))
        yield SimpleNamespace(k=k + 1, psi=psi, tangent=tangent, E=E, q=q,
                              child=child, child_tangent=child_tangent,
                              psi_before=before[0], tangent_before=before[1])


def observables(psi, tangent):
    """(record score, sensor connection beta^S, conditional sensor QFI)."""
    overlap = np.einsum('md,md->m', psi.conj(), tangent)
    dpsi = tangent - overlap.real[:, None] * psi
    F = 4.0 * (np.einsum('md,md->m', dpsi.conj(), dpsi).real - overlap.imag ** 2)
    return 2.0 * overlap.real, overlap.imag, F
