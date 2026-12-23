"""Exact checks on small systems, by enumerating every record (no sampling)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dq import DrivenQubit, counting, observables, zero_diagonal  # noqa: E402
from dq.displaced import displaced_counting  # noqa: E402
from dq.trajectories import branches  # noqa: E402
from dq.zerodiag import zero_diagonal_basis  # noqa: E402

MODEL, N = DrivenQubit(0.6, dt=0.5), 7


def enumerate_records(basis):
    """Probability, score, connection, conditional QFI and state per record."""
    p = np.ones(1)
    psi = np.array([[1, 0]], dtype=complex)
    tangent = np.zeros_like(psi)
    for k in range(N):
        child, child_tangent, q = branches(MODEL, basis(k, psi, tangent), psi, tangent)
        p = (p[:, None] * q).ravel()
        keep = p > 1e-300
        norm = np.sqrt(q.ravel()[keep])[:, None]
        psi = child.reshape(-1, 2)[keep] / norm
        tangent = child_tangent.reshape(-1, 2)[keep] / norm
        p = p[keep]
    return p, *observables(psi, tangent), psi


def variance(p, x):
    return p @ x ** 2 - (p @ x) ** 2


def global_qfi_from_state_vector():
    """F^glob from the explicit 2^(N+1)-dimensional state."""
    state = np.array([[1, 0]], dtype=complex)
    derivative = np.zeros_like(state)
    for _ in range(N):
        derivative = (np.einsum('axy,ry->rax', MODEL.K, derivative)
                      + np.einsum('axy,ry->rax', MODEL.dK, state)).reshape(-1, 2)
        state = np.einsum('axy,ry->rax', MODEL.K, state).reshape(-1, 2)
    return 4 * (np.vdot(derivative, derivative).real
                - abs(np.vdot(state, derivative)) ** 2)


G = MODEL.compensators(N)
G_INF, C = MODEL.stationary_compensator()
READOUTS = {'counting': counting(),
            'greedy': zero_diagonal(MODEL, lambda k: None),
            'adaptive': zero_diagonal(MODEL, lambda k: G[k + 1]),
            'stationary': zero_diagonal(MODEL, lambda k: G_INF),
            'displaced': displaced_counting(MODEL, lambda k: G[k + 1], 2)}


def test_global_qfi():
    assert MODEL.global_qfi(N * MODEL.dt) == pytest.approx(
        global_qfi_from_state_vector(), abs=1e-12)


@pytest.mark.parametrize('name', READOUTS)
def test_decomposition(name):
    """F^glob = F_cl + E[F(chi)] + 4 Var(beta^S)."""
    p, score, beta, F, _ = enumerate_records(READOUTS[name])
    assert p.sum() == pytest.approx(1, abs=1e-12)
    total = p @ score ** 2 + p @ F + 4 * variance(p, beta)
    assert total == pytest.approx(global_qfi_from_state_vector(), abs=1e-11)


def test_adaptive_is_lossless():
    p, _, beta, _, _ = enumerate_records(READOUTS['adaptive'])
    assert 4 * variance(p, beta) < 1e-12
    p, _, beta, _, _ = enumerate_records(READOUTS['counting'])
    assert 4 * variance(p, beta) > 1e-2


def test_stationary_readout():
    """beta^S + Im<chi|G_inf|chi> is the same for all records; loss <= osc^2."""
    p, _, beta, _, psi = enumerate_records(READOUTS['stationary'])
    conserved = beta + np.einsum('mx,xy,my->m', psi.conj(), G_INF, psi).imag
    assert np.ptp(conserved) < 1e-11
    assert 4 * variance(p, beta) <= np.ptp(np.linalg.eigvalsh(-1j * G_INF)) ** 2


def test_compensator_decomposition():
    """G_k = (N-k) c 1 + G_inf - (E^dag)^(N-k)(G_inf)."""
    Y = G_INF
    for k in range(N, -1, -1):
        assert np.allclose(G[k], (N - k) * C * np.eye(2) + G_INF - Y, atol=1e-12)
        Y = sum(K.conj().T @ Y @ K for K in MODEL.K)


@pytest.mark.parametrize('m', [2, 3, 5, 8])
def test_zero_diagonal_basis(m):
    rng = np.random.default_rng(m)
    A = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
    X = A + A.conj().T
    X -= np.trace(X) / m * np.eye(m)
    U = zero_diagonal_basis(X)
    assert np.allclose(U.conj().T @ U, np.eye(m), atol=1e-12)
    assert np.abs(np.diag(U.conj().T @ X @ U)).max() < 1e-12
