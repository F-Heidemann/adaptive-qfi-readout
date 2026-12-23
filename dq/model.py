"""Collision model of a driven qubit decaying into two-level bins.

    H = Delta |e><e| + (Omega/2) sigma_x,
    K_0 = exp(-i H dt) diag(1, sqrt(1 - gamma dt)),   K_1 = sqrt(gamma dt) sigma_-

The sensor basis is (|g>, |e>) and the estimated parameter is Omega.  The Kraus
pair is exactly trace preserving for 0 <= gamma dt <= 1.
"""

import numpy as np
from scipy.linalg import expm

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
PAULI = np.stack([SX, SY, SZ])
SIGMA_MINUS = np.array([[0, 1], [0, 0]], dtype=complex)   # |g><e|
EXCITED = np.array([[0, 0], [0, 1]], dtype=complex)       # |e><e|


def expm_with_derivative(A, dA):
    """exp(A) and its directional derivative along dA, without finite
    differences, from expm([[A, dA], [0, A]])."""
    n = len(A)
    block = np.zeros((2 * n, 2 * n), dtype=complex)
    block[:n, :n] = block[n:, n:] = A
    block[:n, n:] = dA
    E = expm(block)
    return E[:n, :n], E[:n, n:]


class DrivenQubit:
    """Kraus operators K, their Omega-derivatives dK, and what follows from them."""

    def __init__(self, delta, omega=1.0, gamma=1.0, dt=0.01):
        if dt <= 0 or gamma < 0 or gamma * dt > 1:
            raise ValueError('require dt > 0, gamma >= 0 and gamma*dt <= 1')
        self.delta, self.omega, self.gamma, self.dt = delta, omega, gamma, dt
        H = delta * EXCITED + 0.5 * omega * SX
        U, dU = expm_with_derivative(-1j * H * dt, -1j * (0.5 * SX) * dt)
        damping = np.diag([1.0, np.sqrt(1.0 - gamma * dt)]).astype(complex)
        self.K = np.stack([U @ damping, np.sqrt(gamma * dt) * SIGMA_MINUS])
        self.dK = np.stack([dU @ damping, np.zeros((2, 2), dtype=complex)])

    def steps(self, duration):
        """Number of collisions in `duration`."""
        return int(round(duration / self.dt))

    def _source(self):
        """Q = sum_a K_a^dag dK_a."""
        Kd = self.K.conj().transpose(0, 2, 1)
        return sum(Kd[a] @ self.dK[a] for a in (0, 1))

    def compensators(self, n_steps):
        """Finite-horizon compensators G[0..N], from the backward recursion
        G_k = sum_a K_a^dag G_{k+1} K_a + Q with G_N = 0."""
        Kd = self.K.conj().transpose(0, 2, 1)
        source = self._source()
        G = np.zeros((n_steps + 1, 2, 2), dtype=complex)
        for k in range(n_steps - 1, -1, -1):
            G[k] = sum(Kd[a] @ G[k + 1] @ self.K[a] for a in (0, 1)) + source
        return G

    def stationary_compensator(self):
        """(G_inf, c): the solution of G - E^dag(G) = Q - c 1, Tr(rho_ss G) = 0.

        Uses the row-major identity vec(A Y B) = (A kron B^T) vec(Y).
        """
        K, Kd = self.K, self.K.conj().transpose(0, 2, 1)
        adjoint = sum(np.kron(Kd[a], K[a].T) for a in (0, 1))
        forward = sum(np.kron(K[a], K[a].conj()) for a in (0, 1))
        values, vectors = np.linalg.eig(forward)
        rho = vectors[:, np.argmin(abs(values - 1))].reshape(2, 2)
        rho = rho / np.trace(rho)
        Q = self._source()
        c = np.trace(rho @ Q)
        A = np.vstack([np.eye(4) - adjoint, rho.T.reshape(1, 4)])
        b = np.concatenate([(Q - c * np.eye(2)).ravel(), [0]])
        G = np.linalg.lstsq(A, b, rcond=None)[0].reshape(2, 2)
        return G, c

    def global_qfi_history(self, duration):
        """Exact F^glob_k for k = 0..N, independent of any readout.

        Propagates rho = Tr_E |Psi><Psi|, sigma = Tr_E |dPsi><Psi| and
        tau = Tr_E |dPsi><dPsi|; F = 4 (Tr tau - |Tr sigma|^2).
        """
        rho = np.diag([1.0, 0.0]).astype(complex)
        sigma = np.zeros((2, 2), dtype=complex)
        tau = np.zeros((2, 2), dtype=complex)
        out = [0.0]
        for _ in range(self.steps(duration)):
            new_rho = new_sigma = new_tau = 0
            for K, dK in zip(self.K, self.dK):
                Kd, dKd = K.conj().T, dK.conj().T
                new_rho = new_rho + K @ rho @ Kd
                new_sigma = new_sigma + dK @ rho @ Kd + K @ sigma @ Kd
                new_tau = (new_tau + dK @ rho @ dKd + dK @ sigma.conj().T @ Kd
                           + K @ sigma @ dKd + K @ tau @ Kd)
            rho, sigma, tau = new_rho, new_sigma, new_tau
            out.append(4.0 * (np.trace(tau).real - abs(np.trace(sigma)) ** 2))
        return np.array(out)

    def global_qfi(self, duration):
        """Exact F^glob_N at the final time."""
        return float(self.global_qfi_history(duration)[-1])
