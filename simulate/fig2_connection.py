"""Figure 2 (Delta = 0.4 gamma): (a) the full connection of 55 sampled records at
gamma T = 5; (b) the early-stopping loss for gamma T = 5 and 10.

Writes data/fig2_connection.npz.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dq import DrivenQubit, counting, observables, records, zero_diagonal  # noqa: E402

DELTA, N_SHOWN = 0.4, 55


def connection_paths(model, basis, G, n_traj=80_000, seed=7):
    """beta^(N)_{r_k} = beta^S + Im<chi|G_k|chi> along the first records."""
    paths = []
    for r in records(model, len(G) - 1, n_traj, basis, seed):
        psi, tangent = r.psi[:N_SHOWN], r.tangent[:N_SHOWN]
        paths.append(np.einsum('mx,xy,my->m', psi.conj(), G[r.k], psi).imag
                     + observables(psi, tangent)[1])
    return np.array(paths)


def early_stopping_loss(model, T, n_traj=60_000, seed=5):
    """4 Var(beta^S_{r_k}) at every k, for the readout optimised for T."""
    N = model.steps(T)
    G = model.compensators(N)
    basis = zero_diagonal(model, lambda k: G[k + 1])
    return np.array([4 * np.var(observables(r.psi, r.tangent)[1])
                     for r in records(model, N, n_traj, basis, seed)])


def main():
    model = DrivenQubit(DELTA)
    N = model.steps(5.0)
    G = model.compensators(N)
    np.savez_compressed(
        ROOT / 'data' / 'fig2_connection.npz', t=np.arange(N + 1) * model.dt,
        counting_paths=connection_paths(model, counting(), G),
        adaptive_paths=connection_paths(
            model, zero_diagonal(model, lambda k: G[k + 1]), G),
        loss_T5=early_stopping_loss(model, 5.0),
        loss_T10=early_stopping_loss(model, 10.0))


if __name__ == '__main__':
    main()
