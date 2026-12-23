"""Figure 4: F_cl, E[F(chi)] and loss versus stopping time at Delta = 0.6 gamma,
for counting and for adaptive readout optimised for gamma T = 10.

Writes data/fig4_budget.npz.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dq import DrivenQubit, counting, observables, records, zero_diagonal  # noqa: E402

DELTA, T, N_TRAJ, SEED = 0.6, 10.0, 60_000, 11


def budget(model, basis, n_steps):
    """The three terms of the QFI decomposition at every step.

    The score is a martingale, so F_cl(k) is the sum of its mean squared
    increments.  Each increment is averaged over both outcomes with their exact
    conditional probabilities, which has a much smaller variance than averaging
    the squared terminal score.
    """
    F_cl, E_F, loss = [], [], []
    accumulated = np.zeros(N_TRAJ)
    for r in records(model, n_steps, N_TRAJ, basis, SEED):
        if r.k:
            raw = np.einsum('mjx,mjx->mj', r.child.conj(), r.child_tangent)
            after = np.divide(raw, r.q, out=np.zeros_like(raw), where=r.q > 0)
            before = np.einsum('md,md->m', r.psi_before.conj(), r.tangent_before)
            increment = 2.0 * (after.real - before.real[:, None])
            accumulated += np.einsum('mj,mj->m', r.q, increment ** 2)
        _, beta, F = observables(r.psi, r.tangent)
        F_cl.append(accumulated.mean())
        E_F.append(F.mean())
        loss.append(4 * beta.var())
    return {'F_cl': F_cl, 'E_F': E_F, 'leak': loss}


def main():
    model = DrivenQubit(DELTA)
    N = model.steps(T)
    G = model.compensators(N)
    out = {'t': np.arange(N + 1) * model.dt, 'ceiling': model.global_qfi_history(T)}
    for name, basis in (('counting', counting()),
                        ('adaptive', zero_diagonal(model, lambda k: G[k + 1]))):
        for key, value in budget(model, basis, N).items():
            out[f'{name}_{key}'] = np.array(value)
    np.savez_compressed(ROOT / 'data' / 'fig4_budget.npz', **out)


if __name__ == '__main__':
    main()
