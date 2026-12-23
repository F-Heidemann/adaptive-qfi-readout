"""Numbers quoted in the appendices that are not read off a figure."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dq import DrivenQubit, leak_generator, observables, records  # noqa: E402
from dq.displaced import displaced_counting  # noqa: E402
from dq.readout import adaptive_basis  # noqa: E402
from dq.trajectories import branches, sample, select  # noqa: E402

T = 5.0


def displaced_loss(n_traj, n_max, seed=3):
    """Loss of displaced photon counting at Delta = 0.6 gamma, as four times the
    record average of the connection increments summed over steps."""
    model = DrivenQubit(0.6)
    N = model.steps(T)
    G = model.compensators(N)
    total = np.zeros(n_traj)
    for r in records(model, N, n_traj,
                     displaced_counting(model, lambda k: G[k + 1], n_max), seed):
        if r.k:
            X = leak_generator(r.psi_before, r.tangent_before, model.K, model.dK, G[r.k])
            diagonal = np.einsum('mja,mab,mjb->mj', r.E.conj(), X, r.E).real
            live = r.q > 1e-300
            total += np.where(live, diagonal ** 2 / np.where(live, r.q, 1), 0).sum(axis=1)
    return 4 * total.mean(), 4 * total.std(ddof=1) / n_traj ** 0.5


def reference_error_loss(relative_error, n_traj=20_000, seed=7):
    """Loss at Delta = 0.4 gamma when the bases are computed for a wrong Omega.

    The controller propagates its own state at the reference Omega; outcomes and
    the loss are those of the true model.
    """
    true, reference = DrivenQubit(0.4), DrivenQubit(0.4, omega=1 + relative_error)
    N = true.steps(T)
    G = reference.compensators(N)
    rng = np.random.default_rng(seed)
    psi = np.zeros((n_traj, 2), dtype=complex)
    psi[:, 0] = 1.0
    tangent = np.zeros_like(psi)
    psi_ref, tangent_ref = psi, tangent
    for k in range(N):
        E, _ = adaptive_basis(psi_ref, tangent_ref, reference.K, reference.dK, G[k + 1])
        child, child_tangent, q = branches(true, E, psi, tangent)
        outcome = sample(q, rng)
        psi, tangent = select(child, child_tangent, outcome)
        child, child_tangent, _ = branches(reference, E, psi_ref, tangent_ref)
        psi_ref, tangent_ref = select(child, child_tangent, outcome)
    return 4 * np.var(observables(psi, tangent)[1])


if __name__ == '__main__':
    loss, se = displaced_loss(20_000, 3)
    print(f'displaced counting loss: {loss:.4e} +- {se:.1e}')
    change = abs(displaced_loss(4000, 6)[0] - displaced_loss(4000, 3)[0])
    print(f'change from photon-number cutoff 3 to 6: {change:.1e}')
    for error in (0.01, 0.02, 0.05):
        print(f'{error:.0%} reference error: loss = {reference_error_loss(error):.2e}')
    F = {dt: DrivenQubit(0.6, dt=dt).global_qfi(T) for dt in (0.01, 0.005)}
    limit = 2 * F[0.005] - F[0.01]
    print(f'F_glob at dt = 0.01 vs dt -> 0: {100 * abs(F[0.01] / limit - 1):.3f} %')
