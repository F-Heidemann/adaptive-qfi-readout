"""Figure 3: loss versus stopping time for counting, greedy, finite-horizon
(gamma T = 30) and stationary readout at Delta = 0.6 gamma, 10^4 records each.

Writes data/fig3_stationary.npz.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dq import DrivenQubit, counting, observables, records, zero_diagonal  # noqa: E402

DELTA, T, T_PLOT, N_TRAJ = 0.6, 30.0, 32.0, 10_000


def loss_history(model, basis, duration, seed):
    """4 Var(beta^S_{r_n}) and its standard error at every step."""
    loss, se = [], []
    for r in records(model, model.steps(duration), N_TRAJ, basis, seed):
        d = observables(r.psi, r.tangent)[1]
        d = d - d.mean()
        loss.append(4 * np.mean(d ** 2))
        se.append(4 * np.std(d ** 2) / N_TRAJ ** 0.5)
    return np.array(loss), np.array(se)


def main():
    model = DrivenQubit(DELTA)
    N, N_plot = model.steps(T), model.steps(T_PLOT)
    G = model.compensators(N)
    G_inf, _ = model.stationary_compensator()
    F_glob = model.global_qfi_history(T_PLOT)
    osc = np.ptp(np.linalg.eigvalsh(-1j * G_inf))
    print(f'osc(G_inf) = {osc:.3f}, osc^2 = {osc ** 2:.3f}, '
          f'F_glob(30) = {F_glob[N]:.2f}, '
          f'rate = {(F_glob[N] - F_glob[N - 500]) / 5:.3f}')
    runs = {'counting': (counting(), T_PLOT, 101),
            'greedy': (zero_diagonal(model, lambda k: None), T_PLOT, 102),
            'finite': (zero_diagonal(model, lambda k: G[k + 1]), T, 103),
            'stationary': (zero_diagonal(model, lambda k: G_inf), T_PLOT, 104)}
    out = {'t': np.arange(N_plot + 1) * model.dt, 'F_glob': F_glob}
    for name, (basis, duration, seed) in runs.items():
        loss, se = loss_history(model, basis, duration, seed)
        print(f'{name:10s} loss(30) = {loss[N]:.4f} +- {se[N]:.4f}', flush=True)
        pad = (0, N_plot + 1 - len(loss))      # the finite horizon ends at T
        out[f'{name}_loss'] = np.pad(loss, pad, constant_values=np.nan)
        out[f'{name}_se'] = np.pad(se, pad, constant_values=np.nan)
    np.savez_compressed(ROOT / 'data' / 'fig3_stationary.npz', **out)


if __name__ == '__main__':
    main()
