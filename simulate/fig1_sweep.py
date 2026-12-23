"""Figure 1 and Table I: counting, greedy and adaptive readout versus detuning.

T = 5/gamma, 4x10^4 records per point.  Writes data/fig1_sweep.npz.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dq import DrivenQubit, counting, observables, records, zero_diagonal  # noqa: E402

DELTAS = np.array([0.0, 0.025, 0.05, 0.075, 0.1,
                   0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
T, N_TRAJ, SEED = 5.0, 40_000, 20250720


def main():
    out = {'deltas': DELTAS, 'F_glob': []}
    for i, delta in enumerate(DELTAS):
        model = DrivenQubit(delta)
        N = model.steps(T)
        G = model.compensators(N)
        F_glob = model.global_qfi(T)
        out['F_glob'].append(F_glob)
        tilts = []
        readouts = {'counting': counting(),
                    'greedy': zero_diagonal(model, lambda k: None),
                    'adaptive': zero_diagonal(model, lambda k: G[k + 1], tilts)}
        for name, basis in readouts.items():
            for r in records(model, N, N_TRAJ, basis, SEED + i):
                pass
            score, beta, F = observables(r.psi, r.tangent)
            recovered = score ** 2 + F
            loss = (beta - beta.mean()) ** 2
            values = {'F_cl': np.mean(score ** 2), 'E_F': np.mean(F),
                      'se_recovered': recovered.std(ddof=1) / N_TRAJ ** 0.5,
                      'leak': 4 * loss.mean(),
                      'se_leak': 4 * loss.std(ddof=1) / N_TRAJ ** 0.5}
            for key, value in values.items():
                out.setdefault(f'{name}_{key}', []).append(value)
            print(f'Delta={delta:5.3f} F_glob={F_glob:6.2f} {name:9s}'
                  f'{100 * recovered.mean() / F_glob:6.1f} +- '
                  f'{100 * values["se_recovered"] / F_glob:.1f} %   '
                  f'loss={values["leak"]:.3f} +- {values["se_leak"]:.3f}', flush=True)
        out.setdefault('mean_tilt_deg', []).append(np.degrees(np.mean(tilts)))
    np.savez_compressed(ROOT / 'data' / 'fig1_sweep.npz', **out)


if __name__ == '__main__':
    main()
