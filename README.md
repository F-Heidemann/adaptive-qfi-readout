# Achieving the global quantum Fisher information by sequential adaptive measurements

Code and data for F. J. Headley and A. Cabot, "Achieving the Global Quantum
Fisher Information by Sequential Adaptive Measurements".

A driven qubit, H = Δ|e⟩⟨e| + (Ω/2)σ_x, decays at rate γ into two-level bins that
are measured one after another. The code estimates Ω and compares photon counting,
greedy, finite-horizon adaptive (compensators G_k) and stationary adaptive
(G_∞) readout with the exact global QFI.

## Running

Python 3.10+.

```bash
pip install -r requirements.txt
python plot_figures.py               # Figs. 1-4 from the saved data
python -m pytest tests               # exact checks on small systems, a few seconds

python simulate/fig1_sweep.py        # Fig. 1 and Table I
python simulate/fig2_connection.py   # Fig. 2
python simulate/fig3_stationary.py   # Fig. 3, osc(G_inf), QFI rate
python simulate/fig4_budget.py       # Fig. 4
python simulate/quoted_numbers.py    # other numbers quoted in the appendices
```

The simulations overwrite the files in `data/`. Random seeds are fixed.
Each takes about 5 to 20 minutes on a laptop.

## Contents

| Path | Contents |
|---|---|
| `dq/model.py` | Kraus operators and derivatives, compensators G_k and G_∞, exact global QFI |
| `dq/readout.py` | The matrix X and the zero-diagonal basis of a two-level bin |
| `dq/trajectories.py` | Sampling of measurement records |
| `dq/zerodiag.py` | Zero-diagonal basis in any dimension (Algorithm 1) |
| `dq/displaced.py` | Displaced photon counting (Appendix E) |
| `simulate/` | One script per figure, and the remaining quoted numbers |
| `data/` | Saved output of the `simulate/` scripts |
| `plot_figures.py`, `figures/` | Plotting script and figures |
| `tests/` | QFI decomposition, losslessness and compensator identities, checked by enumerating every record |

Results are in units γ = Ω = 1. In the data files `leak` is the readout loss
4 Var(β^S) and `ceiling` is the global QFI.

## License

MIT, see `LICENSE`.
