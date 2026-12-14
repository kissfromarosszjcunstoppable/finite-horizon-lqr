# Simple Policies for Long Horizons

Experimental code for *Simple Policies for Long Horizons: Policy Gradient in Finite-Horizon LQ Control* (Zhijie Chen and Anran Hu, working paper).

[Read the working paper](https://anranhu.github.io/drafts/Theoretical_Guarantee_for_the_Simple_Strategy_in_the_LQR_Problem.pdf)

How well can a single stationary feedback gain solve a long finite-horizon linear–quadratic regulator (LQR) problem? We compare stationary and time-varying policies using exact policy gradients on a synthetic system and one-point, rollout-based gradients on synthetic LQR and trade liquidation. The working paper establishes an O(1/H) approximation gap for the stationary policy under its assumptions.

## Quick start

Tested with Python 3.12. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python model_based_method_comparison.py --Hs 10 --max_iters 20 --simple_alpha 0.01 --benchmark_alpha 0.02 --out_dir runs/model_based
python model_free_fixed_method_comparison.py --Hs 10 --n_runs 2 --max_iters 10 --simple_m 160 --benchmark_m 20 --simple_r 0.5 --simple_alpha 0.001 --benchmark_r 2 --benchmark_alpha 0.001 --out_dir runs/model_free
```

Both commands write CSV summaries and convergence plots. For trade liquidation, pass `--system_json liquidation_system.json` and use the settings in the [saved liquidation configuration](results/model_free_liquidation_h10_h100_h200_config.json). The model-free tuning script is `model_free_fixed_joint_tuning.py`. The exact-gradient tuning script is `model_based_descent_method_comparison.py`.

## Selected result

Synthetic LQR with one-point gradients at horizon 200, using 50 runs per method and 200 updates per run.

| Metric | Stationary | Time-varying |
| --- | ---: | ---: |
| Mean final cost gap to the finite-horizon optimum | 0.00815 | 0.258 |
| Rollouts per gradient update | 1,600 | 40,000 |
| Mean training time per run (s) | 23.51 | 594.30 |

Training time excludes exact policy evaluation and depends on the hardware. The [results directory](results/) contains configurations with seeds and hyperparameters, CSV summaries, and plots for the [synthetic](results/synthetic_h200.png) and [liquidation](results/liquidation_h200.png) experiments.
