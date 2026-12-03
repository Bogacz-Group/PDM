# Exploratory pilot outcomes before the frozen protocol

These 14 runs are retained to document feasibility checks and numerical-setting
selection. They are **not** pooled with the five-condition, five-seed final
protocol and were never evaluated on the official test set. All use seed 0, a
5,000-example training subset and 1,000 validation examples from the fixed split.
The dense and fixed-width sparse hidden layers have 128 units; approximately
parameter-matched sparse layers have 240 units. Every attempted numerical run in
these three completed batches is included, including near-chance accuracy and
cases where output-only learning outperforms learning all weights.

The first six-condition pilot used the published initial activity step 1.6 for
two epochs. Four two-hidden-layer conditions were then each run for five epochs
at steps 0.6 and 1.0. The first pilot and later checks differ in training length,
so their endpoints are not a controlled estimate of the effect of step size.
The matched five-epoch 0.6/1.0 checks are also only single-seed small-data pilots.

At the end of the dense all-weight pilot, first-hidden-layer one-extra-sweep RMS
drift was approximately 3.60e-4 for the two-epoch 1.6 run, 3.00e-6 for the
five-epoch 0.6 run, and 2.09e-8 for the five-epoch 1.0 run. The extra sweep resets
the phase step schedule; it is a diagnostic of finite-iteration residuals, not a
proof of convergence. These numerical checks motivated the subsequent initial
step 1.0. It was not selected by official-test accuracy, and these checks do not
establish that it is an optimal hyperparameter. Small-data validation accuracy
remained low (best values across these runs range from 9.7% to 15.0%).

The later full-width seed-0 runs were exploratory validation data too; they are
identified explicitly within the primary frozen-protocol bundle. Four further
seeds repeat that fixed protocol. The final response must not substitute pilot
scores for the final held-out evaluation or interpret tiny numerical residuals in
these small networks as a convergence guarantee for the larger networks.

`validation_results.json` contains sanitized full histories, all configuration
values, data-split hashes and active connection counts. A null `neural_lr` in the
original first-batch configuration means the original weak-clamp default of 1.6;
`effective_initial_neural_step` makes this explicit without rewriting that field.
`pilot_runs.csv` is a compact endpoint/drift view; all loss of accuracy and larger
residuals remain visible. No data images, checkpoints or operational logs are
included. Earlier infrastructure-only attempts that stopped before training are
not numerical runs and contribute no performance measurements here.
