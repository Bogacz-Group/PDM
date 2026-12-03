# Frozen-protocol CIFAR-10 revision results

This bundle reports five declared conditions across seeds 0–4. Seed 0 was
previously exploratory; seeds 1–4 repeat the frozen protocol. Official test
predictions come from each run's earliest validation-best trained checkpoint,
using the fixed 30-iteration inference budget. The separate validation-only
inference sensitivity does not change these test predictions.

`validation_results.json` retains epoch histories. `test_evaluations.json`
contains the selected-checkpoint test outcomes and prespecified diagnostic data.
`predictions/*.npz` contains prediction and label vectors in official test order.
`manifest.json` records file hashes, protocol hash and the implementation commit;
checkpoint content hashes are retained in the evaluation records. The images,
large checkpoints and runtime-specific metadata are excluded.

Figures show computational seed variation on one fixed data split. Mean ± SD is
not a biological-replication claim or a confidence interval. Feedback-cut and
numerical-floor diagnostics support bounded mechanistic interpretation, not a
proof of exact supervised gradients or guaranteed depth improvement.

## Results and implementation

See the [per-run table](test_runs.csv), [group summaries](test_groups.csv),
[paired comparisons](paired_test_differences.csv), and
[summary figure](frozen_test_summary.pdf). The machine-readable
[summary](summary.json) reports all five seeds and the four new replications
separately. The [frozen protocol](frozen-protocol.json) and prediction archives
make the reported results auditable.

The public implementation and final postprocessing revision is
`d4edc7e22b100e809ab4bfde2165530e6629498f`, recorded in the manifest. Its numerical
model and evaluator are unchanged from the source used for the completed test
evaluations; the later plot change clarifies overlapping zero-change traces.
