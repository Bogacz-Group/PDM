# Depth and sparsity revision experiments

Prepared by Milo for R3.3 and R1.4. These experiments are separate from the
published reproduction scripts. They do not modify the manuscript or claim that
an added hidden layer or sparse connections preserve/improve performance.

## Scientific correspondence

The primary condition is the **weak-clamp contrastive PDM** used in main Figure
4. Full clamp is available as an explicitly named supplementary ablation.
`model.py` preserves the published ReLU, no-gating equations, independent forward
and feedback weights, bottom-to-top in-place activity updates, and two-phase
weight updates. There are no biases, backpropagation, tied weights, or added
normalizers. Full clamp specializes the published configuration `lambda_=1`;
its covariance/mean terms have zero influence and are omitted.

Batch-mean outer products are computed as matrix products rather than materialized
`batch × postsynaptic × presynaptic` arrays. `test_model.py` compares the revised
implementation to the original code over several updates, including two hidden
layers and masked connections. Initialization reproduces the original **CPU**
random-number consumption. The original CUDA code initializes on-device, so the
same integer seed gives distribution-equivalent, not bitwise-identical, weights
across those implementations. GPU equivalence checks copy the same initial
weights explicitly before comparing arithmetic.

Weak-clamp defaults reproduce the published CIFAR setting: positive beta 0.0025,
activity step `max(1.6/(1 + 0.01*t), 0.02)`, 30 free / 10 nudged steps, forward
rates 0.006 for hidden layers and 0.003 for output, feedback rates 0.003, and
synaptic rate decay `0.95**epoch` for epochs 0–19. The extra hidden layer inherits
the first hidden-layer rate: this is an explicit starting choice, not an
already validated optimum. Full clamp uses activity step 0.6 and forward rates
0.045/0.022, feedback 0.015. Neural rates reset at each phase as in the originals.

## Controls

1. One hidden layer, dense, all weights learn.
2. One hidden layer, dense, only output forward weights learn.
3. Two hidden layers, dense, all weights learn.
4. Two hidden layers, dense, only output forward weights learn.
5. Two hidden layers, sparse, unchanged width, all present weights learn.
6. Two hidden layers, sparse, width adjusted to approximately match the dense
   condition's number of active trainable connections.

All/output-only comparisons share initialization, masks, splits and batch order.
In output-only conditions **all other forward and feedback matrices are exactly
frozen**, but hidden *activities* can still change through recurrent inference.
Do not describe that control as mathematically fixed hidden representations.

Masks are independent Bernoulli draws for each used forward and feedback matrix.
They remain fixed throughout learning. Feedback to externally fixed input is not
part of the model and is excluded from parameter counts. Matrix products remain
dense for computational convenience, with absent entries fixed at zero; this is
structurally sparse connectivity, not a claim of sparse-kernel acceleration.
Default initialization does not rescale retained weights. Optional `sparse_rescale`
applies `1/sqrt(density)` and must be reported as a different condition.

`matched_width` matches **expected** active connection count; results also report
actual mask counts. At input 3072/output 10, two dense layers of width 128 have
428,544 used connections. Density 0.5 and width 240 gives an expected 428,640,
within 0.03%; actual Bernoulli counts fluctuate and are retained in results.

## Data and selection

`train_run(config, outdir, data_path)` in `train.py` accepts the official CIFAR-10
Python archive, an extracted verified copy, or an NPZ with train_data/train_labels
(and test_data/test_labels only for explicit final testing). Archive MD5 is checked
against `c58f30108f718f92721af3b95e74349a`. Channel-major uint8 pixels use the same
normalization as the published code. The split is the original torch seed-0
45,000/5,000 train/validation split; pilot subsets are prefixes of these lists,
never drawn from the official test set. Hashes and class counts are recorded.

By default **test_batch is not read**. `evaluate_test=true` is reserved for an
explicit, validation-selected final protocol; it tests the best validation epoch
once. Configurations must not be selected retrospectively on those test scores.

A first feasibility pilot uses widths 128 (or matched sparse width), 5,000 training
examples, 1,000 validation examples, two epochs, and seed 0. It assesses failures,
compute cost and gross learning behavior; it is not sufficient for a paper-level
claim. Next steps are validation-only settings/length selection and multiple
independent seeds/masks, followed by a frozen full-data/test reporting protocol.
Both positive and negative outcomes should be retained.

## Output and reproducibility

The caller supplies a unique output directory accessible to the execution
workers. Managed Milo jobs use their registered artifact root. Each run writes metadata, epoch history, latest and best PyTorch
checkpoints, and result.json. Resume is explicit (`resume=true`) and verifies
configuration and deterministic epoch-specific batch order. Reusing a directory
without resume fails. Non-finite runs are marked `diverged`, not scored as a
valid accuracy result. Each epoch records accuracy, parameter changes, finite
checks, and activity diagnostics on the same training probe batch.

Raw free-to-nudged activity change is not sufficient evidence for target-specific
propagation, because free relaxation may be incomplete. Diagnostics therefore
also compare nudging to an equal-length free continuation and compare two target
labels from identical free states. One-extra-sweep drift is a finite-iteration
diagnostic, not a convergence guarantee. Evidence of nonzero target influence
alone does not prove useful credit assignment; the learning controls are needed.

The API runs in an ordinary Ray task; the supplied driver uses native placement
groups to reserve resources. This module contains no separate experiment
scheduler and does not submit jobs itself. Managed Milo runs additionally use
the registered compute helper.

`ray_experiments.py` supplies a native Ray placement-group driver. On your own
GPU machine, its Python entry point can start a local Ray runtime, for example:

```bash
python -m contrastive_pdm.revision.ray_experiments --address local --output /absolute/path/to/pilot --stage pilot --width 128 --epochs 2 --train-size 5000 --val-size 1000 --seeds 0 --concurrency 1
```

The driver writes its manifest before running the six conditions, uses a bounded
number of one-GPU placement groups, and releases slots when their work finishes.
`--data` can reuse a previously verified archive accessible to the workers.
Otherwise the driver downloads a byte-identical mirror and verifies both MD5
and SHA256 before loading any data. The actual origin is recorded. Install
compatible Ray, PyTorch and NumPy in your own runtime before execution. The code
does not install or replace the Ray runtime. Managed Milo execution uses the
registered service and its cluster-owned runtime instead of this local example.

Summarize completed results without running models:

```bash
python contrastive_pdm/revision/summarize.py /path/to/results.json --outdir /path/to/summary
```

The summary keeps different numerical protocols separate, distinguishes the
last epoch from the validation-selected best epoch, reports individual seeds and
actual connection counts, and explicitly records failed or divergent runs.
Single-seed results do not receive a confidence interval or across-seed error bar.

Small equation/control checks:

```bash
python contrastive_pdm/revision/test_model.py
python contrastive_pdm/revision/test_runner.py --work-dir /path/to/checks
```

`test_runner.py` uses a tiny synthetic fixture only to test resume, split identity
and frozen-weight invariants. Its accuracies are not scientific results.

## Standalone reproduction on your own Ray runtime

Milo is not required to use this repository. Install the numerical dependencies
and Ray in your own environment, then start a Ray runtime or connect to an
existing cluster. For example, from the repository root on a machine with a GPU:

```bash
python -m contrastive_pdm.revision.ray_experiments \
  --address local --output /absolute/path/to/results \
  --data /absolute/path/to/cifar-10-python.tar.gz \
  --stage validation --width 1000 --epochs 15 \
  --train-size 45000 --val-size 5000 --seeds 0 1 2 3 4 \
  --neural-lr 1.0 --concurrency 1 \
  --conditions shallow_all,deep_all,deep_output_only,deep_sparse_fixed_width,deep_sparse_matched_parameters
```

For an existing multi-node Ray cluster, replace `--address local` with
`--address auto` or its authorized address. The output and data paths must be
accessible at the **same absolute location on every worker**; a shared filesystem
is required for the cluster mode. The repository must likewise be available as
Ray's working directory on each worker. On a local runtime these conditions hold
on the same machine. Each concurrent training task reserves four CPUs and one
GPU through a native placement group. Set concurrency to the resources available
to you. The `train_run` API also supports `device='cpu'` for an explicitly managed
CPU execution, although the supplied GPU experiment driver requests GPU resources.

`--output` takes precedence over the managed-job environment fallback. All Milo
runs described in this revision were submitted through the registered compute
helper; the standalone command documents reproduction on readers' own systems.

The frozen replication/testing protocol is stored in
`protocols/revision_20261203.json`. Seed 0 was exploratory; seeds 1–4 repeat the
same selected protocol without hyperparameter search or official-test feedback.

## Frozen evaluation and reporting

After all five conditions and five declared seeds have completed validation,
`frozen_evaluation.py` checks complete coverage, unchanged hyperparameters,
identical splits, selected-epoch consistency, and checkpoint hashes before opening
the official test set. Supply the shared directories containing the completed
`results.json` and per-run checkpoints:

```bash
python -m contrastive_pdm.revision.frozen_evaluation \
  --address local --output /absolute/path/to/frozen-evaluation \
  --sources /absolute/path/to/validation-runs \
  --protocol contrastive_pdm/revision/protocols/revision_20261203.json \
  --data /absolute/path/to/cifar-10-python.tar.gz --concurrency 1
```

Several source directories can be supplied after `--sources` when runs were
split across jobs. Every expected condition/seed must occur exactly once. A new
output directory is required; an existing test evaluation is never overwritten.
The selected checkpoint is the earliest trained epoch attaining the maximum
validation accuracy. Test inference remains fixed at 30 iterations. Additional
60/120-iteration measurements use validation examples only and do not change the
primary test predictions or checkpoint selection.

The training-example intervention compares two target labels from an identical
free state, then cuts the second-hidden-to-first-hidden feedback projection for
both trajectories. The removed first-hidden target influence tests that pathway's
causal contribution to activity. It does not prove an exact loss gradient, useful
credit assignment by itself, or improved accuracy from adding depth. Raw target
sensitivity, equal-length free continuation drift, and a float32 roundoff floor
are reported for every layer and seed. A prespecified 10× signal-to-floor screen
is descriptive numerical resolution, not a significance test or convergence proof.

```bash
python contrastive_pdm/revision/summarize_frozen.py \
  --evaluations /absolute/path/to/frozen-evaluation/evaluations.json \
  --protocol contrastive_pdm/revision/protocols/revision_20261203.json \
  --outdir /absolute/path/to/summary
```

Reports retain all five raw seeds and separately summarize the four new
replications (seed 0 was exploratory). Dispersion is sample SD across computational
runs on one fixed split. Paired comparisons use the same seed and mask seed;
no default p-values or biological replication claim is made.

## Completed revision results

The [frozen-protocol result bundle](results/frozen_20261203/README.md) contains all
25 selected-checkpoint official-test evaluations, raw predictions, validation
histories, diagnostic measurements, figures and content hashes. Seed 0 is
identified as exploratory; four new seeds repeat the fixed protocol. The
separate [exploratory pilot appendix](results/exploratory-pilots/README.md) retains
all 14 small-data runs that preceded protocol selection. Neither the additional
depth nor parameter-count matching is described as guaranteeing an accuracy
improvement; the recorded differences and negative outcomes are retained.
