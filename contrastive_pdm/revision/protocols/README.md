# Frozen revision protocol, 3 December 2026

`revision_20261203.json` is the immutable, timestamped record made before the new
replication runs and before official test evaluation. Its original bytes are
retained so its SHA256 remains verifiable. This page gives a readable account;
it does not revise the protocol.

The conditions are a shallow network, a two-hidden-layer network, the same deep
network with only output forward weights allowed to learn, and two 50%-density
sparse deep networks. The fixed-width networks use 1000 neurons per hidden layer.
The sparse network that approximately matches the dense deep parameter count
uses 1612 neurons per hidden layer. Masks apply independently to every used
forward and feedback matrix and remain fixed during training. Retained weights
are not rescaled.

All runs use the original seed-0 split of the CIFAR-10 training set into 45,000
training and 5,000 validation examples. Model seeds are 0–4; corresponding mask
seeds are 1000–1004. Seed 0 came from the earlier exploratory batch. Seeds 1–4
repeat the already selected protocol without a new hyperparameter search.

The model uses weak clamping with positive beta 0.0025, ReLU, no gating, 30 free
and 10 nudged inference steps, activity step
`max(1.0 / (1 + 0.01 * iteration), 0.02)`, batch size 20, and 15 epochs. Hidden
forward rates start at 0.006; output forward and feedback rates at 0.003. Rates
are multiplied by `0.95**epoch`. Every condition uses the same data and paired
minibatch order for a given seed.

The official 10,000-image test set is opened only after all expected validation
runs and checkpoints are verified. Each run uses its earliest trained epoch with
the highest validation accuracy; there is one primary test evaluation at the
unchanged 30-step free-inference budget. No model or schedule is selected using
test outcomes. Additional 60/120-step inference diagnostics use 1,000 fixed
validation examples, and causal pathway interventions use 20 fixed training
examples. Those diagnostics do not alter test predictions.

Report all raw seeds and mean ± sample SD, with paired same-seed contrasts.
Pairing means the same model-seed and mask-seed identifiers, not identical mask
arrays across different widths; different matrix shapes generate different masks.
Report the four new replications separately from the five-seed total. These are
computational repetitions on one data split, not biological replicates. Neither
a depth accuracy advantage nor lossless performance under sparsity is presumed.

The `source_base_commit` field names the local development snapshot used when the
record was made; it is not a public Git reference. `source-provenance.json` maps
that snapshot to the public upstream baseline and exact training-source hashes.
A public release commit can be recorded separately without changing these bytes.
