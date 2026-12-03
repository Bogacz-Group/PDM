# Figure 3c: learning-rate provenance

An audit found a mismatch between the manuscript Methods (`0.05`) and the
released Figure 3c code and data (`0.1`). The evidence below supports correcting
the Methods to **0.1**, while preserving the original figure and reproduction
data. This is an evidence-backed clarification, not a claim that the original
execution log has been recovered.

## Recorded public history

The firing-rate XOR source, CSV and PDF were added together in
[`164635f`](https://github.com/Bogacz-Group/PDM/commit/164635f6f490d9dbaa69179c6d37d0355a9523b1)
on 8 September 2026. No subsequent public commit changed these three files up
to audited source version `ccba6d82683220ce580ab37b93c18eb63d3a5014`.
The CSV contains 12,000 rows: three models × eight seeds × 500 iterations, all
labelled `lr=0.1`. The plotting script selects those rows by default. There are
no `0.05` rows to select in the released CSV.

The manuscript image supplied with the submission is unchanged in the revision
snapshot. The submission's Methods already stated `0.05`, so this mismatch
predates the revision edits.

## Independent checks

The audit used the blue predictive-dendrite mean curve to distinguish the rates.
The raster coordinate map was calibrated from the printed axis ticks and grid
lines, without fitting to either candidate curve. Across 364 extracted curve
positions (iterations approximately 15–499), vertical root-mean-square error
was **0.222 pixels** against the released `0.1` CSV. Against a controlled `0.05`
rerun it was **27.123 pixels**. The public PDF's blue vector-curve vertices agree
with the released CSV to approximately **7.18e-7 log10-MSE units RMS**.

The extraction code is [`audit_plotted_curve.py`](audit_plotted_curve.py).
Its [comparison table](revision_results/plotted_curve_comparison.json) records
axis calibration and input hashes; the
[digitized coordinates](revision_results/digitized_submitted_curve.csv) make
the comparison inspectable without access to the original image. To rerun the
image extraction, install NumPy, Pillow and PyMuPDF and provide the original
submitted raster (not distributed with this code):

```bash
python xor/audit_plotted_curve.py --submitted-image /path/to/original/xor.png \
  --output-dir /path/to/new-curve-audit
```

The script verifies the original image and public-PDF hashes before applying
their fixed axis calibration; it is an audit of those artifacts, not a general
plot-digitization utility.

Both rates were also rerun using `train_one_seed` from the released source,
with the same eight recorded seeds, 64 hidden neurons, 500 iterations, four
XOR patterns per batch, and 100 inference iterations. No model equations or
weight-update operations were changed. The CPU execution used float32,
PyTorch 2.9.0, NumPy 2.3.4 and pandas 2.3.3. At the last recorded iteration:

| Learning rate | Predictive-dendrite mean MSE across 8 seeds |
| --- | --- |
| 0.05 | 8.29546e-5 |
| 0.1 | 8.16841e-9 |
| Released 0.1 CSV | 8.16711e-9 |

The rerun is numerically close rather than bitwise identical to the released
CSV. For predictive dendrites the largest absolute difference over all 4,000
matched rows is 1.49012e-7. Relative differences can be larger at very small
near-zero errors; the complete comparisons are recorded in the manifest.
The unbounded Hebbian baseline overflows in float32 at rate 0.1 (first affected
recorded iteration 307). These non-finite values are retained, not dropped as
failed seeds or converted to finite losses.

## New artifacts and reproduction

The original `results/firing_rate.csv` and `plots/firing_rate_xor.pdf` remain
unchanged. New controlled-comparison data, aggregate curves and two candidate
plots are in [`revision_results/`](revision_results/), with file hashes and
environment details in
[`xor_reproduction_manifest.json`](revision_results/xor_reproduction_manifest.json).
The candidates are newly generated plots, not silently substituted artwork.

From the repository root, with the XOR dependencies and Ray installed:

```bash
python xor/revision_provenance.py --address local --output-dir /path/to/new-xor-audit
```

For an existing Ray cluster, use `--address auto` or its configured address and
a shared absolute output path accessible to the driver and workers. The experiment
uses one CPU per seed/rate task. In managed runs, omit `--output-dir` to use the
managed job artifact root. The driver refuses to overwrite a completed
comparison. In all cases run from the repository root so workers can import
the `xor` directory. Cluster execution must make this source available on each
worker, for example through Ray's working-directory packaging.
Without such packaging, the repository root must be available as the working
directory on every worker through a shared filesystem. A local-only driver
source path is not sufficient for a multi-node cluster.

The candidate plots use the arithmetic mean and pointwise percentile 95%
bootstrap intervals over the eight seed trajectories (10,000 resamples,
bootstrap seed 20261203). Loss is recorded before each update: labels 1–500
represent 0–499 completed updates. Finite losses above the plot's upper limit
are clipped by its axis; a non-finite mean is not plotted. Raw values remain
available in the CSV. The newly generated confidence bands need not match the
historical figure's bootstrap draws.

## Limits

Curve agreement identifies which of the tested settings the published figure
depicts to raster precision. It does not recover an unavailable original run
log or prove an exact generating-data chain from that run to the composed
image. The recommended Methods correction should be integrated with the
manuscript through the collaborators' normal review process.
