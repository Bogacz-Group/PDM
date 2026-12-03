# Implementation guide

This guide maps the manuscript concepts to the existing reproduction scripts.
The programs implement several variants and numerical schedules; they are not
all literal translations of the same pseudocode. File-local comments describe
the parts most likely to affect interpretation of traces and updates.

## Firing-rate XOR: Figure 3c

In `xor/firing_rate_xor.py`, `ThreeQXORModel` uses arrays shaped
`(batch, neurons)`. Code layers `x0`, `x1`, `x2` correspond to the manuscript's
input, hidden and output layers. A `torch.nn.Linear` weight matrix has shape
`(post, pre)`: `wf0` is input-to-hidden, `wf1` hidden-to-output, `wb1`
hidden-to-input and `wb2` output-to-hidden. `vf` and `vb` are the corresponding
dendritic predictions. The local error is somatic activity minus dendritic
prediction; hidden updates are gated by a positive-activity indicator.

`update_vs()` snapshots all predictions before `update_hidden()` and
`update_output()`. Thus free prediction uses the previous hidden activity for
its output update. Training clamps input and target; only one hidden layer
remains dynamic, and its direct activity update reaches its fixed point in one
pass. The historical implementation still runs 100 passes. Plasticity sums
the local outer products over the four XOR examples, rather than averaging
them. Learning rates therefore should not be compared without accounting for
the batch-reduction convention.

`train_one_seed()` records prediction loss before each training update.
`results/firing_rate.csv` is the long-form input to `plot_firing_rate_xor.py`;
it contains seed, learning rate, step, model and mean-squared-error fields.

## Spiking XOR: Figure 3d

`xor/spiking_xor.py` implements both predictive dendrites and a classical STDP
comparison. In the predictive-dendrite simulation, time and delays are in ms;
the decay constant is in inverse ms. Spike arrays contain unit impulses, while
`x_*` and `xi_*` arrays are filtered traces. `vi_hidden` has shape
`(hidden_neurons, 2, time)`, where axis 1 distinguishes forward and backward
dendrites. `theta` controls the backward contribution to the somatic drive.

Each Euler step reads the old state, uses presynaptic arrivals at `t - tau`,
and writes the next state. Weight updates combine the old postsynaptic error,
the delayed presynaptic trace, and the activity gate. A newly generated spike
enters the filtered output trace on the following step. During learning the
target spike train overrides generated output spikes; during prediction the
network generates them. The returned trace-mismatch error and the outer XOR
target error are distinct quantities. The output CSV is consumed by
`plot_spiking_xor.py` to render Figure 3d.

## Figure 5: timing, errors and plotting

`spiking_predictive_dendrites/model.py` holds the numerical model;
`figure5.py` selects the stimulus and parameter sweeps and writes the figure
data. State arrays use time as the last axis, with two dendrites on the first
axis where applicable. The model retains the original Euler update order:
new potentials use the old weights; plasticity uses the old-time error
`output_signal - dendritic_potential`, the delayed input trace and the gate;
new spikes affect the filtered trace on the next iteration. The transmission
delay is discretized using `int(delay_ms / dt_ms)`.

The figure script separates numerical generation (`--action generate`) from
rendering an existing CSV (`--action plot`). Its long-form CSV records panel,
series, variable, time and parameter values. The historical and manuscript
learning-rate settings are separate named choices; consult its README before
selecting one. The source plot's error-sign discrepancy is documented in the
script, and must not be confused with a change to the plasticity equation.

## Contrastive classification

`contrastive_pdm/src/ContrastivePredictiveErrorPropagationWeakClamp.py` uses
activity arrays shaped `(neurons, batch)`, unlike the XOR scripts. `Wff[j]`
maps layer `j` to `j+1`; `Wfb[j]` maps layer `j+1` to `j`. The input-directed
feedback matrix `Wfb[0]` is allocated but excluded from the backward learning
loop. The free phase uses `beta=0`; a nonzero `beta` nudges the output toward
its target in the second phase. The phase-specific local error/activity
products are differenced and averaged over the batch for plasticity. The
optional `use_gating` setting changes the rule and must be recorded.

Within an inference sweep, layers are updated from input toward output and
the `layers` list is refreshed after each update. A layer therefore reads the
new lower-layer activity and the old upper-layer activity. This is a sequential
Euler relaxation, with the documented number of iterations and step-size
schedule; it is not an automatic convergence test. The full-clamp class fixes
the target activity during the nudged phase and also exposes additional
covariance/mean-dependent terms. Its settings must not be assumed identical
to the weak-clamp model.

## Supplementary firing-rate tasks

The standard models in `supplementary_firing_rate/train_*.py` delegate activity
updates to the pinned `jpc` dependency in `requirements.txt`. That dependency
computes all local activity gradients from one old activity tree before
applying an optimizer update to the whole tree. This is a simultaneous
gradient step rather than Algorithm 1's in-place layer sweep. In the XOR
prediction wrapper the output is refreshed from the new last-hidden activity
after that step.

`supplementary_firing_rate/lateral_model.py` is a separate one-hidden-layer
implementation with lateral recurrence. Its training inference fixes input
and target, iterates the lateral state, and subsequently updates weights.
Its prediction step computes the new hidden state first and then the new
output from that state. The no-recurrence, one-hidden-layer fixed-point
observation does not eliminate this lateral recurrence.

Sequential and simultaneous schedules can share fixed-point equations while
having different transient trajectories, convergence rates or stability.
Claims about convergence or deep-network performance require the actual
schedule, finite iteration count and tested model variant to be specified.
