# PDM

This repository contains code to reproduce all simulation plots from the paper 
*Predictive Dendrites as a Foundation for Biological Learning*.

## Revision experiments and results

The revision additions are available in
[`YuhangSong/PDM-Public`, branch `revision/reviewer-reproducibility`](https://github.com/YuhangSong/PDM-Public/tree/revision/reviewer-reproducibility).
The upstream pull request is still pending creation; these additions have not
been merged into `Bogacz-Group/PDM`. To obtain the revision code and results:

```bash
git clone --branch revision/reviewer-reproducibility --single-branch https://github.com/YuhangSong/PDM-Public.git PDM-revision
cd PDM-revision
```

The completed result release is commit
[`ff77408`](https://github.com/YuhangSong/PDM-Public/commit/ff77408e0b6368977e235eb3ad875ad19b22a9b5).
To check out that exact release after cloning:

```bash
git checkout ff77408e0b6368977e235eb3ad875ad19b22a9b5
```

| Revision task | Reproduction instructions | Recorded results |
|---|---|---|
| CIFAR-10 depth, output-only learning and sparsity controls | [Revision runbook](contrastive_pdm/revision/README.md) | [25-run frozen-protocol bundle](contrastive_pdm/revision/results/frozen_20261203/README.md); [14 exploratory pilots](contrastive_pdm/revision/results/exploratory-pilots/README.md) |
| Figure 6 recorded-fit and analytic-approximation checks | [Figure 6 instructions](spike_timing_dependent_plasticity/README.md) | [Descriptive fit audit](spike_timing_dependent_plasticity/revision_results/README.md) |
| Figure 3c XOR learning-rate provenance | [Provenance and controlled reproduction](xor/PROVENANCE.md) | [Comparison data and plots](xor/revision_results/); [manifest](xor/revision_results/xor_reproduction_manifest.json) |

Each runbook specifies its dependencies, execution commands and interpretation
limits. The result bundles include data and provenance for inspection without
rerunning the experiments. The original figure reproduction instructions below
remain applicable to the original study.

## Repository structure

Each subdirectory covers a specific figure or set of figures and has its own 
self-contained environment. Follow the README in that folder for system 
requirements, installation, reproduction, and command-line options. Do not 
install a single project-wide environment.

| Directory | Figures |
|---|---|
| [`xor/`](xor/) | Figures 3c–d (firing-rate and spiking XOR) |
| [`contrastive_pdm/`](contrastive_pdm/) | Figure 4a and Supplementary Figure 6 (contrastive predictive dendrite model on MNIST and CIFAR-10) |
| [`spiking_predictive_dendrites/`](spiking_predictive_dendrites/) | Figure 5b–c (spiking predictive-dendrite dynamics and parameter effects) |
| [`spike_timing_dependent_plasticity/`](spike_timing_dependent_plasticity/) | Figure 6 (spike-timing-dependent plasticity dynamics, analytic result, and experimental-data fits) |
| [`initial_synaptic_strength/`](initial_synaptic_strength/) | Figure 7a-b (effect of initial synaptic strength on spike-timing-dependent plasticity) |
| [`spike_triplet/`](spike_triplet/) | Figure 7c-d (effect of spike patterns on spike-timing-dependent plasticity) |
| [`firing_rate_xor_weight_trajectories/`](firing_rate_xor_weight_trajectories/) | Supplementary Figure 3c (firing-rate XOR weight trajectories) |
| [`spiking_xor_weight_trajectories/`](spiking_xor_weight_trajectories/) | Supplementary Figure 3d (spiking XOR weight trajectories) |
| [`supplementary_firing_rate/`](supplementary_firing_rate/) | Supplementary Figures 2 (XOR), 4 (linear and nonlinear toy tasks), and 5 (Iris) |

## Getting started

```bash
git clone https://github.com/Bogacz-Group/PDM.git
cd PDM
```

Then enter the subdirectory for the figures you want to reproduce and follow its README. Check the interpreter version as described in the [installation guide](INSTALLATION.md); the command may be named `python`, `python3`, or a version-specific name depending on your installation. See [CODE_GUIDE.md](CODE_GUIDE.md) for variable conventions and the mapping between implementation and manuscript.

## Citation

If you use this code, please cite:

> Predictive Dendrites as a Foundation for Biological Learning.

## License

This project is released under the MIT licence.
