"""Controlled 0.05/0.1 XOR reproduction; submit this driver via managed Ray.

The existing source, CSV, and figures are preserved. Each task calls the
unmodified public train_one_seed, with its eight recorded seeds and CPU float32.
Results are new candidate artifacts, not a retroactive relabelling of old data.
"""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import ray

SOURCE_COMMIT = 'ccba6d82683220ce580ab37b93c18eb63d3a5014'
SEEDS = [55160, 4209, 59052, 24024, 33022, 51564, 28278, 15273]
RATES = [0.05, 0.1]


@ray.remote(num_cpus=1, max_retries=0)
def run_seed(lr, seed, root):
    import numpy as np
    import pandas as pd
    import torch
    path = Path.cwd() / 'xor'
    sys.path.insert(0, str(path))
    from firing_rate_xor import train_one_seed
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    rows = train_one_seed(seed, hidden_size=64, lr=lr, n_epochs=500,
                          device=torch.device('cpu'))
    out = Path(root) / 'per_seed'
    out.mkdir(parents=True, exist_ok=True)
    filename = out / f'lr{lr:g}_seed{seed}.csv'
    pd.DataFrame(rows).to_csv(filename, index=False)
    meta = {'lr': lr, 'seed': seed, 'device': 'cpu', 'dtype': 'float32',
            'torch': torch.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
            'source_sha256': hashlib.sha256((path / 'firing_rate_xor.py').read_bytes()).hexdigest(),
            'elapsed_seconds': time.monotonic()-started,
            'result_sha256': hashlib.sha256(filename.read_bytes()).hexdigest()}
    print(json.dumps({'event': 'seed_complete', **meta}), flush=True)
    return rows, meta


@ray.remote(num_cpus=1, max_retries=0)
def assemble(results, root):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = Path(root)
    rows = [row for records, _ in results for row in records]
    data = pd.DataFrame(rows).sort_values(['lr', 'seed', 'step', 'model'])
    data.to_csv(root / 'controlled_rate_comparison.csv', index=False)
    reference_path = Path.cwd() / 'xor' / 'results' / 'firing_rate.csv'
    reference = pd.read_csv(reference_path)
    joined = data[data.lr == 0.1].merge(reference, on=['lr','seed','step','model'],
                                        suffixes=('_new','_reference'), validate='one_to_one')
    comparisons = {}
    for name, g in joined.groupby('model'):
        a, b = g.mse_new.to_numpy(), g.mse_reference.to_numpy()
        finite = np.isfinite(a) & np.isfinite(b)
        comparisons[name] = {
            'n': len(g), 'finite_pairs': int(finite.sum()),
            'same_nonfinite_pattern': bool(np.array_equal(np.isfinite(a), np.isfinite(b))),
            'exact_equal_finite': bool(np.array_equal(a[finite],b[finite])),
            'max_absolute_difference_finite': float(np.max(np.abs(a[finite]-b[finite]))),
            'max_relative_difference_finite': float(np.max(np.abs(a[finite]-b[finite])/np.maximum(np.abs(b[finite]),1e-30))),
            'allclose_finite_rtol1e-5_atol1e-12': bool(np.allclose(a[finite],b[finite],rtol=1e-5,atol=1e-12)),
        }
    # Bootstrap the mean over independent run seeds, preserving each seed's
    # whole learning curve in a draw. The fixed bootstrap RNG is recorded.
    draw = np.random.default_rng(20261203).integers(0, len(SEEDS), (10000,len(SEEDS)))
    names = ['predictive_dendrites','hebbian','bounded_hebbian']
    labels = ['Predictive dendrites','Hebbian','Bounded Hebbian']
    colors = ['#4c72b0','#dd8452','#55a868']
    summaries = []
    curves = []
    for lr in RATES:
        fig, ax = plt.subplots(figsize=(8,5), layout='constrained')
        for name, label, color in zip(names, labels, colors):
            matrix = data[(data.lr==lr)&(data.model==name)].pivot(index='seed',columns='step',values='mse').loc[SEEDS].to_numpy()
            finite_columns = np.isfinite(matrix).all(axis=0)
            mean = np.mean(matrix,axis=0)
            lower=np.full(500,np.nan);upper=np.full(500,np.nan)
            # Chunking bounds bootstrap memory; no non-finite seeds are dropped.
            for start in range(0,500,25):
                valid=np.flatnonzero(finite_columns[start:start+25])+start
                if len(valid):
                    boot=matrix[:,valid][draw].mean(axis=1)
                    lower[valid],upper[valid]=np.quantile(boot,[.025,.975],axis=0)
            xs=np.arange(1,501)
            plotted=np.where(finite_columns,mean,np.nan)
            ax.plot(xs,plotted,color=color,label=label,lw=2)
            ax.fill_between(xs,lower,upper,color=color,alpha=.2,linewidth=0)
            summaries.append({'lr':lr,'model':name,'n_seeds':8,
                              'mean_mse_step500':float(mean[-1]) if np.isfinite(mean[-1]) else None,
                              'finite_seed_count_step500':int(np.isfinite(matrix[:,-1]).sum()),
                              'first_step_with_any_nonfinite_seed':int(np.flatnonzero(~finite_columns)[0]+1) if (~finite_columns).any() else None})
            for j in range(500):
                curves.append({'lr':lr,'model':name,'step':j+1,'mean_mse':mean[j],
                               'ci95_lower':lower[j],'ci95_upper':upper[j],
                               'finite_seeds':int(np.isfinite(matrix[:,j]).sum())})
        ax.set(xlabel='Training iteration (pre-update loss)',ylabel='Mean squared error',
               yscale='log',ylim=(1e-12,1e12),xlim=(1,500),title=f'Firing-rate XOR, learning rate {lr:g}')
        ax.legend();ax.grid(alpha=.2)
        fig.savefig(root/f'candidate_figure3c_lr{lr:g}.pdf')
        fig.savefig(root/f'candidate_figure3c_lr{lr:g}.png',dpi=200)
        plt.close(fig)
    pd.DataFrame(curves).to_csv(root/'aggregate_curves.csv',index=False)
    manifest={'source_commit':SOURCE_COMMIT,'rates':RATES,'seeds':SEEDS,'hidden_size':64,
              'iterations':500,'inference_iterations':100,'batch_size':4,
              'loss_recording':'pre-update loss at labels 1..500 (0..499 completed weight updates)',
              'bootstrap':{'seed':20261203,'draws':10000,'interval':'pointwise percentile 95% of arithmetic mean over 8 independent seeds'},
              'nonfinite_policy':'retain all values in CSV; do not drop failing seeds; omit nonfinite mean/CI from plots; y-axis clips finite values above 1e12',
              'reference_csv_sha256':hashlib.sha256(reference_path.read_bytes()).hexdigest(),
              'reference_comparison':comparisons,'final_summary':summaries,
              'tasks':[meta for _,meta in results]}
    manifest['files']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir() if p.is_file()}
    (root/'xor_reproduction_manifest.json').write_text(json.dumps(manifest,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'event':'completed','reference_comparison':comparisons,'final_summary':summaries}),flush=True)
    return manifest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,
                        help='New results directory; defaults to the managed job artifact root.')
    parser.add_argument('--address',default='auto',
                        help='Ray address, auto for an existing cluster, or local for a local Ray runtime.')
    args=parser.parse_args()
    root=args.output_dir
    if root is None:
        managed_root=os.environ.get('MILO_RAY_ARTIFACT_ROOT')
        if not managed_root:
            parser.error('--output-dir is required outside a managed job')
        root=Path(managed_root)
    root=root.resolve()
    if (root/'controlled_rate_comparison.csv').exists():
        parser.error('Output already contains a comparison; choose a new directory to preserve provenance')
    root.mkdir(parents=True,exist_ok=True)
    ray.init(address=args.address)
    jobs=[run_seed.remote(lr,seed,str(root)) for lr in RATES for seed in SEEDS]
    results=ray.get(jobs)
    ray.get(assemble.remote(results,str(root)))


if __name__=='__main__': main()
