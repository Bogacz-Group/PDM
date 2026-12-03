"""Native Ray placement-group driver for the revision experiments.

Use --output and --address with your own Ray runtime. Managed jobs can use the
artifact-root environment fallback. Pilots are exploratory and do not test the
official test set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


@ray.remote(num_cpus=1)
def prepare_data(root, existing):
    """Download official training/test archive; training does not read test."""
    expected = 'c58f30108f718f92721af3b95e74349a'
    p = Path(existing) if existing else Path(root) / 'data' / 'cifar-10-python.tar.gz'
    p.parent.mkdir(parents=True, exist_ok=True)
    official_url = 'https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz'
    url = 'https://data.brainchip.com/dataset-mirror/cifar10/cifar-10-python.tar.gz'
    expected_sha256 = '6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce'
    if not p.exists():
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import math
        size, connections = 170498071, 16
        block_size = math.ceil(size / connections)
        def download_part(index):
            start = index * block_size
            end = min(size - 1, start + block_size - 1)
            expected_range = f'bytes {start}-{end}/{size}'
            for attempt in range(3):
                try:
                    request = urllib.request.Request(url, headers={
                        'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
                    with urllib.request.urlopen(request, timeout=60) as response:
                        if response.status != 206 or response.headers.get('Content-Range') != expected_range:
                            raise ValueError('Mirror did not return the requested byte range')
                        data = response.read(end - start + 2)
                    if len(data) != end - start + 1:
                        raise ValueError('Incomplete CIFAR archive range')
                    return start, data
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1)
        temporary = p.with_suffix('.download')
        # Bounded network I/O only. Full archive hashes must match the official
        # data before any pickle is deserialized or any training begins.
        with temporary.open('wb') as out, ThreadPoolExecutor(max_workers=connections) as pool:
            for future in as_completed([pool.submit(download_part, i) for i in range(connections)]):
                offset, data = future.result()
                out.seek(offset)
                out.write(data)
                print(json.dumps({'event': 'download_part', 'offset': offset, 'bytes': len(data)}), flush=True)
        if hashlib.md5(temporary.read_bytes()).hexdigest() != expected:
            raise ValueError('Downloaded archive does not match official MD5')
        temporary.replace(p)
    raw = p.read_bytes()
    digest, sha256 = hashlib.md5(raw).hexdigest(), hashlib.sha256(raw).hexdigest()
    if digest != expected or sha256 != expected_sha256:
        raise ValueError('Official CIFAR-10 checksum mismatch')
    write_json(Path(root) / 'dataset_provenance.json', {
        'url': url, 'official_url': official_url, 'md5': digest, 'sha256': sha256,
        'size_bytes': p.stat().st_size,
        'path': str(p), 'official_test_read': False,
        'citation': 'Krizhevsky (2009), Learning Multiple Layers of Features from Tiny Images',
    })
    return str(p)


@ray.remote(num_cpus=4, num_gpus=1, max_retries=0)
def train_task(config, output, data):
    # Set before CUDA initialization. Do not override cluster-owned runtimes.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import sys
    import traceback
    # Ray materializes the source under a node-local directory. Do not capture
    # the driver's absolute __file__ path in a cloudpickled __main__ function.
    revision_dir = Path.cwd() / 'contrastive_pdm' / 'revision'
    sys.path.insert(0, str(revision_dir))
    from train import train_run
    started = time.monotonic()
    try:
        from test_model import check_masked_equivalence
        check_masked_equivalence('cuda')
        return train_run(config, output, data)
    except Exception as exc:
        Path(output).mkdir(parents=True, exist_ok=True)
        record = {'status': 'failed', 'config': config,
                  'error': repr(exc), 'traceback': traceback.format_exc(),
                  'elapsed_seconds': time.monotonic() - started}
        write_json(Path(output) / 'failure.json', record)
        print(json.dumps({'event': 'run_failed', **record}), flush=True)
        return record


def count_connections(width, layers):
    return 3072 * width + 2 * (layers - 1) * width * width + 20 * width


def matched_width(width, density):
    target = count_connections(width, 2)
    estimate = 1
    while density * count_connections(estimate, 2) < target:
        estimate += 1
    return min([max(1, estimate - 1), estimate],
               key=lambda w: abs(density * count_connections(w, 2) - target))


def configurations(args):
    width = args.width
    match = matched_width(width, args.density)
    conditions = [
        ('shallow_all', [width], 'all', 1.),
        ('shallow_output_only', [width], 'output_only', 1.),
        ('deep_all', [width, width], 'all', 1.),
        ('deep_output_only', [width, width], 'output_only', 1.),
        ('deep_sparse_fixed_width', [width, width], 'all', args.density),
        ('deep_sparse_matched_parameters', [match, match], 'all', args.density),
    ]
    selected = set(args.conditions.split(',')) if args.conditions else {c[0] for c in conditions}
    if selected - {c[0] for c in conditions}:
        raise ValueError('Unknown condition')
    runs = []
    for seed in args.seeds:
        for name, hidden, learning, density in conditions:
            if name not in selected:
                continue
            config = {
                'hidden_sizes': hidden, 'learning': learning, 'density': density,
                'seed': seed, 'mask_seed': seed + 1000,
                'epochs': args.epochs, 'train_size': args.train_size,
                'val_size': args.val_size, 'clamp': args.clamp,
                'device': 'cuda', 'threads': 4, 'evaluate_test': False,
                'lr_scale': args.lr_scale, 'neural_lr': args.neural_lr,
                'free_steps': args.free_steps, 'nudged_steps': args.nudged_steps,
                'progress_every': 500,
            }
            runs.append({'name': f'{name}_seed{seed}', 'condition': name, 'config': config})
    return runs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width', type=int, default=128)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--train-size', type=int, default=5000)
    p.add_argument('--val-size', type=int, default=1000)
    p.add_argument('--seeds', type=int, nargs='+', default=[0])
    p.add_argument('--concurrency', type=int, default=2)
    p.add_argument('--density', type=float, default=.5)
    p.add_argument('--clamp', choices=['weak', 'full'], default='weak')
    p.add_argument('--lr-scale', type=float, default=1.)
    p.add_argument('--neural-lr', type=float)
    p.add_argument('--free-steps', type=int, default=30)
    p.add_argument('--nudged-steps', type=int, default=10)
    p.add_argument('--conditions')
    p.add_argument('--data', help='Previously checksum-verified official CIFAR-10 archive')
    p.add_argument('--stage', default='pilot', choices=['pilot', 'validation'])
    p.add_argument('--output', help='Shared artifact directory; defaults to MILO_RAY_ARTIFACT_ROOT for managed jobs')
    p.add_argument('--address', default='auto', help='Ray address: auto for an existing cluster, local for a local Ray runtime')
    args = p.parse_args()
    if args.concurrency < 1 or not 0 < args.density <= 1:
        p.error('Invalid concurrency or density')
    output = args.output or os.environ.get('MILO_RAY_ARTIFACT_ROOT')
    if not output:
        p.error('--output is required outside a managed job')
    root = Path(output).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    runs = configurations(args)
    write_json(root / 'experiment_manifest.json', {
        'stage': args.stage, 'official_test_evaluated': False,
        'source_commit': 'ccba6d82683220ce580ab37b93c18eb63d3a5014',
        'interpretation': 'Exploratory pilots/validation only; no confirmatory claim.',
        'runs': runs,
    })
    ray.init(address=args.address)
    data = ray.get(prepare_data.remote(str(root), args.data))
    print(json.dumps({'event': 'data_ready', 'runs': len(runs)}), flush=True)
    groups = []
    pending = {}
    completed = []
    queue = list(runs)
    try:
        for _ in range(min(args.concurrency, len(runs))):
            pg = placement_group([{'CPU': 4, 'GPU': 1}], strategy='PACK')
            groups.append(pg)
        ray.get([pg.ready() for pg in groups])

        def dispatch(pg, run):
            strategy = PlacementGroupSchedulingStrategy(
                placement_group=pg, placement_group_bundle_index=0,
                placement_group_capture_child_tasks=True)
            ref = train_task.options(scheduling_strategy=strategy).remote(
                run['config'], str(root / run['name']), data)
            pending[ref] = (pg, run)

        for pg in groups:
            dispatch(pg, queue.pop(0))
        while pending:
            ready, _ = ray.wait(list(pending), num_returns=1, timeout=30)
            if not ready:
                print(json.dumps({'event': 'waiting', 'active': len(pending),
                                  'queued': len(queue), 'completed': len(completed)}), flush=True)
                continue
            for ref in ready:
                pg, run = pending.pop(ref)
                result = ray.get(ref)
                record = {'name': run['name'], 'condition': run['condition'], **result}
                completed.append(record)
                write_json(root / 'results.json', completed)
                print(json.dumps({'event': 'run_complete', 'name': run['name'],
                                  'status': result['status'],
                                  'best_validation_accuracy': result.get('best_validation_accuracy'),
                                  'elapsed_seconds': result.get('elapsed_seconds')}), flush=True)
                if queue:
                    dispatch(pg, queue.pop(0))
                else:
                    # Release an idle slot while the last other trial finishes.
                    remove_placement_group(pg)
                    groups.remove(pg)
    finally:
        for pg in groups:
            remove_placement_group(pg)
    summary = [{k: r.get(k) for k in ['name', 'status', 'architecture', 'counts',
                'best_validation_accuracy', 'best_epoch', 'elapsed_seconds', 'error']}
               for r in completed]
    write_json(root / 'summary.json', summary)
    print(json.dumps({'event': 'experiment_complete', 'stage': args.stage,
                      'summary': summary}), flush=True)
    if any(r['status'] == 'failed' for r in completed):
        raise SystemExit('One or more runs failed; inspect saved failures before retrying.')


if __name__ == '__main__':
    main()
