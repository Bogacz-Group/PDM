"""Export a scientific result bundle without managed-runtime metadata or paths.

Checkpoints and CIFAR images are intentionally excluded. Raw predictions and
labels (indices implicit in official test order), scientific measurements,
protocol, figures and content hashes are retained for verification.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil

VALIDATION_FIELDS={'name','condition','status','config','architecture','counts','history',
    'best_validation_accuracy','best_epoch','train_indices_sha256','validation_indices_sha256',
    'train_class_counts','validation_class_counts','training_ff_lr_start','training_fb_lr_start',
    'test_used_for_selection','test_loaded','output_only_definition','sparse_definition',
    'initialization','evaluation_batch_size_note','torch_version','numpy_version'}
EVALUATION_FIELDS={'name','condition','seed','mask_seed','status','protocol_sha256','source_checkpoint_sha256',
    'config','architecture','counts','selected_epoch','selected_validation_accuracy','test',
    'test_predictions_sha256','causal_probe','inference_sensitivity','interpretation'}
RUNTIME_KEYS={'elapsed_seconds','epoch_seconds','threads','resume','progress_every','finite_check_every'}
INTERNAL_VALUE_PATTERN=re.compile(r'(?:/(?:workspace|mnt|home)/|milo-t[0-9]+-|https?://|MILO_RAY_ARTIFACT_ROOT)')


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if k not in RUNTIME_KEYS}
    if isinstance(value,list):return [clean(v) for v in value]
    return value


def safe_payload(value):
    text=json.dumps(value,indent=2,allow_nan=False)+'\n'
    if INTERNAL_VALUE_PATTERN.search(text):raise ValueError('An internal runtime value remains in the scientific export')
    return text


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation',nargs='+',required=True)
    p.add_argument('--evaluation-root',required=True)
    p.add_argument('--protocol',required=True)
    p.add_argument('--summary-dir',required=True)
    p.add_argument('--outdir',required=True)
    p.add_argument('--code-commit',required=True)
    args=p.parse_args();out=Path(args.outdir)
    if out.exists() and any(out.iterdir()):raise FileExistsError('Use a fresh public result directory')
    out.mkdir(parents=True,exist_ok=True)
    protocol=Path(args.protocol).read_bytes();protocol_object=json.loads(protocol)
    evaluations=json.loads((Path(args.evaluation_root)/'evaluations.json').read_text())
    validation=[]
    for f in args.validation:validation.extend(json.loads(Path(f).read_text()))
    from frozen_evaluation import validate_records
    from summarize_frozen import summarize
    validate_records(validation,protocol_object)
    recomputed_summary=summarize(evaluations,protocol_object)
    supplied_summary=json.loads((Path(args.summary_dir)/'summary.json').read_text())
    if supplied_summary!=recomputed_summary:
        raise ValueError('Supplied summary does not exactly match the frozen evaluation records')
    if any(r['protocol_sha256']!=hashlib.sha256(protocol).hexdigest() for r in evaluations):
        raise ValueError('Frozen protocol hash mismatch')
    val=[clean({k:v for k,v in r.items() if k in VALIDATION_FIELDS}) for r in validation]
    eva=[clean({k:v for k,v in r.items() if k in EVALUATION_FIELDS}) for r in evaluations]
    keys=lambda r:(r['condition'],r.get('seed',r.get('config',{}).get('seed')))
    if len({keys(r) for r in val})!=25 or len(val)!=25:raise ValueError('Expected exactly25validation runs')
    if {keys(r) for r in val}!={keys(r) for r in eva} or len(eva)!=25:raise ValueError('Test/validation coverage mismatch')
    (out/'validation_results.json').write_text(safe_payload(val))
    (out/'test_evaluations.json').write_text(safe_payload(eva))
    if INTERNAL_VALUE_PATTERN.search(protocol.decode()):raise ValueError('Internal value in protocol')
    (out/'frozen-protocol.json').write_bytes(protocol)
    prediction_dir=out/'predictions';prediction_dir.mkdir()
    for r in evaluations:
        name=r['name']
        if Path(name).name!=name or name in {'.','..'}:raise ValueError('Unsafe run name')
        source=Path(args.evaluation_root)/name/'test_predictions.npz'
        if sha(source)!=r['test_predictions_sha256']:raise ValueError('Prediction archive checksum mismatch')
        shutil.copyfile(source,prediction_dir/(name+'.npz'))
    summary=Path(args.summary_dir)
    for name in ['summary.json','test_runs.csv','test_groups.csv','paired_test_differences.csv',
                 'causal_diagnostics.csv','inference_diagnostics.csv','frozen_test_summary.pdf','frozen_test_summary.png']:
        source=summary/name
        if source.suffix in {'.json','.csv'}:
            raw=source.read_text()
            if INTERNAL_VALUE_PATTERN.search(raw):raise ValueError('Internal metadata in summary output')
        shutil.copyfile(source,out/name)
    manifest={'bundle_version':1,'code_commit':args.code_commit,'published_baseline_commit':'ccba6d82683220ce580ab37b93c18eb63d3a5014',
        'n_validation_runs':len(val),'n_test_runs':len(eva),'protocol_sha256':hashlib.sha256(protocol).hexdigest(),
        'contents':'Scientific measurements and held-out predictions; no dataset images, model checkpoints, runtime paths, dashboard URLs or managed job identifiers.',
        'seed0_role':'Previously exploratory; seeds1-4 are new frozen-protocol replications.',
        'files':{str(f.relative_to(out)):sha(f) for f in sorted(out.rglob('*')) if f.is_file()}}
    (out/'manifest.json').write_text(safe_payload(manifest))
    (out/'README.md').write_text('''# Frozen-protocol CIFAR-10 revision results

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
''')
    # Include the README itself in the final manifest without a recursive self hash.
    manifest['files']['README.md']=sha(out/'README.md')
    (out/'manifest.json').write_text(safe_payload(manifest))
    print(json.dumps({'public_bundle':str(out),'n_runs':len(eva),'files':len(manifest['files'])}))


if __name__=='__main__':main()
