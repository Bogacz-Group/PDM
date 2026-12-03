"""Evaluate a frozen protocol after every validation run has completed.

Checks all expected condition/seed checkpoints before opening official test data.
One selected-epoch test evaluation is saved per run, plus prespecified training
probe interventions and validation-only inference-budget sensitivity. No training,
model selection on test, or adaptive change of the primary inference schedule.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def validate_records(records,protocol):
    """Validate exact predeclared coverage/settings without touching test data."""
    conditions={c['name']:c for c in protocol['conditions']}
    expected={(name,seed) for name in conditions for seed in protocol['seeds']}
    seen=set();validated=[];h=protocol['fixed_hyperparameters']
    for r in records:
        c=r.get('config',{});key=(r.get('condition'),c.get('seed'))
        if key not in expected:raise ValueError(f'Unexpected condition/seed: {key}')
        if key in seen:raise ValueError(f'Duplicate condition/seed: {key}')
        seen.add(key)
        if r.get('status')!='completed':raise ValueError(f'Non-completed run: {key}')
        required={'clamp':h['clamp'],'beta':h['beta'],'neural_lr':h['neural_lr'],
                  'free_steps':h['free_steps'],'nudged_steps':h['nudged_steps'],
                  'epochs':h['epochs'],'batch_size':h['batch_size'],
                  'lr_scale':h['weight_lr_scale'],'sparse_rescale':h['sparse_rescale'],
                  'split_seed':protocol['split_seed'],'train_size':protocol['train_n'],
                  'val_size':protocol['validation_n'],'mask_seed':c['seed']+1000,
                  'evaluate_test':False,**{k:conditions[key[0]][k] for k in ['hidden_sizes','learning','density']}}
        for name,value in required.items():
            if c.get(name)!=value:raise ValueError(f'{key}: {name} does not match frozen protocol')
        if c.get('ff_lr') is not None or c.get('fb_lr') is not None:
            raise ValueError(f'{key}: unexpected per-layer learning-rate override')
        history=r.get('history',[])
        epochs=[x['epoch'] for x in history]
        if epochs!=list(range(h['epochs']+1)):
            raise ValueError(f'{key}: incomplete or non-monotonic history')
        scores=[x['validation']['accuracy'] for x in history[1:]]
        if any(not isinstance(x,(int,float)) or not 0<=x<=1 for x in scores):
            raise ValueError(f'{key}: invalid validation accuracy')
        best=max(scores);epoch=1+scores.index(best)
        if r.get('best_epoch')!=epoch or r.get('best_validation_accuracy')!=best:
            raise ValueError(f'{key}: selected epoch is not earliest validation maximum')
        if r.get('test_loaded') or 'test' in r:
            raise ValueError(f'{key}: official test was already opened by training')
        validated.append(r)
    if seen!=expected:raise ValueError(f'Missing expected condition/seed records: {sorted(expected-seen)}')
    # All cases use the same examples. Seed/mask changes must not change data.
    for field in ['train_indices_sha256','validation_indices_sha256']:
        values={r.get(field) for r in validated}
        if len(values)!=1 or None in values:raise ValueError(f'Inconsistent/missing {field}')
    return validated


def _imports():
    revision=Path.cwd()/'contrastive_pdm'/'revision'
    sys.path.insert(0,str(revision))
    import numpy as np
    import torch
    from model import RevisionPDM
    from train import load_cifar,normalize_batch,_validate_best,_atomic_json
    return np,torch,RevisionPDM,load_cifar,normalize_batch,_validate_best,_atomic_json


def audit_checkpoints(roots,protocol,output):
    np,torch,RevisionPDM,load_cifar,normalize_batch,validate_best,save=_imports()
    records=[];paths={}
    for root in roots:
        root=Path(root)
        for r in json.loads((root/'results.json').read_text()):
            name=r['name'];key=(r['condition'],r['config']['seed'])
            if key in paths:raise ValueError(f'Duplicate source run {key}')
            paths[key]=root/name;records.append(r)
    records=validate_records(records,protocol)
    audited=[]
    for r in records:
        key=(r['condition'],r['config']['seed']);runpath=paths[key]
        checkpoint_path=runpath/'latest.pt'
        checkpoint=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        if checkpoint['fingerprint']!=r['fingerprint'] or checkpoint['epoch']+1!=r['config']['epochs']:
            raise ValueError(f'{key}: checkpoint fingerprint/epoch mismatch')
        snapshot=checkpoint.get('best_snapshot')
        if snapshot is None:raise ValueError(f'{key}: expected transactional best snapshot')
        validate_best(snapshot,checkpoint['best_epoch'],checkpoint['best_accuracy'],checkpoint['history'])
        if snapshot['epoch']!=r['best_epoch'] or snapshot['validation_accuracy']!=r['best_validation_accuracy']:
            raise ValueError(f'{key}: selected checkpoint does not match result')
        audited.append({'record':r,'checkpoint_path':str(checkpoint_path),
                        'checkpoint_sha256':file_sha256(checkpoint_path),
                        'source_job':runpath.parent.name})
    public=[{'name':a['record']['name'],'condition':a['record']['condition'],
             'seed':a['record']['config']['seed'],'best_epoch':a['record']['best_epoch'],
             'best_validation_accuracy':a['record']['best_validation_accuracy'],
             'checkpoint_sha256':a['checkpoint_sha256'],'source_job':a['source_job']} for a in audited]
    save(Path(output)/'checkpoint_audit.json',{'all_expected_runs_verified':True,'official_test_opened':False,'runs':public})
    return audited


DIAGNOSTIC_CRITERIA={'version':1,'signal_to_floor_threshold':10.0,
    'roundoff_floor':'float32 epsilon * max(1, RMS free activity) per layer',
    'relaxation_floor':'RMS change over an equal-length free continuation',
    'denominator':'max(roundoff_floor, relaxation_floor)',
    'interpretation':'A prespecified descriptive numerical-resolution screen, not a p-value, convergence proof, or guarantee of supervised credit assignment.'}


def causal_probe(model,x,target,config):
    """Target sensitivity; cutting one feedback pathway is an intervention."""
    import torch
    kwargs={'steps':config['free_steps'],'neural_lr':config['neural_lr']}
    with torch.no_grad():
        free=model.relax(x,model.initial_states(x.shape[1]),**kwargs)
        target_b=torch.roll(target,1,0)
        def pair():
            return [model.relax(x,free,target=y,steps=config['nudged_steps'],neural_lr=config['neural_lr']) for y in [target,target_b]]
        a,b=pair()
        if not all(torch.isfinite(v).all().item() for v in free+a+b):
            raise FloatingPointError('Non-finite activity in target-sensitivity probe')
        rms=lambda values:[(u-v).square().mean().sqrt().item() for u,v in zip(*values)]
        intact=rms([a,b])
        continuation=model.relax(x,free,steps=config['nudged_steps'],neural_lr=config['neural_lr'])
        free_drift=rms([continuation,free])
        nudge_minus_free=rms([a,continuation])
        free_rms=[v.square().mean().sqrt().item() for v in free]
        roundoff=[torch.finfo(v.dtype).eps*max(1.,scale) for v,scale in zip(free,free_rms)]
        floors=[max(a,b) for a,b in zip(roundoff,free_drift)]
        ratios=[a/b for a,b in zip(intact,floors)]
        result={'status':'completed','intact_target_sensitivity_rms_by_layer':intact,'n_examples':x.shape[1],
                'nudge_minus_equal_length_free_continuation_rms_by_layer':nudge_minus_free,
                'equal_length_free_continuation_drift_rms_by_layer':free_drift,
                'free_activity_rms_by_layer':free_rms,'numerical_floor_by_layer':floors,
                'target_sensitivity_to_numerical_floor_ratio_by_layer':ratios,
                'exceeds_prespecified_10x_floor_by_layer':[v>=DIAGNOSTIC_CRITERIA['signal_to_floor_threshold'] for v in ratios],
                'numerical_resolution_criteria':DIAGNOSTIC_CRITERIA,
                'target_change':'class+1 modulo number of classes','weights_changed':False,
                'interpretation':'A causal intervention on the feedback pathway tests target influence on activities; it is not a proof of useful credit assignment or an exact supervised gradient.'}
        if len(model.architecture)==4:
            original=model.fb[1]
            try:
                model.fb[1]=torch.zeros_like(original)
                cut_states=pair()
                if not all(torch.isfinite(v).all().item() for trajectory in cut_states for v in trajectory):
                    raise FloatingPointError('Non-finite activity in feedback-cut probe')
                blocked=rms(cut_states)
            finally:model.fb[1]=original
            if blocked[0]!=0.:raise AssertionError('First hidden layer should be independent of target with its feedback projection cut')
            result['cut_hidden2_to_hidden1_target_sensitivity_rms_by_layer']=blocked
            result['first_hidden_target_sensitivity_removed_fraction']=(1-blocked[0]/intact[0]) if intact[0]>0 else None
        return result


def evaluate_one(audit,protocol,data_path,outdir,protocol_sha):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    np,torch,RevisionPDM,load_cifar,normalize_batch,validate_best,save=_imports()
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    if (out/'evaluation.json').exists() or (out/'test_predictions.npz').exists():
        raise FileExistsError('This output already contains a test evaluation; never silently retest')
    source=audit['record'];cfg=source['config'];started=time.monotonic()
    if file_sha256(audit['checkpoint_path'])!=audit['checkpoint_sha256']:
        raise ValueError('Checkpoint changed after audit')
    checkpoint=torch.load(audit['checkpoint_path'],map_location='cpu',weights_only=False)
    selected=checkpoint['best_snapshot']
    model=RevisionPDM(source['architecture'],seed=cfg['seed'],mask_seed=cfg['mask_seed'],
        density=cfg['density'],learning=cfg['learning'],clamp=cfg['clamp'],beta=cfg['beta'],
        device='cuda',sparse_rescale=cfg['sparse_rescale'])
    model.load_state_dict(selected['model'])
    if model.counts()!=source['counts']:raise ValueError('Restored mask counts differ from recorded training')
    # This call is after global coverage/checkpoint verification and is the only
    # point where official test images/labels are opened for this evaluation.
    (train_data,train_labels),(test_data,test_labels)=load_cifar(data_path,include_test=True)
    if len(test_labels)!=protocol['official_test_n']:raise ValueError('Official test size mismatch')
    def predict(data,indices,steps):
        preds=[];drift=[]
        with torch.no_grad():
            for start in range(0,len(indices),200):
                ix=indices[start:start+200];x=normalize_batch(data,ix,model.device)
                states=model.relax(x,model.initial_states(x.shape[1]),steps=steps,neural_lr=cfg['neural_lr'])
                if not all(torch.isfinite(z).all().item() for z in states):raise FloatingPointError('Non-finite evaluation activity')
                preds.append(states[-1].argmax(0).cpu().numpy())
        return np.concatenate(preds)
    test_predictions=predict(test_data,np.arange(len(test_labels)),cfg['free_steps'])
    correct=int(np.sum(test_predictions==test_labels))
    # Save the complete paired test outcomes, not only an aggregate percentage.
    np.savez_compressed(out/'test_predictions.npz',prediction=test_predictions,label=test_labels)
    split=torch.randperm(50000,generator=torch.Generator().manual_seed(cfg['split_seed'])).numpy()
    train_ix=split[:45000];val_ix=split[45000:][:1000]
    probe_ix=train_ix[:20]
    probe_x=normalize_batch(train_data,probe_ix,model.device)
    probe_y=torch.nn.functional.one_hot(torch.as_tensor(train_labels[probe_ix],device=model.device),10).float().T
    try:
        intervention=causal_probe(model,probe_x,probe_y,cfg)
    except FloatingPointError as exc:
        intervention={'status':'nonfinite','error':str(exc),'n_examples':len(probe_ix)}
    sensitivity={};base_prediction=None
    for steps in protocol['inference_sensitivity']['free_iterations']:
        try:
            prediction=predict(train_data,val_ix,steps)
            if steps==cfg['free_steps']:base_prediction=prediction
            with torch.no_grad():
                states=model.relax(probe_x,model.initial_states(20),steps=steps,neural_lr=cfg['neural_lr'])
                extra=model.relax(probe_x,states,steps=1,neural_lr=cfg['neural_lr'])
                if not all(torch.isfinite(v).all().item() for v in states+extra):
                    raise FloatingPointError('Non-finite activity in longer-inference training probe')
                rms=[(a-b).square().mean().sqrt().item() for a,b in zip(extra,states)]
            sensitivity[str(steps)]={'status':'completed','validation_accuracy':float(np.mean(prediction==train_labels[val_ix])),
                                     'n_validation_examples':len(val_ix),
                                     'prediction_disagreement_vs_primary':float(np.mean(prediction!=base_prediction)) if base_prediction is not None else None,
                                     'probe_extra_sweep_rms_by_layer':rms}
        except FloatingPointError as exc:
            # A failing robustness probe must remain visible, but cannot erase
            # or trigger re-selection/re-testing of the fixed primary result.
            sensitivity[str(steps)]={'status':'nonfinite','error':str(exc),
                                     'n_validation_examples':len(val_ix),
                                     'validation_accuracy':None,'prediction_disagreement_vs_primary':None,
                                     'probe_extra_sweep_rms_by_layer':None}
    result={'name':source['name'],'condition':source['condition'],'seed':cfg['seed'],'mask_seed':cfg['mask_seed'],
            'status':'completed','protocol_sha256':protocol_sha,'source_checkpoint_sha256':audit['checkpoint_sha256'],
            'source_job':audit['source_job'],'config':cfg,'architecture':source['architecture'],
            'counts':source['counts'],'selected_epoch':selected['epoch'],
            'selected_validation_accuracy':selected['validation_accuracy'],
            'test':{'correct':correct,'n':len(test_labels),'accuracy':correct/len(test_labels)},
            'test_predictions_sha256':file_sha256(out/'test_predictions.npz'),
            'causal_probe':intervention,'inference_sensitivity':sensitivity,
            'elapsed_seconds':time.monotonic()-started,
            'interpretation':'Frozen-protocol official test evaluation; seed0 previously exploratory. Longer-inference validation diagnostics do not alter primary test predictions or select models.'}
    save(out/'evaluation.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',nargs='+',required=True,help='Shared artifact roots of completed validation jobs')
    parser.add_argument('--protocol',required=True)
    parser.add_argument('--data',required=True)
    parser.add_argument('--output')
    parser.add_argument('--address',default='auto')
    parser.add_argument('--concurrency',type=int,default=2)
    args=parser.parse_args()
    output=args.output or os.environ.get('MILO_RAY_ARTIFACT_ROOT')
    if not output:parser.error('--output required outside managed jobs')
    if not 1<=args.concurrency<=4:parser.error('concurrency must be1..4')
    root=Path(output).resolve();root.mkdir(parents=True,exist_ok=True)
    raw=Path(args.protocol).read_bytes();protocol=json.loads(raw);sha=hashlib.sha256(raw).hexdigest()
    if (root/'checkpoint_audit.json').exists():raise FileExistsError('Use a fresh evaluation output directory')
    (root/'frozen-protocol.json').write_bytes(raw)
    (root/'diagnostic-criteria.json').write_text(json.dumps(DIAGNOSTIC_CRITERIA,indent=2)+'\n')
    import ray
    from ray.util.placement_group import placement_group,remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
    ray.init(address=args.address)
    audit_task=ray.remote(num_cpus=1)(audit_checkpoints)
    audits=ray.get(audit_task.remote(args.sources,protocol,str(root)))
    print(json.dumps({'event':'all_checkpoints_verified','n_runs':len(audits),'official_test_opened':False,'protocol_sha256':sha}),flush=True)
    eval_task=ray.remote(num_cpus=4,num_gpus=1,max_retries=0)(evaluate_one)
    groups=[];pending={};queue=list(audits);results=[]
    try:
        for _ in range(min(args.concurrency,len(queue))):groups.append(placement_group([{'CPU':4,'GPU':1}],strategy='PACK'))
        ray.get([p.ready() for p in groups])
        def dispatch(pg,a):
            strategy=PlacementGroupSchedulingStrategy(placement_group=pg,placement_group_bundle_index=0)
            ref=eval_task.options(scheduling_strategy=strategy).remote(a,protocol,args.data,str(root/a['record']['name']),sha)
            pending[ref]=pg
        for pg in groups:dispatch(pg,queue.pop(0))
        while pending:
            ready,_=ray.wait(list(pending),num_returns=1,timeout=30)
            if not ready:continue
            for ref in ready:
                pg=pending.pop(ref);r=ray.get(ref);results.append(r)
                temp=root/'evaluations.json.tmp';temp.write_text(json.dumps(results,indent=2)+'\n');temp.replace(root/'evaluations.json')
                print(json.dumps({'event':'evaluation_complete','name':r['name'],'test':r['test'],'elapsed_seconds':r['elapsed_seconds']}),flush=True)
                if queue:dispatch(pg,queue.pop(0))
                else:remove_placement_group(pg);groups.remove(pg)
    finally:
        for pg in groups:remove_placement_group(pg)
    if len(results)!=len(audits):raise RuntimeError('Incomplete evaluation batch')
    print(json.dumps({'event':'frozen_evaluation_complete','n_runs':len(results),'protocol_sha256':sha}),flush=True)


if __name__=='__main__':main()
