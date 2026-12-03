"""Reproducible CIFAR-10 runs for R3.3 and R1.4; orchestration uses native Ray.

This file has no scheduler or cluster discovery. Call train_run from a
Ray task with resources declared by its driver. Output paths must be writable
and shared by the workers in a multi-node execution. Epoch/seed results are exploratory until a
validation-selected configuration is evaluated on the untouched official test.
"""
from __future__ import annotations
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import tarfile
import time
import numpy as np
import torch
from model import RevisionPDM

SOURCE_COMMIT='ccba6d82683220ce580ab37b93c18eb63d3a5014'
CIFAR_MD5='c58f30108f718f92721af3b95e74349a'
DEFAULTS={
    'hidden_sizes':[128,128], 'seed':0, 'mask_seed':1000, 'split_seed':0,
    'density':1., 'learning':'all', 'clamp':'weak', 'beta':.0025,
    'sparse_rescale':False, 'epochs':2, 'train_size':5000, 'val_size':1000,
    'batch_size':20, 'eval_batch_size':200, 'free_steps':30, 'nudged_steps':10,
    'neural_lr':None, 'lr_scale':1., 'ff_lr':None, 'fb_lr':None,
    'device':'cuda', 'threads':2, 'evaluate_test':False, 'resume':False,
    'finite_check_every':100, 'progress_every':100,
}


def _atomic_json(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def _atomic_torch_save(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    torch.save(data,tmp)
    tmp.replace(path)


def _snapshot_model(model):
    # Detach a best-epoch snapshot from the tensors that future updates mutate.
    return {key:[None if x is None else x.detach().cpu().clone() for x in value]
            for key,value in model.state_dict().items()}


def _validate_best(snapshot,best_epoch,best_accuracy,history):
    if snapshot['epoch']!=best_epoch or snapshot['validation_accuracy']!=best_accuracy:
        raise ValueError('Best checkpoint epoch/accuracy disagrees with committed latest checkpoint')
    records=[r for r in history if r['epoch']==best_epoch]
    if len(records)!=1 or records[0]['validation']['accuracy']!=best_accuracy:
        raise ValueError('Best checkpoint epoch/accuracy disagrees with committed validation history')
    if not snapshot.get('model'):
        raise ValueError('Best checkpoint is missing its model tensors')


def _batch_dict(raw):
    d=pickle.loads(raw,encoding='bytes')
    return np.asarray(d[b'data'],dtype=np.uint8), np.asarray(d[b'labels'],dtype=np.int64)


def load_cifar(data_path,*,include_test=False):
    """Read the checksum-verified official archive or an already verified copy.

    The extracted-directory option is intended for a driver that has verified the
    official archive before extraction. Only training batches are read for pilot
    or validation work; test_batch is opened only on explicit final evaluation.
    """
    p=Path(data_path)
    if p.is_file() and p.name.endswith('.npz'):
        with np.load(p,allow_pickle=False) as z:
            tr=(z['train_data'],z['train_labels'])
            te=(z['test_data'],z['test_labels']) if include_test else None
        return tr,te
    names=[f'data_batch_{j}' for j in range(1,6)]
    if p.is_file():
        raw=p.read_bytes()
        if hashlib.md5(raw).hexdigest()!=CIFAR_MD5:
            raise ValueError('Official CIFAR-10 archive checksum does not match')
        with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as tf:
            read=lambda n:tf.extractfile('cifar-10-batches-py/'+n).read()
            train=[_batch_dict(read(n)) for n in names]
            test=_batch_dict(read('test_batch')) if include_test else None
    else:
        if not (p/'data_batch_1').is_file(): p=p/'cifar-10-batches-py'
        train=[_batch_dict((p/n).read_bytes()) for n in names]
        test=_batch_dict((p/'test_batch').read_bytes()) if include_test else None
    return (np.concatenate([x for x,y in train]),np.concatenate([y for x,y in train])),test


def normalize_batch(data,indices,device):
    # Match torchvision ToTensor + channelwise Normalize in published scripts.
    # CIFAR's flattened storage is channel-major: R[1024], G[1024], B[1024].
    x=torch.as_tensor(data[indices],device=device).float().reshape(-1,3,1024)/255.
    mean=torch.tensor([.4914,.4822,.4465],device=device).reshape(1,3,1)
    std=torch.tensor([3*.2023,3*.1994,3*.2010],device=device).reshape(1,3,1)
    return ((x-mean)/std).reshape(-1,3072).T.contiguous()


def _finite(model,states=()):
    tensors=model.ff+model.fb[1:]+list(states)
    return all(torch.isfinite(w).all().item() for w in tensors)


@torch.no_grad()
def evaluate(model,data,labels,indices,config):
    correct=0
    for start in range(0,len(indices),config['eval_batch_size']):
        ix=indices[start:start+config['eval_batch_size']]
        x=normalize_batch(data,ix,model.device)
        states=model.relax(x,model.initial_states(x.shape[1]),steps=config['free_steps'],neural_lr=config['neural_lr'])
        if not torch.isfinite(states[-1]).all().item():
            raise FloatingPointError('Non-finite evaluation activity')
        pred=states[-1].argmax(dim=0).cpu().numpy()
        correct+=int(np.sum(pred==labels[ix]))
    return {'accuracy':correct/len(indices),'correct':correct,'n':len(indices)}


def train_run(config,outdir,data_path):
    """Run one seed/configuration; returns small JSON-compatible measurements.

    Paired all/output_only runs share seeds, masks, split and minibatch order.
    Frozen feedback remains in the activity dynamics: 'output_only' means only
    output *weights* learn, not that hidden activities cannot change through
    recurrence. This distinction is retained in every result.
    """
    unknown=set(config)-set(DEFAULTS)
    if unknown: raise ValueError(f'Unknown configuration fields: {sorted(unknown)}')
    cfg={**DEFAULTS,**config}
    if not 0<cfg['train_size']<=45000 or not 0<cfg['val_size']<=5000:
        raise ValueError('train_size<=45000 and val_size<=5000 required')
    if cfg['epochs']<1 or cfg['batch_size']<1 or min(cfg['free_steps'],cfg['nudged_steps'])<1:
        raise ValueError('Positive epochs, batch size and phase lengths required')
    torch.set_num_threads(cfg['threads'])
    torch.use_deterministic_algorithms(True)
    # Disable reduced-precision TF32 to make numerical comparisons interpretable.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    device=torch.device(cfg['device'])
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    start_time=time.monotonic()
    (data,labels),test=load_cifar(data_path,include_test=cfg['evaluate_test'])
    if data.shape!=(50000,3072) or labels.shape!=(50000,):
        raise ValueError('Expected official CIFAR-10 training arrays (50000,3072)')
    split=torch.randperm(50000,generator=torch.Generator().manual_seed(cfg['split_seed'])).numpy()
    train_ix=split[:45000][:cfg['train_size']]
    val_ix=split[45000:][:cfg['val_size']]
    assert not np.intersect1d(train_ix,val_ix).size
    model=RevisionPDM([3072]+list(cfg['hidden_sizes'])+[10],seed=cfg['seed'],mask_seed=cfg['mask_seed'],
                      density=cfg['density'],learning=cfg['learning'],clamp=cfg['clamp'],beta=cfg['beta'],
                      device=device,sparse_rescale=cfg['sparse_rescale'])
    initial_ff=[w.detach().cpu().clone() for w in model.ff]
    initial_fb=[w.detach().cpu().clone() for w in model.fb[1:]]
    depth=len(model.ff)
    ff_base=([.006]*(depth-1)+[.003]) if cfg['clamp']=='weak' else ([.045]*(depth-1)+[.022])
    fb_base=[0.]+[.003 if cfg['clamp']=='weak' else .015]*(depth-1)
    ff_lr=[x*cfg['lr_scale'] for x in (ff_base if cfg['ff_lr'] is None else cfg['ff_lr'])]
    fb_lr=[x*cfg['lr_scale'] for x in (fb_base if cfg['fb_lr'] is None else cfg['fb_lr'])]
    fingerprint_cfg={k:v for k,v in cfg.items() if k not in {'epochs','resume','evaluate_test','progress_every','finite_check_every'}}
    fingerprint=hashlib.sha256(json.dumps(fingerprint_cfg,sort_keys=True).encode()).hexdigest()
    metadata={'source_commit':SOURCE_COMMIT,'config':cfg,'fingerprint':fingerprint,'architecture':model.architecture,
              'counts':model.counts(),'train_indices_sha256':hashlib.sha256(train_ix.tobytes()).hexdigest(),
              'validation_indices_sha256':hashlib.sha256(val_ix.tobytes()).hexdigest(),
              'train_class_counts':np.bincount(labels[train_ix],minlength=10).tolist(),
              'validation_class_counts':np.bincount(labels[val_ix],minlength=10).tolist(),
              'torch_version':torch.__version__,'numpy_version':np.__version__,
              'training_ff_lr_start':ff_lr,'training_fb_lr_start':fb_lr,
              'test_used_for_selection':False,'test_loaded':cfg['evaluate_test'],
              'output_only_definition':'Only the last forward weight matrix learns; all other forward and feedback weights stay fixed. Hidden activities still participate in recurrent inference.',
              'sparse_definition':'Independent fixed Bernoulli masks on all used forward and feedback matrices; feedback to fixed input is unused and excluded.',
              'initialization':'CPU Xavier initialization with legacy RNG consumption, then device transfer. Sparse rescaling only if explicitly enabled.',
              'evaluation_batch_size_note':'Different batch sizes only change batching at inference, whose equations are independent across examples.'}
    history=[];best_acc=-1.;best_epoch=-1;start_epoch=0;best_snapshot=None
    latest=out/'latest.pt';best=out/'best.pt'
    # Guard all existing run artifacts BEFORE replacing metadata. Rejected
    # resumes must leave the recorded configuration and checkpoints unchanged.
    if cfg['resume']:
        if not latest.exists():
            raise FileNotFoundError('resume=true requires a committed latest.pt; use a fresh run directory to restart')
        checkpoint=torch.load(latest,map_location='cpu',weights_only=False)
        if checkpoint['fingerprint']!=fingerprint: raise ValueError('Checkpoint configuration mismatch')
        history=checkpoint['history'];best_acc=checkpoint['best_accuracy'];best_epoch=checkpoint['best_epoch']
        start_epoch=checkpoint['epoch']+1
        if cfg['epochs']<start_epoch:
            raise ValueError('Requested epoch count is earlier than the committed checkpoint')
        best_snapshot=checkpoint.get('best_snapshot')
        if best_snapshot is None:
            # Compatibility with the initial pilot format is strict: its best
            # file must match latest metadata. An inconsistent legacy pair cannot
            # be reconstructed safely, so reject it without altering any file.
            if not best.exists():
                raise ValueError('Legacy checkpoint has no embedded best snapshot and best.pt is missing')
            best_snapshot=torch.load(best,map_location='cpu',weights_only=False)
        _validate_best(best_snapshot,best_epoch,best_acc,history)
        model.load_state_dict(checkpoint['model'])
    elif any((out/name).exists() for name in ['latest.pt','best.pt','metadata.json','history.json','result.json']):
        raise FileExistsError('Output already contains run artifacts; use resume=true with a checkpoint or a fresh run directory')
    # All guards have passed. latest.pt is the transaction's source of truth;
    # repairing a missing, corrupt or ahead-of-latest best.pt is now safe.
    if best_snapshot is not None:
        _atomic_torch_save(best,best_snapshot)
    _atomic_json(out/'metadata.json',metadata)
    probe_ix=train_ix[:min(20,len(train_ix))]
    probe_x=normalize_batch(data,probe_ix,device)
    probe_y=torch.nn.functional.one_hot(torch.as_tensor(labels[probe_ix],device=device),10).float().T
    try:
        if not history:
            initial=evaluate(model,data,labels,val_ix,cfg)
            history.append({'epoch':0,'validation':initial,'elapsed_seconds':time.monotonic()-start_time})
            _atomic_json(out/'history.json',history)
        for epoch in range(start_epoch,cfg['epochs']):
            epoch_start=time.monotonic()
            # Epoch-specific local generator permits exact minibatch-order resume
            # and pairs the control conditions independently of model RNG use.
            order=np.random.default_rng(cfg['seed']+1000003*epoch).permutation(train_ix)
            for batch_index,start in enumerate(range(0,len(order),cfg['batch_size'])):
                ix=order[start:start+cfg['batch_size']]
                x=normalize_batch(data,ix,device)
                y=torch.nn.functional.one_hot(torch.as_tensor(labels[ix],device=device),10).float().T
                free,nudged=model.train_batch(x,y,epoch=epoch,ff_lr=ff_lr,fb_lr=fb_lr,
                    neural_lr=cfg['neural_lr'],free_steps=cfg['free_steps'],nudged_steps=cfg['nudged_steps'])
                if batch_index%cfg['finite_check_every']==0 and not _finite(model,nudged):
                    raise FloatingPointError(f'Non-finite state at epoch {epoch+1}, batch {batch_index}')
                if batch_index%cfg['progress_every']==0:
                    print(json.dumps({'event':'batch','epoch':epoch+1,'batch':batch_index,
                        'total_batches':int(np.ceil(len(order)/cfg['batch_size'])),
                        'elapsed_seconds':round(time.monotonic()-start_time,2)}),flush=True)
            if not _finite(model,nudged): raise FloatingPointError(f'Non-finite state after epoch {epoch+1}')
            val=evaluate(model,data,labels,val_ix,cfg)
            train=evaluate(model,data,labels,train_ix,cfg)
            diag=model.diagnostics(probe_x,probe_y,free_steps=cfg['free_steps'],nudged_steps=cfg['nudged_steps'],neural_lr=cfg['neural_lr'])
            changes={'forward_l2_from_initial':[(w.detach().cpu()-w0).norm().item() for w,w0 in zip(model.ff,initial_ff)],
                     'feedback_l2_from_initial':[(w.detach().cpu()-w0).norm().item() for w,w0 in zip(model.fb[1:],initial_fb)]}
            if cfg['learning']=='output_only':
                if any(changes['forward_l2_from_initial'][:-1]+changes['feedback_l2_from_initial']):
                    raise AssertionError('A non-output weight changed in output-only control')
            record={'epoch':epoch+1,'train':train,'validation':val,'diagnostics':diag,'weight_changes':changes,
                    'epoch_seconds':time.monotonic()-epoch_start,'elapsed_seconds':time.monotonic()-start_time}
            history.append(record)
            if val['accuracy']>best_acc:
                best_acc=val['accuracy'];best_epoch=epoch+1
                best_snapshot={'model':_snapshot_model(model),'epoch':best_epoch,'validation_accuracy':best_acc}
            _validate_best(best_snapshot,best_epoch,best_acc,history)
            checkpoint={'checkpoint_version':2,'fingerprint':fingerprint,'model':model.state_dict(),
                        'epoch':epoch,'history':history,'best_accuracy':best_acc,'best_epoch':best_epoch,
                        'best_snapshot':best_snapshot}
            # Atomic latest replacement commits both the current and selected
            # best states together. best.pt/history.json are recoverable views;
            # interruption between replacements cannot select the wrong epoch.
            _atomic_torch_save(latest,checkpoint)
            _atomic_torch_save(best,best_snapshot)
            _atomic_json(out/'history.json',history)
            print(json.dumps({'event':'epoch',**record}),flush=True)
        result={**metadata,'status':'completed','history':history,'best_validation_accuracy':best_acc,
                'best_epoch':best_epoch,'elapsed_seconds':time.monotonic()-start_time}
        if cfg['evaluate_test']:
            # Explicit final reporting mode: select using validation only, then
            # evaluate official test ONCE using the selected epoch's weights.
            _validate_best(best_snapshot,best_epoch,best_acc,history)
            model.load_state_dict(best_snapshot['model'])
            td,tl=test
            result['test']=evaluate(model,td,tl,np.arange(len(tl)),cfg)
        _atomic_json(out/'result.json',result)
        return result
    except FloatingPointError as e:
        result={**metadata,'status':'diverged','error':str(e),'history':history,
                'elapsed_seconds':time.monotonic()-start_time}
        _atomic_json(out/'result.json',result)
        return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--outdir',required=True)
    parser.add_argument('--data',required=True)
    args=parser.parse_args()
    result=train_run(json.loads(Path(args.config).read_text()),args.outdir,args.data)
    print(json.dumps({k:result[k] for k in ['status','best_validation_accuracy','best_epoch'] if k in result}))
