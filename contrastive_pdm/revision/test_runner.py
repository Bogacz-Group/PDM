"""Tiny runner-control checks with synthetic data; not a scientific experiment."""
from pathlib import Path
import json
import sys
import tempfile
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import train


def run_test(work_dir):
    # Broadcasted uint8 input satisfies loader dimensions without allocating a
    # real CIFAR-sized fixture. It is used only to exercise checkpoint control.
    data=np.broadcast_to(np.arange(3072,dtype=np.uint8),(50000,3072))
    labels=np.arange(50000)%10
    original=train.load_cifar
    test_data=data[:20];test_labels=labels[:20]
    train.load_cifar=lambda *args,**kwargs:((data,labels),(test_data,test_labels) if kwargs.get('include_test') else None)
    root=Path(work_dir);root.mkdir(parents=True,exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='runner-check-',dir=root))
    cfg={'hidden_sizes':[3,3],'seed':17,'device':'cpu','threads':1,'train_size':20,
         'val_size':10,'epochs':1,'free_steps':2,'nudged_steps':2,'learning':'output_only'}
    try:
        one=train.train_run(cfg,work/'resume','unused')
        two=train.train_run({**cfg,'epochs':2,'resume':True},work/'resume','unused')
        both=train.train_run({**cfg,'epochs':2},work/'continuous','unused')
        assert one['status']==two['status']==both['status']=='completed'
        a=torch.load(work/'resume'/'latest.pt',weights_only=False)
        b=torch.load(work/'continuous'/'latest.pt',weights_only=False)
        for x,y in zip(a['model']['ff'],b['model']['ff']):assert torch.equal(x,y)
        assert two['best_validation_accuracy']==both['best_validation_accuracy']
        assert not two['test_loaded'] and 'test' not in two
        assert two['train_indices_sha256']==both['train_indices_sha256']
        changes=two['history'][-1]['weight_changes']
        assert not any(changes['forward_l2_from_initial'][:-1]+changes['feedback_l2_from_initial'])
        print('PASS exact resumed vs uninterrupted tiny runner; test remains unopened; frozen matrices exact')

        # A mistaken resume/configuration must not rewrite the scientific record.
        meta_path=work/'resume'/'metadata.json'
        previous_metadata=meta_path.read_bytes()
        previous_latest=(work/'resume'/'latest.pt').read_bytes()
        for invalid,exception in [({**cfg,'epochs':2,'seed':18,'resume':True},ValueError),
                                  ({**cfg,'epochs':2},FileExistsError)]:
            try:train.train_run(invalid,work/'resume','unused')
            except exception:pass
            else:raise AssertionError('Expected rejected existing-run operation')
            assert meta_path.read_bytes()==previous_metadata
            assert (work/'resume'/'latest.pt').read_bytes()==previous_latest
        try:train.train_run({**cfg,'resume':True},work/'missing','unused')
        except FileNotFoundError:pass
        else:raise AssertionError('Missing checkpoint must not silently restart')
        assert not (work/'missing'/'metadata.json').exists()
        print('PASS rejected resumes preserve metadata/checkpoint; missing checkpoint does not restart')

        # Damage the derived best artifact: latest still contains the committed
        # best tensor snapshot and must reconstruct an exactly matching file.
        best_path=work/'resume'/'best.pt'
        for corruption in ['truncated','ahead']:
            if corruption=='truncated':best_path.write_bytes(b'interrupted checkpoint')
            else:
                bad={'model':a['model'],'epoch':999,'validation_accuracy':1.0}
                torch.save(bad,best_path)
            repaired=train.train_run({**cfg,'epochs':2,'resume':True},work/'resume','unused')
            recovered=torch.load(best_path,weights_only=False)
            assert recovered['epoch']==a['best_epoch']
            assert recovered['validation_accuracy']==a['best_accuracy']
            for x,y in zip(recovered['model']['ff'],a['best_snapshot']['model']['ff']):
                assert torch.equal(x,y)
        print('PASS truncated and ahead-of-latest best artifacts recover from committed snapshot')
        assert not torch.equal(a['model']['ff'][-1],a['best_snapshot']['model']['ff'][-1])
        evaluation=train.evaluate
        inspected=[False]
        def inspect_final_model(model,eval_data,*args,**kwargs):
            if eval_data is test_data:
                inspected[0]=True
                for x,y in zip(model.ff,a['best_snapshot']['model']['ff']):assert torch.equal(x.cpu(),y)
            return evaluation(model,eval_data,*args,**kwargs)
        train.evaluate=inspect_final_model
        try:
            final=train.train_run({**cfg,'epochs':2,'resume':True,'evaluate_test':True},work/'resume','unused')
        finally:train.evaluate=evaluation
        assert inspected[0] and final['test']['n']==20
        assert final['best_epoch']==a['best_epoch']
        print('PASS final test uses the committed best-epoch tensors, not latest-epoch tensors')

        # Inject a filesystem failure exactly between latest and best writes.
        # Resume must continue epoch 2 with the committed epoch-1 state, rather
        # than resetting or trusting a partially published best checkpoint.
        save=train._atomic_torch_save
        armed=[True]
        def fail_best_once(path,obj):
            if Path(path).name=='best.pt' and armed[0]:
                armed[0]=False
                raise OSError('simulated interruption after latest commit')
            return save(path,obj)
        train._atomic_torch_save=fail_best_once
        try:
            try:train.train_run(cfg,work/'interrupted','unused')
            except OSError:pass
            else:raise AssertionError('Expected injected interruption')
        finally:train._atomic_torch_save=save
        assert (work/'interrupted'/'latest.pt').exists()
        assert not (work/'interrupted'/'best.pt').exists()
        recovered=train.train_run({**cfg,'epochs':2,'resume':True},work/'interrupted','unused')
        recovered_latest=torch.load(work/'interrupted'/'latest.pt',weights_only=False)
        for x,y in zip(recovered_latest['model']['ff'],b['model']['ff']):assert torch.equal(x,y)
        assert recovered['best_epoch']==both['best_epoch']
        assert recovered['best_validation_accuracy']==both['best_validation_accuracy']
        print('PASS interrupted latest/best publication resumes exactly without changing epoch selection')
        return {'status':'passed','workdir':str(work)}
    finally:train.load_cifar=original

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--work-dir',required=True)
    print(json.dumps(run_test(p.parse_args().work_dir)))
