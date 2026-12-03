"""Small protocol-gate and causal-intervention checks; no real data or training."""
import copy
import json
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from frozen_evaluation import validate_records,causal_probe
from model import RevisionPDM


def run():
    torch.set_num_threads(1)
    protocol=json.loads((Path(__file__).parent/'protocols'/'revision_20261203.json').read_text())
    h=protocol['fixed_hyperparameters'];records=[]
    for condition in protocol['conditions']:
        for seed in protocol['seeds']:
            cfg={'clamp':h['clamp'],'beta':h['beta'],'neural_lr':h['neural_lr'],
                 'free_steps':h['free_steps'],'nudged_steps':h['nudged_steps'],
                 'epochs':h['epochs'],'batch_size':h['batch_size'],'lr_scale':h['weight_lr_scale'],
                 'sparse_rescale':h['sparse_rescale'],'split_seed':protocol['split_seed'],
                 'train_size':protocol['train_n'],'val_size':protocol['validation_n'],
                 'mask_seed':seed+1000,'seed':seed,'evaluate_test':False,
                 **{k:condition[k] for k in ['hidden_sizes','learning','density']}}
            records.append({'condition':condition['name'],'config':cfg,'status':'completed',
                'history':[{'epoch':e,'validation':{'accuracy':.1+e*.01}} for e in range(16)],
                'best_epoch':15,'best_validation_accuracy':.25,'test_loaded':False,
                'train_indices_sha256':'fixture_train','validation_indices_sha256':'fixture_val'})
    assert len(validate_records(records,protocol))==25
    bads=[records[:-1],records+[records[0]]]
    for key,value in [('neural_lr',.6),('evaluate_test',True)]:
        r=copy.deepcopy(records);r[0]['config'][key]=value;bads.append(r)
    r=copy.deepcopy(records);r[0]['best_epoch']=14;bads.append(r)
    for bad in bads:
        try:validate_records(bad,protocol)
        except ValueError:pass
        else:raise AssertionError('A frozen protocol violation was accepted')
    m=RevisionPDM([2,3,3,2],seed=4)
    for w in m.ff+m.fb[1:]:w.abs_().mul_(.2)
    old=[w.clone() for w in m.ff+m.fb[1:]]
    x=torch.ones(2,2);y=torch.eye(2)
    result=causal_probe(m,x,y,{'free_steps':30,'nudged_steps':10,'neural_lr':1.0})
    assert result['intact_target_sensitivity_rms_by_layer'][0]>0
    assert result['cut_hidden2_to_hidden1_target_sensitivity_rms_by_layer'][0]==0
    assert all(torch.equal(a,b) for a,b in zip(old,m.ff+m.fb[1:]))
    assert len(result['equal_length_free_continuation_drift_rms_by_layer'])==3
    assert len(result['target_sensitivity_to_numerical_floor_ratio_by_layer'])==3
    print('PASS complete25-run gate; missing/duplicate/changed/test-contaminated records rejected')
    print('PASS target-pathway intervention removes first-hidden sensitivity exactly and restores all weights')
    return result



def test_summary_bounds():
    from summarize_frozen import summarize
    protocol=json.loads((Path(__file__).parent/'protocols'/'revision_20261203.json').read_text())
    records=[]
    for condition in protocol['conditions']:
        for seed in protocol['seeds']:
            correct=4000+seed if condition['name']=='deep_all' else 3000+seed
            records.append({'condition':condition['name'],'seed':seed,'mask_seed':seed+1000,'status':'completed',
                'protocol_sha256':'synthetic','test':{'n':10000,'correct':correct,'accuracy':correct/10000},
                'selected_validation_accuracy':.4,'counts':{'active_connections':10,'trainable_connections':10},
                'selected_epoch':15,'architecture':[2,3,3,2],'source_checkpoint_sha256':'synthetic',
                'causal_probe':{'intact_target_sensitivity_rms_by_layer':[1e-4,2e-4,3e-4],
                    'cut_hidden2_to_hidden1_target_sensitivity_rms_by_layer':[0.,1e-4,2e-4],
                    'nudge_minus_equal_length_free_continuation_rms_by_layer':[1e-4,2e-4,3e-4],
                    'equal_length_free_continuation_drift_rms_by_layer':[1e-6]*3,'numerical_floor_by_layer':[1e-6]*3,
                    'target_sensitivity_to_numerical_floor_ratio_by_layer':[100,200,300],
                    'exceeds_prespecified_10x_floor_by_layer':[True]*3},
                'inference_sensitivity':{'30':{'validation_accuracy':.4,'n_validation_examples':1000,
                    'prediction_disagreement_vs_primary':0.,'probe_extra_sweep_rms_by_layer':[1e-6]*3}}})
    summary=summarize(records,protocol)
    assert summary['n_runs']==25 and len(summary['groups'])==10
    assert [g['test_accuracy']['n'] for g in summary['groups']]==[5]*5+[4]*5
    contrast=summary['paired_comparisons'][0]
    assert abs(contrast['paired_difference']['mean']-.1)<1e-12
    badvalues=[{'n':10000,'correct':11000,'accuracy':1.1},
               {'n':10000,'correct':True,'accuracy':.0001},
               {'n':10000,'correct':4000.,'accuracy':.4},
               {'n':10000,'correct':4000,'accuracy':float('nan')}]
    for value in badvalues:
        bad=copy.deepcopy(records);bad[0]['test']=value
        try:summarize(bad,protocol)
        except ValueError:pass
        else:raise AssertionError('Malformed official test measurement accepted')
    failed=copy.deepcopy(records)
    failed[0]['causal_probe']={'status':'nonfinite','error':'synthetic robustness failure','n_examples':20}
    failed[0]['inference_sensitivity']['30']={'status':'nonfinite','error':'synthetic robustness failure',
        'n_validation_examples':1000,'validation_accuracy':None,'prediction_disagreement_vs_primary':None,
        'probe_extra_sweep_rms_by_layer':None}
    kept=summarize(failed,protocol)
    assert kept['n_runs']==25 and len(kept['diagnostic_failures'])==2
    assert kept['runs'][0]['test_accuracy']==summary['runs'][0]['test_accuracy']
    print('PASS frozen summary seed accounting, paired differences, invalid accuracy rejection and retained diagnostic failures')

if __name__=='__main__':
    run()
    test_summary_bounds()
