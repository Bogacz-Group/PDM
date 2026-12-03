"""Summarize frozen-protocol test results and prespecified diagnostics.

No hypothesis tests or training occur here. Seeds quantify computational-run
variation conditional on one dataset split, not independent biological samples.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

ORDER=['shallow_all','deep_all','deep_output_only','deep_sparse_fixed_width','deep_sparse_matched_parameters']
LABELS={'shallow_all':'Shallow: all','deep_all':'Deep: all','deep_output_only':'Deep: output only',
        'deep_sparse_fixed_width':'Sparse: fixed width','deep_sparse_matched_parameters':'Sparse: matched count'}
COMPARISONS=[('deep_all','deep_output_only'),('deep_all','shallow_all'),
             ('deep_sparse_fixed_width','deep_all'),('deep_sparse_matched_parameters','deep_all')]


def stats(values):
    return {'n':len(values),'mean':statistics.mean(values) if values else None,
            'sample_sd':statistics.stdev(values) if len(values)>1 else None,
            'min':min(values) if values else None,'max':max(values) if values else None}


def summarize(records,protocol):
    expected={(c['name'],seed) for c in protocol['conditions'] for seed in protocol['seeds']}
    keys=[(r['condition'],r['seed']) for r in records]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate evaluation condition/seed')
    if set(keys)!=expected:raise ValueError('Missing/unexpected frozen evaluation conditions/seeds')
    if len({r['protocol_sha256'] for r in records})!=1:raise ValueError('Mixed frozen protocols')
    for r in records:
        if r['status']!='completed':raise ValueError('Do not silently drop a failed evaluation')
        t=r['test']
        if (type(t.get('n')) is not int or type(t.get('correct')) is not int
                or t['n']!=protocol['official_test_n'] or not 0<=t['correct']<=t['n']
                or type(t.get('accuracy')) not in (int,float) or not math.isfinite(t['accuracy'])
                or not 0<=t['accuracy']<=1 or t['accuracy']!=t['correct']/t['n']):
            raise ValueError('Invalid official test measurement')
    groups=[];pairs=[]
    for seeds,label in [(protocol['seeds'],'all_five_seeds'),([s for s in protocol['seeds'] if s!=0],'four_new_replications')]:
        for condition in ORDER:
            rows=[r for r in records if r['condition']==condition and r['seed'] in seeds]
            groups.append({'population':label,'condition':condition,'seeds':[r['seed'] for r in rows],
                'test_accuracy':stats([r['test']['accuracy'] for r in rows]),
                'selected_validation_accuracy':stats([r['selected_validation_accuracy'] for r in rows]),
                'active_connections':stats([r['counts']['active_connections'] for r in rows]),
                'trainable_connections':stats([r['counts']['trainable_connections'] for r in rows])})
        lookup={(r['condition'],r['seed']):r for r in records}
        for left,right in COMPARISONS:
            raw=[{'seed':s,'left_test_accuracy':lookup[left,s]['test']['accuracy'],
                  'right_test_accuracy':lookup[right,s]['test']['accuracy'],
                  'difference':lookup[left,s]['test']['accuracy']-lookup[right,s]['test']['accuracy']} for s in seeds]
            pairs.append({'population':label,'left':left,'right':right,'raw':raw,
                          'paired_difference':stats([r['difference'] for r in raw])})
    rows=[];diagnostics=[];inference=[];diagnostic_failures=[]
    for r in sorted(records,key=lambda r:(ORDER.index(r['condition']),r['seed'])):
        rows.append({'condition':r['condition'],'seed':r['seed'],'mask_seed':r['mask_seed'],
                     'test_accuracy':r['test']['accuracy'],'test_correct':r['test']['correct'],'test_n':r['test']['n'],
                     'selected_epoch':r['selected_epoch'],'selected_validation_accuracy':r['selected_validation_accuracy'],
                     'active_connections':r['counts']['active_connections'],'trainable_connections':r['counts']['trainable_connections'],
                     'architecture':r['architecture'],'source_checkpoint_sha256':r['source_checkpoint_sha256']})
        d=r['causal_probe']
        if d.get('status','completed')!='completed':
            diagnostic_failures.append({'condition':r['condition'],'seed':r['seed'],'diagnostic':'causal_probe',**d})
        for j,signal in enumerate(d.get('intact_target_sensitivity_rms_by_layer',[])):
            cut=d.get('cut_hidden2_to_hidden1_target_sensitivity_rms_by_layer')
            diagnostics.append({'condition':r['condition'],'seed':r['seed'],'layer':j+1,
                'is_output':j==len(d['intact_target_sensitivity_rms_by_layer'])-1,
                'target_sensitivity_rms':signal,'feedback_cut_target_sensitivity_rms':None if cut is None else cut[j],
                'nudge_minus_free_continuation_rms':d['nudge_minus_equal_length_free_continuation_rms_by_layer'][j],
                'free_continuation_drift_rms':d['equal_length_free_continuation_drift_rms_by_layer'][j],
                'numerical_floor':d['numerical_floor_by_layer'][j],
                'target_sensitivity_to_floor_ratio':d['target_sensitivity_to_numerical_floor_ratio_by_layer'][j],
                'passes_descriptive_10x_floor':d['exceeds_prespecified_10x_floor_by_layer'][j]})
        for steps,value in r['inference_sensitivity'].items():
            if value.get('status','completed')!='completed':
                diagnostic_failures.append({'condition':r['condition'],'seed':r['seed'],'diagnostic':'inference_sensitivity','free_iterations':int(steps),**value})
            inference.append({'condition':r['condition'],'seed':r['seed'],'free_iterations':int(steps),'status':value.get('status','completed'),
                'validation_accuracy':value['validation_accuracy'],'n_validation_examples':value['n_validation_examples'],
                'prediction_disagreement_vs_primary':value['prediction_disagreement_vs_primary'],
                'probe_extra_sweep_rms_by_layer':value['probe_extra_sweep_rms_by_layer']})
    return {'n_runs':len(records),'protocol_sha256':records[0]['protocol_sha256'],
        'interpretation':'Official-test evaluation of a frozen validation-selected protocol. Seed0 was previously exploratory; seeds1-4 are new replications. No test-informed tuning.',
        'uncertainty':'Mean and sample standard deviation across computational seeds. One fixed data split; not biological replication and no default p-values or confidence intervals.',
        'primary_test_inference_iterations':protocol['fixed_hyperparameters']['free_steps'],
        'diagnostic_interpretation':'Feedback-cut intervention tests target influence on activities. The10x numerical-floor screen is descriptive, not statistical significance, convergenceproof, or exactgradient evidence.',
        'runs':rows,'groups':groups,'paired_comparisons':pairs,'causal_diagnostics':diagnostics,'inference_diagnostics':inference,'diagnostic_failures':diagnostic_failures}


def csv_write(path,rows):
    with Path(path).open('w',newline='') as f:
        if not rows:return
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader()
        for row in rows:writer.writerow({k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def plot(summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(13,9),layout='constrained')
    a,b,c,d=axes.flat
    colors=['#0072B2','#009E73','#80A65C','#D55E00','#CC79A7']
    for i,condition in enumerate(ORDER):
        rows=[r for r in summary['runs'] if r['condition']==condition]
        values=[100*r['test_accuracy'] for r in rows];n=len(values)
        offsets=[0] if n==1 else [-.15+.3*j/(n-1) for j in range(n)]
        a.scatter([i+x for x in offsets],values,color=colors[i],s=35)
        a.errorbar(i,statistics.mean(values),yerr=statistics.stdev(values) if n>1 else None,
                   fmt='D',color='black',capsize=4,markersize=5)
    a.set_xticks(range(len(ORDER)),[LABELS[x].replace(': ',':\n') for x in ORDER],rotation=20,ha='right')
    a.set(title='A  Official test: raw seeds and mean ± SD',ylabel='Test accuracy (%)',ylim=(0,100))
    comparisons=[x for x in summary['paired_comparisons'] if x['population']=='all_five_seeds']
    for i,pair in enumerate(comparisons):
        values=[100*x['difference'] for x in pair['raw']];n=len(values)
        offsets=[-.15+.3*j/(n-1) for j in range(n)] if n>1 else [0]
        b.scatter([i+x for x in offsets],values,color=f'C{i}',s=35)
        b.errorbar(i,statistics.mean(values),yerr=statistics.stdev(values) if n>1 else None,fmt='D',color='black',capsize=4,markersize=5)
    b.axhline(0,color='grey',lw=1)
    b.set_xticks(range(len(comparisons)),['Deep all −\noutput only','Deep all −\nshallow','Sparse fixed −\ndense deep','Sparse matched −\ndense deep'],rotation=15,ha='right')
    b.set(title='B  Paired differences at matched seeds',ylabel='Test difference (percentage points)')
    deep=[r for r in summary['causal_diagnostics'] if r['condition']=='deep_all' and not r['is_output']]
    for layer,color in [(1,'#0072B2'),(2,'#009E73')]:
        rows=[r for r in deep if r['layer']==layer]
        c.scatter([r['seed'] for r in rows],[r['target_sensitivity_to_floor_ratio'] for r in rows],color=color,label=f'Hidden layer {layer}',s=40)
    c.axhline(10,color='grey',linestyle='--',label='Prespecified descriptive threshold')
    c.set_yscale('log');c.set(title='C  Target sensitivity relative to numerical floor',xlabel='Seed',ylabel='Signal / max(drift, roundoff floor)');c.set_xticks(sorted({r['seed'] for r in deep}));c.legend(fontsize=8)
    inf=[r for r in summary['inference_diagnostics'] if r['condition']=='deep_all' and r['status']=='completed' and r['prediction_disagreement_vs_primary'] is not None]
    for seed in sorted({r['seed'] for r in inf}):
        rows=sorted([r for r in inf if r['seed']==seed],key=lambda r:r['free_iterations'])
        d.plot([r['free_iterations'] for r in rows],[100*r['prediction_disagreement_vs_primary'] for r in rows],marker='o',label=f'Seed {seed}',lw=1)
    d.set(title='D  Deep model: inference-budget sensitivity',xlabel='Free inference iterations',ylabel='Validation predictions changed from 30 steps (%)')
    complete_longer=[r for r in inf if r['free_iterations']>summary['primary_test_inference_iterations'] and r.get('status','completed')=='completed']
    if complete_longer and len(complete_longer)==2*len({r['seed'] for r in inf}) and all(r['prediction_disagreement_vs_primary']==0 for r in complete_longer):
        d.set_ylim(-.05,1.05);d.set_yticks([0,.5,1.]);d.set_xticks([30,60,120])
        d.text(.04,.55,'All five seeds: 0 of 1,000 validation predictions\nchanged at 60 or 120 iterations.',transform=d.transAxes,fontsize=9)
    d.legend(fontsize=8)
    for ax in axes.flat:ax.grid(axis='y',alpha=.2)
    fig.suptitle('Frozen-protocol CIFAR-10 evaluation: five computational seeds',fontsize=15)
    failure_note=f' Diagnostic failures: {len(summary["diagnostic_failures"])} (retained in summary JSON).'
    fig.supxlabel('Primary test uses 30 iterations and validation-selected epochs; diagnostics do not change test predictions.\nSeed 0 was exploratory; seeds 1–4 are new replications. SD reflects training randomness on one fixed split. No p-values or confidence intervals.'+failure_note,fontsize=8)
    fig.savefig(out/'frozen_test_summary.png',dpi=180);fig.savefig(out/'frozen_test_summary.pdf');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--evaluations',required=True);p.add_argument('--protocol',required=True);p.add_argument('--outdir',required=True)
    args=p.parse_args();raw=Path(args.protocol).read_bytes();protocol=json.loads(raw);records=json.loads(Path(args.evaluations).read_text())
    digest=hashlib.sha256(raw).hexdigest()
    if any(r['protocol_sha256']!=digest for r in records):raise ValueError('Evaluation protocol hash mismatch')
    summary=summarize(records,protocol);out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    csv_write(out/'test_runs.csv',summary['runs'])
    groups=[]
    for g in summary['groups']:
        row={k:g[k] for k in ['population','condition','seeds']}
        for field in ['test_accuracy','selected_validation_accuracy','active_connections','trainable_connections']:
            for stat,value in g[field].items():row[field+'_'+stat]=value
        groups.append(row)
    csv_write(out/'test_groups.csv',groups)
    pairs=[]
    for p in summary['paired_comparisons']:
        for row in p['raw']:pairs.append({'population':p['population'],'left':p['left'],'right':p['right'],**row})
    csv_write(out/'paired_test_differences.csv',pairs)
    csv_write(out/'causal_diagnostics.csv',summary['causal_diagnostics'])
    csv_write(out/'inference_diagnostics.csv',summary['inference_diagnostics'])
    plot(summary,out)
    print(json.dumps({'n_runs':summary['n_runs'],'outdir':str(out),'protocol_sha256':digest}))


if __name__=='__main__':main()
