"""Summarize registered Ray results without running or selecting experiments.

Usage: python summarize.py results.json [more_results.json ...] --outdir summary
Failed/diverged runs remain explicit and never enter accuracy summaries. Standard
error or confidence intervals are not inferred from one seed or digitized points.
"""
from __future__ import annotations
import argparse
import copy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

ORDER=['shallow_all','shallow_output_only','deep_all','deep_output_only',
       'deep_sparse_fixed_width','deep_sparse_matched_parameters']
LABELS={'shallow_all':'Shallow: all weights','shallow_output_only':'Shallow: output only',
        'deep_all':'Deep: all weights','deep_output_only':'Deep: output only',
        'deep_sparse_fixed_width':'Deep sparse: fixed width',
        'deep_sparse_matched_parameters':'Deep sparse: matched count'}
# Execution-only fields do not define scientific conditions or replication.
EXECUTION_FIELDS={'seed','mask_seed','device','threads','resume','progress_every','finite_check_every'}
# These are the intended experimental axes in a common six-condition figure.
AXIS_FIELDS={'hidden_sizes','learning','density'}


def _hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()[:12]


def _stats(values):
    return {'n':len(values),'mean':statistics.mean(values) if values else None,
            'sample_sd':statistics.stdev(values) if len(values)>1 else None,
            'min':min(values) if values else None,'max':max(values) if values else None}


def _number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _validate_accuracy(value):
    if not _number(value) or not 0<=value<=1:
        raise ValueError('Accuracy must be a finite fraction in [0,1]')
    return float(value)


def _keys(record):
    cfg=record.get('config',{})
    science={k:v for k,v in cfg.items() if k not in EXECUTION_FIELDS}
    source=record.get('source_commit','unrecorded')
    group={'condition':record.get('condition','unrecorded'),'config':science,'source_commit':source}
    cohort={'config':{k:v for k,v in science.items() if k not in AXIS_FIELDS},'source_commit':source}
    pair={'config':{k:v for k,v in science.items() if k!='learning'},'source_commit':source,
          'seed':cfg.get('seed'),'mask_seed':cfg.get('mask_seed')}
    return _hash(group),_hash(cohort),_hash(pair),science


def summarize_records(records):
    """Return a serializable audit and groups, preserving raw run measurements."""
    rows=[];good=[];failures=[];invalid=[];warnings=[]
    for position,record in enumerate(records):
        cfg=record.get('config',{})
        group,cohort,pair,science=_keys(record)
        row={'name':record.get('name',f'run_{position}'),'condition':record.get('condition','unrecorded'),
             'status':record.get('status','missing'),'seed':cfg.get('seed'),'mask_seed':cfg.get('mask_seed'),
             'source_commit':record.get('source_commit'),'group_id':group,'cohort_id':cohort,
             'architecture':record.get('architecture',[3072]+cfg.get('hidden_sizes',[])+[10]),
             'density':cfg.get('density'),'learning':cfg.get('learning'),
             'aggregation_eligible':False,'elapsed_seconds':record.get('elapsed_seconds'),
             'error':record.get('error'),'config':cfg}
        rows.append(row)
        if row['status']!='completed':
            row['recorded_epochs']=max([h.get('epoch',0) for h in record.get('history',[])],default=0)
            failures.append({k:row[k] for k in ['name','condition','status','recorded_epochs','error']})
            continue
        try:
            history=record.get('history',[])
            epochs=[h['epoch'] for h in history]
            if len(set(epochs))!=len(epochs): raise ValueError('Duplicate history epochs')
            trained=sorted([h for h in history if h['epoch']>0],key=lambda h:h['epoch'])
            if not trained: raise ValueError('Completed run has no trained-epoch validation history')
            if trained[-1]['epoch']!=cfg.get('epochs'):
                raise ValueError('Final recorded epoch does not match requested completed run')
            curve=[{'epoch':h['epoch'],'validation_accuracy':_validate_accuracy(h['validation']['accuracy'])}
                   for h in sorted(history,key=lambda h:h['epoch'])]
            final=_validate_accuracy(trained[-1]['validation']['accuracy'])
            best=_validate_accuracy(record['best_validation_accuracy'])
            actual_best=max(_validate_accuracy(h['validation']['accuracy']) for h in trained)
            best_matches=[h for h in trained if h['epoch']==record['best_epoch']]
            if abs(best-actual_best)>1e-12 or len(best_matches)!=1 or abs(best_matches[0]['validation']['accuracy']-best)>1e-12:
                raise ValueError('Best validation summary disagrees with trained-epoch history')
            counts=record['counts']
            for key in ['active_connections','trainable_connections','dense_connections']:
                if not isinstance(counts.get(key),int) or counts[key]<0:
                    raise ValueError(f'Missing/invalid actual parameter count: {key}')
            if counts['trainable_connections']>counts['active_connections'] or counts['active_connections']>counts['dense_connections']:
                raise ValueError('Parameter counts have inconsistent ordering')
            row.update({'aggregation_eligible':True,'final_epoch':trained[-1]['epoch'],
                        'final_validation_accuracy':final,'best_validation_accuracy':best,
                        'best_epoch':record['best_epoch'],
                        'final_train_accuracy':_validate_accuracy(trained[-1]['train']['accuracy']) if 'train' in trained[-1] else None,
                        'active_connections':counts['active_connections'],'trainable_connections':counts['trainable_connections'],
                        'dense_connections':counts['dense_connections'],'curve':curve})
            good.append({'row':row,'record':record,'group':group,'cohort':cohort,'pair':pair,'science':science})
        except (KeyError,TypeError,ValueError) as exc:
            row['aggregation_eligible']=False;row['validation_error']=str(exc)
            invalid.append({'name':row['name'],'error':str(exc)})
    # Same condition + seed + mask is not an additional independent replicate.
    # Do not silently choose among two outputs from an interrupted/repeated run.
    replica_buckets={}
    for item in good:
        key=(item['group'],item['row']['seed'],item['row']['mask_seed'])
        replica_buckets.setdefault(key,[]).append(item)
    duplicates=[]
    for bucket in replica_buckets.values():
        if len(bucket)>1:
            names=[x['row']['name'] for x in bucket]
            duplicates.append({'names':names,'action':'All ambiguous duplicate replicas excluded from aggregates'})
            for item in bucket:
                item['row']['aggregation_eligible']=False
                item['row']['validation_error']='Duplicate condition/seed/mask record'
    good=[x for x in good if x['row']['aggregation_eligible']]
    grouped={}
    for item in good:grouped.setdefault(item['group'],[]).append(item)
    groups=[]
    for group_id,items in grouped.items():
        r=items[0]['row']
        entry={'group_id':group_id,'cohort_id':items[0]['cohort'],'condition':r['condition'],
               'config_without_seed':items[0]['science'],'n_runs':len(items),
               'seeds':[x['row']['seed'] for x in items],'mask_seeds':[x['row']['mask_seed'] for x in items],
               'n_distinct_seeds':len({x['row']['seed'] for x in items}),
               'run_names':[x['row']['name'] for x in items],
               'final_validation':_stats([x['row']['final_validation_accuracy'] for x in items]),
               'best_validation':_stats([x['row']['best_validation_accuracy'] for x in items]),
               'active_connections':_stats([x['row']['active_connections'] for x in items]),
               'trainable_connections':_stats([x['row']['trainable_connections'] for x in items]),
               'dense_connections':_stats([x['row']['dense_connections'] for x in items])}
        epoch_values={}
        for item in items:
            for h in item['row']['curve']:
                epoch_values.setdefault(h['epoch'],[]).append(h['validation_accuracy'])
        entry['learning_curve']=[{'epoch':e,**_stats(v)} for e,v in sorted(epoch_values.items())]
        groups.append(entry)
    groups.sort(key=lambda x:(x['cohort_id'],ORDER.index(x['condition']) if x['condition'] in ORDER else len(ORDER),x['group_id']))
    by_pair={}
    for item in good:
        if item['row']['condition'] in {'deep_all','deep_output_only'}:
            by_pair.setdefault(item['pair'],{}).setdefault(item['row']['condition'],[]).append(item)
    pairs=[]
    for pair_id,p in by_pair.items():
        if set(p)!={'deep_all','deep_output_only'} or any(len(v)!=1 for v in p.values()):continue
        left,right=p['deep_all'][0],p['deep_output_only'][0]
        pairs.append({'pair_id':pair_id,'cohort_id':left['cohort'],'seed':left['row']['seed'],
                      'mask_seed':left['row']['mask_seed'],'all_run':left['row']['name'],
                      'output_only_run':right['row']['name'],
                      'final_validation_difference':left['row']['final_validation_accuracy']-right['row']['final_validation_accuracy'],
                      'best_validation_difference':left['row']['best_validation_accuracy']-right['row']['best_validation_accuracy']})
    pair_groups={}
    for p in pairs:pair_groups.setdefault(p['cohort_id'],[]).append(p)
    paired_summaries=[{'cohort_id':k,'n_pairs':len(v),'pairs':v,
                      'final_validation_difference':_stats([p['final_validation_difference'] for p in v]),
                      'best_validation_difference':_stats([p['best_validation_difference'] for p in v])}
                     for k,v in pair_groups.items()]
    if any(g['n_runs']!=g['n_distinct_seeds'] for g in groups):
        warnings.append('Some groups repeat model seeds with different masks; n_runs is not a count of independent initialization seeds.')
    if any(r.get('config',{}).get('evaluate_test') for r in records):
        warnings.append('At least one input run enabled test evaluation; this report displays validation only and must not be treated as test-set evidence.')
    if len({g['cohort_id'] for g in groups})>1:
        warnings.append('Different shared protocols are shown separately; their results are not pooled.')
    return {'schema_version':1,'interpretation':'Exploratory validation results; no confirmatory inference or default p-values.',
            'accuracy_units':'fraction; plots display percent',
            'dispersion':'Sample standard deviation across eligible runs when n>1; no SD/CI for n=1.',
            'best_validation_note':'Maximum over trained epochs, selected on validation; distinct from last-epoch validation and not an unbiased test estimate.',
            'counts_note':'Actual mask counts are used. Active connections include frozen connections; trainable count is reported separately.',
            'n_input_runs':len(records),'n_eligible_runs':len(good),'runs':rows,'groups':groups,
            'failures':failures,'invalid_completed_runs':invalid,'duplicate_replicas':duplicates,
            'paired_deep_all_minus_output_only':paired_summaries,'warnings':warnings}


def _csv(path,rows,columns):
    with Path(path).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(row.get(k)) if isinstance(row.get(k),(list,dict)) else row.get(k) for k in columns})


def make_figures(summary,outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    outdir=Path(outdir)
    cohorts=sorted({g['cohort_id'] for g in summary['groups']})
    if not cohorts:return []
    artifacts=[]
    colors=dict(zip(ORDER,['#0072B2','#56B4E9','#009E73','#7AAB59','#D55E00','#CC79A7']))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    pdf=outdir/'learning_curves.pdf'
    with PdfPages(pdf) as pages:
        for cohort in cohorts:
            groups=[g for g in summary['groups'] if g['cohort_id']==cohort]
            fig,axes=plt.subplots(2,2,figsize=(13,9.5),layout='constrained')
            ax_curve,ax_final,ax_best,ax_count=axes.flat
            for j,g in enumerate(groups):
                items=[r for r in summary['runs'] if r['aggregation_eligible'] and r['group_id']==g['group_id']]
                color=colors.get(g['condition'],f'C{j%10}')
                label=LABELS.get(g['condition'],g['condition'])
                for r in items:
                    ax_curve.plot([h['epoch'] for h in r['curve']],
                                  [100*h['validation_accuracy'] for h in r['curve']],
                                  color=color,alpha=.28 if len(items)>1 else .9,lw=1)
                curve=g['learning_curve']
                ax_curve.plot([h['epoch'] for h in curve],[100*h['mean'] for h in curve],
                              color=color,lw=2,marker='o',markersize=3,label=f'{label} (n={len(items)})')
                for ax,key,stats_key,multiplier in [(ax_final,'final_validation_accuracy','final_validation',100),
                                                  (ax_best,'best_validation_accuracy','best_validation',100),
                                                  (ax_count,'active_connections','active_connections',1)]:
                    n=len(items)
                    offsets=[0.] if n==1 else [(-.15+.3*i/(n-1)) for i in range(n)]
                    ax.scatter([j+d for d in offsets],[multiplier*r[key] for r in items],color=color,s=27,alpha=.85,zorder=3)
                    stats=g[stats_key]
                    if n>1:
                        ax.errorbar(j,multiplier*stats['mean'],yerr=multiplier*stats['sample_sd'],
                                    fmt='D',markersize=5,color='black',capsize=4,lw=1,zorder=4)
            labels=[LABELS.get(g['condition'],g['condition']).replace(': ',':\n')+f'\nn={g["n_runs"]}' for g in groups]
            for ax in [ax_final,ax_best,ax_count]:
                ax.set_xticks(range(len(groups)),labels,rotation=25,ha='right',fontsize=8)
                ax.grid(axis='y',alpha=.2,zorder=0)
            ax_curve.set(title='A  Validation learning curves',xlabel='Completed training epoch',ylabel='Validation accuracy (%)')
            ax_curve.legend(fontsize=8,loc='best');ax_curve.grid(alpha=.2)
            ax_final.set(title='B  Final-epoch validation',ylabel='Validation accuracy (%)')
            ax_best.set(title='C  Best-epoch validation (selected)',ylabel='Validation accuracy (%)')
            ax_count.set(title='D  Actual active connections',ylabel='Forward + used feedback connections')
            ax_count.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
            for ax in [ax_curve,ax_final,ax_best]:ax.set_ylim(bottom=0,top=100)
            cfg=groups[0]['config_without_seed']
            format_n=lambda value:f'{value:,}' if isinstance(value,(int,float)) else '?'
            subtitle=f'{cfg.get("clamp","unknown")} clamp · train {format_n(cfg.get("train_size"))} / validation {format_n(cfg.get("val_size"))} · {cfg.get("epochs","?")} epochs'
            neural_step=cfg.get('neural_lr')
            neural_label='published default' if neural_step is None else f'{neural_step:g}'
            subtitle+=f' · neural step {neural_label} · weight-rate scale {cfg.get("lr_scale",1):g}'
            title='Software test only: synthetic result records' if summary.get('synthetic_fixture') else 'Exploratory CIFAR-10 validation results'
            fig.suptitle(title+'\n'+subtitle,fontsize=15)
            note='Raw points: runs; black diamond/bars: mean ± sample SD when n > 1. No confidence intervals. '
            note+='Best validation is selected across epochs; it is not final-epoch or test accuracy.\n'
            note+=f'Excluded from accuracy aggregates: {len(summary["failures"])} failed/diverged, {len(summary["invalid_completed_runs"])} invalid completed, {len(summary["duplicate_replicas"])} duplicate groups. '
            note+='Frozen connections remain in active counts; trainable counts are in CSV.'
            fig.supxlabel(note,fontsize=8)
            stem='learning_curves' if len(cohorts)==1 else f'learning_curves_{cohort}'
            png=outdir/(stem+'.png');fig.savefig(png,dpi=180);pages.savefig(fig);plt.close(fig)
            artifacts.append(png.name)
    artifacts.append(pdf.name)
    return artifacts


def write_outputs(records,outdir,*,input_provenance=None,plot=True):
    outdir=Path(outdir);outdir.mkdir(parents=True,exist_ok=True)
    summary=summarize_records(records)
    completed=[r for r in records if r.get('status')=='completed']
    summary['synthetic_fixture']=bool(completed) and all(r.get('source_commit')=='synthetic-test' for r in completed)
    summary['created_utc']=datetime.now(timezone.utc).isoformat()
    summary['inputs']=input_provenance or []
    columns=['name','condition','status','aggregation_eligible','seed','mask_seed','group_id','cohort_id',
             'architecture','density','learning','final_epoch','final_validation_accuracy',
             'best_validation_accuracy','best_epoch','final_train_accuracy','active_connections',
             'trainable_connections','dense_connections','elapsed_seconds','error','validation_error']
    _csv(outdir/'runs.csv',summary['runs'],columns)
    aggregate=[]
    for g in summary['groups']:
        row={k:g[k] for k in ['group_id','cohort_id','condition','n_runs','n_distinct_seeds','seeds','mask_seeds']}
        for field in ['final_validation','best_validation','active_connections','trainable_connections','dense_connections']:
            for stat in ['mean','sample_sd','min','max']:row[field+'_'+stat]=g[field][stat]
        aggregate.append(row)
    columns=list(aggregate[0]) if aggregate else ['group_id','condition','n_runs']
    _csv(outdir/'groups.csv',aggregate,columns)
    pairs=[p for group in summary['paired_deep_all_minus_output_only'] for p in group['pairs']]
    _csv(outdir/'paired_differences.csv',pairs,['cohort_id','seed','mask_seed','all_run','output_only_run',
                                             'final_validation_difference','best_validation_difference'])
    summary['artifacts']=make_figures(summary,outdir) if plot else []
    (outdir/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    return summary


def self_test(outdir):
    """Synthetic result records only; no model or training code is imported."""
    records=[]
    for seed in [0,10]:
        for condition,learning,final in [('deep_all','all',.40+seed*.001),('deep_output_only','output_only',.30+seed*.001)]:
            cfg={'hidden_sizes':[4,4],'learning':learning,'density':1.,'seed':seed,'mask_seed':1000+seed,
                 'epochs':2,'train_size':100,'val_size':20,'clamp':'weak','evaluate_test':False}
            records.append({'name':f'{condition}_seed{seed}','condition':condition,'config':cfg,'status':'completed',
                'source_commit':'synthetic-test','architecture':[3072,4,4,10],
                'history':[{'epoch':0,'validation':{'accuracy':.1}},
                           {'epoch':1,'validation':{'accuracy':final+.02},'train':{'accuracy':final+.1}},
                           {'epoch':2,'validation':{'accuracy':final},'train':{'accuracy':final+.15}}],
                'best_validation_accuracy':final+.02,'best_epoch':1,
                'counts':{'active_connections':12400,'trainable_connections':12400 if learning=='all' else 40,'dense_connections':12400}})
    records.append({'name':'failed_run','condition':'deep_all','config':records[0]['config'],
                    'status':'diverged','history':records[0]['history'],'error':'synthetic divergence'})
    result=write_outputs(records,outdir,plot=True)
    assert result['n_eligible_runs']==4 and len(result['failures'])==1
    assert len(result['paired_deep_all_minus_output_only'])==1
    paired=result['paired_deep_all_minus_output_only'][0]
    assert paired['n_pairs']==2 and abs(paired['final_validation_difference']['mean']-.1)<1e-12
    one=summarize_records(records[:1]);assert one['groups'][0]['final_validation']['sample_sd'] is None
    assert one['runs'][0]['final_validation_accuracy']!=one['runs'][0]['best_validation_accuracy']
    duplicated=summarize_records([records[0],copy.deepcopy(records[0])]);assert duplicated['n_eligible_runs']==0
    broken=copy.deepcopy(records[0]);broken['best_validation_accuracy']=.99
    assert summarize_records([broken])['n_eligible_runs']==0
    return {'self_test':'passed','data':'synthetic only; not scientific results','output':str(outdir)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs',nargs='*',help='One or more results.json files from ray_experiments.py')
    parser.add_argument('--outdir',required=True)
    parser.add_argument('--no-plots',action='store_true')
    parser.add_argument('--self-test',action='store_true',help='Check aggregation using synthetic records only')
    args=parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(args.outdir)));return
    if not args.inputs:parser.error('At least one results.json input is required')
    records=[];provenance=[]
    for filename in args.inputs:
        path=Path(filename);raw=path.read_bytes();data=json.loads(raw)
        if isinstance(data,dict):data=data['results']
        if not isinstance(data,list):raise ValueError(f'{filename}: expected a list of run records')
        records.extend(data);provenance.append({'file':str(path),'sha256':hashlib.sha256(raw).hexdigest()})
    summary=write_outputs(records,args.outdir,input_provenance=provenance,plot=not args.no_plots)
    print(json.dumps({'eligible_runs':summary['n_eligible_runs'],'failures':len(summary['failures']),
                      'invalid_completed_runs':len(summary['invalid_completed_runs']),
                      'duplicate_groups':len(summary['duplicate_replicas']),'outdir':args.outdir}))

if __name__=='__main__':main()
