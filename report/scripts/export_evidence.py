"""Export aggregate, development-only evidence. Never opens data or model weights."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
SYSTEMS = ('original', 'adapt_S_only', 'adapt_E_only', 'adapt_S_and_E')
LABELS = ('Original', 'Adapted S', 'Adapted E', 'Adapted S+E')
ARMS = ('fast_occupancy', 'resource_mixture', 'router_aggregation')
COMPARATORS = ('first_F_then_F', 'router_FS', 'router_FE', 'router_FSM',
               'router_FSE', 'router_FME', 'first_S_then_F', 'first_E_then_F')


def export(source):
    manifest = []
    def read(name):
        raw = (source / name).read_bytes()
        manifest.append({'file': name, 'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)})
        return json.loads(raw)

    protocol = read('protocol.json')
    assessment = read('campaign-assessment.json')
    final = read('campaign-final-audit.json')
    assert assessment['status'] == 'complete' and final['status'] == 'pass'
    assert assessment['final_test_accessed'] is False and final['final_test_accessed'] is False
    result = {'schema': 1, 'scope': 'Completed development evidence; no final-test responses',
              'routers': {}, 'sources': manifest}
    for question in ('fixed', 'repeated'):
        for system in SYSTEMS:
            stem = ('B-' if system == 'original' else 'C-') + ('fixed-evaluation' if question == 'fixed' else 'repeated')
            if system != 'original': stem += '-' + system
            d = read(stem + '-metrics.json')
            audit = read(stem + '-post-audit.json')
            assert audit['status'] == 'pass' and not d['final_test_accessed']
            assert len(d['cells']) == 54
            result['routers'][question + '/' + system] = {
                'cells': d['cells'], 'frontiers': d['frontiers'], 'question': d['question']}
    a = read('A-metrics.json')
    result['original_components'] = []
    for c in a['partitions']['validation']['cells']:
        result['original_components'].append({k: c[k] for k in ('prefix', 'horizon', 'actions', 'paired', 'price_grid')})
    d = read('C-attribution-metrics.json')
    assert not d['final_test_accessed']
    result['attribution'] = {k: d[k] for k in ('cells', 'calibration', 'family_size', 'bootstrap_draws')}
    s = read('serving-metrics.json')
    assert not s['final_test_accessed']
    result['serving'] = {k: s[k] for k in ('load_and_size_profiles', 'cell_throughput', 'limitations')}
    result['serving']['learned_router'] = s['learned_router_integration']['metrics']
    result['serving']['software'] = {k: s['hardware'][k] for k in ('python', 'torch', 'torch_threads')}
    result['protocol'] = {k: protocol[k] for k in ('adaptation','router','evaluation','state','state_exposure','statistics','component_seeds','router_seeds','prefixes','horizons')}
    # Explicitly omit user IDs, local paths, hardware identifiers and authorization prose.
    result['population'] = {k: len(protocol['users'][k]) for k in ('meta_train','validation')}
    result['qualification'] = {k: assessment[k] for k in ('status','backend_defect_resolved','forward_failure_resolved','qualification_status','forward_qualification_status','historical_statuses','stage_audit_statuses')}
    result['qualification']['final_integrity_audit'] = final['status']
    closeout = read('campaign-closeout-recovery-audit-v7.json')
    overall = read('campaign-concurrent-v24-closeout.json')
    result['qualification']['overall_status'] = overall['status']
    result['qualification']['raw_suites'] = []
    tests = source.parents[2] / Path(closeout['tests_path']).parent
    for mode in ('normal','optimized'):
        raw = (tests/(mode+'.json')).read_bytes(); receipt=json.loads(raw)
        manifest.append({'file':'closeout-tests/'+mode+'.json','sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
        result['qualification']['raw_suites'].append({'mode':mode,'tests_run':receipt['tests_run'],
            'errors':len(receipt['errors']),'failures':len(receipt['failures']),
            'skipped':len(receipt['skips']),'expected_failures':len(receipt['expected_failures']),
            'unexpected_successes':len(receipt['unexpected_successes']),'raw_status':receipt['raw_status']})
    opportunity = read('A-opportunity-summary.json')
    result['opportunity']={k:opportunity[k] for k in ('condition','mean_catalog_best','mean_primary_best','source_counts_mean','source_unique_mean','states','oracle_used_for_selection')}
    diagnostic = read('implementation-audit-20261009-v2/summary-values.json')
    result['diagnostic_summary'] = diagnostic
    diagnostic_detail = read('implementation-audit-20261009-v2/attribution-evidence.json')
    result['continuation_diagnostics'] = diagnostic_detail['continuation_predictions']
    # Hash historical/method sources without copying prose containing private runtime details.
    repo = source.parents[2]
    for name in ('v2/phase-1-report.md','v2/phase-2-report.md','v2/phase-3b-report.md',
                 'v2/phase-5-report.md','v2/phase-7b-report.md','v2/configs/phase2-baseline-v1.json'):
        raw=(repo/name).read_bytes()
        manifest.append({'file':name,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
    for name in ('architecture-map.md','report-interpretation-precision.md',
                 'serving-report.runtime-conditions.md','implementation-audit-20261009-v2/report.txt'):
        raw=(source/name).read_bytes()
        manifest.append({'file':name,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
    out = HERE / 'evidence'; out.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(result, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    (out / 'summary.json.gz').write_bytes(gzip.compress(encoded, mtime=0))
    (out / 'source-manifest.json').write_text(json.dumps({'scope': result['scope'], 'sources': manifest}, indent=2)+'\n')
    return result


def csv_write(name, rows):
    with (HERE / 'evidence' / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def label(policy, repeated):
    if policy.startswith('first_'):
        a = policy[6]
        return ('Always ' + a) if repeated else (a + ' then F')
    return {'original_control_then_F': 'Repeated control' if repeated else 'Control then F',
            'clairvoyant_first_resource': 'Receding reference' if repeated else 'First-resource oracle'}.get(policy, policy.replace('router_', ''))


def summarize(d):
    rows, contrasts, counts = [], [], []
    # JSON canonicalization sorts mapping keys. Use an explicit order so a fresh
    # source export and a portable snapshot rebuild produce identical CSV bytes.
    for group in [q+'/'+s for q in ('fixed','repeated') for s in SYSTEMS]:
        content=d['routers'][group]
        question, system = group.split('/')
        for key, c in content['cells'].items():
            base = dict(question=question,system=system,arm=c['arm'],horizon=c['horizon'],compute_price=c['prices'][0],information_price=c['prices'][1])
            for p, m in c['metrics'].items():
                row = dict(base,policy=label(p,question=='repeated'),policy_key=p)
                for field in ('immediate','future','reward','net_objective','compute_ms','information','router_overhead_ms','selected_memory_startup_ms','warm_secondary_net_objective'):
                    value=m.get(field,{})
                    row[field]=value.get('mean','')
                    row[field+'_ci95_low']=value.get('ordinary95',['',''])[0]
                    row[field+'_ci95_high']=value.get('ordinary95',['',''])[1]
                    for i,s in enumerate((566,567,568)): row[field+'_component_'+str(s)]=value.get('per_component_seed',['','',''])[i]
                    for i,s in enumerate((566,567,568,569,570)): row[field+'_router_'+str(s)]=value.get('per_router_seed',['']*5)[i]
                rates=m.get('all_step_resource_rates',m.get('first_resource_rates',{}))
                for a in ('F','S','M','E','control'): row['rate_'+a]=rates.get(a,0.)
                rows.append(row)
            for p, pairs in c['comparisons'].items():
                for metric, v in pairs.items():
                    if not isinstance(v,dict) or 'mean' not in v: continue
                    r=dict(base,comparator=label(p,question=='repeated'),comparator_key=p,metric=metric,
                           difference=v['mean'],ci95_low=v['ci95'][0],ci95_high=v['ci95'][1],
                           adjusted_low=v['ci_adjusted'][0],adjusted_high=v['ci_adjusted'][1],
                           family_size=v['family_size'],practical_threshold=v['practical_threshold'],
                           supported=v['supports_development_contrast'])
                    for i,s in enumerate((566,567,568)): r['component_'+str(s)]=v['per_component_seed'][i]
                    for i,s in enumerate((566,567,568,569,570)): r['router_'+str(s)]=v['per_router_seed'][i]
                    contrasts.append(r)
        for p in COMPARATORS:
            counts.append(dict(question=question,system=system,comparator=label(p,question=='repeated'),
                reward=sum(c['comparisons'][p]['reward']['supports_development_contrast'] for c in content['cells'].values()),
                net=sum(c['comparisons'][p]['net_objective']['supports_development_contrast'] for c in content['cells'].values()),denominator=54))
    assert len(rows)==432*16
    csv_write('policy-results.csv',rows);csv_write('paired-comparisons.csv',contrasts);csv_write('support-counts.csv',counts)
    attr=[]
    for c in d['attribution']['cells']:
        for name,v in c['contrasts'].items():
            attr.append(dict(arm=c['arm'],prefix=c['prefix'],horizon=c['horizon'],contrast=name,
                difference=v['mean'],immediate_difference=v['immediate_difference'],future_difference=v['future_difference'],
                adjusted_low=v['ci_adjusted'][0],adjusted_high=v['ci_adjusted'][1],family=v['family_size'],
                supported=v['supports_development_contrast']))
    csv_write('attribution.csv',attr)
    return counts


def tex_tables(d, counts):
    out=HERE/'tables';out.mkdir(exist_ok=True)
    def save(name,lines): (out/name).write_text('\n'.join(lines)+'\n')
    def row(values): return ' & '.join(map(str,values))+r' \\'
    lines=[r'\begin{tabular}{llrrrrrrrr}',r'\toprule',row(['Evaluation','System','F','FS','FE','FSM','FSE','FME','S','E']),r'\midrule']
    for question in ('fixed','repeated'):
        for system,title in zip(SYSTEMS,LABELS):
            cc=[c for c in counts if c['question']==question and c['system']==system]
            lines.append(row([question.title(),title]+[str(c['reward'])+'/'+str(c['net']) for c in cc]))
        if question=='fixed':lines.append(r'\midrule')
    save('support-counts.tex',lines+[r'\bottomrule\end{tabular}'])
    lines=[r'\begin{tabular}{llrrrr}',r'\toprule',row(['System','Policy','Immediate','Future','Total','Net at .001']),r'\midrule']
    for system,title in zip(SYSTEMS,LABELS):
        cells=d['routers']['repeated/'+system]['cells']
        zero=cells['resource_mixture/h5/lc0.0/li0.0']['metrics'];priced=cells['resource_mixture/h5/lc0.001/li0.0']['metrics']
        for p in ('router_FSME','router_FS','router_FE','router_FSE','first_F_then_F','first_S_then_F','first_E_then_F'):
            lines.append(row([title,label(p,True)]+[f'{zero[p][k]["mean"]:.5f}' for k in ('immediate','future','reward')]+[f'{priced[p]["net_objective"]["mean"]:.5f}']))
        lines.append(r'\midrule')
    save('case-policies.tex',lines[:-1]+[r'\bottomrule\end{tabular}'])
    lines=[r'\begin{tabular}{llrrrrl}',r'\toprule',row(['System','Comparison',r'$\Delta R$',r'Adjusted interval','Seed 566','Seed 567','Seed 568']),r'\midrule']
    for system,title in zip(SYSTEMS,LABELS):
        c=d['routers']['repeated/'+system]['cells']['resource_mixture/h5/lc0.0/li0.0']
        for p in ('first_F_then_F','router_FS','router_FE','router_FSE'):
            v=c['comparisons'][p]['reward'];ci=v['ci_adjusted']
            lines.append(row([title,'Full--'+label(p,True),f'{v["mean"]:+.4f}',f'[{ci[0]:+.4f}, {ci[1]:+.4f}]']+[f'{x:+.4f}' for x in v['per_component_seed']]))
    save('paired-case.tex',lines+[r'\bottomrule\end{tabular}'])
    lines=[r'\begin{tabular}{rrrrrrrr}',r'\toprule',row(['Prefix',r'$H$','F','S','M','E',r'$\Delta S$ immediate',r'$\Delta S$ future']),r'\midrule']
    for c in d['original_components']:
        a=c['actions'];v=c['paired']['S__minus__F']
        lines.append(row([c['prefix'],c['horizon']]+[f'{a[p]["return"]:.5f}' for p in 'FSME']+[f'{v[k]["mean"]:+.5f}' for k in ('immediate','continuation')]))
    save('original-components.tex',lines+[r'\bottomrule\end{tabular}'])
    lines=[r'\begin{tabular}{lrrr}',r'\toprule',row(['Matched contrast','Positive means','Supported','Settings']),r'\midrule']
    for p,title in [('S_full__minus__S_null','Slow: full history -- null'),('M_full__minus__M_global','Memory: full -- global'),('M_full__minus__M_none','Memory: full -- none'),('E_combined_evoi__minus__E_combined_greedy','Explore: planning -- greedy'),('E_combined_evoi__minus__E_combined_withheld','Explore: observed -- withheld')]:
        vv=[c['contrasts'][p] for c in d['attribution']['cells']]
        lines.append(row([title,sum(v['mean']>0 for v in vv),sum(v['supports_development_contrast'] for v in vv),len(vv)]))
    save('attribution.tex',lines+[r'\bottomrule\end{tabular}'])
    # Complete primary-horizon grid, preserving all prices and exposures in print.
    lines=[]
    for question in ('fixed','repeated'):
        lines += [r'\subsection{'+question.title()+r' evaluation: complete five-step grid}',r'\small',r'\begin{longtable}{llrrr rrrr}',r'\toprule',row(['System','Exposure',r'$\lambda_c$',r'$\lambda_i$','Full R',r'$\Delta$F',r'$\Delta$FS',r'$\Delta$FE','Full J']),r'\midrule\endhead']
        for system,title in zip(SYSTEMS,LABELS):
            for arm,al in zip(ARMS,('Fast','Mixture','Aggregated')):
                for lc in (0.,.001,.01):
                    for li in (0.,.01):
                        c=d['routers'][question+'/'+system]['cells'][f'{arm}/h5/lc{lc}/li{li}'];m=c['metrics']['router_FSME']
                        delta=[]
                        for p in ('first_F_then_F','router_FS','router_FE'):
                            v=c['comparisons'][p]['reward'];delta.append(f'{v["mean"]:+.4f}'+(r'$^{*}$' if v['supports_development_contrast'] else ''))
                        lines.append(row([title,al,f'{lc:g}',f'{li:g}',f'{m["reward"]["mean"]:.4f}',*delta,f'{m["net_objective"]["mean"]:.4f}']))
        lines += [r'\bottomrule\end{longtable}\normalsize']
    save('full-h5-grid.tex',lines)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--campaign',type=Path);args=p.parse_args()
    d=export(args.campaign) if args.campaign else json.loads(gzip.decompress((HERE/'evidence/summary.json.gz').read_bytes()))
    counts=summarize(d);tex_tables(d,counts)
    print('Exported 432 settings, 6912 policy rows, paired contrasts, attribution and LaTeX tables.')
