"""Check document evidence without loading response data or campaign code."""
import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from export_evidence import HERE, SYSTEMS, ARMS

D=json.loads(gzip.decompress((HERE/'evidence/summary.json.gz').read_bytes()))
checks={}
def require(value,message):
    if not value: raise ValueError(message)
def near(a,b): return math.isclose(a,b,abs_tol=1e-7,rel_tol=1e-8)
require(D['population']=={'meta_train':987,'validation':211},'population changed')
require(len(D['routers'])==8,'all systems and questions')
total=0; any_reward=0; any_net=0; any_union=0; all_reward=0;all_net=0
for group,g in D['routers'].items():
    question,system=group.split('/'); require(system in SYSTEMS,'unknown system')
    require(len(g['cells'])==54,'incomplete matrix')
    expected={f'{a}/h{h}/lc{lc}/li{li}' for a in ARMS for h in (2,5,10) for lc in (0.,.001,.01) for li in (0.,.01)}
    require(set(g['cells'])==expected,'grid identities')
    for key,c in g['cells'].items():
        require(len(c['metrics'])==16 and len(c['comparisons'])==14,'policies/comparators')
        total+=1
        for p,m in c['metrics'].items():
            require(near(m['immediate']['mean']+m['future']['mean'],m['reward']['mean']),'reward decomposition')
            lc,li=c['prices']
            require(near(m['reward']['mean']-lc*m['compute_ms']['mean']-li*m['information']['mean'],m['net_objective']['mean']),'cost objective')
            rates=m.get('all_step_resource_rates',m.get('first_resource_rates'))
            require(near(sum(rates.values()),1),'resource-rate denominator')
            if question=='repeated' and p.startswith('first_'):
                require(m['actual_policy']=='always_'+p[6],'constant policy semantics')
            for name,value in m.items():
                if isinstance(value,dict) and 'mean' in value:
                    require(math.isfinite(value['mean']),'nonfinite metric')
        for p,pp in c['comparisons'].items():
            for metric,v in pp.items():
                if not isinstance(v,dict) or 'mean' not in v:continue
                if metric in ('reward','net_objective','warm_secondary_net_objective'):
                    require(near(c['metrics']['router_FSME'][metric]['mean']-c['metrics'][p][metric]['mean'],v['mean']),'paired contrast direction')
                require(near(v['practical_threshold'],.005*c['horizon']),'practical threshold')
                expected_support=(v['mean']>=v['practical_threshold'] and v['ci_adjusted'][0]>0 and v['component_seed_stability'] and v['router_seed_stability'])
                require(v['supports_development_contrast']==expected_support,'support flag changed')
        ar=any(v['reward']['supports_development_contrast'] for v in c['comparisons'].values())
        an=any(v['net_objective']['supports_development_contrast'] for v in c['comparisons'].values())
        any_reward+=ar;any_net+=an;any_union+=ar or an
        all_reward+=all(v['reward']['supports_development_contrast'] for v in c['comparisons'].values())
        all_net+=all(v['net_objective']['supports_development_contrast'] for v in c['comparisons'].values())
        require(not c['comparisons']['router_FSE']['reward']['supports_development_contrast'],'unexpected Memory reward claim')
        require(not c['comparisons']['router_FSE']['net_objective']['supports_development_contrast'],'unexpected Memory net claim')
require((total,any_reward,any_net,any_union,all_reward,all_net)==(432,109,368,372,0,0),'narrative totals')
checks['settings']=total;checks['supported_against_any']={'reward':any_reward,'net':any_net,'union':any_union};checks['supported_against_all']={'reward':all_reward,'net':all_net}
q=D['qualification'];require(q['status']=='complete' and not q['backend_defect_resolved'] and not q['forward_failure_resolved'],'qualification limits')
require(q['overall_status']=='eligible_with_documented_backend_and_forward_limitations','overall qualification')
for r in q['raw_suites']:
    require(r['tests_run']==709 and r['errors']==r['failures']==r['skipped']==r['expected_failures']==r['unexpected_successes']==0 and r['raw_status']=='passed','final raw suite')
checks['raw_suites']=q['raw_suites'];checks['historical_defects_resolved']=False
for name,n in [('policy-results.csv',6912),('support-counts.csv',64),('attribution.csv',27*28)]:
    with (HERE/'evidence'/name).open() as f: rows=list(csv.DictReader(f))
    require(len(rows)==n,'CSV row count '+name)
    checks[name]=len(rows)
private_patterns=(r'/(?:Users|home)/[A-Za-z0-9_.-]+/',r'\bM\d+\s+(?:Max|Pro|Ultra)\b',
                  r'[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
snapshot_text=json.dumps(D)
for pattern in private_patterns:
    require(not re.search(pattern,snapshot_text),'private value in snapshot')
for path in (HERE/'sections').glob('*.tex'):
    text=path.read_text()
    for pattern in private_patterns:
        require(not re.search(pattern,text),'private value in manuscript')
refs=(HERE/'references.bib').read_text()
alltex='\n'.join(p.read_text() for p in HERE.rglob('*.tex'))
cited=set(k.strip() for match in re.findall(r'\\cite\w*\{([^}]+)\}',alltex) for k in match.split(','))
bibkeys=set(re.findall(r'@\w+\{([^,]+),',refs))
require(cited<=bibkeys,'missing bibliography entries');checks['references']=len(cited)
require(not re.search(r'\b(TODO|FIXME|TBD)\b',alltex),'unfinished manuscript marker')
checks['aggregate_privacy_check']='pass';checks['status']='pass'
checks['snapshot_sha256']=hashlib.sha256((HERE/'evidence/summary.json.gz').read_bytes()).hexdigest()
log=HERE/'main.log'
if log.exists():
    text=log.read_text(errors='replace')
    require(not re.search(r'Overfull \\[hv]box|undefined (references|citations)|Citation .* undefined|Reference .* undefined|^!',text,re.M),'LaTeX build warning/error')
    pages=re.search(r'Output written on main.pdf \((\d+) pages',text)
    require(pages is not None,'completed PDF build not found')
    checks['pdf_pages']=int(pages.group(1));checks['latex_references_and_overflow']='pass'
(HERE/'evidence/report-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
