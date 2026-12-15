"""Run from casual-gmemory with Python 3.8+. No network or model dependencies."""
import csv, hashlib, io, json, math, sys, zipfile
from collections import defaultdict
from pathlib import Path

def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:24]

def numeric(obj):
    # Keep numeric measurements and field names. Remove natural language values.
    if isinstance(obj, list):
        return [numeric(x) for x in obj]
    if isinstance(obj, dict):
        return {k if k.isidentifier() and len(k)<64 else digest(k):
                digest(v) if k in ('task_id','candidate_id','memory_id','id') and isinstance(v,str)
                else numeric(v) for k,v in obj.items() if k not in ('query','content','prompt','text','state','answers','trajectory','messages','tokens','embedding')}
    if isinstance(obj,(int,float)):
        return obj
    return None

def collect(file):
    split=json.loads(file.with_name('split.json').read_text())
    parts={}
    for name,key in [('fit','fit_task_ids'),('dev','dev_task_ids'),('test','final_test_ids')]:
        for task in split[key]:
            if str(task) in parts:
                raise ValueError('overlapping split IDs')
            parts[str(task)]=name
    seen=set()
    rows=[]
    with file.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            r=json.loads(line)
            task=str(r['task_id'])
            if task in seen:
                raise ValueError('duplicate task')
            seen.add(task)
            if any(len(r[k])!=len(r['candidates']) for k in ['team_u','q_use','q_drop']):
                raise ValueError('unaligned candidate arrays')
            for i,c in enumerate(r['candidates']):
                u,a,b=[float(r[k][i]) for k in ('team_u','q_use','q_drop')]
                if not all(map(math.isfinite,(u,a,b))) or abs(a-b-u)>1e-8:
                    raise ValueError('inconsistent utility')
                rows.append(dict(split=parts[task],task=digest(task),candidate=digest(c['id']),position=i+1,
                    kind=c.get('kind'),rank=c.get('rank'),retrieval_score=c.get('retrieval_score'),
                    use=a,drop=b,team_u=u,repeats=r['paired_samples_per_candidate'][i]))
    return rows, {name:sum(v==name for v in parts.values()) for name in ('fit','dev','test')},len(seen)

def table(rows):
    buf=io.StringIO()
    if rows:
        w=csv.DictWriter(buf,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return buf.getvalue()

def main():
    root=Path('causal_memory_control/results')
    if not root.is_dir():
        sys.exit('Run from casual-gmemory')
    target=Path(sys.argv[1]).expanduser() if len(sys.argv)>1 else Path('memu_stats.zip')
    sources={d:root/'local_global_team_u_dedup_v1'/d for d in ('fever','hotpotqa')}
    sources['alfworld']=root/'alfworld_partial845_v1/alfworld/local_global_team_u'
    for i in range(5):
        name='fold_%02d'%i
        sources['pddl_'+name]=root/'pddl_alfworld_gate_expanded_v10_formatwarn_no_ce/pddl_folds'/name/'pddl/local_global_team_u'
    summary=[]
    report={}
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for name,path in sources.items():
            f=path/'team_u_labels.jsonl'
            try:
                rows,declared,seen=collect(f)
                groups=defaultdict(list)
                for r in rows:
                    groups[r['split']].append(r)
                for part,rr in groups.items():
                    n=len({r['task'] for r in rr})
                    affected=len({r['task'] for r in rr if abs(r['team_u'])>1e-8})
                    pos=sum(r['team_u']>1e-8 for r in rr)
                    neg=sum(r['team_u']< -1e-8 for r in rr)
                    summary.append(dict(source=name,split=part,tasks_with_candidates=n,affected=affected,
                        affected_ratio=affected/n,candidates=len(rr),positive=pos,negative=neg,zero=len(rr)-pos-neg))
                z.writestr(name+'.csv',table(rows))
                report[name]=dict(source=str(f),declared=declared,observed_tasks=seen,candidates=len(rows))
            except (OSError,ValueError,KeyError,TypeError,IndexError) as e:
                report[name]=dict(source=str(f),error=str(e))
        for d in ('fever','hotpotqa'):
            f=root/'paper_utility_gpu3_ctx32k_v1'/d/'autogen_test/labels.json'
            name='autogen_'+d
            try:
                data=json.loads(f.read_text())
                z.writestr(name+'.json',json.dumps(numeric(data),separators=(',',':')))
                report[name]=dict(source=str(f),status='numeric export only, verify schema')
            except (OSError,ValueError,TypeError) as e:
                report[name]=dict(source=str(f),error=str(e))
        z.writestr('summary.csv',table(summary))
        z.writestr('report.json',json.dumps(report,indent=2))
    print(table(summary),target,target.stat().st_size,'bytes')
    for key,item in report.items():
        if 'error' in item:
            print(key,item['error'])
    if any('error' in item for item in report.values()):
        sys.exit('Partial export. See report.json in zip.')
if __name__=='__main__':
    main()
