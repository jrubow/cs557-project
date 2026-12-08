"""Summarize eight-seed results at the training-seed level, without simulation."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from combat_rl.native_io import sha256,write_json
from scripts.run_native_study import read_json,verify_completed


def seed_statistics(values):
    mean=statistics.mean(values)
    sd=statistics.stdev(values) if len(values)>1 else None
    # Student t, two-sided 95%, df=7. Only final eight-seed groups receive a CI.
    radius=2.364624251*sd/math.sqrt(8) if len(values)==8 else None
    return dict(n=len(values),mean=mean,sample_sd=sd,
                ci95=[mean-radius,mean+radius] if radius is not None else None)


def summarize(path,partial=False):
    protocol=read_json(path/'protocol.json');state=read_json(path/'status.json')
    if protocol['profile']!='eight-seed-native' or state['protocol_sha256']!=sha256(path/'protocol.json'):
        raise ValueError('Unexpected or changed study protocol')
    by_group=defaultdict(list)
    for job in protocol['jobs']:
        if job['kind']!='evaluate':continue
        result=state['jobs'].get(job['id'],{})
        if result.get('phase')!='completed':
            if partial:continue
            raise ValueError(f'Incomplete evaluation: {job["id"]}')
        parent=Path(state['jobs'][job['parent']]['artifact'])
        verify_completed(job,result,parent)
        row=read_json(Path(result['artifact']).with_suffix('.json'))
        by_group[job['group']].append(dict(seed=job['seed'],episodes=row['episodes'],
            mean_waves=row['mean_waves'],mean_kills=row['mean_kills'],win_rate=row['wins']/row['episodes'],
            mean_game_seconds=row['mean_game_seconds'],model_sha256=row['model_sha256']))
    metrics=('mean_waves','mean_kills','win_rate','mean_game_seconds')
    groups={}
    for name,rows in by_group.items():
        rows.sort(key=lambda r:r['seed'])
        if len({r['seed'] for r in rows})!=len(rows) or (not partial and [r['seed'] for r in rows]!=list(range(8))):
            raise ValueError('Expected eight unique training seeds')
        groups[name]=dict(seeds=rows,statistics={m:seed_statistics([r[m] for r in rows]) for m in metrics})
    pairs={}
    for before,after in [('A_1M','B_1M'),('B_1M','C_1M'),('C_2M','survival_4M_waves'),
                         ('survival_4M_endless','endless_plus1M'),('survival_4M_waves','endless_transfer_waves')]:
        a={r['seed']:r for r in by_group.get(before,[])};b={r['seed']:r for r in by_group.get(after,[])}
        seeds=sorted(a.keys() & b.keys())
        if seeds:
            pairs[after+' minus '+before]=dict(seeds=seeds,statistics={m:seed_statistics([b[s][m]-a[s][m] for s in seeds]) for m in metrics})
    result=dict(partial=partial,protocol_sha256=sha256(path/'protocol.json'),groups=groups,paired_changes=pairs,
                interpretation='Means and uncertainty are across training seeds after averaging 50 scenarios per model. CIs use t(7) for completed eight-seed groups; they are descriptive, with no multiple-comparison correction. All seeds are retained.')
    write_json(path/('seed-summary.partial.json' if partial else 'seed-summary.json'),result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args();result=summarize(args.study.resolve(),args.partial)
    print(f'Summarized {len(result["groups"])} groups.')
