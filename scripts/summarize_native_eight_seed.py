"""Summarize repeated-seed native results at the model level, without simulation."""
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


def seed_statistics(values, expected_seeds=8):
    mean=statistics.mean(values)
    sd=statistics.stdev(values) if len(values)>1 else None
    # Student t, two-sided 95%; only complete predeclared seed groups get a CI.
    critical={5:2.776445105, 8:2.364624251}
    radius=critical[expected_seeds]*sd/math.sqrt(expected_seeds) if len(values)==expected_seeds else None
    return dict(n=len(values),mean=mean,sample_sd=sd,
                ci95=[mean-radius,mean+radius] if radius is not None else None)


def summarize(path,partial=False):
    protocol=read_json(path/'protocol.json');state=read_json(path/'status.json')
    if protocol['profile'] not in ('eight-seed-native','five-seed-deadline') or state['protocol_sha256']!=sha256(path/'protocol.json'):
        raise ValueError('Unexpected or changed study protocol')
    seed_count=protocol.get('seed_count',8)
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
        if len({r['seed'] for r in rows})!=len(rows) or (not partial and [r['seed'] for r in rows]!=list(range(seed_count))):
            raise ValueError(f'Expected {seed_count} unique training seeds')
        groups[name]=dict(seeds=rows,statistics={m:seed_statistics([r[m] for r in rows],seed_count) for m in metrics})
    pairs={}
    for before,after in protocol.get('paired_groups', [('A_1M','B_1M'),('B_1M','C_1M'),('C_2M','survival_4M_waves'),
                         ('survival_4M_endless','endless_plus1M'),('survival_4M_waves','endless_transfer_waves')]):
        a={r['seed']:r for r in by_group.get(before,[])};b={r['seed']:r for r in by_group.get(after,[])}
        seeds=sorted(a.keys() & b.keys())
        if seeds:
            pairs[after+' minus '+before]=dict(seeds=seeds,statistics={m:seed_statistics([b[s][m]-a[s][m] for s in seeds],seed_count) for m in metrics})
    result=dict(partial=partial,protocol_sha256=sha256(path/'protocol.json'),groups=groups,paired_changes=pairs,
                interpretation=f'Means and uncertainty are across training seeds after averaging {protocol.get("episodes_per_policy",50)} scenarios per model. CIs use t({seed_count-1}) for completed {seed_count}-seed groups; they are descriptive, with no multiple-comparison correction. All seeds are retained.')
    write_json(path/('seed-summary.partial.json' if partial else 'seed-summary.json'),result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--partial',action='store_true')
    args=parser.parse_args();result=summarize(args.study.resolve(),args.partial)
    print(f'Summarized {len(result["groups"])} groups.')
