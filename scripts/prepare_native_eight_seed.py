"""Prepare the eight-seed native-only study. This script never launches jobs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from combat_rl.native_io import sha256, write_json
from combat_rl.ppo import NativePPO
from scripts.run_native_study import read_json, valid_checkpoint, verify_sources

REUSED = {('A', 0), ('B', 0), ('C', 0), ('C', 1), ('C', 2)}


def rounded(target):
    return ((target+1023)//1024)*1024


def make_jobs():
    jobs = []
    def evaluate(parent, group, seed, first, task='five-wave'):
        jobs.append(dict(id=f'test_{group}_seed{seed}', kind='evaluate', parent=parent,
                         group=group, seed=seed, episodes=50, first_seed=first, task=task))
    # Complete each condition/seed's evaluation as soon as its checkpoint exists.
    for seed in range(8):
        for condition in ('A', 'B', 'C'):
            name = f'fresh_{condition}_seed{seed}'
            jobs.append(dict(id=name, kind='train', condition=condition, seed=seed,
                             stage='fresh_1M', target=1_000_000, starting_steps=0,
                             reuse=(condition, seed) in REUSED))
            evaluate(name, condition+'_1M', seed, 500_000)
    for seed in range(8):
        name = f'extend_C_2M_seed{seed}'
        jobs.append(dict(id=name, kind='train', parent=f'fresh_C_seed{seed}', seed=seed,
                         stage='C_2M', target=2_000_000, starting_steps=rounded(1_000_000)))
        evaluate(name, 'C_2M', seed, 510_000)
    for seed in range(8):
        name = f'survival_C_4M_seed{seed}'
        jobs.append(dict(id=name, kind='train', parent=f'extend_C_2M_seed{seed}', seed=seed,
                         stage='survival_4M', recipe='survival10', target=4_000_000,
                         starting_steps=rounded(2_000_000)))
        evaluate(name, 'survival_4M_waves', seed, 510_000)
        evaluate(name, 'survival_4M_endless', seed, 520_000, 'endless3')
    for seed in range(8):
        name = f'endless_C_plus1M_seed{seed}'
        jobs.append(dict(id=name, kind='train', parent=f'survival_C_4M_seed{seed}', seed=seed,
                         stage='endless_plus1M', recipe='endless3',
                         target=rounded(4_000_000)+1_000_000, starting_steps=rounded(4_000_000)))
        evaluate(name, 'endless_plus1M', seed, 520_000, 'endless3')
        evaluate(name, 'endless_transfer_waves', seed, 510_000)
    return jobs


def estimate(jobs, prior):
    rates = defaultdict(list)
    status = read_json(prior/'queue-status.json')
    for name, record in status['jobs'].items():
        if name.startswith('fresh_') or name.startswith('continue_'):
            last = sorted((prior/'training'/name).glob('attempt-*/progress.json'))[-1]
            p = read_json(last)
            category = ('fresh' if name.startswith('fresh_') else
                        'survival' if 'survival' in name else 'endless')
            rates[category].append(p['session_actions']/p['wall_seconds'])
    speed = {key:statistics.median(value) for key,value in rates.items()}
    rows=[]
    default_categories=dict(fresh_1M='fresh', C_2M='fresh', survival_4M='survival', endless_plus1M='endless')
    stages={j['stage']:j.get('speed_category',default_categories.get(j['stage'])) for j in jobs if j['kind']=='train'}
    for stage,category in stages.items():
        selected=[j for j in jobs if j.get('stage')==stage and not j.get('reuse')]
        actions=sum(rounded(j['target'])-j['starting_steps'] for j in selected)
        rows.append(dict(stage=stage,runs=len(selected),new_actions=actions,
                         observed_actions_per_second=speed[category],hours=actions/speed[category]/3600))
    evaluations=[j for j in jobs if j['kind']=='evaluate']
    # Startup and episode rates from the actual supervised evaluation jobs.
    reference={
        'A_1M':('test_fresh_A_seed0',50), 'B_1M':('test_fresh_B_seed0',50),
        'C_1M':('test_fresh_C_seed1',50), 'C_2M':('test_fresh_C_seed1',50),
        'survival_4M_waves':('after_survival10_4M_seed0',30),
        'survival_4M_endless':('before_batch_plus1M_seed0',30),
        'endless_plus1M':('after_batch_plus1M_seed0',30),
        'endless_transfer_waves':('after_survival10_4M_seed0',30)}
    seconds=0
    for job in evaluations:
        name,episodes=job.get('estimate_reference') or reference[job['group']]
        seconds+=status['jobs'][name]['attempts'][-1]['receipt']['wall_seconds']*job['episodes']/episodes
    central=sum(r['hours'] for r in rows)+seconds/3600
    return dict(training_stages=rows,evaluation_jobs=len(evaluations),evaluation_episodes=sum(j['episodes'] for j in evaluations),
                evaluation_hours=seconds/3600,central_hours=central,
                planning_range_hours=[round(central*.95),round(central*1.25)],
                basis='December 7–8 measured throughput; serial Minecraft on the same PC. Includes evaluation, excludes long manual pauses. Retries, PC load and later-policy behavior can change runtime.',
                input_sha256={'queue-status.json':sha256(prior/'queue-status.json')})


def prepare(path, prior, *, jobs=None, profile='eight-seed-native', seed_count=8,
            episodes_per_policy=50, active_budget_hours=None, paired_groups=None):
    if path.exists():
        raise FileExistsError('Choose a new study directory; prepared protocols are immutable')
    jobs=make_jobs() if jobs is None else jobs
    # Validate all reused checkpoints before creating the prepared study.
    reused={}
    for job in jobs:
        if not job.get('reuse'):
            continue
        original=prior/'checkpoints'/job['id']/'final.pt'
        metadata=valid_checkpoint(original)
        agent,record=NativePPO.load(original)
        if (not metadata or record['origin']['implementation']!='project-owned-ppo' or
            record['origin'].get('inherited_training_steps',0)!=0 or
            agent.total_steps!=agent.native_steps or agent.total_steps!=rounded(job['target']) or
            record['seed']!=job['seed'] or record['condition']!=job['condition']):
            raise ValueError(f'Invalid native-only reused checkpoint: {job["id"]}')
        reused[job['id']]=original
    timing=estimate(jobs,prior)
    path.mkdir(parents=True)
    source=path/'source'; hashes={}
    files=[p for folder in ('combat_rl','scripts','configs') for p in (ROOT/folder).rglob('*')
           if p.is_file() and p.suffix in ('.py','.json')]+[ROOT/'pyproject.toml']
    for original in files:
        relative=original.relative_to(ROOT);target=source/relative
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original,target)
        hashes[relative.as_posix()]=sha256(target)
    completed={};inputs={}
    for name,original in reused.items():
        target=path/'inputs'/name/'final.pt';target.parent.mkdir(parents=True)
        shutil.copy2(original,target);shutil.copy2(original.with_suffix('.json'),target.with_suffix('.json'))
        completed[name]=dict(phase='completed',attempts=[],artifact=str(target),sha256=sha256(target),
                             summary_sha256=sha256(target.with_suffix('.json')),reused=True)
        inputs[name]=dict(path=str(target),sha256=sha256(target),origin='project-owned-ppo',
                          original=str(original),original_sha256=sha256(original))
    protocol=dict(schema=2,profile=profile,seed_count=seed_count,episodes_per_policy=episodes_per_policy,
                  prepared_unix=time.time(),study=str(path),python=sys.executable,
                  source_sha256=hashes,imports={},native_inputs=inputs,jobs=jobs,port=8000,stall_seconds=600,max_attempts=3,
                  training_actions=sum(r['new_actions'] for r in timing['training_stages']),
                  retained_prior_actions=sum(rounded(1_000_000) for _ in reused),
                  evaluation_episodes=timing['evaluation_episodes'],estimate=timing,
                  hypothesis=f'Measure stability across {seed_count} independently initialized native PPO lineages per condition and repeated C survival/endless continuations.',
                  analysis=f'Average each model over {episodes_per_policy} scenarios, then mean/sample SD and t-based 95% CI across {seed_count} training seeds. Compare paired lineage changes; episodes are nested within models.',
                  selection='Every seed and final budget checkpoint is retained. Recipes are fixed from the earlier project; no selection or tuning from these held-out tests.',
                  start_policy='Prepare only. No automatic start, no 3 a.m. fallback. Await explicit author start signal.',
                  ancestry='All models start from project-owned PPO; no SB3 weights, importer, training, or evaluation jobs.',
                  pause_policy='STOP_AFTER_CURRENT pauses between jobs. STOP_AFTER_ROLLOUT in the active training attempt saves and pauses. Deliberate pauses do not consume retry allowance.')
    if active_budget_hours is not None:
        protocol.update(active_budget_seconds=active_budget_hours*3600, graceful_reserve_seconds=900,
                        budget_policy='Request checkpoint-saving pause after 19h45m of cumulative supervised work; reserve 15 minutes for a rollout, episode/job completion and cleanup. No destructive wall-clock kill.')
    if paired_groups is not None:
        protocol['paired_groups']=paired_groups
    write_json(path/'protocol.json',protocol)
    write_json(path/'status.json',dict(phase='ready_waiting_for_user',jobs=completed,protocol_sha256=sha256(path/'protocol.json')))
    verify_sources(path,protocol)
    print(json.dumps(dict(study=str(path),phase='ready_waiting_for_user',reused_runs=len(reused),
                          new_training_runs=sum(j['kind']=='train' and not j.get('reuse') for j in jobs),new_actions=protocol['training_actions'],evaluations=timing['evaluation_episodes'],
                          estimate_hours=timing['central_hours'],planning_range=timing['planning_range_hours']),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--prior',type=Path,default=ROOT/'reports/native-ppo-20261207/study')
    args=parser.parse_args()
    prepare(args.study.resolve(),args.prior.resolve())
