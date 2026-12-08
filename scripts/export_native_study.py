"""Verify and export the completed native PPO study, without running Minecraft."""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from combat_rl.native_io import sha256, write_json
from scripts.run_native_study import read_json, verify_completed, verify_sources


def export(study, output):
    state, protocol = read_json(study/'status.json'), read_json(study/'protocol.json')
    assert state['phase'] == 'completed'
    assert state['protocol_sha256'] == sha256(study/'protocol.json')
    verify_sources(study, protocol)
    output.mkdir(parents=True, exist_ok=True)
    copied = {}

    def copy(source, relative):
        target = output/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied[str(relative).replace('\\', '/')] = sha256(target)

    for source, name in [('protocol.json', 'protocol.json'), ('status.json', 'queue-status.json'), ('results.json', 'queue-results.json')]:
        copy(study/source, name)
    for name, item in protocol['imports'].items():
        for suffix in ('.pt', '.json'):
            source = Path(item['path']).with_suffix(suffix)
            copy(source, Path('references')/(name+suffix))
    evaluations, training, interruptions, curves, retained_episodes = [], [], [], [], []
    for job in protocol['jobs']:
        name = job['id']
        result = state['jobs'][name]
        assert result['phase']=='completed'
        model = (Path(state['jobs'][job['parent']]['artifact']) if 'parent' in job else
                 Path(protocol['imports'][job['import_name']]['path']) if 'import_name' in job else None)
        verify_completed(job, result, model)
        receipt = result['attempts'][-1]['receipt']
        assert receipt['exit_code']==0 and not receipt['supervisor_errors'] and not receipt['remaining_descendant_pids']
        artifact = Path(result['artifact'])
        if job['kind']=='evaluate':
            with artifact.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            summary = read_json(artifact.with_suffix('.json'))
            waves = statistics.mean(float(r['waves_completed']) for r in rows)
            kills = statistics.mean(float(r['kills']) for r in rows)
            wins = sum(r['success'].lower() in ('true', '1') for r in rows)
            assert abs(waves-summary['mean_waves'])<1e-10 and abs(kills-summary['mean_kills'])<1e-10
            assert wins == summary['wins']
            record = dict(job=name, episodes=len(rows), mean_waves=waves, mean_kills=kills, wins=wins,
                          max_kills=max(float(r['kills']) for r in rows),
                          mean_game_seconds=statistics.mean(float(r['elapsed_seconds']) for r in rows),
                          first_seed=job['first_seed'], last_seed=job['first_seed']+len(rows)-1,
                          native_training_steps=summary['model_metadata']['native_training_steps'],
                          origin=summary['model_metadata']['origin']['implementation'],
                          model_sha256=summary['model_sha256'])
            evaluations.append(record)
            for suffix in ('.csv', '.json', '.progress.json'):
                copy(artifact.with_suffix(suffix), Path('evaluations')/(name+suffix))
        else:
            meta = read_json(artifact.with_suffix('.json'))
            training.append(dict(job=name, total_actions=meta['timesteps'], native_actions=meta['native_training_steps'],
                                  origin=meta['origin'], attempts=len(result['attempts']), checkpoint_sha256=sha256(artifact)))
            for suffix in ('.pt', '.json'):
                copy(artifact.with_suffix(suffix), Path('checkpoints')/name/('final'+suffix))
            configs = [read_json(Path(a['heartbeat']).parent/'config.json') for a in result['attempts']]
            retained = []
            for index, attempt in enumerate(result['attempts']):
                folder = Path(attempt['heartbeat']).parent
                stop = configs[index+1]['starting_steps'] if index+1<len(configs) else meta['timesteps']
                start = configs[index]['starting_steps']
                for file in ('config.json', 'progress.json', 'episodes.csv', 'updates.csv'):
                    if (folder/file).exists():
                        copy(folder/file, Path('training')/name/f'attempt-{attempt["number"]}'/file)
                with (folder/'episodes.csv').open(newline='') as stream:
                    for row in csv.DictReader(stream):
                        if start < int(row['total_steps']) <= stop:
                            retained.append(row)
                if attempt['receipt']['exit_code']:
                    log = Path(attempt['log']).read_text(errors='replace')
                    interruptions.append(dict(job=name, attempt=attempt['number'], retained_through=stop,
                                              errors=[line for line in log.splitlines() if re.search(r'(Error|Exception):',line)][-5:]))
            retained_episodes.extend(dict(job=name, **row) for row in retained)
            if 'condition' in job:
                bins = {}
                for row in retained:
                    step = min(1_000_000, math.ceil(int(row['total_steps'])/50_000)*50_000)
                    bins.setdefault(step, []).append(row)
                for step, rows in sorted(bins.items()):
                    curves.append(dict(condition=job['condition'], seed=job['seed'], end_step=step, episodes=len(rows),
                                       waves=statistics.mean(float(r['waves_completed']) for r in rows),
                                       kills=statistics.mean(float(r['kills']) for r in rows)))
    assert len(training)==7 and len(evaluations)==14 and sum(r['episodes'] for r in evaluations)==620
    groups = []
    for condition in ('A', 'B', 'C'):
        for prefix, implementation in [('test_fresh_', 'project-owned PPO'), ('reference_', 'earlier reference')]:
            rows = [r for r in evaluations if r['job'].startswith(prefix+condition+'_')]
            groups.append(dict(condition=condition, implementation=implementation, training_seeds=len(rows),
                               episodes=sum(r['episodes'] for r in rows), wins=sum(r['wins'] for r in rows),
                               mean_waves=statistics.mean(r['mean_waves'] for r in rows),
                               sd_waves=statistics.stdev(r['mean_waves'] for r in rows) if len(rows)>1 else None,
                               mean_kills=statistics.mean(r['mean_kills'] for r in rows),
                               sd_kills=statistics.stdev(r['mean_kills'] for r in rows) if len(rows)>1 else None))
    begin = min(a['started_unix'] for j in state['jobs'].values() for a in j['attempts'])
    local = timezone(timedelta(hours=-5))
    summary = dict(status='completed_verified', verified_date='2026-12-08', jobs=len(state['jobs']),
                    evaluation_episodes=620, wall_hours=(state['completed_unix']-begin)/3600,
                    started_est=datetime.fromtimestamp(begin,local).isoformat(),
                    completed_est=datetime.fromtimestamp(state['completed_unix'],local).isoformat(),
                    native_training_actions=sum(r['native_actions'] for r in training),
                    groups=groups, evaluations=evaluations, training=training, recovered_interruptions=interruptions,
                    protocol_sha256=sha256(study/'protocol.json'),
                    interpretation='C has three training seeds; A/B and each continuation have one. '
                                   'Continuations add training to existing SB3 policies. Scenario seeds hold '
                                   'layouts fixed, while Minecraft dynamics can vary. The 42-kill evaluation '
                                   'episode was logged without video recording.')
    write_json(output/'summary.json', summary)
    for name, rows in [('learning-curve-bins.csv', curves), ('retained-training-episodes.csv', retained_episodes)]:
        with (output/name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with zipfile.ZipFile(output/'training-source.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for name, digest in protocol['source_sha256'].items():
            source = study/'source'/name
            assert sha256(source)==digest
            archive.write(source,name)
    for name in ('summary.json','learning-curve-bins.csv','retained-training-episodes.csv','training-source.zip'):
        copied[name]=sha256(output/name)
    write_json(output/'manifest.json',dict(files=copied, source_snapshot_sha256=protocol['source_sha256'],
                note='Raw attempts are retained. Learning curves omit episodes beyond a resumed checkpoint to avoid double-counting discarded work.'))
    print(json.dumps(dict(jobs=len(state['jobs']),episodes=620,native_actions=summary['native_training_actions'],
                          exported_files=len(copied),output=str(output)),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=ROOT/'runs/native-ppo-study-20261207')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/native-ppo-20261207/study')
    args=parser.parse_args()
    export(args.study,args.output)
