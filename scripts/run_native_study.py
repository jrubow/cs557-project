"""Prepare or manually launch a serial, resumable study of project-owned PPO.

Preparation only writes files. --run is the explicit start signal. Optional time
budgets save and pause; a 10-minute *lack of progress* triggers recovery.
"""
import argparse
import csv
import ctypes
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import time

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from combat_rl.native_io import sha256, write_json
from scripts.windows_run import supervise


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def make_jobs(profile):
    # C receives three seeds in the compact study; A/B are exploratory single-
    # seed contrasts. Full repeats all nine original combinations.
    settings = [('C', 0), ('A', 0), ('B', 0), ('C', 1), ('C', 2)]
    if profile == 'full':
        settings += [('A', 1), ('B', 1), ('A', 2), ('B', 2)]
    jobs = []
    for condition, seed in settings:
        name = f'fresh_{condition}_seed{seed}'
        jobs.append(dict(id=name, kind='train', condition=condition, seed=seed, target=1_000_000))
    # Existing strong policies test whether the independent learner can continue
    # training them. These retain SB3 ancestry and are never called from-scratch.
    for source in ('survival10_4M_seed0', 'batch_plus1M_seed0'):
        name = 'continue_'+source
        jobs.append(dict(id=name, kind='train', import_name=source, additional=100_352))
    # All configurations are fixed before this new test is opened. No development
    # selection is performed in this queue. Training and old test seeds are disjoint.
    for condition, seed in settings:
        name = f'fresh_{condition}_seed{seed}'
        jobs.append(dict(id='test_'+name, kind='evaluate', parent=name, first_seed=400_000, episodes=50))
        jobs.append(dict(id=f'reference_{condition}_seed{seed}', kind='evaluate',
                         import_name=f'{condition}_1M_seed{seed}', first_seed=400_000, episodes=50))
    for source in ('survival10_4M_seed0', 'batch_plus1M_seed0'):
        first = 410_000 if source.startswith('survival') else 420_000
        for label, origin in [('before', dict(import_name=source)), ('after', dict(parent='continue_'+source))]:
            jobs.append(dict(id=f'{label}_{source}', kind='evaluate', first_seed=first, episodes=30, **origin))
    return jobs


def prepare(path, profile):
    if path.exists():
        raise FileExistsError(f'Choose a new study directory: {path}')
    from combat_rl.import_sb3 import import_checkpoint
    from combat_rl.native_io import save_checkpoint
    import torch
    torch.set_num_threads(1)
    path.mkdir(parents=True)
    source = path/'source'
    paths = []
    for folder in ('combat_rl', 'scripts', 'configs'):
        paths += [p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py', '.json')]
    paths += [ROOT/'pyproject.toml']
    hashes = {}
    for item in paths:
        relative = item.relative_to(ROOT)
        target = source/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item, target)
        hashes[relative.as_posix()] = sha256(target)
    jobs = make_jobs(profile)
    imports = {}
    for name in sorted({j['import_name'] for j in jobs if 'import_name' in j}):
        original = ROOT/'reports/meeting-20261125/checkpoints'/name/'final.zip'
        agent, record = import_checkpoint(original)
        output = path/'imports'/f'{name}.pt'
        save_checkpoint(agent, output, record)
        imports[name] = dict(path=str(output), sha256=sha256(output), total_steps=agent.total_steps,
                             origin=record['origin'])
    for job in jobs:
        if job['kind'] == 'train' and 'import_name' in job:
            job['target'] = imports[job['import_name']]['total_steps']+job.pop('additional')
    protocol = dict(schema=1, prepared_unix=time.time(), profile=profile, study=str(path),
                    python=sys.executable, source_sha256=hashes, imports=imports, jobs=jobs,
                    training_actions=sum(j['target']-imports[j['import_name']]['total_steps']
                                         if 'import_name' in j else j['target']
                                         for j in jobs if j['kind']=='train'),
                    port=8000, stall_seconds=600, max_attempts=3,
                    hypothesis='Check independent PPO learning and continued combat training under fixed settings.',
                    analysis='Compare per-policy means. C has three fresh seeds; compact A/B have one each. '
                             'Reference imports retain SB3 provenance. Scenario seeds repeat layouts, '
                             'while Minecraft internal dynamics can differ.',
                    selection='All jobs and budgets fixed before opening the new tests; no result-dependent selection.',
                    start_policy='Manual launch only. No scheduling or automatic background trigger.')
    write_json(path/'protocol.json', protocol)
    write_json(path/'status.json', dict(phase='ready_waiting_for_user', jobs={}, protocol_sha256=sha256(path/'protocol.json')))
    print(json.dumps(dict(study=str(path), phase='ready_waiting_for_user', training_actions=protocol['training_actions'],
                          jobs=len(jobs)), indent=2))


def verify_sources(path, protocol):
    for relative, digest in protocol['source_sha256'].items():
        if sha256(path/'source'/relative) != digest:
            raise RuntimeError(f'Snapshot was edited: {relative}. Prepare a new study for code changes.')
    for name, record in protocol['imports'].items():
        if sha256(record['path']) != record['sha256']:
            raise RuntimeError(f'Imported checkpoint changed: {name}')
    for name, record in protocol.get('native_inputs', {}).items():
        if sha256(record['path']) != record['sha256'] or not valid_checkpoint(Path(record['path'])):
            raise RuntimeError(f'Reused native checkpoint changed: {name}')


def ensure_idle(port):
    with socket.socket() as connection:
        connection.settimeout(.5)
        if connection.connect_ex(('127.0.0.1', port)) == 0:
            raise RuntimeError(f'Port {port} is occupied. Close the existing Minecraft session first.')
    for process in psutil.process_iter(['name', 'cmdline']):
        if (process.info['name'] or '').lower() in ('java.exe', 'javaw.exe'):
            command = ' '.join(process.info['cmdline'] or []).lower()
            if any(token in command for token in ('craftground', 'minecraft', 'net.fabricmc')):
                raise RuntimeError(f'A Minecraft Java process is already running (PID {process.pid}).')


def runtime_environment():
    prefix = Path(sys.executable).parent
    java_home = prefix/'Library/lib/jvm'
    if not (java_home/'bin/java.exe').exists():
        raise RuntimeError('Use the CS557 Conda Python containing Java 21.')
    env = os.environ.copy()
    env.update(CONDA_PREFIX=str(prefix), JAVA_HOME=str(java_home), CMAKE_PREFIX_PATH=str(prefix/'Library'),
               GRADLE_USER_HOME=str(prefix/'gradle-cache'), PYTHONUNBUFFERED='1', PYTHONUTF8='1',
               CS557_SUPERVISED_WINDOWS='1', PYTHONPATH=str(ROOT))
    env['PATH'] = os.pathsep.join(str(prefix/d) for d in ('Library/lib/jvm/bin', 'Library/bin', 'Scripts', ''))+os.pathsep+env['PATH']
    return env


def valid_checkpoint(path):
    """The sidecar binds a completely saved checkpoint; incomplete writes are ignored."""
    try:
        record = read_json(path.with_suffix('.json'))
        if sha256(path) != record['checkpoint_sha256']:
            return None
        return record
    except (OSError, ValueError, KeyError):
        return None


def resume_checkpoint(directory):
    candidates = []
    for pattern in ('attempt-*/latest.pt', 'attempt-*/previous.pt', 'attempt-*/interrupted.pt', 'attempt-*/final.pt'):
        for path in directory.glob(pattern):
            record = valid_checkpoint(path)
            if record:
                candidates.append((record['timesteps'], path))
    return max(candidates, default=(None, None), key=lambda entry: entry[0])[1]


def verify_completed(job, result, model=None):
    artifact = Path(result['artifact'])
    if sha256(artifact) != result['sha256']:
        raise RuntimeError(f"Completed artifact changed: {job['id']}")
    if result.get('summary_sha256') and sha256(artifact.with_suffix('.json')) != result['summary_sha256']:
        raise RuntimeError(f"Completed metadata changed: {job['id']}")
    if job['kind'] == 'train':
        saved = valid_checkpoint(artifact)
        if not saved or saved['timesteps'] < job['target']:
            raise RuntimeError('Training checkpoint is incomplete')
    else:
        summary = read_json(artifact.with_suffix('.json'))
        with artifact.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        expected = list(range(job['first_seed'], job['first_seed']+job['episodes']))
        if ([int(row['scenario_seed']) for row in rows] != expected or summary['episodes'] != len(expected)
                or summary['model_sha256'] != sha256(model)):
            raise RuntimeError('Evaluation provenance or scenario count mismatch')
        if 'task' in job and summary.get('evaluation_task') != job['task']:
            raise RuntimeError('Evaluation task does not match the protocol')


def remaining_work_budget(protocol,state):
    """Cumulative supervised time survives manual pause/resume; reserve cleanup time."""
    if 'active_budget_seconds' not in protocol:
        return None
    used=0.
    for record in state['jobs'].values():
        for attempt in record.get('attempts',[]):
            if 'receipt' in attempt:
                used+=attempt['receipt'].get('wall_seconds',0.)
            else:
                # A crashed supervisor may leave its durable child receipt behind.
                receipt=Path(attempt['log']).with_suffix('.status.json') if attempt.get('log') else None
                if receipt and receipt.exists():
                    used+=read_json(receipt)['wall_seconds']
                else:
                    # Conservatively include unaccounted time after an abnormal exit.
                    used+=max(0.,time.time()-attempt.get('started_unix',time.time()))
    return protocol['active_budget_seconds']-protocol.get('graceful_reserve_seconds',0)-used


def run_job(path, protocol, state, job, env):
    record = state['jobs'].setdefault(job['id'], dict(attempts=[], phase='pending'))
    directory = path/'jobs'/job['id']
    directory.mkdir(parents=True, exist_ok=True)
    model = None
    if 'parent' in job:
        model = Path(state['jobs'][job['parent']]['artifact'])
    elif 'import_name' in job:
        model = Path(protocol['imports'][job['import_name']]['path'])
    if record['phase'] == 'completed':
        verify_completed(job, record, model)
        return
    # Recover a completed save if the process died before writing its queue receipt.
    checkpoint = resume_checkpoint(directory) if job['kind']=='train' else None
    if checkpoint and valid_checkpoint(checkpoint)['timesteps'] >= job['target']:
        record.update(phase='completed', artifact=str(checkpoint), sha256=sha256(checkpoint),
                      summary_sha256=sha256(checkpoint.with_suffix('.json')), recovered=True)
        return
    existing = [int(p.name.split('-')[-1]) for p in directory.glob('attempt-*') if p.is_dir()]
    first_attempt = max([len(record['attempts']), *existing])+1
    # Deliberate overnight pauses must not exhaust the failure-recovery budget.
    failures = sum(a.get('receipt', {}).get('exit_code') not in (0, 2) for a in record['attempts'])
    for index in range(first_attempt, first_attempt+max(0, protocol['max_attempts']-failures)):
        remaining=remaining_work_budget(protocol,state)
        if remaining is not None and remaining <= 0:
            record['phase']='paused'
            raise InterruptedError('Active-time budget reached; saved work retained. No additional jobs started.')
        ensure_idle(protocol['port'])
        attempt = directory/f'attempt-{index}'
        attempt.mkdir()
        log = directory/f'attempt-{index}.log'
        if job['kind'] == 'train':
            checkpoint = resume_checkpoint(directory) or model
            args = ['-m', 'combat_rl.native_train', '--steps', str(job['target']), '--run-dir', str(attempt)]
            if remaining is not None:
                args += ['--wall-seconds',str(remaining)]
            if checkpoint:
                args += ['--resume', str(checkpoint)]
                if job.get('recipe') and checkpoint == model:
                    args += ['--recipe', job['recipe']]
            else:
                args += ['--config', str(ROOT/'configs/comparison.json'), '--condition', job['condition'], '--seed', str(job['seed'])]
            heartbeat, artifact = attempt/'progress.json', attempt/'final.pt'
        else:
            artifact = attempt/'episodes.csv'
            args = ['-m', 'combat_rl.native_evaluate', '--model', str(model), '--first-seed', str(job['first_seed']),
                    '--episodes', str(job['episodes']), '--output', str(artifact)]
            if job.get('task'):
                args += ['--task', job['task']]
            heartbeat = artifact.with_suffix('.progress.json')
        args += ['--port', str(protocol['port'])]
        record['attempts'].append(dict(number=index, log=str(log), heartbeat=str(heartbeat), started_unix=time.time()))
        record['phase'] = 'running'
        state.update(phase='running', current_job=job['id'], heartbeat=str(heartbeat), pid=os.getpid())
        write_json(path/'status.json', state)
        receipt = supervise([sys.executable, *args], env, log, None,
                             heartbeat_path=heartbeat, stall_seconds=protocol['stall_seconds'])
        record['attempts'][-1]['receipt'] = receipt
        if receipt['remaining_descendant_pids'] or receipt['supervisor_errors']:
            raise RuntimeError('Child cleanup failed; inspect the receipt before continuing.')
        if receipt['exit_code'] == 2:
            record['phase'] = 'paused'
            raise InterruptedError('Training stopped after a complete rollout; restart explicitly to resume.')
        if receipt['exit_code'] == 0:
            candidate = dict(artifact=str(artifact), sha256=sha256(artifact),
                             summary_sha256=sha256(artifact.with_suffix('.json')))
            verify_completed(job, candidate, model)
            record.update(phase='completed', **candidate)
            write_json(path/'status.json', state)
            return
        record['phase'] = 'retry_pending'
        write_json(path/'status.json', state)
        time.sleep(2)
    record['phase'] = 'failed'
    raise RuntimeError(f"{job['id']} exhausted {protocol['max_attempts']} attempts. Previous checkpoints remain available.")


def run(path):
    protocol = read_json(path/'protocol.json')
    verify_sources(path, protocol)
    snapshot_script = path/'source/scripts/run_native_study.py'
    if Path(__file__).resolve() != snapshot_script.resolve():
        os.chdir(path/'source')
        os.execv(sys.executable, [sys.executable, str(snapshot_script), '--run', '--study', str(path)])
    if os.name != 'nt':
        raise RuntimeError('The supervisor is prepared for Windows.')
    import msvcrt
    with (path/'queue.lock').open('a+b') as lock:
        lock.seek(0)
        if not lock.read(1):
            lock.write(b'1')
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        state = read_json(path/'status.json')
        if state['protocol_sha256'] != sha256(path/'protocol.json'):
            raise RuntimeError('Protocol changed after preparation.')
        env = runtime_environment()
        # Keep the PC awake while this process lives; no persistent power-setting change.
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            for job in protocol['jobs']:
                if (path/'STOP_AFTER_CURRENT').exists():
                    state.update(phase='paused_between_jobs')
                    break
                run_job(path, protocol, state, job, env)
                write_json(path/'status.json', state)
            else:
                state.update(phase='completed', completed_unix=time.time())
                rows = []
                for job in protocol['jobs']:
                    if job['kind']=='evaluate':
                        result = read_json(Path(state['jobs'][job['id']]['artifact']).with_suffix('.json'))
                        rows.append(dict(job=job['id'], episodes=result['episodes'], mean_waves=result['mean_waves'],
                                         mean_kills=result['mean_kills'], wins=result['wins'], model_sha256=result['model_sha256']))
                write_json(path/'results.json', dict(protocol_sha256=state['protocol_sha256'], results=rows))
                if protocol.get('profile') in ('eight-seed-native','five-seed-deadline'):
                    from scripts.summarize_native_eight_seed import summarize
                    summarize(path)
        except (Exception, KeyboardInterrupt) as error:
            state.update(phase='paused' if isinstance(error, (InterruptedError, KeyboardInterrupt)) else 'failed', error=repr(error))
            raise
        finally:
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            state['updated_unix'] = time.time()
            write_json(path/'status.json', state)
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--prepare', action='store_true')
    choice.add_argument('--run', action='store_true')
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--profile', choices=['overnight', 'full'], default='overnight')
    args = parser.parse_args()
    path = args.study.resolve()
    if args.prepare:
        prepare(path, args.profile)
    else:
        run(path)


if __name__ == '__main__':
    main()
