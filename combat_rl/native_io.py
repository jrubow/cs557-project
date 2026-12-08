"""Small persistence/provenance helpers for the project-owned PPO study."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import shutil
import sys
import time


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    for attempt in range(15):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 14:
                raise
            time.sleep(.1)


def source_hashes(root=None):
    root = Path(root or Path(__file__).resolve().parents[1])
    files = list((root/'combat_rl').glob('*.py')) + list((root/'configs').glob('*.json'))
    files += [root/'scripts'/name for name in ('windows_run.py', 'run_native_study.py')]
    return {p.relative_to(root).as_posix(): sha256(p) for p in sorted(files) if p.is_file()}


def runtime_metadata():
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root,
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    versions = {p: importlib.metadata.version(p) for p in ('torch', 'numpy', 'gymnasium', 'craftground')}
    return dict(python=sys.version, packages=versions, git_revision=revision, source_sha256=source_hashes(root))


def save_checkpoint(agent, path, metadata):
    path = Path(path)
    # Preserve the last valid save across a crash between replacing .pt and .json.
    # If interrupted while copying this backup, the current latest is still valid.
    sidecar = path.with_suffix('.json')
    if path.name == 'latest.pt' and path.exists() and sidecar.exists():
        previous = json.loads(sidecar.read_text(encoding='utf-8'))
        if sha256(path) == previous.get('checkpoint_sha256'):
            shutil.copyfile(path, path.with_name('previous.pt'))
            write_json(path.with_name('previous.json'), previous)
    record = dict(metadata, implementation='project-owned-ppo', timesteps=agent.total_steps,
                  native_training_steps=agent.native_steps, native_updates=agent.updates)
    agent.save(path, record)
    write_json(path.with_suffix('.json'), dict(record, checkpoint_sha256=sha256(path)))


def make_environment(config, condition, task_spec=None, *, evaluation=False, port=8000):
    if task_spec:
        from .endless import EndlessCombatEnv
        return EndlessCombatEnv(config, condition, port=port, **task_spec)
    from .env import CombatEnv
    return CombatEnv(config, condition, evaluation=evaluation, port=port)
