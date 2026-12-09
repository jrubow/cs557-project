"""save the PPO stuff and remember where it came from"""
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
    files += list((root/'scripts').glob('*.py'))
    result_dict = {}
    for p_item in sorted(files):
        if p_item.is_file():
            entry_key = p_item.relative_to(root).as_posix()
            entry_value = sha256(p_item)
            result_dict[entry_key] = entry_value
    return result_dict


def runtime_metadata():
    root = Path(__file__).resolve().parents[1]
    try:
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root,
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    versions_dict = {}
    for p_item2 in ('torch', 'numpy', 'gymnasium', 'craftground'):
        entry_key2 = p_item2
        entry_value2 = importlib.metadata.version(p_item2)
        versions_dict[entry_key2] = entry_value2
    versions = versions_dict
    return dict(python=sys.version, packages=versions, git_revision=revision, source_sha256=source_hashes(root))


def save_checkpoint(agent, path, metadata):
    path = Path(path)
    # keep the last good save in case it crashes between saving .pt and .json
    # if the backup copy gets interrupted, the current latest save is still okay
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
