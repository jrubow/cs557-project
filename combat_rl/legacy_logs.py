"""One-time, verified SB3 CSV conversion. Graph code only reads canonical logs."""
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from .training_curves import EPISODE_FIELDS, UPDATE_FIELDS


EPISODE_MAP = {'r': 'episode_return', 'l': 'length', 't': 'wall_seconds'}
UPDATE_MAP = {
    'time/total_timesteps': 'total_steps', 'time/time_elapsed': 'wall_seconds',
    'time/fps': 'fps', 'time/iterations': 'rollout_iterations',
    'rollout/ep_rew_mean': 'episode_return_mean', 'rollout/ep_len_mean': 'length_mean',
    'combat/wave_target': 'wave_target_mean', 'combat/waves_completed': 'waves_mean',
    'combat/kills': 'kills_mean', 'combat/success': 'success_rate',
    'survival/kills': 'kills_mean', 'survival/batches_completed': 'batches_mean',
    'survival/elapsed_seconds': 'elapsed_seconds_mean',
    'train/policy_gradient_loss': 'policy_loss', 'train/value_loss': 'value_loss',
    'train/entropy_loss': 'entropy', 'train/approx_kl': 'approx_kl',
    'train/clip_fraction': 'clip_fraction', 'train/explained_variance': 'explained_variance',
    'train/n_updates': 'optimizer_epochs', 'train/loss': 'last_minibatch_loss',
    'train/learning_rate': 'learning_rate', 'train/clip_range': 'clip_range',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_table(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        lines = stream.readlines()
    comments = [line.rstrip('\r\n') for line in lines if line.startswith('#')]
    reader = csv.DictReader(line for line in lines if not line.startswith('#'))
    fields = reader.fieldnames
    rows = list(reader)
    if not fields or not rows or len(set(fields)) != len(fields):
        raise ValueError(f'Empty table or repeated columns: {path}')
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f'Ragged table: {path}')
    return fields, rows, comments


def write_table(path, fields, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def action_offset(progress):
    """Infer the recorded rollout size and start from every row, not folder names."""
    pairs = [(int(r['time/iterations']), int(r['time/total_timesteps'])) for r in progress]
    sizes = set()
    for (a, x), (b, y) in zip(pairs, pairs[1:]):
        if b <= a or y <= x or (y-x) % (b-a):
            raise ValueError('Inconsistent rollout counters')
        sizes.add((y-x)//(b-a))
    if len(sizes) != 1:
        raise ValueError('Cannot establish a constant rollout size')
    size = sizes.pop()
    offsets = {step-iteration*size for iteration, step in pairs}
    if len(offsets) != 1 or min(offsets)<0:
        raise ValueError('Inconsistent continuation offset')
    return offsets.pop(), size


def convert_session(progress_path, monitor_path, destination, *, identity=None):
    """Write and verify new files; leave both original files untouched."""
    progress_path, monitor_path, destination = map(Path, (progress_path, monitor_path, destination))
    update_fields, progress, update_comments = read_table(progress_path)
    episode_fields, episodes, episode_comments = read_table(monitor_path)
    if set(update_fields)-set(UPDATE_MAP):
        raise ValueError(f'Unmapped update columns: {set(update_fields)-set(UPDATE_MAP)}')
    episode_map = {key: EPISODE_MAP.get(key, key) for key in episode_fields}
    update_map = {key: UPDATE_MAP[key] for key in update_fields}
    for mapping in (episode_map, update_map):
        if len(set(mapping.values())) != len(mapping):
            raise ValueError('Column mapping is not one-to-one')
    start, rollout = action_offset(progress)
    end = int(progress[-1]['time/total_timesteps'])
    step = start
    normalized_episodes = []
    for row in episodes:
        length = int(row['l'])
        if length <= 0:
            raise ValueError('Non-positive episode length')
        step += length
        normalized_episodes.append(dict(total_steps=step, **{episode_map[k]:v for k,v in row.items()}))
    if step > end:
        raise ValueError('Completed episodes extend beyond recorded training actions')
    normalized_updates = []
    for row in progress:
        converted = {update_map[k]:v for k,v in row.items()}
        if converted.get('entropy'):
            converted['entropy'] = str(Decimal(converted['entropy']).copy_negate())
        converted['metric_steps'] = int(converted['total_steps'])-rollout if row.get('train/n_updates') else ''
        normalized_updates.append(converted)
    destination.mkdir(parents=True, exist_ok=True)
    targets = [destination/name for name in ('episodes.csv', 'updates.csv', 'log-schema.json')]
    if any(p.exists() for p in targets):
        raise FileExistsError(f'Canonical logs already exist: {destination}')
    ep_fields = list(dict.fromkeys(EPISODE_FIELDS + list(episode_map.values())))
    up_fields = list(dict.fromkeys(UPDATE_FIELDS + list(update_map.values()) + ['metric_steps']))
    write_table(targets[0], ep_fields, normalized_episodes)
    write_table(targets[1], up_fields, normalized_updates)
    metadata = dict(schema_version=1, implementation='stable-baselines3', identity=identity or {},
        starting_steps=start, final_logged_steps=end, rollout_actions=rollout,
        offset_method='Constant total_steps minus rollout_iterations * observed rollout_actions across all progress rows; one monitored environment.',
        episode_rows=len(episodes), update_rows=len(progress),
        sources=[dict(file=p.name, sha256=digest(p), columns=fields, comments=comments,
                      column_map=mapping, target=target.name)
                 for p,fields,comments,mapping,target in [
                     (monitor_path,episode_fields,episode_comments,episode_map,targets[0]),
                     (progress_path,update_fields,update_comments,update_map,targets[1])]],
        semantics={
            'total_steps': 'Lifetime environment actions, including the parent checkpoint for continuations.',
            'wall_seconds': 'Elapsed session wall time. Episode elapsed_seconds, when recorded, is in-game time.',
            'missing': 'Blank fields were not recorded; they are not measured zeros.',
            'entropy': 'Positive entropy; sign reversed from SB3 entropy_loss.',
            'native_steps': 'Blank: this session used SB3, not the project-owned trainer.',
            'updates': 'Blank: SB3 records optimizer epochs, which are retained in optimizer_epochs. rollout_iterations counts this session only.',
            'metric_steps': 'Loss metrics belong to the preceding rollout; SB3 dumps progress before updating. First row has no update metrics. The final rollout update is absent from the original log.',
            'loss': 'Blank for SB3; last_minibatch_loss preserves its last-minibatch value. Native loss averages minibatches.',
            'approx_kl': 'SB3 averages the last epoch; native PPO averages all update minibatches.',
            'episode_precision': 'Original monitor precision retained (including rounded returns); no extra precision inferred.'},
        files={p.name:digest(p) for p in targets[:2]})
    targets[2].write_text(json.dumps(metadata, indent=2)+'\n', encoding='utf-8')
    verify_session(progress_path, monitor_path, destination)
    return metadata


def verify_session(progress_path, monitor_path, destination):
    """Compare every original cell, including blanks and all extra diagnostics."""
    destination = Path(destination)
    metadata = json.loads((destination/'log-schema.json').read_text())
    for source in metadata['sources']:
        original = Path(monitor_path if source['target']=='episodes.csv' else progress_path)
        if digest(original) != source['sha256'] or digest(destination/source['target']) != metadata['files'][source['target']]:
            raise ValueError('Source or normalized log hash changed')
        fields, before, comments = read_table(original)
        _, after, _ = read_table(destination/source['target'])
        if fields != source['columns'] or comments != source['comments'] or len(before)!=len(after):
            raise ValueError('Table structure changed')
        for old, new in zip(before, after):
            for key, value in old.items():
                actual = new[source['column_map'][key]]
                same = (Decimal(value)==-Decimal(actual)) if key=='train/entropy_loss' and value else value==actual
                if not same:
                    raise ValueError(f'Changed log value: {original}, {key}')
    return metadata
