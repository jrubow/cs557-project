"""read episode logs, put them in bins and draw the training squiggles
use episodes.csv from our PPO or the converted old logs
this does not import a trainer or start Minecraft
"""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np


EPISODE_FIELDS = ['total_steps', 'episode_return', 'length', 'waves_completed', 'kills',
                  'success', 'damage_dealt', 'damage_taken', 'elapsed_seconds',
                  'terminal_reason', 'wave_target']
UPDATE_FIELDS = ['total_steps', 'native_steps', 'updates', 'wall_seconds', 'policy_loss',
                 'value_loss', 'entropy', 'approx_kl', 'clip_fraction', 'loss', 'grad_norm']


def read_episodes(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        missing = set(EPISODE_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing episode columns {sorted(missing)}')
        rows = list(reader)
    previous = -1
    for row in rows:
        step = int(row['total_steps'])
        if step <= previous or int(row['length']) <= 0:
            raise ValueError(f'{path}: non-increasing action count or invalid episode length')
        previous = step
    return rows


def episode_bins(rows, *, width=50_000, end_step=None, overflow='drop'):
    """put finished episodes into equal-size action bins
    drop keeps the poster's exact 1M window, fold keeps the last rollout's little overshoot
    that fold choice is what the paper used
    missing numbers stay blank, they do not turn into zeros
    trim interrupted attempts at the checkpoint we kept before calling this
    """
    if width <= 0 or overflow not in ('drop', 'fold'):
        raise ValueError('Invalid bin width or overflow policy')
    if end_step is not None and (end_step <= 0 or end_step % width):
        raise ValueError('The endpoint must be a positive multiple of the bin width')
    grouped = defaultdict(list)
    for row in rows:
        step = int(row['total_steps'])
        if step <= 0:
            raise ValueError('Episode action counts must be positive')
        if end_step is not None and step > end_step and overflow == 'drop':
            continue
        end = ((step + width - 1) // width) * width
        if end_step is not None:
            end = min(end, end_step)
        grouped[end].append(row)
    result = []
    for end, episodes in sorted(grouped.items()):
        record = dict(end_step=end, episodes=len(episodes))
        for source, target in [('waves_completed', 'waves'), ('kills', 'kills')]:
            values_list = []
            for r_item2 in episodes:
                if r_item2.get(source, '') != '':
                    values_list.append(float(r_item2[source]))
            values = values_list
            # missing a number, dont quietly average only whichever episodes have it
            if len(values) == len(episodes):
                record[target] = statistics.mean(values)
            else:
                record[target] = ''
        result.append(record)
    return result


def curve_statistics(rows, condition, metric, *, expected_seeds=None):
    selected_list = []
    for r_item in rows:
        if r_item['condition'] == condition:
            selected_list.append(r_item)
    selected = selected_list
    origins = {r['implementation'] for r in selected if r.get('implementation')}
    if len(origins) > 1:
        raise ValueError('Plot implementations separately; do not pool their training seeds')
    seeds = sorted({int(r['seed']) for r in selected})
    if not seeds or (expected_seeds is not None and len(seeds) != expected_seeds):
        raise ValueError(f'{condition}: unexpected number of training seeds')
    points = {}
    for row in selected:
        key = (int(row['seed']), int(row['end_step']))
        if key in points:
            raise ValueError(f'Duplicate seed/bin: {key}')
        points[key] = row[metric]
    steps = sorted({key[1] for key in points})
    if any((seed, step) not in points for seed in seeds for step in steps):
        raise ValueError('Training seeds cover different action bins')
    values = np.array([[float(points[seed, step]) for step in steps] for seed in seeds])
    return np.array(steps), values.mean(axis=0), (values.std(axis=0, ddof=1) if len(seeds)>1 else np.zeros(len(steps)))


def plot_curve(axis, rows, condition, metric, *, color, expected_seeds=None,
               linewidth=1.6, linestyle='-', shade=True, alpha=.12,
               shade_linewidth=None, scale=1e6, label=None):
    steps, mean, sd = curve_statistics(rows, condition, metric, expected_seeds=expected_seeds)
    x = steps / scale
    axis.plot(x, mean, color=color, linewidth=linewidth, linestyle=linestyle,
              label=condition if label is None else label)
    if shade:
        if shade_linewidth is None:
            kwargs = {}
        else:
            kwargs = {'linewidth': shade_linewidth}
        axis.fill_between(x, np.maximum(0, mean-sd), mean+sd, color=color, alpha=alpha, **kwargs)
    return x, mean, sd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', nargs='+', required=True, type=Path,
                        help='Canonical log directories, one uninterrupted session per run')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--bin-width', type=int, default=50_000)
    parser.add_argument('--end-step', type=int)
    parser.add_argument('--overflow', choices=['drop', 'fold'], default='drop')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    curves = []
    for index, directory in enumerate(args.runs):
        schema = directory/'log-schema.json'
        if schema.exists():
            meta = json.loads(schema.read_text())
            identity = meta.get('identity', {})
            origin = meta['implementation']
        else:
            identity = json.loads((directory/'config.json').read_text())
            origin = 'project-owned-ppo'
        condition = identity.get('condition', directory.name)
        seed = identity.get('seed', 0)
        rows = episode_bins(read_episodes(directory/'episodes.csv'), width=args.bin_width,
                            end_step=args.end_step, overflow=args.overflow)
        group = f'{origin}: {condition}'
        curves.extend(dict(condition=group, seed=seed, implementation=origin, **r) for r in rows)
    for index, condition in enumerate(sorted({r['condition'] for r in curves})):
        for axis, metric in zip(axes, ('waves', 'kills')):
            if any(r[metric] == '' for r in curves if r['condition']==condition):
                continue
            plot_curve(axis, curves, condition, metric, color=f'C{index % 10}')
    for axis, metric in zip(axes, ('Waves cleared', 'Kills')):
        axis.set(xlabel='Training actions (millions)', ylabel=metric)
        axis.grid(axis='y', alpha=.2)
        if axis.lines:
            axis.legend(fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
