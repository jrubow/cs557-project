"""Rebuild paper tables/figures from the frozen project exports, without Minecraft."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INPUTS = {}


def read_json(name):
    path = ROOT / name
    INPUTS[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(name):
    path = ROOT / name
    INPUTS[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def table(name, rows):
    (HERE / 'tables' / name).write_text('\n'.join(rows) + '\n\\bottomrule\n', encoding='utf-8')


def pm(mean, sd):
    return f'${mean:.2f} \\pm {sd:.2f}$' if sd is not None else f'{mean:.2f}'


def main():
    (HERE / 'figures').mkdir(exist_ok=True)
    (HERE / 'tables').mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    original = read_json('reports/study-20261121/results.json')
    labels = ['A, 1M', 'B, 1M', 'C, 1M', 'C, 2M', 'Random, full',
              'Random, restricted', 'Scripted, full', 'Scripted, restricted']
    rows = []
    for label, r in zip(labels, original['groups']):
        rows.append(f"{label} & {pm(r['waves_completed_mean'], r['waves_completed_sd'])} & "
                    f"{pm(r['kills_mean'], r['kills_sd'])} & {r['successes']}/{r['episodes']} \\\\")
    table('original.tex', rows)
    assert sum(r['episodes'] for r in original['runs']) == 800
    assert sum(r['successes'] for r in original['runs']) == 0

    summary = read_json('reports/poster-20261129/analysis-summary.json')
    times = read_json('reports/poster-20261129/completion-times.json')
    times = {r['model']: r for r in times['records']}
    rows = []
    for seed in range(3):
        for key, label in [(f'parent_2M_seed{seed}', f'C/2M, seed {seed}'),
                           (f'survival10_4M_seed{seed}', f'Survival/4M, seed {seed}')]:
            r = summary['final_test'][key]
            t = times[key]['mean_seconds']
            time = '--' if t is None else f'{t:.2f}'
            rows.append(f"{label} & {r['waves']:.2f} & {r['kills']:.2f} & {r['wins']}/{r['episodes']} & {time} \\\\")
    r = summary['final_test']['batch_plus1M_seed0']
    rows.append(f"Batch +1M, seed 0 & {r['waves']:.2f} & {r['kills']:.2f} & {r['wins']}/{r['episodes']} & {times['batch_plus1M_seed0']['mean_seconds']:.2f} \\\\")
    table('reserved.tex', rows)
    assert sum(r['episodes'] for r in summary['final_test'].values()) == 350
    assert sum(r['wins'] for k, r in summary['final_test'].items() if k.startswith('survival')) == 24

    equipment = read_json('reports/poster-20261129/equipment-summary.json')
    gear_names = ['Iron reference', 'Wooden sword', 'Diamond sword', 'Leather armor', 'Diamond armor']
    table('equipment.tex', [f"{label} & {r['wins']}/{r['episodes']} & {pm(r['mean'], r['sd'])} & {r['kills_mean']:.2f} \\\\"
                             for label, r in zip(gear_names, equipment)])
    assert sum(r['episodes'] for r in equipment) == 300

    native = read_json('reports/native-ppo-20261207/study/summary.json')
    assert native['evaluation_episodes'] == 620 and native['jobs'] == 21
    groups = {(r['condition'], r['implementation']): r for r in native['groups']}
    rows = []
    for condition in ('A', 'B', 'C'):
        own = groups[(condition, 'project-owned PPO')]
        ref = groups[(condition, 'earlier reference')]
        rows.append(f"{condition} ({own['training_seeds']}) & {pm(own['mean_waves'],own['sd_waves'])} & "
                    f"{pm(ref['mean_waves'],ref['sd_waves'])} & {own['mean_kills']:.2f} & {ref['mean_kills']:.2f} \\\\")
    table('native.tex', rows)
    curves = read_csv('reports/native-ppo-20261207/study/learning-curve-bins.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.35), layout='constrained')
    for condition, color, style in [('A', '#9a5634', ':'), ('B', '#20705b', '--'), ('C', '#315e9b', '-')]:
        for ax, metric, title in zip(axes, ['waves', 'kills'], ['Completed waves during training', 'Zombie kills during training']):
            bins = sorted({int(r['end_step']) for r in curves if r['condition'] == condition})
            values = [[float(r[metric]) for r in curves if r['condition'] == condition and int(r['end_step']) == b] for b in bins]
            assert all(len(v) == (3 if condition == 'C' else 1) for v in values)
            means = np.array([statistics.mean(v) for v in values])
            sd = np.array([statistics.stdev(v) if len(v)>1 else 0 for v in values])
            x = np.array(bins) / 1e6
            ax.plot(x, means, color=color, linestyle=style, label=condition, lw=1.6)
            if condition == 'C':
                ax.fill_between(x, np.maximum(0, means-sd), means+sd, color=color, alpha=.12)
            ax.set(title=title, xlabel='Training actions (millions)', xlim=(0, 1.01))
    for ax in axes:
        ax.axvline(.1, color='0.5', linestyle=':', lw=.8)
        ax.axvline(.3, color='0.5', linestyle=':', lw=.8)
        ax.grid(axis='y', color='0.9', linewidth=.5)
        ax.legend(loc='upper left', ncol=3, frameon=False)
    fig.savefig(HERE / 'figures/learning-curves.pdf')
    plt.close(fig)

    behavior = read_json('reports/final-study-20261122/behavior-summary.json')
    history = sorted([r for r in behavior['records'] if r['name'].startswith('history-')], key=lambda r: r['steps'])
    assert len(history) == 10
    fig, axes = plt.subplots(2, 2, figsize=(7.12, 3.85), layout='constrained')
    metrics = [('aligned_percent', 'Attacks in geometric aiming band (%)'),
               ('crit_per100', 'Critical sound cues per 100 attack requests'),
               ('retreat_per_minute', 'Unanswered retreat windows / game minute'),
               ('near_wall_percent', 'Observed ticks near walls (%)')]
    x = np.array([r['steps'] for r in history]) / 1e6
    for ax, (key, title) in zip(axes.flat, metrics):
        ax.plot(x, [r[key] for r in history], 'o-', color='#315e9b', lw=1.3, markersize=3.5)
        ax.axvline(2, color='0.55', linestyle='--', lw=.8)
        ax.set_xscale('log')
        ax.set_xticks([.01, .1, .5, 1, 2, 5], ['0.01', '0.1', '0.5', '1', '2', '5'])
        ax.set(title=title, xlabel='Training actions (millions; log scale)', ylim=(0, None))
        ax.grid(axis='y', color='0.9', linewidth=.5)
    axes[0, 1].annotate('First sampled cues\nat 102,400 actions', xy=(.1024, .23283),
                        xytext=(.028, 13.5), fontsize=7,
                        arrowprops={'arrowstyle': '->', 'lw': .7, 'color': '0.25'})
    fig.savefig(HERE / 'figures/behavior-history.pdf')
    plt.close(fig)

    calibration = read_json('reports/meeting-20261125/evidence/cs557-endless-calibration-recovery/calibration.json')
    rows = []
    for key, label in [('timed2', 'Timed, 2 s'), ('timed4', 'Timed, 4 s'), ('timed6', 'Timed, 6 s'),
                       ('batch1', 'Batch of 1'), ('batch2', 'Batch of 2'), ('batch3', 'Batch of 3'), ('batch5', 'Batch of 5')]:
        r = calibration['profiles'][key]
        rows.append(f"{label} & {r['mean_kills']:.1f} & {r['median_kills']:.1f} & {r['median_seconds']:.2f} \\\\")
    table('calibration.tex', rows)
    batch = read_json('reports/final-study-20261122/batch-evidence.json')
    table('batch.tex', [f"{r['label']} & {r['parent']['mean_kills']:.2f} & {r['selected']['mean_kills']:.2f} \\\\"
                        for r in batch['samples']])
    human = read_json('reports/poster-20261129/human-comparison/human-result.json')
    agent = read_json('reports/meeting-20261125/media/batch-42-kills.episode.json')
    read_json('reports/poster-20261129/hardware-summary.json')
    read_json('reports/final-study-20261122/critical-controls.json')
    read_json('reports/poster-20261129/behavior-milestones.json')
    assert human['kills'] == 42 and human['batches_completed'] == 14
    timing = read_json('reports/attack-timing-20261208/summary.json')
    endless_timing = next(r['primary'] for r in timing['records'] if r['dataset'] == 'batch-selected')
    assert endless_timing['episodes'] == 20
    assert endless_timing['cooldown_spaced']['damage_associated'] == 1376
    assert endless_timing['early']['damage_associated'] == 8
    (HERE / 'source-manifest.json').write_text(json.dumps({'input_sha256': INPUTS,
        'checks': {'original_test_episodes': 800, 'reserved_test_episodes': 350,
                   'equipment_episodes': 300, 'checkpoint_history_models': 10,
                   'recorded_human_kills': 42, 'native_study_episodes': 620},
        'note': 'Regeneration reads completed experimental exports; it performs no training or testing.'}, indent=2)+'\n', encoding='utf-8')
    print('Built paper figures, tables and source manifest.')


if __name__ == '__main__':
    main()
