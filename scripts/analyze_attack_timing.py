"""look at saved ticks to check bonk cooldowns, no replaying fights or new training"""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from combat_rl.native_io import sha256, write_json


def analyze_episode(rows, *, window=3, cooldown_ticks=12):
    """match each report to the latest attack button press inside this episode
    we dont know the gap before the very first press
    only link damage to that press if the report is inside the lag window we picked
    one press counts as at most one success, even when a sweep bonks several guys
    the presses and reports are what the client saw
    """
    requests = []
    previous = None
    unassigned_damage, unassigned_events, unassigned_crits = 0., 0, 0
    last_tick = 0
    for row in rows:
        tick = row['tick']
        if tick != last_tick+1:
            raise ValueError('Expected consecutive ticks starting at one')
        last_tick = tick
        if row['attack']:
            if previous is None:
                gap = None
            else:
                gap = tick - previous
            if gap is None:
                group = 'first_unknown'
            else:
                if gap >= cooldown_ticks:
                    group = 'cooldown_spaced'
                else:
                    group = 'early'
            requests.append(dict(tick=tick, interval_ticks=gap, group=group, damage=0., critical_cues=0,
                                 followup_complete=tick+window<=rows[-1]['tick']))
            previous = tick
        damage, crit = row['damage'], row['crit']
        if damage < -1e-8 or crit < 0:
            raise ValueError('Counters decreased within an episode')
        if requests and tick-requests[-1]['tick']<=window:
            requests[-1]['damage'] += max(0.,damage)
            requests[-1]['critical_cues'] += crit
        else:
            unassigned_damage += max(0.,damage)
            unassigned_events += damage>1e-8
            unassigned_crits += crit
    groups = {}
    for name in ('cooldown_spaced','early','first_unknown'):
        selected_list = []
        for r_item in requests:
            if r_item['group'] == name:
                selected_list.append(r_item)
        selected = selected_list
        complete_list = []
        for r_item2 in selected:
            if r_item2['followup_complete']:
                complete_list.append(r_item2)
        complete = complete_list
        groups[name] = dict(requests=len(selected), complete_window_requests=len(complete),
                           damage_associated=sum(r['damage']>1e-8 for r in complete),
                           damage=sum(r['damage'] for r in complete),
                           critical_cues=sum(r['critical_cues'] for r in complete),
                           damage_and_crit=sum(r['damage']>1e-8 and r['critical_cues']>0 for r in complete),
                           censored_requests=len(selected)-len(complete))
    return dict(groups=groups, attack_requests=len(requests), total_damage=sum(r['damage'] for r in rows),
                critical_cues=sum(r['crit'] for r in rows),
                positive_damage_ticks=sum(r['damage']>1e-8 for r in rows),
                unassigned_damage=unassigned_damage, unassigned_damage_ticks=unassigned_events,
                unassigned_critical_cues=unassigned_crits,
                interval_counts=dict(Counter(str(r['interval_ticks']) for r in requests)), requests=requests)


def read_video(path):
    with path.open(newline='') as stream:
        raw = list(csv.DictReader(stream))
    assert int(raw[0]['frame'])==0
    rows = []
    for previous, row in zip(raw,raw[1:]):
        tick = int(row['frame'])
        assert int(row['decision'])==(tick-1)//4
        rows.append(dict(tick=tick, attack=int(row['attack']) if (tick-1)%4==0 else 0,
                         damage=float(row['damage_dealt'])-float(previous['damage_dealt']),
                         crit=int(row['critical_sound_events'])-int(previous['critical_sound_events'])))
    return {52002:rows}


def read_trace(path):
    episodes = defaultdict(list)
    with gzip.open(path,'rt',newline='') as stream:
        for row in csv.DictReader(stream):
            episodes[int(row['scenario_seed'])].append(dict(tick=int(row['tick']),attack=int(row['attack']),
                damage=float(row['damage_dealt']),crit=int(row['critical_cue'])))
    return dict(episodes)


def aggregate(episodes):
    result = dict(episodes=len(episodes))
    for group in ('cooldown_spaced','early','first_unknown'):
        rows_list = []
        for episode_item in episodes:
            rows_list.append(episode_item['groups'][group])
        rows = rows_list
        totals = {key:sum(r[key] for r in rows) for key in rows[0]}
        denom = totals['complete_window_requests']
        totals.update(damage_association_percent=100*totals['damage_associated']/denom if denom else None,
                      mean_successful_requests_per_episode=statistics.mean(r['damage_associated'] for r in rows),
                      mean_requests_per_episode=statistics.mean(r['complete_window_requests'] for r in rows),
                      damage_per_request=totals['damage']/denom if denom else None)
        result[group]=totals
    for key in ('attack_requests','total_damage','critical_cues','positive_damage_ticks','unassigned_damage',
                'unassigned_damage_ticks','unassigned_critical_cues'):
        result[key]=sum(e[key] for e in episodes)
    return result


def main(output, traces=()):
    sources=[('showcase-42',ROOT/'sample_runs/showcase_42/frames.csv',read_video)]
    sources += [(p.parent.name,p,read_trace) for p in traces]
    if len({name for name,_,_ in sources}) != len(sources):
        raise ValueError('Use uniquely named parent folders for additional traces')
    output.mkdir(parents=True,exist_ok=True)
    per_episode, per_attack, records, hashes=[],[],[],{}
    for name,path,reader in sources:
        if path.resolve().is_relative_to(ROOT):
            source = path.resolve().relative_to(ROOT).as_posix()
        else:
            source = str(path.resolve())
        hashes[source]=sha256(path)
        data=reader(path)
        variants={}
        for window in (2,3,4):
            episodes=[]
            for seed,rows in data.items():
                result=analyze_episode(rows,window=window)
                requests=result.pop('requests')
                episodes.append(result)
                if window==3:
                    per_episode.append(dict(dataset=name,scenario_seed=seed,**result))
                    per_attack.extend(dict(dataset=name,scenario_seed=seed,**r) for r in requests)
            variants[str(window)]=aggregate(episodes)
        records.append(dict(dataset=name,source=source,primary=variants['3'],sensitivity=variants))
    showcase=next(r for r in records if r['dataset']=='showcase-42')['primary']
    assert showcase['attack_requests']==353 and showcase['critical_cues']==93
    assert abs(showcase['total_damage']-858.7)<1e-6
    report=dict(design='Retrospective observational analysis; no new simulator runs.',
        scope='Selected 42-kill recording and any explicitly supplied additional traces.',
        episodes=sum(r['primary']['episodes'] for r in records),
        method=dict(cooldown_ticks=12,game_ticks_per_second=20,iron_sword_attack_speed=1.6,
          rationale='Cooldown T=20/1.6=12.5 ticks; damage strength uses min(1,(elapsed+0.5)/T), making a 12-tick gap sufficient in the documented formula. The counter itself was not logged.',
          source='https://minecraft.wiki/w/Melee_attack',primary_feedback_window_ticks=[0,3],sensitivity_windows=[2,3,4],
          classification='Gap since prior requested attack: at least 12 ticks versus shorter. First request excluded from this comparison.',
          success='At least one positive player-attributed damage increment linked to the most recent request within the feedback window; one success per request.',
          censoring='Requests without a complete follow-up window at episode end are excluded from rate denominators.',
          limits='Damage/cue feedback can lag; missing damage can reflect aim, range, invulnerability or rejected inputs. Request spacing is a cooldown proxy, not a logged server cooldown. Observational timing groups also differ in combat context; no causal effect of waiting is isolated.'),
        manual_review=dict(source='Project author review reported December 8, 2026',observation='Critical strikes appeared very consistent in the recorded 42-kill sequence.',type='qualitative observation'),
        inputs_sha256=hashes,records=records)
    write_json(output/'summary.json',report)
    write_json(output/'episodes.json',per_episode)
    with gzip.open(output/'attacks.csv.gz','wt',newline='') as stream:
        writer=csv.DictWriter(stream,list(per_attack[0]))
        writer.writeheader()
        writer.writerows(per_attack)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    focus_list = []
    for record_item in records:
        focus_list.append(record_item['dataset'])
    focus = focus_list
    labels_list = []
    for name_item in focus:
        labels_list.append('42-kill video' if name_item == 'showcase-42' else name_item)
    labels = labels_list
    fig,ax=plt.subplots(figsize=(8.5,3.6),layout='constrained')
    for shift,group,color,label in [(-.19,'cooldown_spaced','#315e9b','At least 12 ticks'),(.19,'early','#9a5634','Under 12 ticks')]:
        values=[next(r for r in records if r['dataset']==name)['primary'][group]['damage_association_percent'] or 0 for name in focus]
        bars=ax.bar([i+shift for i in range(len(focus))],values,.36,label=label,color=color)
        ax.bar_label(bars,fmt='%.1f%%',fontsize=8,padding=2)
    ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Requests followed by damage (%)',ylim=(0,100))
    ax.legend(frameon=False,loc='upper right')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
    ax.set_axisbelow(True)
    fig.savefig(output/'attack-timing.pdf')
    fig.savefig(output/'attack-timing.png',dpi=180)
    plt.close(fig)
    for record in records:
        if record['dataset'] in focus:
            print(record['dataset'],json.dumps(record['primary']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/attack-timing')
    parser.add_argument('--trace',type=Path,action='append',default=[],help='Additional behavior ticks.csv.gz; repeat for multiple datasets')
    args=parser.parse_args()
    main(args.output,args.trace)
