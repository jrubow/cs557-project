"""Reproduce poster figures from published episode and training logs (no simulator)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/poster-20261129"
COLORS = ["#9C4F38", "#166D86", "#448748"]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(line for line in stream if not line.startswith("#")))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9AA5AE")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E4E9ED", linewidth=1)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def behavior_milestones(inputs):
    paths=[ROOT/"reports/final-study-20261122"/name for name in
           ("behavior-summary.json", "episode-summary.json", "critical-history.json")]
    inputs.extend(paths)
    summary,episodes,crit_history=[json.loads(p.read_text()) for p in paths]
    if not summary["critical_sensor_validated"] or not crit_history["sensor_validated"]:
        raise ValueError("Critical-cue annotations require the validated sensor")
    history=sorted((r for r in summary["records"] if r["name"].startswith("history-")),key=lambda r:r["steps"])
    first_crit=next(r for r in history if r["crit_cues"]>0)
    independent_crit=next(r for r in crit_history["checkpoints"] if r["score"]["critical_sound_events"]>0)
    if first_crit["steps"]!=independent_crit["steps"]:
        raise ValueError("The two critical-cue passes disagree on the earliest sampled checkpoint")
    first_retreat=next(r for r in history if r["retreat_unanswered"]>0)
    retreat_episodes=[e for e in episodes if e["evaluation"]==first_retreat["name"]]
    if len(retreat_episodes)!=first_retreat["episodes"] or sum(e["unanswered_retreat_windows"] for e in retreat_episodes)!=first_retreat["retreat_unanswered"]:
        raise ValueError("Retreat milestone does not reproduce episode evidence")
    aim=next(r for r in history if r["name"]=="history-c1000000")
    crit_rate=100*aim["crit_cues"]/aim["attack_requests"]
    if not np.isclose(crit_rate,aim["crit_per100"]):
        raise ValueError("Endpoint crit rate does not match the recorded cue and attack counts")
    events=[
        dict(behavior="critical_hit_cues",checkpoint=first_crit["name"],steps=first_crit["steps"],
             interpretation="Earliest sampled checkpoint with a critical sound cue; not exact learning onset.",
             count=first_crit["crit_cues"],episodes=first_crit["episodes"],attack_requests=first_crit["attack_requests"],
             earlier_sampled_counts=[dict(steps=r["steps"],count=r["crit_cues"]) for r in history if r["steps"]<first_crit["steps"]],
             independent_pass_cues=independent_crit["score"]["critical_sound_events"],
             label=f"{first_crit['steps']/1000:.0f}k: crit sounds detected\n{first_crit['crit_cues']} sounds in {first_crit['episodes']} tests"),
        dict(behavior="hit_and_retreat",checkpoint=first_retreat["name"],steps=first_retreat["steps"],
             interpretation="Earliest sampled damage-dealt/no-damage-received retreat window; not proof of intent or exact onset.",
             count=first_retreat["retreat_unanswered"],episodes=first_retreat["episodes"],
             episodes_with_behavior=sum(e["unanswered_retreat_windows"]>0 for e in retreat_episodes),
             earlier_sampled_counts=[dict(steps=r["steps"],count=r["retreat_unanswered"]) for r in history if r["steps"]<first_retreat["steps"]],
             label=f"{first_retreat['steps']/1000:.0f}k: hits while backing away\nSeen in {sum(e['unanswered_retreat_windows']>0 for e in retreat_episodes)} of {first_retreat['episodes']} tests"),
        dict(behavior="aiming_progress",checkpoint=aim["name"],steps=aim["steps"],
             interpretation="Descriptive 1M endpoint, not the onset of aiming. Alignment uses a geometric band, not an exact entity raycast.",
             aligned_percent=aim["aligned_percent"],episodes=aim["episodes"],attack_requests=aim["attack_requests"],
             reference_steps=first_crit["steps"],reference_aligned_percent=first_crit["aligned_percent"],
             label=f"1M: better aim\n{aim['aligned_percent']:.0f}% of attacks in aim band"),
        dict(behavior="critical_hit_frequency",checkpoint=aim["name"],steps=aim["steps"],
             interpretation="Descriptive 1M endpoint: critical sound cues per attack request, not a verified successful-hit percentage or the exact onset of common behavior.",
             count=aim["crit_cues"],episodes=aim["episodes"],attack_requests=aim["attack_requests"],
             cues_per_100_attacks=crit_rate,
             reference_steps=first_crit["steps"],reference_count=first_crit["crit_cues"],
             reference_attack_requests=first_crit["attack_requests"],reference_cues_per_100_attacks=first_crit["crit_per100"],
             label=f"1M: more crits\n{crit_rate:.1f} crit sounds per 100 attacks")]
    result=dict(condition="C",training_seed=0,scenarios=list(range(53000,53010)),events=events,
        caveat="Separate checkpoint replays from one C seed-0 lineage, not all A/B/C runs. Sampled evidence cannot date exact learning onset. Arrow locations align the training-time axis with the C group mean; they do not measure behavior in the plotted training episodes.",
        source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    write_json(OUT/"behavior-milestones.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-only",action="store_true",help="Rebuild training/behavior figures and hardware timing using an existing analysis packet")
    args=parser.parse_args()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18, "axes.labelsize": 18,
                         "xtick.labelsize": 17, "ytick.labelsize": 16, "axes.titleweight": "bold",
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    inputs = []
    learning = []
    coverage = []
    throughput = []
    for condition in "ABC":
        for seed in range(3):
            matches = list((ROOT / f"reports/meeting-20261125/evidence/training-logs/cs557-live/{condition}_seed{seed}").glob("logs*/env0.monitor.csv"))
            if len(matches) != 1:
                raise ValueError(f"Expected one original training log: {condition} {seed}")
            path = matches[0]
            inputs.append(path)
            rows = read_csv(path)
            steps = np.cumsum([int(row["l"]) for row in rows])
            coverage.append(dict(condition=condition, training_seed=seed, completed_episodes=len(rows), last_completed_step=int(steps[-1])))
            wall_seconds=float(rows[-1]["t"])
            throughput.append(dict(condition=condition,training_seed=seed,completed_actions=int(steps[-1]),
                monitor_wall_seconds=wall_seconds,actions_per_second=float(steps[-1])/wall_seconds,
                wall_hours=wall_seconds/3600,source=path.relative_to(ROOT).as_posix()))
            for end in range(50000, 1000001, 50000):
                chosen = [r for r, step in zip(rows, steps) if end-50000 < step <= end]
                if not chosen:
                    raise ValueError("Empty training bin")
                learning.append(dict(condition=condition, training_seed=seed, end_step=end, episodes=len(chosen),
                                     waves=statistics.mean(float(r["waves_completed"]) for r in chosen),
                                     kills=statistics.mean(float(r["kills"]) for r in chosen)))
    with (OUT / "learning-curve-bins.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=learning[0]); writer.writeheader(); writer.writerows(learning)
    inventory_path=OUT/"hardware-inventory.json"
    model_path=ROOT/"reports/meeting-20261125/checkpoints/C_1M_seed0/final.json"
    inputs.extend((inventory_path,model_path))
    model=json.loads(model_path.read_text())
    hardware=dict(inventory=json.loads(inventory_path.read_text()),training_device=model["device"],
        parallel_environments=model["config"]["training"]["n_envs"],policy_layers=model["config"]["training"]["policy_layers"],
        original_training_runs=throughput,
        min_wall_hours=min(r["wall_hours"] for r in throughput),max_wall_hours=max(r["wall_hours"] for r in throughput),
        min_actions_per_second=min(r["actions_per_second"] for r in throughput),max_actions_per_second=max(r["actions_per_second"] for r in throughput),
        timing_method="Elapsed wall time in the last completed-episode monitor row, with cumulative completed environment actions as denominator. These original runs cover approximately 1M actions; unfinished final episodes and later save/cleanup are outside this window. This is end-to-end observed training throughput, not a CPU/GPU component benchmark.",
        constraint="A single-PC compute/time budget motivated the compact MLP and bounded training. No maximum model-size or alternative-hardware benchmark was performed.",
        source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in [inventory_path,model_path,*[ROOT/r["source"] for r in throughput]]})
    write_json(OUT/"hardware-summary.json",hardware)
    milestones=behavior_milestones(inputs)
    fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
    for condition, color in zip("ABC", COLORS):
        vals = np.array([[r["waves"] for r in learning if r["condition"] == condition and r["training_seed"] == seed] for seed in range(3)])
        x = np.arange(50000, 1000001, 50000)/1e6
        mean, sd = vals.mean(axis=0), vals.std(axis=0, ddof=1)
        ax.plot(x, mean, color=color, linewidth=3, label=condition)
        ax.fill_between(x, np.maximum(0, mean-sd), mean+sd, color=color, alpha=.13, linewidth=0)
        if condition=="C": c_mean=mean
    curriculum=model["config"]["environment"]["curriculum"]
    for index,(step,_) in enumerate(curriculum[1:]):
        ax.axvline(step/1e6,color="#939DA3",linestyle=":",linewidth=1.5,
                   label="More waves" if index==0 else "_nolegend_")
    for index,(start,limit) in enumerate(curriculum):
        end=curriculum[index+1][0]/1e6 if index+1<len(curriculum) else 1.035
        label="1 wave" if limit==1 else (f"All {limit} waves" if index+1==len(curriculum) else f"Up to {limit} waves")
        ax.text((start/1e6+end)/2,4.96,label,ha="center",va="top",fontsize=13.5,color="#52636C",
                bbox=dict(facecolor="white",edgecolor="none",pad=1.5))
    placements=[((.025,4.45),"left"),((.39,4.45),"left"),((1.015,3.48),"right"),((.57,.95),"left")]
    for event,(position,align) in zip(milestones["events"],placements):
        step=event["steps"]/1e6
        ax.annotate(event["label"],xy=(step,float(np.interp(step,x,c_mean))),xytext=position,
                    fontsize=14.5,ha=align,va="top",color="#20333D",linespacing=1.25,
                    bbox=dict(boxstyle="round,pad=.25",fc="white",ec="none",alpha=.95),
                    arrowprops=dict(arrowstyle="->",color="#52636C",lw=1.3,connectionstyle="angle,angleA=0,angleB=90,rad=4"))
    ax.set(xlabel="Training actions (millions)", ylabel="Waves cleared", ylim=(0, 5), xlim=(0, 1.035))
    ax.legend(ncol=4, frameon=False, loc="upper left",bbox_to_anchor=(0,1.13),fontsize=16)
    style(ax); save(fig, "learning-curves")
    if args.learning_only:
        summary=json.loads((OUT/"analysis-summary.json").read_text())
        summary["training_coverage"]=coverage
        summary["behavior_annotations"]=milestones["caveat"]
        summary["inputs"].update({p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs})
        write_json(OUT/"analysis-summary.json",summary)
        print(json.dumps(dict(behavior_milestones=[e["steps"] for e in milestones["events"]])))
        return

    summary_path = ROOT / "reports/study-20261121/summary.csv"
    inputs.append(summary_path)
    original = read_csv(summary_path)
    abc = original[:3]
    fig, ax = plt.subplots(figsize=(9.8, 4.3))
    fig.subplots_adjust(left=.11, right=.985, bottom=.12, top=.84)
    ax.bar(range(3), [float(r["waves_completed_mean"]) for r in abc], yerr=[float(r["waves_completed_sd"]) for r in abc],
           color=COLORS, width=.55, capsize=8, error_kw={"linewidth": 2})
    for i, r in enumerate(abc):
        ax.text(i, float(r["waves_completed_mean"])+float(r["waves_completed_sd"])+.22,
                f"{float(r['waves_completed_mean']):.2f}", ha="center", va="bottom", fontweight="bold", fontsize=22,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    reference = next(r for r in original if r["group"] == "heuristic full")
    reference_waves = float(reference["waves_completed_mean"])
    ax.axhline(reference_waves, color="#66717C", linestyle="--", linewidth=1.5,
               label=f"Hand-coded agent: {reference_waves:.2f}")
    fig.legend(*ax.get_legend_handles_labels(),frameon=False,loc="upper right",bbox_to_anchor=(.985,.995),fontsize=17)
    ax.set(xticks=range(3), xticklabels=["A", "B", "C"],
           ylabel="Waves cleared (out of 5)", ylim=(0, 5), xlim=(-.5, 2.5))
    style(ax); save(fig, "abc-test")

    completion = []
    final = {}
    for path in sorted((ROOT / "reports/final-study-20261122").glob("*.csv")):
        inputs.append(path)
        rows = read_csv(path)
        assert len(rows) == 50 and [int(r["scenario_seed"]) for r in rows] == list(range(200000, 200050))
        times = [float(r["elapsed_seconds"]) for r in rows if r["success"] == "True"]
        record = dict(model=path.stem, episodes=len(rows), successes=len(times),
                      mean_seconds=statistics.mean(times) if times else None,
                      median_seconds=statistics.median(times) if times else None,
                      q25_seconds=float(np.quantile(times, .25)) if times else None,
                      q75_seconds=float(np.quantile(times, .75)) if times else None)
        completion.append(record)
        final[path.stem] = dict(waves=statistics.mean(float(r["waves_completed"]) for r in rows),
                                kills=statistics.mean(float(r["kills"]) for r in rows), wins=len(times), episodes=50)
    write_json(OUT / "completion-times.json", dict(unit="in-game seconds", conditioning="Only episodes that clear all five waves", records=completion,
        caveat="Unequal success subsets: completion speed is descriptive, not an unbiased speed comparison. Original 1M/2M test had no successes, so successful-completion time is undefined."))
    with (OUT / "completion-times.csv").open("w", newline="") as stream:
        writer=csv.DictWriter(stream, fieldnames=completion[0]); writer.writeheader(); writer.writerows(completion)
    fig, ax = plt.subplots(figsize=(9.8, 4.4))
    fig.subplots_adjust(left=.11, right=.985, bottom=.12, top=.84)
    x = np.arange(3)
    parent=[final[f"parent_2M_seed{i}"]["waves"] for i in x]
    survival=[final[f"survival10_4M_seed{i}"]["waves"] for i in x]
    ax.bar(x-.17, parent, .29, label="Before: 2M actions", color="#9CAAB3")
    ax.bar(x+.17, survival, .29, label="After: 4M actions", color="#448748")
    for i in x:
        ax.text(i+.17, survival[i]+.12, f"{final[f'survival10_4M_seed{i}']['wins']}/50 wins", ha="center", va="bottom", fontsize=17)
    ax.set(xticks=x, xticklabels=["Run 1", "Run 2", "Run 3"], ylabel="Waves cleared (out of 5)", ylim=(0, 5), yticks=range(6))
    fig.legend(*ax.get_legend_handles_labels(),frameon=False,loc="upper center",bbox_to_anchor=(.55,.995),ncol=2,fontsize=17)
    style(ax); save(fig, "reserved-test")

    transfer = None
    transfer_root = OUT / "equipment"
    if (transfer_root / "status.json").exists():
        status=json.loads((transfer_root / "status.json").read_text())
        if status["state"] != "complete" or status["episodes_completed"] != 300:
            raise ValueError("Cannot publish incomplete equipment study")
        protocol=json.loads((transfer_root / "protocol.json").read_text())
        records=[]
        for profile in protocol["profiles"]:
            seed_waves=[]; seed_kills=[]; wins=0; paired=[]; completion_seconds=[]
            for seed in range(3):
                path=transfer_root / f"{profile}_seed{seed}.csv"; inputs.append(path)
                rows=read_csv(path)
                receipt=json.loads(path.with_suffix(".json").read_text())
                assert receipt["complete"] and receipt["csv_sha256"]==hashlib.sha256(path.read_bytes()).hexdigest()
                assert len(rows)==20 and [int(r["scenario_seed"]) for r in rows]==list(range(300000,300020))
                assert all(r["profile"]==profile and int(r["training_seed"])==seed for r in rows)
                assert [receipt["config"]["environment"][k] for k in ("weapon", "armor")]==protocol["profiles"][profile]
                assert all(0 <= int(r["kills"]) <= 15 and 0 <= int(r["waves_completed"]) <= 5 for r in rows)
                assert all(r["success"] in ("True", "False") and (r["success"]!="True" or int(r["waves_completed"])==5) for r in rows)
                reference=read_csv(transfer_root / f"iron_reference_seed{seed}.csv")
                seed_waves.append(statistics.mean(float(r["waves_completed"]) for r in rows))
                seed_kills.append(statistics.mean(float(r["kills"]) for r in rows))
                wins+=sum(r["success"]=="True" for r in rows)
                completion_seconds.extend(float(r["elapsed_seconds"]) for r in rows if r["success"]=="True")
                paired.append(statistics.mean(float(r["waves_completed"])-float(b["waves_completed"]) for r,b in zip(rows,reference)))
            records.append(dict(profile=profile, seed_means=seed_waves, mean=statistics.mean(seed_waves),
                                sd=statistics.stdev(seed_waves), wins=wins, episodes=60, paired_wave_gain_by_seed=paired,
                                kills_mean=statistics.mean(seed_kills), kills_sd=statistics.stdev(seed_kills),
                                successful_completion_seconds=statistics.mean(completion_seconds) if completion_seconds else None))
        transfer=records
        write_json(OUT / "equipment-summary.json", records)
        fig, ax=plt.subplots(figsize=(10,4.0),layout="constrained")
        labels=["Iron\nreference", "Wooden\nsword", "Diamond\nsword", "Leather\narmor", "Diamond\narmor"]
        ax.bar(range(5), [r["mean"] for r in records], color=["#448748", "#9C4F38", "#166D86", "#9C4F38", "#166D86"], width=.65)
        for i,r in enumerate(records):
            ax.scatter(np.array([i-.14,i,i+.14]), r["seed_means"], color="#273743",s=24,zorder=4)
            ax.text(i, max(r["seed_means"])+.14, f"{r['wins']}/60",ha="center",fontsize=16)
        ax.set(xticks=range(5),xticklabels=labels,ylabel="Waves completed (of 5)",ylim=(0,5.7))
        style(ax);save(fig,"equipment-transfer")
        report=["# Frozen-policy equipment transfer", "", "Three preselected survival10/4M models; 20 fresh shared scenarios per model/profile (300000-300019). Mean +/- sample SD across three seed means. Wins are pooled episode counts. One equipment component changes at a time. No training or reselection.", "",
                "| Profile | Waves (mean +/- SD) | Kills (mean +/- SD) | Wins | Paired wave change, seeds 0 / 1 / 2 |",
                "| --- | ---: | ---: | ---: | --- |"]
        for r in records:
            changes=" / ".join(f"{n:+.2f}" for n in r["paired_wave_gain_by_seed"])
            report.append(f"| {r['profile']} | {r['mean']:.2f} +/- {r['sd']:.2f} | {r['kills_mean']:.2f} +/- {r['kills_sd']:.2f} | {r['wins']}/60 | {changes} |")
        report.extend(["", "The iron reference uses the same new scenarios as the altered profiles; comparisons do not substitute the older reserved-test baseline. These results measure sensitivity to equipment strength, not a newly learned strategy. The policy receives no explicit equipment indicator. Armor changes the incoming-damage regime; sword changes alter combat effectiveness. This is exploratory transfer in the existing arena, not world or enemy-type generalization.", "", "Successful-completion time is included in the JSON only among wins; profiles with unequal success sets should not be compared as if they solved identical episodes. Raw results and each profile's effective configuration are retained in `equipment/`."])
        (OUT / "EQUIPMENT_RESULTS.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    write_json(OUT / "analysis-summary.json",dict(original_comparison=abc, final_test=final,
        training_coverage=coverage, equipment=transfer,behavior_annotations=milestones["caveat"],
        curve_method="Nonoverlapping 50k-action bins of completed training episodes; average within each seed, then equal-weight mean +/- sample SD across three seeds. Curriculum changes task difficulty; these are not held-out learning curves.",
        inputs={str(p.relative_to(ROOT)).replace("\\", "/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}))
    print(json.dumps(dict(completion_times=completion, equipment=transfer),indent=2))


if __name__ == "__main__":
    main()
