"""Reproduce poster figures from published episode and training logs (no simulator)."""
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
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=180, facecolor="white")
    svg=OUT / "figures" / f"{name}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8",newline="\n")
    plt.close(fig)


def main():
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 18, "axes.labelsize": 18,
                         "xtick.labelsize": 17, "ytick.labelsize": 16, "axes.titleweight": "bold",
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    inputs = []
    learning = []
    coverage = []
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
            for end in range(50000, 1000001, 50000):
                chosen = [r for r, step in zip(rows, steps) if end-50000 < step <= end]
                if not chosen:
                    raise ValueError("Empty training bin")
                learning.append(dict(condition=condition, training_seed=seed, end_step=end, episodes=len(chosen),
                                     waves=statistics.mean(float(r["waves_completed"]) for r in chosen),
                                     kills=statistics.mean(float(r["kills"]) for r in chosen)))
    with (OUT / "learning-curve-bins.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=learning[0]); writer.writeheader(); writer.writerows(learning)
    fig, ax = plt.subplots(figsize=(10, 4.9), layout="constrained")
    for condition, color in zip("ABC", COLORS):
        vals = np.array([[r["waves"] for r in learning if r["condition"] == condition and r["training_seed"] == seed] for seed in range(3)])
        x = np.arange(50000, 1000001, 50000)/1e6
        mean, sd = vals.mean(axis=0), vals.std(axis=0, ddof=1)
        ax.plot(x, mean, color=color, linewidth=3, label=condition)
        ax.fill_between(x, np.maximum(0, mean-sd), mean+sd, color=color, alpha=.13, linewidth=0)
    for step in (.1, .3):
        ax.axvline(step, color="#939DA3", linestyle=":", linewidth=1.5)
    ax.set(xlabel="Training decisions (millions)", ylabel="Waves completed", ylim=(0, 5), xlim=(0, 1))
    ax.legend(ncol=3, frameon=False, loc="upper left"); style(ax); save(fig, "learning-curves")

    summary_path = ROOT / "reports/study-20261121/summary.csv"
    inputs.append(summary_path)
    original = read_csv(summary_path)
    abc = original[:3]
    fig, ax = plt.subplots(figsize=(10, 4.9), layout="constrained")
    ax.bar(range(3), [float(r["waves_completed_mean"]) for r in abc], yerr=[float(r["waves_completed_sd"]) for r in abc],
           color=COLORS, width=.55, capsize=8, error_kw={"linewidth": 2})
    for i, r in enumerate(abc):
        ax.text(i, float(r["waves_completed_mean"])+float(r["waves_completed_sd"])+.14,
                f"{float(r['waves_completed_mean']):.2f}", ha="center", fontweight="bold", fontsize=23)
    ax.axhline(2.54, color="#66717C", linestyle="--", linewidth=1.5, label="Scripted full: 2.54")
    ax.legend(frameon=False,loc="upper right",fontsize=16)
    ax.set(xticks=range(3), xticklabels=["A\nOutcome / full", "B\nShaped / full", "C\nShaped / restricted"],
           ylabel="Waves completed (of 5)", ylim=(0, 5), xlim=(-.5, 2.5))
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
    fig, ax = plt.subplots(figsize=(10, 4.9), layout="constrained")
    x = np.arange(3)
    parent=[final[f"parent_2M_seed{i}"]["waves"] for i in x]
    survival=[final[f"survival10_4M_seed{i}"]["waves"] for i in x]
    ax.bar(x-.17, parent, .32, label="C parent (2M)", color="#9CAAB3")
    ax.bar(x+.17, survival, .32, label="Survival recipe (4M)", color="#448748")
    for i in x:
        ax.text(i+.17, survival[i]+.1, f"{final[f'survival10_4M_seed{i}']['wins']}/50 wins", ha="center", fontsize=16)
    ax.set(xticks=x, xticklabels=["Seed 0", "Seed 1", "Seed 2"], ylabel="Waves completed (of 5)", ylim=(0, 5.1))
    ax.legend(frameon=False, loc="upper center", ncol=2, fontsize=16); style(ax); save(fig, "reserved-test")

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
        training_coverage=coverage, equipment=transfer,
        curve_method="Nonoverlapping 50k-decision bins of completed training episodes; average within each seed, then equal-weight mean +/- sample SD across three seeds. Curriculum changes task difficulty; these are not held-out learning curves.",
        inputs={str(p.relative_to(ROOT)).replace("\\", "/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}))
    print(json.dumps(dict(completion_times=completion, equipment=transfer),indent=2))


if __name__ == "__main__":
    main()
