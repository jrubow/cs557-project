"""try the gear settings we picked beforehand with saved agents, no training or picking winners here"""
import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import socket
import time

from combat_rl.evaluate import METRICS, scenario_start
from combat_rl.train import read_checkpoint

PROFILES = {
    "iron_reference": ("iron_sword", "iron"),
    "wooden_sword": ("wooden_sword", "iron"),
    "diamond_sword": ("diamond_sword", "iron"),
    "leather_armor": ("iron_sword", "leather"),
    "diamond_armor": ("iron_sword", "diamond"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def changed_config(config, profile):
    result = copy.deepcopy(config)
    weapon, armor = PROFILES[profile]
    result["environment"].update(weapon=weapon, armor=armor)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--first-seed", type=int, default=300000)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory; completed or partial runs are never overwritten")
    if args.first_seed < 300000 or args.episodes < 1:
        parser.error("Fresh transfer scenarios must start at 300000 or above")
    with socket.socket() as sock:
        sock.settimeout(1)
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            parser.error("Minecraft port 8000 is already occupied")
    models = []
    for seed in range(3):
        path, meta = read_checkpoint(args.checkpoint_root / f"survival10_4M_seed{seed}/final.zip")
        if meta["condition"] != "C" or meta["seed"] != seed or meta["timesteps"] != 4000768:
            raise ValueError("Unexpected frozen model identity")
        scenario_start(meta["config"], "test", args.episodes, args.first_seed)
        if (meta["config"]["environment"]["weapon"], meta["config"]["environment"]["armor"]) != PROFILES["iron_reference"]:
            raise ValueError("Checkpoint was not trained with reference equipment")
        models.append((path, meta))
    source = Path(__file__).parent
    frozen = {str(p.resolve()): sha(p) for p in [
        *[p for path, _ in models for p in (path, path.with_suffix(".json"))],
        *[source / f for f in ("equipment_eval.py", "env.py", "task.py", "config.py", "train.py", "evaluate.py", "windows_runtime.py") if (source / f).exists()]]}
    protocol = dict(profiles=PROFILES, first_seed=args.first_seed, episodes_per_model_profile=args.episodes,
                    training_seeds=[0, 1, 2], model_recipe="preselected survival10 4M", deterministic=True,
                    frozen_sha256=frozen, purpose="Exploratory transfer; no model selection or tuning",
                    changed_fields=["environment.weapon", "environment.armor"],
                    note="Same fresh scenarios across all cells; one equipment component changes at a time.")
    args.output.mkdir(parents=True)
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")

    import torch
    from stable_baselines3 import PPO
    from combat_rl.env import CombatEnv
    torch.set_num_threads(1)
    started = time.time()
    completed = 0
    status = args.output / "status.json"
    def write_status(state, **extra):
        value = dict(state=state, episodes_completed=completed, total_episodes=15*args.episodes,
                     wall_seconds=time.time()-started, **extra)
        temp = status.with_suffix(".tmp")
        temp.write_text(json.dumps(value, indent=2) + "\n")
        temp.replace(status)
    def verify():
        for name, digest in frozen.items():
            if sha(Path(name)) != digest:
                raise RuntimeError(f"Frozen input changed: {name}")
    try:
        for profile in PROFILES:
            for path, meta in models:
                verify()
                seed = meta["seed"]
                config = changed_config(meta["config"], profile)
                model = PPO.load(path, device="cpu")
                model.set_random_seed(args.first_seed)
                env = CombatEnv(config, condition="C", evaluation=True, port=8000)
                target = args.output / f"{profile}_seed{seed}.csv"
                write_status("running", profile=profile, training_seed=seed)
                try:
                    with target.open("x", newline="") as stream:
                        fields = ["profile", "training_seed", "scenario_seed", "episode_return", *METRICS]
                        writer = csv.DictWriter(stream, fieldnames=fields)
                        writer.writeheader()
                        for scenario in range(args.first_seed, args.first_seed+args.episodes):
                            obs, _ = env.reset(seed=scenario)
                            total = 0.0
                            while True:
                                action, _ = model.predict(obs, deterministic=True)
                                obs, reward, terminated, truncated, info = env.step(action)
                                total += float(reward)
                                if terminated or truncated:
                                    break
                            row = dict(profile=profile, training_seed=seed, scenario_seed=scenario, episode_return=total)
                            row.update({key: info[key] for key in METRICS})
                            writer.writerow(row)
                            stream.flush()
                            completed += 1
                            write_status("running", profile=profile, training_seed=seed)
                            print(f"{completed}/{15*args.episodes}: {profile} seed{seed} scenario{scenario}: waves={info['waves_completed']}", flush=True)
                    verify()
                    target.with_suffix(".json").write_text(json.dumps(dict(
                        profile=profile, training_seed=seed, episodes=args.episodes,
                        first_seed=args.first_seed, model_sha256=sha(path), config=config,
                        csv_sha256=sha(target), complete=True), indent=2)+"\n")
                finally:
                    env.close()
        verify()
        write_status("complete", frozen_inputs_unchanged=True)
    except BaseException as error:
        write_status("failed", error=repr(error))
        raise


if __name__ == "__main__":
    main()
