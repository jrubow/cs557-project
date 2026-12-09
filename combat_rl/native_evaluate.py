"""Try one of our saved checkpoints on the scenarios we ask for, no learning here"""
import argparse
import csv
from pathlib import Path
import time

import torch

from .native_io import make_environment, sha256, write_json
from .ppo import NativePPO
from .native_recipes import evaluation_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--first-seed', required=True, type=int)
    parser.add_argument('--episodes', type=int, default=30)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--task', choices=['saved', 'five-wave', 'endless3'], default='saved')
    args = parser.parse_args()
    if args.episodes < 1 or args.first_seed < 0 or args.output.exists() or args.output.with_suffix('.json').exists():
        parser.error('Use positive episodes, nonnegative seeds, and a new output')
    before = sha256(args.model)
    agent, record = NativePPO.load(args.model)
    torch.set_num_threads(record['config']['training']['torch_threads'])
    torch.manual_seed(args.first_seed)
    env = None
    started = time.monotonic()
    fields = ['scenario_seed', 'episode_return', 'waves_completed', 'kills', 'success', 'damage_dealt',
              'damage_taken', 'elapsed_steps', 'elapsed_seconds', 'terminal_reason', 'batches_completed']
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    heartbeat = args.output.with_suffix('.progress.json')
    write_json(heartbeat, dict(phase='starting', heartbeat_unix=time.time()))
    try:
        task_spec = evaluation_task(record.get('task_spec'), args.task)
        env = make_environment(record['config'], record['condition'], task_spec,
                               evaluation=True, port=args.port)
        with args.output.open('x', newline='') as stream:
            writer = csv.DictWriter(stream, fields, extrasaction='ignore')
            writer.writeheader()
            for seed in range(args.first_seed, args.first_seed+args.episodes):
                obs, _ = env.reset(seed=seed)
                total, steps = 0.0, 0
                while True:
                    obs, reward, terminated, truncated, info = env.step(agent.predict(obs))
                    total += float(reward)
                    steps += 1
                    if steps % 128 == 0:
                        write_json(heartbeat, dict(phase='evaluating', scenario_seed=seed, steps=steps, heartbeat_unix=time.time()))
                    if terminated or truncated:
                        break
                row = dict(info, scenario_seed=seed, episode_return=total)
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(f"{len(rows)}/{args.episodes}: seed={seed}, kills={info['kills']}, waves={info['waves_completed']}", flush=True)
                write_json(heartbeat, dict(phase='evaluating', episodes=len(rows), heartbeat_unix=time.time()))
        if sha256(args.model) != before:
            raise RuntimeError('Checkpoint changed during evaluation')
        summary = dict(model=str(args.model.resolve()), model_sha256=before, implementation='project-owned-ppo',
                       model_metadata=record, evaluation_task=args.task, task_spec=task_spec,
                       episodes=len(rows), first_seed=args.first_seed,
                       last_seed=args.first_seed+len(rows)-1, deterministic=True,
                       mean_kills=sum(r['kills'] for r in rows)/len(rows),
                       mean_waves=sum(r['waves_completed'] for r in rows)/len(rows),
                       wins=sum(bool(r['success']) for r in rows),
                       mean_game_seconds=sum(r['elapsed_seconds'] for r in rows)/len(rows),
                       wall_seconds=time.monotonic()-started)
        write_json(args.output.with_suffix('.json'), summary)
        write_json(heartbeat, dict(phase='completed', episodes=len(rows), heartbeat_unix=time.time()))
    finally:
        if env is not None:
            env.close()


if __name__ == '__main__':
    main()
