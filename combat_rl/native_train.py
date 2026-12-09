"""train our PPO in Minecraft and keep track of where any imported weights came from"""
import argparse
import csv
import json
from pathlib import Path
import signal
import time

import numpy as np
import torch

from .config import load_config
from .native_io import make_environment, runtime_metadata, save_checkpoint, sha256, write_json
from .ppo import ActorCritic, NativePPO, PPOSettings, RolloutCollector
from .task import COMPACT_NVECS, FRAME_SIZE, NO_OP_ACTION
from .native_recipes import apply_recipe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--condition', choices=['A', 'B', 'C'])
    parser.add_argument('--seed', type=int)
    parser.add_argument('--steps', type=int, required=True, help='Target total actions, including inherited actions')
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--resume', type=Path, help='Native .pt checkpoint; use import_sb3 first for library models')
    parser.add_argument('--recipe', choices=['survival10', 'endless3'], help='Apply once when continuing a native parent')
    parser.add_argument('--wall-seconds',type=float,help='Save and pause at a rollout boundary after this allowance')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('Positive action budget required')
    if args.wall_seconds is not None and args.wall_seconds <= 0:
        parser.error('Positive wall-clock allowance required')
    if args.recipe and not args.resume:
        parser.error('A stage recipe requires --resume')
    if args.run_dir.exists() and any(args.run_dir.iterdir()):
        parser.error('Use a new run directory; resume also writes to a new directory')
    if args.resume:
        agent, record = NativePPO.load(args.resume, restore_rng=True)
        config = record['config']
        if args.config and load_config(args.config) != config:
            parser.error('Resume uses the saved configuration')
        if args.condition and args.condition != record['condition'] or args.seed is not None and args.seed != record['seed']:
            parser.error('Resume condition/seed must match')
        record = dict(record, resume_from=str(args.resume.resolve()), resume_sha256=sha256(args.resume),
                      resume_episode_reset=True)
        if args.recipe:
            record = apply_recipe(agent, record, args.recipe)
            config = record['config']
    else:
        config = load_config(args.config)
        torch.set_num_threads(config['training']['torch_threads'])
        if args.seed is not None:
            seed = args.seed
        else:
            seed = 0
        torch.manual_seed(seed)
        np.random.seed(seed)
        settings = PPOSettings.from_config(config)
        model = ActorCritic(config['environment']['history']*(FRAME_SIZE+len(COMPACT_NVECS)),
                            COMPACT_NVECS, config['training']['policy_layers'])
        preferred = NO_OP_ACTION.copy()
        preferred[-1] = 1
        with torch.no_grad():
            offset = 0
            for size, chosen in zip(COMPACT_NVECS, preferred):
                model.action_head.bias[offset+int(chosen)] += config['training']['initial_action_bias']
                offset += int(size)
        agent = NativePPO(model, settings, seed=seed)
        record = dict(condition=args.condition or 'C', seed=seed, config=config, task_spec=None,
                      origin=dict(implementation='project-owned-ppo', inherited_training_steps=0))
    torch.set_num_threads(config['training']['torch_threads'])
    if args.steps <= agent.total_steps:
        parser.error('Target must exceed the starting action count')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    record.update(runtime=runtime_metadata(), requested_total_steps=args.steps,
                  wall_budget_seconds=args.wall_seconds,
                  starting_steps=agent.total_steps, effective_ppo_settings=vars(agent.settings),
                  checkpoint_note='Saved after full rollout updates; resume starts a fresh episode.')
    write_json(args.run_dir/'config.json', record)
    started = time.monotonic()
    session_steps = agent.total_steps
    episode_count = 0
    env = None
    stop_requested = False

    def stop(*_):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def progress(phase='collecting', **extra):
        write_json(args.run_dir/'progress.json', dict(phase=phase, total_steps=agent.total_steps,
                   native_steps=agent.native_steps, updates=agent.updates, episodes=episode_count,
                   wall_seconds=time.monotonic()-started, heartbeat_unix=time.time(), **extra))

    progress('starting')
    try:
        with (args.run_dir/'episodes.csv').open('x', newline='') as ep_stream, \
                (args.run_dir/'updates.csv').open('x', newline='') as update_stream:
            episode_fields = ['total_steps', 'episode_return', 'length', 'waves_completed', 'kills', 'success',
                              'damage_dealt', 'damage_taken', 'elapsed_seconds', 'terminal_reason', 'wave_target']
            ep_writer = csv.DictWriter(ep_stream, episode_fields, extrasaction='ignore')
            ep_writer.writeheader()
            update_writer = None

            def on_episode(row):
                nonlocal episode_count
                episode_count += 1
                ep_writer.writerow(row)
                ep_stream.flush()

            env = make_environment(config, record['condition'], record.get('task_spec'), port=args.port)
            env.set_training_step(agent.total_steps)
            collector = RolloutCollector(env, agent, record['seed'], on_episode, progress)
            last_saved = agent.total_steps
            while agent.total_steps < args.steps:
                if args.wall_seconds is not None and time.monotonic()-started >= args.wall_seconds:
                    save_checkpoint(agent,args.run_dir/'interrupted.pt',record)
                    progress('stopped_after_rollout',reason='active_time_budget')
                    return 2
                batch = collector.collect()
                progress('updating')
                metrics = agent.update(batch)
                row = dict(total_steps=agent.total_steps, native_steps=agent.native_steps,
                           updates=agent.updates, wall_seconds=time.monotonic()-started, **metrics)
                if update_writer is None:
                    update_writer = csv.DictWriter(update_stream, list(row))
                    update_writer.writeheader()
                update_writer.writerow(row)
                update_stream.flush()
                print(json.dumps(row, allow_nan=False), flush=True)
                if agent.total_steps-last_saved >= config['training']['checkpoint_every']:
                    save_checkpoint(agent, args.run_dir/'latest.pt', record)
                    last_saved = agent.total_steps
                progress('updated')
                if stop_requested or (args.run_dir/'STOP_AFTER_ROLLOUT').exists():
                    save_checkpoint(agent, args.run_dir/'interrupted.pt', record)
                    progress('stopped_after_rollout')
                    return 2
            save_checkpoint(agent, args.run_dir/'final.pt', record)
            progress('completed', session_actions=agent.total_steps-session_steps,
                     actions_per_second=(agent.total_steps-session_steps)/(time.monotonic()-started))
    except Exception as error:
        progress('failed', error=repr(error))
        raise
    finally:
        if env is not None:
            env.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
