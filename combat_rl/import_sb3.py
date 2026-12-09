"""put our known SB3 2.7.1 MLP saves into our PPO
read tensor state dictionaries with weights_only=True
no importing SB3, running cloudpickle, or training in this step
keep the label saying where the old weights came from
"""
import argparse
import io
import json
from pathlib import Path
import zipfile

import torch

from .native_io import save_checkpoint, sha256
from .ppo import ActorCritic, NativePPO, PPOSettings
from .task import COMPACT_NVECS, FRAME_SIZE


def import_checkpoint(path, *, restore_optimizer=True):
    path = Path(path)
    metadata = json.loads(path.with_suffix('.json').read_text())
    config = metadata['config']
    with zipfile.ZipFile(path) as archive:
        data = json.loads(archive.read('data'))
        version = archive.read('_stable_baselines3_version').decode().strip()
        if version != '2.7.1' or data['policy_kwargs'] != {'net_arch': config['training']['policy_layers']}:
            raise ValueError("Converter supports the project's SB3 2.7.1 default Tanh MLP only")
        if data.get('clip_range_vf') is not None or not data.get('normalize_advantage', True):
            raise ValueError("Unsupported PPO loss configuration")
        weights = torch.load(io.BytesIO(archive.read('policy.pth')), map_location='cpu', weights_only=True)
        optimizer = torch.load(io.BytesIO(archive.read('policy.optimizer.pth')), map_location='cpu', weights_only=True)
    if int(data['num_timesteps']) != metadata['timesteps']:
        raise ValueError("Checkpoint and sidecar training counts disagree")
    settings = PPOSettings.from_config(config)
    for key in ('learning_rate', 'gamma', 'gae_lambda', 'ent_coef', 'vf_coef', 'max_grad_norm',
                'n_steps', 'batch_size', 'n_epochs'):
        if data[key] != getattr(settings, key):
            raise ValueError(f"Saved settings disagree: {key}")
    torch.manual_seed(metadata['seed'])
    model = ActorCritic(config['environment']['history']*(FRAME_SIZE+len(COMPACT_NVECS)),
                        COMPACT_NVECS, config['training']['policy_layers'])
    mapping = {'mlp_extractor.policy_net.': 'actor.', 'mlp_extractor.value_net.': 'critic.',
               'action_net.': 'action_head.', 'value_net.': 'value_head.'}
    converted = {}
    for key, tensor in weights.items():
        candidates_list = []
        for (src_item, dst_item) in mapping.items():
            if key.startswith(src_item):
                candidates_list.append(dst_item + key[len(src_item):])
        candidates = candidates_list
        if len(candidates) != 1:
            raise ValueError(f"Unexpected SB3 parameter: {key}")
        converted[candidates[0]] = tensor
    if list(converted) != list(model.state_dict()):
        raise ValueError("Parameter order mismatch; optimizer cannot be mapped safely")
    model.load_state_dict(converted, strict=True)
    agent = NativePPO(model, settings, seed=metadata['seed'])
    if restore_optimizer:
        if len(optimizer['param_groups']) != 1 or optimizer['param_groups'][0]['eps'] != settings.adam_eps:
            raise ValueError("Unsupported Adam configuration")
        agent.optimizer.load_state_dict(optimizer)
    agent.total_steps = int(metadata['timesteps'])
    record = dict(condition=metadata['condition'], seed=metadata['seed'], config=config,
                  task_spec=metadata.get('task_spec'),
                  origin=dict(implementation='stable-baselines3', version=version,
                              checkpoint=str(path.resolve()), checkpoint_sha256=sha256(path),
                              metadata_sha256=sha256(path.with_suffix('.json')),
                              inherited_training_steps=agent.total_steps),
                  optimizer_restored=restore_optimizer,
                  note='Weights imported; zero project-owned PPO updates at conversion.')
    return agent, record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        parser.error('Choose a new output path')
    agent, record = import_checkpoint(args.source)
    save_checkpoint(agent, args.output, record)
    print(json.dumps(dict(output=str(args.output), timesteps=agent.total_steps, native_updates=0)))


if __name__ == '__main__':
    main()
