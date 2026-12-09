"""compare our PPO with saved SB3 checkpoints, dont start Minecraft for this"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure

from combat_rl.import_sb3 import import_checkpoint
from combat_rl.native_io import sha256, source_hashes, write_json


def compare(path):
    before = sha256(path)
    reference = PPO.load(path, device='cpu')
    native, metadata = import_checkpoint(path)
    torch.manual_seed(557)
    x = torch.rand(512,156)*2-1
    with torch.no_grad():
        a,v,lp = native.model.act(x, deterministic=True)
        ar,vr,lpr = reference.policy(x, deterministic=True)
        _,_,entropy = native.model.evaluate_actions(x,a)
        _,_,entropy_ref = reference.policy.evaluate_actions(x,a)
    action_matches = int((a==ar).all(-1).sum())
    errors = dict(value=float((v-vr.flatten()).abs().max()),
                  log_probability=float((lp-lpr).abs().max()), entropy=float((entropy-entropy_ref).abs().max()))
    assert action_matches==512 and max(errors.values()) < 1e-5, errors

    # ask the real SB3 PPO.train() to do one minibatch so we can compare the answers
    # give our own NativePPO.update the same minibatch, its update code is separate
    native.settings = replace(native.settings,n_steps=8,batch_size=8,n_epochs=1)
    x=x[:8]
    with torch.no_grad():
        a,v,lp = native.model.act(x)
    advantages=torch.tensor([-2.,-.7,.1,.9,1.7,-1.1,.4,.5])
    returns=v+torch.linspace(-1,1,8)
    old_log_probs=lp+torch.linspace(-.4,.4,8)
    data=SimpleNamespace(observations=x,actions=a,old_values=v,old_log_prob=old_log_probs,
                         advantages=advantages,returns=returns)
    reference.rollout_buffer=SimpleNamespace(get=lambda size: iter([data]),values=v.numpy(),returns=returns.numpy())
    reference.n_epochs=1
    reference.batch_size=8
    reference._logger=configure(None,[])
    reference.train()
    native.update(dict(observations=x.numpy(),actions=a.numpy(),old_log_probs=old_log_probs.numpy(),
                       advantages=advantages.numpy(),returns=returns.numpy()))
    differences_list = []
    for (a_item, b_item) in zip(native.model.parameters(), reference.policy.parameters()):
        differences_list.append(float((a_item - b_item).abs().max()))
    differences = differences_list
    update_error=max(differences)
    assert update_error<2e-6, update_error
    assert sha256(path)==before
    return dict(checkpoint=str(path),checkpoint_sha256=before,synthetic_observations=512,
                action_matches=action_matches,max_output_errors=errors,one_update_max_parameter_error=update_error,
                optimizer_restored=metadata['optimizer_restored'],original_checkpoint_unchanged=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parents[1]
    folder=root/'sample_runs/sb3_reference'
    rows_list = []
    for name_item in ('C_1M_seed0', 'survival10_4M_seed0', 'batch_plus1M_seed0'):
        rows_list.append(compare(folder / name_item / 'final.zip'))
    rows = rows_list
    result=dict(status='passed',scope='Network conversion and one shared-minibatch optimizer update; no simulator or learning-performance claim',
                implementation_source_sha256=source_hashes(),records=rows)
    write_json(args.output,result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
