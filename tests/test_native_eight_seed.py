"""Offline planning, stage transitions and repeated-pause checks."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from combat_rl.config import load_config
from combat_rl.native_io import save_checkpoint
from combat_rl.native_recipes import apply_recipe,evaluation_task
from combat_rl.ppo import ActorCritic,NativePPO,PPOSettings
from scripts.prepare_native_eight_seed import make_jobs,rounded
from scripts.run_native_study import run_job,verify_completed,verify_sources
from scripts.summarize_native_eight_seed import seed_statistics


class EightSeedTests(unittest.TestCase):
    def test_plan_has_eight_native_lineages_per_stage_and_fixed_new_tests(self):
        jobs=make_jobs();seen=set();groups={}
        for j in jobs:
            self.assertNotIn('import_name',j)
            self.assertNotIn(j['id'],seen)
            if 'parent' in j:self.assertIn(j['parent'],seen)
            seen.add(j['id'])
            if j['kind']=='evaluate':
                groups.setdefault(j['group'],[]).append(j['seed'])
                self.assertGreaterEqual(j['first_seed'],500000)
                self.assertEqual(j['episodes'],50)
        self.assertEqual(len(groups),8)
        for seeds in groups.values():self.assertEqual(seeds,list(range(8)))
        train=[j for j in jobs if j['kind']=='train']
        self.assertEqual(len(train),48)
        self.assertEqual(sum(j.get('reuse',False) for j in train),5)
        self.assertEqual(sum(rounded(j['target'])-j['starting_steps'] for j in train if not j.get('reuse')),51014656)
        self.assertEqual(sum(j['episodes'] for j in jobs if j['kind']=='evaluate'),3200)

    def test_stage_changes_preserve_weights_optimizer_and_native_ancestry(self):
        config=load_config(Path('configs/comparison.json'))
        agent=NativePPO(ActorCritic(2,[2],[4]),PPOSettings(),seed=3)
        # Populate Adam moments, which must survive the stage transition.
        loss=sum(p.sum() for p in agent.model.parameters());loss.backward();agent.optimizer.step()
        agent.total_steps=agent.native_steps=rounded(2_000_000)
        before={k:v.clone() for k,v in agent.model.state_dict().items()}
        optimizer=deepcopy(agent.optimizer.state_dict())
        record=dict(config=config,condition='C',seed=3,task_spec=None,origin={'implementation':'project-owned-ppo'},resume_sha256='parent')
        original=deepcopy(record)
        changed=apply_recipe(agent,record,'survival10')
        self.assertEqual(record,original)
        self.assertEqual(changed['config']['reward']['damage_taken'],10.)
        self.assertEqual(agent.settings.gamma,.995)
        self.assertEqual(agent.optimizer.param_groups[0]['lr'],.0001)
        for k,v in before.items():torch.testing.assert_close(v,agent.model.state_dict()[k],rtol=0,atol=0)
        for key,state in optimizer['state'].items():
            for name,value in state.items():torch.testing.assert_close(value,agent.optimizer.state_dict()['state'][key][name],rtol=0,atol=0)
        changed=apply_recipe(agent,changed,'endless3')
        self.assertEqual(changed['task_spec'],dict(mode='batch',batch_size=3,max_seconds=300))
        self.assertEqual(len(changed['stage_history']),2)
        self.assertIsNone(evaluation_task(changed['task_spec'],'five-wave'))
        self.assertEqual(evaluation_task(None,'endless3'),changed['task_spec'])
        bad=deepcopy(record);bad['origin']['implementation']='stable-baselines3'
        with self.assertRaisesRegex(ValueError,'native'):apply_recipe(agent,bad,'survival10')

    def test_more_than_three_deliberate_pauses_can_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            agent=NativePPO(ActorCritic(2,[2],[4]),PPOSettings(n_steps=4,batch_size=4))
            job=dict(id='fresh_C_seed0',kind='train',target=4,condition='C',seed=0)
            record=dict(phase='paused',attempts=[dict(receipt={'exit_code':2}) for _ in range(4)])
            state=dict(jobs={job['id']:record})
            def finish(command,env,log,timeout,**kwargs):
                self.assertIn('attempt-5',str(log))
                target=Path(command[command.index('--run-dir')+1])/'final.pt'
                agent.total_steps=agent.native_steps=4;save_checkpoint(agent,target,{})
                return dict(exit_code=0,remaining_descendant_pids=[],supervisor_errors=[])
            with patch('scripts.run_native_study.ensure_idle'),patch('scripts.run_native_study.supervise',side_effect=finish):
                run_job(root,dict(port=8000,max_attempts=3,stall_seconds=600),state,job,{})
            self.assertEqual(record['phase'],'completed')
            self.assertEqual(len(record['attempts']),5)

    def test_seed_level_statistics_use_eight_runs(self):
        stats=seed_statistics(list(range(8)))
        self.assertEqual(stats['n'],8)
        self.assertEqual(stats['mean'],3.5)
        self.assertAlmostEqual(stats['sample_sd'],(6.)**.5)
        self.assertAlmostEqual(sum(stats['ci95'])/2,3.5)
        self.assertIsNone(seed_statistics([1,2,3])['ci95'])


if __name__=='__main__':unittest.main()
