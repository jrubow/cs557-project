"""Deadline-plan balance and non-destructive time-budget integration checks."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from combat_rl.config import load_config
from combat_rl.native_io import save_checkpoint
from combat_rl.ppo import ActorCritic,NativePPO,PPOSettings
from combat_rl import native_train
from scripts.prepare_native_deadline import make_jobs
from scripts.prepare_native_eight_seed import rounded,estimate
from scripts.run_native_study import remaining_work_budget,run_job,valid_checkpoint
from scripts.summarize_native_eight_seed import seed_statistics


class DeadlineTests(unittest.TestCase):
    def test_equal_five_seed_budgets_and_paired_scenarios(self):
        jobs=make_jobs();seen=set();groups={}
        for job in jobs:
            if 'parent' in job:self.assertIn(job['parent'],seen)
            self.assertNotIn(job['id'],seen);seen.add(job['id'])
            self.assertNotIn('import_name',job)
            if job['kind']=='evaluate':
                groups.setdefault(job['group'],[]).append(job)
                self.assertEqual(job['episodes'],30)
        self.assertEqual(len(groups),8)
        for rows in groups.values():
            self.assertEqual([r['seed'] for r in rows],list(range(5)))
            self.assertEqual(len({r['first_seed'] for r in rows}),1)
        training=[j for j in jobs if j['kind']=='train']
        self.assertEqual(len(training),25)
        self.assertEqual(sum(j.get('reuse',False) for j in training),5)
        self.assertEqual(sum(rounded(j['target'])-j['starting_steps'] for j in training if not j.get('reuse')),11760640)
        for j in training:
            if j['stage']=='fresh_1M':self.assertEqual(j['target'],1000000)
        self.assertEqual(sum(j['episodes'] for j in jobs if j['kind']=='evaluate'),1200)
        self.assertEqual(rounded(rounded(1000000)+250000),1251328)
        self.assertEqual(rounded(1251328+100000),1351680)

    def test_five_seed_uncertainty_uses_df4_and_requires_complete_group(self):
        s=seed_statistics([0,1,2,3,4],5)
        self.assertEqual(s['n'],5)
        self.assertAlmostEqual(s['ci95'][1]-s['mean'],2.776445105*np.sqrt(2.5/5))
        self.assertIsNone(seed_statistics([0,1,2],5)['ci95'])

    def test_budget_counts_prior_pauses_and_blocks_new_work(self):
        protocol=dict(active_budget_seconds=72000,graceful_reserve_seconds=900,max_attempts=3,port=8000)
        state=dict(jobs={'old':dict(attempts=[dict(receipt=dict(wall_seconds=70000,exit_code=2))])})
        self.assertEqual(remaining_work_budget(protocol,state),1100)
        state['jobs']['old']['attempts'].append(dict(receipt=dict(wall_seconds=1101,exit_code=0)))
        with tempfile.TemporaryDirectory() as tmp,patch('scripts.run_native_study.ensure_idle') as idle,patch('scripts.run_native_study.supervise') as launch:
            with self.assertRaisesRegex(InterruptedError,'budget'):
                run_job(Path(tmp),protocol,state,dict(id='next',kind='train',condition='C',seed=0,target=1024),{})
            idle.assert_not_called();launch.assert_not_called()
        self.assertIsNone(remaining_work_budget({},state))

    def test_native_learner_saves_completed_update_when_time_allowance_expires(self):
        torch.set_num_threads(1)
        now=[0.]
        class TinyEnv:
            closed=False
            def set_training_step(self,value):pass
            def reset(self,seed=None):return np.array([1.,0.],dtype=np.float32),{}
            def step(self,action):
                now[0]+=.3
                return np.array([0.,1.],dtype=np.float32),float(action[0]),False,False,{}
            def close(self):self.closed=True
        env=TinyEnv()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'parent.pt';output=root/'attempt'
            agent=NativePPO(ActorCritic(2,[2],[4]),PPOSettings(n_steps=4,batch_size=4,n_epochs=1))
            config=load_config(Path('configs/comparison.json'))
            save_checkpoint(agent,source,dict(config=config,condition='C',seed=0,task_spec=None,
                                              origin=dict(implementation='project-owned-ppo',inherited_training_steps=0)))
            command=['native_train','--resume',str(source),'--steps','8','--run-dir',str(output),'--wall-seconds','1']
            with patch('sys.argv',command),patch.object(native_train,'runtime_metadata',return_value={}),patch.object(native_train,'make_environment',return_value=env),patch('combat_rl.native_train.signal.signal'),patch('combat_rl.native_train.time.monotonic',side_effect=lambda:now[0]):
                self.assertEqual(native_train.main(),2)
            checkpoint=output/'interrupted.pt'
            self.assertEqual(valid_checkpoint(checkpoint)['timesteps'],4)
            resumed,_=NativePPO.load(checkpoint)
            self.assertEqual(resumed.total_steps,4)
            self.assertEqual(resumed.updates,1)
            self.assertTrue(resumed.optimizer.state)
            self.assertFalse((output/'final.pt').exists())
            self.assertTrue(env.closed)


if __name__=='__main__':unittest.main()
