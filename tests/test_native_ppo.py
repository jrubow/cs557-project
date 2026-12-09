"""check our PPO math, saved stuff and whether it can actually learn a thing"""
import copy
import math
from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch

from combat_rl.ppo import ActorCritic, NativePPO, PPOSettings, RolloutCollector, advantages_and_returns, ppo_loss


class NativePPOTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(557)

    def test_gae_bootstraps_truncation_but_stops_trace_at_both_episode_ends(self):
        adv, returns = advantages_and_returns([1, 2, 3], [.5, .6, .7], [.6, 99, 1.2],
                                               [False, True, False], [False, False, True], .9, .8)
        np.testing.assert_allclose(adv, [2.048, 1.4, 3.38], rtol=1e-6)
        np.testing.assert_allclose(returns, [2.548, 2, 4.08], rtol=1e-6)
        adv, _ = advantages_and_returns([1, 100], [0, 0], [2, 0],
                                        [False, True], [True, False], .9, 1)
        np.testing.assert_allclose(adv, [2.8, 100], rtol=1e-6)

    def test_rollout_boundary_bootstraps_and_terminal_wins_if_both_flags(self):
        adv, _ = advantages_and_returns([1], [.5], [2], [False], [False], .9, .95)
        np.testing.assert_allclose(adv, [2.3])
        adv, _ = advantages_and_returns([1], [.5], [2], [True], [True], .9, .95)
        np.testing.assert_allclose(adv, [.5])

    def test_factorized_probabilities_entropy_and_deterministic_actions(self):
        model = ActorCritic(2, np.array([2, 3]), [4])
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
            model.action_head.bias.copy_(torch.log(torch.tensor([.25, .75, .1, .2, .7])))
        x = torch.zeros(1, 2)
        action, _, log_prob = model.act(x, deterministic=True)
        self.assertEqual(action.tolist(), [[1, 2]])
        self.assertAlmostEqual(log_prob.item(), math.log(.75*.7), places=6)
        _, _, entropy = model.evaluate_actions(x, action)
        self.assertAlmostEqual(entropy.item(), -sum(p*math.log(p) for p in [.25,.75,.1,.2,.7]), places=6)

    def test_clipping_handles_positive_and_negative_advantages(self):
        class Fixed(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.logs = torch.nn.Parameter(torch.tensor([math.log(1.5), math.log(.5)]))
            def evaluate_actions(self, obs, actions):
                return torch.zeros(2), self.logs, torch.zeros(2)
        model = Fixed()
        loss, _ = ppo_loss(model, torch.zeros(2,1), torch.zeros(2,1,dtype=torch.long), torch.zeros(2),
                           torch.tensor([1.,-1.]), torch.zeros(2), PPOSettings(ent_coef=0))
        # sample SD makes advantages +/-1/sqrt(2), both ratios went too far in the helpful direction so clipping kicks in
        self.assertAlmostEqual(loss.item(), -(1.2-.8)/(2*math.sqrt(2)), places=6)
        loss.backward()
        torch.testing.assert_close(model.logs.grad, torch.zeros(2))

    def test_collector_uses_final_observation_and_resets_without_leaking(self):
        class ValueModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(()))
            def value(self, x):
                return x[...,0]+self.anchor
            def act(self, x, deterministic=False):
                return torch.zeros((len(x),1),dtype=torch.long), self.value(x), torch.zeros(len(x))
        class TruncatingEnv:
            def reset(self, seed=None):
                return np.array([100.],np.float32), {}
            def step(self, action):
                return np.array([2.],np.float32), 1., False, True, {}
        agent = NativePPO(ValueModel(), PPOSettings(n_steps=2,batch_size=2,gamma=.9))
        batch = RolloutCollector(TruncatingEnv(),agent,0).collect()
        np.testing.assert_allclose(batch['returns'], [2.8,2.8], rtol=2e-6)
        self.assertEqual(agent.total_steps,2)

    def test_save_resume_preserves_model_optimizer_rng_and_next_update(self):
        settings = PPOSettings(n_steps=8,batch_size=4,n_epochs=2)
        agent = NativePPO(ActorCritic(3,[2,3],[8]),settings,seed=5)
        batch = self.batch(agent)
        agent.update(batch)
        agent.total_steps = 8
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'model.pt'
            agent.save(path, {'origin': 'test'})
            expected_random = torch.rand(8)
            loaded, metadata = NativePPO.load(path, restore_rng=True)
            torch.testing.assert_close(torch.rand(8),expected_random,rtol=0,atol=0)
            self.assertEqual(metadata['origin'],'test')
            self.assertEqual(loaded.native_steps,8)
            agent.update(batch)
            loaded.update(batch)
            for a,b in zip(agent.model.parameters(),loaded.model.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)

    def batch(self, agent):
        count = agent.settings.n_steps
        x = torch.randn(count,agent.model.spec['obs_size'])
        with torch.no_grad():
            a,v,lp = agent.model.act(x)
        return dict(observations=x.numpy(),actions=a.numpy(),old_log_probs=lp.numpy(),
                    advantages=np.linspace(-1,1,count,dtype=np.float32),returns=v.numpy()+1)

    def test_gradients_finite_and_parameters_update(self):
        agent=NativePPO(ActorCritic(3,[2,3],[8]),PPOSettings(n_steps=8,batch_size=4,n_epochs=2))
        old=copy.deepcopy(agent.model.state_dict())
        metrics=agent.update(self.batch(agent))
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        self.assertTrue(any(not torch.equal(v,old[k]) for k,v in agent.model.state_dict().items()))

    def test_no_nonfinite_or_invalid_budgets(self):
        for kwargs in ({'batch_size':1},{'n_steps':7,'batch_size':4},{'gamma':2},{'learning_rate':float('nan')}):
            with self.assertRaises(ValueError):
                PPOSettings(**kwargs)
        with self.assertRaises(ValueError):
            advantages_and_returns([float('nan')],[0],[0],[False],[False],.99,.95)

    def test_learns_multicategorical_contextual_bandit_from_scratch(self):
        class Bandit(gym.Env):
            action_space=gym.spaces.MultiDiscrete([2,2])
            observation_space=gym.spaces.Box(-1,1,(2,),dtype=np.float32)
            def reset(self,seed=None,options=None):
                super().reset(seed=seed)
                self.bits=self.np_random.integers(0,2,size=2)
                return (self.bits*2-1).astype(np.float32),{}
            def step(self,action):
                return np.zeros(2,np.float32),float(np.sum(action==self.bits)),True,False,{}
        torch.manual_seed(7)
        settings=PPOSettings(learning_rate=.003,n_steps=128,batch_size=64,n_epochs=4,ent_coef=.01)
        agent=NativePPO(ActorCritic(2,[2,2],[16,16]),settings,seed=7)
        collector=RolloutCollector(Bandit(),agent,7)
        for _ in range(24):
            agent.update(collector.collect())
        obs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],np.float32)
        np.testing.assert_array_equal(agent.predict(obs),[[0,0],[0,1],[1,0],[1,1]])


if __name__=='__main__':
    unittest.main()
