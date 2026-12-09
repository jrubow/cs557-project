"""our PPO bits, networks pick buttons and guess values, then GAE and updates do the learning
the PPO paper: Schulman et al., PPO (2017), https://arxiv.org/abs/1707.06347
the GAE paper: Schulman et al., GAE, https://arxiv.org/abs/1506.02438
here, PyTorch does tensors, gradients and Adam, the RL training bits are ours
"""
from dataclasses import asdict, dataclass
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


FORMAT = "cs557-native-ppo-v1"


@dataclass(frozen=True)
class PPOSettings:
    learning_rate: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip_range: float = .2
    ent_coef: float = .01
    vf_coef: float = .5
    max_grad_norm: float = .5
    adam_eps: float = 1e-5
    n_steps: int = 1024
    batch_size: int = 256
    n_epochs: int = 10

    def __post_init__(self):
        for key, value in asdict(self).items():
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite PPO setting: {key}")
        if not 0 < self.learning_rate or not 0 < self.adam_eps or not 0 < self.max_grad_norm:
            raise ValueError("Optimizer settings must be positive")
        if not 0 <= self.gamma <= 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError("Discount and GAE lambda must be in [0, 1]")
        if not 0 < self.clip_range <= 1 or min(self.ent_coef, self.vf_coef) < 0:
            raise ValueError("Invalid loss settings")
        if any(type(v) is not int or v < 1 for v in (self.n_steps, self.batch_size, self.n_epochs)):
            raise ValueError("Rollout, batch and epoch sizes must be positive integers")
        if self.batch_size < 2 or self.n_steps % self.batch_size:
            raise ValueError("Batch size must be at least two and divide rollout size")

    @classmethod
    def from_config(cls, config):
        t = config['training']
        if t['n_envs'] != 1:
            raise ValueError("This implementation collects from one environment")
        return cls(**{key: t[key] for key in cls.__dataclass_fields__ if key in t})


class ActorCritic(nn.Module):
    """two separate Tanh MLPs for picking actions and guessing value, with seven action-choice heads"""
    def __init__(self, obs_size, action_sizes, hidden_sizes=(128, 128)):
        super().__init__()
        self.spec = dict(obs_size=int(obs_size), action_sizes=list(map(int, action_sizes)),
                         hidden_sizes=list(map(int, hidden_sizes)))
        obs_size, action_sizes, hidden_sizes = [self.spec[k] for k in ('obs_size', 'action_sizes', 'hidden_sizes')]
        if obs_size < 1 or not action_sizes or min(action_sizes) < 1 or not hidden_sizes:
            raise ValueError("Invalid network dimensions")

        def mlp():
            layers, width = [], obs_size
            for size in hidden_sizes:
                if size < 1:
                    raise ValueError("Hidden sizes must be positive")
                layers.extend([nn.Linear(width, size), nn.Tanh()])
                width = size
            return nn.Sequential(*layers)

        self.actor, self.critic = mlp(), mlp()
        self.action_head = nn.Linear(hidden_sizes[-1], sum(action_sizes))
        self.value_head = nn.Linear(hidden_sizes[-1], 1)
        for module in (self.actor, self.critic):
            for layer in module:
                if isinstance(layer, nn.Linear):
                    nn.init.orthogonal_(layer.weight, gain=math.sqrt(2))
                    nn.init.zeros_(layer.bias)
        for layer, gain in ((self.action_head, .01), (self.value_head, 1.0)):
            nn.init.orthogonal_(layer.weight, gain=gain)
            nn.init.zeros_(layer.bias)

    def distributions(self, observation):
        logits = self.action_head(self.actor(observation))
        return [Categorical(logits=part) for part in logits.split(self.spec['action_sizes'], dim=-1)]

    def value(self, observation):
        return self.value_head(self.critic(observation)).squeeze(-1)

    def act(self, observation, deterministic=False):
        distributions = self.distributions(observation)
        actions = torch.stack([d.logits.argmax(-1) if deterministic else d.sample()
                               for d in distributions], dim=-1)
        log_prob = torch.stack([d.log_prob(actions[..., i]) for i, d in enumerate(distributions)], -1).sum(-1)
        return actions, self.value(observation), log_prob

    def evaluate_actions(self, observation, actions):
        distributions = self.distributions(observation)
        log_prob = torch.stack([d.log_prob(actions[..., i]) for i, d in enumerate(distributions)], -1).sum(-1)
        entropy = torch.stack([d.entropy() for d in distributions], -1).sum(-1)
        return self.value(observation), log_prob, entropy


def advantages_and_returns(rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
    """time limit hit, use the last observation's value guess before the reset
    delta[t] = r[t] + gamma * V(next[t]) * (1-terminated[t]) - V(obs[t])
    A[t] = delta[t] + gamma * lambda * (1-done[t]) * A[t+1]
    use a next-state value guess at rollout ends too, a real terminal state gets zero
    dont carry the advantage from one episode into the next one
    """
    rewards, values, next_values = [np.asarray(x, dtype=np.float32) for x in (rewards, values, next_values)]
    terminated, truncated = [np.asarray(x, dtype=bool) for x in (terminated, truncated)]
    if not rewards.ndim == 1 or any(x.shape != rewards.shape for x in (values, next_values, terminated, truncated)):
        raise ValueError("Expected matching one-dimensional transition arrays")
    if not all(np.isfinite(x).all() for x in (rewards, values, next_values)):
        raise ValueError("Nonfinite rollout")
    advantages = np.zeros_like(rewards)
    tail = 0.0
    for t in range(len(rewards)-1, -1, -1):
        bootstrap = 0.0 if terminated[t] else float(next_values[t])
        delta = float(rewards[t]) + gamma * bootstrap - float(values[t])
        tail = delta + gamma * gae_lambda * (not (terminated[t] or truncated[t])) * tail
        advantages[t] = tail
    return advantages, advantages + values


def ppo_loss(model, observations, actions, old_log_probs, advantages, returns, settings):
    """clip the policy ratio bit, add squared value error, subtract the entropy bonus"""
    values, log_probs, entropy = model.evaluate_actions(observations, actions)
    if advantages.numel() < 2:
        raise ValueError("Advantage normalization needs at least two samples")
    normalized = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    ratio = (log_probs - old_log_probs).exp()
    unclipped = ratio * normalized
    clipped = ratio.clamp(1-settings.clip_range, 1+settings.clip_range) * normalized
    policy = -torch.minimum(unclipped, clipped).mean()
    value = (values - returns).square().mean()
    entropy_mean = entropy.mean()
    loss = policy + settings.vf_coef * value - settings.ent_coef * entropy_mean
    with torch.no_grad():
        log_ratio = log_probs - old_log_probs
        metrics = dict(policy_loss=float(policy), value_loss=float(value), entropy=float(entropy_mean),
                       approx_kl=float(((ratio-1)-log_ratio).mean()),
                       clip_fraction=float(((ratio-1).abs() > settings.clip_range).float().mean()))
    return loss, metrics


class NativePPO:
    def __init__(self, model, settings, seed=0):
        self.model, self.settings = model, settings
        self.optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate, eps=settings.adam_eps)
        self.rng = np.random.default_rng(seed)
        self.total_steps = self.native_steps = self.updates = 0

    @property
    def device(self):
        return next(self.model.parameters()).device

    def tensor(self, x, dtype=torch.float32):
        return torch.as_tensor(x, dtype=dtype, device=self.device)

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        x = self.tensor(observation)
        single = x.ndim == 1
        action, _, _ = self.model.act(x.unsqueeze(0) if single else x, deterministic)
        return action.cpu().numpy()[0] if single else action.cpu().numpy()

    def update(self, rollout):
        self.model.train()
        tensors = {key: self.tensor(rollout[key], torch.long if key == 'actions' else torch.float32)
                   for key in ('observations', 'actions', 'old_log_probs', 'advantages', 'returns')}
        count = len(tensors['observations'])
        if count != self.settings.n_steps:
            raise ValueError("Update requires a complete rollout")
        rows = []
        for _ in range(self.settings.n_epochs):
            order = self.rng.permutation(count)
            for start in range(0, count, self.settings.batch_size):
                indices = self.tensor(order[start:start+self.settings.batch_size], torch.long)
                loss, metrics = ppo_loss(self.model, **{k: v[indices] for k, v in tensors.items()}, settings=self.settings)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite PPO loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.settings.max_grad_norm,
                                               error_if_nonfinite=True)
                self.optimizer.step()
                rows.append(dict(metrics, loss=float(loss.detach()), grad_norm=float(norm)))
        self.updates += 1
        self.native_steps += count
        return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}

    def save(self, path, metadata):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + '.tmp')
        torch.save(dict(format=FORMAT, model_spec=self.model.spec, model=self.model.state_dict(),
                        optimizer=self.optimizer.state_dict(), settings=asdict(self.settings),
                        total_steps=self.total_steps, native_steps=self.native_steps, updates=self.updates,
                        torch_rng=torch.get_rng_state(), numpy_rng=self.rng.bit_generator.state,
                        metadata=metadata), temporary)
        for attempt in range(15):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 14:
                    raise
                time.sleep(.1)

    @classmethod
    def load(cls, path, *, restore_rng=False):
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if saved['format'] != FORMAT:
            raise ValueError("Unknown native checkpoint format")
        agent = cls(ActorCritic(**saved['model_spec']), PPOSettings(**saved['settings']))
        agent.model.load_state_dict(saved['model'], strict=True)
        agent.optimizer.load_state_dict(saved['optimizer'])
        agent.total_steps, agent.native_steps, agent.updates = [int(saved[k]) for k in ('total_steps', 'native_steps', 'updates')]
        agent.rng.bit_generator.state = saved['numpy_rng']
        if restore_rng:
            torch.set_rng_state(saved['torch_rng'])
        return agent, saved['metadata']


class RolloutCollector:
    """one Gymnasium environment, dont sneak the reset observation into the end-of-episode value guess"""
    def __init__(self, env, agent, seed, episode_callback=None, progress_callback=None):
        self.env, self.agent = env, agent
        self.episode_callback, self.progress_callback = episode_callback, progress_callback
        self.episode_return, self.episode_length = 0.0, 0
        self.observation, _ = env.reset(seed=seed)

    def collect(self):
        agent, env = self.agent, self.env
        agent.model.eval()
        rows = {key: [] for key in ('observations', 'next_observations', 'actions', 'old_log_probs',
                                    'values', 'rewards', 'terminated', 'truncated')}
        for index in range(agent.settings.n_steps):
            observation = np.asarray(self.observation, dtype=np.float32)
            if not np.isfinite(observation).all():
                raise FloatingPointError("Nonfinite observation")
            with torch.no_grad():
                action, value, log_prob = agent.model.act(agent.tensor(observation).unsqueeze(0))
            action = action[0].cpu().numpy()
            next_observation, reward, terminated, truncated, info = env.step(action)
            for key, item in dict(observations=observation.copy(), next_observations=np.asarray(next_observation).copy(),
                                  actions=action, old_log_probs=float(log_prob[0]), values=float(value[0]),
                                  rewards=float(reward), terminated=terminated, truncated=truncated).items():
                rows[key].append(item)
            agent.total_steps += 1
            self.episode_return += float(reward)
            self.episode_length += 1
            if hasattr(env, 'set_training_step'):
                env.set_training_step(agent.total_steps)
            if terminated or truncated:
                if self.episode_callback:
                    self.episode_callback(dict(info, episode_return=self.episode_return,
                                               length=self.episode_length, total_steps=agent.total_steps))
                self.episode_return, self.episode_length = 0.0, 0
                next_observation, _ = env.reset()
            self.observation = next_observation
            if self.progress_callback and index % 128 == 0:
                self.progress_callback()
        batch = {key: np.asarray(value) for key, value in rows.items()}
        with torch.no_grad():
            next_values = agent.model.value(agent.tensor(batch.pop('next_observations'))).cpu().numpy()
        batch['advantages'], batch['returns'] = advantages_and_returns(
            batch['rewards'], batch['values'], next_values, batch['terminated'], batch['truncated'],
            agent.settings.gamma, agent.settings.gae_lambda)
        return batch
