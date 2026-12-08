# Project-owned PPO and the overnight study

The queue **completed December 8 at 6:27 a.m. EST**, after the author's December 7
start signal. All 21 jobs finished in 7.48 hours. The 3 a.m. fallback remains
disabled. [Results and portable artifacts](../reports/native-ppo-20261207/README.md)
include 5.2M new training actions and 620 evaluation episodes.

## Implementation

`combat_rl/ppo.py` contains the learning algorithm. The actor and critic are
separate 156 -> 128 -> 128 MLPs with Tanh activations. Seven categorical action
heads choose movement, turning, jumping, sprinting, and attacking together.
Their joint log probability is the sum of the seven categorical log probabilities.

For each transition, the temporal-difference error is

`delta[t] = reward[t] + gamma * V(next_obs[t]) * (1 - terminated[t]) - V(obs[t])`.

GAE sums discounted errors with factor `gamma * lambda`. Its trace stops at either
death/completion or a time limit. A time limit bootstraps from the final observation
before reset. A true terminal state has zero future value. The end of a rollout
also bootstraps. These details keep a new episode's observation out of the
previous episode's return.

The policy objective uses the smaller of the ordinary probability-ratio surrogate
and its clipped version. We normalize advantages per minibatch, add squared value
error with weight 0.5, subtract entropy with weight 0.01, and clip gradient norm
at 0.5 before Adam. Defaults match the original experiment: 1,024 actions per
rollout, 256 per minibatch, ten epochs, clip range 0.2, gamma 0.99, lambda 0.95,
and learning rate 0.0003. Imported survival models retain their saved settings.

Algorithm sources: [PPO](https://arxiv.org/abs/1707.06347),
[GAE](https://arxiv.org/abs/1506.02438), and Gymnasium's
[termination/time-limit semantics](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
PyTorch supplies numerical operations, autodiff, probability distributions, and
Adam. No RL-library rollout buffer, PPO update, or training callback is used.

## Validation

The offline tests cover hand-calculated returns, terminal versus time-limit
bootstrapping, both signs of the clipped objective, multicategorical probabilities,
finite gradients, save/load, reproducible next updates after resume, and learning
a small two-action contextual bandit from scratch.

`scripts/validate_native_ppo.py` uses SB3 solely as a reference in a test. For each
of the original C/1M, survival/4M, and endless checkpoints, it compares outputs on
512 synthetic observations and one identical minibatch optimizer update.
All 1,536 deterministic actions matched. Values, log probabilities, and entropy
matched exactly; the largest parameter difference after the update was
5.96e-8. Original checkpoint hashes were unchanged.

`scripts/smoke_native_ppo.py` exercises real Minecraft training, resume, five-wave
evaluation, and endless evaluation. These short checks establish integration;
their small episode samples are not estimates of final performance. Evidence is
exported under `reports/native-ppo-20261207/`.

## Completed study design

| Group | New training | Evaluation |
| --- | --- | --- |
| Fresh C, seeds 0/1/2 | 1M actions each from new weights | 50 new five-wave scenarios per policy |
| Fresh A and B, seed 0 | 1M actions each from new weights | Same 50 scenarios per policy |
| Existing A/B seed 0 and C seeds 0/1/2 | No new training; converted for native inference | Same 50 scenarios per policy |
| Existing survival policy, seed 0 | 100,352 additional native actions | Before/after, 30 new five-wave scenarios each |
| Existing endless policy, seed 0 | 100,352 additional native actions | Before/after, 30 new three-zombie-batch scenarios each |

This is about **5.2M new training actions and 620 evaluation episodes**. Each fresh
1M budget rounds up to 1,000,448 actions to complete a rollout. The comparison
has three fresh C seeds; its A/B comparisons are exploratory single-seed results.
The optional `full` preparation profile repeats A and B with seeds 1 and 2 as
well, increasing training to about 9.2M actions and evaluation to 1,020 episodes.

The compact queue took **7.48 hours**, below the initial 9–12 hour estimate.
Fresh C averaged 2.48 waves versus 2.51 for the earlier reference policies on
the same scenarios. The imported survival policy improved from 4/30 to 12/30
wins; endless mean kills changed from 20.4 to 20.7. These continuations preserve
the historical training in their parent policies.

Five-wave tests use scenario seeds 400000-400049. Survival continuation tests
use 410000-410029; endless tests use 420000-420029. Short integration checks use
59000-59002, 59100-59102, and 59200-59202. Conditions, budgets, and test sets are
fixed before the long study began. The queue performs no test-dependent model
selection. Repeated scenario seeds reproduce layouts/orientations; Minecraft
internal dynamics can still vary.

The original 800-episode comparison, 350-episode survival test, equipment study,
and videos retain their SB3 provenance. Imported models record their source
checkpoint hash and inherited actions, plus the new learner's separate action
and update counts. Continuation results should be described accordingly.

## Launcher and recovery reference

The completed study needs no further launch. The command used from the project
folder was:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_native_study.ps1
```

The launcher starts a hidden supervisor. Minecraft may display a black training
window. Leave it alone while the queue runs. The prepared study is at
`runs/native-ppo-study-20261207/`. Read `status.json` for the job status and the
path to its live `progress.json`. Each job saves episode logs, update logs,
configuration, checkpoints, and process-cleanup receipts. `results.json` is
written only when all jobs finish. For a new experiment, prepare a new study
directory and pass it to the launcher's `-Study` argument.

The preparation command (already used for this PC) is:

```powershell
& 'C:\Users\Admin\Documents\Codex\cs557-env\python.exe' scripts/run_native_study.py --prepare --study runs/native-ppo-study-20261207
```

Preparation copies and hashes source/configuration files and converts reference
checkpoints. It performs no training. A prepared directory cannot be overwritten.
Use a different directory with `--profile full` for the larger study, then pass
that directory to the launcher's `-Study` argument.

## Recovery and stopping

There is no overall time limit on the overnight queue. Ten minutes without a
progress heartbeat triggers cleanup and a retry. Only processes owned by that
job are terminated. The queue allows at most three attempts per job, keeps failed
attempt logs, and uses the newest completely saved checkpoint. Saves happen about
every 10,240 actions. Restarting begins a new Minecraft episode, so recovery is
not an exact replay of the interrupted simulator state.

The launcher refuses a second concurrent queue through an OS lock. The supervisor
checks for an existing Minecraft process and occupied port before starting each
job. It uses a source snapshot, so later editing in the checkout cannot silently
change a running study. It keeps Windows awake while running and releases that
request when it exits.

To stop between jobs, create `STOP_AFTER_CURRENT` in the study directory. To stop
the active training run sooner, create `STOP_AFTER_ROLLOUT` in its `attempt-N`
directory. That request saves an `interrupted.pt` checkpoint after the current
rollout update and pauses the queue. Remove the relevant stop marker, then use
the same launcher to resume. If a job exhausts three attempts, inspect and repair
the cause before preparing a recovery study. Existing evidence remains intact.
