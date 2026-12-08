# Eight-seed stability study

**Superseded December 8; never started.** Use the [five-seed deadline plan](native-deadline-study.md)
instead. The old local queue is blocked from launching; the protocol below is
retained as the earlier plan.

**Original preparation:** This queue waited for an explicit start
signal. It has no scheduled start or 3 a.m. fallback. Every model in this study
uses our PPO for its entire training history and for evaluation.

The author requested eight seeds per condition and confirmed reuse of the five
completed native runs: A/0, B/0, and C/0–2. Their checkpoints are copied into the
new study and verified by hash, seed, condition, action count, and native origin.
The earlier SB3-derived survival and endless policies are excluded from this queue.

## Training plan and runtime

| Stage | Final number of seeds | Additional work | Estimated training time |
| --- | ---: | ---: | ---: |
| A/B/C at 1M actions | 8 per condition, 24 total | 19 new runs; 5 reused | 25.0 hours |
| C from 1M to 2M, original settings | 8 | About 8M actions | 10.5 hours |
| C from 2M to 4M, survival10 | 8 | About 16M actions | 22.9 hours |
| Each 4M C policy, +1M on endless batches | 8 | About 8M actions | 11.1 hours |
| Evaluation throughout the queue | 8 per group | 3,200 episodes | 3.0 hours |

Total: **51,014,656 new training actions, 43 new training jobs, and 64 evaluation
jobs**. The estimate is **72.6 hours**, or about three days continuously. A practical
range is **70–90 hours**; at eight hours per night, allow roughly **9–12 nights**.
The exact rate-based interval in `runtime-estimate.json` is 69–91 hours. Estimates
use measured December 7–8 throughput: about 211 actions/s for fresh training,
194 for survival, and 201 for endless. Evaluations use observed time per episode,
including startup. PC load, retries, and changes in how long agents survive can
affect these estimates. Manual pauses add calendar time.

Eight seeds here means eight separate training lineages, numbered 0–7. Each C
lineage continues its own parent. Fresh A/B/C settings remain unchanged. At 2M,
survival10 raises the damage-taken weight from 1.5 to 10, changes learning rate
to 0.0001 and discount to 0.995, and retains network weights and Adam moments.
At 4M, the same settings continue in three-zombie batches for about 1M more
actions, with a 300-game-second episode cap. Budgets finish whole 1,024-action
rollouts: saved stages are 1,000,448; 2,000,896; 4,000,768; and 5,001,216 actions.

## Evaluation and stability

Each row below uses all eight training seeds and 50 matched scenarios per policy.
All tasks use iron equipment. Evaluations are deterministic and perform no updates.

| Group | Scenario seeds | Episodes |
| --- | --- | ---: |
| A/1M, B/1M, C/1M | 500000–500049 | 1,200 |
| C/2M, survival/4M, endless policy transferred to five waves | 510000–510049 | 1,200 |
| Survival/4M in endless mode, then endless +1M | 520000–520049 | 800 |

These scenarios are separate from the previous study. The protocols fix all
recipes, budgets, and final checkpoint choices before testing. Every seed is
retained, including unsuccessful runs. C/2M and survival/4M share five-wave
scenarios; the before/after endless comparison shares its own scenarios.

The automatic summary first averages episodes within each model, then reports
the mean, sample standard deviation, and a t-based 95% confidence interval across
the **eight model seeds**. It also reports paired changes within seed lineages.
This measures variation across training runs; 400 episodes in a group are not
treated as 400 independently trained models. Confidence intervals are descriptive
and use no multiple-comparison correction. Partial summaries omit confidence
intervals until all eight seeds in a group are available.

The eight-seed results are pending. The existing six-page paper reports only the
completed study; it must be updated after this queue finishes.

## Start manually

From this project's root in PowerShell, when ready:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_native_eight_seed.ps1
```

This calls the existing hidden Windows supervisor with
`runs/native-eight-seed-20261208`. It uses the immutable source snapshot prepared
inside that directory. One Minecraft environment runs at a time. The queue keeps
the PC awake while running and has no overall wall-clock cutoff. An existing
Minecraft process or occupied simulator port prevents a new job from starting.

The raw study directory is local and ignored by Git. The reviewable protocol,
runtime estimate, and preparation checks are published under
`reports/native-eight-seed-20261208/`. The five reused checkpoints are already in
the previous study's portable export. On another checkout, prepare a new local
directory using that export:

```powershell
python scripts/prepare_native_eight_seed.py --study runs/native-eight-seed-local
```

Then pass that path to the launcher's `-Study` argument. Preparation loads and
copies checkpoints and writes the plan; it never starts Minecraft or training.

## Pause, resume, and inspect

For a pause after the current job, create this empty file:

```powershell
New-Item -ItemType File -Path .\runs\native-eight-seed-20261208\STOP_AFTER_CURRENT -Force
```

For a faster pause during training, inspect `status.json`, find the active
heartbeat path, and create `STOP_AFTER_ROLLOUT` in that heartbeat's directory.
The learner saves `interrupted.pt` after completing the current rollout update.
This normally takes seconds. Evaluation jobs can finish before pausing.

Once paused, remove `STOP_AFTER_CURRENT` if present and use the same launcher
to resume. An old attempt's `STOP_AFTER_ROLLOUT` file does not affect the new
attempt. Deliberate pauses do not use the three-failure retry allowance. Resume
preserves learned parameters, optimizer state, and action counts, then starts a
new episode. Checkpoints are normally saved every 10,240 actions. Ten minutes
without progress triggers recovery; successful work has no fixed time limit.

`status.json` identifies the current job and progress file. Completed evaluations
are saved immediately. The final `seed-summary.json` is generated automatically.
For an interim descriptive summary without launching any simulation:

```powershell
python scripts/summarize_native_eight_seed.py --study runs/native-eight-seed-20261208 --partial
```

Offline tests cover stage configuration, preserving weights/optimizer moments,
native-only ancestry, task overrides, all eight seed groups, fixed budgets,
checkpoint verification, and resuming after more than three intentional pauses.
