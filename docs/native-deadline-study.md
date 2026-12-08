# Five-seed study within the submission budget

**Prepared December 8; not started.** This replaces the roughly 73-hour eight-seed
plan. The author chose five seeds per condition and a roughly 20-hour maximum
to leave time for repository cleanup and report review. All new training and
evaluation uses our PPO, with entirely native training ancestry.

## Plan

| Stage | Seeds | New work | Estimated time |
| --- | ---: | ---: | ---: |
| A/B/C at 1M actions | 5 each | 10 new runs; reuse 5 completed runs | 13.2 hours |
| C, survival10 continuation | 5 | +250k actions each | 1.8 hours |
| C, endless-batch continuation | 5 | +100k actions each | 0.7 hours |
| Evaluation across stages | 5 per group | 1,200 episodes | 1.2 hours |

**Expected total: 16.9 hours**, based on the December 7–8 measured speeds. The
unconstrained estimate range is 16–21 hours; the automatic pause described below
keeps slow runs near the requested 20-hour work budget. Completion of every job
within that budget depends on actual throughput. Interrupted work is saved.

All A/B/C comparisons retain the same 1M training budget. We reuse A/0, B/0, and
C/0–2, then complete seeds 0–4 for each condition. There are 15 baseline models,
five survival continuations, and five endless continuations. Twenty training
jobs remain after reuse, totaling **11,760,640 new actions**.

The shorter extensions begin from each C/1M parent. Survival10 adds 250k actions
with damage-taken weight 10, learning rate 0.0001, and discount 0.995. The endless
stage then adds 100k actions in three-zombie batches with a 300-game-second cap.
Both stages keep learned weights and optimizer moments. These are shorter
experiments than the earlier 4M recipe, and will be reported with their actual
budgets. Exact rollout-aligned endpoints are 1,000,448; 1,251,328; and 1,351,680
actions. The 2M/4M stages and +1M endless stage from the old queue are deferred.

## Evaluation and stability

Each of eight evaluation groups contains all five seeds and 30 matched scenarios:

- A/1M, B/1M, and C/1M in five-wave combat.
- C/1M in endless combat, before survival tuning.
- Survival/1.25M in five-wave and endless combat.
- Endless continuation in endless combat and transferred back to five waves.

Five-wave scenarios are **530000–530029**; endless scenarios are
**540000–540029**. No configuration or checkpoint is selected using these tests.
All seeds remain in the analysis. Common scenario lists support paired comparisons
within the same training lineage. Eight groups × five seeds × 30 scenarios gives
1,200 evaluations in 40 jobs.

The summary averages episodes per model, then reports mean, sample standard
deviation, and a descriptive t-based 95% confidence interval across **five training
seeds** (four degrees of freedom). It also reports paired lineage changes.
Incomplete seed groups have no final confidence interval. More evaluation
episodes are not counted as additional training seeds.

## Start when ready

Nothing is scheduled. From the project root in PowerShell:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start_native_deadline.ps1
```

The current local directory is `runs/native-five-seed-20h-20261208`. The default
eight-seed launcher is blocked by a supersession marker, and its old queue also
has a stop marker. Neither queue was started during this preparation.

To prepare this plan on another checkout, without launching it:

```powershell
python scripts/prepare_native_deadline.py --study runs/native-five-seed-local
```

Then supply that directory with the launcher's `-Study` argument. Preparation
validates and copies five existing native checkpoints and snapshots the code.
The published preparation packet is `reports/native-five-seed-20h-20261208/`.

## Time budget, pause, and recovery

The queue totals supervised time across training, evaluation, retries, and manual
resumes. At **19 hours 45 minutes**, it requests a training pause at the next
completed rollout update and starts no further job. A running evaluation finishes
its current job. Fifteen minutes are reserved for the remaining rollout or
evaluation and process cleanup. This is a graceful pause near 20 hours, rather
than a destructive timer that discards training progress. A stalled simulator
still has the ten-minute inactivity watchdog and saved-checkpoint recovery.

The learner writes `interrupted.pt` with weights, optimizer, and counts before
pausing. Completed jobs and evaluations are retained. If the time allowance is
used up, a later launch does not silently grant another 20 hours; additional work
requires a deliberate new allowance or follow-up plan. No automatic extension is
scheduled.

For an earlier manual pause, create `STOP_AFTER_CURRENT` in the study directory,
or `STOP_AFTER_ROLLOUT` in the active training attempt directory listed by
`status.json`. Remove the between-jobs marker before manually resuming. Deliberate
pauses do not consume the failure-retry allowance. Remaining time carries forward.

The final `seed-summary.json` is generated automatically. An interim summary
requires no simulation:

```powershell
python scripts/summarize_native_eight_seed.py --study runs/native-five-seed-20h-20261208 --partial
```

The existing report contains only completed results. After this queue finishes,
the next steps are to replace its native comparison with the five-seed results,
interpret the shorter continuations, keep it at six pages, proofread it, and
finish repository cleanup.
