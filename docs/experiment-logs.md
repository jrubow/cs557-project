# One format for training graphs

Both generations of the project now use `episodes.csv` and `updates.csv` for plotting. The old SB3 exports were converted once, and the graph code reads the same column names as our PPO logs. The shared reader, binning and drawing code is in `combat_rl/training_curves.py`.

The conversion changes the file format. It keeps the old runs labeled `stable-baselines3`; our runs keep their `project-owned-ppo` identity. It does not change any score or imply that an old policy was trained with our implementation.

## What is in the files?

- `episodes.csv`: one completed episode per row. `total_steps` is the cumulative action count, `episode_return` is reward, and `length` is the number of actions in that episode. Waves, kills and the other recorded outcomes follow.
- `updates.csv`: training progress and optimizer measurements. Shared fields include `total_steps`, `wall_seconds`, `policy_loss`, `value_loss`, `entropy`, `approx_kl` and `clip_fraction`. Extra diagnostics are kept when available.
- `log-schema.json`: converted sessions also have a sidecar identifying SB3, the source hashes, column mappings, continuation offset and metric definitions. Native sessions already have `config.json` and checkpoint metadata describing their origin.

Blank means that a measurement was not recorded. For example, the old endless logs have kills and completed batches but no five-wave score. Their wall time is not substituted for in-game time.

Some optimizer fields have different meanings. SB3's `train/n_updates` counts epochs, so it becomes `optimizer_epochs`; it is not put into our rollout-update counter. Its negative entropy loss becomes positive `entropy`. Its final-minibatch loss is kept as `last_minibatch_loss`, while our `loss` averages minibatches. SB3's approximate KL averages the last epoch; ours averages the whole update. SB3 logs before updating, so `metric_steps` identifies the preceding rollout associated with its optimizer values. Its final update was never logged. These details are recorded in each sidecar.

## Generate figures

From the repository root, with the project's Python environment active:

```powershell
# Existing poster, using the converted archive and shared curve code
python scripts/analyze_poster.py --learning-only

# Existing final paper, using the same curve code
python reports/final-paper-20261203/build_assets.py

# Any canonical session directory: SB3-converted or native
python -m combat_rl.training_curves --runs <directory-containing-episodes.csv> --output build/learning.png
```

`--runs` accepts multiple directories. Use one retained session per seed and condition; different implementations are drawn separately. For interrupted native runs, use the study exporter, which removes rolled-back episodes before binning. Do not combine overlapping attempts as independent runs.

Each bin gets the average of its completed episodes, then each training seed gets equal weight in the mean and standard deviation. The shared code retains the existing endpoint choices: the poster excludes completed episodes after exactly 1M actions; the paper includes the small final-rollout overshoot in its last bin. `--end-step 1000000 --overflow drop` or `fold` makes that choice explicit. This is a figure-window choice, not a difference in log format.

## Migration and cleanup

The archive contains 35 converted sessions: 98,921 episodes and 23,451 progress rows. Every original cell was checked, including blank values and extra diagnostics. All 180 poster bins and 100 paper bins reproduce exactly. The regenerated learning graphs are pixel-identical to the previous figures at 180 dpi. The report and poster PDFs therefore keep their existing content and layout.

The 70 superseded monitor/progress CSVs were removed after those checks. Their source hashes remain in `reports/meeting-20261125/evidence/training-logs/conversion-index.json`, and their full contents remain in Git history at commit `95c7df4b6815aa265b86d3d8d76bcd783376cd6b`. A local safety copy is in the ignored `build/log-format-migration-20261208/` directory. The migration receipt is `reports/log-format-migration-20261208/verification.json`.

`scripts/normalize_legacy_logs.py` is the one-time importer. `scripts/package_meeting_assets.py` also converts logs when rebuilding the old packet, so it will not reintroduce the old graph inputs. Historical SB3 training code and its runtime monitoring remain available to reproduce that study; they are not a second graphing system. Checkpoints, evaluation CSVs, behavior traces and videos were retained. The prepared overnight queue was not started or changed.
