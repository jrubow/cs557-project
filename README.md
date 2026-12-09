# Learning to Survive: Minecraft combat

CS 557 source-code submission. A PPO agent learns to fight zombies in a controlled
Minecraft Java 1.21 arena through CraftGround. The project compares outcome and
damage rewards, full and restricted enemy information, survival training, and
endless combat.

This branch contains the implementation, tests, three recordings, and five
selected own-PPO run examples. The complete experiment archive and presentation
materials remain on the [submission-ready backup branch](https://github.com/jrubow/cs557-project/tree/submission-ready),
starting from commit `b88942a`. The selected examples do not reproduce every
aggregate result in the separately submitted report.

## Source map

| Path | Purpose |
| --- | --- |
| `combat_rl/ppo.py` | Our actor/critic, action distributions, GAE, rollout collection, and PPO updates |
| `combat_rl/native_train.py`, `native_evaluate.py`, `native_recipes.py` | Own-PPO training, evaluation, and survival/endless continuation |
| `combat_rl/env.py`, `task.py`, `config.py`, `endless.py` | Arena, observations, controls, rewards, curriculum, and endless modes |
| `combat_rl/behavior.py`, `focus.py`, `telemetry.py` | Aiming, retreat, critical-sound, target-focus, and wall measurements |
| `combat_rl/import_sb3.py` | Conversion of earlier SB3 checkpoints, retaining their training origin |
| `combat_rl/train.py`, `evaluate.py`, `survival_task.py` | Original SB3 reference experiment code |
| `combat_rl/behavior_eval.py`, `equipment_eval.py`, `crit_probe.py` | Original behavior/equipment evaluations and detector checks |
| `combat_rl/record_episode.py` | Recording of the original SB3 policies |
| `combat_rl/native_human_pack.py` | Vanilla-control human arena/datapack generation |
| `combat_rl/training_curves.py` | Shared episode-log reader and plotting |
| `scripts/` | Windows runtime wrapper, reference validation, attack-timing analysis, and human recording |
| `tests/` | Algorithm, environment, behavior, recording, and process-supervisor checks |

A uses kill/wave rewards and full enemy information. B adds damage feedback.
C uses the same shaped reward with a forward 100-degree enemy visibility cone.
All use structured numerical observations and seven simultaneous controls.

## Install

Use Python 3.11, Java 21, and an OpenGL-capable display. On Windows, run from an
Anaconda/Miniforge prompt:

```powershell
git clone --branch final-submission https://github.com/jrubow/cs557-project.git
cd cs557-project
conda env create -f environment-windows.yml
conda activate cs557-windows
python -m pip install -e ".[native-train,train,analysis,video,human]"
java -version
```

`native-train` installs our PPO runtime. The additional `train` extra supplies SB3
for the original reference tools and their tests; our PPO optimizer does not use
SB3. `analysis`, `video`, and `human` supply plotting, recording, and NBT support.
The first CraftGround launch downloads/builds its Minecraft runtime and requires
network access. Only one Minecraft environment should run at a time.

For Linux, use `environment.yml` and the same pip extras. A working X/OpenGL
session is needed; `scripts/headless.sh` can wrap commands when Xvfb is available.

## Run our PPO

On Windows, the wrapper selects the Conda Java/native libraries and cleans up
child processes when a job exits. This example trains C from scratch; change
`--condition` and `--seed` for A/B or another training seed:

```powershell
python scripts/windows_run.py --timeout 86400 --log runs/train-C.log -- -m combat_rl.native_train --config configs/comparison.json --condition C --seed 0 --steps 1000000 --wall-seconds 82800 --run-dir runs/C_seed0
```

`--steps` is a target total action count, including inherited actions when
resuming. Training completes a 1,024-action rollout before stopping. The optional
`--wall-seconds` budget saves at a rollout boundary; keep it below the wrapper's
process timeout. Use a new output directory for each run or resumed session.
Checkpoints contain model weights, optimizer/random state, configuration, and
training origin. `--resume path/to/final.pt` continues one of our checkpoints.

Evaluate the included fresh C policy on 50 scenarios:

```powershell
python scripts/windows_run.py --timeout 3600 --log results/evaluate-C.log -- -m combat_rl.native_evaluate --model sample_runs/fresh_C_seed0/final.pt --first-seed 400000 --episodes 50 --output results/C.csv
```

The endless example uses `sample_runs/continue_batch_plus1M_seed0/final.pt` with
`--task endless3`. `--task five-wave` selects the ordinary five-wave task.
Evaluation makes no parameter updates. Repeated layouts can still vary because
Minecraft's internal enemy behavior is not fully deterministic.

Fresh own-PPO C policies can use `--recipe survival10` during a resumed training
session, followed by `--recipe endless3` in a later session. These recipes require
entirely own-PPO training ancestry. The two included historical continuation
examples inherited SB3-trained parents; their saved settings can be resumed
without adding a new recipe.

## Selected run data

Each example has `final.pt`, its metadata JSON, training-session logs, and CSV/JSON
evaluations. Training logs contain per-episode outcomes and per-update optimizer
measurements. Scenario seeds identify evaluation layouts; training seeds identify
separate learning runs.

| Folder under `sample_runs/` | Included example |
| --- | --- |
| `fresh_A_seed0` | Outcome rewards, full information, 1,000,448 own-PPO actions |
| `fresh_B_seed0` | Damage-shaped rewards, full information, 1,000,448 own-PPO actions |
| `fresh_C_seed0` | Damage-shaped rewards, restricted information, 1,000,448 own-PPO actions |
| `continue_survival10_4M_seed0` | 100,352 own-PPO actions after the original survival policy; before/after five-wave evaluations |
| `continue_batch_plus1M_seed0` | 100,352 own-PPO actions after the original endless policy; before/after endless evaluations |

C seed 0 includes all three sessions because two resets failed and training
resumed from saved checkpoints. Their failure-status snapshots are retained;
completed-run status snapshots were omitted because the logs and checkpoints
already contain the completed results. Do not concatenate these session logs as
independent runs or count discarded work twice. Each session's configuration
records its starting action count.

The three fresh examples include their paired SB3 reference evaluation results.
`sample_runs/sb3_reference/` contains three original model checkpoints used for
numerical validation and the recorded demonstrations. These model `.zip` files
are saved SB3 weights, not submission packages.

`sample_runs/manifest.json` records the backup commit, original locations, sizes,
and SHA-256 hashes of all selected data and recordings. Saved JSON metadata keeps
its historical machine paths and training origin; use the current paths above to
load files. No saved measurements were relabeled or changed during cleanup.

## Recordings

| Recording | Description |
| --- | --- |
| [Five-wave clear](recordings/five-wave-clear.mp4) | Original survival policy clears all five waves / 15 zombies |
| [Agent endless: 42 kills](recordings/batch-42-kills.mp4) | Original batch-trained policy clears 14 groups of three; best of three recordings |
| [Human endless: 42 kills](recordings/human-42-kills.mp4) | One experienced player's recorded attempt with normal Minecraft controls |

Both agent videos use the earlier SB3-trained policies. The own-PPO continuation
checkpoints are separate examples. The `recordings/` folder contains only these
three MP4 files. The original agent's 42-kill episode configuration and frame log
are in `sample_runs/showcase_42/`, where the human-arena generator and attack-timing
analysis can read them. Other recording sidecars remain on the backup branch.
The human and agent share arena/equipment rules but use different observation
and control interfaces.

## Offline checks and analysis

These commands use saved files or small test backends and do not launch Minecraft:

```powershell
python -m unittest discover -s tests -v
python scripts/validate_native_ppo.py --output results/reference-check.json
python scripts/analyze_attack_timing.py --output results/attack-timing
python -m combat_rl.training_curves --runs sample_runs/fresh_A_seed0/training/attempt-1 sample_runs/fresh_B_seed0/training/attempt-1 --output results/example-curves.png --end-step 1000000 --overflow fold
```

The reference check compares three original checkpoints against our imported
networks on 512 observations each and one shared-minibatch optimizer update.
Attack-timing analysis defaults to the retained 42-kill recording; additional
behavior traces can be passed with repeated `--trace path/to/ticks.csv.gz` options.
Its output describes only those inputs, rather than the full archived study.

The human datapack builder requires a Minecraft 1.21 `level.dat` template from a
suitable flat world. Its `--help` describes the inputs. The Windows human recorder
is in `scripts/record_native_human.py`; it requires an FFmpeg executable and the
Minecraft window/log paths. The old installer and presentation bundles are kept
on the backup branch.
