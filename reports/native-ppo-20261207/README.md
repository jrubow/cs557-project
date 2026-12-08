# Independent PPO validation and completed study

**Status: complete, December 8 at 6:27 a.m. EST.** The 21-job queue ran for
7.48 hours after the December 7 start at 10:58 p.m. It completed 5,202,944 new
training actions and all 620 evaluations. `launch.json` records the start;
`readiness.json` preserves the preparation check. The 3 a.m. fallback is disabled.
The course-track comparison is in `docs/course-track-audit.md`; implementation
details and launch/recovery instructions are in `docs/native-ppo.md`.

## Completed checks

- Full offline suite: **113 tests, 112 passed, one optional video test skipped**.
  `unit-tests.txt` contains the complete output. This includes return/loss tests,
  a fresh-learning bandit check, and queue/recovery checks.
- `reference-validation.json`: three existing policies, 512 synthetic inputs
  each. All deterministic actions and output values matched the SB3 reference.
  The largest parameter difference after one matched optimizer update was
  5.96e-8. The original checkpoint files were unchanged.
- `minecraft-checks/`: original metadata, per-episode and per-update CSVs,
  progress files, and supervisor receipts from short real Minecraft checks.
  Fresh training reached 10,240 native actions across a save/resume; the imported
  survival policy received 8,192 native actions and the endless policy 2,048.

| Short check | Episodes | Mean waves | Mean kills | Five-wave wins |
| --- | ---: | ---: | ---: | ---: |
| Fresh C at 10,240 actions | 3 | 0.00 | 0.00 | 0/3 |
| Imported survival policy before native updates | 3 | 4.00 | 10.67 | 1/3 |
| Survival policy after 8,192 native actions | 3 | 4.00 | 11.33 | 0/3 |
| Endless policy after 2,048 native actions | 3 | n/a | 26.00 | n/a |

These were integration checks. Three episodes do not establish an improvement
or a regression. The fresh policy is at about one percent of its planned 1M
budget; it has not yet learned successful combat from ordinary evaluation starts.
The imported policies already had millions of SB3 training actions. Their short
native continuations preserve that history, and the three-episode endless mean
should not be compared directly with the historical best-of-three 42-kill video.

The first sandboxed Minecraft attempt stopped at zero actions because localhost
socket access was blocked. Re-running the authorized short check with normal
localhost access succeeded. Completed simulator logs can end with Gradle's
`runClient` shutdown error when the controlled client is closed; the Python
receipts, complete episode counts, and checkpoint hashes establish job completion.

## Completed full study

`prepared-protocol.json` is a copy of the local prepared study. It records the
source snapshot, imported checkpoint ancestry, training budgets, and new test
ranges. The compact study has five fresh 1M runs, two 100,352-action continuations,
and 620 evaluation episodes: 21 serial jobs. The initial 9–12 hour estimate was
conservative; measured runtime was 7.48 hours.

The raw study lives under `runs/native-ppo-study-20261207/`, which is ignored by
Git. The portable [study export](study/summary.json) contains all final checkpoints,
converted reference checkpoints, evaluation episodes, training logs, queue
receipts, and the exact source snapshot. `study/manifest.json` hashes the export.
Rebuild it with `python scripts/export_native_study.py` from the repository root.

| Fresh 1M policy | Our mean waves | Earlier mean waves | Our mean kills | Earlier mean kills |
| --- | ---: | ---: | ---: | ---: |
| A, seed 0 | 0.62 | 1.74 | 0.62 | 2.94 |
| B, seed 0 | 2.16 | 2.22 | 4.34 | 4.40 |
| C, seeds 0–2 | 2.48 | 2.51 | 5.04 | 5.04 |

Each policy received the same 50 new scenarios. C is averaged equally across
three training seeds; A/B each have one seed. None of these 1M policies won all
five waves. A's lower score needs repetition; C reached similar performance.

Both continuations added 100,352 actions to imported policies and used 30 new
scenarios before and after training. Survival wins increased **4/30 → 12/30**,
mean waves **4.07 → 4.27**, and kills **11.43 → 12.47**. Endless mean kills changed
**20.4 → 20.7**, with a best post-training score of **42**. That new evaluation
has episode logs, but no video; the original recorded 42-kill human comparison
is unchanged. Both continuations retain their SB3 training ancestry.

C seed 0 encountered two early reset failures and recovered on the third attempt.
All other jobs finished on their first attempt. Learning-curve exports remove
rolled-back episode records at checkpoint recovery boundaries.

The final source snapshot adds a saved-checkpoint backup and a transient Windows
file-lock retry after the simulator checks. The final offline suite verifies
these persistence changes. The learning equations and task settings are unchanged;
the saved source hashes identify both versions.
