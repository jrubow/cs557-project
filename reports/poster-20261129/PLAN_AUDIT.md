# Original plan audit - November 29, 2026

This checks the two-page [original midterm plan](original-midterm-plan.pdf) against the implemented project and saved evidence. The document describes proposed work, not new instructions to the assistant. Later user-approved changes to scope are identified separately.

## Completed core study

| Planned item | Status and evidence |
| --- | --- |
| Real Minecraft, controlled arena, five waves of 1-5 zombies | Implemented in `combat_rl/env.py`; 15 player-attributed kills required for a win; deaths take precedence over a simultaneous last kill. Reset, health, counters and wave transitions have automated checks. |
| Fixed health/equipment/rules, random spawn layouts | 20 initial HP, health carried across waves, iron sword/armor, fixed world/arena/difficulty, no natural regeneration or unintended spawning, unbreakable gear. Scenario seed varies spawn positions and initial yaw. |
| Structured observations and short history | 156 inputs: four frames, each with player state, five masked enemy slots and preceding compact actions. |
| Full vs restricted information | A/B see enemy slots in range; C masks enemies outside a 100-degree field of view. This is structured information, not RGB or an occlusion-aware visual system. |
| PPO with a small MLP and simultaneous actions | Stable-Baselines3 PPO; 128/128 hidden layers; MultiDiscrete movement, strafe, yaw, pitch, jump, sprint, attack. |
| Common curriculum, throughput pilot and environment verification | Common wave and encounter curricula; original scripts/configs, tests and runtime logs are retained in the meeting evidence. Encounter assistance ends by 200k training decisions and is absent in evaluation. |
| A outcome/full, B shaped/full, C shaped/restricted | All three original conditions trained for approximately 1M decisions with three independent seeds each. Original comparison uses damage weights 5.0 dealt and 1.5 taken, normalized by 20 HP. |
| Separate development and test scenarios | Original test: 100000-100049. Final recipe chosen on development data, then evaluated on reserved 200000-200049. New transfer scenarios: 300000-300019. Human contextual set: 300100-300104. Test results do not select a replacement policy. |
| At least 50 held-out scenarios per trained model | Original test includes 12 PPO runs (A/B/C at 1M and C at 2M) plus four controller baselines: 800 episodes. Final reserved test has seven models x 50 = 350 episodes. |
| Multiple independent models and uncertainty | Three training seeds for the core comparison and survival recipe. Original summary reports sample SD across seed means. Original checkpoints and all individual episode results are retained. |
| Random controller baseline | Full and restricted variants, 50 test episodes each; both scored zero kills. Scripted controller baselines were added as another useful comparison. |
| Waves, wins, kills, damage and episode length | Published in the original and reserved-test CSVs. Failure duration is not described as successful-completion time. |
| Learning curves against training steps | Added here from all nine original monitor logs. Each 50k-decision bin averages completed episodes within a seed, then averages the three seeds equally. The band is sample SD across seeds. Curricula change difficulty, so these are training curves, not held-out evaluation curves. Final unfinished episodes are not in monitor logs; per-run coverage is recorded. |
| Completion time for successful encounters | Added [completion-times.csv](completion-times.csv) and JSON. This is full five-wave completion time in game seconds, conditional on a win. Original A/B/C/2M test had zero wins, so these times are undefined there. Final seed-0 survival wins average 63.75 s (14 wins); the other seeds have 8 and 2 wins. Different success subsets preclude an unbiased speed comparison. |
| Frozen-policy equipment generalization | The bounded experiment in this packet tests the three preselected 4M policies with five profiles, 20 fresh shared scenarios per profile/model, changing sword or armor separately. Read the completion status and [equipment summary](equipment-summary.json); no training or selection occurs. This revisits the user's earlier deferral now that the core works. |
| Inspect videos and characterize learned behavior | 170 behavior episodes, matched checkpoint history and scripted critical-sensor controls are published. Aim, retreat attacks, critical cues, cooldown timing, wall exposure and target focus were examined. Four full videos are in the meeting packet. |

## Prepared but not completed

**Human contextual benchmark:** the executable session is ready, with two practice episodes and five scored episodes, a ready screen, separate output files, anonymous participant ID and a matched PPO comparator. No participant has completed the session, so there are **no human performance results** to report. See [HUMAN_SESSION.md](HUMAN_SESSION.md). Completing at least one session is the one remaining required data-collection item from the original plan.

The plan requested the same observations/actions. The prepared human interface shows the current structured state as a heading-up diagram and accepts the policy's discrete controls at the same action interval. Humans retain their own memory and are slowed by the interface and simulator pacing; this is contextual evidence, not a tightly controlled human-versus-machine superiority claim. It is not ordinary mouse-look Minecraft play.

## Approved changes and optional extensions

The original handoff explicitly approved the compact action set and deferred mixed enemies, RGB policies and equipment experiments until the core worked. Sneak, use and drop from the initial action list were therefore intentionally excluded. The local handoff contains unrelated private machine/account details and is not reproduced in this public packet.

- **Equipment transfer:** now addressed by the frozen-policy study; one variable changes per profile. This does not establish generalization to arbitrary Minecraft tasks.
- **RGB policy:** explicitly optional in the original plan and still deferred. A screenshot is not an observation fed to these policies.
- **Mixed zombies/skeletons:** optional extension, still deferred; would require changed observations/task support and new training. Existing results must not be described as mixed-enemy results.
- **Special clustered or adversarial multi-directional spawn regimes:** not separately tested. The standard generator already varies angles and locations, but that is not proof of transfer to a deliberately different spawn distribution.
- **Beating humans:** an advanced milestone, not a requirement of the original plan; cannot be assessed before human data exist.

## Useful additions beyond the original plan

Survival optimization, a separate batch-of-three endless task, timed-arrival calibration, reward checks, critical-sound controls, attack timing and focus-fire telemetry, full checkpoint provenance, recovery receipts and a portable meeting packet were added. These are useful extensions, but do not erase the need for an honest human-baseline status.

The batch model's 42-kill video is the strongest of three fixed demonstration recordings. Its fresh-confirmation mean was 19.1 versus 17.7 parent kills and missed the predeclared improvement threshold. It remains an exploratory demo, not the final five-wave policy or a proven improvement.

## What is worth doing before submission?

1. Have a team member complete the short human session. Retain every attempt and report the scored set, including failures. Update the poster only after real data are checked.
2. Review author names, course requirements and the final printed-size preview with collaborators. The PDF is exactly A1 portrait, 594 x 841 mm.
3. Use the frozen existing final policies. New RGB/mixed-enemy training, more test-driven tuning or many additional exploratory runs are not needed to finish this project.

The main scientific limitations remain three training seeds, one arena/world, one behavior-history lineage, selected showcase videos, and a final optimization recipe that combines additional training with several setting changes. The evidence supports learned combat and some five-wave wins, not robust mastery of all encounters.
