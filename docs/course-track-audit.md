# Course project track audit - December 8, 2026

The **implementation track is the closest fit**. Minecraft combat is already the
challenging task, and the existing experiments cover reward design, available
information, equipment, training budget, and survival settings. The missing piece
was owning the PPO learning algorithm. We have now implemented and validated it,
completed fresh training and continuation experiments, and added measured results
to the six-page final report.

This audit uses the rubric pasted by the project author in the chat. It does not
claim an instructor decision about whether the submission meets the rubric.

| Track | Work already present | Remaining gap | Assessment |
| --- | --- | --- | --- |
| Implementation | Minecraft combat; reward, information, equipment and behavior studies; independent PPO plus 5.2M new training actions and 620 evaluations completed December 8. | Instructor interpretation of homework overlap and allowed numerical dependencies remains external. | Best fit to the original proposal; implementation and measured learning evidence are complete. |
| Analysis | Extensive comparisons of one learning algorithm across reward/information settings and combat variants; random and hand-coded reference controllers. | The rubric asks for multiple learning algorithms and multiple tasks. A/B/C use PPO, and the reference controllers do not supply additional deep RL algorithms. | Would require a broader new experiment suite. |
| Improvement | A clear weakness (survival) and tested changes that improved five-wave completion; unsuccessful endless adaptation was also measured. | The strongest result combines reward, discount, learning rate, and extra training. A clearer algorithmic variant and an equal-budget comparison would support this track better. | Plausible research direction, but less direct than completing our PPO implementation. |

## What we own in the implementation

`combat_rl/ppo.py` implements the actor and critic, factorized categorical action
distribution, rollout collection, generalized advantage estimation, clipped PPO
policy loss, value loss, entropy bonus, minibatch training, gradient clipping,
and checkpoint state. PyTorch supplies tensors, automatic differentiation, and
Adam. Gymnasium describes the environment interface; CraftGround runs Minecraft.
The training loop calls no Stable-Baselines3 learning components.

`combat_rl/native_train.py` and `native_evaluate.py` connect that algorithm to our
existing arena. The `native-train` installation extra does not require SB3.
The original `combat_rl/train.py` remains available to reproduce the earlier study.

## What the existing experiments establish

- **Reward and information:** A/B/C, three training seeds each, equal original
  budgets. Evidence: `reports/study-20261121/results.json` and
  `configs/comparison.json`.
- **Training budget and survival design:** continuations, validation selection,
  and a separately reserved test. Evidence: `OPTIMIZATION_PLAN.md`,
  `SURVIVAL_PLAN.md`, `reports/final-study-20261122/`.
- **Equipment:** 300 episodes changing the sword or armor. Evidence:
  `reports/poster-20261129/equipment-summary.json`.
- **Behavior and endurance:** critical attacks, aiming, retreating, target focus,
  wall movement, and endless calibration. Evidence: `docs/behavior-observations.md`
  and `docs/endless-calibration.md`.
- **Human play:** a recorded native Minecraft attempt plus separately identified
  classroom observations. Evidence: the poster's `human-comparison/` folder and
  the final paper's `classroom-observations.json`.

Reward and information comparisons isolate specific design choices. Survival
tuning changes several settings together, so its gain should remain attributed
to the combined recipe. The overnight study repeats original reward/information
settings; it does not add a broad hyperparameter sweep.

## Midterm plan and homework overlap

The supplied midterm manuscript explicitly states that we planned to use PPO
and the Stable-Baselines3 implementation. Its SHA-256 is
`163e75b0541a81c8294331d01e790a16f7c19d00a45839df40ae6310df95ec89`.
The author reports that this plan preceded Homework 2, which also implemented
PPO, and that the instructor did not raise an objection to the midterm plan.
The manuscript itself establishes the declared method; it does not establish
an explicit exception to the homework rule.

The report therefore explains the chronology and the Minecraft application
directly. Whether the rubric's phrase "different algorithm/task" permits this
task distinction remains an instructor interpretation. We should not claim a
specific waiver from silence. The pasted rubric also does not specify which
autodiff/optimizer dependencies are permitted; our PyTorch boundary is explicit.

## Result provenance and completed implementation study

The existing figures and results were generated with SB3. Reusing those policies
is useful: we can import their weights and Adam state, verify identical outputs,
and continue training with our code. This preserves their combat skill and saves
time. Those runs remain **SB3-trained policies continued with project-owned PPO**.

Fresh native runs started from newly initialized networks. Their results show
what our implementation learned on its own. Both types have separate native-action
counts, source hashes, checkpoint hashes, configuration, seeds, and episode files.

The [completed study](../reports/native-ppo-20261207/README.md) trained five fresh
1M policies and two 100,352-action continuations, with 620 new evaluations.
Fresh C averaged 2.48 waves versus 2.51 for the earlier reference; survival wins
increased from 4/30 to 12/30 after continuation. Endless mean kills changed from
20.4 to 20.7. The six-page report includes these results and explains why the
earlier poster has different numbers. Equipment, behavior, and the recorded
human comparison retain their earlier provenance. The own-PPO implementation,
validation, challenging application, and design comparisons are now documented;
the instructor makes the final rubric determination.
