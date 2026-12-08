# Submission TODOs

## Requested eight-seed extension - prepared, not running

- [x] Prepare eight seeds per A/B/C condition, reusing five completed native runs.
- [x] Prepare eight C continuations to 2M, survival10 to 4M, then +1M endless.
- [x] Fix 3,200 new evaluation episodes and seed-level stability summaries.
- [x] Validate stage changes and repeated manual pause/resume offline.
- [ ] Receive a new explicit start signal; no scheduled start is active.
- [ ] Complete the roughly 73-hour queue and update the paper with eight-seed results.

See `docs/native-eight-seed.md`. All training and evaluation in this new queue
uses our implementation, with entirely native policy ancestry.

## Implementation track - current status, December 8

The project now includes an independent PPO implementation. Historical experiments
and checkpoints remain attributed to Stable-Baselines3. The substantial native
training study completed on December 8 at 6:27 a.m. EST: 5.2M new actions and
620 evaluations in 7.48 hours. The 3 a.m. fallback remains disabled.

- [x] Implement actor/critic, seven categorical action components, rollout
  collection, GAE, clipped PPO loss, value loss, entropy, minibatch training,
  gradient clipping, and checkpoint save/load in project code.
- [x] Handle termination, time-limit truncation, rollout boundaries, and reset
  observations explicitly.
- [x] Test calculations, finite updates, sampling/log probabilities, save/resume,
  and learning a small contextual bandit from scratch.
- [x] Validate converted checkpoint outputs and an optimizer update against SB3.
- [x] Complete short real Minecraft fresh training, resume, survival/endless
  continuation, and evaluation checks; preserve input checkpoint hashes.
- [x] Compare all three course tracks and document why implementation is closest.
- [x] Explain the midterm's PPO/SB3 choice and Homework 2 overlap in the report.
- [x] Prepare a serial queue with source snapshots, checkpoint recovery, explicit
  test splits, and an inactivity watchdog instead of an overall deadline.
- [x] Receive the author's start signal, then launch and verify the prepared queue.
- [x] Finish and analyze the fresh native study and imported-policy continuations.
- [x] Replace the report's pending-study text with those measured results.
- [x] Analyze cooldown spacing and critical cues from the original 42-kill video
  and saved behavior traces; add the results to the report.
- [ ] Resolve any instructor interpretation of the homework overlap and permitted
  numerical/autodiff dependencies. The pasted rubric does not define these details.
- [x] Map implementation, challenging task, validation and design experiments to
  the rubric in `docs/course-track-audit.md`; external interpretations remain above.

See `docs/course-track-audit.md`, `docs/native-ppo.md`, and the validation evidence
in `reports/native-ppo-20261207/`. PyTorch supplies tensors/autodiff/Adam; the new
learning loop does not import SB3. Reusing an existing policy retains its original
training history, with new native training counted separately.

## Report review

- [x] Remove index terms.
- [x] Mention proposal approval only once, in the abstract.
- [x] Replace "frozen" policy terminology with descriptions of trained policies
  evaluated without further training.
- [x] Replace defensive contrasts with direct descriptions and consolidate
  material limitations.
- [ ] Finish the author's review of the updated six-page report before submission.
