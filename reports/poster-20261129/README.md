# A1 research poster and project closeout

**[Download the A1 PDF](CS557_A1_Research_Poster.pdf)** | [Original-plan audit](PLAN_AUDIT.md) | [Human vs. agent and both videos](human-comparison/README.md) | [Five-scenario agent check](five-scenario-check/README.md) | [Meeting videos and full walkthrough](../meeting-20261125/README.md)

The poster is **A1 portrait, exactly 594 x 841 mm (23.39 x 33.11 inches)**, with embedded fonts, vector charts and clickable references. Print at **100% / actual size on A1**, without fitting to Letter or A4. The preview below is for reading on screen; print the PDF. Author names match the original planning document.

![A1 poster preview](poster-preview.png)

## Scientific message

The original three-condition experiment supports learning from shaped damage feedback. B and C have similar results here, so this experiment does not establish that full enemy information is better. Three-seed variability is visible, especially for outcome-only A.

The final survival recipe was chosen using development scenarios before the reserved test. It won 24/150 episodes across three training seeds (16%) and increased mean waves from 2.79 for its C/2M parents to 3.89. The preselected seed-0 demonstration model won 14/50. Additional training, stronger damage penalty, lower learning rate and a changed discount all contribute to this recipe; this is not a reward-only causal comparison.

Behavior traces support improved aiming and some critical-hit and retreat-attack behavior. They do not establish consistent focus fire or reliable wall escape. The 42-kill batch video is a selected showcase from a different task, not the policy's average score.

One experienced human playing normal Minecraft matched that showcase at **42 kills and 14 endless batches**. The human survived **192.55 game seconds**, the agent **196.25**, and both died. The human made one attempt with no endless practice or retry; the agent video is the best of three recordings. This tie describes these two runs, not equal average skill. See the [recorded comparison and protocol limits](human-comparison/README.md).

The new equipment study shows strong dependence on gear: **10/60 iron-reference wins, 0/60 with a wooden sword, 27/60 with a diamond sword, 0/60 with leather armor, and 57/60 with diamond armor**. These are the same frozen policies on matched fresh scenarios, changing one component at a time. The 95% diamond-armor result describes an easier equipment condition; it does not replace the standard iron-equipment reserved test. See [all transfer results](EQUIPMENT_RESULTS.md).

## Added for the poster

- Original nine-run training curves, with equal weight per training seed, saved in `learning-curve-bins.csv` and vector figures. The shared curriculum is explained in the training text, with labeled wave-limit stages and dotted transition markers on the graph. Behavior annotations mark observed C seed-0 checkpoints; their measurements and source hashes are saved in [behavior-milestones.json](behavior-milestones.json).
- Successful five-wave completion time: `completion-times.csv` / JSON. Failed-episode duration is excluded; no wins means an undefined successful-completion time, not zero seconds.
- Frozen-policy equipment transfer: `equipment/` holds the protocol, complete per-model/per-profile episodes, receipts and saved configurations; `equipment-summary.json` gives seed-level results. Three preselected policies x five profiles x 20 fresh scenarios = 300 episodes. No policy was trained or reselected.
- A completed, video-recorded human comparison in native Minecraft endless mode: one human attempt versus the selected batch-agent showcase. The poster reads [the saved human result](human-comparison/human-result.json) and original agent episode directly.
- A separate [five-scenario agent check](five-scenario-check/README.md): **4.2 average waves, 12.2 average kills, and 2/5 five-wave wins**. Its unchanged records remain in the supporting packet, outside the human comparison; the check is omitted from the poster. It does not replace the larger reserved test. The abandoned diagram protocol and its one practice round are retained there as historical evidence.
- A traceable audit of the original two-page plan, including approved compact actions and explicitly optional RGB/mixed-enemy work.

## Hand-coded reference in section 3

The dashed line is a controller written as fixed rules, with no training. It uses the same structured observation and discrete actions as PPO, but only reads the latest observation. The plotted result is the full-information version: **2.54 average waves over 50 test scenarios, with no five-wave wins**. A separate restricted-view version averaged 2.22 waves; it is not the line shown on the poster.

The rules in [policies.py](../../combat_rl/policies.py) are simple. Pick the nearest available zombie by horizontal distance, turn toward it, and adjust the camera pitch toward its torso using the allowed turn increments. Once the target is within 60 degrees of the agent's heading, walk forward if it is farther than 2.2 blocks, walk backward if it is closer than 1.5 blocks, and otherwise stay still. Check for an attack every four actions (16 ticks, or 0.8 game seconds in the published setup), and swing only if the target is less than 3 blocks away and less than 20 degrees off-center horizontally. If no zombie is available in the observation, turn right by 10 degrees to search. The rules do not jump, sprint or strafe, learn from rewards, or track the weapon's live cooldown; the attack timing is a fixed schedule.

This gives a simple comparison for how far manually chosen combat rules can get. Section 3 now includes a shorter version of this explanation. Its reference value is read directly from the published `heuristic full` row in [the study summary](../study-20261121/summary.csv).

The December 1 layout revision gives sections 3 and 4 taller chart frames, puts their legends in separate space above the axes, and removes redundant multi-line A/B/C tick labels. All vector plots are placed with uniform scaling, preserving the original proportions of text and bars. The lower right sections were reflowed to keep the poster on one A1 page.

## Behavior labels on the training graph

- **102,400 training actions: first sampled critical-hit cues.** The behavior pass recorded 2 cues in 10 scenarios, versus zero at the sampled 10,240 and 51,200 checkpoints. The independent earlier critical-cue study found the same first sampled checkpoint, with 6 cues in its separate episodes.
- **501,760 training actions: first qualifying hit-and-retreat windows.** Seven one-second windows across 6 of 10 scenarios dealt damage while moving backward and away from a nearby enemy, with none received. Earlier sampled checkpoints through 296,960 had zero qualifying windows.
- **1,000,448 training actions: aiming progress.** 27.8% of 943 attack requests fell inside the geometric aiming band, versus 13.4% at 102,400 training actions. This is the original training endpoint, not a claim that aiming began at 1M.
- **1,000,448 training actions: more frequent critical-hit sounds.** The same ten-scenario behavior pass recorded 44 critical sound cues over 943 attack requests, or **4.7 cues per 100 attacks**, compared with 2 over 859 (0.23 per 100) at 102,400 actions. The new endpoint arrow reports that increase; it does not identify when crits became "common" or measure the fraction of landed hits that were critical. The separate earlier crit-history pass found 40 cues over 945 attacks (4.2 per 100); these are different replays and are not pooled.

The later behavior checkpoints reached 88 cues over 729 attacks at 2M (12.1 per 100) and 184 over 1,032 at 4M (17.8 per 100). Those checkpoints are beyond this graph's 1M range and are not placed on its training curve.

The vertical dotted lines at 100k and 300k have been restored with a **More waves** legend and stage labels: **1 wave**, **Up to 3 waves**, and **All 5 waves**. Section 2 explains curriculum learning as starting with a simpler task so the agent can learn basic combat before handling more waves. These original thresholds come from the saved training configuration: the wave limit rises from 1 to 3 after 100k training actions and from 3 to 5 after 300k. The corresponding five-wave evaluations use all five waves. The curves therefore reflect both learning and a changing training task; the dotted lines are not learned-behavior events. No training settings or plotted results were changed.

These annotations come from separate replays of **one C seed-0 lineage**, using ten matched scenarios per checkpoint. The plotted curves still average three training seeds for each A/B/C condition. Arrows align checkpoints with the training-time axis; their height follows the C group mean and is not a behavior score. Sampled observations cannot identify an exact learning time, establish intent, or show that all seeds learned a behavior together. Critical cues are deduplicated nearby attack sounds, and the aiming band is a geometric proxy. The [full behavior analysis](../final-study-20261122/README.md#behavior-interpretation) gives definitions and later checkpoints.

## Hardware, timing and future work

The [verified hardware inventory](hardware-inventory.json) records this project's PC: **AMD Ryzen 7 9800X3D (8 cores), NVIDIA GeForce RTX 3080 Ti (12 GiB VRAM), and 32 GiB installed RAM**. The original checkpoint metadata records **CPU-based PPO**, one Minecraft environment and hidden layers of 128/128 units. The GPU specification describes the machine; it does not mean PPO training used CUDA.

[hardware-summary.json](hardware-summary.json) derives timing from the nine original A/B/C training monitors. Their last completed episodes cover roughly one million environment actions in **1.27-1.93 wall-clock hours** (about **144-219 actions/second**). The poster rounds this to 1.3-1.9 hours. These monitor windows include the work occurring during training, but exclude unfinished final episodes and later save/cleanup. They are observed end-to-end timings, not an isolated CPU/GPU benchmark or a guarantee for later configurations.

The single-PC compute and time budget motivated a compact model and limited the amount of training and tuning. We did not benchmark the largest network the hardware could hold. Throughout the poster, **training actions** means sampled environment actions, normally held for four Minecraft ticks. These counts are not PPO gradient updates; an update learns from a batch of collected actions.

The future-work section proposes a trained CNN visual adapter to predict C-like state features from RGB images, followed by policy fine-tuning toward fully visual control. This remains a proposal, not an implemented conversion. Other proposed extensions are shields for blocking, food with a movement-speed cost while eating and hunger restoration to enable healing, and items needing more complex controls. These would require additional observations/action support, training and evaluation, beyond the project's allocated time and resources.

## Rebuild

Run from the repository root using Python with NumPy, Matplotlib, ReportLab and pypdf. The analysis is offline and does not launch Minecraft:

```powershell
python scripts/analyze_poster.py
python scripts/build_a1_poster.py
pdftoppm -scale-to 1800 -singlefile -png reports/poster-20261129/CS557_A1_Research_Poster.pdf reports/poster-20261129/poster-preview
```

For an existing packet, `python scripts/analyze_poster.py --learning-only` rebuilds the training plot, behavior annotations, hardware timing summary and their analysis metadata. Then rebuild the PDF and preview as above. Run the full analysis command to refresh wording in every figure.

The poster builder uses Windows Arial fonts. The build used NumPy 2.4.6, Matplotlib 3.11.2, ReportLab 4.4.9 and pypdf 6.21.4. On this PC the existing training Python supplies analysis dependencies and the Codex bundled Python supplies PDF dependencies. No changes to the training algorithms or checkpoints are needed to rebuild the poster.

`scripts/build_a1_poster.py` checks text-box heights and exact page dimensions are checked after rendering. `analysis-summary.json` records hashes of numeric inputs; `MANIFEST.json` records the final packet hashes and validation. The original scientific results remain unchanged. On `submission-ready`, duplicate meeting exports, redundant viewing assets, SVG figure exports and the layout diagnostic were omitted; the complete historical packets remain on `codex/windows-validation`.

The submission build exports PNG/PDF figures without recreating the removed SVGs. An optional layout diagnostic can be written outside the packet with `scripts/build_a1_poster.py --layout-report <path>`. Neither is required to view the poster or reproduce its numerical analysis.

The December 8 log cleanup converts the original SB3 monitor/progress files to the same episode/update schema as our PPO. The poster and paper use the shared code in `combat_rl/training_curves.py`. All 180 poster training bins and the rendered graph reproduce exactly, so the printed poster PDF is unchanged. See the [log format and regeneration guide](../../docs/experiment-logs.md).

The November 30 poster revision simplifies the language, explains the actual reward values, and adds the endless batch showcase and its separate fresh-check average. The human/agent table contains the completed native endless comparison: kills, batches and survival time, with one human attempt and the agent's best of three recordings identified. Its column headings link to the two videos. The conclusion states that the policy achieved a comparable score in this run; the data do not establish general inferiority or superiority to expert players. The five-scenario check, detailed training-graph explanation and separate "What did it learn?" block are omitted from the poster; their evidence and definitions remain in this packet. The equipment results use a compact table; the full chart remains in `figures/`. For manual submission, the poster also omits the QR code, repository footer and decorative green rules at the top and bottom.

The packet's `.gitattributes` preserves its exact file bytes, including CSV newlines. Manifest hashes of repository source code normalize CRLF to LF for cross-platform checkouts; the equipment protocol separately retains the raw hashes of files actually used on this Windows PC.

The later full-text revision follows the author's supplied conversational writing sample: it explains what we did, what the numbers mean and why the choices matter. All nine sections and the chart wording were reviewed. Terms such as CNN are explained in place, while measured results, reward values, hardware, sample counts and comparison limits stay the same. The behavior labels describe detected sounds, attacks while backing away and the existing aiming-band measure; they do not turn those proxies into confirmed hit rates or exact learning times.

## Equipment protocol

The original plan deferred equipment testing until the core worked. This final bounded study keeps all three selected 4M policies frozen, uses scenarios 300000-300019 shared across every cell, and changes only one equipment component relative to iron sword / iron armor:

1. Iron reference.
2. Wooden sword, iron armor.
3. Diamond sword, iron armor.
4. Iron sword, leather armor.
5. Iron sword, diamond armor.

The evaluator writes its model/source hash manifest before evaluation, refuses existing output directories, flushes every episode, saves per-cell completion receipts and verifies unchanged inputs. It never calls training or model selection. The Windows supervisor receipt records observed exit/cleanup outcomes. Minecraft may print a Gradle failure during native cleanup; that line alone is not the Python evaluator's completion status.

All 300 episodes completed and the evaluator exited 0 with unchanged frozen inputs. The original supervisor receipt listed three remaining numeric PIDs, so it is **not a clean-shutdown receipt**. An independent desktop check found no project runtime or port-8000 listener; reported PIDs were subsequently observed as unrelated processes, consistent with PID reuse, and were left untouched. Both `equipment-supervisor.json` and `equipment-postflight.json` are retained. A regression-tested follow-up makes the supervisor check process creation identity before waiting on/reporting descendants. It does not rewrite this experiment's historical receipt or results.

Reproducing an already published scenario set is a replication, not a new held-out test. Use a new output directory; do not silently replace unsuccessful episodes. The scripts do not overwrite an old experiment.

## What is still needed?

The [human session is complete](HUMAN_SESSION.md), under the user-approved native endless protocol. The same-observation/action five-wave human experiment from the original plan was replaced, not completed as originally written. Review the final poster with collaborators. RGB policies, mixed enemies, adversarial spawn layouts and broad world generalization remain optional extensions, not results of this study. The full status is in the [audit](PLAN_AUDIT.md).
