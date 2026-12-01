# A1 research poster and project closeout

**[Download the A1 PDF](CS557_A1_Research_Poster.pdf)** | [Original-plan audit](PLAN_AUDIT.md) | [Human session instructions](HUMAN_SESSION.md) | [Meeting videos and full walkthrough](../meeting-20261125/README.md)

The poster is **A1 portrait, exactly 594 x 841 mm (23.39 x 33.11 inches)**, with embedded fonts, vector charts and clickable references. Print at **100% / actual size on A1**, without fitting to Letter or A4. The preview below is for reading on screen; print the PDF. Author names match the original planning document.

![A1 poster preview](poster-preview.png)

## Scientific message

The original three-condition experiment supports learning from shaped damage feedback. B and C have similar results here, so this experiment does not establish that full enemy information is better. Three-seed variability is visible, especially for outcome-only A.

The final survival recipe was chosen using development scenarios before the reserved test. It won 24/150 episodes across three training seeds (16%) and increased mean waves from 2.79 for its C/2M parents to 3.89. The preselected seed-0 demonstration model won 14/50. Additional training, stronger damage penalty, lower learning rate and a changed discount all contribute to this recipe; this is not a reward-only causal comparison.

Behavior traces support improved aiming and some critical-hit and retreat-attack behavior. They do not establish consistent focus fire or reliable wall escape. The 42-kill batch video is a selected showcase from a different task, not the policy's average score.

The new equipment study shows strong dependence on gear: **10/60 iron-reference wins, 0/60 with a wooden sword, 27/60 with a diamond sword, 0/60 with leather armor, and 57/60 with diamond armor**. These are the same frozen policies on matched fresh scenarios, changing one component at a time. The 95% diamond-armor result describes an easier equipment condition; it does not replace the standard iron-equipment reserved test. See [all transfer results](EQUIPMENT_RESULTS.md).

## Added for the poster

- Original nine-run training curves, with equal weight per training seed, saved in `learning-curve-bins.csv` and vector figures. The changing curriculum is labeled explicitly.
- Successful five-wave completion time: `completion-times.csv` / JSON. Failed-episode duration is excluded; no wins means an undefined successful-completion time, not zero seconds.
- Frozen-policy equipment transfer: `equipment/` holds the protocol, complete per-model/per-profile episodes, receipts and saved configurations; `equipment-summary.json` gives seed-level results. Three preselected policies x five profiles x 20 fresh scenarios = 300 episodes. No policy was trained or reselected.
- An executable human benchmark: two practice plus five scored rounds, separate files, anonymous IDs, ready screens and matched PPO scenarios. **Actual human results remain pending.** The frozen agent has completed the five comparison scenarios: **4.2 average waves, 12.2 average kills, and 2/5 five-wave wins**. The poster's agent column is calculated from [the saved episode records](human-comparison/README.md); this small comparison does not replace the larger reserved test.
- A traceable audit of the original two-page plan, including approved compact actions and explicitly optional RGB/mixed-enemy work.

## Rebuild

Run from the repository root using Python with NumPy, Matplotlib, ReportLab and pypdf. The analysis is offline and does not launch Minecraft:

```powershell
python scripts/analyze_poster.py
python scripts/build_a1_poster.py
pdftoppm -scale-to 1800 -singlefile -png reports/poster-20261129/CS557_A1_Research_Poster.pdf reports/poster-20261129/poster-preview
```

The poster builder uses Windows Arial fonts. The build used NumPy 2.4.6, Matplotlib 3.11.2, ReportLab 4.4.9 and pypdf 6.21.4. On this PC the existing training Python supplies analysis dependencies and the Codex bundled Python supplies PDF dependencies. No changes to the training algorithms or checkpoints are needed to rebuild the poster.

`scripts/build_a1_poster.py` checks text-box heights and exact page dimensions are checked after rendering. `analysis-summary.json` records hashes of numeric inputs; `MANIFEST.json` records the final packet hashes and validation. The original scientific results remain unchanged. On `submission-ready`, duplicate meeting exports, redundant viewing assets, SVG figure exports and the layout diagnostic were omitted; the complete historical packets remain on `codex/windows-validation`.

The submission build exports PNG/PDF figures without recreating the removed SVGs. An optional layout diagnostic can be written outside the packet with `scripts/build_a1_poster.py --layout-report <path>`. Neither is required to view the poster or reproduce its numerical analysis.

The November 30 poster revision simplifies the language, explains the actual reward values, adds the endless batch showcase and its separate fresh-check average, and includes a table for matched human/agent results. The agent's five-scenario results are filled in; human scores remain pending. The equipment results now use a compact table; the full equipment chart is still available in `figures/`. Poster links and the QR code point to `submission-ready`.

The packet's `.gitattributes` preserves its exact file bytes, including CSV newlines. Manifest hashes of repository source code normalize CRLF to LF for cross-platform checkouts; the equipment protocol separately retains the raw hashes of files actually used on this Windows PC.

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

One team member should complete the [human session](HUMAN_SESSION.md). Until then, the poster says human data are pending. RGB policies, mixed enemies, adversarial spawn layouts and broad world generalization are uncompleted optional extensions, not results of this study. The full list is in the [audit](PLAN_AUDIT.md).
