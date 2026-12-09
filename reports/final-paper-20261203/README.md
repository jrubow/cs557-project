# CS 557 final report

**Working draft:** the current manuscript and PDF are being revised directly.
Packaging is deferred. The existing source ZIP is an older snapshot and is
intentionally not being refreshed during these edits.

`CS557_Final_Report.pdf` is the six-page course report. It expands the supplied
midterm `main.tex`, retaining its title, authors, IEEE journal layout, and plain
academic style. The paper follows the project's progression from basic
combat learning to survival optimization, equipment transfer, endless combat,
behavior analysis, and human play.

`CS557_Final_Report_Source.zip` contains an editable copy of the manuscript,
prebuilt vector figures, table fragments, and the provenance files. Upload the
ZIP to Overleaf and select `main.tex` as the main document, or extract it and
compile locally. Minecraft, Python, and the training environment are **not**
needed to compile the paper. The ZIP does not include experiment videos or model
weights; those remain in the project repository.

## Compile the paper

Use a current TeX distribution with IEEEtran and the packages named in `main.tex`.
For example, from this directory:

```text
tectonic main.tex
```

Alternatively, run `pdflatex main.tex` twice to resolve references. The delivered
PDF was compiled with Tectonic 0.17.0 and visually checked on all six pages.
The build uses embedded fonts and vector figures. No BibTeX step is required:
the bibliography is included in `main.tex`.

## Regenerate figures and tables

The included assets are sufficient for manuscript edits. To regenerate them from
the original exports, run `python build_assets.py` **from this folder in the full
project checkout**, with NumPy and Matplotlib installed. The script reads the
saved reports, checks episode totals and selected outcomes, and writes
`source-manifest.json` with input hashes. It does not train or evaluate a policy.
The source ZIP alone does not contain those underlying experiment exports.

## Evidence map

All paths below are relative to the project repository root. The evidence
snapshot before this report was commit
`9a666b6ec53a80ea0113f79f798af5fe8665a822` on `submission-ready`.

| Paper content | Primary project evidence |
| --- | --- |
| Environment, actions, rewards, network | `configs/comparison.json`; `combat_rl/env.py`, `task.py`, `policies.py`, `train.py` |
| Original A/B/C and C/2M results | `reports/study-20261121/results.json`; `OPTIMIZATION_PLAN.md`; `reports/meeting-20261125/evidence/cs557-optimization/` |
| Own PPO results and learning curves | `reports/native-ppo-20261207/study/summary.json`, `learning-curve-bins.csv`, `evaluations/`, and `training/` |
| Survival selection and reserved test | `SURVIVAL_PLAN.md`; `reports/final-study-20261122/SELECTION.md`; `reports/poster-20261129/analysis-summary.json` and `completion-times.json` |
| Equipment transfer | `reports/poster-20261129/equipment-summary.json` and `equipment/protocol.json` |
| Endless calibration and adaptation | `docs/endless-calibration.md`; `reports/meeting-20261125/evidence/cs557-endless-calibration-recovery/`; `reports/final-study-20261122/batch-evidence.json` |
| Learned behavior and sensor controls | `docs/behavior-observations.md`; `reports/final-study-20261122/behavior-summary.json` and `critical-controls.json` |
| Retrospective attack timing and 42-kill critical cues | `reports/attack-timing-20261208/`; `scripts/analyze_attack_timing.py` |
| Own PPO implementation and validation | `combat_rl/ppo.py`, `native_train.py`, `native_evaluate.py`; `reports/native-ppo-20261207/` |
| Native recorded human comparison | `reports/poster-20261129/human-comparison/`; `reports/meeting-20261125/media/batch-42-kills.episode.json` |
| Separate five-scenario check | `reports/poster-20261129/five-scenario-check/` |
| Hardware and measured training rates | `reports/poster-20261129/hardware-summary.json` |
| Collaborator playtest package | `playtest/README.md` |

`source-manifest.json` hashes the exports read by the figure/table generator.

Training curves now use `combat_rl/training_curves.py`, shared with the poster.
The old SB3 logs were converted to the same columns as our PPO logs, with their
origin retained. That format-only change reproduced the existing figures exactly
and left the PDF unchanged. See `docs/experiment-logs.md` in the checkout.
`provenance.json` additionally identifies the source manuscript, methods and
protocol files. `verification.json` records the delivered PDF checks.

## Classroom observations

`classroom-observations.json` records the project author's December 3 account:
five different inexperienced players scored 0, 0, 1, 1, and 3 with the same
three-zombie batches and iron equipment. An experienced player's two scores were
recalled as approximately 16 and 50. These observations were not video-recorded
for the study or verified from episode logs. They appear in a separate subsection
and are not pooled with the recorded P01 attempt or controlled agent evaluations.

## Completed PPO study and attack analysis

The December 8 revision adds the completed own-PPO study: 5.2M new training
actions, 620 evaluations, fresh learning curves, and continuation results. It
explains the initial SB3 use and subsequent implementation requirement, so the
poster and report can be read together. Earlier equipment, behavior, and recorded
human results retain their original provenance. The central endless human
comparison remains the original 42-kill video and one recorded human attempt.

The report also includes a retrospective attack-timing study and the author's
manual observation of consistently recurring critical strikes in that video.
The archived trace contains 93 critical cues. Across 20 endless-policy episodes,
damage followed 41.3% of cooldown-spaced requests versus 2.3% of early requests.
The full methods and sensitivity checks are in `reports/attack-timing-20261208/`.

See `docs/course-track-audit.md` and `docs/native-ppo.md` in the project checkout.
The project-root `TODO.md` tracks final author review and external course-rule
interpretation; the source ZIP includes a snapshot as `SUBMISSION_TODO.md`.

## December 4 wording revision

The report was shortened from nine pages to six using the original font size
and margins. Index terms were removed; proposal approval appears once in the
abstract; policy evaluation uses plain terminology; repeated caveats and
run-management details were condensed. All main experimental stages remain.
The earlier draft is retained locally under the ignored `build/` directory.

## December 9 wording revision

The report uses short hyphens in prose and retains IEEE's conventional dash
after the abstract heading. The abstract refers to the agreed project scope
without emphasizing approval and describes the policy without an unexplained C label.
SB3 is named as the implementation reference in the abstract, setup, validation,
results, and comparison table. The report explains how our own rollout and PPO
update code was checked against SB3's calculations and training performance,
while retaining the chronology of the two studies. Numerical checks and similar
C performance provide complementary evidence that the implementation works.
The goal now specifies an experienced human player. A/B/C are introduced before
their observation settings are discussed, and the action-count explanation uses
plain language. Saturation keeps hunger constant; a separate game rule disables
health regeneration. The course/date footer has been removed. All measured
results are unchanged, and the report remains six pages with the same font size
and margins.

A second pass covers the whole report. It connects short, fragmented sentences,
defines the actor, critic, rollout, advantage estimate, training seeds, and
scenario seeds, and explains policy labels and behavior measures before using
them. Repeated descriptions and numbers already shown in tables were shortened
to make room. The results tables, figures, and experiment inputs are unchanged.
All six rebuilt pages were visually checked. The existing source ZIP was left
byte-for-byte unchanged, including its modification time.
