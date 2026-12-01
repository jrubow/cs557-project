# Human vs. agent: recorded endless-batch comparison

On November 30, 2026 (America/Indianapolis), one experienced Minecraft player made **one recorded attempt using normal Minecraft keyboard and mouse controls**, with no endless-mode practice or retry. The comparison is the previously selected agent showcase, the best of three recordings with 12, 24 and 42 kills.

| Result | Human: one attempt | Agent: selected showcase |
| --- | ---: | ---: |
| Zombie kills | **42** | **42** |
| Batches cleared | **14** | **14** |
| Survival time, game seconds | 192.55 | 196.25 |
| End reason | Death | Death |

**They tied on kills and completed batches in these two runs.** The agent survived 3.70 seconds longer. A single human attempt versus the best of three agent recordings cannot establish equal skill, average performance, or human-level mastery.

## Watch both attempts

- [Human: 42 kills](human-42-kills.mp4) - complete attempt, including countdown and death/result screen; setup waiting removed. Video only, no audio.
- [Agent: 42 kills](../../meeting-20261125/media/batch-42-kills.mp4) - the previously selected showcase.

The human viewing copy is 1280 pixels wide. The untouched full recording and original MKV remain in the local session archive; [recording-status.json](recording-status.json) records the full MP4's SHA-256. The viewing-copy hash and decode/visual checks are in [video-verification.json](video-verification.json). No combat footage was removed.

## Rules and limits of the comparison

Both runs use the batch-of-three endless task: spawn three zombies, then spawn another three when all are killed. They use iron sword and armor, 20 starting health points, no healing, the same arena configuration, scenario seed 52002 and a 300-game-second limit. Both ended before the limit. The native datapack uses the project's spawn generator, with its spawn commands and initial yaw saved before play.

The human used a rendered first-person view, ordinary mouse look and normal Minecraft controls. The agent is the separate **batch +1M / 5M-total** policy with restricted structured observations and discrete actions every 0.2 game seconds. It is not the final five-wave survival10/4M policy. The interfaces and control timing differ; this is an illustrative comparison under shared combat rules, not an identical-input experiment or a new held-out agent test.

The human identified as an experienced player and knew the 42-kill target. Before this protocol was agreed, one practice round in the different five-wave diagram interface was attempted and then abandoned; zero scored rounds were played there. It is preserved in the [abandoned diagram-session records](../five-scenario-check/abandoned-diagram-session/) and excluded from this endless result. There was no practice attempt or retry in the native endless session. Synthetic setup checks used a separate QA world and are not human results.

## Evidence

- [Human result](human-result.json), [pre-play protocol and spawn sequence](human-protocol.json), and [timestamped start/end events](human-events.txt).
- [Agent episode and configuration](../../meeting-20261125/media/batch-42-kills.episode.json); the human protocol records the same agent checkpoint hash.
- [Comparison summary](comparison.json), [recording receipt](recording-status.json), and [video verification](video-verification.json).
- [Datapack hashes](datapack-hashes.json), [client settings](minecraft-options.txt), and [setup validation](setup-validation.json).
- Source: [native datapack builder](../../../combat_rl/native_human_pack.py), [window recorder](../../../scripts/record_native_human.py), and [native launcher](../../../native-human/).

The poster reads the human result and original agent episode directly, checks scenario/checkpoint identity, and recalculates its table. The separate [five-scenario agent check](../five-scenario-check/README.md) has moved out of this comparison. It remains supporting five-wave evidence and does not replace the 150-episode reserved test.
