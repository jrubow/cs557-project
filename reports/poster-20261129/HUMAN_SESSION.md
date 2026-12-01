# Completed human session: normal Minecraft, endless batches

**Completed November 30, 2026, on this Windows PC.** One experienced player used ordinary Minecraft keyboard/mouse controls for one recorded attempt. They defeated **42 zombies**, cleared **14 batches**, and survived **192.55 game seconds**, ending in death. There was no native endless practice or retry.

The comparison is the existing batch agent's selected 42-kill recording: 14 batches and 196.25 game seconds, also ending in death. See the [comparison, both videos and evidence](human-comparison/README.md). This is one human attempt versus the agent's best of three recordings, not an average-vs-average study.

## Agreed protocol

The user replaced the planned diagram-based five-wave benchmark before native play. They wanted to play actual Minecraft and compare against the more challenging endless showcase. The rules were fixed before the attempt:

- Same batch-of-three task, arena configuration and scenario seed 52002 as the selected agent video.
- Iron sword and armor, 20 initial health points, no healing.
- Spawn the next three zombies only after all three in the current batch die.
- Stop at death or 300 game seconds.
- One attempt; no endless practice or retry; record the attempt on video.

The frozen comparator is the batch +1M agent at 5,001,216 total training decisions. Human and agent control/observation interfaces differ. The player knew the 42-kill target. These limitations accompany the result rather than being hidden behind a claim of equal skill.

## How the attempt was run

A separate Minecraft 1.21/Fabric client used normal controls and rendering. A datapack handled the arena, initial loadout, pre-generated spawns, counters, timer and one-attempt start gate. Before the real world was opened, a separate QA world verified batch counting, the 6,000-tick time limit and death scoring. A capture test verified the Minecraft picture.

The continuous window recorder confirmed live frames before `/function cs557:arm` enabled the start gate. The player entered `/trigger cs_start`; a five-second countdown preceded combat. The game logged the start and final result. The recorder retained eight seconds after the result, closed cleanly and saved MP4 plus original MKV. The MP4 and smaller viewing copy passed full decode checks; sampled combat and death/result frames were visually checked.

The completed attempt must not be reset or silently replaced. Reproduction or additional participants would be new, separately declared attempts. The existing setup does not schedule another session.

## Earlier workflow, retained separately

The earlier five-wave diagram interface had one practice round and zero scored rounds before the user clarified the intended comparison. Its records and protocol are preserved with the [five-scenario agent check](five-scenario-check/README.md). That check is useful agent-only evidence, but its survival10/4M policy and five-wave task are not the comparator for this human endless run. The old launcher remains in the source for reproducibility; it is not the current human-study procedure.
