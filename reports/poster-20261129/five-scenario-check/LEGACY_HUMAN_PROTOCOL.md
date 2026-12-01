# Superseded protocol: five-wave diagram benchmark

**Historical protocol, not the current human comparison.** It was replaced before the native endless attempt. One diagram practice round and zero scored rounds were completed. The original instructions below are retained to explain the predeclared agent scenarios; their pending-status language describes that earlier plan. See the [completed native session](../HUMAN_SESSION.md) and [separate agent-check results](README.md) for current status.

**Prepared, not yet collected.** Allow about 10-15 minutes for instructions, Minecraft startup, two practice rounds, five scored rounds and the automated comparison. Long survival can make the session longer (the unchanged episode limit is 600 game seconds). Do not start while another Minecraft evaluation is active.

**Agent results are now available:** the frozen policy completed scenarios 300100-300104 on November 30, averaging 4.2 waves and 12.2 kills, with 2/5 full clears. See the [saved agent check and evidence](README.md). Human play has not started; the human column remains pending.

On this PC, open PowerShell in the project folder and run:

```powershell
.\scripts\start_human_session.ps1 -Participant P01
```

Use P02, P03, etc. for additional participants. These are anonymous IDs, not names. If PowerShell's script policy blocks the launcher, the equivalent command is:

```powershell
& 'C:\Users\Admin\Documents\Codex\cs557-env\python.exe' -m combat_rl.human_session --participant P01
```

On another Windows setup, use the project's documented Conda environment, install the optional `human` dependency and run `python -m combat_rl.human_session --participant P01`. The Windows supervisor expects the documented Java 21 installation within that environment.

## What to do

Focus the window titled **CS557 structured-observation human baseline**. Press Enter at each ready screen, then survive and defeat the zombies. Play using only this diagram window. The ordinary Minecraft window may be blank or appear nearby; it is not the observation interface for this comparison.

| Control | Action |
| --- | --- |
| W / S | Forward / backward |
| A / D | Strafe left / right |
| Left / right arrows | Turn aim |
| Ctrl + left / right | Faster turn |
| Up / down arrows | Aim up / down |
| Space | Jump |
| Shift | Sprint |
| F | Attack; hold to repeat at the agent's decision frequency |
| Escape | End the session; partial results are saved |

The triangle is you, facing up on the heading-up map. Red circles are observed zombies; green bars show their health. The C condition hides enemies outside the 100-degree field of view. Check the player health, wave, yaw and pitch in the top text. Multiple controls can be held together. There is no pause within a scored episode.

## Fixed session and scoring

The launcher writes a protocol **before play**. Practice uses validation scenarios 54080-54081. The five scored episodes use fresh scenarios 300100-300104. Same arena, iron gear, 20 initial health, no regeneration, five waves of 1-5 zombies, discrete action set and 4-tick action interval as the policy.

The two practice rounds are saved separately and are never part of the scored average. A ready screen appears before each reset, when no scored time is passing. After the five scored rounds, the launcher automatically evaluates the preselected survival10/4M seed-0 policy on those same five scenarios. This comparator does not train or choose a model.

Outputs are written to a new `results/human/<participant>_<timestamp>/` directory:

- `protocol.json` and `config.json`: predeclared seeds, policy hash and task.
- `practice.csv` / JSON: excluded practice results.
- `scored.csv` / JSON: human episodes and completion status.
- `matched-ppo.csv` / JSON: the fixed policy on the same scenarios.
- Supervisor logs and status receipts: runtime and cleanup outcomes.

If you stop partway through, do not delete the attempt or silently restart until you obtain a good score. Preserve and report it. A resumed/repeated attempt is a new attempt, not a replacement for earlier losses. Do not run more rounds based on which results look best.

Report waves, kills, wins and successful completion times for each participant, with the small sample size explicit. This is a **contextual** baseline: the diagram, discrete aim controls, learning the interface, human memory and real-time pacing differ from ordinary Minecraft and from the policy's experience. Do not use five episodes to claim general human superiority or infer inferential precision from many steps within one person.

The input mapping and ready/abort screens were tested with SDL's offscreen driver; no human results were fabricated and no interactive scored round has been run yet.
