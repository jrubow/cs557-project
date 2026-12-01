# Additional five-scenario agent check

This is an **agent-only follow-up on the five-wave task**, completed on November 30, 2026. The frozen `survival10_4M_seed0` policy ran once on each predeclared scenario, 300100-300104. No training, model selection or replacement attempts were performed.

| Result | Agent: all 5 attempts |
| --- | ---: |
| Average waves completed | 4.2 of 5 |
| Average kills | 12.2 |
| Five-wave wins | 2/5 |
| Average completion time among the 2 wins | 64.45 game seconds |

The two wins took 67.75 and 61.15 game seconds. All five episodes contribute to the wave and kill averages. This small follow-up is separate from the 150-episode reserved test and its 16% win rate; it does not change that result or choose a new policy.

## Why this moved

These scenarios were originally prepared for a human benchmark using a diagram of structured observations and the agent's discrete controls. The user instead chose normal first-person Minecraft in endless batch mode. The completed [human-vs-agent comparison](../human-comparison/README.md) now uses that recorded attempt. There are no scored human results for these five scenarios, and this check is not its agent comparator.

The [superseded protocol](LEGACY_HUMAN_PROTOCOL.md) and [abandoned diagram practice](abandoned-diagram-session/) are retained as historical evidence. One practice round was completed before the change; zero scored human rounds were played. The change was made before the native endless attempt, not in response to its result.

## Evidence

- [All five episodes](agent-episodes.csv), [metadata and full configuration](agent-evaluation.json), [original protocol and policy hashes](agent-protocol.json), and [summary](agent-summary.json).
- [Supervisor receipt](agent-supervisor.json), [independent cleanup check](agent-postflight.json), and [runtime log](agent-runtime.txt).

These seven agent evidence files moved byte-for-byte from `human-comparison/`. They originally came from the local run `results/human/agent_20261130_185534_UTC/`, under the names `matched-ppo.csv`, `matched-ppo.json`, `protocol.json`, `summary.json`, `matched-ppo.status.json`, `postflight.json` and `matched-ppo.log`. Historical paths and descriptions inside those immutable records are unchanged. The packet [manifest](../MANIFEST.json) records the current paths and hashes.

The agent used condition C, deterministic actions, iron gear, no healing and a 600-game-second episode limit, without a wall-clock cutoff. Minecraft/Gradle logged a nonzero `runClient` exit during shutdown after all five results were saved. The evaluator and supervisor exited successfully; complete metadata and the unchanged checkpoint hash were verified. An independent check found no remaining project runtime or open port 8000. The results were retained without reruns.
