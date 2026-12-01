# Human comparison: agent results

The agent side was completed on November 30, 2026. **Human results are still pending.** The frozen `survival10_4M_seed0` policy was evaluated once on the five scenarios already declared in [the human protocol](../HUMAN_SESSION.md): 300100-300104. No training, model selection, or retries were performed.

| Result | Human | Agent (5 attempts) |
| --- | --- | --- |
| Average waves completed | Pending | 4.2 of 5 |
| Average kills | Pending | 12.2 |
| Five-wave wins | Pending | 2/5 |

The two wins took 67.75 and 61.15 game seconds, averaging 64.45. All five attempts are included in the wave and kill averages. These five scenarios are a small contextual comparison; they do not replace the separate 150-episode reserved test and its 16% win rate. No human performance claim can be made yet.

The planned human session uses two practice rounds (54080-54081), then these same five scored scenarios with the diagram interface and discrete controls. The agent uses the original five-wave task with iron gear, no healing, condition C, deterministic actions, and the unchanged 600-game-second episode limit. The evaluation had no wall-clock cutoff.

## Evidence

- [All five episodes](agent-episodes.csv): source for the poster table; averages are recalculated when building the PDF.
- [Evaluation metadata and full configuration](agent-evaluation.json).
- [Protocol and original policy hashes](agent-protocol.json).
- [Summary](agent-summary.json).
- [Supervisor receipt](agent-supervisor.json), [independent cleanup check](agent-postflight.json), and [runtime log](agent-runtime.txt).

These seven files are byte-for-byte copies of the local run `results/human/agent_20261130_185534_UTC/`, renamed for this packet. Original names were `matched-ppo.csv`, `matched-ppo.json`, `protocol.json`, `summary.json`, `matched-ppo.status.json`, `postflight.json`, and `matched-ppo.log`, respectively. The parent packet's [manifest](../MANIFEST.json) records their hashes.

Minecraft/Gradle logged a nonzero `runClient` exit during shutdown after all five results were saved. The evaluator and supervisor both exited successfully, the complete metadata and unchanged checkpoint hash were verified, and an independent check found no remaining project runtime or open port 8000. The recorded results were retained; no replacement attempts were run.
