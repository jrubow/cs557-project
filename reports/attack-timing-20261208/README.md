# Did the agent learn to wait between attacks?

The saved traces show a strong pattern: most damage came from attacks spaced far
enough apart for the sword's cooldown. Early swings rarely produced damage. This
analysis reuses the original 42-kill recording and all 170 archived behavior
episodes. It does not run Minecraft or train a new policy.

## The selected endless policy

The 20-episode sample uses the same checkpoint as the original 42-kill video.
The table counts an attack as successful when player-attributed damage follows
its input pulse within three game ticks. Each input counts at most once.

| Sample and attack spacing | Eligible requests | Requests followed by damage | Success rate | Mean successful attacks per episode |
| --- | ---: | ---: | ---: | ---: |
| 20 episodes, at least 12 ticks | 3,328 | 1,376 | 41.3% | 68.8 |
| 20 episodes, under 12 ticks | 347 | 8 | 2.3% | 0.4 |
| 42-kill video, at least 12 ticks | 302 | 128 | 42.4% | 128 |
| 42-kill video, under 12 ticks | 50 | 2 | 4.0% | 2 |

In the 20-episode sample, the agent averaged 166.4 eligible spaced requests and
17.35 early requests per episode. About 90.6% of eligible requests were spaced
for cooldown. The average successful-attack count depends on both survival time
and how often each kind of attack was attempted, so the success rates provide a
useful second comparison.

The 42-kill recording had 353 total requests. Excluding its first request, all
302 spaced attacks were exactly 12 ticks apart. Its 50 early attacks followed
gaps of four ticks (27 requests) or eight ticks (23 requests).

![Attack timing in the showcase and saved behavior samples](attack-timing.png)

## Critical strikes

The project author's manual review found critical strikes very consistent in
the recorded 42-kill sequence. The saved trace independently contains **93
critical-sound cues**, or 26.3 cues per 100 attack requests. All 93 cues follow
cooldown-spaced requests in this analysis. This supports recurring critical
strikes during successful combat; it does not mean every attempted attack crits.

The primary three-tick feedback window pairs both damage and a critical cue with
89 requests. Four more critical cues have damage arriving one tick later.
Allowing four ticks pairs all 93 with damage. In that wider window, critical cues
accompany 93 of the 134 damage-producing requests (69.4%). Sound cues remain a
proxy for critical-hit events and may merge simultaneous events.

## Where the behavior appeared

Historical C seed-0 replays use ten scenarios per checkpoint. At roughly 10k
actions, none of the measured intervals reached 12 ticks. At 102k, 72.7% of
eligible intervals did; at 1M, 84.3%; at survival/4M, 93.2%. Corresponding rates of
damage after spaced versus early requests were 22.0% versus 3.9% at 102k, 31.8%
versus 0.7% at 1M, and 41.6% versus 1.4% at 4M. Timing improved early, while the
coordination needed to land attacks continued improving later. These are samples
from one training lineage, with survival settings changing after 2M actions.

## How the measurement works

1. Recover actual input pulses. Behavior traces record them directly. The video
   CSV repeats the chosen control across four frames, so only the first frame of
   each four-tick action can supply a pulse. The environment sends a release on
   subsequent ticks. Counting every frame with `attack=1` would overcount clicks.
2. Measure the tick gap since the previous request within the same episode. The
   first request has no known preceding interval and is excluded from this
   comparison. Requests without a complete final follow-up window are also
   excluded (five spaced requests in the 20-episode sample).
3. Classify gaps of at least 12 ticks as cooldown-consistent. A sword's attack
   speed is 1.6, giving a 12.5-tick nominal cooldown. The documented damage formula
   includes a half-tick offset, so a 12-tick interval reaches full damage charge.
   The visible charge indicator uses a slightly different timing calculation.
   [Minecraft Wiki: melee attack mechanics](https://minecraft.wiki/w/Melee_attack).
4. Associate positive player-attributed damage with the most recent pulse when
   its delay is zero through three ticks. Sum damage, but count a successful
   request once even if it produces several increments or a sweep. This window
   covers observed feedback delays while staying below the minimum four-tick
   spacing of requests. It is a feedback-based estimate of successful attacks.

The traces contain requested inputs, damage increments, and sound cues. They do
not contain the server's attack cooldown meter or a unique hit-to-input ID.
Aim, range, enemy invulnerability, and rejected inputs can all explain requests
without damage. The two timing groups also occur in different combat situations.
The results support cooldown-consistent behavior; they do not isolate the causal
benefit of waiting by holding everything else constant.

## Feedback-window sensitivity

| Window after a request | Video: spaced / early success | 20 episodes: spaced / early success |
| --- | ---: | ---: |
| 0–2 ticks | 0.0% / 0.0% | 27.0% / 0.9% |
| 0–3 ticks (primary) | 42.4% / 4.0% | 41.3% / 2.3% |
| 0–4 ticks | 43.7% / 4.0% | 41.4% / 2.6% |

The video's damage feedback arrives three or four ticks after requests, so the
two-tick window misses it entirely. The primary window leaves four video damage
increments and three behavior-sample increments unassigned. The four-tick window
captures all damage, but can encounter a new request at the same tick; it is
therefore a sensitivity check. Its comparison still favors spaced attacks.

## Reproduce and inspect

From the repository root, with the project's native-training dependencies and
Matplotlib installed:

```text
python scripts/analyze_attack_timing.py
python -m unittest tests.test_attack_timing_analysis -v
```

`summary.json` stores all 16 dataset summaries, sensitivity results, input hashes,
and the qualitative review attribution. `episodes.json` keeps individual episode
counts. `attacks.csv.gz` records each request's spacing, associated damage, cues,
and follow-up completeness. The graph is also available as `attack-timing.pdf`.

These are the earlier study's policies. The new December 8 PPO continuation's
separate 42-kill evaluation was not recorded and is not this video's source.
