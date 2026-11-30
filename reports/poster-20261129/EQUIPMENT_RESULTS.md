# Frozen-policy equipment transfer

Three preselected survival10/4M models; 20 fresh shared scenarios per model/profile (300000-300019). Mean +/- sample SD across three seed means. Wins are pooled episode counts. One equipment component changes at a time. No training or reselection.

| Profile | Waves (mean +/- SD) | Kills (mean +/- SD) | Wins | Paired wave change, seeds 0 / 1 / 2 |
| --- | ---: | ---: | ---: | --- |
| iron_reference | 4.07 +/- 0.20 | 11.47 +/- 0.63 | 10/60 | +0.00 / +0.00 / +0.00 |
| wooden_sword | 3.28 +/- 0.06 | 8.10 +/- 0.22 | 0/60 | -0.75 / -1.00 / -0.60 |
| diamond_sword | 4.43 +/- 0.33 | 13.32 +/- 0.96 | 27/60 | +0.65 / +0.20 / +0.25 |
| leather_armor | 3.28 +/- 0.14 | 8.20 +/- 0.74 | 0/60 | -0.65 / -1.05 / -0.65 |
| diamond_armor | 4.95 +/- 0.09 | 14.88 +/- 0.20 | 57/60 | +0.90 / +0.75 / +1.00 |

The iron reference uses the same new scenarios as the altered profiles; comparisons do not substitute the older reserved-test baseline. These results measure sensitivity to equipment strength, not a newly learned strategy. The policy receives no explicit equipment indicator. Armor changes the incoming-damage regime; sword changes alter combat effectiveness. This is exploratory transfer in the existing arena, not world or enemy-type generalization.

Successful-completion time is included in the JSON only among wins; profiles with unequal success sets should not be compared as if they solved identical episodes. Raw results and each profile's effective configuration are retained in `equipment/`.
