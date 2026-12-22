# Dyler_Small

Reduced version of `Dyler_Testcase/1.a_MS_misch_Ausbau_1.5`: 15 nodes, 14 lines, 24 quarter-hour steps
(original: 185 nodes, 35040 steps). Reaches both voltage bounds (0.965 / 1.035 p.u.) with the BFM SOCP model.

| Steps here | Original steps | Period | Covers |
|---|---|---|---|
| k00001-k00012 | k19266-k19277 | 20 July 16:15-19:00 | lower bound, load shedding in k00005-k00009 |
| k00013-k00024 | k32680-k32691 | 7 December 09:45-12:30 | upper bound in k00015-k00019 |

Load and generation of removed nodes are moved to the kept nodes, split by line resistance (`node_mapping.csv`).
Lines in series are summed (R, X); pPmax is the smallest value along the path.
PV_xxx / RoR_xxx are the combined units at node knxxx.

## Reference result (Gurobi 13, deterministic)
- Objective: 0.00313102
- Sum of vPNS over all steps: 0.0226188 p.u. (25 MVA base)
- Minimum / maximum voltage: 0.965 / 1.035 p.u.

The SOCP relaxation is not exact in k00015-k00019: PV cannot be curtailed, so surplus power appears as artificial
line losses. Compare objective, load shedding and voltage range, not line currents or losses.
