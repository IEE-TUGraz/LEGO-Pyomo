# Operating envelopes (`OperatingEnvelope.py`)

`OperatingEnvelope.py` computes operating envelopes for a LEGO case study: for each selected node, the largest
additional injection (upper envelope) and withdrawal (lower envelope) that the network can accommodate in every
timestep. This document is the contract between the script and the Operating-Envelope-Dashboard (schema version 1).

Conventions: power in **MW** (any `pPowerScalingFactor` is removed before writing), **positive = injection into the
node** (as `vImpExp`).

## Method

1. Load the case study (optionally limited to a time window) and validate the settings against it.
2. Solve the base case with LEGO (deterministic).
3. Turn the solved model into the envelope LP: every variable is fixed to its base-case value except the network
   state (`vLineP`, `vTheta` apart from the slack angle, `vLineOverload`). Lines can therefore be loaded up to their hard
   limit `pPmax`, even with soft line load limits. Candidate lines keep their base-case investment.
4. Release the balancing hub: its `vImpExp` is only bounded by `balancing.p_min`/`p_max`. All other hubs keep their
   profiles, i.e. they act as fixed injections.
5. Add `vOE` (additional injection) to the power balance of the node and maximise / minimise its sum over all
   timesteps. With the dispatch fixed, the timesteps are independent, so two LPs per node yield the upper and lower
   envelope of all timesteps. A persistent solver instance (Gurobi) is reused for all nodes.

Limitations: DC power flow only (no SOCP), single scenario, deterministic model type. Envelopes of different nodes
are not simultaneously available: each assumes the base case at all other nodes.

## Usage

```bash
python OperatingEnvelope.py --config <settings.yml> [--output <folder>] [--validate]
```

| Option | Meaning |
|---|---|
| `--config` | Settings file (section *Settings*), required |
| `--output` | Output folder, overrides `output_dir`. Errors in the settings file are then reported in its `status.json` as well |
| `--validate` | Only check the settings against the case study; computes and writes nothing |

## Settings

Example: [`OperatingEnvelope.example.yml`](OperatingEnvelope.example.yml)

| Key | Type | Default | Meaning |
|---|---|---|---|
| `schema_version` | int | – (required) | Must be `1` |
| `case_study` | path | – (required) | Case study folder, relative to the settings file or absolute |
| `output_dir` | path \| null | `<case_study>/results/<run_id>` | Output folder (section *Output*) |
| `nodes.mode` | `single` \| `list` \| `all` \| `zoi` | `single` | `all` = all nodes, `zoi` = nodes with `zoi = 1` in `Power_BusInfo` |
| `nodes.list` | list of nodes | `[]` | Exactly one node for `single`, at least one for `list` |
| `balancing.hub` | hub | – (required) | The only hub that absorbs the additional power |
| `balancing.p_min`, `balancing.p_max` | float \| null | `null` | Limits of the hub exchange in MW, `null` = unlimited |
| `time.k_start`, `time.k_end` | timestep \| null | `null` | Test runs only: both set = time window (`CaseStudy.filter_timesteps`) |
| `solver.name` | string \| null | `pSolver` of the case study | e.g. `gurobi`, `highs` |
| `solver.options` | mapping | `{}` | Passed to the solver for the base case and the envelope LPs |
| `output.line_flows` | `all` \| `limiting` \| `none` | `limiting` | Which line flows at the envelope bounds are written |
| `output.base_sqlite` | bool | `false` | Also write the complete base case with `SQLiteWriter` (slow for long horizons) |

Unknown keys are errors. A block `run` is ignored, so every `run.yml` can be reused as settings file.

Layers (later wins): the defaults above → `<case_study>/OperatingEnvelope.yml` (optional per-case-study defaults,
`case_study` and `output_dir` are ignored there) → the file given with `--config`.

## Validation

Settings errors (`SETTINGS_ERROR`): unknown keys, wrong types, `schema_version`, `p_min > p_max`, incomplete time window.

Data errors (`DATA_ERROR`), all before the base case is built:

- the case study cannot be loaded, uses SOCP, has several scenarios, or import/export is disabled
- no generation module is enabled and in some timestep the hubs export more power in total than they import (the
  base case would be infeasible)
- the balancing hub does not exist or is not connected to exactly one node
- unknown nodes, or the node of the balancing hub is selected
- the profile of the balancing hub (`ImpExpMinimum` … `ImpExpMaximum`) leaves `[p_min, p_max]`
- unknown timesteps or `k_start` after `k_end`

## Output

`run_id` = name of the output folder; by default `<YYYY-MM-DD>_<HHMMSS>_<balancing.hub>`.

| File | Content |
|---|---|
| `run.yml` | Resolved settings plus block `run` (`run_id`, `created`, `finished`, `state`, `lego_commit`, `solver`, `test_run`, `nodes`) |
| `status.json` | Progress, see below; replaced atomically |
| `envelopes.sqlite` | Results, see below; committed after every node |
| `base.sqlite` | Only with `output.base_sqlite: true` |

### `status.json`

```json
{"schema_version": 1, "run_id": "2026-10-21_153012_Hub_CH", "state": "running", "phase": "envelope", "done": 6, "total": 16,
 "current_node": "Node_4", "failed_nodes": [], "started": "2026-10-21T15:30:12+02:00", "updated": "2026-10-21T15:31:40+02:00", "error": null}
```

| Field | Values |
|---|---|
| `state` | `running` \| `finished` \| `failed` \| `cancelled` |
| `phase` | `validate` → `load` → `base` → `build` → `envelope` → `write` |
| `done`, `total` | Solved and planned envelope LPs (two per node) |
| `failed_nodes` | Nodes with at least one LP that did not solve to optimality; the run continues |
| `error` | `null` or `{code, message, details}` |

### `envelopes.sqlite`

Time series stored as `BLOB` are little-endian `float32` arrays ordered by `timestep.idx`.

| Table | Columns | Key |
|---|---|---|
| `meta` | `key`, `value` – `schema_version`, `run_id`, `lego_commit`, `balancing_hub`, `balancing_node` | `key` |
| `timestep` | `idx`, `rp`, `k` | `idx` |
| `time_index` | `p`, `rp`, `k` (hours of `Power_Hindex`) | `p` |
| `line` | `i`, `j`, `c`, `pmax` (capacity in operation) | `(i, j, c)` |
| `base_node` | `node`, `rp`, `k`, `p_base`, `demand`, `pns`, `eps`, `imp_exp`, `generation`, `storage` | `(node, rp, k)` |
| `base_line_flow` | `i`, `j`, `c`, `flow` (BLOB) | `(i, j, c)` |
| `envelope` | `node`, `rp`, `k`, `p_base`, `p_min`, `p_max`, `status_min`, `status_max`, `limit_min`, `limit_max` | `(node, rp, k)` |
| `balancing_exchange` | `node`, `bound` (`min` \| `max`), `p_hub` (BLOB) | `(node, bound)` |
| `envelope_line_flow` | `node`, `bound`, `i`, `j`, `c`, `flow` (BLOB) | `(node, bound, i, j, c)` |

- `p_min` / `p_max`: additional power relative to the base case (`p_min ≤ 0 ≤ p_max`); absolute range of the net
  injection: `p_base + p_min` to `p_base + p_max`.
- `p_base`: net injection of the node in the base case (outgoing minus incoming line flows). In `base_node` it
  balances as `p_base = generation - storage - demand + pns - eps + imp_exp` (`generation`: all generators incl.
  storage discharge, `storage`: storage charging, `imp_exp`: all hubs at the node).
- `status_*`: `optimal` \| `unbounded` \| `infeasible` \| `error`; values are `NULL` unless optimal.
- `limit_*`: limiting element at the bound: `hub` if the balancing hub is at a limit, otherwise the most loaded line
  at its capacity as `i|j|c`, `NULL` if none.
- `envelope_line_flow`: all lines (`line_flows: all`) or only lines that are limiting in at least one timestep.

## Exit codes

| Exit code | Meaning | `error.code` |
|---|---|---|
| `0` | Finished (also with `failed_nodes`) | – |
| `1` | Internal error | `INTERNAL` |
| `2` | Settings or data error | `SETTINGS_ERROR`, `DATA_ERROR` |
| `3` | Base case not solved to optimality | `INFEASIBLE`, `UNBOUNDED`, `TIME_LIMIT` |
| `4` | Solver not available or license error | `SOLVER_NOT_AVAILABLE`, `LICENSE_ERROR` |
| `5` | Cancelled (Ctrl+C) | `CANCELLED` |

For `INFEASIBLE`, `error.details.constraints` lists the first violated constraints. A caller that terminates the
process sets `state = cancelled` itself.

Any incompatible change of settings, `status.json` or `envelopes.sqlite` increments `schema_version`.
