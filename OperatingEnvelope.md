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
   With `network.max_line_loading` α < 1, every line may only be loaded up to α · `pPmax` in both directions, as an
   approximation of n-1 security (e.g. α = 0.7). A line that already carries more in the base case keeps its base-case
   flow as limit in that direction, so the base case stays feasible (envelope 0 where such a line limits).
4. Release the balancing hub: its `vImpExp` is only bounded by `balancing.p_min`/`p_max`. All other hubs keep their
   profiles, i.e. they act as fixed injections.
5. Compute the envelopes with one of two methods (`envelope.method`):
   - `individual` (default): add `vOE` (additional injection) to the power balance of the node and maximise /
     minimise its sum over all timesteps. With the dispatch fixed, the timesteps are independent, so two LPs per node
     yield the upper and lower envelope of all timesteps. A persistent solver instance (Gurobi) is reused for all
     nodes. Envelopes of different nodes are not simultaneously available: each assumes the base case at all other
     nodes.
   - `joint`: one common target `x` (MW per timestep) is added to the power balance of **all** selected nodes at
     once. Where the network cannot take it, an artificial demand `r_n ≤ x` at the node cancels part of it (for the
     lower envelope: an artificial generation that cancels part of the withdrawal). The upper envelope maximises
     `Σ_n (x − r_n) − c · Σ_n r_n`: the realised injection of all nodes minus a penalty `c` (`envelope.curtailment_cost`,
     relative to the gain per MW realised) for the artificial demand. Only two LPs in total. The result is one
     operating point per timestep that holds for all nodes **simultaneously**; per node it is the realised part
     `x − r_n`.

### Bookings

A booking (`bookings`) is power that is firmly booked at a node, e.g. a power plant (injection `p_max`) or a storage
(injection `p_max` and withdrawal `p_min`), optionally only from `k_start` to `k_end`. Like the envelopes, the
balancing hub balances it; the dispatch of the base case stays as it is. Each booking is in use at the end of its range
that belongs to the bound being computed:

- upper envelopes (injection): every booking injects `p_max`,
- lower envelopes (withdrawal): every booking withdraws `p_min` (a booking without `p_min` is not there).

A booked injection therefore narrows the upper envelopes of other nodes but never widens their lower envelopes, and a
storage with both directions narrows both. The envelopes (`p_min`, `p_max`) are additional to the bookings, also at the
booked node itself. This simple rule is exact where the booking and the envelope share the path to the hub (radial
parts of the network). In meshes, a booking can relieve a line that limits another node in the other direction; the
rule does not account for that (the envelope is then slightly optimistic while the booking is not in use).

A booking with `unit` replaces the dispatch of that unit instead of adding to it, for the envelopes only. The unit is a
generator or storage unit of the enabled modules or an import/export hub connected only to the booked node (e.g. a
power plant given as a fixed import profile). The base case is solved with the unit as usual, and while the booking is
active the envelopes use the booked power in place of the unit's output in the base case (generation minus charging,
or the import of the hub). The change of the node's injection is `p_max − output` for the upper and `p_min − output`
for the lower envelopes, so a power plant (no `p_min`) is off in the lower envelopes and a storage unit charges with
`p_min`. Only storage units and hubs that export in some timestep may book withdrawal, and a unit may be in one booking
at a time. Outside the booking's time window the unit keeps its dispatch of the base case.

Before the envelopes, one LP per bound checks that the network can take the bookings: every timestep may use a share
between 0 and 1 of its bookings, and the share is maximised. If it is below 1 anywhere, the run stops with
`INFEASIBLE` and the timesteps and limiting elements (otherwise every envelope LP would be infeasible as a whole).

### Parallel computation

With `parallel.cores` = N > 1 and the `individual` method, N processes compute nodes at the same time: the main
process and N − 1 worker processes (`multiprocessing`, spawn). The workers start right away and build their own LEGO
model while the main process solves the base case; they then restore the base case from its variable values (written
to `base_values.pkl` in the output folder and deleted afterwards, no second solve) and take nodes from a common queue.
Gurobi is limited to one thread per process (base case: N threads) unless `solver.options` sets `Threads`; other
solvers keep their defaults. Results are identical to the serial computation; where several lines are at their limit
at the same time, `limit_*` may name another of them. Every process holds its own model, so memory grows with N, and
building the model costs time in every worker: it pays off for many nodes and long horizons. Log lines of the workers
appear in the output of the main process with the prefix `[worker n]`. The `joint` method has only two LPs and is not
split; with N > 1 Gurobi uses N threads.

### Joint envelope: properties

- The gain has to be on the realised injection `x − r_n` (or, equivalently, the penalty on `r_n` has to be higher
  than the gain on `x`). With a gain on `x` and a penalty below it, raising `x` and cancelling it everywhere with
  artificial demand would earn the difference without limit: the LP would be unbounded.
- `r_n ≤ x`: the artificial demand may only cancel the target; otherwise it could relieve the network beyond the
  target and shift capacity to other nodes.
- `c` decides between fairness and total injection: raising `x` by 1 MW earns 1 per node that can take it and
  costs `1 + c` per MW of artificial demand it requires. A high `c` stops `x` at the largest **uniform** injection
  (no node reduced); a low `c` raises `x` as long as enough nodes can still take it and reduces the others. Nodes
  that cannot take any power (e.g. without a line) keep `x` low unless `c` is small.
- How the reduction is spread over the nodes is not unique if several distributions relieve the network equally.
- The balancing hub absorbs `Σ_n (x − r_n)`; with hub limits, the hub can become the limiting element.

Limitations: DC power flow only (no SOCP), single scenario, deterministic model type.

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
| `envelope.method` | `individual` \| `joint` | `individual` | See *Method* |
| `envelope.curtailment_cost` | float > 0 | `0.5` | `joint` only: penalty per MW of artificial demand/generation, relative to the gain per MW realised |
| `network.max_line_loading` | 0 < float ≤ 1 | `1.0` | Share of `pPmax` up to which lines may be loaded at the envelope (n-1 approximation) |
| `parallel.cores` | int ≥ 1 | `1` | Processes computing nodes simultaneously (see *Parallel computation*) |
| `bookings` | list | `[]` | Booked power at nodes (see *Bookings*), entries as below |
| `bookings[].node` | node | – (required) | Node of the booking; not the node of the balancing hub |
| `bookings[].name` | string \| null | `null` (= unit, else node) | Name in the output |
| `bookings[].unit` | unit \| null | `null` | Generator, storage unit or import/export hub at the node whose dispatch the booking replaces in the envelopes; `null` = the booked power is additional |
| `bookings[].p_max` | float ≥ 0 | `0` | Booked injection in MW, in use for the upper envelopes |
| `bookings[].p_min` | float ≤ 0 | `0` | Booked withdrawal in MW (negative), in use for the lower envelopes; `p_min` or `p_max` must not be 0 |
| `bookings[].k_start`, `bookings[].k_end` | timestep \| null | `null` | Booked from / up to and including this timestep; `null` = from the start / up to the end |
| `solver.name` | string \| null | `pSolver` of the case study | e.g. `gurobi`, `highs` |
| `solver.options` | mapping | `{}` | Passed to the solver for the base case and the envelope LPs |
| `output.line_flows` | `all` \| `limiting` \| `none` | `limiting` | Which line flows at the envelope bounds are written |
| `output.base_sqlite` | bool | `false` | Also write the complete base case with `SQLiteWriter` (slow for long horizons) |

Unknown keys are errors. A block `run` is ignored, so every `run.yml` can be reused as settings file.

Layers (later wins): the defaults above → `<case_study>/OperatingEnvelope.yml` (optional per-case-study defaults,
`case_study` and `output_dir` are ignored there) → the file given with `--config`.

## Validation

Settings errors (`SETTINGS_ERROR`): unknown keys, wrong types, `schema_version`, `p_min > p_max`, incomplete time window,
unknown `envelope.method`, `curtailment_cost ≤ 0`, `max_line_loading` outside (0, 1], `parallel.cores` not an integer ≥ 1,
bookings without node, with `p_max < 0`, `p_min > 0`, both 0, or `k_start` after `k_end`, and bookings of the same
unit at overlapping timesteps.

Data errors (`DATA_ERROR`), all before the base case is built:

- the case study cannot be loaded, uses SOCP, has several scenarios, or import/export is disabled
- no generation module is enabled and in some timestep the hubs export more power in total than they import (the
  base case would be infeasible)
- the balancing hub does not exist or is not connected to exactly one node
- unknown nodes, or the node of the balancing hub is selected
- the profile of the balancing hub (`ImpExpMinimum` … `ImpExpMaximum`) leaves `[p_min, p_max]`
- unknown timesteps or `k_start` after `k_end`
- bookings at unknown nodes or at the node of the balancing hub, or with unknown timesteps (checked against the whole
  case study, so a booking may lie outside the window of a test run)
- bookings with a unit that is unknown (or its module is disabled, or a hub at several nodes), lies at another node,
  or books withdrawal without being a storage unit or a hub that exports

Bookings that the network cannot take are reported as `INFEASIBLE` after the base case (section *Bookings*).

## Output

`run_id` = name of the output folder; by default `<YYYY-MM-DD>_<HHMMSS>_<balancing.hub>`.

| File | Content |
|---|---|
| `run.yml` | Resolved settings plus block `run` (`run_id`, `created`, `finished`, `state`, `lego_commit`, `solver`, `test_run`, `nodes`) |
| `status.json` | Progress, see below; replaced atomically |
| `envelopes.sqlite` | Results, see below; committed after every node |
| `base.sqlite` | Only with `output.base_sqlite: true`: all sets, parameters, variables and the objective of the solved base case, written with `InOutModule.SQLiteWriter.model_to_sqlite` (one table per component) |

### `status.json`

```json
{"schema_version": 1, "run_id": "2026-10-21_153012_Hub_CH", "state": "running", "phase": "envelope", "done": 6, "total": 16,
 "current_node": "Node_4", "failed_nodes": [], "started": "2026-10-21T15:30:12+02:00", "updated": "2026-10-21T15:31:40+02:00", "error": null}
```

| Field | Values |
|---|---|
| `state` | `running` \| `finished` \| `failed` \| `cancelled` |
| `phase` | `validate` → `load` → `base` → `build` → `envelope` → `write` |
| `done`, `total` | Solved and planned envelope LPs (two per node; two in total for `joint`) |
| `current_node` | Node being computed; `null` for `joint` and for parallel computation |
| `workers` | Number of processes computing nodes (`parallel.cores`, at most one per node) |
| `failed_nodes` | Nodes with at least one LP that did not solve to optimality; the run continues (`joint`: all nodes) |
| `error` | `null` or `{code, message, details}` |

### `envelopes.sqlite`

Time series stored as `BLOB` are little-endian `float32` arrays ordered by `timestep.idx`.

| Table | Columns | Key |
|---|---|---|
| `meta` | `key`, `value` – `schema_version`, `run_id`, `lego_commit`, `balancing_hub`, `balancing_node`, `envelope_method`, `curtailment_cost` (`joint` only), `max_line_loading`, `bookings` (number) | `key` |
| `timestep` | `idx`, `rp`, `k` | `idx` |
| `time_index` | `p`, `rp`, `k` (hours of `Power_Hindex`) | `p` |
| `line` | `i`, `j`, `c`, `pmax` (capacity in operation), `p_limit` (= `max_line_loading` · `pmax`) | `(i, j, c)` |
| `base_node` | `node`, `rp`, `k`, `p_base`, `demand`, `pns`, `eps`, `imp_exp`, `generation`, `storage` | `(node, rp, k)` |
| `base_line_flow` | `i`, `j`, `c`, `flow` (BLOB) | `(i, j, c)` |
| `envelope` | `node`, `rp`, `k`, `p_base`, `p_min`, `p_max`, `status_min`, `status_max`, `limit_min`, `limit_max` | `(node, rp, k)` |
| `balancing_exchange` | `node`, `bound` (`min` \| `max`), `p_hub` (BLOB) | `(node, bound)` |
| `envelope_line_flow` | `node`, `bound`, `i`, `j`, `c`, `flow` (BLOB) | `(node, bound, i, j, c)` |
| `joint_target` | `bound`, `target` (BLOB; `joint` only: common target, withdrawal negative) | `bound` |
| `joint_reduction` | `node`, `bound`, `reduction` (BLOB; `joint` only: artificial demand/generation, ≥ 0) | `(node, bound)` |
| `booking` | `name`, `node`, `p_min`, `p_max`, `k_start`, `k_end`, `unit` (the bookings as set; empty without bookings) | – |
| `booking_node` | `node`, `bound`, `p` (BLOB; change of the node's injection by its bookings for this bound compared to the base case: the booked power, minus the output of replaced units; 0 outside their time window) | `(node, bound)` |

- `p_min` / `p_max`: additional power relative to the base case and the bookings (`p_min ≤ 0 ≤ p_max`); absolute range
  of the net injection: `p_base + p_min` to `p_base + p_max`, at a booked node plus `booking_node.p` of the bound.
  Hub exchange and line flows at the envelope include the bookings.
- `p_base`: net injection of the node in the base case (outgoing minus incoming line flows). In `base_node` it
  balances as `p_base = generation - storage - demand + pns - eps + imp_exp` (`generation`: all generators incl.
  storage discharge, `storage`: storage charging, `imp_exp`: all hubs at the node).
- `status_*`: `optimal` \| `unbounded` \| `infeasible` \| `error`; values are `NULL` unless optimal.
- `limit_*`: limiting element at the bound: `hub` if the balancing hub is at a limit, otherwise the most loaded line
  at its capacity as `i|j|c`, `NULL` if none.
- `envelope_line_flow`: all lines (`line_flows: all`) or only lines that are limiting in at least one timestep.
- `joint`: `envelope` holds the realised part per node (`p_max = target − reduction`, `p_min = target + reduction`);
  `balancing_exchange` and `envelope_line_flow` exist once for all nodes with `node = '*'`. Status and limits are
  those of the common LP.
- A line counts as limiting when it is loaded to its limit `p_limit` (or its base-case flow, if higher).

## Exit codes

| Exit code | Meaning | `error.code` |
|---|---|---|
| `0` | Finished (also with `failed_nodes`) | – |
| `1` | Internal error | `INTERNAL` |
| `2` | Settings or data error | `SETTINGS_ERROR`, `DATA_ERROR` |
| `3` | Base case not solved to optimality, or the network cannot take the bookings | `INFEASIBLE`, `UNBOUNDED`, `TIME_LIMIT` |
| `4` | Solver not available or license error | `SOLVER_NOT_AVAILABLE`, `LICENSE_ERROR` |
| `5` | Cancelled (Ctrl+C) | `CANCELLED` |

For `INFEASIBLE` of the base case, `error.details.constraints` lists the first violated constraints; for bookings,
`error.details` holds `bound`, the first `timesteps` (`rp/k`) and the limiting elements (`limits`). A caller that terminates the
process sets `state = cancelled` itself.

Any incompatible change of settings, `status.json` or `envelopes.sqlite` increments `schema_version`.
