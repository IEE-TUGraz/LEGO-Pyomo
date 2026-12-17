# CLAUDE.md

Guidance for Claude Code when working on the MK scripts. Usage, concepts and CLI reference: [`README.md`](README.md);
replicating the paper: [`paper/README.md`](paper/README.md).

## Common

- **`sys.path`**: besides the repo root, `InOutModule/` is *appended* - the submodule imports its siblings by bare name
  (`import ExcelReader`, deliberate upstream). Everything importing `Markov` relies on it; don't edit the submodule for it.
- Result-file names come from the data path: always pass a *relative* path (`data/RTS-GMLC`) and run from the repo root;
  `Markov.py` writes into the cwd.

## `Markov.py`

- **Shared helpers**: every solve goes through `_solve_and_write` (writes only if `lego.has_solution` - an empty sqlite
  would break the `--no-overwrite` checks); every fixed-decision run through `_solve_fixed_decisions` (copy ->
  `_apply_solver_options` -> `_fix_gen_invest` -> optional `_soft_fix_commit` -> solve -> `gc.collect()`).
  `_normalize_edge` gives the stored `edge_handling` (`"NoEnf"`, `"Markov-Strict"`); filter results by that form.
- **A new solver option** needs `_apply_case_modifications` (CLI -> `cs.dGlobal_Parameters`), `LEGO.solve_model()` and
  `_apply_solver_options` (re-stamped on copied models). **A new data modification / run parameter** goes into
  `_apply_case_modifications` and `_build_run_params` (both fed by one `modifications` dict, also in
  `execute_original_truth`), and ask whether it belongs into `EvaluateMarkov.SUB_CASE_KEYS`.
- `_apply_case_modifications` always sets `pLDESFormulation = "MovingWindow"` (the `CaseStudy` default is `RP-env`), so
  results stay comparable with the paper; neither the file identifier nor `run_parameters` record it.
- Resource options (`--node-file-start/-dir`, `--threads`) are deliberately not in the file identifier, not in
  `_SIBLING_COMPARE_KEYS` and not in the evaluation grouping. `_node_file_dir_with_pid` always appends the pid.
- **Preprocessing order** (each step writes a subfolder that the next builds on): `--filter-zone` -> `--limitK` ->
  `--shift` -> `--stretch-demand` -> `--merge-generators` -> `{N} clusters/`. Options without a folder are applied in
  memory. `_cap_min_up_down_times` (MinUp/MinDown >= 1, original model capped to the RP length) runs at solve time and
  before `_select_relaxed_generators`; `_drop_zero_capacity_vres` removes VRES with `MaxProd <= 0` (their unused
  `vGenInvest` would make `pyo.value(objective)` fail).
- `--shift-tm` / `--perturb-tm` modify the base case study before the edge-handling copies (all models incl. Truth see
  the same chronology) and are seeded, so separate tasks build identical models.
- Pyomo stale flags are global: loading a solution marks all other models' variables stale, and the UC soft-fix maps
  stale values to 0 - `_soft_fix_commit` re-marks the source `vCommit` values non-stale first.
- Fixed decisions come from the in-memory model if solved in this process, else from the exact result file, else from
  the `--no-overwrite` sibling (`_edge_main_decisions`). Operational runs need an *optimal* Truth investment.
- `--original-reference`: Truth's full-year model is deleted before the original model is built (both must not be in
  memory together). `-original-*` files are told apart by `run_parameters.reference = 'original'`.
- **`--task` mode** (`execute_task`, used by `cluster.py`): one solve per process, inputs from earlier result files,
  non-zero exit unless the output is optimal (re-raised regardless of `--debug`), full-year models solved in place
  (no deepcopy). `--no-overwrite` checks only the exact output file. Only `main/Markov` writes the TM plot.
- **Per-run analysis** (`analyze_and_write` after every write, never raises): TM columns describe `tm_cs` (the RP case
  study, also for regret files); the fractional tolerance (1e-4) must stay above Gurobi's `IntFeasTol`.
- OOM / WorkLimit recovery lives in `LEGO.solve_model()` (see `LEGO/CLAUDE.md`).

## `EvaluateMarkov.py`

- `_load_file` and `_chronology_worker` must stay module-level (process pools); matplotlib is imported inside the plot
  functions. Every sqlite open goes through `_connect_ro` (read-only URI built from `os.path.abspath`, not `resolve`).
- `classify_file`: suffix order matters (`-operational-regret`, `-original-*-regret`, `-invest-regret` before `-regret`).
- Regret is computed once (`attach_regret`) before filtering; pairing key = `(tm_key, subcase_key)`. `SUB_CASE_KEYS`
  defines a sub-case; `shift_tm` is stored as str, `perturb_tm` as float (`_tm_value` normalizes).
- The chronological comparisons (`attach_chronology`) are a separate pass because they read the large variable tables;
  `storage_boundary_check` mirrors the `eStorageIntra` balance of `storage.py`.
- Storage levels are read via `storage_level_table(conn)`: `vStorageIntra`, or `vStIntraRes` in result files from before
  the rename (a run and its reference may use different names).

## `paper/evaluate_paper.py`

- Finds the repo root via `Path(__file__).parents[3]`. `extract` caches per result file in `_cache/` (`.entry.pkl`,
  `.chron.pkl`, keyed by size + mtime; `.pkl` / `.stlevel.pkl` / `.logicr.pkl` for the optimal main runs of NoEnf /
  Cyclic / Markov, incl. the randomized TM). `figures` reads only `markov_runs.csv` + `_cache/`.
- The figure functions reproduce the published PDFs pixel for pixel; keep their selections (e.g. MIP-gap filter only
  where they apply it), sizes and `save(..., tight=...)` as they are. The randomized TM and the unit-commitment plot are
  drawn with matplotlib's default style, all others with `style()`.
- The TM figures use `InOutModule.Utilities.plot_transition_matrix` (heading "Transition Matrix (count / ...)"); the
  unit-commitment PDF comes from `EvaluateMarkov.plot_unit_commitment`.

## `cluster.py` / `pool.py`

- Standard library only (run on Slurm login nodes without the conda env). `pool.py` is independent of `cluster.py`:
  it gets ready-made task specs and an `estimate_levels(key)` function.
- `build_plan` is the single source of the task graph and commands; commands are split on spaces (no whitespace or
  quotes in arguments). Its output still carries the per-task fields `group`, `index`, `jobname`: they are part of
  `plan_hash`, so removing them makes every running worker reload its plan.
- **Pool store** (`runs/<name>/pool/`): a task's state follows its highest attempt; `claims/<task>.<n>` (created with
  `O_EXCL`, the only mutual exclusion), `results/<task>.<n>.json` (immutable), `resets/`. Never delete or rewrite claims
  or results - the attempt numbering prevents double runs. No SQLite on the shared filesystem.
- **Estimates** (`pool.Estimator`): completed runs give memory without safety factor (capped at their machine's RAM),
  stopped / failed / out-of-memory attempts are lower bounds (x `mem_safety`); runtimes x `time_safety`. Levels from
  specific to coarse (`estimate_levels`); a level with only lower bounds never lowers an estimate below the prior.
  Runs that printed `MK-NOOP` (output existed) are no measurements - keep the marker in sync with `Markov.py`.
- **Admission** (`Worker.admit`): reservations = `max(estimate, 1.1 x RSS)`; tasks of other workers on the same machine
  (also of other pools) count as occupied; a task never starts with more `cpus` than the worker's cores, nor an
  unattempted / out-of-memory task with an estimate above the machine's RAM. Opportunistic tasks fill unused memory
  and are the first to be stopped. Started tasks are never stopped to make room (only the guards / walltime stop them).
- Workers reload the config (plan) and hand over on code changes via a fresh interpreter (`plan-json`); in a Slurm job
  the successor runs inside the same job, which waits for it.
- MUSICA `setup` must not load the Gurobi module: it puts a Python 3.13 `gurobipy` on `PYTHONPATH` that shadows the
  env's; only `GRB_LICENSE_FILE` is exported.
- Windows: tasks run in a kill-on-close job object; `--detach` breaks away from the terminal's job object; the
  heartbeat staleness compares clocks of different machines (keep them synced).
- **Tests** (`tests/`, ~3 min) use fake tasks; `test_cluster_cli.py` validates the real `experiments/*.toml`. Several
  worker tests are timing-based (a suspended laptop makes them fail). Extend them when changing scheduling behaviour.

## `experiments/workunitChecks/check_workunits.py`

Copies each case's inputs into a private temp folder (no links: network drives, admin rights, concurrent runs from one
clone) and passes the data path relative to it. The input hash covers the loaded `CaseStudy` dataframes, not the xlsx
bytes. Regenerate `workunit_reference.json` (`--write-reference`) after any change to the model.
