# Markov-Transition (MK) experiments

Edge handling between representative periods (RPs) in energy system optimization: when time series are clustered into
RPs, the transitions between them need special handling for unit commitment, ramping and intra-day storage.

| Path | Purpose |
|---|---|
| `Markov.py` | Runs a case study with all edge handlings (and the reference models); writes one `MK-*.sqlite` per solve |
| `cluster.py`, `pool.py` | Expand an experiment grid (`experiments/*.toml`) into tasks and run them in a task pool (Slurm or workstations) |
| `experiments/RTS-GMLC.toml`, `experiments/NREL-118.toml` | The experiments of the paper |
| `EvaluateMarkov.py` | Generic evaluation of a folder of result files (tables, boxplots, summary CSVs) |
| `paper/evaluate_paper.py` | All figures and Table 3 of the paper and its response to reviewers - see [`paper/README.md`](paper/README.md) |
| `experiments/workunitChecks/` | Check whether the work units of a machine are comparable with the reference machines |
| `tests/` | Tests of `cluster.py` / `pool.py` |

## Key concepts

**Edge handlings**: `NoEnf` (no constraints between RPs), `Cyclic` (last time step of an RP connects to its first),
`Markov` (the predecessor values are the expected values over the Transition Matrix, TM), `Markov-Strict` (opt-in via
`--enable-strict-markov`: push constraints active).

**Truth (Reference-Case)**: the full-chronological model built from copies of the RPs (no clustering error, every
actual transition). `TruthOriginal` is the full-chronological model of the original, unclustered time series.

**Run kinds** (file suffix; the decisions of a run are fixed in a full-chronological re-solve):

| Run kind | Flag | Fixed | Isolates |
|---|---|---|---|
| main | - | - | investment + operation of the RP model |
| `-operational` | `--operational` | `vGenInvest` = Truth's (rounded) | operation under the correct fleet |
| `-regret` | `--calculate-regret` | `vGenInvest` and `vCommit` (soft) of the main run | total regret of the plan |
| `-invest-regret` | `--invest-regret` | `vGenInvest` of the main run | investment regret |
| `-operational-regret` | `--operational-regret` | `vGenInvest` = Truth's, `vCommit` (soft) of the operational run | operational regret |
| `-original-invest-regret`, `-original-regret` | `--original-reference` | as above, in the original model | error incl. clustering |

`vCommit` is soft-fixed (deviations cost a slack with an EPS penalty), `vGenInvest` hard-fixed.

## `Markov.py`

```bash
python research/MK/Markov.py data/example                                  # all edge handlings + Truth
python research/MK/Markov.py data/RTS-GMLC --clusters 3,5,7 --invest-regret --operational --mip-gap 0.005
python research/MK/Markov.py data/NREL-118 --limitK k0001-k2928 --shift-tm 1 --no-overwrite
```

| Parameter | Default | Description |
|---|---|---|
| `caseStudyFolder` | - | Data folder (comma-separated list for several) |
| `--debug` | off | Re-raise exceptions instead of continuing with the next case study |
| `--skip-truth` | off | Skip the full-chronological Truth model |
| `--calculate-regret` / `--invest-regret` / `--operational` / `--operational-regret` | off | Additional run kinds (table above); `--operational-regret` requires `--operational` |
| `--original-reference` | off | Also evaluate the decisions in the original (unclustered) model; requires `--invest-regret` and/or `--calculate-regret` |
| `--original-reference-only` | off | Only solve `TruthOriginal` of the (preprocessed) folder and exit |
| `--clusters` | 1 | Number of k-medoids clusters (1 = none); comma-separated list runs several |
| `--cluster-stepsize` / `--cluster-steps` | 1 / 0 | Sweep cluster counts |
| `--filter-zone` | - | Only the buses of one zone (exact match of `z` in Power_BusInfo) |
| `--limitK` | - | Restrict time steps, e.g. `k0001-k2928` |
| `--shift` | 0 | Shift the time series by N hours |
| `--stretch-demand` | 1.0 | Scale the demand's deviation from its mean (demand variability) |
| `--scale-vres` / `--scale-invest-cost` | 1.0 | Multiply `MaxProd` of all VRES / `InvestCostEUR` of all generators |
| `--thermal-invest-only` | off | Only thermal generators are investable |
| `--merge-generators` | off | Merge generators of the same technology at the same bus before clustering |
| `--relax-percentage` | 0 | Share of thermal generators with continuous UC variables (ordered by MinUp + MinDown) |
| `--enable-strict-markov` | off | Also run Markov-Strict |
| `--no-investment` | off | Fix all `vGenInvest` to 1 |
| `--shift-tm N` | - | Shift every TM row right by N, normalize, resample the chronology (seeded) |
| `--perturb-tm R` | - | Every TM row = (1-R) original + R random (seeded) |
| `--network` | data | Override the line representation: `DC-OPF`, `TP` or `SN` |
| `--commit-consumption` / `--startup-consumption` | 1.0 | Multipliers in `Power_ThermalGen` |
| `--mip-gap` / `--work-limit` | solver default | Gurobi MIPGap / WorkLimit |
| `--rmip` | off | Relax all integer variables |
| `--no-crossover` + `--force-barrier` | off | Barrier without crossover (only together) |
| `--node-file-start` / `--node-file-dir` / `--threads` | - | Gurobi NodefileStart (GB), node-file folder (a `<pid>` subfolder is appended), threads |
| `--no-overwrite` | off | Skip solves whose result exists and is optimal (main/operational: also a sibling differing only in `work_limit`) |
| `--reuse-inputfiles` / `--prepare-only` | off | Reuse prepared input folders / only prepare them and exit |
| `--no-sqlite` | off | Do not write result files |
| `--task` / `--edge` / `--output-dir` | - | Exactly one solve of one grid point (used by `cluster.py`); exits non-zero unless the output is optimal |

**Output**: `MK-{identifier}-{edge}[-{run kind}].sqlite` in the current directory (`--output-dir` for `--task`).
Non-default options are part of the identifier (e.g. `limitKk0001-k2928`, `stretchDemand0.5`, `7clusters`,
`mipGap0.005`, `networkTP`, `shiftTM2`, `perturbTM1.0`). Every file also holds per-run analysis tables:
`mk_metrics` (model size, memory, runtime, work units, cost split, curtailment, load shedding),
`mk_nonbinarity` / `mk_nonbinary_values` (fractional UC values at the RP transitions), and `mk_feasibility` /
`mk_feasibility_violations` (would the UC schedule, laid out along the chronology, be feasible in the full model; as
solved and with the commitment rounded at 0.5). A transition is one chronological RP boundary times one active
thermal unit; the tolerance is `1e-4`.

## `cluster.py` - experiment grids in a task pool

A config in `experiments/` defines the grid (datasets x demand levels x RPs x TM variants x edge handlings x run kinds),
the model options and the resources. `cluster.py` turns it into one task per solve with dependencies (prepare input
folders -> Truth / RP models -> operational and regret runs -> `evaluate`), and workers run the tasks.

```
prepare (dataset, demand)               input folders (--prepare-only)
 ├─ truth-original (dataset, demand)    TruthOriginal
 └─ per grid point (dataset, demand, clusters, TM):
     ├─ main/Truth
     │   ├─ operational/<edge>          └─ operational-regret/<edge>
     │   └─ original-invest-regret/Truth            (base TM only)
     └─ main/<edge>                     NoEnf, Cyclic, Markov
         ├─ regret/<edge>, invest-regret/<edge>
         └─ original-regret/<edge>, original-invest-regret/<edge>   (base TM only)
evaluate                                after all other tasks
```

Task keys: `{dataset}/sd{demand}/c{clusters}/{tm}/{task}/{edge}`, e.g. `NREL-118/sd0.5/c21/shiftTM1/regret/Markov`.
Commands that take patterns accept globs (`'NREL-118/*/c28/*'`).

```bash
python research/MK/cluster.py submit-workers RTS-GMLC [--estimate-only | --dry-run]   # Slurm: whole-node worker chains
python research/MK/cluster.py worker NREL-118 --detach        # a worker on this machine (background, log in runs/)
python research/MK/cluster.py status NREL-118 [--active]      # tasks, workers, retried attempts
python research/MK/cluster.py log NREL-118 'NREL-118/sd1/c3/base/main/Truth' -n 80
python research/MK/cluster.py attempts NREL-118 'NREL-118/*'  # evicted / preempted / failed attempts
python research/MK/cluster.py restart NREL-118 --failed       # or patterns; --with-dependents re-runs done descendants
python research/MK/cluster.py stop NREL-118 [--host NAME] [--now]   # hand-started workers; Slurm: cancel
python research/MK/cluster.py local NREL-118 'NREL-118/sd1/prepare' -j 4 [--with-deps] [--dry-run]   # no pool, this machine
```

**Config sections**: `[slurm]` (account, partition, QoS, repo path, environment `setup`; mail via `$MK_MAIL_USER`),
`[markov]` (`args` of every solve, `node_file_start` in GB per dataset), `[grid]` (`datasets`, `stretch_demand`,
`clusters`, `tm` entries `base` / `shift:N` / `perturb:R` or inline tables with `stretch_demand`, `datasets`,
`low_priority`; `edges`, `tasks`, `truth_original`), `[resources.<class>]` (`cpus`, `mem`, `time` per class `prepare`,
`rp`, `full`, `truth-original`, `evaluate`, overridable per dataset; all solves of a dataset need the same `cpus`),
`[pool]` (see below), `[evaluate]` (`script`, default `research/MK/EvaluateMarkov.py`; `args`; `output_dir`).
Run state and logs go to `runs/<name>/` (not versioned).

**Task pool** (`runs/<name>/pool/`): any number of workers (one per machine) share it; every task runs exactly once.
A worker starts a ready task when its estimated memory and its cores fit next to the running ones (`mem_fraction` of
the RAM). Estimates start from `[resources.*]` and are replaced by measurements (peak memory, runtime) as tasks finish.
Priority: the longest remaining chain of dependent tasks; `low_priority` TM variants only use spare capacity. If the
RAM runs short, the memory guard stops the newest task and retries it later with a higher estimate; a task that runs
out of memory is retried only on a machine with more RAM (`status`: "WAITING FOR MORE RAM"). Workers reload an edited
config within a minute (added / removed runs, resources) and hand over to a successor when `cluster.py` / `pool.py`
change (no running solve is stopped). `evaluate` runs after all other tasks have ended.

`[pool]` keys: `cores`, `mem` (per Slurm node; workers elsewhere take the machine's), `mem_fraction` (0.9),
`guard_free_fraction` (0.04), `walltime`, `chain_after_hours`, `workers` (Slurm chains), `idle_hours`, `seed_runs`
(other pools whose measurements seed the estimates), `dataset_weights`, `opportunistic` (start small tasks next to
large ones that do not yet use their whole estimate), `node_dir` (Gurobi node files; default `$TMPDIR`), `spool_dir`.
Further tuning keys and their defaults (`mem_safety`, `time_safety`, `disk_min_free_gb`, `opportunistic_after_minutes`,
`rank_offset_hours`): `make_worker` in `cluster.py`.

**Slurm (MUSICA)**: `submit-workers` submits `[pool] workers` whole-node jobs (`--exclusive`); each job runs one worker
and submits its successor after `chain_after_hours`, so the work continues beyond the walltime. `sbatch` must work on
compute nodes. `--estimate-only` prints the remaining work and the days for 1-10 chains.

**Workstations (Windows)**: all workers must see the same pool, input data and result files, so the workstations share
one clone of the repo on a network drive (`Markov.py` writes the results into the repo root); each needs its own conda
env and Gurobi license, and synced clocks. Start one worker per workstation over Remote Desktop with `--detach` (keeps
running when the session is disconnected; signing out or a reboot ends it - start it again, its tasks are retried at
once). `spool_dir` writes logs and outputs locally first and copies them to the share, so a dropped network-drive
connection loses nothing; a worker survives share outages up to `idle_hours`. Work units are only comparable between
machines that pass `check_workunits.py`.

## `EvaluateMarkov.py` - generic evaluation

Reads all `MK-*.sqlite` of a folder (`--recursive`: also subfolders):

| Subcommand | Output |
|---|---|
| `tables` | Comparison tables per run-parameter group in the terminal (`--plot`: unit-commitment plot, PNG + PDF) |
| `plots` | Boxplots of the edge handlings vs Truth (work units, shutdown deviation, regrets, operational fidelity) + `compare_markov_results.{txt,csv}` |
| `summary` | `markov_runs.csv` (one row per file incl. run parameters, metrics and regret), `markov_summary.csv`, non-binarity / feasibility / scalability plots |
| `all` | All of the above from one load |

```bash
python research/MK/EvaluateMarkov.py tables results/ --plot --case-study-folder data/example
python research/MK/EvaluateMarkov.py plots results/ --output-dir plots/ --no-show --nrOfClusters 3,5,7 --tm base --tm 1:none
python research/MK/EvaluateMarkov.py summary results/ --output-dir results/summary
```

Options: `--output-dir`, `--include-nonoptimal`, `--nrOfClusters`, `--tm SHIFT:PERTURB` (number, `none` or `*`; `base` =
`none:none`; repeatable), `--no-show`, `--no-chronology` (skip the chronological comparisons, which read the large
variable tables), `--separateClusters`, `--markov-strict`, `--logscale`, `--no-results-table`, `--no-plots`, and for
`tables --plot`: `--case-study-folder`, `--number-of-hours`, `--start-hour`. Regret = objective - objective of the
optimal Truth run of the same sub-case and TM (operational-regret: Truth-operational; `-original-*`: `TruthOriginal`).
`plots` / `summary` use the optimal runs, and regret runs only if the run whose decisions they evaluate is optimal.

## `experiments/workunitChecks/check_workunits.py`

Run once per new machine type (CPU, Gurobi version) before mixing its work units with others: solves 9 RTS-GMLC tasks
(~20 min, 8 threads, machine otherwise idle) and compares work units, B&B nodes and objectives with
`workunit_reference.json`. ELIGIBLE = identical solution path; NOT ELIGIBLE = different (e.g. other Gurobi version or
instruction set); "input data differs" = the clustered folders differ from the reference's.

```bash
python research/MK/experiments/workunitChecks/check_workunits.py [--keep] [--cases sd1-c5-base-NoEnf,...]
python research/MK/experiments/workunitChecks/check_workunits.py --write-reference   # after changes to the model
```

## Tests

```bash
pytest research/MK/tests   # cluster.py / pool.py with fake tasks (no Gurobi, no Slurm), ~3 min
```
