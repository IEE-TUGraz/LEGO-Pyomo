# Replicating the figures of the Markov-Transition paper

*Connecting Representative Periods in Energy System Optimization Models using Markov Transition Matrices* (manuscript
`main.tex` and its response to the reviewers). All results come from two experiments and one evaluation script.

## 1. Run the experiments

Both are task-pool configs of [`cluster.py`](../README.md#clusterpy---experiment-grids-in-a-task-pool) and use a MIP gap of 0.5 %,
3/5/7/14/21/28 RPs, demand variability 50/70/90/100 %, the original Transition Matrix and the matrix shifted by 1 and 2:

| Config | Case study | Horizon | Where | Extra runs |
|---|---|---|---|---|
| [`experiments/RTS-GMLC.toml`](../experiments/RTS-GMLC.toml) | RTS-GMLC | full year | MUSICA (Slurm, whole-node workers) | randomized TM (`--perturb-tm 1.0`, 100 % demand) |
| [`experiments/NREL-118.toml`](../experiments/NREL-118.toml) | NREL-118 | first 122 days (`--limitK k0001-k2928`) | Windows workstations sharing one clone on a network drive | - |

```bash
# MUSICA, from the repo root on the login node ([slurm] holds account, partition and environment setup)
python research/MK/cluster.py submit-workers RTS-GMLC
# each workstation, from the shared clone with the conda env active
python research/MK/cluster.py worker NREL-118 --detach
# progress, from anywhere with access to the clone
python research/MK/cluster.py status RTS-GMLC
```

Each experiment ends with its `evaluate` task, which runs stage 2a below and leaves the extraction folder
`results/RTS-GMLC/` or `results/NREL-118/` next to the result files.

## 2. Evaluate: `evaluate_paper.py`

**a) `extract`** - where the `MK-*.sqlite` result files are (several hundred GB per experiment). Reads every result
file once - run table with regret and chronological comparisons as in `EvaluateMarkov.py`, plus the per-run data of
the figures (RP sequence, fractional UC values, constraint violations along the chronology, storage levels at the RP
boundaries, UC logic with rounded binaries) - and caches it per file; a second call only processes new or changed files.

```bash
python research/MK/paper/evaluate_paper.py extract . --dataset RTS-GMLC --output-dir results/RTS-GMLC
python research/MK/paper/evaluate_paper.py extract . --dataset NREL-118 --output-dir results/NREL-118
```

**b) `figures`** - anywhere, from the two extraction folders (`markov_runs.csv` + `_cache/`, a few hundred MB each).
Writes every figure under the file name of the LaTeX sources, the CSV behind it, and Table 3. Fig. 4 solves the
illustrative case `data/markov` on the fly (Gurobi, about a minute).

```bash
python research/MK/paper/evaluate_paper.py figures --rts results/RTS-GMLC --nrel results/NREL-118 --output-dir results/paper
python research/MK/paper/evaluate_paper.py figures ... --only fig_scalability,fig_invest_regret   # a subset (names below)
```

| Output (`--output-dir`) | In | Content |
|---|---|---|
| `fig_illustrative_unit_commitment.pdf` | Fig. 4 | Commitment of the illustrative case (prints the values of Table 2) |
| `fig_tm_RTS-GMLC_7RPs_{original,shiftTM2}.pdf` | Fig. 5 | Transition Matrices of RTS-GMLC, 7 RPs (`--only fig_tm_RTS-GMLC_7RPs`) |
| `fig_shutdown_deviation_operational.pdf` | Fig. 6 | Operational deviation of the shutdowns |
| `fig_operational_metrics.pdf` | Fig. 7 | Operational metrics vs the Reference-Case |
| `fig_invest_regret.pdf` | Fig. 8 | Investment regret |
| `fig_constraint_violation_by_rps_markovRounded.pdf` | Fig. 9 | Share of violated RP transitions |
| `fig_violation_magnitudes_rows.pdf` | Fig. 10 | Violation magnitudes, RTS-GMLC |
| `fig_fractional_histogram.pdf` | Fig. 11 | Fractional binary values of Markov-Transition |
| `fig_scalability.pdf` | Fig. 12 | Model size, memory and work units over the number of RPs |
| `rts_nrel_results_table.{tex,csv}` | Table 3 | Results of the realistic case studies |
| `fig_violation_magnitudes_rows_RTS-GMLC_NREL-118.pdf` | Response | Violation magnitudes, both case studies (written with Fig. 10) |
| `fig_error_decomposition.pdf` | Response | Clustering vs edge-handling error (RTS-GMLC, `-original-invest-regret` runs) |
| `fig_operational_metrics_perturbed.pdf` | Response | Operational metrics, original vs randomized TM |
| `fig_invest_regret_perturbed.pdf` | Response | Investment regret, original vs randomized TM |
| `fig_transition_matrix_perturbed.pdf` | Response | Randomized Transition Matrix, 7 RPs |

Fig. 1-3 are TikZ drawings in the LaTeX sources.
