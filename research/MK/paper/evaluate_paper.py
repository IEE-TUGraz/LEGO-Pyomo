"""Figures and Table 3 of the Markov-Transition paper and of its response to the reviewers.

Two stages:

    # 1. where the MK-*.sqlite result files of an experiment are (once per experiment; also the pool's evaluate task)
    python research/MK/paper/evaluate_paper.py extract . --dataset RTS-GMLC --output-dir results/RTS-GMLC
    python research/MK/paper/evaluate_paper.py extract . --dataset NREL-118 --output-dir results/NREL-118

    # 2. anywhere, from the two extraction folders (markov_runs.csv + _cache/, a few hundred MB each)
    python research/MK/paper/evaluate_paper.py figures --rts results/RTS-GMLC --nrel results/NREL-118 --output-dir results/paper

`extract` loads every result file once (run table of EvaluateMarkov.py incl. regret and chronological comparisons, then
the per-run data of the figures) and caches it per file, so a second call only processes new or changed files.
`figures` writes every figure under the file name used in the LaTeX sources, the CSV behind it, and Table 3
(rts_nrel_results_table.tex). The illustrative case (Fig. 4) is solved on the fly (data/markov, about a minute).
"""
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research" / "MK"))
sys.path.append(str(ROOT / "InOutModule"))

import argparse  # noqa: E402
import functools  # noqa: E402
import glob  # noqa: E402
import os  # noqa: E402
import pickle  # noqa: E402
import shutil  # noqa: E402
import sqlite3  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from contextlib import closing  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import EvaluateMarkov as em  # noqa: E402

########################################################################################################################
# Constants and style
########################################################################################################################

RTS, NREL = "RTS-GMLC", "NREL-118"
HORIZON = {RTS: "full year", NREL: "1/3 year"}
METHODS = ["NoEnf", "Cyclic", "Markov"]
LABEL = {"NoEnf": "No Enf.", "Cyclic": "Cyclic", "Markov": "Markov", "Truth": "Reference"}
COLOR = {"NoEnf": "#9467bd", "Cyclic": "#ff7f0e", "Markov": "#1f77b4", "Truth": "#52514e"}
CLUSTERS = [3, 5, 7, 14, 21, 28]
XPOS = {c: i for i, c in enumerate(CLUSTERS)}
KEYS = ["case", "tm", "clusters", "sd"]
TMS = ["original", "shiftTM1", "shiftTM2"]
PERTURBED = "original-perturbTM1"  # tm of the --perturb-tm 1.0 runs (randomized Transition Matrix)
MIP_GAP = 0.005
TOL = 1e-4  # Markov.DEFAULT_FEASIBILITY_TOL / DEFAULT_NONBINARY_TOL
FS, FS_COLUMN = 8, 7  # font size of the \textwidth / \columnwidth figures
WIDTH_IN = 17 / 2.54  # \textwidth
COLUMN_IN = 8.4 / 2.54  # \columnwidth (cas-dc)
WIDTH_R10_IN = 16 / 2.54
CACHE_DIR = "_cache"
RUNS_CSV = "markov_runs.csv"
RP_DATA, STLEVEL, LOGICR = ".pkl", ".stlevel.pkl", ".logicr.pkl"  # _cache/<result file name><suffix>

OUT = Path("results/paper")


def style():
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                                "ytick.labelsize": FS, "legend.fontsize": FS, "savefig.dpi": 600, "pdf.fonttype": 42,
                                "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name, data=None, tight=False):
    import matplotlib.pyplot as plt
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight" if tight else None)
    if data is not None:
        data.to_csv(OUT / f"{name}.csv", index=False)
    plt.close(fig)
    print("wrote", name)


def method_handles(methods=METHODS, truth=False):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Patch(facecolor=COLOR[m], alpha=0.6, edgecolor=COLOR[m], label=LABEL[m]) for m in methods]
    if truth:
        h.append(Line2D([], [], color=COLOR["Truth"], ls="--", label=LABEL["Truth"]))
    return h


def boxes(ax, groups, positions, colors, width=0.25, strip_below=30):
    """Box per group, or a strip of points + median line if fewer than `strip_below` values. Nothing is dropped."""
    for vals, pos, col in zip(groups, positions, colors):
        vals = np.asarray([v for v in vals if np.isfinite(v)])
        if len(vals) == 0:
            continue
        if len(vals) < strip_below:
            jitter = (np.random.default_rng(0).random(len(vals)) - 0.5) * width * 0.8
            ax.scatter(pos + jitter, vals, s=6, color=col, alpha=0.8, linewidths=0, zorder=3)
            ax.hlines(np.median(vals), pos - width / 2, pos + width / 2, color=col, lw=1.2, zorder=4)
        else:
            bp = ax.boxplot(vals, positions=[pos], widths=width, patch_artist=True, manage_ticks=False,
                            flierprops=dict(marker="o", markersize=2, markerfacecolor=col, markeredgecolor=col, alpha=0.6),
                            medianprops=dict(color="black", lw=1), whiskerprops=dict(color=col),
                            capprops=dict(color=col), boxprops=dict(edgecolor=col))
            bp["boxes"][0].set_facecolor(col)
            bp["boxes"][0].set_alpha(0.6)


def cat_xaxis(ax):
    ax.set_xticks(range(len(CLUSTERS)))
    ax.set_xticklabels(CLUSTERS)


def case_label(case):
    return f"{case} ({HORIZON[case]})"


########################################################################################################################
# Stage 1: extract (needs the result files)
########################################################################################################################

def _sig(path):
    s = os.stat(path)
    return [s.st_size, s.st_mtime]


def _same(a, b):
    """Same file version: equal size and mtime within 2 s (copies made with shutil.copy2 keep the mtime)."""
    return a is not None and b is not None and a[0] == b[0] and abs(a[1] - b[1]) <= 2


def _read_pickle(p):
    try:
        with open(p, "rb") as fh:
            return pickle.load(fh)
    except (OSError, EOFError, pickle.UnpicklingError):
        return None


def _write_pickle(p, data):
    tmp = p.with_suffix(".part")
    with open(tmp, "wb") as fh:
        pickle.dump(data, fh)
    os.replace(tmp, p)  # atomic: an interrupted run never leaves a truncated pickle that counts as cached


def load_entries_cached(files, cache):
    """EvaluateMarkov entries (before regret / chronology) of the result files, each cached as <file>.entry.pkl with the
    file's size and mtime. A changed file drops everything cached for it."""
    cached = {p.name[:-len(".entry.pkl")]: p for p in cache.glob("*.entry.pkl")}
    entries, sigs, todo = {}, {}, []
    for name, f in files.items():
        sig = _sig(f)
        c = _read_pickle(cached[name]) if name in cached else None
        if c is not None and _same(c["sig"], sig):
            entry = c["entry"]
            entry["file"], entry["base_file"] = f, em.classify_file(f)[1]
            entries[name], sigs[name] = entry, c["sig"]
        else:
            for p in cache.glob(glob.escape(name) + ".*"):
                p.unlink()
            todo.append((name, f, sig))
    print(f"{len(files)} result file(s): {len(files) - len(todo)} cached, {len(todo)} to load")
    if todo:
        with ProcessPoolExecutor(max_workers=min(len(todo), os.cpu_count() or 4)) as ex:
            loaded = ex.map(functools.partial(em._load_file, full=False, analysis=True), [t[1] for t in todo], chunksize=4)
            for (name, f, sig), (entry, _) in zip(todo, loaded):
                entries[name], sigs[name] = entry, sig
                if entry.get("termination_condition") is not None:  # a failed read is not cached (retried next time)
                    _write_pickle(cache / f"{name}.entry.pkl", {"sig": sig, "entry": entry})
    return [entries[n] for n in files if n in entries], sigs


def attach_chronology_cached(entries, sigs, cache):
    """em.attach_chronology with a per-file cache (<file>.chron.pkl), valid while the run's file and its reference
    (Truth-operational of the same sub-case, for operational runs) are unchanged."""
    truth_files = {(em.tm_key(e), em.subcase_key(e)): e["file"] for e in entries
                   if e.get("edge_handling") == "Truth" and e["kind"] == "operational" and e.get("reference") is None}
    jobs = [e for e in entries if e["kind"] in ("main", "operational") and e.get("edge_handling") not in ("Truth", "TruthOriginal")]
    todo = []
    for e in jobs:
        ref = truth_files.get((em.tm_key(e), em.subcase_key(e))) if e["kind"] == "operational" else None
        ref_name = os.path.basename(ref) if ref else None
        want = {"sig": sigs.get(e["basename"]), "ref": ref_name, "ref_sig": sigs.get(ref_name)}
        c = _read_pickle(cache / f"{e['basename']}.chron.pkl")
        if c is not None and c["ref"] == ref_name and _same(c["sig"], want["sig"]) and (ref is None or _same(c["ref_sig"], want["ref_sig"])):
            e.update(c["result"])
        else:
            todo.append((e, ref, want))
    print(f"Chronological comparisons: {len(jobs) - len(todo)} cached, {len(todo)} to compute")
    if todo:
        with ProcessPoolExecutor(max_workers=min(len(todo), os.cpu_count() or 4)) as ex:
            results = ex.map(em._chronology_worker, [t[0]["file"] for t in todo], [t[1] for t in todo])
            for (e, _, want), result in zip(todo, results):
                e.update(result)
                if "chronology_error" in result:
                    print(f"WARNING: chronological comparison failed for {e['basename']}: {result['chronology_error']}")
                else:
                    _write_pickle(cache / f"{e['basename']}.chron.pkl", want | {"result": result})
    structure = {}  # as em.attach_chronology: the TM structure of each (TM variant, sub-case) for all its entries
    for e in jobs:
        if e.get("tm_off_diag_mass") is not None:
            structure.setdefault((em.tm_key(e), em.subcase_key(e)), {k: e[k] for k in ("tm_off_diag_mass", "tm_entropy_norm")})
    for e in entries:
        for key, value in structure.get((em.tm_key(e), em.subcase_key(e)), {}).items():
            e.setdefault(key, value)


def _table(conn, name, cols=None):
    try:
        df = pd.read_sql(f'SELECT * FROM "{name}"', conn)
    except Exception:
        return None
    df = df.drop(columns=["index"], errors="ignore")
    if cols is not None:
        idx = [c for c in df.columns if c != "values"]
        df = df.rename(columns=dict(zip(idx, cols)))
    return df


def _per_unit(conn, name):
    df = _table(conn, name, ["u"])
    return df.set_index("u")["values"].astype(float) if df is not None and len(df) else pd.Series(dtype=float)


def _active(conn):
    exis, inv = _per_unit(conn, "pExisUnits"), _per_unit(conn, "vGenInvest")
    therm = _table(conn, "thermalGenerators")
    units = therm.iloc[:, -1].tolist() if therm is not None else []
    return [g for g in units if exis.get(g, 0) + inv.get(g, 0) > 0.5]


def _hindex(conn):
    h = _table(conn, "hindex", ["p", "rp", "k"]).sort_values("p").reset_index(drop=True)
    nk = h["k"].nunique()
    h["day"] = np.arange(len(h)) // nk
    return h, nk


def _spells(on, day, need, kind):
    """Rounded-schedule min-up ('up') / min-down ('down') shortfalls in hours, assigned to the day of the hour that ends
    the spell. Spells cut by the horizon start / end are not counted."""
    T, target, rows, t = len(on), 1 if kind == "up" else 0, [], 0
    while t < T:
        if on[t] != target:
            t += 1
            continue
        s = t
        while t < T and on[t] == target:
            t += 1
        if s > 0 and t < T and t - s < need:
            rows.append((int(day[t]), need - (t - s)))
    return rows


def extract_rp_data(path):
    """Per RP run: chronological RP sequence, fractional UC values and stored violations (mk_* tables of Markov.py), and the
    ramping / rounded min-up/down-time violations along the chronology in physical units:
      ramp_up / ramp_down: residual of the ramping constraint between consecutive hours, % of Pmax
      max_out_shutdown: output before a shutdown above the limit, % of Pmax
      min_up_rounded / min_down_rounded: hours missing to MinUp / MinDown in the schedule rounded at u >= 0.5"""
    out = {}
    with closing(em._connect_ro(path)) as conn:
        h, nk = _hindex(conn)
        out["day_rps"] = h["rp"].tolist()[::nk]
        out["nonbinary"] = _table(conn, "mk_nonbinary_values")
        out["viol"] = _table(conn, "mk_feasibility_violations")
        units = _active(conn)
        idx = pd.MultiIndex.from_arrays([h["rp"], h["k"]])

        def wide(v):
            d = _table(conn, v, ["rp", "k", "g"])
            return d.pivot_table(index=["rp", "k"], columns="g", values="values").reindex(index=idx, columns=units).fillna(0).to_numpy()

        u, sd, p1 = (wide(v) for v in ["vCommit", "vShutdown", "vGenP1"])
        day = h["day"].to_numpy()
        T = len(day)
        pmax = _per_unit(conn, "pMaxProd").reindex(units).to_numpy()
        pmin = _per_unit(conn, "pMinProd").reindex(units).to_numpy()
        ru = _per_unit(conn, "pRampUp").reindex(units).to_numpy()
        rd = _per_unit(conn, "pRampDw").reindex(units).to_numpy()
        ut = _per_unit(conn, "pMinUpTime").reindex(units).fillna(1).astype(int).to_numpy()
        dt = _per_unit(conn, "pMinDownTime").reindex(units).fillna(1).astype(int).to_numpy()
    span = pmax - pmin
    rows = []
    for name, nxt in (("ramp_up", False), ("ramp_down", False), ("max_out_shutdown", True)):
        r = np.zeros_like(p1)
        if name == "ramp_up":
            r[1:] = p1[1:] - p1[:-1] - u[1:] * ru
        elif name == "ramp_down":
            r[1:] = -(p1[1:] - p1[:-1] + u[:-1] * rd)
        else:
            r[:-1] = p1[:-1] - span * (u[:-1] - sd[1:])
        t, g = np.nonzero(r > TOL)
        d = day[np.minimum(t + 1, T - 1)] if nxt else day[t]
        rows.append(pd.DataFrame({"day": d, "g": np.array(units, dtype=object)[g], "check": name, "residual_phys": 100 * r[t, g] / pmax[g]}))
    ur = (u >= 0.5).astype(int)
    for j, g in enumerate(units):
        for kind, need in (("up", ut[j]), ("down", dt[j])):
            if need > 1:
                for d, short in _spells(ur[:, j], day, need, kind):
                    rows.append(pd.DataFrame({"day": [d], "g": [g], "check": [f"min_{kind}_rounded"], "residual_phys": [float(short)]}))
    phys = pd.concat(rows, ignore_index=True)
    out["phys"] = phys.groupby(["day", "g", "check"]).agg(max_residual_phys=("residual_phys", "max")).reset_index()
    return out


def extract_storage_levels(path):
    """Per chronological boundary d-1 -> d (d >= 1) and intra-day storage unit with capacity > 0 (em.storage_level_table; RP solution
    laid out along hindex):
      L_prev = level(rp(d-1), k_K), L_next = level(rp(d), k_1) (after hour 1), dL = L_next - L_prev
      max_down = pMaxProd n w / pDisEffic, max_up = pMaxCons n w pChEffic (n = pExisUnits + vGenInvest, w = pWeight_k(k_1))
      hydro units (storage balance has inflow - spillage, unweighted): dL is taken net of pStorageInflows(rp(d), k_1), and
      the downward window is widened by the spillage bound (pMaxReserve (pExisUnits + pMaxInvest pEnabInv) + inflow)
      excess = max(0, -dL - max_down [- spill_max]) if dL < 0 else max(0, dL - max_up)
      deviation = 100 excess / (max_down if dL < 0 else max_up); violation if excess > STORAGE_BOUNDARY_TOL x capacity."""
    with closing(em._connect_ro(path)) as conn:
        units = _table(conn, "intraStorageUnits")
        units = units.iloc[:, -1].tolist() if units is not None and len(units) else []
        level = _table(conn, em.storage_level_table(conn), ["rp", "k", "u"])
        if not units or level is None or level.empty:
            return {"units": [], "pairs": pd.DataFrame(), "source": os.path.basename(path)}
        h, nk = _hindex(conn)
        day_rps = h["rp"].tolist()[::nk]
        ks = sorted(h["k"].unique())
        k1, kK = ks[0], ks[-1]
        pu = functools.partial(_per_unit, conn)
        exis, inv = pu("pExisUnits"), pu("vGenInvest")
        n = pd.Series({u: exis.get(u, 0) + inv.get(u, 0) for u in units})
        maxres = pu("pMaxReserve").reindex(units)
        cap = maxres * n
        units = [u for u in units if cap.get(u, 0) > 1e-9]
        if not units:
            return {"units": [], "pairs": pd.DataFrame(), "source": os.path.basename(path)}
        hydro = _table(conn, "hydroStorageUnits")
        hydro = set(hydro.iloc[:, -1]) if hydro is not None and len(hydro) else set()
        w = pu("pWeight_k").get(k1, 1.0)
        max_down = pu("pMaxProd").reindex(units) * n[units] * w / pu("pDisEffic").reindex(units).fillna(1)
        max_up = pu("pMaxCons").reindex(units) * n[units] * w * pu("pChEffic").reindex(units).fillna(1)
        max_inv, enab = pu("pMaxInvest"), pu("pEnabInv")
        n_bound = pd.Series({u: exis.get(u, 0) + (max_inv.get(u, n[u]) * enab.get(u, 1) if len(max_inv) else n[u]) for u in units})
        infl = _table(conn, "pStorageInflows", ["rp", "k", "u"])
        infl = (infl[infl["k"] == k1].pivot(index="rp", columns="u", values="values") if infl is not None and len(infl)
                else pd.DataFrame())
        L = level.pivot_table(index=["rp", "k"], columns="u", values="values")
        first, last = L.xs(k1, level="k"), L.xs(kK, level="k")
    rows = []
    for u in units:
        hy = u in hydro
        for d in range(1, len(day_rps)):
            rp_prev, rp = day_rps[d - 1], day_rps[d]
            lp, ln = float(last.at[rp_prev, u]), float(first.at[rp, u])
            q = float(infl.at[rp, u]) if hy and u in infl.columns and rp in infl.index else 0.0
            spill = float(maxres[u] * n_bound[u]) + q if hy else 0.0  # bound of vStorageSpillage(rp(d), k_1, u)
            dl = ln - lp - q
            md, mu = float(max_down[u]), float(max_up[u])
            if dl < 0:
                ex, ex_ns, den = max(0.0, -dl - md - spill), max(0.0, -dl - md), md
            else:
                ex = ex_ns = max(0.0, dl - mu)
                den = mu
            dev = 100 * ex / den if den > 0 else (np.inf if ex > 0 else 0.0)
            dev_ns = 100 * ex_ns / den if den > 0 else (np.inf if ex_ns > 0 else 0.0)
            tol = em.STORAGE_BOUNDARY_TOL * float(cap[u])
            rows.append((d, u, rp_prev, rp, rp == rp_prev, hy, lp, ln, q, md, mu, spill, ln - lp, ex, dev, ex > tol, ex_ns, dev_ns,
                         ex_ns > tol, float(cap[u])))
    cols = ["day", "u", "rp_prev", "rp", "same_rp", "hydro", "L_prev", "L_next", "inflow_k1", "max_down", "max_up", "spill_max",
            "dL", "excess", "deviation_pct", "violation", "excess_nospill", "deviation_nospill_pct", "violation_nospill", "capacity"]
    return {"units": units, "pairs": pd.DataFrame(rows, columns=cols), "source": os.path.basename(path)}


def extract_logic_rounded(path):
    """UC logic u[t] - u[t-1] == su[t] - sd[t] along the chronology, as solved and with u, su and sd each rounded at 0.5
    (independently; deriving su/sd from the rounded u would satisfy it by construction). Same layout as
    Markov.check_chronological_feasibility: active thermal units, residual > TOL, a violation at hour t belongs to the
    day of t, only days >= 1 (boundary day d-1 -> d) count."""
    with closing(em._connect_ro(path)) as conn:
        h, nk = _hindex(conn)
        units = _active(conn)
        idx = pd.MultiIndex.from_arrays([h["rp"], h["k"]])

        def wide(v):
            d = _table(conn, v, ["rp", "k", "g"])
            return d.pivot_table(index=["rp", "k"], columns="g", values="values").reindex(index=idx, columns=units).fillna(0).to_numpy()

        u, su, sd = (wide(v) for v in ["vCommit", "vStartup", "vShutdown"])
        feas = _table(conn, "mk_feasibility")
    day = h["day"].to_numpy()
    first = np.r_[True, day[1:] != day[:-1]]
    out = {"feas_instances": int(day.max()) * len(units), "units": len(units),
           "stored_logic_instances": int(feas["feas_logic_instances"].iloc[0]) if feas is not None and len(feas) else None}
    rnd = lambda x: (x >= 0.5).astype(float)  # noqa: E731
    for name, (uu, ss, dd) in (("logic", (u, su, sd)), ("logic_rounded", (rnd(u), rnd(su), rnd(sd)))):
        r = np.zeros_like(uu)
        r[1:] = np.abs(uu[1:] - uu[:-1] - (ss[1:] - dd[1:]))
        t, g = np.nonzero(r > TOL)
        v = pd.DataFrame({"day": day[t], "g": np.array(units, dtype=object)[g], "residual": r[t, g], "boundary": first[t]})
        v = v[v["day"] >= 1]
        out[name] = (v.groupby(["day", "g"]).agg(hours=("residual", "size"), boundary_hours=("boundary", "sum"),
                                                 max_residual=("residual", "max")).reset_index())
    return out


EXTRACTORS = {RP_DATA: extract_rp_data, STLEVEL: extract_storage_levels, LOGICR: extract_logic_rounded}


def _extract_job(args):
    path, suffix, target = args
    try:
        _write_pickle(target, EXTRACTORS[suffix](path))
    except Exception as e:  # report, do not stop the batch
        return path, suffix, repr(e)
    return path, suffix, None


def cmd_extract(args):
    os.cpu_count = lambda: args.workers  # caps every process pool, also EvaluateMarkov's
    out = Path(args.output_dir)
    cache = out / CACHE_DIR
    cache.mkdir(parents=True, exist_ok=True)
    pattern = f"MK-*{args.dataset}*.sqlite" if args.dataset else "MK-*.sqlite"
    files = {}
    for folder in args.folders:
        for f in sorted(glob.glob(os.path.join(folder, pattern))):
            files.setdefault(os.path.basename(f), f)
    if not files:
        sys.exit(f"No {pattern} files in {args.folders}")
    entries, sigs = load_entries_cached(files, cache)
    em.attach_regret(entries)
    attach_chronology_cached(entries, sigs, cache)
    em.runs_dataframe(entries).to_csv(out / RUNS_CSV, index=False)
    print(f"wrote {out / RUNS_CSV} ({len(entries)} runs)")
    # per-run data of the figures: optimal main (investment) runs of the RP models
    runs = read_runs(out)
    sel = runs[(runs["kind"] == "main") & runs["method"].isin(METHODS) & runs["optimal"] & ~runs["original_ref"] & runs["clusters"].notna()]
    jobs = [(f, s, cache / (os.path.basename(f) + s)) for f in sel["file"] for s in EXTRACTORS]
    jobs = [j for j in jobs if not j[2].exists()]
    print(f"Extracting {len(jobs)} file(s) ({len(sel)} runs x {len(EXTRACTORS)} extractions, the rest cached)")
    failed = 0
    with ProcessPoolExecutor(max_workers=max(1, min(args.workers, len(jobs) or 1))) as ex:
        for i, (path, suffix, err) in enumerate(ex.map(_extract_job, jobs, chunksize=2), 1):
            if err:
                failed += 1
                print(f"  extraction {suffix} failed for {path}: {err}")
            if i % 100 == 0:
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"done - {out}" + (f"; {failed} extraction(s) FAILED" if failed else ""))


########################################################################################################################
# Stage 2: figures (needs only the extraction folders)
########################################################################################################################

def read_runs(folder):
    """markov_runs.csv of an extraction folder with the columns the figures select on."""
    folder = Path(folder)
    runs = pd.read_csv(folder / RUNS_CSV, low_memory=False)
    runs["case"] = runs["dataset"]
    runs["tm"] = [("original" if pd.isna(s) or s in ("None", "") else f"shiftTM{int(float(s))}")
                  + ("" if pd.isna(p) else f"-perturbTM{float(p):g}") for s, p in zip(runs["shift_tm"], runs["perturb_tm"])]
    runs["sd"] = pd.to_numeric(runs["stretch_demand"], errors="coerce").fillna(1.0)
    runs["clusters"] = pd.to_numeric(runs["clusters"], errors="coerce")
    runs["original_ref"] = runs["reference"].astype(str) == "original"
    runs["optimal"] = runs["termination_condition"] == "optimal"
    runs["method"] = runs["edge_handling"]
    runs["cache"] = str(folder / CACHE_DIR)
    return runs


def gap_ok(runs):
    return np.isclose(pd.to_numeric(runs["mip_gap"], errors="coerce"), MIP_GAP)


class Data:
    """Run tables of the two experiments. sel(case, ...) = runs of `case` with the given TMs, without the
    original-reference runs, RP models only."""

    def __init__(self, rts_dir, nrel_dir):
        self.runs = {RTS: read_runs(rts_dir), NREL: read_runs(nrel_dir)}

    def sel(self, case, tms=TMS, kind=None, optimal=True, sd=None, gap=False):
        r = self.runs[case]
        r = r[(r["case"] == case) & r["tm"].isin(tms) & ~r["original_ref"] & r["clusters"].notna()]
        if kind is not None:
            r = r[r["kind"] == kind]
        if optimal:
            r = r[r["optimal"]]
        if sd is not None:
            r = r[np.isclose(r["sd"], sd)]
        if gap:
            r = r[gap_ok(r)]
        return r.assign(clusters=r["clusters"].astype(int))


def _cache_path(row, suffix):
    return Path(row["cache"]) / (os.path.basename(row["file"]) + suffix)


def rp_data(runs):
    """Extracted per-run data (+ meta) of the optimal main runs of NoEnf / Cyclic / Markov in `runs`."""
    data = []
    for _, row in runs[runs["optimal"] & (runs["kind"] == "main") & runs["method"].isin(METHODS)].iterrows():
        p = _cache_path(row, RP_DATA)
        if not p.exists():
            print("MISSING extraction", p.name)
            continue
        with open(p, "rb") as fh:
            d = pickle.load(fh)
        d["meta"] = {"case": row["case"], "tm": row["tm"], "clusters": row["clusters"], "sd": row["sd"],
                     "method": row["method"], "file": row["file"], "cache": Path(row["cache"]), "feas_instances": row["feas_instances"],
                     **{f"nb_{v}_values": row.get(f"nb_{v}_values") for v in ("vCommit", "vStartup", "vShutdown")}}
        data.append(d)
    return data


# ----------------------------------------------------------------------------------------------------------------------
# Section 4.3: operational deviation of the shutdowns, investment regret, Table 3 (both case studies, three TMs)
# ----------------------------------------------------------------------------------------------------------------------

def section43_runs(data):
    return pd.concat([data.sel(c) for c in (RTS, NREL)], ignore_index=True)


def vs_truth(runs, kind, column):
    """Per non-Truth run of `kind`: 100 (x - x_Truth) / x_Truth vs the Truth run of the same kind and sub-case."""
    sub = runs[runs["kind"] == kind]
    truth = sub[sub["method"] == "Truth"].set_index(KEYS)[column]
    truth = truth[~truth.index.duplicated()]
    out = sub[sub["method"].isin(METHODS)][KEYS + ["method", column]].copy()
    out["ref"] = [truth.get(tuple(k), np.nan) for k in out[KEYS].itertuples(index=False)]
    out["value"] = 100 * (out[column] - out["ref"]) / out["ref"]
    return out.dropna(subset=["value"])


def ratio_vs_truth(runs, kind, column):
    """100 x / x_Truth per non-Truth run of `kind` (same sub-case, same kind)."""
    sub = runs[runs["kind"] == kind]
    truth = sub[sub["method"] == "Truth"].set_index(KEYS)[column]
    truth = truth[~truth.index.duplicated()]
    out = sub[sub["method"].isin(METHODS)][KEYS + ["method", column]].copy()
    out["ref"] = [truth.get(tuple(k), np.nan) for k in out[KEYS].itertuples(index=False)]
    out["value"] = 100 * out[column] / out["ref"]
    return out.dropna(subset=["value"])


def invest_regret_pct(runs):
    inv = runs[(runs["kind"] == "invest_regret") & runs["method"].isin(METHODS)]
    inv = inv[KEYS + ["method", "regret", "reference_objective", "regret_pct"]].dropna(subset=["regret_pct"]).copy()
    inv["value"] = inv["regret_pct"]
    return inv


TM_TITLE = {"original": "original TM", "shiftTM1": "TM shifted by 1", "shiftTM2": "TM shifted by 2"}


def _panels():
    return [(c, t) for c in (RTS, NREL) for t in TMS]


def fig_shutdown_deviation(data):
    """Fig. 6: unsigned operational deviation of the shutdowns (operational runs vs Reference-operational), Cyclic and
    Markov, pooled over RPs and demand levels."""
    import matplotlib.pyplot as plt
    op = vs_truth(section43_runs(data), "operational", "vShutdown")
    methods = ["Cyclic", "Markov"]
    fig, axes = plt.subplots(1, 6, figsize=(WIDTH_IN, 2.4), sharey=True)
    for ax, (case, tm) in zip(axes, _panels()):
        cell = op[(op["case"] == case) & (op["tm"] == tm)]
        boxes(ax, [cell.loc[cell["method"] == m, "value"].abs() for m in methods], [0, 1], [COLOR[m] for m in methods],
              width=0.6, strip_below=10)
        ax.set_title(f"{case}\n{TM_TITLE[tm]}")
        ax.set_xticks([0, 1])
        ax.set_xticklabels([LABEL[m] for m in methods])
        ax.set_xlim(-0.6, 1.6)
        ax.grid(axis="y", color="#e5e4e0", lw=0.5)
    axes[0].set_ylabel("|Deviation of shutdowns| [%]")
    fig.tight_layout()
    save(fig, "fig_shutdown_deviation_operational", op, tight=True)


def fig_invest_regret(data):
    """Fig. 8: investment regret (invest-regret run - Reference main, % of its objective), symlog axis, MIP-gap band."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter
    inv = invest_regret_pct(section43_runs(data))
    fig, axes = plt.subplots(1, 6, figsize=(WIDTH_IN, 2.7), sharey=True)
    for ax, (case, tm) in zip(axes, _panels()):
        cell = inv[(inv["case"] == case) & (inv["tm"] == tm)]
        ax.axhspan(-100 * MIP_GAP, 100 * MIP_GAP, color="#d62728", alpha=0.15, lw=0)
        ax.axhline(0, color="gray", lw=0.5)
        boxes(ax, [cell.loc[cell["method"] == m, "value"] for m in METHODS], [0, 1, 2], [COLOR[m] for m in METHODS],
              width=0.6, strip_below=10)
        ax.set_yscale("symlog", linthresh=1)
        ax.yaxis.set_major_locator(FixedLocator([-0.5, 0, 0.5, 1, 2]))  # MIP-gap band edges; 2 % marks the log part
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%".replace("-", "−")))
        ax.set_title(f"{case}\n{TM_TITLE[tm]}")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([LABEL[m] for m in METHODS], rotation=30, ha="right")
        ax.set_xlim(-0.6, 2.6)
        ax.grid(axis="y", color="#e5e4e0", lw=0.5)
    axes[0].set_ylabel("Investment regret\n(relative to ref. objective)")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.legend(handles=method_handles() + [Patch(color="#d62728", alpha=0.15, label=f"MIP gap (±{100 * MIP_GAP:g} %)")],
               loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
    save(fig, "fig_invest_regret", inv, tight=True)


def table3(data):
    """Table 3: median operational deviation, mean work units, median investment regret and its share inside the MIP gap
    per case study, TM and method (rts_nrel_results_table.tex + .csv)."""
    runs = section43_runs(data)
    op = vs_truth(runs, "operational", "vShutdown")
    wu_op, wu_inv = ratio_vs_truth(runs, "operational", "work_units"), ratio_vs_truth(runs, "main", "work_units")
    inv = invest_regret_pct(runs)
    agg = lambda d: d.groupby(["case", "tm", "method"])["value"].agg(n="size", median="median", mean="mean").reset_index()  # noqa: E731
    s_op, s_wop, s_inv, s_winv = agg(op), agg(wu_op), agg(inv), agg(wu_inv)
    band = (inv.assign(inside=inv["value"].abs() <= 100 * MIP_GAP).groupby(["case", "tm", "method"])["inside"]
            .agg(["sum", "size"]).reset_index())
    rows = []
    for case in (RTS, NREL):
        for tm in TMS:
            for m in METHODS:
                k = lambda s: s[(s["case"] == case) & (s["tm"] == tm) & (s["method"] == m)]  # noqa: E731
                g = lambda s, c: (k(s)[c].iloc[0] if len(k(s)) else np.nan)  # noqa: E731
                b = k(band)
                rows.append({"case": case, "tm": tm, "method": m, "op_dev_median": g(s_op, "median"), "op_n": g(s_op, "n"),
                             "wu_op_mean": g(s_wop, "mean"), "regret_pct_median": g(s_inv, "median"), "inv_n": g(s_inv, "n"),
                             "inside_band": (int(b["sum"].iloc[0]) if len(b) else 0),
                             "band_n": (int(b["size"].iloc[0]) if len(b) else 0), "wu_inv_mean": g(s_winv, "mean")})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "rts_nrel_results_table.csv", index=False)
    f = lambda v, d=1: "n/a" if pd.isna(v) else f"${v:.{d}f}$"  # noqa: E731
    lines = [r"\begin{tabular}{@{}lllrrrrr@{}}", r"\hline",
             r"\multirow{2}{*}{\makecell{Case\\Study}} & \multirow{2}{*}{\makecell{Transition\\Matrix}} & "
             r"\multirow{2}{*}{\makecell{Edge-Handling\\Method}} & \multicolumn{2}{c}{Operational Assessment} & "
             r"\multicolumn{3}{c}{Investment Assessment} \\ \cline{4-5}\cline{6-8}",
             r" & & & \makecell{Oper.\ dev.\\(median, \%)} & \makecell{Work units\\(mean, \% of Ref.)} & "
             r"\makecell{Invest.\ regret\\(median, \%)} & \makecell{Within\\MIP gap} & \makecell{Work units\\(mean, \% of Ref.)} \\ \hline"]
    names = {"NoEnf": "No Enforcement", "Cyclic": "Cyclic Connection", "Markov": "Markov Transition"}
    tm_table = {"original": "Original", "shiftTM1": "Shifted by 1", "shiftTM2": "Shifted by 2"}
    for case in (RTS, NREL):
        for i, tm in enumerate(TMS):
            for j, m in enumerate(METHODS):
                r = t[(t["case"] == case) & (t["tm"] == tm) & (t["method"] == m)].iloc[0]
                c0 = (rf"\multirow{{9}}{{*}}{{{case}}}" if i == 0 and j == 0 else "")
                c1 = (rf"\multirow{{3}}{{*}}{{{tm_table[tm]}}}" if j == 0 else "")
                lines.append(f"{c0} & {c1} & {names[m]} & {f(r.op_dev_median)} & {f(r.wu_op_mean)} & "
                             f"{f(r.regret_pct_median, 2)} & ${r.inside_band}/{r.band_n}$ & {f(r.wu_inv_mean)} \\\\")
            lines.append(r"\hline" if i == len(TMS) - 1 else r"\cline{2-8}")
    lines.append(r"\end{tabular}")
    (OUT / "rts_nrel_results_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote rts_nrel_results_table")


# ----------------------------------------------------------------------------------------------------------------------
# Transition matrices (Fig. 5, randomized TM of the response): counted from the RP sequence of the Markov main run
# ----------------------------------------------------------------------------------------------------------------------

def _plot_tm(data, case, tm, name, title=None):
    import matplotlib
    from InOutModule import Utilities
    r = data.sel(case, tms=[tm], kind="main", sd=1.0)
    r = r[(r["clusters"] == 7) & (r["method"] == "Markov")].iloc[0]
    with open(_cache_path(r, RP_DATA), "rb") as fh:
        seq = pickle.load(fh)["day_rps"]
    rps = sorted(set(seq))
    mat = pd.DataFrame(0, index=rps, columns=rps)
    prev = seq[-1]  # circular, as in CaseStudy.get_rpTransitionMatrices (rows = from, columns = to)
    for rp in seq:
        mat.at[prev, rp] += 1
        prev = rp
    mat.to_csv(OUT / f"{name}.csv")
    tmp = OUT / f"{name}__tmp.pdf"  # plot_transition_matrix writes <tmp>-rowNorm.pdf and <tmp>-colNorm.pdf
    with matplotlib.style.context("default") if title else _nullcontext():
        Utilities.plot_transition_matrix(mat, title=title, output=str(tmp))
    os.replace(OUT / f"{name}__tmp-colNorm.pdf", OUT / f"{name}.pdf")
    (OUT / f"{name}__tmp-rowNorm.pdf").unlink()
    print("wrote", name)


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def fig_tm(data):
    """Fig. 5: Transition Matrices of RTS-GMLC with 7 RPs, original and shifted by 2 (column-normalized)."""
    for tm in ("original", "shiftTM2"):
        _plot_tm(data, RTS, tm, f"fig_tm_RTS-GMLC_7RPs_{tm}")


def fig_transition_matrix_perturbed(data):
    """Response: randomized Transition Matrix (--perturb-tm 1.0) of RTS-GMLC with 7 RPs."""
    _plot_tm(data, RTS, PERTURBED, "fig_transition_matrix_perturbed", title="Randomized (perturbation factor 1.0)")


# ----------------------------------------------------------------------------------------------------------------------
# Operational metrics (Fig. 7; randomized TM of the response): operational runs vs Reference-operational
# ----------------------------------------------------------------------------------------------------------------------

SIGNED = {"opcost", "curtail", "shed", "shutdown"}
COMPACT_ROWS = [("opcost", "|Operating cost\ndev.| [%]"), ("dispatch", "Hourly dispatch\ndev. [% of ref.]"),
                ("curtail", "|Curtailment\n$-$ ref.| [pp]"), ("storage", "Storage level\ndev. [% of cap.]"),
                ("shutdown", "|Shutdowns\ndev.| [%]"), ("infeas", "Transitions with\nUC violation,\nrounded [%]")]


def operational_metrics(runs):
    """One row per (operational run, metric): value of the run relative to the Reference-operational run of its sub-case
    (only sub-cases where both are optimal)."""
    rows = []
    truth = runs[runs["method"] == "Truth"].drop_duplicates(KEYS).set_index(KEYS)
    for _, x in runs[runs["method"].isin(METHODS)].drop_duplicates(KEYS + ["method"]).iterrows():
        key = tuple(x[k] for k in KEYS)
        if key not in truth.index:
            continue
        t = truth.loc[key]
        vals = {"opcost": 100 * (x["operating_cost"] - t["operating_cost"]) / t["operating_cost"],
                "dispatch": x.get("dispatch_dev_pct", np.nan),
                "curtail": x["curtailment_pct"] - t["curtailment_pct"],
                "shed": x["load_shedding_pct"] - t["load_shedding_pct"],
                "storage": x.get("storage_dev_pct", np.nan),
                "shutdown": 100 * (x["vShutdown"] - t["vShutdown"]) / t["vShutdown"],
                "infeas": x["feas_infeasible_rounded_pct"]}
        for m, v in vals.items():
            rows.append(dict(zip(KEYS, key)) | {"method": x["method"], "file": x["basename"], "metric": m, "value": v})
    return pd.DataFrame(rows)


def _figure_compact(df, methods, name, groups, by, ticks, tms):
    """Single-column figure: every metric as an error magnitude, the TMs pooled, one x-axis group per value of `by`.
    Signed metrics: filled markers = sub-case above its reference, hollow = below."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    nm, gap = len(methods), 0.6
    xpos = {(c, m): j * (nm + gap) + k for j, c in enumerate(groups) for k, m in enumerate(methods)}
    fig, axes = plt.subplots(3, 2, figsize=(COLUMN_IN, 4.8), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (metric, ylabel) in zip(axes.flat, COMPACT_ROWS):
        part = df[(df["metric"] == metric) & df["method"].isin(methods) & df["tm"].isin(tms)].dropna(subset=["value"])
        for (case, m), x in xpos.items():
            v = part.loc[(part[by] == case) & (part["method"] == m), "value"].to_numpy()
            if len(v) == 0:
                if m == methods[0]:
                    ax.text(x + (nm - 1) / 2, 0.5, "no intra-day\nstorage", ha="center", va="center", color="gray",
                            fontsize=FS - 1, transform=ax.get_xaxis_transform())
                continue
            a, jit = np.abs(v), x + (rng.random(len(v)) - 0.5) * 0.55
            col = COLOR[m]
            if metric in SIGNED:
                up = v > 0
                ax.scatter(jit[up], a[up], s=5, color=col, alpha=0.8, linewidths=0, zorder=3)
                ax.scatter(jit[~up], a[~up], s=5, facecolors="none", edgecolors=col, linewidths=0.5, alpha=0.9, zorder=3)
            else:
                ax.scatter(jit, a, s=5, color=col, alpha=0.8, linewidths=0, zorder=3)
            ax.hlines(np.median(a), x - 0.38, x + 0.38, color="black", lw=1.1, zorder=4)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-0.6, max(xpos.values()) + 0.6)
        ax.set_xticks([j * (nm + gap) + (nm - 1) / 2 for j in range(len(groups))])
        ax.set_xticklabels(ticks, linespacing=0.95)
        ax.tick_params(axis="x", length=0, pad=2)
        ax.grid(axis="y", color="#e5e4e0", lw=0.5)
        ax.set_ylabel(ylabel, fontsize=FS - 1)
    h = method_handles(methods) + [
        Line2D([], [], ls="", marker="o", ms=3, color="gray", label="above ref."),
        Line2D([], [], ls="", marker="o", ms=3, mfc="none", mec="gray", label="below ref."),
        Line2D([], [], color="black", lw=1.1, label="median")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=1.0,
               handlelength=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.42 / fig.get_figheight(), 1, 1), h_pad=0.5, w_pad=0.6)
    save(fig, name, df)


def fig_operational_metrics(data):
    """Fig. 7: operational metrics of Cyclic and Markov, both case studies, original and shifted TMs pooled."""
    runs = pd.concat([data.sel(c, kind="operational", gap=True) for c in (RTS, NREL)], ignore_index=True)
    df = pd.concat([operational_metrics(runs[runs["case"] == c]) for c in (RTS, NREL)], ignore_index=True)
    _figure_compact(df, ["Cyclic", "Markov"], "fig_operational_metrics", groups=[RTS, NREL], by="case",
                    ticks=[c.replace("-", "-\n", 1) for c in (RTS, NREL)], tms=TMS)


def fig_operational_metrics_perturbed(data):
    """Response: as Fig. 7 for RTS-GMLC at 100 % demand, original vs randomized TM as the two x-axis groups."""
    tms = ["original", PERTURBED]
    df = operational_metrics(data.sel(RTS, tms=tms, kind="operational", sd=1.0, gap=True))
    _figure_compact(df, ["Cyclic", "Markov"], "fig_operational_metrics_perturbed", groups=tms, by="tm",
                    ticks=["Orig.\nTM", "Rand.\nTM"], tms=tms)


# ----------------------------------------------------------------------------------------------------------------------
# Constraint violations at the RP boundaries (Figs. 9-11, response): optimal main runs, both case studies, three TMs
# ----------------------------------------------------------------------------------------------------------------------

def storage_pairs(data):
    """All checked (boundary, storage unit) pairs of the runs; per case: 'ok', 'no storage' or 'missing'."""
    frames, state = [], {}
    for d in data:
        m = d["meta"]
        p = m["cache"] / (os.path.basename(m["file"]) + STLEVEL)
        if not p.exists():
            state[m["case"]] = "missing"
            continue
        with open(p, "rb") as fh:
            s = pickle.load(fh)
        state.setdefault(m["case"], "no storage")
        if len(s["pairs"]):
            if state[m["case"]] != "missing":
                state[m["case"]] = "ok"
            frames.append(s["pairs"].assign(**{k: m[k] for k in ("case", "tm", "clusters", "sd", "method")}))
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), state


ANY_CHECKS = ["logic", "ramp_up", "ramp_down", "min_up_rounded", "min_down_rounded"]  # stored in mk_feasibility_violations
TM_HEAD = {"original": "Original\nTransition Matrix", "shiftTM1": "Transition Matrix\nshifted by 1",
           "shiftTM2": "Transition Matrix\nshifted by 2"}


def fig_constraint_violation(data, rp):
    """Fig. 9: share of violated RP transitions by number of RPs. A (boundary day d-1 -> d, thermal unit) pair is violated
    if any of logic (u[t]-u[t-1] == su[t]-sd[t]), ramp up/down or the min up-/down-time of the schedule rounded at 0.5
    fails in day d; storage pairs (boundary, intra-day storage unit) count if the level change across the boundary exceeds
    the maximum one-hour change. Solid: as solved; dashed: Markov with the logic check on u, su, sd rounded at 0.5."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    rows = []
    for d in rp:
        m = d["meta"]
        v = d["viol"]
        v = v[v["day"] >= 1] if v is not None and len(v) else pd.DataFrame(columns=["day", "g", "check"])
        n = m["feas_instances"]
        r = {k: m[k] for k in ("case", "tm", "clusters", "sd", "method")} | {"feas_instances": n}
        r["any_pct"] = 100 * len(v.loc[v["check"].isin(ANY_CHECKS), ["day", "g"]].drop_duplicates()) / n
        p = m["cache"] / (Path(m["file"]).name + LOGICR)
        if p.exists():
            lr = pd.read_pickle(p)
            if lr["feas_instances"] != n or len(lr["logic"]) != len(v[v["check"] == "logic"][["day", "g"]].drop_duplicates()):
                raise ValueError(f"{p.name}: does not match the stored violations of its run")
            vr = pd.concat([v, lr["logic_rounded"][["day", "g"]].assign(check="logic_rounded")], ignore_index=True)
            checks = ["logic_rounded"] + ANY_CHECKS[1:]
            r["any_logic_rounded_pct"] = 100 * len(vr.loc[vr["check"].isin(checks), ["day", "g"]].drop_duplicates()) / n
        else:
            print("MISSING extraction", p.name)
            r["any_logic_rounded_pct"] = np.nan
        rows.append(r)
    sh = pd.DataFrame(rows)
    st, state = storage_pairs(rp)
    keys = ["case", "tm", "clusters", "sd", "method"]
    agg = (st.groupby(keys).agg(st_pairs=("violation", "size"), st_viol=("violation", "sum")).reset_index()
           if len(st) else pd.DataFrame(columns=keys + ["st_pairs", "st_viol"]))
    sh = sh.merge(agg, on=keys, how="left").fillna({"st_pairs": 0, "st_viol": 0})
    for c in ("any", "any_logic_rounded"):
        sh[f"{c}_withStorage_pct"] = 100 * (sh[f"{c}_pct"] / 100 * sh["feas_instances"] + sh["st_viol"]) / (sh["feas_instances"] + sh["st_pairs"])
    col, dashed = "any_withStorage_pct", "any_logic_rounded_withStorage_pct"
    cases = [RTS, NREL]
    cols = [(c, t) for c in cases for t in TMS]
    fig, axes = plt.subplots(1, len(cols), figsize=(WIDTH_IN, 2.5), sharex=True, sharey=True, squeeze=False)
    out = []
    x = np.arange(len(CLUSTERS))
    for j, (case, tm) in enumerate(cols):
        ax = axes[0, j]
        lines = [(m, col, "-", None) for m in METHODS] + [("Markov", dashed, "--", "white")]
        for m, c, ls, mfc in lines:
            g = sh[(sh["case"] == case) & (sh["tm"] == tm) & (sh["method"] == m)].dropna(subset=[c])
            g = g.groupby("clusters")[c].agg(["mean", "min", "max", "size"]).reindex(CLUSTERS)
            ok = g["size"].notna().to_numpy()
            ax.plot(x[ok], g["mean"][ok], color=COLOR[m], marker="o", ms=2.5, lw=1.1, ls=ls, mfc=mfc)
            if ls == "-":
                ax.fill_between(x[ok], g["min"][ok], g["max"][ok], color=COLOR[m], alpha=0.15, lw=0)
            out.append(g.reset_index().rename(columns={"size": "n_runs"})
                       .assign(case=case, horizon=HORIZON[case], tm=tm, method=m, storage=state.get(case, "no storage"), metric=c))
        ax.set_xticks(x)
        ax.set_xticklabels([str(c) for c in CLUSTERS])
        ax.tick_params(axis="x", labelrotation=90, pad=1)
        ax.grid(color="#e5e4e0", lw=0.5)
        ax.set_title(TM_HEAD[tm], pad=3)
        if j == 0:
            ax.set_ylabel("Violated transitions [%]")
        if j % len(TMS) == len(TMS) // 2:
            ax.set_xlabel("Number of RPs")
    out = pd.concat(out, ignore_index=True)
    top = out["max"].max()
    axes[0, 0].set_ylim(0, (top if np.isfinite(top) else 1) * 1.03)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.76, bottom=0.27, wspace=0.34)
    nt = len(TMS)
    for k, case in enumerate(cases):  # case header spanning its TM columns
        l, r = axes[0, nt * k].get_position(), axes[0, nt * k + nt - 1].get_position()
        fig.text((l.x0 + r.x1) / 2, 0.965, case_label(case), ha="center", va="center", fontweight="bold")
        fig.add_artist(Line2D([l.x0, r.x1], [0.925, 0.925], color="#52514e", lw=0.6))
    band = [plt.Rectangle((0, 0), 1, 1, color="gray", alpha=0.2, label="min-max")] if (out["n_runs"] > 1).any() else []
    handles = ([Line2D([], [], color=COLOR[m], marker="o", ms=3, lw=1.1, label=LABEL[m]) for m in METHODS]
               + [Line2D([], [], color=COLOR["Markov"], marker="o", ms=3, lw=1.1, ls="--", mfc="white", label="Markov, rounded binaries")]
               + band)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(0.54, -0.035))
    save(fig, "fig_constraint_violation_by_rps_markovRounded", out)


CHECKS = ["logic", "ramp_up", "ramp_down", "min_up_rounded", "min_down_rounded", "storage"]
CHECK_ROW = {"logic": "Logic\n[flag]", "ramp_up": "Ramp up\n[% Pmax]", "ramp_down": "Ramp down\n[% Pmax]",
             "min_up_rounded": "Min. up, rounded\n[h short]", "min_down_rounded": "Min. down, rounded\n[h short]",
             "storage": "Storage level\n[% max. 1-h change]"}
TM_COL = {"original": "Original TM", "shiftTM1": "TM shifted by 1", "shiftTM2": "TM shifted by 2"}
EMPTY_TEXT = {"no storage": "No intra-day\nstorage in\noriginal case\nstudy", "missing": "not yet\nextracted"}
NO_VIOLATION_TEXT = {(RTS, "ramp_up"): "No violations\n(ramping\nlimits are\ngenerous)",  # RampUp, RampDw >= Pmax - Pmin
                     (RTS, "ramp_down"): "No violations\n(ramping\nlimits are\ngenerous)"}  # for all 73 units


def violation_instances(rp):
    """One row per violating (boundary day >= 1, unit, check) and run: logic from the stored table (flag), ramping and
    rounded min up/down from the extraction (% Pmax / hours), storage from the storage-level pairs."""
    rows = []
    for d in rp:
        m = {k: d["meta"][k] for k in ("case", "tm", "clusters", "sd", "method")}
        st = d["viol"]
        st = st[st["day"] >= 1] if st is not None and len(st) else pd.DataFrame(columns=["day", "g", "check", "max_residual"])
        p = st[st["check"] == "logic"]
        rows.append(pd.DataFrame({"day": p["day"], "g": p["g"], "check": "logic", "residual": p["max_residual"].astype(float), "unit": "flag"}).assign(**m))
        ph = d["phys"]
        ph = ph[ph["day"] >= 1]
        for check in ("ramp_up", "ramp_down", "min_up_rounded", "min_down_rounded"):
            p = ph[ph["check"] == check]
            rows.append(pd.DataFrame({"day": p["day"], "g": p["g"], "check": check, "residual": p["max_residual_phys"],
                                      "unit": "h" if "min_" in check else "% Pmax"}).assign(**m))
    st, state = storage_pairs(rp)
    if len(st):
        v = st[st["violation"]]
        rows.append(pd.DataFrame({"day": v["day"].to_numpy(), "g": v["u"].to_numpy(), "check": "storage",
                                  "residual": v["deviation_pct"].to_numpy(), "unit": "% max 1-h change",
                                  **{k: v[k].to_numpy() for k in ("case", "tm", "clusters", "sd", "method")}}))
    return pd.concat(rows, ignore_index=True), state


def _count(n):
    return "none" if n == 0 else (f"{n / 1000:.0f}k" if n >= 9950 else (f"{n / 1000:.1f}k" if n >= 1000 else f"{n}"))


def _panel(ax, cell, groups, width, empty_text, fs):
    """Boxes (strip plot below 30 values) for `groups` = [(position, method, values)], count above each ("none" if 0).
    A panel without any value shows only `empty_text`."""
    boxes(ax, [g[2] for g in groups], [g[0] for g in groups], [COLOR[g[1]] for g in groups], width=width)
    for i_g, (pos, m, vals) in enumerate([] if cell.empty else groups):
        n = int(len(vals))
        y = 1.01 if i_g % 3 != 1 else 1.10  # middle label raised, no overlap
        ax.text(pos, y, _count(n), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=fs,
                color=COLOR[m] if n else "gray", rotation=0, clip_on=False)
    if cell.empty:
        ax.text(0.5, 0.5, empty_text, ha="center", va="center", transform=ax.transAxes, fontsize=fs, color="gray")
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e5e4e0", lw=0.5)


def _magnitudes(inst, state, name, cases, skip_checks=(), width=WIDTH_IN, fs=FS, row_h=1.45):
    """One row per check, one column per (case, TM); same y-axis within each (check, case) group of TM columns."""
    import matplotlib.pyplot as plt
    with plt.rc_context({k: fs for k in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize",
                                         "ytick.labelsize", "legend.fontsize")}):
        checks = [c for c in CHECKS if c not in skip_checks]
        cols = [(c, t) for c in cases for t in TMS]
        nt = len(TMS)
        head = 0.75 if len(cases) > 1 else 0.45  # inches for the case / TM headers
        fig, axes = plt.subplots(len(checks), len(cols), figsize=(width, head + 0.35 + row_h * len(checks)), squeeze=False)
        for i, check in enumerate(checks):
            for j, (case, tm) in enumerate(cols):
                ax = axes[i, j]
                cell = inst[(inst["case"] == case) & (inst["tm"] == tm) & (inst["check"] == check)]
                groups = [(k, m, cell.loc[cell["method"] == m, "residual"].to_numpy()) for k, m in enumerate(METHODS)]
                empty = EMPTY_TEXT.get(state.get(case), "none") if check == "storage" else NO_VIOLATION_TEXT.get((case, check), "none")
                _panel(ax, cell, groups, 0.6, empty, fs)
                ax.set_xlim(-0.6, 2.6)
                ax.set_xticks([])
                if i == 0:
                    ax.set_title(TM_COL[tm], pad=20)
                if j == 0:
                    ax.set_ylabel(CHECK_ROW[check])
        for i in range(len(checks)):
            for k in range(len(cases)):
                grp = axes[i, nt * k:nt * k + nt]
                top = max(a.get_ylim()[1] for a in grp)
                for n, a in enumerate(grp):
                    a.set_ylim(0, top)
                    if n:
                        a.tick_params(axis="y", labelleft=False)
        fig.legend(handles=method_handles(), loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.003))
        fig.tight_layout(rect=(0, 0.235 / fig.get_figheight(), 1, 1 - (head - 0.45) / fig.get_figheight()), h_pad=1.6, w_pad=0.4)
        fig.align_ylabels(axes[:, 0])
        if len(cases) > 1:  # case header centred over its TM columns, with a rule below it
            y = 1 - 0.2 / fig.get_figheight()
            for k, case in enumerate(cases):
                l, r = axes[0, nt * k].get_position().x0, axes[0, nt * k + nt - 1].get_position().x1
                fig.text((l + r) / 2, y, case_label(case), ha="center", va="center", fontweight="bold")
                fig.add_artist(plt.Line2D([l, r], [y - 0.13 / fig.get_figheight()] * 2, color="black", lw=0.6))
        save(fig, name, inst[inst["case"].isin(cases) & inst["check"].isin(checks)])


def fig_violation_magnitudes(data, rp):
    """Fig. 10 (RTS-GMLC, without the empty ramping rows, \\columnwidth) and the response's version with both case studies."""
    inst, state = violation_instances(rp)
    _magnitudes(inst, state, "fig_violation_magnitudes_rows_RTS-GMLC_NREL-118", [RTS, NREL])
    _magnitudes(inst, state, "fig_violation_magnitudes_rows", [RTS], skip_checks=("ramp_up", "ramp_down"),
                width=COLUMN_IN, fs=FS_COLUMN, row_h=1.0)


def fig_fractional_histogram(data, rp):
    """Fig. 11: histogram of the fractional commitment / start-up / shutdown values of Markov (\\columnwidth), one row
    per case study, pooled over the TMs; annotation = share of all values and count."""
    import matplotlib.pyplot as plt
    variables = [("vCommit", "Commitment"), ("vStartup", "Start-up"), ("vShutdown", "Shutdown")]
    cases, fs = [RTS, NREL], FS_COLUMN
    with plt.rc_context({k: fs for k in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize",
                                         "ytick.labelsize", "legend.fontsize")}):
        mk = [d for d in rp if d["meta"]["method"] == "Markov"]
        vals = pd.concat([d["nonbinary"].assign(case=d["meta"]["case"], tm=d["meta"]["tm"]) for d in mk
                          if d["nonbinary"] is not None and len(d["nonbinary"])], ignore_index=True)
        totals = pd.DataFrame([{"case": d["meta"]["case"], "tm": d["meta"]["tm"], **{v: d["meta"][f"nb_{v}_values"] for v, _ in variables}} for d in mk])
        bins = np.linspace(0, 1, 21)
        fig, axes = plt.subplots(len(cases), 3, figsize=(COLUMN_IN, 1.6 * len(cases)), sharex=True, sharey=True, squeeze=False)
        out = []
        for i, case in enumerate(cases):
            for j, (var, lab) in enumerate(variables):
                ax = axes[i, j]
                v = vals[(vals["case"] == case) & vals["tm"].isin(TMS) & (vals["var"] == var)]
                n_all = totals.loc[(totals["case"] == case) & totals["tm"].isin(TMS), var].sum()
                if len(v):
                    h, _ = np.histogram(v["value"], bins=bins)
                    ax.bar(bins[:-1], 100 * h / len(v), width=0.05, align="edge", color=COLOR["Markov"], alpha=0.8, edgecolor="white", lw=0.3)
                    ax.text(0.5, 0.97, f"{100 * len(v) / n_all:.2f} %\nn = {len(v):,}", transform=ax.transAxes, ha="center", va="top", fontsize=fs)
                else:
                    h = np.zeros(len(bins) - 1, dtype=int)
                    ax.text(0.5, 0.5, "no fractional values", transform=ax.transAxes, ha="center", va="center", fontsize=fs, color="gray")
                out += [{"case": case, "horizon": HORIZON[case], "var": var, "bin_lo": lo, "bin_hi": lo + 0.05, "count": c,
                         "share_pct": 100 * c / len(v) if len(v) else 0.0, "n_fractional": len(v), "n_all_values": int(n_all)}
                        for lo, c in zip(bins[:-1], h)]
                ax.grid(axis="y", color="#e5e4e0", lw=0.5)
                if i == 0:
                    ax.set_title(lab)
                if j == 0:
                    ax.set_ylabel(f"{case_label(case)}\n% of fractional values")
                if i == len(cases) - 1:
                    ax.set_xlabel("value")
                ax.set_xticks([0, 0.5, 1])
        top = max(a.get_ylim()[1] for a in axes.flat)
        axes[0, 0].set_ylim(0, top * 1.4)  # room for the annotation (shared y)
        fig.tight_layout()
        save(fig, "fig_fractional_histogram", pd.DataFrame(out))


# ----------------------------------------------------------------------------------------------------------------------
# Scalability (Fig. 12): model size, memory and work units of the operational runs over the number of RPs
# ----------------------------------------------------------------------------------------------------------------------

SCALABILITY_COLS = [("num_constrs", "Constraints\n[million]", False), ("num_nonzeros", "Nonzeros\n[million]", True),
                    ("tm_nonzero", "Nonzero TM\nentries", False), ("solver_max_mem_gb", "Peak solver\nmemory [GB]", True),
                    ("work_units", "Work\nunits", True)]


def fig_scalability(data):
    """Fig. 12: per case, method and number of RPs the median and range (min-max) over the demand levels of the optimal
    operational runs (original TM)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    cases = [RTS, NREL]
    runs = pd.concat([data.sel(c, tms=["original"], kind="operational", gap=True).drop_duplicates(KEYS + ["method"]) for c in cases],
                     ignore_index=True)
    agg = []
    fig, axes = plt.subplots(len(cases), len(SCALABILITY_COLS), figsize=(WIDTH_IN, 0.8 + 2.15 * len(cases)), squeeze=False)
    for i, case in enumerate(cases):
        for j, (col, title, log) in enumerate(SCALABILITY_COLS):
            ax = axes[i, j]
            for m in METHODS + ["Truth"]:
                if m == "Truth" and col == "tm_nonzero":
                    continue
                g = runs[(runs["case"] == case) & (runs["method"] == m)].groupby("clusters")[col].agg(["median", "min", "max", "size"]).dropna()
                if g.empty:
                    continue
                agg.append(g.reset_index().assign(case=case, method=m, metric=col))
                g = g[["median", "min", "max"]] / (1e6 if col in ("num_constrs", "num_nonzeros") else 1)
                x = [XPOS[c] for c in g.index]
                ax.plot(x, g["median"], color=COLOR[m], ls="--" if m == "Truth" else "-", lw=1.1,
                        marker=None if m == "Truth" else "o", ms=2.5)
                ax.fill_between(x, g["min"], g["max"], color=COLOR[m], alpha=0.15, lw=0)
            if col == "tm_nonzero":
                ax.plot(range(len(CLUSTERS)), np.array(CLUSTERS) ** 2, color="lightgray", lw=0.8, zorder=0)
            if log:
                ax.set_yscale("log")
                if col != "work_units":  # work units span 1-1e5: keep 10^n labels
                    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            cat_xaxis(ax)
            ax.tick_params(axis="x", pad=2)
            ax.set_xlim(-0.35, len(CLUSTERS) - 0.65)
            ax.grid(color="#e5e4e0", lw=0.5)
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel(case_label(case))
    fig.supxlabel("Number of RPs", fontsize=FS, y=0.075)
    fig.legend(handles=method_handles(truth=True) + [Line2D([], [], color="lightgray", label="RPs² (full TM)")],
               loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.42 / fig.get_figheight(), 1, 1), h_pad=1.0, w_pad=0.4)
    save(fig, "fig_scalability", pd.concat(agg, ignore_index=True))


# ----------------------------------------------------------------------------------------------------------------------
# Response: investment regret with the randomized TM, error decomposition
# ----------------------------------------------------------------------------------------------------------------------

def fig_invest_regret_perturbed(data):
    """Response: invest-regret run - Reference main [million EUR] of RTS-GMLC at 100 % demand, original vs randomized TM,
    drawn with EvaluateMarkov's boxplot (red band = MIP gap x objective)."""
    r = data.runs[RTS]
    r = r[(r["case"] == RTS) & r["tm"].isin(["original", PERTURBED]) & np.isclose(r["sd"], 1.0) & gap_ok(r) & r["optimal"]
          & ~r["original_ref"] & (r["kind"] == "invest_regret")]
    rec = r.drop(columns=["cache"]).to_dict("records")
    for e in rec:  # EvaluateMarkov expects None for unset values (markov_runs.csv has NaN)
        for k, v in e.items():
            if isinstance(v, float) and np.isnan(v):
                e[k] = None
        e["perturb_tm"] = None if e.get("perturb_tm") is None else float(e["perturb_tm"])
        e["shift_tm"] = None
    titles = {None: f"{RTS} (full year)\noriginal TM", 1.0: f"{RTS} (full year)\nrandomized TM"}
    label = em._tm_label
    em._tm_label = lambda s, p, base_label="": titles[None if em._tm_value(p) is None else 1.0]
    try:
        boxes_ = em.build_regret_boxes(rec, "invest_regret", "absolute", METHODS)
        rows = [{"tm": titles[key[1]].split("\n")[1], "method": edge, "regret_meur": v}
                for key, per_edge in boxes_.items() for edge, vals in per_edge.items() for v in vals]
        pd.DataFrame(rows).to_csv(OUT / "fig_invest_regret_perturbed.csv", index=False)
        em.make_boxplot_figure(boxes_, "", "Investment regret [million EUR]", str(OUT / "fig_invest_regret_perturbed.pdf"), True,
                               METHODS, ref_line=0, tight_y=True, gap_band=em.invest_regret_gap_band(rec, "absolute", METHODS))
    finally:
        em._tm_label = label
    print("wrote fig_invest_regret_perturbed")


def fig_error_decomposition(data):
    """Response: error of the RP models vs the original (unclustered) full-year model of RTS-GMLC, split into the
    clustering error (Reference-Case on the original data vs TruthOriginal) and the edge-handling error (rest), median
    over the demand levels; investment of each model fixed in the original model (-original-invest-regret runs)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    runs = data.runs[RTS]
    runs = runs[gap_ok(runs)]
    key = ["case", "tm", "clusters", "sd", "kind", "original_ref", "method"]
    runs = runs[~(runs["optimal"] & runs.duplicated(key) & runs["clusters"].notna())]  # first of each (other parameters differ)
    runs = runs[runs["optimal"] & ~runs["tm"].str.contains("perturb")]
    to = runs[(runs["method"] == "TruthOriginal")].drop_duplicates(["case", "sd"]).set_index(["case", "sd"])
    oir = runs[(runs["kind"] == "invest_regret") & runs["original_ref"] & (runs["tm"] == "original") & runs["clusters"].notna()]
    metrics = [("Objective", "Objective / invest-regret [%]"), ("operating_cost", "Operating cost [%]"), ("vStartup", "Start-ups [%]")]
    rows = []
    for (case, sd, n), g in oir.groupby(["case", "sd", "clusters"]):
        if (case, sd) not in to.index:
            continue
        ref = to.loc[(case, sd)]
        by = g.drop_duplicates("method").set_index("method")
        for col, _ in metrics:
            if col not in by or pd.isna(ref.get(col)) or not ref[col]:
                continue
            clus = 100 * (by[col]["Truth"] - ref[col]) / abs(ref[col]) if "Truth" in by.index else np.nan
            for m in [m for m in METHODS if m in by.index]:
                total = 100 * (by[col][m] - ref[col]) / abs(ref[col])
                rows.append({"case": case, "sd": sd, "clusters": int(n), "method": m, "metric": col,
                             "clustering_error_pct": clus, "edge_error_pct": total - clus, "total_error_pct": total})
    df = pd.DataFrame(rows)
    agg = df.groupby(["case", "clusters", "method", "metric"])[["clustering_error_pct", "edge_error_pct", "total_error_pct"]].median().reset_index()
    fig, axes = plt.subplots(1, len(metrics), figsize=(WIDTH_R10_IN, 2.4 + 0.5), squeeze=False)
    for j, (col, title) in enumerate(metrics):
        ax = axes[0, j]
        a = agg[(agg["case"] == RTS) & (agg["metric"] == col)]
        for k, m in enumerate(METHODS):
            p = a[a["method"] == m]
            x = np.array([XPOS[int(c)] for c in p["clusters"]]) + (k - 1) * 0.27
            c = p["clustering_error_pct"].fillna(0).to_numpy()
            ax.bar(x, c, width=0.25, color="#bbbbbb", edgecolor="#777777", lw=0.3, hatch="///")
            ax.bar(x, p["edge_error_pct"], bottom=c, width=0.25, color=COLOR[m], alpha=0.85)
            ax.scatter(x, p["total_error_pct"], s=4, color="k", zorder=3)
        ax.axhline(0, color="gray", lw=0.5)
        cat_xaxis(ax)
        ax.grid(axis="y", color="#e5e4e0", lw=0.5)
        ax.set_title(title)
        if j == 0:
            ax.set_ylabel(f"{RTS}\nvs. original model")
        ax.set_xlabel("Number of RPs")
    h = [Patch(facecolor="#bbbbbb", edgecolor="#777777", hatch="///", label="clustering error (reference vs original)")] + method_handles() + \
        [Line2D([], [], marker="o", ls="", color="k", ms=2, label="median total")]
    height = fig.get_size_inches()[1]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.tight_layout(rect=(0, 0.55 / height, 1, 1))  # about 0.55 in for the two legend rows
    save(fig, "fig_error_decomposition", agg[agg["case"] == RTS], tight=True)


# ----------------------------------------------------------------------------------------------------------------------
# Illustrative case (Fig. 4): solved on the fly
# ----------------------------------------------------------------------------------------------------------------------

def fig_illustrative(_data):
    """Fig. 4: commitment of the first 144 hours of data/markov (one bus, one thermal generator, six consecutive days, each
    its own RP) for all edge handlings; also prints the values of Table 2. The generator exists in the data, so the run
    uses no --no-investment (it would add its investment cost to every objective)."""
    import matplotlib
    work = OUT / "illustrative"  # Markov.py writes into the cwd and needs a relative data path
    (work / "data").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work / "data" / "markov", ignore_errors=True)
    shutil.copytree(ROOT / "data" / "markov", work / "data" / "markov")
    cwd = os.getcwd()
    os.chdir(work)
    try:
        import Markov
        import CaseStudy as CaseStudyModule
        # Power_Demand.xlsx is formula-based: one cell evaluates to -5.1e-13, which CaseStudy's negative-demand check
        # rejects -> values within 1e-9 of zero are set to 0 first. data/markov has no VRES units.
        for cls in {Markov.CaseStudy, CaseStudyModule.CaseStudy}:
            orig_check = cls.check_negative_demands_dPower_Demand

            def check(self, _orig=orig_check):
                v = self.dPower_Demand["value"]
                self.dPower_Demand.loc[(v < 0) & (v > -1e-9), "value"] = 0.0
                return _orig(self)

            cls.check_negative_demands_dPower_Demand = check
        orig_drop = Markov._drop_zero_capacity_vres
        Markov._drop_zero_capacity_vres = lambda cs: None if getattr(cs, "dPower_VRES", None) is None else orig_drop(cs)
        Markov.main(
            caseStudyFolder="data/markov", debug=True, no_sqlite=False, calculate_regret=False, relax_percentage=0,
            skip_truth=False, clusters="1", cluster_stepsize=1, cluster_steps=0, filter_zone=None, limitK=None, shift=0,
            stretch_demand=1.0, scale_vres=1.0, scale_invest_cost=1.0, thermal_invest_only=False, merge_generators=False,
            reuse_inputfiles=False, enable_strict_markov=False, invest_regret=False, no_investment=False, operational=False,
            operational_regret=False, no_overwrite=False, rmip=False, no_crossover=False, force_barrier=False, mip_gap=None,
            work_limit=None, node_file_start=None, node_file_dir=None, threads=None, network=None, commit_consumption=1.0,
            startup_consumption=1.0, shift_tm=None, perturb_tm=None, prepare_only=False, original_reference=False,
            original_reference_only=False, task=None, edge=None, output_dir=None)
        edges = ["Truth", "NoEnf", "Cyclic", "Markov"]
        files = [f"MK-datadata_markov-{e}.sqlite" for e in edges]
        vals = {}
        for e, f in zip(edges, files):  # Table 2: objective, start-ups, shutdowns
            with sqlite3.connect(f) as c:
                vals[e] = [c.execute(f'select {q}("values") from {t}').fetchone()[0]
                           for q, t in (("", "Objective"), ("sum", "vStartup"), ("sum", "vShutdown"))]
        ref = vals["Truth"][0]
        for e, (obj, su, sd) in vals.items():
            rel = "" if e == "Truth" else f"  objective {100 * (obj - ref) / ref:+.1f}%"
            print(f"  {e:7s} objective {obj:9.2f} M EUR  start-ups {su:.2f}  shutdowns {sd:.2f}{rel}")
        with matplotlib.style.context("default"):
            em.plot_unit_commitment(files, edges, "data/markov", number_of_hours=144, start_hour=1, no_show=True)
    finally:
        os.chdir(cwd)
    shutil.copyfile(work / "MK-datadata_markov-unit_commitment.pdf", OUT / "fig_illustrative_unit_commitment.pdf")
    print("wrote fig_illustrative_unit_commitment")


# ----------------------------------------------------------------------------------------------------------------------

FIGURES = {  # name -> (function, needs the extracted per-run data of the main runs)
    "fig_illustrative_unit_commitment": (fig_illustrative, False),
    "fig_tm_RTS-GMLC_7RPs": (fig_tm, False),
    "fig_shutdown_deviation_operational": (fig_shutdown_deviation, False),
    "fig_operational_metrics": (fig_operational_metrics, False),
    "fig_invest_regret": (fig_invest_regret, False),
    "fig_constraint_violation_by_rps_markovRounded": (fig_constraint_violation, True),
    "fig_violation_magnitudes_rows": (fig_violation_magnitudes, True),
    "fig_fractional_histogram": (fig_fractional_histogram, True),
    "fig_scalability": (fig_scalability, False),
    "rts_nrel_results_table": (table3, False),
    "fig_error_decomposition": (fig_error_decomposition, False),
    "fig_operational_metrics_perturbed": (fig_operational_metrics_perturbed, False),
    "fig_invest_regret_perturbed": (fig_invest_regret_perturbed, False),
    "fig_transition_matrix_perturbed": (fig_transition_matrix_perturbed, False),
}


def cmd_figures(args):
    global OUT
    OUT = Path(args.output_dir).resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    data = Data(args.rts, args.nrel)
    wanted = [w.strip() for w in args.only.split(",")] if args.only else list(FIGURES)
    unknown = [w for w in wanted if w not in FIGURES]
    if unknown:
        sys.exit(f"Unknown figure(s) {unknown}; choose from {list(FIGURES)}")
    rp = None
    for name in wanted:
        fn, needs_rp = FIGURES[name]
        if needs_rp:
            if rp is None:
                rp = rp_data(pd.concat([data.sel(c, kind="main", optimal=False) for c in (RTS, NREL)], ignore_index=True))
            fn(data, rp)
        else:
            fn(data)
    print(f"done - outputs in {OUT}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n\n", 1)[1],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    e = sub.add_parser("extract", help="run table + per-run data of the figures, from the MK-*.sqlite result files")
    e.add_argument("folders", nargs="+", help="folders with MK-*.sqlite files (e.g. . = the repo root, where Markov.py writes them)")
    e.add_argument("--dataset", help="only result files of this dataset, e.g. RTS-GMLC or NREL-118")
    e.add_argument("--output-dir", required=True, help="extraction folder (markov_runs.csv + _cache/)")
    e.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 4), help="max. processes (default: min(32, cores))")
    f = sub.add_parser("figures", help="all figures and Table 3, from the two extraction folders")
    f.add_argument("--rts", required=True, help="extraction folder of the RTS-GMLC experiment")
    f.add_argument("--nrel", required=True, help="extraction folder of the NREL-118 experiment")
    f.add_argument("--output-dir", default="results/paper", help="output folder (default: results/paper)")
    f.add_argument("--only", help=f"comma-separated subset of: {', '.join(FIGURES)}")
    args = p.parse_args()
    cmd_extract(args) if args.command == "extract" else cmd_figures(args)


if __name__ == "__main__":
    main()
