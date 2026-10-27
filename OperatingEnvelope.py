"""
Operating envelopes for LEGO case studies.

For every selected node, the upper and lower operating envelope are computed: the largest additional injection
(positive) and withdrawal (negative) at the node that the network can accommodate in each timestep. The dispatch of
the solved base case stays fixed and a single balancing hub absorbs the additional power; all other hubs keep their
profiles. Bookings (firm power booked at a node) are in use while the envelopes are computed: their injection for the
upper envelopes, their withdrawal for the lower ones. A booking for a unit of the case study (generator, storage unit or
import/export hub) replaces the dispatch of that unit in the base case, the base case itself stays unchanged. Only the
DC power flow is supported (no SOCP).

Settings (YAML), output files, status file and exit codes follow the contract of the Operating-Envelope-Dashboard
(schema version SCHEMA_VERSION), see OperatingEnvelope.md.

Usage:
    python OperatingEnvelope.py --config settings.yml [--output folder] [--validate]
"""
import argparse
import copy
import dataclasses
import datetime
import json
import logging
import multiprocessing
import os
import pickle
import queue
import re
import sqlite3
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pyomo.environ as pyo
import yaml
from pyomo.core import TransformationFactory
from pyomo.util.infeasible import log_infeasible_constraints

from InOutModule import SQLiteWriter
from InOutModule.CaseStudy import CaseStudy
from InOutModule.printer import Printer
from LEGO.LEGO import LEGO

printer = Printer.getInstance()

SCHEMA_VERSION = 1
MODEL_DEFAULTS_FILE = "OperatingEnvelope.yml"  # Optional per-case-study defaults, located in the case study folder
DEFAULT_SETTINGS = {
    "schema_version": SCHEMA_VERSION,
    "case_study": None,
    "output_dir": None,
    "nodes": {"mode": "single", "list": []},
    "balancing": {"hub": None, "p_min": None, "p_max": None},
    "time": {"k_start": None, "k_end": None},
    "envelope": {"method": "individual", "curtailment_cost": 0.5},
    "network": {"max_line_loading": 1.0},
    "parallel": {"cores": 1},
    "bookings": [],
    "solver": {"name": None, "options": {}},
    "output": {"line_flows": "limiting", "base_sqlite": False},
}
BOOKING_KEYS = ("name", "node", "unit", "p_min", "p_max", "k_start", "k_end")  # Entries of 'bookings'; p_min, p_max default to 0, the rest to null
NODE_MODES = ("single", "list", "all", "zoi")
ENVELOPE_METHODS = ("individual", "joint")
LINE_FLOW_OPTIONS = ("all", "limiting", "none")
BOUNDS = ("max", "min")  # Upper envelope (max. injection) first, then lower envelope (max. withdrawal)
EXIT_CODES = {
    "INTERNAL": 1,
    "SETTINGS_ERROR": 2,
    "DATA_ERROR": 2,
    "INFEASIBLE": 3,
    "UNBOUNDED": 3,
    "TIME_LIMIT": 3,
    "SOLVER_NOT_AVAILABLE": 4,
    "LICENSE_ERROR": 4,
    "CANCELLED": 5,
}
LIMIT_TOLERANCE = 1e-4  # Relative tolerance for a line (or the balancing hub) to count as being at its limit
NETWORK_STATE_VARIABLES = ("vLineP", "vTheta", "vLineOverload")  # Stay free in the envelope model, everything else is fixed to the base case


class EnvelopeError(Exception):
    """Error with a contract error code, reported in status.json and mapped to the exit code."""

    def __init__(self, code: str, message: str, details: dict = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}

    @property
    def exit_code(self) -> int:
        return EXIT_CODES[self.code]

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "details": self.details}


########################################################################################################################
# Settings
########################################################################################################################

def deep_merge(base: dict, override: dict) -> dict:
    """Returns a copy of base with override merged into it (nested dicts are merged, all other values replaced)."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def merge_settings(*layers: dict) -> dict:
    """Merges settings layers on top of DEFAULT_SETTINGS, later layers win."""
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    for layer in layers:
        settings = deep_merge(settings, layer)
    return settings


def check_settings(settings: dict) -> dict:
    """Checks structure and types of (merged) settings without looking at the case study; raises SETTINGS_ERROR."""
    errors = []

    def check_keys(section_name: str, section, allowed) -> bool:
        if not isinstance(section, dict):
            errors.append(f"{section_name}: must be a mapping")
            return False
        for unknown in sorted(set(section) - set(allowed)):
            errors.append(f"{section_name}.{unknown}: unknown setting" if section_name else f"{unknown}: unknown setting")
        return True

    def is_number(value) -> bool:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    if check_keys("", settings, DEFAULT_SETTINGS):
        if settings.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"schema_version: must be {SCHEMA_VERSION}, got {settings.get('schema_version')!r}")
        if not isinstance(settings.get("case_study"), str) or not settings["case_study"]:
            errors.append("case_study: required")
        if settings.get("output_dir") is not None and not isinstance(settings["output_dir"], str):
            errors.append("output_dir: must be a path or null")

        nodes = settings.get("nodes")
        if check_keys("nodes", nodes, DEFAULT_SETTINGS["nodes"]):
            if nodes.get("mode") not in NODE_MODES:
                errors.append(f"nodes.mode: must be one of {', '.join(NODE_MODES)}")
            node_list = nodes.get("list")
            if not isinstance(node_list, list) or not all(isinstance(node, str) for node in node_list):
                errors.append("nodes.list: must be a list of node names")
            elif nodes.get("mode") == "single" and len(node_list) != 1:
                errors.append("nodes.list: mode 'single' requires exactly one node")
            elif nodes.get("mode") == "list" and len(node_list) == 0:
                errors.append("nodes.list: mode 'list' requires at least one node")

        balancing = settings.get("balancing")
        if check_keys("balancing", balancing, DEFAULT_SETTINGS["balancing"]):
            if not isinstance(balancing.get("hub"), str) or not balancing["hub"]:
                errors.append("balancing.hub: required")
            for key in ("p_min", "p_max"):
                if balancing.get(key) is not None and not is_number(balancing[key]):
                    errors.append(f"balancing.{key}: must be a number (MW) or null")
            if is_number(balancing.get("p_min")) and is_number(balancing.get("p_max")) and balancing["p_min"] > balancing["p_max"]:
                errors.append("balancing: p_min must not be greater than p_max")

        time_window = settings.get("time")
        if check_keys("time", time_window, DEFAULT_SETTINGS["time"]):
            k_start, k_end = time_window.get("k_start"), time_window.get("k_end")
            if (k_start is None) != (k_end is None):
                errors.append("time: k_start and k_end must either both be set or both be null")
            elif k_start is not None and not (isinstance(k_start, str) and isinstance(k_end, str)):
                errors.append("time: k_start and k_end must be timestep names such as k0001")

        envelope = settings.get("envelope")
        if check_keys("envelope", envelope, DEFAULT_SETTINGS["envelope"]):
            if envelope.get("method") not in ENVELOPE_METHODS:
                errors.append(f"envelope.method: must be one of {', '.join(ENVELOPE_METHODS)}")
            if not is_number(envelope.get("curtailment_cost")) or envelope["curtailment_cost"] <= 0:
                errors.append("envelope.curtailment_cost: must be a number greater than 0")

        network = settings.get("network")
        if check_keys("network", network, DEFAULT_SETTINGS["network"]):
            if not is_number(network.get("max_line_loading")) or not 0 < network["max_line_loading"] <= 1:
                errors.append("network.max_line_loading: must be a number greater than 0 and at most 1")

        parallel = settings.get("parallel")
        if check_keys("parallel", parallel, DEFAULT_SETTINGS["parallel"]):
            cores = parallel.get("cores")
            if not isinstance(cores, int) or isinstance(cores, bool) or cores < 1:
                errors.append("parallel.cores: must be an integer of at least 1")

        bookings = settings.get("bookings")
        if not isinstance(bookings, list):
            errors.append("bookings: must be a list")
        else:
            units = {}  # Unit -> {index: (k_start, k_end)} of the bookings for it
            for index, booking in enumerate(bookings):
                name = f"bookings[{index}]"
                if not check_keys(name, booking, BOOKING_KEYS):
                    continue
                if not isinstance(booking.get("node"), str) or not booking["node"]:
                    errors.append(f"{name}.node: required")
                if booking.get("name") is not None and not isinstance(booking["name"], str):
                    errors.append(f"{name}.name: must be a text or null")
                if booking.get("unit") is not None and (not isinstance(booking["unit"], str) or not booking["unit"]):
                    errors.append(f"{name}.unit: must be the name of a generator, storage unit or hub, or null")
                p_min, p_max = booking.get("p_min", 0), booking.get("p_max", 0)
                if not is_number(p_max) or p_max < 0:
                    errors.append(f"{name}.p_max: must be a number of at least 0 (booked injection in MW)")
                if not is_number(p_min) or p_min > 0:
                    errors.append(f"{name}.p_min: must be a number of at most 0 (booked withdrawal in MW, negative)")
                if is_number(p_min) and is_number(p_max) and p_min == 0 and p_max == 0:
                    errors.append(f"{name}: p_min or p_max must not be 0")
                k_start, k_end = booking.get("k_start"), booking.get("k_end")
                if any(k is not None and not isinstance(k, str) for k in (k_start, k_end)):
                    errors.append(f"{name}: k_start and k_end must be timestep names such as k0001 or null")
                elif k_start is not None and k_end is not None and k_start > k_end:
                    errors.append(f"{name}: k_start must not be after k_end")
                elif isinstance(booking.get("unit"), str):
                    # A unit can be replaced by one booking at a time, otherwise its dispatch would be taken away twice
                    for other, (start, end) in units.get(booking["unit"], {}).items():
                        if (k_start is None or end is None or k_start <= end) and (start is None or k_end is None or start <= k_end):
                            errors.append(f"{name}: unit '{booking['unit']}' is already booked in bookings[{other}] at overlapping timesteps")
                            break
                    units.setdefault(booking["unit"], {})[index] = (k_start, k_end)

        solver = settings.get("solver")
        if check_keys("solver", solver, DEFAULT_SETTINGS["solver"]):
            if solver.get("name") is not None and not isinstance(solver["name"], str):
                errors.append("solver.name: must be a solver name or null")
            if not isinstance(solver.get("options"), dict):
                errors.append("solver.options: must be a mapping")

        output = settings.get("output")
        if check_keys("output", output, DEFAULT_SETTINGS["output"]):
            if output.get("line_flows") not in LINE_FLOW_OPTIONS:
                errors.append(f"output.line_flows: must be one of {', '.join(LINE_FLOW_OPTIONS)}")
            if not isinstance(output.get("base_sqlite"), bool):
                errors.append("output.base_sqlite: must be true or false")

    if errors:
        raise EnvelopeError("SETTINGS_ERROR", "Invalid settings: " + "; ".join(errors), {"errors": errors})
    return settings


def _read_yaml(path: Path) -> dict:
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise EnvelopeError("SETTINGS_ERROR", f"Could not read settings file '{path}': {e}")
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise EnvelopeError("SETTINGS_ERROR", f"Settings file '{path}' must contain a mapping")
    content.pop("run", None)  # Metadata block of a run.yml, ignored so that every run.yml can be reused as settings
    return content


def load_settings(config_path: str | Path) -> dict:
    """Reads a settings file, merges it with the defaults of its case study and checks the result."""
    config_path = Path(config_path).resolve()
    config = _read_yaml(config_path)
    if not isinstance(config.get("case_study"), str) or not config["case_study"]:
        raise EnvelopeError("SETTINGS_ERROR", "Invalid settings: case_study: required", {"errors": ["case_study: required"]})
    case_study_path = (config_path.parent / config["case_study"]).resolve()

    model_defaults = {}
    model_defaults_path = case_study_path / MODEL_DEFAULTS_FILE
    if model_defaults_path.is_file() and model_defaults_path != config_path:
        model_defaults = _read_yaml(model_defaults_path)
        model_defaults.pop("case_study", None)
        model_defaults.pop("output_dir", None)

    settings = merge_settings(model_defaults, config)
    settings["case_study"] = str(case_study_path)
    if isinstance(settings.get("output_dir"), str):
        settings["output_dir"] = str((config_path.parent / settings["output_dir"]).resolve())
    return check_settings(settings)


########################################################################################################################
# Case study and validation
########################################################################################################################

@dataclasses.dataclass
class Booking:
    """Booked power at a node: the upper envelopes are computed with the booked injection in use, the lower envelopes
    with the booked withdrawal (e.g. a power plant books p_max, a storage p_min and p_max). A booking for a unit of the
    case study replaces its dispatch of the base case, otherwise the booked power is additional to the base case."""
    name: str
    node: str
    p_min: float  # MW, withdrawal (<= 0)
    p_max: float  # MW, injection (>= 0)
    k_start: str | None = None  # Booked from this timestep on (None: from the start)
    k_end: str | None = None  # Up to and including this timestep (None: up to the end)
    unit: str | None = None  # Generator, storage unit or import/export hub at the node whose dispatch the booking replaces

    def active(self, k: str) -> bool:
        return (self.k_start is None or k >= self.k_start) and (self.k_end is None or k <= self.k_end)


def booked_power(bookings: list[Booking], timesteps: list[tuple[str, str]], dispatch: dict[str, np.ndarray] = None) -> dict[str, dict[str, np.ndarray]]:
    """Change of the injection by the bookings per node and bound compared to the base case (MW per timestep).

    'max' holds the booked injection, 'min' the booked withdrawal (negative). For a booking with a unit, its dispatch in
    the base case (dispatch: unit -> net output in MW per timestep) is taken away in both bounds while the booking is
    active: a power plant without booked withdrawal is off in the lower envelopes.
    """
    booked = {}
    for booking in bookings:
        values = booked.setdefault(booking.node, {bound: np.zeros(len(timesteps)) for bound in BOUNDS})
        active = np.array([booking.active(k) for _, k in timesteps], dtype=bool)
        replaced = 0.0 if booking.unit is None else dispatch[booking.unit][active]
        values["max"][active] += booking.p_max - replaced
        values["min"][active] += booking.p_min - replaced
    return booked


@dataclasses.dataclass
class EnvelopePlan:
    """Settings resolved against the case study."""
    nodes: list[str]
    hub: str
    hub_node: str
    p_min: float | None  # MW
    p_max: float | None  # MW
    test_run: bool
    bookings: list[Booking] = dataclasses.field(default_factory=list)


def load_case_study(settings: dict) -> CaseStudy:
    folder = Path(settings["case_study"])
    if not (folder / "Global_Parameters.xlsx").is_file():
        raise EnvelopeError("DATA_ERROR", f"'{folder}' is not a LEGO case study (Global_Parameters.xlsx missing)")
    try:
        cs = CaseStudy(str(folder) + os.sep)
    except Exception as e:
        raise EnvelopeError("DATA_ERROR", f"Could not load case study '{folder}': {e}")

    ks = sorted(cs.dPower_Demand.index.get_level_values("k").unique())
    for booking in settings["bookings"]:  # Checked before a test run limits the timesteps: a booking may lie outside its window
        unknown = [k for k in (booking.get("k_start"), booking.get("k_end")) if k is not None and k not in ks]
        if unknown:
            raise EnvelopeError("DATA_ERROR", f"Booking at node '{booking['node']}': unknown timestep(s) {', '.join(unknown)} (available: {ks[0]} to {ks[-1]})")

    k_start, k_end = settings["time"]["k_start"], settings["time"]["k_end"]
    if k_start is not None:
        unknown = [k for k in (k_start, k_end) if k not in ks]
        if unknown:
            raise EnvelopeError("DATA_ERROR", f"Unknown timestep(s) {', '.join(unknown)} (available: {ks[0]} to {ks[-1]})")
        if k_start > k_end:
            raise EnvelopeError("SETTINGS_ERROR", f"time: k_start ({k_start}) must not be after k_end ({k_end})")
        printer.information(f"Test run: limiting timesteps to {k_start} - {k_end}")
        cs.filter_timesteps(k_start, k_end, True, False)
    return cs


UNIT_TABLES = (("pEnableThermalGen", "dPower_ThermalGen", False), ("pEnableVRES", "dPower_VRES", False), ("pEnableStorage", "dPower_Storage", True))  # Module, table, storage


def case_study_units(cs: CaseStudy) -> dict[str, tuple[str, bool]]:
    """Units whose dispatch a booking can replace: unit -> (node, may book withdrawal).

    Generators and storage units of the enabled modules, and import/export hubs connected to a single node (e.g. a
    power plant given as a fixed import profile). Withdrawal can be booked for storage units and for hubs that export
    in some timestep.
    """
    units = {}
    for module, table, storage in UNIT_TABLES:
        if cs.dPower_Parameters[module]:
            units.update({str(unit): (str(node), storage) for unit, node in getattr(cs, table)["i"].items()})
    if cs.dPower_Parameters["pEnablePowerImportExport"]:
        for hub, profile in cs.dPower_ImportExport.groupby(level="hub"):
            nodes = profile.index.get_level_values("i").unique()
            if len(nodes) == 1:
                units.setdefault(str(hub), (str(nodes[0]), bool((profile["ImpExpMinimum"] < 0).any())))
    return units


def validate_against_case_study(settings: dict, cs: CaseStudy) -> EnvelopePlan:
    """Checks the settings against the case study and resolves the nodes to compute; raises DATA_ERROR."""
    if cs.dPower_Parameters["pEnableSOCP"]:
        raise EnvelopeError("DATA_ERROR", "Case study uses SOCP; operating envelopes support the DC power flow only")
    if not cs.dPower_Parameters["pEnablePowerImportExport"]:
        raise EnvelopeError("DATA_ERROR", "Import/export is disabled (pEnablePowerImportExport), but a balancing hub is required")
    if len(cs.dGlobal_Scenarios.index) > 1:
        raise EnvelopeError("DATA_ERROR", "Case study has several scenarios; operating envelopes support a single scenario only")

    if not any(cs.dPower_Parameters[module] for module in ("pEnableThermalGen", "pEnableVRES", "pEnableStorage")):
        # Without generation, the hubs are the only source: net exports cannot be supplied (vPNS only reduces demand)
        total_import = cs.dPower_ImportExport["ImpExpMaximum"].groupby(level=["rp", "k"]).sum() / cs.power_scaling_factor
        net_export = total_import[total_import < -1e-6]
        if not net_export.empty:
            rp, k = net_export.index[0]
            raise EnvelopeError("DATA_ERROR", f"In {len(net_export)} timestep(s) the hubs export more power in total than they import (first: {rp}/{k}, up to {-net_export.min():.1f} MW), "
                                              f"but no generation is enabled (pEnableThermalGen, pEnableVRES, pEnableStorage) - the base case would be infeasible",
                                {"timesteps": [f"{rp}/{k}" for rp, k in net_export.index[:20]]})

    connections = cs.dPower_ImportExport.reset_index()[["hub", "i"]].drop_duplicates()
    hub = settings["balancing"]["hub"]
    hub_nodes = connections.loc[connections["hub"] == hub, "i"].tolist()
    if not hub_nodes:
        raise EnvelopeError("DATA_ERROR", f"Balancing hub '{hub}' does not exist", {"hubs": sorted(connections["hub"].unique().tolist())})
    if len(hub_nodes) != 1:
        raise EnvelopeError("DATA_ERROR", f"Balancing hub '{hub}' must be connected to exactly one node (connected to {', '.join(hub_nodes)})")
    hub_node = hub_nodes[0]

    buses = cs.dPower_BusInfo.index.tolist()
    mode = settings["nodes"]["mode"]
    match mode:
        case "single" | "list":
            nodes = list(dict.fromkeys(settings["nodes"]["list"]))  # Remove duplicates, keep order
            unknown = [node for node in nodes if node not in buses]
            if unknown:
                raise EnvelopeError("DATA_ERROR", f"Unknown node(s): {', '.join(unknown)}")
            if hub_node in nodes:
                raise EnvelopeError("DATA_ERROR", f"Node '{hub_node}' connects the balancing hub '{hub}' and cannot have an envelope")
        case "all":
            nodes = [node for node in buses if node != hub_node]
        case "zoi":
            nodes = [node for node in cs.dPower_BusInfo.index[cs.dPower_BusInfo["zoi"] == 1] if node != hub_node]
            if not nodes:
                raise EnvelopeError("DATA_ERROR", "No node in the zone of interest (zoi = 1 in Power_BusInfo)")

    p_min, p_max = settings["balancing"]["p_min"], settings["balancing"]["p_max"]
    profile = cs.dPower_ImportExport.xs(hub, level="hub")[["ImpExpMinimum", "ImpExpMaximum"]] / cs.power_scaling_factor  # MW
    for limit, column, violated in ((p_min, "ImpExpMinimum", lambda values: values < p_min - 1e-9),
                                    (p_max, "ImpExpMaximum", lambda values: values > p_max + 1e-9)):
        if limit is None:
            continue
        violations = profile[column][violated(profile[column])]
        if not violations.empty:
            _, rp, k = violations.index[0]
            raise EnvelopeError("DATA_ERROR", f"Profile of balancing hub '{hub}' ({violations.iloc[0]:.3f} MW at {rp}/{k}) lies outside its limits [{p_min}, {p_max}] MW",
                                {"violations": int(len(violations))})

    bookings = [Booking(name=booking.get("name") or booking.get("unit") or booking["node"], node=booking["node"], p_min=float(booking.get("p_min", 0)), p_max=float(booking.get("p_max", 0)),
                        k_start=booking.get("k_start"), k_end=booking.get("k_end"), unit=booking.get("unit")) for booking in settings["bookings"]]
    unknown = sorted({booking.node for booking in bookings} - set(buses))
    if unknown:
        raise EnvelopeError("DATA_ERROR", f"Unknown node(s) in bookings: {', '.join(unknown)}")
    if any(booking.node == hub_node for booking in bookings):
        raise EnvelopeError("DATA_ERROR", f"Node '{hub_node}' connects the balancing hub '{hub}' and cannot have a booking (the hub would balance it on the spot)")
    units = case_study_units(cs)
    for booking in bookings:
        if booking.unit is None:
            continue
        if booking.unit not in units:
            raise EnvelopeError("DATA_ERROR", f"Booking '{booking.name}': unknown unit '{booking.unit}' (generators and storage units of the enabled modules, import/export hubs at a single node)")
        node, withdraws = units[booking.unit]
        if node != booking.node:
            raise EnvelopeError("DATA_ERROR", f"Booking '{booking.name}': unit '{booking.unit}' is at node '{node}', not at '{booking.node}'")
        if booking.p_min < 0 and not withdraws:
            raise EnvelopeError("DATA_ERROR", f"Booking '{booking.name}': unit '{booking.unit}' cannot book withdrawal (p_min), only storage units and hubs that export can")

    return EnvelopePlan(nodes=nodes, hub=hub, hub_node=hub_node, p_min=p_min, p_max=p_max, test_run=settings["time"]["k_start"] is not None, bookings=bookings)


def check_solver(solver_name: str) -> None:
    if solver_name.lower() in ("gurobi", "gurobi_persistent"):
        try:
            import gurobipy
        except ImportError:
            raise EnvelopeError("SOLVER_NOT_AVAILABLE", "Solver 'gurobi' is not installed (gurobipy missing)")
        try:
            gurobipy.Env().dispose()  # Fails without a valid license
        except gurobipy.GurobiError as e:
            raise EnvelopeError("LICENSE_ERROR", f"Gurobi cannot be used: {e}")
    elif not pyo.SolverFactory(solver_name).available(exception_flag=False):
        raise EnvelopeError("SOLVER_NOT_AVAILABLE", f"Solver '{solver_name}' is not available")


########################################################################################################################
# Base case
########################################################################################################################

def _infeasible_constraints(model: pyo.ConcreteModel, limit: int = 20) -> list[str]:
    messages = []

    class Collector(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    logger = logging.getLogger("pyomo.util.infeasible")
    handler, previous_level = Collector(), logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        log_infeasible_constraints(model, logger=logger, log_expression=False)
    except Exception as e:  # Values may be missing after an infeasible solve
        messages.append(f"Could not evaluate constraints: {e}")
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
    return messages[:limit]


def solve_base_case(cs: CaseStudy, solver_name: str, solver_options: dict) -> pyo.ConcreteModel:
    lego = LEGO(cs)
    model, timing = lego.build_model()
    printer.information(f"Building base case took {timing:.1f} seconds")
    results, timing, objective_value = lego.solve_model(solver_name=solver_name, solver_options=solver_options)
    printer.information(f"Solving base case took {timing:.1f} seconds")

    condition = results.solver.termination_condition
    match condition:
        case pyo.TerminationCondition.optimal:
            printer.success(f"Base case optimal, objective {objective_value:.4f}")
            return model
        case pyo.TerminationCondition.infeasible | pyo.TerminationCondition.infeasibleOrUnbounded:
            raise EnvelopeError("INFEASIBLE", f"Base case is infeasible (solver: {condition})", {"constraints": _infeasible_constraints(model)})
        case pyo.TerminationCondition.unbounded:
            raise EnvelopeError("UNBOUNDED", "Base case is unbounded")
        case pyo.TerminationCondition.maxTimeLimit:
            raise EnvelopeError("TIME_LIMIT", "Base case reached the time limit without an optimal solution")
        case _:
            raise EnvelopeError("INTERNAL", f"Base case terminated with condition '{condition}'")


@dataclasses.dataclass
class BaseCase:
    """Values of the solved base case needed for the envelopes (power in MW)."""
    timesteps: list[tuple[str, str]]
    lines: list[tuple[str, str, str]]  # Lines in operation (existing lines and candidate lines with investment)
    pmax: np.ndarray  # Capacity per line: pPmax, for candidate lines times their (possibly relaxed) investment
    line_flows: np.ndarray  # Lines x timesteps
    nodes: dict[str, dict[str, np.ndarray]]  # Node -> NODE_SERIES (each per timestep)
    units: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)  # Unit replaced by a booking -> net output (generation minus charging, import of a hub) per timestep


NODE_SERIES = ("p_base", "demand", "pns", "eps", "imp_exp", "generation", "storage")  # Columns of base_node after the key


def collect_base_case(model: pyo.ConcreteModel, scale: float, units: list[str] = ()) -> BaseCase:
    """Values of the solved base case; units: units replaced by bookings, whose dispatch is needed as well."""
    timesteps = [(rp, k) for rp in model.rp for k in model.k]
    lines, capacity = [], []
    for line in model.la:
        share = 1.0 if line in model.le else pyo.value(model.vLineInvest[line])  # Fractional if integer variables are relaxed (rMIP)
        if share > 1e-6:
            lines.append(line)
            capacity.append(pyo.value(model.pPmax[line]) * share)
    flows = np.array([[pyo.value(model.vLineP[rp, k, i, j, c]) for rp, k in timesteps] for i, j, c in lines], dtype=float).reshape(len(lines), len(timesteps)) / scale
    pmax = np.array(capacity, dtype=float) / scale

    def series(component, node) -> np.ndarray:
        return np.array([pyo.value(component[rp, k, node]) for rp, k in timesteps], dtype=float) / scale

    def per_node(component, pairs) -> dict[str, np.ndarray]:
        """Sum of component[rp, k, element] over (element, node) pairs, per node; unused variables count as zero."""
        totals = {node: np.zeros(len(timesteps)) for node in model.i}
        for element, node in pairs:
            totals[node] += np.array([pyo.value(component[rp, k, element], exception=False) or 0.0 for rp, k in timesteps], dtype=float) / scale
        return totals

    no_values = per_node(None, [])
    imp_exp = per_node(model.vImpExp, [(connection, connection[1]) for connection in model.hubConnections]) if hasattr(model, "vImpExp") else no_values
    generation = per_node(model.vGenP, list(model.gi))  # All generators incl. storage discharge
    storage = per_node(model.vConsump, [(g, node) for g, node in model.gi if g in model.storageUnits]) if hasattr(model, "vConsump") else no_values

    nodes = {}
    for node in model.i:
        outgoing = [index for index, (i, _, _) in enumerate(lines) if i == node]
        incoming = [index for index, (_, j, _) in enumerate(lines) if j == node]
        nodes[node] = {
            "p_base": flows[outgoing].sum(axis=0) - flows[incoming].sum(axis=0),  # Net injection into the network
            "demand": series(model.pDemandP, node),
            "pns": series(model.vPNS, node),
            "eps": series(model.vEPS, node),
            "imp_exp": imp_exp[node],
            "generation": generation[node],
            "storage": storage[node],  # Charging of storage units
        }

    def output(unit) -> np.ndarray:
        """Generation minus charging of a unit, or the import of a hub (MW per timestep); unused variables count as zero."""
        if unit not in model.g:
            return sum(per_node(model.vImpExp, [(connection, connection[1]) for connection in model.hubConnections if connection[0] == unit]).values())
        storage_unit = hasattr(model, "storageUnits") and unit in model.storageUnits
        return np.array([(pyo.value(model.vGenP[rp, k, unit], exception=False) or 0.0) - (pyo.value(model.vConsump[rp, k, unit], exception=False) or 0.0 if storage_unit else 0.0)
                         for rp, k in timesteps], dtype=float) / scale

    return BaseCase(timesteps=timesteps, lines=lines, pmax=pmax, line_flows=flows, nodes=nodes, units={unit: output(unit) for unit in units})


########################################################################################################################
# Envelope model
########################################################################################################################

@dataclasses.dataclass
class BoundResult:
    status: str  # optimal | unbounded | infeasible | error
    values: np.ndarray | None = None  # MW per timestep
    hub_exchange: np.ndarray | None = None  # MW per timestep
    line_flows: np.ndarray | None = None  # MW, lines x timesteps
    limits: list[str | None] | None = None  # Limiting element per timestep


@dataclasses.dataclass
class JointResult:
    """Joint envelope of all nodes for one bound: one operating point per timestep that holds for all nodes at once."""
    status: str
    target: np.ndarray | None = None  # MW per timestep, common target (injection positive, withdrawal negative)
    values: dict[str, np.ndarray] | None = None  # Node -> realised part of the target, MW (same sign)
    reduction: dict[str, np.ndarray] | None = None  # Node -> artificial demand (max) or generation (min), MW (magnitude)
    hub_exchange: np.ndarray | None = None
    line_flows: np.ndarray | None = None
    limits: list[str | None] | None = None


def _status_of(condition) -> str:
    match condition:
        case pyo.TerminationCondition.optimal:
            return "optimal"
        case pyo.TerminationCondition.unbounded | pyo.TerminationCondition.infeasibleOrUnbounded:
            return "unbounded"
        case pyo.TerminationCondition.infeasible:
            return "infeasible"
        case _:
            return "error"


class _GurobiBackend:
    """Persistent Gurobi instance; only changed variables and the objective are updated between solves."""

    def __init__(self, model: pyo.ConcreteModel, options: dict):
        self.optimizer = pyo.SolverFactory("gurobi_persistent")
        for option_name, option_value in options.items():
            self.optimizer.options[option_name] = option_value
        self.optimizer.set_instance(model)

    def update_vars(self, variables: list) -> None:
        for variable in variables:
            self.optimizer.update_var(variable)

    def solve(self, objective: pyo.Objective):
        self.optimizer.set_objective(objective)
        return self.optimizer.solve(load_solutions=False, tee=False).solver.termination_condition

    def load(self, variables: list) -> None:
        self.optimizer.load_vars(variables)


class _GenericBackend:
    """Any Pyomo solver; APPSI solvers (used for HiGHS) detect changes of the model on their own."""

    def __init__(self, model: pyo.ConcreteModel, solver_name: str, options: dict):
        self.model = model
        self.optimizer = pyo.SolverFactory({"highs": "appsi_highs"}.get(solver_name.lower(), solver_name))
        for option_name, option_value in options.items():
            self.optimizer.options[option_name] = option_value
        self.results = None

    def update_vars(self, variables: list) -> None:
        pass

    def solve(self, objective: pyo.Objective):
        self.results = self.optimizer.solve(self.model, load_solutions=False)
        return self.results.solver.termination_condition

    def load(self, variables: list) -> None:
        if hasattr(self.optimizer, "load_vars"):
            self.optimizer.load_vars(variables)
        else:
            self.model.solutions.load_from(self.results)


def line_limits(base: BaseCase, max_line_loading: float) -> tuple[np.ndarray, np.ndarray]:
    """Upper and lower flow limit per line and timestep (MW) for the envelopes.

    Lines may be loaded up to max_line_loading of their capacity (e.g. 0.7 to approximate n-1 security). A line that
    already exceeds this share in the base case may not be loaded further, so the base case stays a feasible point.
    """
    limit = max_line_loading * base.pmax[:, None]
    return np.maximum(limit, base.line_flows), np.minimum(-limit, base.line_flows)


class EnvelopeModel:
    """Turns the solved base-case model (in place) into the envelope LP.

    Individual envelopes (compute): one node at a time, all other nodes stay at the base case. Joint envelope
    (compute_joint): all nodes share one injection target; where the network cannot take it, an artificial demand
    (or generation for the lower envelope) reduces the injection at single nodes at a penalty. Both are additional to
    the bookings, which are at the end of their range that belongs to the bound.
    """

    def __init__(self, model: pyo.ConcreteModel, base: BaseCase, plan: EnvelopePlan, scale: float, solver_name: str, solver_options: dict,
                 max_line_loading: float = 1.0, method: str = "individual", curtailment_cost: float = 0.5):
        self.model, self.base, self.plan, self.scale = model, base, plan, scale
        self.method, self.curtailment_cost = method, curtailment_cost

        # Fix the base-case dispatch; only the network state stays free: line flows, voltage angles (except the slack
        # angle) and the overload of soft line limits, so that lines can be loaded up to their limit
        for variable in model.component_objects(pyo.Var, active=True):
            if variable.name in NETWORK_STATE_VARIABLES:
                continue
            for data in variable.values():
                if not data.fixed:
                    data.fix(data.value if data.value is not None else 0.0)

        # Line limits; tightened only below 100 %, otherwise the bounds of LEGO (pPmax, candidate lines via constraints) apply
        self.upper_limit, self.lower_limit = line_limits(base, max_line_loading)
        if max_line_loading < 1:
            for index, (i, j, c) in enumerate(base.lines):
                for position, (rp, k) in enumerate(base.timesteps):
                    data = model.vLineP[rp, k, i, j, c]
                    data.setlb(self.lower_limit[index, position] * scale)
                    data.setub(self.upper_limit[index, position] * scale)

        # The balancing hub absorbs the additional power within its limits
        self.hub_vars = [model.vImpExp[rp, k, plan.hub, plan.hub_node] for rp, k in base.timesteps]
        lower = None if plan.p_min is None else plan.p_min * scale
        upper = None if plan.p_max is None else plan.p_max * scale
        for data in self.hub_vars:
            data.unfix()
            data.setlb(lower)
            data.setub(upper)

        # Bounds instead of fixing for variables that are switched between solves: persistent solvers substitute fixed
        # variables by their value in constraints, so unfixing them later would have no effect

        # Bookings: fixed injection at their nodes, balanced by the hub like the envelopes. The upper envelopes use the
        # booked injection, the lower envelopes the booked withdrawal; vOEBooking switches them on per bound (share 1).
        # A booking for a unit replaces its dispatch: the change is the booked power minus the unit's output in the base case
        self.booked = booked_power(plan.bookings, base.timesteps, base.units)
        self.booking_vars = {bound: [] for bound in BOUNDS}
        self.booking_positions = {bound: [] for bound in BOUNDS}  # Timestep of each variable in booking_vars
        if self.booked:
            model.vOEBooking = pyo.Var(model.rp, model.k, BOUNDS, bounds=(0.0, 0.0), initialize=0.0, doc="Share of the booked power in use")
            for position, (rp, k) in enumerate(base.timesteps):
                for bound in BOUNDS:
                    terms = [(node, values[bound][position]) for node, values in self.booked.items() if values[bound][position] != 0]
                    if terms:  # Only timesteps with a booking are switched
                        self.booking_vars[bound].append(model.vOEBooking[rp, k, bound])
                        self.booking_positions[bound].append(position)
                    for node, power in terms:
                        model.eDC_BalanceP_expr[rp, k, node] += power * scale * model.vOEBooking[rp, k, bound]

        if method == "individual":
            # Additional injection per node, bounded to zero until the node is computed
            model.vOE = pyo.Var(model.rp, model.k, plan.nodes, bounds=(0.0, 0.0), initialize=0.0, doc="Additional injection at node for the operating envelope")
            for rp, k in base.timesteps:
                for node in plan.nodes:
                    model.eDC_BalanceP_expr[rp, k, node] += model.vOE[rp, k, node]
        else:
            # Common target at all nodes, one per bound: injection ('max') or withdrawal ('min'), bounded to zero until
            # its bound is computed. Where the network cannot take the target, an artificial demand ('max') or
            # generation ('min') reduces it at single nodes.
            model.vOETarget = pyo.Var(model.rp, model.k, BOUNDS, bounds=(0.0, 0.0), initialize=0.0, doc="Common target of the joint envelope (magnitude)")
            model.vOEReduction = pyo.Var(model.rp, model.k, plan.nodes, BOUNDS, bounds=(0.0, None), initialize=0.0, doc="Artificial demand or generation where the target cannot be realised")
            for rp, k in base.timesteps:
                for node in plan.nodes:
                    model.eDC_BalanceP_expr[rp, k, node] += (model.vOETarget[rp, k, "max"] - model.vOEReduction[rp, k, node, "max"]
                                                             - model.vOETarget[rp, k, "min"] + model.vOEReduction[rp, k, node, "min"])
            # The reduction may only cancel the target, never relieve the network beyond it
            model.eOEReduction = pyo.Constraint(model.rp, model.k, plan.nodes, BOUNDS, rule=lambda m, rp, k, node, bound: m.vOEReduction[rp, k, node, bound] <= m.vOETarget[rp, k, bound])

        model.objective.deactivate()
        model.oeObjective = pyo.Objective(expr=0.0, sense=pyo.maximize, doc="Objective of the operating envelope")
        if hasattr(model, "dual"):
            model.del_component(model.dual)
        TransformationFactory("core.relax_integer_vars").apply_to(model)  # All integer variables are fixed, keep it an LP

        self.line_vars = [model.vLineP[rp, k, i, j, c] for i, j, c in base.lines for rp, k in base.timesteps]
        start_time = time.time()
        if solver_name.lower() in ("gurobi", "gurobi_persistent"):
            self.backend = _GurobiBackend(model, solver_options)
        else:
            self.backend = _GenericBackend(model, solver_name, solver_options)
        printer.information(f"Preparing envelope model took {time.time() - start_time:.1f} seconds")

    def _solve(self, label: str, expression, sense, variables: list, power: bool = True) -> tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Solves for the given objective; returns status, values of variables (MW if power), hub exchange and line flows (MW)."""
        self.model.oeObjective.set_value(expression)
        self.model.oeObjective.sense = sense
        start_time = time.time()
        status = _status_of(self.backend.solve(self.model.oeObjective))
        if status != "optimal":
            printer.warning(f"Envelope {label}: {status}")
            return status, None, None, None
        self.backend.load(variables + self.hub_vars + self.line_vars)
        values = np.array([data.value for data in variables], dtype=float) / (self.scale if power else 1.0)
        hub_exchange = np.array([data.value for data in self.hub_vars], dtype=float) / self.scale
        flows = np.array([data.value for data in self.line_vars], dtype=float).reshape(len(self.base.lines), len(self.base.timesteps)) / self.scale
        printer.information(f"Envelope {label} solved in {time.time() - start_time:.1f} seconds")
        return status, values, hub_exchange, flows

    def _use_bookings(self, bound: str | None) -> None:
        """Puts the bookings at the end of their range that belongs to the bound (None: no bookings, the base case)."""
        if not self.booked:
            return
        for other in BOUNDS:
            share = 1.0 if other == bound else 0.0
            for data in self.booking_vars[other]:
                data.setlb(share)
                data.setub(share)
        self.backend.update_vars(self.booking_vars["max"] + self.booking_vars["min"])

    def check_bookings(self) -> None:
        """Raises INFEASIBLE if the network cannot take the booked injection or withdrawal in some timesteps.

        Without this check every envelope LP would be infeasible as a whole. Each timestep may use a share between 0
        and 1 of its bookings; the timesteps where less than all of it fits are reported with the limiting element.
        """
        for bound in BOUNDS:
            variables, positions = self.booking_vars[bound], self.booking_positions[bound]
            if not variables:
                continue
            for data in variables:
                data.setub(1.0)
            self.backend.update_vars(variables)
            try:
                status, shares, hub_exchange, flows = self._solve(f"check of the bookings at '{bound}'", pyo.quicksum(variables), pyo.maximize, variables, power=False)
            finally:
                for data in variables:
                    data.setub(0.0)
                self.backend.update_vars(variables)
            if status != "optimal":
                raise EnvelopeError("INTERNAL", f"Check of the bookings ({bound}) terminated with status '{status}'")
            short = np.flatnonzero(shares < 1 - 1e-6)
            if len(short):
                limits = self._limits(flows, hub_exchange)
                timesteps = [self.base.timesteps[positions[index]] for index in short]
                rp, k = timesteps[0]
                first = positions[short[0]]
                limit = "the balancing hub" if limits[first] == "hub" else f"line {limits[first]}" if limits[first] else "an unknown element"
                kind = "injection" if bound == "max" else "withdrawal"
                raise EnvelopeError("INFEASIBLE", f"The network cannot take the booked {kind} in {len(short)} timestep(s) (first: {rp}/{k}, only {max(shares[short[0]], 0.0):.0%} of it fits, limited by {limit})",
                                    {"bound": bound, "timesteps": [f"{rp}/{k}" for rp, k in timesteps[:20]],
                                     "limits": sorted({limits[positions[index]] for index in short if limits[positions[index]]})[:20]})
            printer.information(f"Network takes the booked {'injection' if bound == 'max' else 'withdrawal'} in all {len(variables)} timesteps with bookings")

    def compute(self, node: str):
        """Yields (bound, BoundResult) for the upper and the lower envelope of the node."""
        model, timesteps = self.model, self.base.timesteps
        oe_vars = [model.vOE[rp, k, node] for rp, k in timesteps]
        for data in oe_vars:
            data.setlb(None)
            data.setub(None)
        self.backend.update_vars(oe_vars)
        try:
            for bound in BOUNDS:
                self._use_bookings(bound)
                status, values, hub_exchange, flows = self._solve(f"'{bound}' of node {node}", pyo.quicksum(oe_vars), pyo.maximize if bound == "max" else pyo.minimize, oe_vars)
                if status != "optimal":
                    yield bound, BoundResult(status=status)
                    continue
                printer.information(f"Envelope '{bound}' of node {node}: {values.min():.2f} to {values.max():.2f} MW")
                yield bound, BoundResult(status=status, values=values, hub_exchange=hub_exchange, line_flows=flows, limits=self._limits(flows, hub_exchange))
        finally:
            for data in oe_vars:
                data.setlb(0.0)
                data.setub(0.0)
            self.backend.update_vars(oe_vars)
            self._use_bookings(None)

    def compute_joint(self):
        """Yields (bound, JointResult) for the joint upper and lower envelope of all nodes.

        Upper envelope: maximise sum over nodes of (x - d_n) - c * sum d_n, i.e. the power actually injected minus the
        penalty c for artificial demand d_n <= x. The gain belongs to the injected power, not to x: otherwise any
        increase of x could be cancelled by artificial demand for less than it earns, and the LP would be unbounded.
        The more nodes are limited by the network, the less a higher x earns; it stops rising once that is less than
        the penalty for the reductions it requires. The lower envelope works the same way with withdrawal.
        """
        model, timesteps, nodes = self.model, self.base.timesteps, self.plan.nodes
        weight = 1 + self.curtailment_cost
        for bound in BOUNDS:
            target = [model.vOETarget[rp, k, bound] for rp, k in timesteps]
            reductions = [model.vOEReduction[rp, k, node, bound] for node in nodes for rp, k in timesteps]
            for data in target:
                data.setub(None)
            self.backend.update_vars(target)
            self._use_bookings(bound)
            try:
                # Realised target sum_n (x - r_n) minus penalty c * sum_n r_n
                expression = len(nodes) * pyo.quicksum(target) - weight * pyo.quicksum(reductions)
                status, values, hub_exchange, flows = self._solve(f"'{bound}' of {len(nodes)} nodes (joint)", expression, pyo.maximize, target + reductions)
            finally:
                for data in target:
                    data.setub(0.0)
                self.backend.update_vars(target)
                self._use_bookings(None)
            if status != "optimal":
                yield bound, JointResult(status=status)
                continue
            sign = 1 if bound == "max" else -1  # Injection positive, withdrawal negative
            x = values[: len(timesteps)]
            reduction = values[len(timesteps):].reshape(len(nodes), len(timesteps))
            node_values = {node: sign * (x - reduction[index]) for index, node in enumerate(nodes)}
            printer.information(f"Joint envelope '{bound}': target {(sign * x).min():.2f} to {(sign * x).max():.2f} MW, reduced at {int((reduction.max(axis=1) > 1e-6).sum())} of {len(nodes)} nodes")
            yield bound, JointResult(status=status, target=sign * x, values=node_values, reduction={node: reduction[index] for index, node in enumerate(nodes)},
                                     hub_exchange=hub_exchange, line_flows=flows, limits=self._limits(flows, hub_exchange))

    def _limits(self, flows: np.ndarray, hub_exchange: np.ndarray) -> list[str | None]:
        """Limiting element per timestep: 'hub' if the balancing hub is at a limit, otherwise the most loaded line at its limit."""
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.maximum(np.where(self.upper_limit > 0, flows / self.upper_limit, 0.0), np.where(self.lower_limit < 0, flows / self.lower_limit, 0.0))
        most_loaded = ratio.argmax(axis=0)
        line_at_limit = ratio[most_loaded, np.arange(ratio.shape[1])] >= 1 - LIMIT_TOLERANCE
        hub_at_limit = np.zeros(len(hub_exchange), dtype=bool)
        for limit in (self.plan.p_min, self.plan.p_max):
            if limit is not None:
                hub_at_limit |= np.abs(hub_exchange - limit) <= LIMIT_TOLERANCE * max(1.0, abs(limit))
        line_ids = ["|".join(line) for line in self.base.lines]
        return ["hub" if hub else (line_ids[index] if at_limit else None) for hub, index, at_limit in zip(hub_at_limit, most_loaded, line_at_limit)]


########################################################################################################################
# Parallel computation
########################################################################################################################

def solver_threads(solver_name: str, options: dict, threads: int | None) -> dict:
    """Limits Gurobi to the given number of threads unless the options set it; other solvers keep their defaults."""
    if threads is None or solver_name.lower() not in ("gurobi", "gurobi_persistent") or any(key.lower() == "threads" for key in options):
        return options
    return {**options, "Threads": threads}


def variable_values(model: pyo.ConcreteModel) -> dict[str, tuple[list, np.ndarray]]:
    """Indices and values of all variables, to restore the solved base case in another process without solving it."""
    return {variable.name: (list(variable.keys()), np.array([np.nan if data.value is None else data.value for data in variable.values()], dtype=float))
            for variable in model.component_objects(pyo.Var, active=True)}


def restore_variable_values(model: pyo.ConcreteModel, values: dict[str, tuple[list, np.ndarray]]) -> None:
    for variable in model.component_objects(pyo.Var, active=True):
        keys, stored = values[variable.name]
        own_keys = list(variable.keys())
        if own_keys != keys:  # Other construction order (e.g. sets built from Python sets): match by index
            position = {key: index for index, key in enumerate(keys)}
            if len(own_keys) != len(keys) or any(key not in position for key in own_keys):
                raise EnvelopeError("INTERNAL", f"Model of the worker process differs from the base case in '{variable.name}'")
            stored = stored[[position[key] for key in own_keys]]
        for data, value in zip(variable.values(), stored):
            data.set_value(None if np.isnan(value) else float(value), skip_validation=True)


class _QueueWriter:
    """stdout/stderr of a worker process: complete lines go to the main process, which writes them to its log."""

    def __init__(self, results, name: str):
        self.results, self.name, self.buffer = results, name, ""

    def write(self, text: str) -> int:
        self.buffer += text
        *lines, self.buffer = self.buffer.split("\n")
        for line in lines:
            if line.strip():
                self.results.put(("log", self.name, line))
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def _worker_main(name: str, settings: dict, solver_name: str, solver_options: dict, prepared_path: str, ready, tasks, results) -> None:
    """Worker process: builds the LEGO model while the main process solves the base case, then computes the envelopes
    of the nodes it takes from ``tasks``. Results and log lines go to ``results`` as plain Python objects."""
    from rich.console import Console

    sys.stdout = sys.stderr = _QueueWriter(results, name)
    printer.console = Console(file=sys.stdout, width=80, color_system=None)  # Plain lines without terminal codes
    try:
        cs = load_case_study(settings)
        model, timing = LEGO(cs).build_model()
        printer.information(f"Building model took {timing:.1f} seconds, waiting for the base case")
        ready.wait()
        with open(prepared_path, "rb") as file:
            prepared = pickle.load(file)
        restore_variable_values(model, prepared["values"])
        envelope_model = EnvelopeModel(model, prepared["base"], prepared["plan"], cs.power_scaling_factor, solver_name, solver_options,
                                       max_line_loading=settings["network"]["max_line_loading"])
        while (node := tasks.get()) is not None:
            results.put(("node", node, {bound: dataclasses.asdict(result) for bound, result in envelope_model.compute(node)}))
    except BaseException as e:
        message = e.message if isinstance(e, EnvelopeError) else f"{type(e).__name__}: {e}"
        results.put(("error", name, message))


class WorkerPool:
    """Additional processes for the individual envelopes; the main process computes nodes as well.

    The workers start before the base case is solved and build their own LEGO model meanwhile. Afterwards they restore
    the base case from the values of the main process (no second solve) and take nodes from a common queue.
    """

    def __init__(self, count: int, settings: dict, solver_name: str, solver_options: dict, prepared_path: Path):
        context = multiprocessing.get_context("spawn")  # Same behaviour on all platforms; fork is unsafe with solver libraries
        self.prepared_path = prepared_path
        self.ready, self.tasks, self.results = context.Event(), context.Queue(), context.Queue()
        self.processes = [context.Process(target=_worker_main, name=f"worker {index + 2}", daemon=True,
                                          args=(f"worker {index + 2}", settings, solver_name, solver_options, str(prepared_path), self.ready, self.tasks, self.results))
                          for index in range(count)]
        for process in self.processes:
            process.start()

    def start(self, model: pyo.ConcreteModel, base: BaseCase, plan: EnvelopePlan) -> None:
        """Hands the solved base case to the workers and queues all nodes."""
        start_time = time.time()
        with open(self.prepared_path, "wb") as file:
            pickle.dump({"values": variable_values(model), "base": dataclasses.replace(base, nodes={}), "plan": plan}, file, protocol=pickle.HIGHEST_PROTOCOL)
        for node in plan.nodes:
            self.tasks.put(node)
        self.ready.set()
        printer.information(f"Handing the base case to {len(self.processes)} worker process(es) took {time.time() - start_time:.1f} seconds")

    def next_node(self) -> str | None:
        """Next node for the main process, None if the workers take the remaining ones."""
        try:
            return self.tasks.get_nowait()
        except queue.Empty:
            return None

    def result(self, timeout: float) -> tuple[str, dict[str, BoundResult]] | None:
        """Next node finished by a worker, None if none finished within ``timeout``; raises if a worker failed."""
        deadline, waited_for_message = time.time() + timeout, False
        while True:
            try:
                kind, name, payload = self.results.get(timeout=max(0.0, deadline - time.time()))
            except queue.Empty:
                stopped = [process for process in self.processes if process.exitcode is not None]
                if not stopped:
                    return None
                if not waited_for_message:  # Its error message may still be on the way
                    deadline, waited_for_message = time.time() + 2, True
                    continue
                raise EnvelopeError("INTERNAL", f"Worker process '{stopped[0].name}' stopped unexpectedly (exit code {stopped[0].exitcode})")
            match kind:
                case "log":
                    print(f"[{name}] {payload}", flush=True)
                case "error":
                    raise EnvelopeError("INTERNAL", f"{name}: {payload}")
                case "node":
                    return name, {bound: BoundResult(**result) for bound, result in payload.items()}

    def close(self) -> None:
        for process in self.processes:
            if process.is_alive():
                process.terminate()
        for process in self.processes:
            process.join(timeout=10)
        self.prepared_path.unlink(missing_ok=True)


########################################################################################################################
# Output
########################################################################################################################

def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def lego_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class StatusWriter:
    """Keeps status.json up to date; written atomically so that readers never see a partial file."""

    def __init__(self, path: Path, run_id: str):
        self.path = path
        self.status = {"schema_version": SCHEMA_VERSION, "run_id": run_id, "state": "running", "phase": "validate", "done": 0, "total": 0,
                       "current_node": None, "failed_nodes": [], "workers": 1, "started": _now(), "updated": None, "error": None}
        self.update()

    def update(self, **fields) -> None:
        self.status.update(fields, updated=_now())
        temporary = self.path.with_name(self.path.name + ".tmp")
        temporary.write_text(json.dumps(self.status, indent=2), encoding="utf-8")
        for attempt in range(20):  # On Windows, replacing fails while a reader has the file open
            try:
                os.replace(temporary, self.path)
                return
            except PermissionError:
                time.sleep(0.05)
        printer.warning(f"Could not update '{self.path}'")


def write_run_yml(path: Path, settings: dict, run_info: dict) -> None:
    content = {**settings, "run": run_info}
    path.write_text(yaml.safe_dump(content, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _blob(values: np.ndarray) -> bytes:
    return np.asarray(values, dtype="<f4").tobytes()


class EnvelopeWriter:
    """Writes envelopes.sqlite; results are committed after every node so that partial results survive a cancellation."""

    SCHEMA = """
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE timestep (idx INTEGER PRIMARY KEY, rp TEXT, k TEXT);
        CREATE TABLE time_index (p TEXT PRIMARY KEY, rp TEXT, k TEXT);
        CREATE TABLE line (i TEXT, j TEXT, c TEXT, pmax REAL, p_limit REAL, PRIMARY KEY (i, j, c));
        CREATE TABLE base_node (node TEXT, rp TEXT, k TEXT, p_base REAL, demand REAL, pns REAL, eps REAL, imp_exp REAL, generation REAL, storage REAL, PRIMARY KEY (node, rp, k));
        CREATE TABLE base_line_flow (i TEXT, j TEXT, c TEXT, flow BLOB, PRIMARY KEY (i, j, c));
        CREATE TABLE envelope (node TEXT, rp TEXT, k TEXT, p_base REAL, p_min REAL, p_max REAL, status_min TEXT, status_max TEXT, limit_min TEXT, limit_max TEXT, PRIMARY KEY (node, rp, k));
        CREATE TABLE balancing_exchange (node TEXT, bound TEXT, p_hub BLOB, PRIMARY KEY (node, bound));
        CREATE TABLE envelope_line_flow (node TEXT, bound TEXT, i TEXT, j TEXT, c TEXT, flow BLOB, PRIMARY KEY (node, bound, i, j, c));
        CREATE TABLE joint_target (bound TEXT PRIMARY KEY, target BLOB);
        CREATE TABLE joint_reduction (node TEXT, bound TEXT, reduction BLOB, PRIMARY KEY (node, bound));
        CREATE TABLE booking (name TEXT, node TEXT, p_min REAL, p_max REAL, k_start TEXT, k_end TEXT, unit TEXT);
        CREATE TABLE booking_node (node TEXT, bound TEXT, p BLOB, PRIMARY KEY (node, bound));
    """
    SHARED = "*"  # Node of hub exchange and line flows that belong to all nodes (joint envelope)

    def __init__(self, path: Path):
        if path.exists():
            path.unlink()
        self.connection = sqlite3.connect(path)
        self.connection.executescript(self.SCHEMA)

    def write_meta(self, **values) -> None:
        self.connection.executemany("INSERT OR REPLACE INTO meta VALUES (?, ?)", [(key, None if value is None else str(value)) for key, value in values.items()])
        self.connection.commit()

    def write_base(self, base: BaseCase, hindex, max_line_loading: float) -> None:
        c = self.connection
        c.executemany("INSERT INTO timestep VALUES (?, ?, ?)", [(index, rp, k) for index, (rp, k) in enumerate(base.timesteps)])
        c.executemany("INSERT INTO time_index VALUES (?, ?, ?)", [(str(p), str(rp), str(k)) for p, rp, k in hindex])
        c.executemany("INSERT INTO line VALUES (?, ?, ?, ?, ?)", [(i, j, cc, float(pmax), float(pmax * max_line_loading)) for (i, j, cc), pmax in zip(base.lines, base.pmax)])
        c.executemany("INSERT INTO base_line_flow VALUES (?, ?, ?, ?)", [(i, j, cc, _blob(flows)) for (i, j, cc), flows in zip(base.lines, base.line_flows)])
        for node, values in base.nodes.items():
            c.executemany(f"INSERT INTO base_node VALUES (?, ?, ?, {', '.join('?' * len(NODE_SERIES))})",
                          [(node, rp, k, *(float(values[name][index]) for name in NODE_SERIES)) for index, (rp, k) in enumerate(base.timesteps)])
        c.commit()

    def write_bookings(self, bookings: list[Booking], booked: dict[str, dict[str, np.ndarray]]) -> None:
        """Bookings as set and the change of the injection per node and bound compared to the base case (MW per
        timestep, summed over its bookings; for bookings with a unit minus the unit's output in the base case)."""
        c = self.connection
        c.executemany("INSERT INTO booking VALUES (?, ?, ?, ?, ?, ?, ?)", [(b.name, b.node, b.p_min, b.p_max, b.k_start, b.k_end, b.unit) for b in bookings])
        c.executemany("INSERT INTO booking_node VALUES (?, ?, ?)", [(node, bound, _blob(values[bound])) for node, values in booked.items() for bound in BOUNDS])
        c.commit()

    def _write_envelope(self, node: str, base: BaseCase, values: dict[str, np.ndarray | None], results: dict) -> None:
        upper, lower = results["max"], results["min"]
        p_base = base.nodes[node]["p_base"]

        def value(bound: str, index: int):
            return None if values[bound] is None else float(values[bound][index])

        def limit(result, index: int):
            return None if result.limits is None else result.limits[index]

        self.connection.executemany("INSERT INTO envelope VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                    [(node, rp, k, float(p_base[index]), value("min", index), value("max", index), lower.status, upper.status, limit(lower, index), limit(upper, index))
                                     for index, (rp, k) in enumerate(base.timesteps)])

    def _write_network(self, node: str, base: BaseCase, results: dict, line_flows: str) -> None:
        """Hub exchange and line flows at the envelope; for line_flows 'limiting' only lines that limit in some timestep."""
        c = self.connection
        for bound, result in results.items():
            if result.hub_exchange is not None:
                c.execute("INSERT INTO balancing_exchange VALUES (?, ?, ?)", (node, bound, _blob(result.hub_exchange)))
            if result.line_flows is None or line_flows == "none":
                continue
            line_ids = ["|".join(line) for line in base.lines]
            limiting = set(result.limits)
            c.executemany("INSERT INTO envelope_line_flow VALUES (?, ?, ?, ?, ?, ?)",
                          [(node, bound, i, j, cc, _blob(flows)) for (i, j, cc), line_id, flows in zip(base.lines, line_ids, result.line_flows)
                           if line_flows == "all" or line_id in limiting])

    def write_node(self, node: str, base: BaseCase, results: dict[str, BoundResult], line_flows: str) -> None:
        self._write_envelope(node, base, {bound: result.values for bound, result in results.items()}, results)
        self._write_network(node, base, results, line_flows)
        self.connection.commit()

    def write_joint(self, nodes: list[str], base: BaseCase, results: dict[str, JointResult], line_flows: str) -> None:
        """Joint envelope: per node the power it actually gets, target, hub exchange and line flows once for all nodes."""
        c = self.connection
        for node in nodes:
            self._write_envelope(node, base, {bound: None if result.values is None else result.values[node] for bound, result in results.items()}, results)
            c.executemany("INSERT INTO joint_reduction VALUES (?, ?, ?)",
                          [(node, bound, _blob(result.reduction[node])) for bound, result in results.items() if result.reduction is not None])
        c.executemany("INSERT INTO joint_target VALUES (?, ?)", [(bound, _blob(result.target)) for bound, result in results.items() if result.target is not None])
        self._write_network(self.SHARED, base, results, line_flows)
        c.commit()

    def close(self) -> None:
        self.connection.close()


########################################################################################################################
# Run
########################################################################################################################

def _run_id(hub: str) -> str:
    return f"{datetime.datetime.now():%Y-%m-%d_%H%M%S}_{re.sub(r'[^A-Za-z0-9_-]', '_', hub)}"


def compute_envelopes(settings: dict, output_dir: Path, status: StatusWriter, run_info: dict) -> None:
    status.update(phase="load")
    cs = load_case_study(settings)
    plan = validate_against_case_study(settings, cs)
    solver_name = settings["solver"]["name"] or cs.dGlobal_Parameters["pSolver"]
    check_solver(solver_name)
    method, curtailment_cost = settings["envelope"]["method"], settings["envelope"]["curtailment_cost"]
    max_line_loading = settings["network"]["max_line_loading"]
    cores = settings["parallel"]["cores"]
    if cores > (os.cpu_count() or 1):
        printer.warning(f"parallel.cores = {cores} exceeds the {os.cpu_count()} logical cores of this computer")
    # Individual envelopes: one process per core, each with its own model; the joint envelope has only two LPs
    processes = min(cores, len(plan.nodes)) if method == "individual" else 1
    solver_options = solver_threads(solver_name, settings["solver"]["options"], cores if cores > 1 else None)
    run_info.update(solver=solver_name, test_run=plan.test_run, nodes=plan.nodes)
    write_run_yml(output_dir / "run.yml", settings, run_info)
    printer.information(f"Computing {method} envelopes for {len(plan.nodes)} node(s) in {processes} process(es), balancing hub '{plan.hub}' at node '{plan.hub_node}', "
                        f"lines loaded up to {max_line_loading:.0%}")
    for booking in plan.bookings:
        window = "" if booking.k_start is None and booking.k_end is None else f" from {booking.k_start or 'start'} to {booking.k_end or 'end'}"
        replaces = "" if booking.unit is None else f", replaces unit {booking.unit}"
        printer.information(f"Booking '{booking.name}' at node {booking.node}{replaces}: injection {booking.p_max:g} MW, withdrawal {abs(booking.p_min):g} MW{window}")

    pool = None
    writer = None
    try:
        if processes > 1:
            pool = WorkerPool(processes - 1, settings, solver_name, solver_threads(solver_name, settings["solver"]["options"], 1), output_dir / "base_values.pkl")
            status.update(workers=processes)

        status.update(phase="base")
        model = solve_base_case(cs, solver_name, solver_options)
        scale = cs.power_scaling_factor
        base = collect_base_case(model, scale, [booking.unit for booking in plan.bookings if booking.unit is not None])
        if settings["output"]["base_sqlite"]:
            start_time = time.time()
            SQLiteWriter.model_to_sqlite(model, str(output_dir / "base.sqlite"))
            printer.information(f"Writing base.sqlite took {time.time() - start_time:.1f} seconds")

        writer = EnvelopeWriter(output_dir / "envelopes.sqlite")
        writer.write_meta(schema_version=SCHEMA_VERSION, run_id=run_info["run_id"], lego_commit=run_info["lego_commit"], balancing_hub=plan.hub, balancing_node=plan.hub_node,
                          envelope_method=method, curtailment_cost=curtailment_cost if method == "joint" else None, max_line_loading=max_line_loading, bookings=len(plan.bookings))
        writer.write_base(base, cs.dPower_Hindex.reset_index()[["p", "rp", "k"]].itertuples(index=False), max_line_loading)
        writer.write_bookings(plan.bookings, booked_power(plan.bookings, base.timesteps, base.units))

        status.update(phase="build")
        if pool is not None:
            pool.start(model, base, plan)
            solver_options = solver_threads(solver_name, settings["solver"]["options"], 1)
        envelope_model = EnvelopeModel(model, base, plan, scale, solver_name, solver_options, max_line_loading=max_line_loading, method=method, curtailment_cost=curtailment_cost)
        envelope_model.check_bookings()

        line_flows = settings["output"]["line_flows"]
        if method == "joint":
            status.update(phase="envelope", total=2)
            results = {}
            for bound, result in envelope_model.compute_joint():
                results[bound] = result
                status.update(done=len(results))
            if any(result.status != "optimal" for result in results.values()):
                status.update(failed_nodes=plan.nodes)
            writer.write_joint(plan.nodes, base, results, line_flows)
        else:
            status.update(phase="envelope", total=2 * len(plan.nodes))
            done, failed_nodes, remaining = 0, [], len(plan.nodes)

            def store(node: str, results: dict[str, BoundResult]) -> None:
                nonlocal done, remaining
                done, remaining = done + len(results), remaining - 1
                if any(result.status != "optimal" for result in results.values()):
                    failed_nodes.append(node)
                status.update(done=done, failed_nodes=failed_nodes)
                writer.write_node(node, base, results, line_flows)

            while remaining:
                if pool is None:
                    node = plan.nodes[len(plan.nodes) - remaining]
                else:
                    while remaining and (finished := pool.result(timeout=0.0)) is not None:  # Results of the workers first
                        store(*finished)
                    if not remaining:
                        break
                    node = pool.next_node()
                    if node is None:  # All remaining nodes are being computed by workers
                        if (finished := pool.result(timeout=1.0)) is not None:
                            store(*finished)
                        continue
                status.update(current_node=node if pool is None else None)
                store(node, dict(envelope_model.compute(node)))
        status.update(phase="write", current_node=None)
    finally:
        if pool is not None:
            pool.close()
        if writer is not None:
            writer.close()


def main(argv: list[str] = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Output may be redirected to a file with a non-UTF-8 default encoding
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Computes operating envelopes for a LEGO case study")
    parser.add_argument("--config", required=True, help="Settings file (YAML)")
    parser.add_argument("--output", help="Output folder (overrides 'output_dir' of the settings)")
    parser.add_argument("--validate", action="store_true", help="Only check settings and case study, compute and write nothing")
    args = parser.parse_args(argv)

    status, run_info, settings, output_dir = None, None, None, None
    if args.output and not args.validate:  # Report even errors in the settings file to the caller
        output_dir = Path(args.output).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        status = StatusWriter(output_dir / "status.json", output_dir.name)
    try:
        settings = load_settings(args.config)
        if args.validate:
            plan = validate_against_case_study(settings, load_case_study(settings))
            printer.success(f"Settings are valid: {len(plan.nodes)} node(s), balancing hub '{plan.hub}' at node '{plan.hub_node}'")
            return 0

        if output_dir is None:
            output_dir = Path(settings["output_dir"]) if settings["output_dir"] else Path(settings["case_study"]) / "results" / _run_id(settings["balancing"]["hub"])
            output_dir.mkdir(parents=True, exist_ok=True)
            status = StatusWriter(output_dir / "status.json", output_dir.name)
        run_info = {"run_id": output_dir.name, "created": status.status["started"], "finished": None, "state": "running",
                    "lego_commit": lego_commit(), "solver": None, "test_run": settings["time"]["k_start"] is not None, "nodes": None}
        write_run_yml(output_dir / "run.yml", settings, run_info)

        compute_envelopes(settings, output_dir, status, run_info)

        status.update(state="finished")
        run_info.update(state="finished", finished=_now())
        write_run_yml(output_dir / "run.yml", settings, run_info)
        printer.success(f"Operating envelopes written to '{output_dir}'")
        return 0
    except (EnvelopeError, KeyboardInterrupt, Exception) as e:
        if isinstance(e, KeyboardInterrupt):
            error = EnvelopeError("CANCELLED", "Cancelled by user")
        elif isinstance(e, EnvelopeError):
            error = e
        else:
            error = EnvelopeError("INTERNAL", f"{type(e).__name__}: {e}", {"traceback": traceback.format_exc()})
            printer.error(traceback.format_exc())
        printer.error(f"{error.code}: {error.message}")
        state = "cancelled" if error.code == "CANCELLED" else "failed"
        if status is not None:
            status.update(state=state, error=error.to_dict())
        if run_info is not None and output_dir is not None:
            run_info.update(state=state, finished=_now())
            write_run_yml(output_dir / "run.yml", settings, run_info)
        return error.exit_code


if __name__ == "__main__":
    sys.exit(main())
