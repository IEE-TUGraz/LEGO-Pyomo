import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import openpyxl
import pyomo.environ as pyo
import pytest
import yaml

import OperatingEnvelope as oe
from InOutModule.CaseStudy import CaseStudy

EXAMPLE = Path("data/example").resolve()
HUB, HUB_NODE = "Hub_CH", "Node_2"


@pytest.fixture(scope="module")
def case_study(tmp_path_factory) -> Path:
    """Copy of data/example with all candidate lines turned into existing lines, so the network does not depend on (relaxed) investments."""
    folder = tmp_path_factory.mktemp("case") / "example"
    shutil.copytree(EXAMPLE, folder)
    workbook = openpyxl.load_workbook(folder / "Power_Network.xlsx")
    sheet = workbook.active
    column = next(cell.column for row in sheet.iter_rows(max_row=7) for cell in row if cell.value == "pEnableInvest")
    for row in range(8, sheet.max_row + 1):
        if sheet.cell(row=row, column=column).value is not None:
            sheet.cell(row=row, column=column).value = 0
    workbook.save(folder / "Power_Network.xlsx")
    return folder


def write_settings(path: Path, case_study: Path, overrides: dict = None) -> Path:
    settings = {"schema_version": 1, "case_study": str(case_study), "nodes": {"mode": "all"}, "balancing": {"hub": HUB}, "solver": {"name": "highs"}, "output": {"line_flows": "all"}}
    path.write_text(yaml.safe_dump(oe.deep_merge(settings, overrides or {})), encoding="utf-8")
    return path


def read_envelope(run: Path, node: str) -> dict[str, np.ndarray]:
    with sqlite3.connect(run / "envelopes.sqlite") as connection:
        rows = connection.execute("SELECT e.p_min, e.p_max, e.p_base FROM envelope e JOIN timestep t ON e.rp = t.rp AND e.k = t.k WHERE e.node = ? ORDER BY t.idx", (node,)).fetchall()
        exchange = dict(connection.execute("SELECT bound, p_hub FROM balancing_exchange WHERE node IN (?, '*') ORDER BY node = '*'", (node,)).fetchall())
        limits = connection.execute("SELECT limit_min, limit_max FROM envelope e JOIN timestep t ON e.rp = t.rp AND e.k = t.k WHERE e.node = ? ORDER BY t.idx", (node,)).fetchall()
    values = np.array(rows, dtype=float)
    return {"p_min": values[:, 0], "p_max": values[:, 1], "p_base": values[:, 2], "limit_min": [row[0] for row in limits], "limit_max": [row[1] for row in limits],
            "hub_min": np.frombuffer(exchange["min"], "<f4"), "hub_max": np.frombuffer(exchange["max"], "<f4")}


@pytest.fixture(scope="module")
def example_run(tmp_path_factory, case_study) -> Path:
    folder = tmp_path_factory.mktemp("operatingEnvelope")
    assert oe.main(["--config", str(write_settings(folder / "settings.yml", case_study)), "--output", str(folder / "run")]) == 0
    return folder / "run"


def test_check_settings_checks_envelope_and_network():
    settings = oe.merge_settings({"case_study": "x", "nodes": {"mode": "all"}, "balancing": {"hub": "H"},
                                  "envelope": {"method": "both", "curtailment_cost": 0}, "network": {"max_line_loading": 1.2}, "parallel": {"cores": 0}})

    with pytest.raises(oe.EnvelopeError) as error:
        oe.check_settings(settings)

    assert error.value.details["errors"] == ["envelope.method: must be one of individual, joint",
                                             "envelope.curtailment_cost: must be a number greater than 0",
                                             "network.max_line_loading: must be a number greater than 0 and at most 1",
                                             "parallel.cores: must be an integer of at least 1"]


def test_check_settings_reports_all_errors():
    settings = oe.merge_settings({"case_study": "x", "nodes": {"mode": "single", "list": []}, "balancing": {"hub": "H", "p_min": 5, "p_max": 1}, "output": {"line_flows": "some"}, "unknown": 1})

    with pytest.raises(oe.EnvelopeError) as error:
        oe.check_settings(settings)

    assert error.value.code == "SETTINGS_ERROR"
    assert error.value.details["errors"] == ["unknown: unknown setting",
                                             "nodes.list: mode 'single' requires exactly one node",
                                             "balancing: p_min must not be greater than p_max",
                                             "output.line_flows: must be one of all, limiting, none"]


def test_load_settings_merges_case_study_defaults_and_ignores_run_block(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    (case / oe.MODEL_DEFAULTS_FILE).write_text(yaml.safe_dump({"balancing": {"hub": "Hub_X", "p_max": 50}, "output": {"line_flows": "all"}}))
    config = tmp_path / "run.yml"
    config.write_text(yaml.safe_dump({"schema_version": 1, "case_study": "case", "nodes": {"mode": "all"}, "balancing": {"p_max": 70}, "run": {"state": "finished"}}))

    settings = oe.load_settings(config)

    assert settings["case_study"] == str(case.resolve())
    assert settings["balancing"] == {"hub": "Hub_X", "p_min": None, "p_max": 70}
    assert settings["output"] == {"line_flows": "all", "base_sqlite": False}
    assert "run" not in settings


def test_run_writes_contract_files(example_run):
    status = json.loads((example_run / "status.json").read_text())
    run = yaml.safe_load((example_run / "run.yml").read_text())

    assert status["state"] == "finished" and status["error"] is None
    assert status["done"] == status["total"] == 2 * 8
    assert run["run"]["state"] == "finished" and run["run"]["solver"] == "highs" and not run["run"]["test_run"]
    assert HUB_NODE not in run["run"]["nodes"] and len(run["run"]["nodes"]) == 8
    assert oe.load_settings(example_run / "run.yml")["balancing"]["hub"] == HUB  # Every run.yml can be reused as settings
    assert not (example_run / "base.sqlite").exists()


def _network(run: Path, case_study: Path, nodes: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent reference: with the dispatch fixed, the DC power flow is linear in the additional injection.

    Returns base flows (lines x timesteps), capacities and the change of line flows per MW at each node (lines x nodes),
    with the hub node balancing the injection.
    """
    cs = CaseStudy(str(case_study) + "/")
    with sqlite3.connect(run / "envelopes.sqlite") as connection:
        lines = connection.execute("SELECT i, j, c, pmax FROM line ORDER BY rowid").fetchall()
        flows = {(i, j, c): np.frombuffer(flow, "<f4").astype(float) for i, j, c, flow in connection.execute("SELECT i, j, c, flow FROM base_line_flow")}
    buses = sorted({bus for i, j, _, _ in lines for bus in (i, j)} | set(nodes) | {HUB_NODE})
    position = {bus: index for index, bus in enumerate(buses)}
    incidence = np.zeros((len(lines), len(buses)))
    susceptance = np.zeros(len(lines))
    for index, (i, j, c, _) in enumerate(lines):
        incidence[index, position[i]], incidence[index, position[j]] = 1, -1
        susceptance[index] = 1 / (cs.dPower_Network.loc[(i, j, c), "pXline"] * cs.dPower_Network.loc[(i, j, c), "pRatio"])
    keep = [index for index in range(len(buses)) if index != position[HUB_NODE]]
    b_matrix = incidence.T @ np.diag(susceptance) @ incidence
    sensitivity = np.zeros((len(lines), len(nodes)))
    for column, node in enumerate(nodes):
        injection = np.zeros(len(buses))
        injection[position[node]], injection[position[HUB_NODE]] = 1, -1
        theta = np.zeros(len(buses))
        theta[keep] = np.linalg.lstsq(b_matrix[np.ix_(keep, keep)], injection[keep], rcond=None)[0]
        sensitivity[:, column] = susceptance * (incidence @ theta)
    base_flows = np.array([flows[(i, j, c)] for i, j, c, _ in lines])
    return base_flows, np.array([pmax for _, _, _, pmax in lines]), sensitivity


def _envelope_of(base_flows: np.ndarray, pmax: np.ndarray, dF: np.ndarray, max_line_loading: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Largest withdrawal and injection along the flow change dF (per MW) that keeps all lines within their limits."""
    upper_limit = np.maximum(max_line_loading * pmax[:, None], base_flows)
    lower_limit = np.minimum(-max_line_loading * pmax[:, None], base_flows)
    dF = dF[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        upper = np.where(dF > 1e-9, (upper_limit - base_flows) / dF, np.where(dF < -1e-9, (lower_limit - base_flows) / dF, np.inf)).min(axis=0)
        lower = np.where(dF > 1e-9, (lower_limit - base_flows) / dF, np.where(dF < -1e-9, (upper_limit - base_flows) / dF, -np.inf)).max(axis=0)
    return lower, upper


def _ptdf_envelope(run: Path, case_study: Path, node: str, max_line_loading: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    base_flows, pmax, sensitivity = _network(run, case_study, [node])
    return _envelope_of(base_flows, pmax, sensitivity[:, 0], max_line_loading)


@pytest.mark.parametrize("node", ["Node_1", "Node_3", "Node_4", "Node_5", "Node_6", "Node_7"])
def test_envelope_matches_ptdf_calculation(example_run, case_study, node):
    envelope = read_envelope(example_run, node)
    lower, upper = _ptdf_envelope(example_run, case_study, node)

    assert np.allclose(envelope["p_max"], upper, atol=1e-2)
    assert np.allclose(envelope["p_min"], lower, atol=1e-2)
    assert all(limit is not None for limit in envelope["limit_max"] + envelope["limit_min"])


@pytest.mark.parametrize("node", ["Node_8", "Node_9"])
def test_node_without_network_connection_has_no_envelope(example_run, node):
    envelope = read_envelope(example_run, node)

    assert np.allclose(envelope["p_max"], 0, atol=1e-6) and np.allclose(envelope["p_min"], 0, atol=1e-6)


def test_hub_limits_narrow_envelope(tmp_path, case_study, example_run):
    cs = CaseStudy(str(case_study) + "/")
    profile = cs.dPower_ImportExport.xs(HUB, level="hub")[["ImpExpMinimum", "ImpExpMaximum"]] / cs.power_scaling_factor
    p_min, p_max = float(profile["ImpExpMinimum"].min()), float(profile["ImpExpMaximum"].max())
    config = write_settings(tmp_path / "settings.yml", case_study, {"nodes": {"mode": "single", "list": ["Node_3"]}, "balancing": {"p_min": p_min, "p_max": p_max}})

    assert oe.main(["--config", str(config), "--output", str(tmp_path / "run")]) == 0

    limited, unlimited = read_envelope(tmp_path / "run", "Node_3"), read_envelope(example_run, "Node_3")
    assert np.all(limited["p_max"] <= unlimited["p_max"] + 1e-6) and np.all(limited["p_min"] >= unlimited["p_min"] - 1e-6)
    for exchange in (limited["hub_min"], limited["hub_max"]):
        assert np.all(exchange >= p_min - 1e-3) and np.all(exchange <= p_max + 1e-3)


def test_time_window_marks_test_run(tmp_path, case_study):
    config = write_settings(tmp_path / "settings.yml", case_study, {"nodes": {"mode": "single", "list": ["Node_3"]}, "time": {"k_start": "k0002", "k_end": "k0005"}})

    assert oe.main(["--config", str(config), "--output", str(tmp_path / "run")]) == 0

    representative_periods = CaseStudy(str(case_study) + "/").dPower_Demand.index.get_level_values("rp").nunique()
    assert yaml.safe_load((tmp_path / "run" / "run.yml").read_text())["run"]["test_run"]
    assert len(read_envelope(tmp_path / "run", "Node_3")["p_max"]) == 4 * representative_periods


@pytest.mark.parametrize("overrides, message", [
    ({"balancing": {"hub": "Hub_XX"}}, "does not exist"),
    ({"nodes": {"mode": "single", "list": [HUB_NODE]}}, "connects the balancing hub"),
    ({"nodes": {"mode": "list", "list": ["Node_99"]}}, "Unknown node"),
    ({"balancing": {"p_min": 0.0}}, "lies outside its limits"),
    ({"time": {"k_start": "k0002", "k_end": "k9999"}}, "Unknown timestep"),
])
def test_invalid_data_fails_before_solving(tmp_path, case_study, overrides, message):
    config = write_settings(tmp_path / "settings.yml", case_study, overrides)

    assert oe.main(["--config", str(config), "--output", str(tmp_path / "run")]) == 2

    status = json.loads((tmp_path / "run" / "status.json").read_text())
    assert status["state"] == "failed" and status["error"]["code"] == "DATA_ERROR"
    assert message in status["error"]["message"]


def test_settings_error_is_reported_in_status(tmp_path):
    config = tmp_path / "settings.yml"
    config.write_text("schema_version: 2\ncase_study: x\n")

    assert oe.main(["--config", str(config), "--output", str(tmp_path / "run")]) == 2

    error = json.loads((tmp_path / "run" / "status.json").read_text())["error"]
    assert error["code"] == "SETTINGS_ERROR"
    assert error["details"]["errors"] == ["schema_version: must be 1, got 2", "nodes.list: mode 'single' requires exactly one node", "balancing.hub: required"]


def test_validate_only_writes_nothing(tmp_path, case_study):
    config = write_settings(tmp_path / "settings.yml", case_study, {"nodes": {"mode": "single", "list": ["Node_3"]}})

    assert oe.main(["--config", str(config), "--validate"]) == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["settings.yml"]


def test_base_node_balance_closes(example_run):
    with sqlite3.connect(example_run / "envelopes.sqlite") as connection:
        rows = np.array(connection.execute("SELECT p_base, generation, storage, demand, pns, eps, imp_exp FROM base_node").fetchall(), dtype=float)
    p_base, generation, storage, demand, pns, eps, imp_exp = rows.T

    assert generation.max() > 0 and storage.max() > 0  # data/example has generators and storage
    assert np.allclose(p_base, generation - storage - demand + pns - eps + imp_exp, atol=1e-6)


def test_max_line_loading_matches_ptdf_with_reduced_limits(tmp_path, case_study):
    config = write_settings(tmp_path / "settings.yml", case_study, {"nodes": {"mode": "list", "list": ["Node_3", "Node_5"]}, "network": {"max_line_loading": 0.7}})

    assert oe.main(["--config", str(config), "--output", str(tmp_path / "run")]) == 0

    with sqlite3.connect(tmp_path / "run" / "envelopes.sqlite") as connection:
        pmax, p_limit = np.array(connection.execute("SELECT pmax, p_limit FROM line").fetchall()).T
        meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
    assert np.allclose(p_limit, 0.7 * pmax) and meta["max_line_loading"] == "0.7"
    for node in ("Node_3", "Node_5"):
        envelope = read_envelope(tmp_path / "run", node)
        lower, upper = _ptdf_envelope(tmp_path / "run", case_study, node, 0.7)
        assert np.allclose(envelope["p_max"], upper, atol=1e-2)
        assert np.allclose(envelope["p_min"], lower, atol=1e-2)


CONNECTED = ["Node_1", "Node_3", "Node_4", "Node_5", "Node_6", "Node_7"]  # Node_8 and Node_9 have no line


def run_joint(folder: Path, case_study: Path, curtailment_cost: float) -> Path:
    config = write_settings(folder / "settings.yml", case_study, {"nodes": {"mode": "list", "list": CONNECTED}, "envelope": {"method": "joint", "curtailment_cost": curtailment_cost}})
    assert oe.main(["--config", str(config), "--output", str(folder / "run")]) == 0
    return folder / "run"


def read_joint(run: Path) -> dict:
    with sqlite3.connect(run / "envelopes.sqlite") as connection:
        target = {bound: np.frombuffer(blob, "<f4").astype(float) for bound, blob in connection.execute("SELECT bound, target FROM joint_target")}
        reduction = {(node, bound): np.frombuffer(blob, "<f4").astype(float) for node, bound, blob in connection.execute("SELECT node, bound, reduction FROM joint_reduction")}
        shared = {row[0] for row in connection.execute("SELECT DISTINCT node FROM balancing_exchange")} | {row[0] for row in connection.execute("SELECT DISTINCT node FROM envelope_line_flow")}
        flows = {(bound, i, j, c): np.frombuffer(blob, "<f4").astype(float) for bound, i, j, c, blob in connection.execute("SELECT bound, i, j, c, flow FROM envelope_line_flow")}
        meta = dict(connection.execute("SELECT key, value FROM meta").fetchall())
    return {"target": target, "reduction": reduction, "shared": shared, "flows": flows, "meta": meta}


def test_joint_envelope_with_high_curtailment_cost_is_uniform(tmp_path, case_study):
    run = run_joint(tmp_path, case_study, 1e4)

    joint = read_joint(run)
    status = json.loads((run / "status.json").read_text())
    base_flows, pmax, sensitivity = _network(run, case_study, CONNECTED)
    lower, upper = _envelope_of(base_flows, pmax, sensitivity.sum(axis=1))  # All nodes inject the same power
    assert status["done"] == status["total"] == 2 and joint["shared"] == {"*"}
    assert joint["meta"]["envelope_method"] == "joint" and float(joint["meta"]["curtailment_cost"]) == 1e4
    assert np.allclose(joint["target"]["max"], upper, atol=1e-2) and np.allclose(joint["target"]["min"], lower, atol=1e-2)
    for node in CONNECTED:
        envelope = read_envelope(run, node)
        assert np.allclose(envelope["p_max"], upper, atol=1e-2) and np.allclose(envelope["p_min"], lower, atol=1e-2)
        assert np.allclose(joint["reduction"][(node, "max")], 0, atol=1e-2) and np.allclose(joint["reduction"][(node, "min")], 0, atol=1e-2)


def test_joint_envelope_reduces_single_nodes_and_keeps_network_feasible(tmp_path, case_study):
    run = run_joint(tmp_path, case_study, 0.5)

    joint = read_joint(run)
    base_flows, pmax, sensitivity = _network(run, case_study, CONNECTED)
    uniform_lower, uniform_upper = _envelope_of(base_flows, pmax, sensitivity.sum(axis=1))
    with sqlite3.connect(run / "envelopes.sqlite") as connection:
        line_ids = connection.execute("SELECT i, j, c FROM line ORDER BY rowid").fetchall()
    for bound, sign in (("max", -1), ("min", 1)):
        target = joint["target"][bound]
        values = np.array([read_envelope(run, node)["p_" + bound] for node in CONNECTED])
        reduction = np.array([joint["reduction"][(node, bound)] for node in CONNECTED])
        assert np.allclose(values, target + sign * reduction, atol=1e-3)
        assert np.all(reduction >= -1e-6) and np.all(reduction <= np.abs(target) + 1e-3)  # Artificial demand cancels at most the target
        # At least as good as the uniform envelope, which is feasible without artificial demand
        uniform = uniform_upper if bound == "max" else -uniform_lower
        assert np.all(-sign * values.sum(axis=0) - 0.5 * reduction.sum(axis=0) >= len(CONNECTED) * uniform - 1e-2)
        # Line flows follow the DC power flow of the node injections and stay within the capacities
        flows = np.array([joint["flows"][(bound, i, j, c)] for i, j, c in line_ids])
        assert np.allclose(flows, base_flows + sensitivity @ values, atol=1e-2)
        assert np.all(np.abs(flows) <= pmax[:, None] + 1e-2)
    assert np.any(joint["target"]["max"] > uniform_upper + 1e-2)  # Low curtailment cost: some nodes are reduced in favour of the others


def test_base_sqlite_contains_model_results(tmp_path, case_study):
    config = write_settings(tmp_path / "settings.yml", case_study, {"nodes": {"mode": "single", "list": ["Node_3"]}, "time": {"k_start": "k0002", "k_end": "k0003"}, "output": {"base_sqlite": True}})

    assert oe.main(["--config", str(config), "--output", str(tmp_path / "run")]) == 0

    with sqlite3.connect(tmp_path / "run" / "base.sqlite") as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"vLineP", "vGenP", "pDemandP"} <= tables


def test_parallel_run_matches_serial_run(tmp_path, case_study, example_run):
    config = write_settings(tmp_path / "settings.yml", case_study, {"parallel": {"cores": 3}})

    assert oe.main(["--config", str(config), "--output", str(tmp_path / "run")]) == 0

    status = json.loads((tmp_path / "run" / "status.json").read_text())
    assert status["state"] == "finished" and status["workers"] == 3 and status["done"] == status["total"] == 2 * 8
    assert not (tmp_path / "run" / "base_values.pkl").exists()
    with sqlite3.connect(tmp_path / "run" / "envelopes.sqlite") as parallel, sqlite3.connect(example_run / "envelopes.sqlite") as serial:
        nodes = [row[0] for row in serial.execute("SELECT DISTINCT node FROM envelope ORDER BY node")]
        assert [row[0] for row in parallel.execute("SELECT DISTINCT node FROM envelope ORDER BY node")] == nodes
        flows = "SELECT node, bound, i, j, c, flow FROM envelope_line_flow ORDER BY node, bound, i, j, c"
        assert [row[:5] for row in parallel.execute(flows)] == [row[:5] for row in serial.execute(flows)]
        serial_flows = {(node, bound, f"{i}|{j}|{c}"): np.frombuffer(flow, "<f4") for node, bound, i, j, c, flow in serial.execute(flows)}
        pmax = {f"{i}|{j}|{c}": value for i, j, c, value in serial.execute("SELECT i, j, c, pmax FROM line")}
    for node in nodes:
        expected, actual = read_envelope(example_run, node), read_envelope(tmp_path / "run", node)
        for key in ("p_min", "p_max", "hub_min", "hub_max"):
            assert np.allclose(actual[key], expected[key], atol=1e-4), (node, key)
        for bound in ("min", "max"):
            for index, (limit, reference) in enumerate(zip(actual[f"limit_{bound}"], expected[f"limit_{bound}"])):
                # With several lines at their limit, another LP path may name another one of them
                assert limit == reference or abs(serial_flows[(node, bound, limit)][index]) >= pmax[limit] * (1 - 1e-3), (node, bound, index)


def test_restore_variable_values_matches_indices_in_other_order():
    def model(order):
        block = pyo.ConcreteModel()
        block.x = pyo.Var(order)
        block.y = pyo.Var()
        return block

    source = model(["a", "b", "c"])
    for key, value in zip("abc", (1.0, 2.0, None)):
        source.x[key].value = value
    source.y.value = 7.0
    target = model(["c", "a", "b"])

    oe.restore_variable_values(target, oe.variable_values(source))

    assert [target.x[key].value for key in "abc"] == [1.0, 2.0, None] and target.y.value == 7.0
    with pytest.raises(oe.EnvelopeError):
        oe.restore_variable_values(model(["a", "b", "d"]), oe.variable_values(source))


def test_solver_threads_only_limit_gurobi_without_own_setting():
    assert oe.solver_threads("gurobi", {"TimeLimit": 60}, 4) == {"TimeLimit": 60, "Threads": 4}
    assert oe.solver_threads("gurobi", {"threads": 2}, 4) == {"threads": 2}
    assert oe.solver_threads("highs", {}, 4) == {}
    assert oe.solver_threads("gurobi", {}, None) == {}
