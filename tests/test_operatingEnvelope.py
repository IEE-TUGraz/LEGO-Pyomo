import json
import shutil
import sqlite3
from pathlib import Path

import numpy as np
import openpyxl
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
        exchange = dict(connection.execute("SELECT bound, p_hub FROM balancing_exchange WHERE node = ?", (node,)).fetchall())
        limits = connection.execute("SELECT limit_min, limit_max FROM envelope e JOIN timestep t ON e.rp = t.rp AND e.k = t.k WHERE e.node = ? ORDER BY t.idx", (node,)).fetchall()
    values = np.array(rows, dtype=float)
    return {"p_min": values[:, 0], "p_max": values[:, 1], "p_base": values[:, 2], "limit_min": [row[0] for row in limits], "limit_max": [row[1] for row in limits],
            "hub_min": np.frombuffer(exchange["min"], "<f4"), "hub_max": np.frombuffer(exchange["max"], "<f4")}


@pytest.fixture(scope="module")
def example_run(tmp_path_factory, case_study) -> Path:
    folder = tmp_path_factory.mktemp("operatingEnvelope")
    assert oe.main(["--config", str(write_settings(folder / "settings.yml", case_study)), "--output", str(folder / "run")]) == 0
    return folder / "run"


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


def _ptdf_envelope(run: Path, case_study: Path, node: str) -> tuple[np.ndarray, np.ndarray]:
    """Independent reference: with the dispatch fixed, the DC power flow is linear in the additional injection."""
    cs = CaseStudy(str(case_study) + "/")
    with sqlite3.connect(run / "envelopes.sqlite") as connection:
        lines = connection.execute("SELECT i, j, c, pmax FROM line").fetchall()
        flows = {(i, j, c): np.frombuffer(flow, "<f4").astype(float) for i, j, c, flow in connection.execute("SELECT i, j, c, flow FROM base_line_flow")}
    buses = sorted({bus for i, j, _, _ in lines for bus in (i, j)} | {node, HUB_NODE})
    position = {bus: index for index, bus in enumerate(buses)}
    incidence = np.zeros((len(lines), len(buses)))
    susceptance = np.zeros(len(lines))
    for index, (i, j, c, _) in enumerate(lines):
        incidence[index, position[i]], incidence[index, position[j]] = 1, -1
        susceptance[index] = 1 / (cs.dPower_Network.loc[(i, j, c), "pXline"] * cs.dPower_Network.loc[(i, j, c), "pRatio"])
    injection = np.zeros(len(buses))
    injection[position[node]], injection[position[HUB_NODE]] = 1, -1
    keep = [index for index in range(len(buses)) if index != position[HUB_NODE]]
    b_matrix = incidence.T @ np.diag(susceptance) @ incidence
    theta = np.zeros(len(buses))
    theta[keep] = np.linalg.lstsq(b_matrix[np.ix_(keep, keep)], injection[keep], rcond=None)[0]
    sensitivity = susceptance * (incidence @ theta)  # Change of line flows per MW at the node

    base_flows = np.array([flows[(i, j, c)] for i, j, c, _ in lines])
    pmax = np.array([pmax for _, _, _, pmax in lines])[:, None]
    dF = sensitivity[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        upper = np.where(dF > 1e-9, (pmax - base_flows) / dF, np.where(dF < -1e-9, (-pmax - base_flows) / dF, np.inf)).min(axis=0)
        lower = np.where(dF > 1e-9, (-pmax - base_flows) / dF, np.where(dF < -1e-9, (pmax - base_flows) / dF, -np.inf)).max(axis=0)
    return lower, upper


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
