from types import SimpleNamespace

import pandas as pd
import pyomo.environ as pyo
from openpyxl import load_workbook

from InOutModule.CaseStudyReport import _shift_plot_points, write_case_report


def test_case_report_contains_solution_and_chart(tmp_path):
    model = pyo.ConcreteModel()
    model.rp = pyo.Set(initialize=["rp1"], ordered=True)
    model.k = pyo.Set(initialize=["h1", "h2", "h3"], ordered=True)
    model.i = pyo.Set(initialize=["bus"], ordered=True)
    model.g = pyo.Set(initialize=["gen", "unused"], ordered=True)
    model.thermalGenerators = pyo.Set(initialize=["gen"])
    model.storageUnits = pyo.Set(initialize=[])
    model.pWeight_rp = pyo.Param(model.rp, initialize={"rp1": 3})
    model.pWeight_k = pyo.Param(
        model.k, initialize={"h1": 1, "h2": 2, "h3": 1}
    )
    model.pDemandP = pyo.Param(model.rp, model.k, model.i, initialize=1)
    model.vDemandAnticipated = pyo.Var(
        model.rp,
        model.k,
        model.i,
        initialize={
            ("rp1", "h1", "bus"): 0.5,
            ("rp1", "h2", "bus"): 0.25,
            ("rp1", "h3", "bus"): 0,
        },
    )
    model.vDemandDelayed = pyo.Var(
        model.rp,
        model.k,
        model.i,
        initialize={
            ("rp1", "h1", "bus"): 0.25,
            ("rp1", "h2", "bus"): 0.5,
            ("rp1", "h3", "bus"): 0,
        },
    )
    model.bAnticipate = pyo.Var(
        model.rp,
        model.k,
        model.i,
        within=pyo.Binary,
        initialize=0,
    )
    model.bDelay = pyo.Var(
        model.rp,
        model.k,
        model.i,
        within=pyo.Binary,
        initialize=0,
    )
    model.bAnticipate["rp1", "h1", "bus"].value = 1
    model.bDelay["rp1", "h1", "bus"].value = 0
    model.bAnticipate["rp1", "h2", "bus"].value = 0
    model.bDelay["rp1", "h2", "bus"].value = 1
    model.pCostAnticipated = pyo.Param(model.rp, model.k, model.i, initialize=100)
    model.pCostDelayed = pyo.Param(model.rp, model.k, model.i, initialize=200)
    model.pExisUnits = pyo.Param(model.g, initialize={"gen": 1, "unused": 0})
    model.pEnabInv = pyo.Param(model.g, initialize={"gen": 1, "unused": 0})
    model.pMaxInvest = pyo.Param(model.g, initialize={"gen": 1, "unused": 0})
    model.vGenInvest = pyo.Var(model.g, initialize={"gen": 1, "unused": 0})
    model.vGenP = pyo.Var(
        model.rp,
        model.k,
        model.g,
        initialize={
            ("rp1", "h1", "gen"): 3,
            ("rp1", "h2", "gen"): 3,
            ("rp1", "h3", "gen"): 3,
            ("rp1", "h1", "unused"): 0,
            ("rp1", "h2", "unused"): 0,
            ("rp1", "h3", "unused"): 0,
        },
    )
    model.vPNS = pyo.Var(
        model.rp,
        model.k,
        model.i,
        initialize={
            ("rp1", "h1", "bus"): 0.1,
            ("rp1", "h2", "bus"): 0,
            ("rp1", "h3", "bus"): 0,
        },
    )
    model.vConsump = pyo.Var(model.rp, model.k, model.storageUnits)
    model.A = pyo.Set(dimen=3, initialize=[("rp1", "h2", "h1")])
    model.D = pyo.Set(dimen=3, initialize=[("rp1", "h1", "h2")])
    model.vDemandAnticipatedShift = pyo.Var(
        model.A, model.i, initialize={("rp1", "h2", "h1", "bus"): 0.5}
    )
    model.vDemandDelayedShift = pyo.Var(
        model.D, model.i, initialize={("rp1", "h1", "h2", "bus"): 0.25}
    )
    case_study = SimpleNamespace(
        data_folder="sample",
        do_not_scale_units=False,
        power_scaling_factor=1e-3,
        cost_scaling_factor=1e-6,
        dPower_Parameters={"pEnableDSM": True, "pEnableStorage": False},
        dPower_ThermalGen=pd.DataFrame(index=["gen"]),
        dPower_VRES=None,
        dPower_Storage=pd.DataFrame(index=[]),
        dPower_Network=pd.DataFrame(
            {"pTecRepr": ["SN"], "pEnableInvest": [False]},
            index=pd.MultiIndex.from_tuples([("bus", "bus", "1")]),
        ),
    )

    report_path = write_case_report(
        model,
        case_study,
        {"model_building": 1.2, "model_solving": 3.4},
        42.0,
        pyo.TerminationCondition.optimal,
        tmp_path / "report.xlsx",
    )

    workbook = load_workbook(report_path)
    assert {
        "Summary",
        "Assets and investments",
        "DSM shifts",
        "DSM timestep activity",
        "Non-supplied power",
        "Generation data",
        "Generation chart",
    } <= set(workbook.sheetnames)
    summary = dict(workbook["Summary"].iter_rows(min_row=2, values_only=True))
    assert summary["Case structure"] == "Single Node"
    assert summary["Optimal solution value (Million €)"] == 42.0
    assert summary["DSM shifting time Tau (timesteps)"] == 1
    assert summary["Anticipated shifted energy (GWh)"] == 1.5
    assert summary["Delayed shifted energy (GWh)"] == 1.5
    assert summary["Total DSM shifting cost (Million €)"] == 1050.0
    assert summary["Weighted non-supplied energy (GWh)"] == 0.3
    assert summary["Anticipated shift amount (GW)"] == 0.5
    assert summary["Delayed shift amount (GW)"] == 0.25
    assert summary["Source timesteps with both shift types"] == 0
    assert summary["Bus-timestep records with both binary variables active"] == 0
    assert summary["Binary-variable overlaps (RP | timestep | bus)"] == ""
    assert workbook["Non-supplied power"]["D1"].value == "Non-supplied power (GW)"
    assert workbook["Non-supplied power"]["D2"].value == 0.1
    assert workbook["DSM shifts"]["F1"].value == "Shift amount (GW)"
    assert workbook["DSM shifts"]["G1"].value == "Weighted shifted energy (GWh)"
    assert workbook["DSM shifts"]["H1"].value == "Weighted cost (Million €)"
    assert workbook["DSM shifts"].max_row == 3
    for worksheet in workbook.worksheets:
        assert not worksheet.tables
        assert worksheet.auto_filter.ref is None
    assert workbook["Generation data"].max_column == 6
    assert workbook["Generation data"]["D1"].value == "gen (GW)"
    assert workbook["Generation data"]["E1"].value == "Original demand (GW)"
    assert workbook["Generation data"]["F1"].value == "Demand with DSM (GW)"
    assert workbook["Generation data"]["D2"].value == 3.0
    assert workbook["Generation data"]["E2"].value == 1.0
    assert workbook["Generation data"]["F2"].value == 1.0
    assert workbook["DSM shifts"]["F2"].value == 0.5
    assert workbook["DSM shifts"]["G2"].value == 1.5
    activity_sheet = workbook["DSM timestep activity"]
    assert activity_sheet["D1"].value == "Anticipated/inflow d+ (GW)"
    assert activity_sheet["E1"].value == "Delayed/outflow d- (GW)"
    assert activity_sheet["H1"].value == "Both binary variables active"
    assert activity_sheet["D2"].value == 0.5
    assert activity_sheet["E2"].value == 0.25
    assert activity_sheet["F2"].value == 1
    assert activity_sheet["G2"].value == 0
    assert activity_sheet["H2"].value is False
    assert workbook["DSM shifts"]["I1"].value == (
        "Both shift types from source timestep"
    )
    assert not workbook["Generation chart"]._charts
    assert len(workbook["Generation chart"]._images) == 1
    assert workbook["Generation chart"]._images[0].format == "png"
    generation_sheet = workbook["Generation data"]
    generation_headers = list(
        next(generation_sheet.iter_rows(min_row=1, max_row=1, values_only=True))
    )
    generation_data = list(
        generation_sheet.iter_rows(min_row=2, values_only=True)
    )
    coincident_shifts = [
        ["rp1", "h1", "h2", "bus", "Delaying", 0.25, 0.25, 0, False],
        ["rp1", "h1", "h3", "other bus", "Delaying", 0.1, 0.1, 0, False],
    ]
    marker_points = _shift_plot_points(
        generation_headers, generation_data, coincident_shifts, "Delaying"
    )
    assert len(marker_points) == 2
    assert marker_points[0][:2] != marker_points[1][:2]


def test_case_report_separates_representative_period_plots_and_storage_state(tmp_path):
    model = pyo.ConcreteModel()
    model.rp = pyo.Set(initialize=["rp1", "rp2"], ordered=True)
    model.k = pyo.Set(initialize=["h1", "h2"], ordered=True)
    model.i = pyo.Set(initialize=["bus"], ordered=True)
    model.g = pyo.Set(initialize=["gen", "battery", "long"], ordered=True)
    model.storageUnits = pyo.Set(initialize=["battery", "long"])
    model.intraStorageUnits = pyo.Set(initialize=["battery"])
    model.interStorageUnits = pyo.Set(initialize=["long"])
    model.movingWindowP = pyo.Set(initialize=["p1", "p2"], ordered=True)
    model.pWeight_rp = pyo.Param(model.rp, initialize=1)
    model.pWeight_k = pyo.Param(model.k, initialize=1)
    model.pDemandP = pyo.Param(model.rp, model.k, model.i, initialize=1)
    model.vDemand = pyo.Expression(
        model.rp,
        model.k,
        model.i,
        rule=lambda m, rp, k, bus: 0.8 if k == "h1" else 1.2,
    )
    model.vGenP = pyo.Var(
        model.rp,
        model.k,
        model.g,
        initialize=lambda m, rp, k, generator: 2 if generator == "gen" else 0,
    )
    model.vPNS = pyo.Var(model.rp, model.k, model.i, initialize=0)
    model.vConsump = pyo.Var(model.rp, model.k, model.storageUnits, initialize=0)
    model.vStIntraRes = pyo.Var(
        model.rp, model.k, model.intraStorageUnits, initialize=3
    )
    model.vStInterRes = pyo.Var(
        model.movingWindowP,
        model.interStorageUnits,
        initialize={("p1", "long"): 4, ("p2", "long"): 5},
    )
    case_study = SimpleNamespace(
        data_folder="sample",
        do_not_scale_units=False,
        power_scaling_factor=1e-3,
        cost_scaling_factor=1e-6,
        dPower_Parameters={"pEnableDSM": False, "pEnableStorage": True},
        dPower_ThermalGen=pd.DataFrame(index=[]),
        dPower_VRES=None,
        dPower_Storage=pd.DataFrame(index=[]),
        dPower_Network=None,
    )

    report_path = write_case_report(
        model,
        case_study,
        {"model_building": 1.0, "model_solving": 1.0},
        1.0,
        pyo.TerminationCondition.optimal,
        tmp_path / "report.xlsx",
    )

    workbook = load_workbook(report_path)
    generation_sheet = workbook["Generation data"]
    assert generation_sheet["E2"].value == 1.0
    assert generation_sheet["F2"].value == 0.8
    assert generation_sheet["G1"].value == "battery SoC (GWh)"
    assert generation_sheet["G2"].value == 3.0
    assert len(workbook["Generation chart"]._images) == 2
    assert len(workbook["Storage state"]._images) == 1
