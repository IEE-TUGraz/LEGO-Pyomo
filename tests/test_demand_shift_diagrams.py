import pyomo.environ as pyo
from openpyxl import Workbook, load_workbook

from LEGO.modules.demandSideManagement import (
    add_demand_shift_diagrams_to_excel,
)


def test_add_demand_shift_diagrams_to_excel(tmp_path):
    model = pyo.ConcreteModel()
    model.rp = pyo.Set(initialize=["rp01"])
    model.k = pyo.Set(initialize=["k1", "k2", "k3"], ordered=True)
    model.i = pyo.Set(initialize=["bus1"])
    model.A = pyo.Set(
        dimen=3,
        initialize=[("rp01", "k3", "k2"), ("rp01", "k2", "k1")],
    )
    model.D = pyo.Set(dimen=3, initialize=[("rp01", "k1", "k3")])
    model.vDemandAnticipatedShift = pyo.Var(model.A, model.i, initialize=0)
    model.vDemandDelayedShift = pyo.Var(model.D, model.i, initialize=0)
    model.vDemandAnticipatedShift["rp01", "k3", "k2", "bus1"].value = 1.5
    model.vDemandDelayedShift["rp01", "k1", "k3", "bus1"].value = 0.75

    workbook_path = tmp_path / "model.xlsx"
    Workbook().save(workbook_path)

    sheet_names = add_demand_shift_diagrams_to_excel(model, str(workbook_path))

    workbook = load_workbook(workbook_path)
    assert sheet_names == ["DSM_rp01"]
    assert len(workbook["DSM_rp01"]._images) == 1
    workbook.close()
