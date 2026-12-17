import pyomo.environ as pyo
import pytest

from LEGO.modules import demandSideManagement


def _build_constraint_model():
    model = pyo.ConcreteModel()
    model.rp = pyo.Set(initialize=["rp1"])
    model.k = pyo.Set(initialize=["k1", "k2", "k3", "k4"], ordered=True)
    model.i = pyo.Set(initialize=["bus1"])
    model.A = pyo.Set(dimen=3, initialize=[])
    model.D = pyo.Set(dimen=3, initialize=[])
    model.vDemandAnticipated = pyo.Var(model.rp, model.k, model.i)
    model.vDemandDelayed = pyo.Var(model.rp, model.k, model.i)
    model.vDemandAnticipatedShift = pyo.Var(model.A, model.i)
    model.vDemandDelayedShift = pyo.Var(model.D, model.i)
    model.vDemandDeferral = pyo.Var(model.rp, model.k, model.i)
    model.bAnticipate = pyo.Var(model.rp, model.k, model.i, within=pyo.Binary)
    model.bDelay = pyo.Var(model.rp, model.k, model.i, within=pyo.Binary)
    model.pMaxAnticipatedDemand = pyo.Param(
        model.rp, model.k, model.i, initialize=1
    )
    model.pMaxDelayedDemand = pyo.Param(model.rp, model.k, model.i, initialize=1)

    demandSideManagement.add_constraints.__wrapped__(model, None)
    return model


def test_deferral_bounds_use_cyclic_timestep_windows():
    model = _build_constraint_model()
    rp, bus, k4 = "rp1", "bus1", "k4"

    model.vDemandAnticipated[rp, "k1", bus].value = 1
    model.vDemandAnticipated[rp, "k2", bus].value = 2
    model.vDemandDeferral[rp, k4, bus].value = 3
    constraint = model.eDemandDeferralUpperFutureAnticipated[rp, k4, bus]
    assert pyo.value(constraint.body) == pytest.approx(0)
    assert pyo.value(constraint.upper) == 0

    model.vDemandDelayed[rp, k4, bus].value = 0.25
    model.vDemandDelayed[rp, "k3", bus].value = 0.75
    model.vDemandDeferral[rp, k4, bus].value = 1
    constraint = model.eDemandDeferralUpperPastDelayed[rp, k4, bus]
    assert pyo.value(constraint.body) == pytest.approx(0)

    model.vDemandDelayed[rp, "k1", bus].value = 1.5
    model.vDemandDelayed[rp, "k2", bus].value = 2.5
    model.vDemandDeferral[rp, k4, bus].value = -4
    constraint = model.eDemandDeferralLowerFutureDelayed[rp, k4, bus]
    assert pyo.value(constraint.body) == pytest.approx(0)
    assert pyo.value(constraint.lower) == 0

    model.vDemandAnticipated[rp, k4, bus].value = 0.3
    model.vDemandAnticipated[rp, "k3", bus].value = 0.7
    model.vDemandDeferral[rp, k4, bus].value = -1
    constraint = model.eDemandDeferralLowerPastAnticipated[rp, k4, bus]
    assert pyo.value(constraint.body) == pytest.approx(0)


def test_binary_gates_make_up_and_down_shifting_mutually_exclusive():
    model = _build_constraint_model()
    index = ("rp1", "k1", "bus1")

    model.bAnticipate[index].value = 1
    model.bDelay[index].value = 0
    model.vDemandAnticipated[index].value = 1
    model.vDemandDelayed[index].value = 0
    assert pyo.value(model.eAnticipateLimit[index].body) == pytest.approx(0)
    assert pyo.value(model.eDelayLimit[index].body) == pytest.approx(0)
    assert pyo.value(model.eNoBoth[index].body) == 1

    model.bDelay[index].value = 1
    assert pyo.value(model.eNoBoth[index].body) == 2
    assert pyo.value(model.eNoBoth[index].upper) == 1
