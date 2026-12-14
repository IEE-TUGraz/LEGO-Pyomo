import typing

import pandas as pd
import pyomo.environ as pyo

from InOutModule.CaseStudy import CaseStudy
from InOutModule.printer import Printer
from LEGO import LEGO, LEGOUtilities

printer = Printer.getInstance()


@LEGOUtilities.safetyCheck_AddElementDefinitionsAndBounds
def add_element_definitions_and_bounds(model: pyo.ConcreteModel, cs: CaseStudy) -> typing.Tuple[list[pyo.Var], list[pyo.Var]]:
    # Lists for defining stochastic behavior. First stage variables are common for all scenarios, second stage variables are scenario-specific.
    first_stage_variables = []
    second_stage_variables = []

    # Sets

    #TODO: Add sets for new storage formulation
    n_rp = sorted({(f"n{(int(p[1:]) - 1) // 24 + 1:0>4}", rp) for p, rp in {(p, rp) for p, rp, _ in model.hindex}})
    model.n = pyo.Set(doc='Chronological periods for LDES', initialize=sorted({n for (n, _) in n_rp}))
    model.n_rp = pyo.Set(doc="Mapping from n to rp", within=model.n * model.rp, initialize=n_rp)
    model.n_rp_dict = {n: rp for (n, rp) in model.n_rp}
    #------

    #TODO: Keep existing sets for storage formulation
    storageUnits = cs.dPower_Storage.index.tolist()
    model.storageUnits = pyo.Set(doc='Storage units', initialize=storageUnits)
    LEGO.addToSet(model, "g", storageUnits)
    model.gi_storage = pyo.Set(doc="Storage unit g connected to node i", initialize=cs.dPower_Storage['i'].astype(str).items(), within=model.storageUnits * model.i)
    LEGO.addToSet(model, "gi", cs.dPower_Storage.reset_index().set_index(['g', 'i']).index)  # Note: Add gi after g since it depends on g
    model.longDurationEnergyStorageUnits = pyo.Set(doc='Long-duration storage units (subset of storage units)', initialize=cs.dPower_Storage[cs.dPower_Storage['IsLDES'] == 1].index.tolist(), within=model.storageUnits)
    LEGO.addToSet(model, "tec", cs.dPower_Storage['tec'].unique().tolist())
    LEGO.addToSet(model, "gtec", cs.dPower_Storage.reset_index().set_index(['g', 'tec']).index)

    model.intraStorageUnits = pyo.Set(doc='Intra-day storage units (subset of storage units)', initialize=model.storageUnits if len(model.rp) == 1 else (model.storageUnits - model.longDurationEnergyStorageUnits), within=model.storageUnits)
    model.interStorageUnits = pyo.Set(doc='Inter-day storage units (subset of storage units)', initialize=model.longDurationEnergyStorageUnits if len(model.rp) > 1 else [], within=model.storageUnits)
    model.hydroStorageUnits = pyo.Set(doc='Hydro storage units (subset of storage units)', initialize=cs.dPower_Storage[cs.dPower_Storage['tec'].str.lower() == "hydro"].index.tolist(), within=model.storageUnits)
    if len(model.hydroStorageUnits) > 0:
        printer.information(f"The following storage units are hydro storage units: {list(model.hydroStorageUnits)}")
    else:
        printer.information("No hydro storage units defined.")

    # Subset of p with only the elements at 'movingWindow' intervals
    model.movingWindowP = pyo.Set(doc='Set of periods at moving window intervals', initialize=[p for p in model.p if model.p.ord(p) % model.pMovWindow == 0])

    # Parameters
    model.pEnableChDisPower = cs.dPower_Parameters['pEnableChDisPower']  # Avoid simultaneous charging and discharging
    model.pFixStInterResToIniReserve = cs.dPower_Parameters['pFixStInterResToIniReserve']  # True: vStInterRes[lastPeriod] == IniReserve, False: vStInterRes[lastPeriod] >= IniReserve
    model.pReprPeriodEdgeHandlingIntraDayStorage = cs.dPower_Parameters["pReprPeriodEdgeHandlingIntraDayStorage"]
    model.pE2PRatio = pyo.Param(model.storageUnits, initialize=cs.dPower_Storage['Ene2PowRatio'], doc='Energy to power ratio of storage unit g')
    model.pMinReserve = pyo.Param(model.storageUnits, initialize=cs.dPower_Storage['MinReserve'] * cs.dPower_Storage['MaxProd'] * cs.dPower_Storage['Ene2PowRatio'], doc='Minimum reserve of storage unit g [energy]')
    model.pIniReserve = pyo.Param(model.storageUnits, initialize=cs.dPower_Storage['IniReserve'] * cs.dPower_Storage['MaxProd'] * cs.dPower_Storage['Ene2PowRatio'], doc='Initial reserve of storage unit g [energy]')
    model.pMaxReserve = pyo.Param(model.storageUnits, initialize=cs.dPower_Storage['MaxProd'] * cs.dPower_Storage['Ene2PowRatio'], doc='Maximum reserve of storage unit g [energy]')
    model.pDisEffic = pyo.Param(model.storageUnits, initialize=cs.dPower_Storage['DisEffic'], doc='Discharge efficiency of storage unit g [%, 0-1]')
    model.pChEffic = pyo.Param(model.storageUnits, initialize=cs.dPower_Storage['ChEffic'], doc='Charge efficiency of storage unit g [%, 0-1]')

    #TODO: Add new parameters for storage formulation
    model.pSelfDis = pyo.Param(model.storageUnits, initialize=cs.dPower_Storage['SelfDischarge'], doc='Self discharge of storage unit [%, 0-1]')
    #--------

    dInflows = []
    for g in model.hydroStorageUnits:
        if cs.dPower_Inflows is not None and g in cs.dPower_Inflows.index.get_level_values("g"):
            dInflows.append(cs.dPower_Inflows.loc[(slice(None), slice(None), g), 'value'])
    dInflows = pd.concat(dInflows, axis=0) if len(dInflows) > 0 else pd.Series(dtype=float)
    model.pStorageInflows = pyo.Param(model.rp, model.k, model.storageUnits, initialize=dInflows, doc="Inflows of long-duration energy storage units [energy/timestep]", default=0)

    model.pMaxCons = pyo.Param(model.storageUnits, initialize=cs.dPower_Storage['MaxCons'], doc='Maximum consumption of storage unit [power]')

    LEGO.addToParameter(model, "pMaxProd", cs.dPower_Storage['MaxProd'])
    LEGO.addToParameter(model, "pMinProd", cs.dPower_Storage['MinProd'])
    LEGO.addToParameter(model, "pExisUnits", cs.dPower_Storage['ExisUnits'])

    LEGO.addToParameter(model, "pOMVarCost", cs.dPower_Storage['pOMVarCostEUR'])
    LEGO.addToParameter(model, "pMaxInvest", cs.dPower_Storage['MaxInvest'])
    LEGO.addToParameter(model, "pEnabInv", cs.dPower_Storage['EnableInvest'])
    LEGO.addToParameter(model, "pInvestCost", cs.dPower_Storage['InvestCostEUR'])

    LEGO.addToParameter(model, 'pMaxGenQ', cs.dPower_Storage['Qmax'])
    LEGO.addToParameter(model, 'pMinGenQ', cs.dPower_Storage['Qmin'])

    # Variables
    if model.pEnableChDisPower:
        model.bChargeDisCharge = pyo.Var(model.rp, model.k, model.storageUnits, doc='Binary variable for charging of storage unit g', domain=pyo.Binary)
        second_stage_variables += [model.bChargeDisCharge]

    model.vConsump = pyo.Var(model.rp, model.k, model.storageUnits, doc='Charging of storage unit g [power]', bounds=lambda model, rp, k, g: (0, model.pMaxCons[g] * (model.pExisUnits[g] + (model.pMaxInvest[g] * model.pEnabInv[g]))))
    second_stage_variables += [model.vConsump]

    #TODO: Rename
    model.vStorageIntra = pyo.Var(model.rp, model.k, model.intraStorageUnits, doc='Intra-reserve of storage unit g [energy]', bounds=lambda m, rp, k, g: (m.pMinReserve[g] * m.pExisUnits[g], m.pMaxReserve[g] * (m.pExisUnits[g] + (m.pMaxInvest[g] * m.pEnabInv[g]))))
    second_stage_variables += [model.vStIntraRes]

    #TODO: Rename and check indexing (here p)
    model.vStorageInter = pyo.Var(model.movingWindowP, model.interStorageUnits, doc='Inter-reserve of storage unit g [energy]', bounds=lambda m, p, g: (m.pMinReserve[g] * m.pExisUnits[g], m.pMaxReserve[g] * (m.pExisUnits[g] + (m.pMaxInvest[g] * m.pEnabInv[g]))))
    second_stage_variables += [model.vStInterRes]

    model.vStorageSpillage = pyo.Var(model.rp, model.k, model.hydroStorageUnits, doc='Spillage of hydro storage unit [power]', bounds=lambda m, rp, k, s: (0, (m.pMaxReserve[s] * (m.pExisUnits[s] + (m.pMaxInvest[s] * m.pEnabInv[s]))) + m.pStorageInflows[rp, k, s]))
    second_stage_variables += [model.vStorageSpillage]

    #TODO: Add new variables for storage formulation
    model.vStorageInter = pyo.Var(model.n, model.interStorageUnits, doc="Inter-period inventory of storage unit g [energy]", domain=pyo.NonNegativeReals)
    second_stage_variables += [model.vInter]

    model.vStorageDeltaIntra = pyo.Var(model.rp, model.k, model.interStorageUnits, doc="Intra-period inventory change of storage unit g [energy]")
    second_stage_variables += [model.vDeltaIntra]

    model.vStorageUpperEnv = pyo.Var(model.rp, model.interStorageUnits, doc="Intra-period inventory upper envelope [energy]", domain=pyo.NonNegativeReals)
    second_stage_variables += [model.vUpperEnv]

    model.vStorageLowerEnv = pyo.Var(model.rp, model.interStorageUnits, doc="Intra-period inventory lower envelope [energy]", domain=pyo.NonNegativeReals)
    second_stage_variables += [model.vLowerEnv]
    #----------------



    # NOTE: Return both first and second stage variables as a safety measure - only the first_stage_variables will actually be returned (rest will be removed by the decorator)
    return first_stage_variables, second_stage_variables


@LEGOUtilities.safetyCheck_addConstraints([add_element_definitions_and_bounds])
def add_constraints(model: pyo.ConcreteModel, cs: CaseStudy):
    @model.Constraint(model.rp, model.k, model.intraStorageUnits, doc='Intra-day reserve constraint for storage units')
    def eStIntraRes(m, rp, k, s):
        if len(m.rp) == 1:  # In single representative period case
            if m.k.ord(k) == 1:  # In the first time step, use initial reserve
                vStIntraRes_prev = m.pIniReserve[s] * (m.pExisUnits[s] + m.vGenInvest[s])
            else:  # Otherwise use previous time step
                vStIntraRes_prev = m.vStIntraRes[rp, m.k.prev(k), s]
        else:  # In multiple representative period case
            match m.pReprPeriodEdgeHandlingIntraDayStorage:
                case "notEnforced":
                    if m.k.ord(k) == 1:
                        return pyo.Constraint.Skip  # Don't enforce the constraint for the first time step at all
                    else:
                        vStIntraRes_prev = m.vStIntraRes[rp, m.k.prev(k), s]
                case "cyclic":
                    vStIntraRes_prev = m.vStIntraRes[rp, m.k.prevw(k), s]
                case "markov":
                    if m.k.ord(k) == 1:
                        vStIntraRes_prev = LEGOUtilities.markov_summand(m.rp, rp, False, m.k.prevw(k), m.vStIntraRes, cs.rpTransitionMatrixRelativeFrom, s)
                    else:
                        vStIntraRes_prev = m.vStIntraRes[rp, m.k.prev(k), s]
                case _:
                    raise ValueError(f"Unknown pReprPeriodEdgeHandlingIntraDayStorage: '{m.pReprPeriodEdgeHandlingIntraDayStorage}'")

        return (vStIntraRes_prev
                ==
                + m.vStIntraRes[rp, k, s]
                + m.vGenP[rp, k, s] * m.pWeight_k[k] / m.pDisEffic[s]
                - m.vConsump[rp, k, s] * m.pWeight_k[k] * m.pChEffic[s]
                - ((m.pStorageInflows[rp, k, s] - m.vStorageSpillage[rp, k, s]) if s in m.hydroStorageUnits else 0))

    if model.pEnableChDisPower:
        @model.Constraint(model.rp, model.k, model.storageUnits, ['charge', 'discharge'], doc='Enforce exclusive charge or discharge for storage units')
        def eExclusiveChargeDischarge(m, rp, k, s, direction):
            if direction == 'charge':
                return m.vConsump[rp, k, s] <= m.bChargeDisCharge[rp, k, s] * m.pMaxCons[s] * (m.pExisUnits[s] + m.pMaxInvest[s])
            elif direction == 'discharge':
                return m.vGenP[rp, k, s] <= (1 - m.bChargeDisCharge[rp, k, s]) * m.pMaxProd[s] * (m.pExisUnits[s] + m.pMaxInvest[s])
            else:
                raise ValueError(f"Unknown direction: '{direction}'")

    model.eStMaxProd_expr = pyo.Expression(model.rp, model.k, model.storageUnits, doc='Max production expression for storage units', rule=lambda model, rp, k, s: model.vGenP[rp, k, s] - model.vConsump[rp, k, s] - model.pMaxProd[s] * (model.pExisUnits[s] + model.vGenInvest[s]))
    model.eStMaxProd = pyo.Constraint(model.rp, model.k, model.storageUnits, doc='Max production constraint for storage units', rule=lambda model, rp, k, s: model.eStMaxProd_expr[rp, k, s] <= 0)

    model.eStMaxCons_expr = pyo.Expression(model.rp, model.k, model.storageUnits, doc='Max consumption expression for storage units', rule=lambda model, rp, k, s: model.vGenP[rp, k, s] - model.vConsump[rp, k, s] + model.pMaxCons[s] * (model.pExisUnits[s] + model.vGenInvest[s]))
    model.eStMaxCons = pyo.Constraint(model.rp, model.k, model.storageUnits, doc='Max consumption constraint for storage units', rule=lambda model, rp, k, s: model.eStMaxCons_expr[rp, k, s] >= 0)

    model.eStMaxIntraRes_expr = pyo.Expression(model.rp, model.k, model.intraStorageUnits, doc='Max intra-reserve expression for storage units', rule=lambda model, rp, k, s: model.vStIntraRes[rp, k, s] - model.pMaxReserve[s] * (model.pExisUnits[s] + model.vGenInvest[s]))
    model.eStMaxIntraRes = pyo.Constraint(model.rp, model.k, model.intraStorageUnits, doc='Max intra-reserve constraint for storage units', rule=lambda model, rp, k, s: model.eStMaxIntraRes_expr[rp, k, s] <= 0)

    model.eStMinIntraRes_expr = pyo.Expression(model.rp, model.k, model.intraStorageUnits, doc='Min intra-reserve expression for storage units', rule=lambda model, rp, k, s: model.vStIntraRes[rp, k, s] - model.pMinReserve[s] * (model.pExisUnits[s] + model.vGenInvest[s]))
    model.eStMinIntraRes = pyo.Constraint(model.rp, model.k, model.intraStorageUnits, doc='Min intra-reserve constraint for storage units', rule=lambda model, rp, k, s: model.eStMinIntraRes_expr[rp, k, s] >= 0)

    if len(model.rp) == 1:
        # If there is only one rp and k is the last period of the representative period, limit the final storage level to initial storage level
        model.eStFinIntraRes = pyo.Constraint(model.rp, [model.k.at(-1)], model.intraStorageUnits, doc='Final intra-reserve storage level constraint', rule=lambda m, rp, k, g: (m.vStIntraRes[rp, k, g] >= m.pIniReserve[g] * (m.pExisUnits[g] + m.vGenInvest[g])))

    if len(model.rp) > 1:  # Only add inter-day constraints if there are multiple representative periods
        model.eStMaxInterRes = pyo.Constraint(model.movingWindowP, model.interStorageUnits, doc='Max inter-reserve constraint for storage units', rule=lambda m, p, s: m.vStInterRes[p, s] <= m.pMaxReserve[s] * (m.pExisUnits[s] + m.vGenInvest[s]))
        model.eStMinInterRes = pyo.Constraint(model.movingWindowP, model.interStorageUnits, doc='Min inter-reserve constraint for storage units', rule=lambda m, p, s: m.vStInterRes[p, s] >= m.pMinReserve[s] * (m.pExisUnits[s] + m.vGenInvest[s]))

        model.eStFinInterRes = pyo.Constraint([model.movingWindowP.at(-1)], model.interStorageUnits, doc='Final inter-reserve storage level constraint', rule=lambda m, p, s: (m.vStInterRes[p, s] == m.pIniReserve[s] * (m.pExisUnits[s] + m.vGenInvest[s])) if model.pFixStInterResToIniReserve else (m.vStInterRes[p, s] >= m.pIniReserve[s] * (m.pExisUnits[s] + m.vGenInvest[s])))

        def eStInterRes_rule(model, p, storage_unit):
            if model.movingWindowP.ord(p) == 1:
                return model.vStInterRes[p, storage_unit] == model.pIniReserve[storage_unit] * (model.pExisUnits[storage_unit] + model.vGenInvest[storage_unit])
            else:
                hindex_list = list(model.hindex)
                relevant_hindeces = hindex_list[model.p.ord(p) - model.pMovWindow:model.p.ord(p)]
                hindex_count = pd.DataFrame(relevant_hindeces, columns=['p', 'rp', 'k']).groupby(['rp', 'k']).size()

                return (model.vStInterRes[model.movingWindowP.prev(p), storage_unit]
                        ==
                        model.vStInterRes[p, storage_unit]
                        + sum((+ model.vGenP[rp, k, storage_unit] * model.pWeight_k[k] / cs.dPower_Storage.loc[storage_unit, 'DisEffic']
                               - model.vConsump[rp, k, storage_unit] * model.pWeight_k[k] * cs.dPower_Storage.loc[storage_unit, 'ChEffic']
                               - model.pStorageInflows[rp, k, storage_unit])
                              * hindex_count.loc[rp, k] for rp, k in hindex_count.index)
                        + (0 if storage_unit not in model.hydroStorageUnits else sum(model.vStorageSpillage[rp, k, storage_unit] * model.pWeight_k[k] * hindex_count.loc[rp, k] for rp, k in hindex_count.index)))

        model.eStInterRes = pyo.Constraint(model.movingWindowP, model.longDurationEnergyStorageUnits, doc='Inter-day reserve constraint for storage units', rule=eStInterRes_rule)



    #TODO: Add new constraints for storage formulation
        # New storage formulation
        dur_rp = sum(pyo.value(model.pWeight_k[k]) for k in model.k)  # time steps k per rp,

        def eInter_rule(m, n, g):
            return (m.vInter[n, g]
                    ==
                    + ((1 - m.pSelfDis[g]) ** dur_rp) * m.vInter[m.n.prevw(n), g]
                    + m.vDeltaIntra[m.n_rp_dict[n], m.k.last(), g])

        model.eInter = pyo.Constraint(model.n, model.interStorageUnits, doc='Inter-period SOC constraint', rule=eInter_rule)

        def eDeltaIntra_rule(m, rp, k, g):
            if m.k.ord(k) == 1:
                return (m.vDeltaIntra[rp, k, g]
                        ==
                        + m.vConsump[rp, k, g] * m.pWeight_k[k] * m.pChEffic[g]
                        - m.vGenP[rp, k, g] * m.pWeight_k[k] / m.pDisEffic[g])
            else:
                return (m.vDeltaIntra[rp, k, g]
                        ==
                        + ((1 - m.pSelfDis[g]) ** m.pWeight_k[k]) * m.vDeltaIntra[rp, m.k.prev(k), g]
                        + m.vConsump[rp, k, g] * m.pWeight_k[k] * m.pChEffic[g]
                        - m.vGenP[rp, k, g] * m.pWeight_k[k] / m.pDisEffic[g])

        model.eDeltaIntra = pyo.Constraint(model.rp, model.k, model.interStorageUnits, doc='Intra-period SOC change', rule=eDeltaIntra_rule)

        model.eInterUpperEnv_expr = pyo.Expression(model.n, model.interStorageUnits, doc='Intra-period upper envelope', rule=lambda m, n, g: m.vInter[m.n.prevw(n), g] - m.vUpperEnv[m.n_rp_dict[n], g])
        model.eInterUpperEnv = pyo.Constraint(model.n, model.interStorageUnits, doc='Intra-period upper envelope', rule=lambda m, n, g: m.eInterUpperEnv_expr[n, g] <= 0)

        model.eInterLowerEnv_expr = pyo.Expression(model.n, model.interStorageUnits, doc='Intra-period lower envelope', rule=lambda m, n, g: m.vInter[m.n.prevw(n), g] - m.vLowerEnv[m.n_rp_dict[n], g])
        model.eInterLowerEnv = pyo.Constraint(model.n, model.interStorageUnits, doc='Intra-period lower envelope', rule=lambda m, n, g: m.eInterLowerEnv_expr[n, g] >= 0)

        model.eInterMax_expr = pyo.Expression(model.rp, model.k, model.interStorageUnits, doc='Max SOC constraint', rule=lambda m, rp, k, g: (1 - m.pSelfDis[g]) ** (m.pWeight_k[k] * m.k.ord(k)) * m.vUpperEnv[rp, g] + m.vDeltaIntra[rp, k, g] - m.pMaxReserve[g] * (m.pExisUnits[g] + m.vGenInvest[g]))
        model.eInterMax = pyo.Constraint(model.rp, model.k, model.interStorageUnits, doc='Max SOC constraint', rule=lambda m, rp, k, g: m.eInterMax_expr[rp, k, g] <= 0)

        model.eInterMin_expr = pyo.Expression(model.rp, model.k, model.interStorageUnits, doc='Min SOC constraint', rule=lambda m, rp, k, g: (1 - m.pSelfDis[g]) ** (m.pWeight_k[k] * m.k.ord(k)) * m.vLowerEnv[rp, g] + m.vDeltaIntra[rp, k, g] - m.pMinReserve[g] * (m.pExisUnits[g] + m.vGenInvest[g]))
        model.eInterMin = pyo.Constraint(model.rp, model.k, model.interStorageUnits, doc='Min SOC constraint', rule=lambda m, rp, k, g: m.eInterMin_expr[rp, k, g] >= 0)
    #------





    # Add vConsump to eDC_BalanceP (vGenP is already there, since it gets added for all generators)
    for rp in model.rp:
        for k in model.k:
            for g, i in model.gi_storage:
                model.eDC_BalanceP_expr[rp, k, i] -= model.vConsump[rp, k, g]

    # OBJECTIVE FUNCTION ADJUSTMENT(S)
    first_stage_objective = 0.0
    second_stage_objective = 0.0

    # Adjust objective and return first_stage_objective expression
    model.objective.expr += first_stage_objective + second_stage_objective
    return first_stage_objective
