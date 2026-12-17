import copy
import enum
import os
import sys
import time
import typing

import gurobipy
import pyomo.environ as pyo
import pyomo.opt.results.results_
from pyomo.core import TransformationFactory
from pyomo.opt import SolutionStatus, SolverResults, SolverStatus

from InOutModule.CaseStudy import CaseStudy
from InOutModule.printer import Printer
from LEGO.LEGOUtilities import reset_execution_safety_dict
from LEGO.modules import storage, power, secondReserve, importExport, softLineLoadLimits, thermalGen, vres, dsm, demandSideManagement

printer = Printer.getInstance()


class ModelType(enum.Enum):
    """
    Enum-like class to represent the type of model.
    """
    DETERMINISTIC = "deterministic"
    EXTENSIVE_FORM = "extensive_form"
    BENDERS = "benders"
    PROGRESSIVE_HEDGING = "progressive_hedging"


class LEGO:
    def __init__(self, cs: typing.Optional[CaseStudy] = None, model: typing.Optional[pyo.Model] = None, results=None):
        self.mip_gap = None
        self.work_units = None
        self.solver_attributes = {}
        self.cs: typing.Optional[CaseStudy] = cs
        self.model: typing.Optional[pyo.Model] = model
        self.results: typing.Optional[pyomo.opt.results.results_.SolverResults] = results
        self.timings = {"model_building": -1.0, "model_solving": -1.0}
        self.solver_name = None
        self._extensive_form = None  # Used for the ExtensiveForm model type, not used in other model types

    def build_model(
        self,
        already_existing_ok: bool = False,
        model_type: ModelType = ModelType.DETERMINISTIC,
        solver_name: str = None,
        enable_dsm: typing.Optional[bool] = None,
    ) -> (pyo.Model, float):
        if not already_existing_ok and self.model is not None:
            raise RuntimeError("Model already exists, please set already_existing_ok to True if that's intentional")

        if enable_dsm is None:
            enable_dsm = bool(self.cs.dPower_Parameters.get("pEnableDSM", True))
            if sys.stdin.isatty():
                default_choice = "Y" if enable_dsm else "N"
                while True:
                    choice = input(
                        f"Enable demand-side management (DSM)? [y/n, default {default_choice}]: "
                    ).strip().lower()
                    if not choice:
                        break
                    if choice in ("y", "yes"):
                        enable_dsm = True
                        break
                    if choice in ("n", "no"):
                        enable_dsm = False
                        break
                    print("Please enter y or n.")
        self.cs.dPower_Parameters["pEnableDSM"] = enable_dsm
        printer.information(
            f"Demand-side management (DSM) {'enabled' if enable_dsm else 'disabled'}"
        )

        start_time = time.time()
        match model_type:
            case ModelType.DETERMINISTIC:
                if solver_name is not None:
                    printer.warning(f"Solver name {solver_name} provided for 'build_model', but not used when building deterministic model type. Make sure to provide it when solving the model instead.")
                if len(self.cs.dGlobal_Scenarios) != 1:
                    raise RuntimeError("Deterministic model type can only be built for a single scenario - check Global_Scenarios.xlsx")
                model = _build_model(self.cs)
                self.model = model
            case ModelType.EXTENSIVE_FORM:
                from mpisppy.opt.ef import ExtensiveForm

                scenario_names = self.cs.dGlobal_Scenarios.index.tolist()

                if solver_name is None:
                    solver_name = self.cs.dGlobal_Parameters["pSolver"]  # Use the solver name from the case study parameters if not provided
                elif self.cs.dGlobal_Parameters["pSolver"] != solver_name:
                    printer.warning(f"Solver name {solver_name} does not match the one used in the case study ({self.cs.dGlobal_Parameters['pSolver']}) - using {solver_name}")
                options = {
                    "solver": solver_name,
                }

                ef = ExtensiveForm(options, scenario_names, _scenario_creator, scenario_creator_kwargs={"full_case_study": self.cs})
                self._extensive_form = ef
                self.model = ef.ef
            case ModelType.BENDERS | ModelType.PROGRESSIVE_HEDGING:
                raise RuntimeError(f"Model type {model_type} can not be built seperately, it is built using the 'solve_model' method")
            case _:
                raise RuntimeError(f"Model type {model_type} not implemented (yet?)")

        stop_time = time.time()
        self.timings["model_building"] = stop_time - start_time
        self.timings["model_solving"] = -1.0
        self.results = None
        self.solver_name = solver_name

        return self.model, self.timings["model_building"]

    def solve_model(self, model_type: ModelType = ModelType.DETERMINISTIC, solver_name: str = None, already_solved_ok=False, tee: bool = True, raise_on_no_solution: bool = True) -> (pyomo.opt.results.results_.SolverResults, float, float):
        if not already_solved_ok and self.results is not None:
            raise RuntimeError("Model already solved, please set already_solved_ok to True if that's intentional")

        if solver_name is None:
            solver_name = self.cs.dGlobal_Parameters["pSolver"]  # Use the solver name from the case study parameters if not provided
        elif self.cs.dGlobal_Parameters["pSolver"] != solver_name:
            printer.warning(f"Solver name {solver_name} does not match the one used in the case study ({self.cs.dGlobal_Parameters['pSolver']}) - using {solver_name}")

        # Add suffixes to request dual values from solver (will be populated for LPs, skipped for MIPs)
        if not hasattr(self.model, 'dual'):
            self.model.dual = pyo.Suffix(direction=pyo.Suffix.IMPORT)

        start_time = time.time()
        self.work_units = None  # Initialize work_units
        self.mip_gap = None  # Initialize mip_gap
        self.has_solution = None  # Initialize has_solution (set by the Gurobi solve path)
        self.solver_attributes = {}  # Gurobi model attributes (size, runtime, memory) - only filled by the Gurobi solve path
        match model_type:
            case ModelType.DETERMINISTIC:
                # Use persistent solver for Gurobi to access work units
                if solver_name.lower() in ['gurobi', 'gurobi_persistent']:
                    optimizer = pyo.SolverFactory('gurobi_persistent')
                    optimizer.set_instance(self.model)
                    if getattr(self.model, 'pDisableCrossover', False):
                        optimizer.options['Crossover'] = 0
                    if getattr(self.model, 'pForceBarrier', False):
                        optimizer.options['Method'] = 2
                        optimizer.options['NodeMethod'] = 2
                    if getattr(self.model, 'pMIPGap', None) is not None:
                        optimizer.options['MIPGap'] = self.model.pMIPGap
                    if getattr(self.model, 'pWorkLimit', None) is not None:
                        optimizer.options['WorkLimit'] = self.model.pWorkLimit
                    if getattr(self.model, 'pNodeFileStart', None) is not None:
                        optimizer.options['NodefileStart'] = self.model.pNodeFileStart
                    if getattr(self.model, 'pNodeFileDir', None) is not None:
                        os.makedirs(self.model.pNodeFileDir, exist_ok=True)
                        optimizer.options['NodefileDir'] = self.model.pNodeFileDir
                    if getattr(self.model, 'pThreads', None) is not None:
                        optimizer.options['Threads'] = self.model.pThreads
                    solve_exception = None
                    try:
                        results = optimizer.solve(tee=tee, load_solutions=False)
                    except Exception as e:
                        if "duals" in str(e).lower():
                            # MIP solutions don't have duals — remove suffix and retry
                            self.model.del_component(self.model.dual)
                            try:
                                results = optimizer.solve(tee=tee, load_solutions=False)
                            except Exception as retry_e:
                                solve_exception = retry_e
                                results = None
                                printer.warning(f"Solver raised exception: {retry_e}")
                        else:
                            solve_exception = e
                            results = None
                            printer.warning(f"Solver raised exception: {e}")
                    has_solution = optimizer._solver_model.SolCount > 0
                    if has_solution:
                        if results is not None:
                            # If the solver returned an error but there is a feasible solution (e.g.,
                            # work limit hit mid-solve), promote to warning so Pyomo can load it.
                            if results.solver.status == SolverStatus.error:
                                results.solver.status = SolverStatus.warning
                                if optimizer._solver_model.Status == gurobipy.GRB.WORK_LIMIT:
                                    results.solver.termination_condition = "WorkLimit reached"
                                if len(results.solution) > 0:
                                    results.solution[0].status = SolutionStatus.feasible
                                printer.error("Solver returned an error status but a feasible solution was found — loading and using it")
                            self.model.solutions.load_from(results)
                        else:
                            # solve() threw (e.g. out of memory) but a feasible solution exists —
                            # recover it directly from Gurobi instead of failing.
                            try:
                                optimizer.load_vars()
                                printer.error("Solver raised an exception but a feasible solution was found — loaded partial solution and using it")
                            except Exception as load_e:
                                printer.warning(f"Could not load solution after solver exception: {load_e}")
                                has_solution = False
                    if results is None:
                        # No results object (solve threw) — build a synthetic one so downstream code
                        # always has a consistent SolverResults to read.
                        results = SolverResults()
                        results.solver.status = SolverStatus.error
                        if isinstance(solve_exception, gurobipy.GurobiError) and solve_exception.errno == gurobipy.GRB.Error.OUT_OF_MEMORY:
                            results.solver.termination_condition = "Out of Memory"
                    if not has_solution and results.solver.status == SolverStatus.error:
                        # Solver errored with no feasible solution to fall back on.
                        if raise_on_no_solution:
                            raise RuntimeError(
                                f"Solver returned error status with no feasible solution: {results.solver.termination_condition}"
                            )
                        printer.error(f"Solver returned error status with no feasible solution ({results.solver.termination_condition}) — proceeding with empty result")
                    self.has_solution = has_solution
                    objective_value = pyo.value(self.model.objective) if results.solver.termination_condition == pyo.TerminationCondition.optimal else -1
                    # Extract work units and MIP gap from Gurobi model
                    try:
                        self.work_units = optimizer._solver_model.Work
                    except Exception as e:
                        printer.warning(f"Could not extract work units from Gurobi: {e}")
                        self.work_units = None
                    try:
                        if optimizer._solver_model.IsMIP:
                            self.mip_gap = optimizer._solver_model.MIPGap
                        else:
                            printer.information("Model is an LP — no MIP gap stored in .sqlite")
                    except Exception as e:
                        printer.warning(f"Could not extract MIP gap from Gurobi: {e}")
                    # Model size, runtime and peak memory as seen by Gurobi (each read individually,
                    # since some attributes are unavailable after a crash or in older Gurobi versions)
                    for attr in ['NumVars', 'NumBinVars', 'NumIntVars', 'NumConstrs', 'NumNZs', 'Runtime', 'MaxMemUsed']:
                        try:
                            self.solver_attributes[attr] = getattr(optimizer._solver_model, attr)
                        except Exception:
                            pass
                    try:
                        self.solver_attributes['Threads'] = optimizer._solver_model.Params.Threads  # 0 = automatic
                    except Exception:
                        pass
                else:
                    optimizer = pyo.SolverFactory(solver_name)
                    # Apply solver options. MIPGap has a HiGHS equivalent (mip_rel_gap); the other
                    # tuning options are Gurobi-specific (or not implemented for this solver yet) and
                    # are reported as errors and ignored rather than silently dropped.
                    mip_gap = getattr(self.model, 'pMIPGap', None)
                    if mip_gap is not None:
                        if solver_name.lower() == 'highs':
                            optimizer.options['mip_rel_gap'] = mip_gap
                        else:
                            printer.error(f"MIP gap ({mip_gap}) requested but not implemented for solver '{solver_name}' — ignoring")
                    if getattr(self.model, 'pWorkLimit', None) is not None:
                        printer.error(f"Work limit requested but has no equivalent for solver '{solver_name}' (Gurobi-only) — ignoring")
                    if getattr(self.model, 'pDisableCrossover', False):
                        printer.error(f"Disable-crossover requested but not implemented for solver '{solver_name}' (Gurobi-only) — ignoring")
                    if getattr(self.model, 'pForceBarrier', False):
                        printer.error(f"Force-barrier requested but not implemented for solver '{solver_name}' (Gurobi-only) — ignoring")
                    if getattr(self.model, 'pNodeFileStart', None) is not None:
                        printer.error(f"NodeFileStart requested but has no equivalent for solver '{solver_name}' (Gurobi-only) — ignoring")
                    if getattr(self.model, 'pNodeFileDir', None) is not None:
                        printer.error(f"NodeFileDir requested but has no equivalent for solver '{solver_name}' (Gurobi-only) — ignoring")
                    if getattr(self.model, 'pThreads', None) is not None:
                        printer.error(f"Threads requested but not implemented for solver '{solver_name}' (Gurobi-only) — ignoring")
                    try:
                        results = optimizer.solve(self.model, tee=tee)
                    except Exception as e:
                        if "duals" in str(e).lower():
                            # MIP solutions don't have duals — remove suffix and retry
                            self.model.del_component(self.model.dual)
                            results = optimizer.solve(self.model, tee=tee)
                        else:
                            raise
                    # Non-persistent solvers load solutions automatically (load_solutions=True); a
                    # solution is available when the solver reports optimal or feasible. work_units /
                    # mip_gap stay None (Gurobi-persistent only).
                    self.has_solution = results.solver.termination_condition in (
                        pyo.TerminationCondition.optimal,
                        pyo.TerminationCondition.feasible,
                    )
                    objective_value = pyo.value(self.model.objective) if results.solver.termination_condition == pyo.TerminationCondition.optimal else -1
            case ModelType.EXTENSIVE_FORM:
                if solver_name != self.solver_name:
                    raise RuntimeError(f"Optimizer name {solver_name} does not match the one used to build the model ({self.solver_name}), please use the same optimizer name when solving using the 'ExtensiveForm' model type")
                start_time = time.time()
                results = self._extensive_form.solve_extensive_form()
                stop_time = time.time()
                objective_value = self._extensive_form.get_objective_value() if results.solver.termination_condition == pyo.TerminationCondition.optimal else -1

                # variables = self.model.get_root_solution()
                # for (var_name, var_val) in variables.items():
                # print(var_name, var_val)
            case ModelType.BENDERS:
                printer.warning("Benders decomposition NOT FULLY TESTED YET, MIGHT HAVE SOME ISSUES OR BUGS!")
                from mpisppy.opt.lshaped import LShapedMethod

                scenario_names = self.cs.dGlobal_Scenarios.index.tolist()
                options = {
                    "root_solver": solver_name,
                    "sp_solver": solver_name,
                    "sp_solver_options": {"threads": os.cpu_count() - 1},  # Use all but one CPU core
                    # "valid_eta_lb": None,  # TODO: Check how to set bounds dynamically
                    "max_iter": 1000,
                }
                start_time = time.time()
                ls = LShapedMethod(options, scenario_names, _scenario_creator, scenario_creator_kwargs={"full_case_study": self.cs})
                results = ls.lshaped_algorithm()
                stop_time = time.time()

                objective_value = pyo.value(ls.objective) if results.solver.termination_condition == pyo.TerminationCondition.optimal else -1

                # variables = ls.gather_var_values_to_rank0()
                # for ((scen_name, var_name), var_value) in variables.items():
                #   print(scen_name, var_name, var_value)

                lower_bound = results.json_repn()['Problem'][0]['Lower bound']
                upper_bound = results.json_repn()['Problem'][0]['Upper bound']
                printer.warning(f"Lower bound: {lower_bound:.2f}, Upper bound: {upper_bound:.2f}, spread: {upper_bound - lower_bound:.2f} | {(upper_bound - lower_bound) / upper_bound * 100:.2f}%)")
                printer.warning(f"Reporting lower bound as objective value, please check if this is correct")

            case ModelType.PROGRESSIVE_HEDGING:
                printer.warning("Progressive Hedging NOT FULLY TESTED YET, MIGHT HAVE SOME ISSUES OR BUGS!")
                from mpisppy.opt.ph import PH

                scenario_names = self.cs.dGlobal_Scenarios.index.tolist()
                options = {
                    "solver_name": solver_name,
                    "PHIterLimit": 50,
                    "defaultPHrho": 10,
                    "convthresh": 1e-7,
                    "verbose": False,
                    "display_progress": True,
                    "display_timing": True,
                    "iter0_solver_options": dict(),
                    "iterk_solver_options": dict(),
                }
                start_time = time.time()
                ph = PH(options, scenario_names, _scenario_creator, scenario_creator_kwargs={"full_case_study": self.cs})
                results = ph.ph_main()
                stop_time = time.time()

                objective_value = pyo.value(ph.objective) if results.solver.termination_condition == pyo.TerminationCondition.optimal else -1

                # variables = ph.gather_var_values_to_rank0()
                # for ((scen_name, var_name), var_value) in variables.items():
                #   print(scen_name, var_name, var_value)
            case _:
                raise RuntimeError(f"Model type {model_type} not implemented yet")

        stop_time = time.time()

        self.timings["model_solving"] = stop_time - start_time
        self.results = results

        if hasattr(self.model, "vDemandAnticipatedShift"):
            eps = 1e-6
            print("Nonzero anticipated demand shifts:")
            for rp, source, destination in self.model.A:
                for i in self.model.i:
                    value = pyo.value(
                        self.model.vDemandAnticipatedShift[rp, source, destination, i]
                    )
                    if value > eps:
                        print(
                            f"  rp={rp}, {source} -> {destination}, i={i}: {value:.6f}"
                        )

            print("Nonzero delayed demand shifts:")
            for rp, source, destination in self.model.D:
                for i in self.model.i:
                    value = pyo.value(
                        self.model.vDemandDelayedShift[rp, source, destination, i]
                    )
                    if value > eps:
                        print(
                            f"  rp={rp}, {source} -> {destination}, i={i}: {value:.6f}"
                        )

            print(
                "Demand-shift totals (GW; per-rp totals use timestep weights, "
                "whole-case totals also use representative-period weights):"
            )
            case_anticipated = 0.0
            case_delayed = 0.0
            case_total_demand = 0.0
            case_non_deferrable_demand = 0.0
            for rp in self.model.rp:
                anticipated = sum(
                    pyo.value(
                        self.model.vDemandAnticipatedShift[
                            rp_pair, source, destination, i
                        ]
                    )
                    * pyo.value(self.model.pWeight_k[destination])
                    for rp_pair, source, destination in self.model.A
                    if rp_pair == rp
                    for i in self.model.i
                )
                delayed = sum(
                    pyo.value(
                        self.model.vDemandDelayedShift[
                            rp_pair, source, destination, i
                        ]
                    )
                    * pyo.value(self.model.pWeight_k[destination])
                    for rp_pair, source, destination in self.model.D
                    if rp_pair == rp
                    for i in self.model.i
                )
                total_demand = sum(
                    pyo.value(self.model.pDemandP[rp, k, i])
                    * pyo.value(self.model.pWeight_k[k])
                    for k in self.model.k
                    for i in self.model.i
                )
                non_deferrable_demand = sum(
                    pyo.value(self.model.pDemandND[rp, k, i])
                    * pyo.value(self.model.pWeight_k[k])
                    for k in self.model.k
                    for i in self.model.i
                )
                rp_weight = pyo.value(self.model.pWeight_rp[rp])
                case_anticipated += anticipated * rp_weight
                case_delayed += delayed * rp_weight
                case_total_demand += total_demand * rp_weight
                case_non_deferrable_demand += non_deferrable_demand * rp_weight
                print(
                    f"  rp={rp}: anticipated={anticipated:.6f}, "
                    f"delayed={delayed:.6f}, "
                    f"total_demand={total_demand:.6f}, "
                    f"non_deferrable_demand={non_deferrable_demand:.6f}"
                )
            print(
                f"  TotCase: anticipated={case_anticipated:.6f}, "
                f"delayed={case_delayed:.6f}, "
                f"total_demand={case_total_demand:.6f}, "
                f"non_deferrable_demand={case_non_deferrable_demand:.6f}"
            )

            # print("Post-solve demand decomposition:")
            # for rp in self.model.rp:
            #     for k in self.model.k:
            #         for i in self.model.i:
            #             print(
            #                 f"  rp={rp}, k={k}, i={i}: "
            #                 f"D={pyo.value(self.model.pDemandP[rp, k, i]):.3f}, "
            #                 f"ND={pyo.value(self.model.pDemandND[rp, k, i]):.3f}, "
            #                 f"F={pyo.value(self.model.pFlexibleDemand[rp, k, i]):.3f}, "
            #                 f"A_in={pyo.value(self.model.vDemandAnticipated[rp, k, i]):.5f}, "
            #                 f"D_out={pyo.value(self.model.vDemandDelayed[rp, k, i]):.5f}, "
            #                 f"N={pyo.value(self.model.vDemand[rp, k, i]):.3f}, "
            #                 f"deferral={pyo.value(self.model.vDemandDeferral[rp, k, i]):.3f}, "
            #                 f"bA={pyo.value(self.model.bAnticipate[rp, k, i]):.2f}, "
            #                 f"bD={pyo.value(self.model.bDelay[rp, k, i]):.2f}"
            #             )

            plot_mode = 1 if len(self.model.i) == 1 else 2
            plot_mode_name = "single-node combined" if plot_mode == 1 else "network per-bus"
            print(f"Using {plot_mode_name} demand-shift plots (mode {plot_mode}).")

            plot_paths = demandSideManagement.plot_demand_shifts(
                self.model, plot_mode=int(plot_mode)
            )
            for plot_path in plot_paths:
                print(f"Demand-shift plot saved to: {plot_path}")

        eps = 1e-5
        try:
            total_PNS = sum(pyo.value(self.model.vPNS[rp, k, i]) for rp in self.model.rp for k in self.model.k for i in self.model.i)
            total_EPS = sum(pyo.value(self.model.vEPS[rp, k, i]) for rp in self.model.rp for k in self.model.k for i in self.model.i)
            if total_PNS > eps:
                printer.warning(f"Power not supplied value {total_PNS} exceeds threshold {eps}")
            if total_EPS > eps:
                printer.warning(f"Excess power supplied value {total_EPS} exceeds threshold {eps}")
        except Exception as e:
            printer.warning(f"Could not check slack variables automatically: {e}")

        try:
            for g in self.model.storageUnits:
                first_charge = None
                first_discharge = None
                first_rp = None
                first_k = None
                charge_discharge_count = 0

                for rp in self.model.rp:
                    for k in self.model.k:
                        charge = pyo.value(self.model.vConsump[rp, k, g])
                        discharge = pyo.value(self.model.vGenP[rp, k, g])

                        if charge > eps and discharge > eps:
                            charge_discharge_count += 1
                            if first_charge is None:
                                first_charge = charge
                                first_discharge = discharge
                                first_rp = rp
                                first_k = k

                if charge_discharge_count:
                    printer.warning(f"Storage unit {g} charges and discharges simultaneously in {charge_discharge_count} timesteps, "
                                    f"for example in rp={first_rp}, k={first_k}: charge={first_charge:.2f}, discharge={first_discharge:.2f}. "
                                    "Set pEnableChDisPower to true to prevent simultaneous charging and discharging.")

        except Exception as e:
            printer.warning(f"Could not check storage charge/discharge automatically: {e}")

        return results, self.timings["model_solving"], objective_value

    def get_number_of_variables(self, dont_multiply_by_indices=False) -> int:
        # Check if pyomo-implementation is the same as this "manual" one
        assert self.model.nvariables() == len(list(self.model.component_objects(pyo.Var, active=True))), "Check implementation of lego.get_number_of_variables()"

        if dont_multiply_by_indices:  # Only count the number of variables, not multiplied by the number of indices
            return len(list(self.model.component_objects(pyo.Var, active=True)))
        else:  # Iterate through variables and sum up each individual variable
            return sum([len(x) for x in self.model.component_objects(pyo.Var, active=True)])
        pass

    def get_number_of_constraints(self, dont_multiply_by_indices=False) -> int:
        # Check if pyomo-implementation is the same as this "manual" one
        assert self.model.nconstraints() == len(list(self.model.component_objects(pyo.Constraint, active=True))), "Check implementation of lego.get_number_of_constraints()"

        if dont_multiply_by_indices:  # Only count the number of constraints, not multiplied by the number of indices
            return len(list(self.model.component_objects(pyo.Constraint, active=True)))
        else:  # Iterate through constraints and sum up each individual constraint
            return sum([len(x) for x in self.model.component_objects(pyo.Constraint, active=True)])

    def copy(self):
        return copy.deepcopy(self)


# Clone given model and fix specified variables to values from another model
def build_from_clone_with_fixed_results(model_to_be_cloned: pyo.Model, model_with_fixed_results: pyo.Model, variables_to_fix: list[str]) -> LEGO:
    model_new = model_to_be_cloned.clone()

    # Fix variables to values from model_with_fixed_results
    for var_name in variables_to_fix:
        var = getattr(model_with_fixed_results, var_name)
        new_var = getattr(model_new, var_name)
        for index in var:
            new_var[index].fix(pyo.value(var[index].value))

    return LEGO(model=model_new)


def _scenario_creator(scenario_name: str, full_case_study: CaseStudy) -> pyo.ConcreteModel:
    """
    Creates a scenario based on the given scenario name. Used for mpi-sppy.
    :param scenario_name: Name of the scenario to create.
    :return: A pyomo ConcreteModel object for the given scenario.
    """
    import mpisppy.utils.sputils as sputils

    model = _build_model(full_case_study.filter_scenario(scenario_name))
    sputils.attach_root_node(model, model.first_stage_objective, model.first_stage_varlist)
    model._mpisppy_probability = sum(full_case_study.dGlobal_Scenarios.loc[:, "relativeWeight"]) / full_case_study.dGlobal_Scenarios.loc[scenario_name, "relativeWeight"]
    return model


def _build_model(cs: CaseStudy) -> pyo.ConcreteModel:
    """
    Builds a pyomo ConcreteModel based on the given CaseStudy object.
    :param cs: The CaseStudy object to build the model from.
    :return: A pyomo ConcreteModel object.
    """
    model = pyo.ConcreteModel()
    reset_execution_safety_dict(model)  # Reset the execution safety dict to ensure that decorators work correctly
    model.objective = pyo.Objective(doc='Total production cost (Objective Function)', sense=pyo.minimize, expr=0.0)  # Initialize objective function

    # Initialize first_stage variables and objective required for stochasticity
    model.first_stage_varlist = []
    model.first_stage_objective = 0.0

    # Element definitions
    model.first_stage_varlist += power.add_element_definitions_and_bounds(model, cs)
    if cs.dPower_Parameters["pEnableThermalGen"]:
        model.first_stage_varlist += thermalGen.add_element_definitions_and_bounds(model, cs)
    if cs.dPower_Parameters["pEnableVRES"]:
        model.first_stage_varlist += vres.add_element_definitions_and_bounds(model, cs)
    if cs.dPower_Parameters["pEnableStorage"]:
        model.first_stage_varlist += storage.add_element_definitions_and_bounds(model, cs)

    if cs.dPower_Parameters["p2ndResUp"] > 0.0 or cs.dPower_Parameters["p2ndResDW"] > 0.0:
        model.first_stage_varlist += secondReserve.add_element_definitions_and_bounds(model, cs)

    if cs.dPower_Parameters["pEnablePowerImportExport"]:
        model.first_stage_varlist += importExport.add_element_definitions_and_bounds(model, cs)
    if cs.dPower_Parameters["pEnableSoftLineLoadLimits"]:
        model.first_stage_varlist += softLineLoadLimits.add_element_definitions_and_bounds(model, cs)

    # Enable/Disable (TRUE/FALSE) demand side management (DSM) based on case study parameters
    if cs.dPower_Parameters.get("pEnableDSM", True):
        model.first_stage_varlist += demandSideManagement.add_element_definitions_and_bounds(model, cs)

    # Helper Sets for zone of interest
    model.zoi_i = pyo.Set(doc="Buses in zone of interest", initialize=cs.dPower_BusInfo.loc[cs.dPower_BusInfo["zoi"] == 1].index.tolist(), within=model.i)

    # Add constraints
    model.first_stage_objective += power.add_constraints(model, cs)
    if cs.dPower_Parameters["pEnableThermalGen"]:
        model.first_stage_objective += thermalGen.add_constraints(model, cs)
    if cs.dPower_Parameters["pEnableVRES"]:
        model.first_stage_objective += vres.add_constraints(model, cs)
    if cs.dPower_Parameters["pEnableStorage"]:
        model.first_stage_objective += storage.add_constraints(model, cs)

    if cs.dPower_Parameters["p2ndResUp"] > 0.0 or cs.dPower_Parameters["p2ndResDW"] > 0.0:
        model.first_stage_objective += secondReserve.add_constraints(model, cs)

    if cs.dPower_Parameters["pEnablePowerImportExport"]:
        model.first_stage_objective += importExport.add_constraints(model, cs)
    if cs.dPower_Parameters["pEnableSoftLineLoadLimits"]:
        model.first_stage_objective += softLineLoadLimits.add_constraints(model, cs)

    # Enable/Disable (TRUE/FALSE) demand side management (DSM) based on case study parameters
    if cs.dPower_Parameters.get("pEnableDSM", True):
        model.first_stage_objective += demandSideManagement.add_constraints(model, cs)

    if cs.dGlobal_Parameters["pEnableRMIP"]:
        TransformationFactory('core.relax_integer_vars').apply_to(model)  # Relaxes all integer variables to continuous variables

    if cs.dGlobal_Parameters.get("pDisableCrossover", False):
        model.pDisableCrossover = True

    if cs.dGlobal_Parameters.get("pForceBarrier", False):
        model.pForceBarrier = True

    if cs.dGlobal_Parameters.get("pMIPGap") is not None:
        model.pMIPGap = cs.dGlobal_Parameters["pMIPGap"]

    if cs.dGlobal_Parameters.get("pWorkLimit") is not None:
        model.pWorkLimit = cs.dGlobal_Parameters["pWorkLimit"]

    if cs.dGlobal_Parameters.get("pNodeFileStart") is not None:
        model.pNodeFileStart = cs.dGlobal_Parameters["pNodeFileStart"]

    if cs.dGlobal_Parameters.get("pNodeFileDir") is not None:
        model.pNodeFileDir = cs.dGlobal_Parameters["pNodeFileDir"]

    if cs.dGlobal_Parameters.get("pThreads") is not None:
        model.pThreads = cs.dGlobal_Parameters["pThreads"]

    return model


def addToSet(model: pyo.ConcreteModel, set_name: str, values: iter) -> None:
    """
    Adds values to a set in the model. If the set does not exist, it raises an error.
    :param model: The model to which the set belongs.
    :param set_name: Name of the set to add values to.
    :param values: Values to add to the set.
    :return: None
    """
    if not hasattr(model, set_name):
        raise RuntimeError(f"Set {set_name} does not exist in model, please add it first")
    else:
        for i in values:
            i = tuple(str(x) for x in i) if isinstance(i, tuple) else str(i)  # Handle integer-indices (e.g., when a bus is called 101, it is converted to "101")
            model.component(set_name).add(i)


def addToParameter(model: pyo.ConcreteModel, parameter_name: str, values: iter, doc: str = None, indices: list[object] = None, overwrite=False) -> None:
    """
    Adds values to a parameter in the model. If the parameter does not exist, it creates it.
    If the parameter exists, it updates the values.
    :param model: The model to which the parameter belongs.
    :param parameter_name: Name of the parameter to add or update.
    :param values: Values to add or update in the parameter.
    :param doc: Documentation string for the parameter.
    :param indices: Indices for the parameter.
    :param overwrite: If True, it overwrites existing values in the parameter.
    :return: None
    """
    if not hasattr(model, parameter_name):  # Check if parameter exists
        if not doc:
            raise RuntimeError(f"Parameter {parameter_name} does not exist in model, but no doc string was provided")
        elif not indices:
            raise RuntimeError(f"Parameter {parameter_name} does not exist in model, but no indices were provided")
        else:
            model.add_component(parameter_name, pyo.Param(*indices, initialize=values, doc=doc, domain=pyo.Reals))  # Add set which is not present yet
    else:
        current_values = model.component(parameter_name).extract_values()  # Get current values
        if not doc:
            doc = model.component(parameter_name).doc
        if not indices:
            indices = [model.component(parameter_name).index_set()]
        if not overwrite:  # Check if any value would be overwritten
            for k, v in values.items():
                if k in current_values.keys():
                    raise RuntimeError(f"Value for {k} already exists in parameter {parameter_name}, but overwrite=False")

        model.del_component(parameter_name)  # Delete parameter
        current_values.update(values)  # Update values with new values
        model.add_component(parameter_name, pyo.Param(*indices, initialize=current_values, doc=doc, domain=pyo.Reals))  # Add parameter as new parameter
