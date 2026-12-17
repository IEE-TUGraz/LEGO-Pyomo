import argparse
import logging
import os
import time

import pyomo.environ as pyo
from InOutModule.CaseStudyReport import write_case_report
from pyomo.core import NameLabeler
from pyomo.util.infeasible import log_infeasible_constraints
from rich_argparse import RichHelpFormatter

from InOutModule import SQLiteWriter
from InOutModule.CaseStudy import CaseStudy
from InOutModule.ExcelWriter import ExcelWriter
from InOutModule.printer import Printer
from LEGO.LEGO import LEGO, ModelType
from LEGO.modules import demandSideManagement

LOGFILE = "LEGO.log"

printer = Printer.getInstance()
printer.set_logfile(LOGFILE)

# Set up logging so that infeasible constraints are logged by pyomo
logger = logging.getLogger("pyomo")
logger.setLevel("INFO")


# Check if given string path is a directory
def directory_path(string):
    if os.path.isdir(string):
        return string
    else:
        raise argparse.ArgumentTypeError(f"Directory path not valid: '{string}'")


def main(case_study_directory, model_type, number_of_rps, length_of_rps, k_start, k_end, save_constraints_to_sqlite, report_path="case_report.xlsx"):
    # Load case study
    printer.information(f"Loading case study from '{case_study_directory}'")
    start_time = time.time()
    cs = CaseStudy(case_study_directory)
    printer.information(f"Loading case study took {time.time() - start_time:.2f} seconds")

    if k_start and k_end:
        printer.information(f"Limiting K values to '{k_start}'<= k_values <= '{k_end}'")
        cs.filter_timesteps(k_start, k_end, True, False)

    if number_of_rps > 0:
        cs.apply_kmedoids_aggregation(number_of_rps, length_of_rps)

    lego = LEGO(cs)

    # Build LEGO model
    printer.information("Building LEGO model")
    model, timing = lego.build_model(model_type=model_type)
    printer.information(f"Building LEGO model took {timing:.2f} seconds")

    # Solve LEGO model
    printer.information("Solving LEGO model")
    results, timing, objective_value = lego.solve_model(model_type=model_type)
    printer.information(f"Solving LEGO model took {timing:.2f} seconds")

    infeasible_logger = logging.getLogger('pyomo.util.infeasible')
    infeasible_logger.setLevel(logging.INFO)

    # Ensure there is a handler attached
    if not infeasible_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter('%(message)s'))
        infeasible_logger.addHandler(handler)

    match results.solver.termination_condition:
        case pyo.TerminationCondition.optimal:
            match model_type:
                case ModelType.DETERMINISTIC:
                    printer.success(f"Optimal solution: {pyo.value(model.objective):.4f}")
                case ModelType.EXTENSIVE_FORM:
                    printer.success(f"Optimal solution: {lego._extensive_form.get_objective_value():.4f}")
                case _:
                    printer.warning(f"Model type {model_type} not fully tested yet, no objective value reported.")
        case pyo.TerminationCondition.infeasible | pyo.TerminationCondition.unbounded:
            printer.error(f"Model returned as {results.solver.termination_condition}, logging infeasible constraints:")
            log_infeasible_constraints(model, log_expression=False)
        case _:
            printer.warning(f"Solver terminated with condition: {results.solver.termination_condition}")

    SQLiteWriter.model_to_sqlite(model, "model.sqlite", save_constraints=save_constraints_to_sqlite)
    ExcelWriter.model_to_excel(model, "model.xlsx")
    demandSideManagement.add_demand_shift_diagrams_to_excel(model, "model.xlsx")
    model.write("model.mps", io_options={'labeler': NameLabeler()})
    report_file = write_case_report(
        model=model,
        case_study=cs,
        timings=lego.timings,
        objective_value=objective_value,
        termination_condition=results.solver.termination_condition,
        output_path=report_path,
    )
    demandSideManagement.add_demand_shift_diagrams_to_excel(model, report_file)
    printer.success(f"Case report saved to '{report_file}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Starts LEGO for given case study", formatter_class=RichHelpFormatter)
    parser.add_argument("caseStudyDirectory", type=directory_path, help="Path to folder containing data for LEGO model")
    parser.add_argument("modelType", default=ModelType.DETERMINISTIC, type=lambda s: ModelType[s], choices=list(ModelType), nargs="?", help="ModelType of first model")
    parser.add_argument("--numberOfRPs", type=int, default=0, help="Number of representative periods to cluster the data into")
    parser.add_argument("--lengthOfRPs", type=int, default=24, help="Hours per representative period (e.g., 24, 48)")
    parser.add_argument("--limitK", type=str, help="Limit the ks, format: 'k0025-k0048'", nargs="?", default=None)
    parser.add_argument("--saveConstraintsToSQLite", action="store_true", help="Should all constraints be solved to the .sqlite file as well?")
    parser.add_argument("--report", default="case_report.xlsx", help="Path for the case summary Excel workbook (default: case_report.xlsx)")
    args = parser.parse_args()

    if args.limitK is not None:
        k_start, k_end = args.limitK.split("-")
    else:
        k_start = None
        k_end = None
    
    main(args.caseStudyDirectory, args.modelType, args.numberOfRPs, args.lengthOfRPs, k_start, k_end, args.saveConstraintsToSQLite, args.report)
