import functools
import os
import sys
import typing
import zipfile
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Union, List, Tuple, Optional, Dict

import matplotlib.pyplot as plt
import pandas as pd
import py7zr
import pyomo.environ as pyo
from pyomo.core.expr import identify_variables
from pyomo.repn import generate_standard_repn
from pyomo.util.infeasible import find_infeasible_constraints, find_infeasible_bounds

from InOutModule import ExcelReader
from InOutModule.printer import Printer

printer = Printer.getInstance()
printer.set_width(300)


# Returns a list of elements from a set, starting from 'first_index' and ending at 'last_index' (both inclusive) without wrapping around
def set_range_non_cyclic(set: pyo.Set, first_index: int, last_index: int):
    if not (1 <= first_index <= last_index <= len(set)):
        raise ValueError(f"Please select first and last index so that '1 < first_index <= last_index <= len(set)' holds (got: 1 < {first_index} <= {last_index} <= {len(set)})")

    current_index = set.at(first_index)
    result = [current_index]
    for i in range(first_index + 1, last_index + 1):  # Start from first_index + 1 since we already have the first element and go to last_index + 1 since range() is exclusive
        current_index = set.next(current_index)
        result.append(current_index)

    return result


# Returns a list of elements from a set, starting from 'first_index' and ending at 'last_index' (both inclusive) with wrapping around
def set_range_cyclic(set: pyo.Set, first_index: int, last_index: int):
    if not (-len(set) <= first_index <= len(set)):
        raise ValueError(f"Check failed: -{len(set)} <= 'first_index' <= {len(set)}, which is not true for {first_index}")
    elif last_index < 1:
        raise ValueError(f"'last_index' must be greater than 1 (got {last_index})")

    while first_index < 1:
        first_index += len(set)  # Wrap around if first_index is negative (or zero)

    if first_index > last_index:
        last_index += len(set)  # Wrap around if last_index is smaller than first_index

    current_index = set.at(first_index)
    result = [current_index]
    for i in range(first_index + 1, last_index + 1):  # Start from first_index + 1 since we already have the first element and go to last_index + 1 since range() is exclusive
        current_index = set.nextw(current_index)
        result.append(current_index)

    return result


def markov_summand(rp_set: pyo.Set, rp_target: str, from_target_to_others: bool, k: str, relevant_variable: pyo.Var, transition_matrix: pd.DataFrame, *other_indices: str) -> pyo.Expression:
    """
    Calculate the summand of a variable using Markov-Chains for a given transition matrix
    :param pyo.Set rp_set: Set of representative periods (e.g., model.rp)
    :param str rp_target: Current representative period (e.g., "rp01")
    :param bool from_target_to_others: If True, the summand is calculated from the target rp to the others, otherwise from the others to the target
    :param str k: Current timestep (e.g., "k0001")
    :param pyo.Var relevant_variable: Variable to sum up (e.g., model.vCommit)
    :param pd.DataFrame transition_matrix: Transition matrix between representative periods
    :param str other_indices: Additional indices for the relevant_variable (will be used as 'relevant_variable[rp_current_value, k, *other_indices]')
    :return: Expression for the summand of the relevant_variable multiplied by corresponding transition probabilities
    """
    summand = 0
    safety_check = 0
    for rp in rp_set:  # Iterate over all representative periods
        i = rp_target if from_target_to_others else rp
        j = rp if from_target_to_others else rp_target
        if transition_matrix.at[i, j] > 0:  # Only consider transitions with a probability > 0
            summand += transition_matrix.at[i, j] * relevant_variable[rp, k, *other_indices]
            safety_check += transition_matrix.at[i, j]
    if safety_check < 1e-9:
        printer.warning(f"Transition matrix has no transitions defined for representative period {rp_target} (all transition probabilities are 0)")
    elif abs(safety_check - 1) > 1e-9:
        raise ValueError(f"Transition matrix is not correctly defined - sum of transition probabilities for representative period {rp_target} is not 1 (but {safety_check})")
    return summand


def markov_sum(rp_set: pyo.Set, rp_target: str, k_set: pyo.Set, k_start_index: int, k_end_index: int, relevant_variable: pyo.Var, transition_matrix: pd.DataFrame, *other_indices: str) -> pyo.Expression:
    """
    Calculate the sum of a variable using Markov-Chains for a given transition matrix
    :param pyomo.environ.Set rp_set: Set of representative periods (e.g., model.rp)
    :param str rp_target: Current representative period (e.g., "rp01")
    :param pyomo.environ.Set k_set: Set of timesteps (e.g., model.k)
    :param int k_start_index: Start timestep index (e.g., "1")
    :param int k_end_index: End timestep index (e.g., "6")
    :param pyomo.environ.Var relevant_variable: Variable to sum up (e.g., model.vCommit)
    :param pd.DataFrame transition_matrix: Transition matrix between representative periods
    :keyword other_indices: Additional indices for the relevant_variable (will be used as 'relevant_variable[rp_current_value, k, *other_indices]')
    :return: Expression for the sum of the relevant_variable multiplied by corresponding transition probabilities
    """
    expression = 0
    for k in set_range_cyclic(k_set, k_start_index, k_end_index):
        if k_set.ord(k) > k_end_index:  # k is still beyond edge towards previous periods
            expression += markov_summand(rp_set, rp_target, False, k, relevant_variable, transition_matrix, *other_indices)
        else:
            expression += relevant_variable[rp_target, k, *other_indices]
    return expression


# Dictionary to store which functions have been executed for the given object
execution_safety_dict = {}


# Function to reset safety dict (since there can be cases where multiple models are created in the same run and have the same identity)
def reset_execution_safety_dict(model: pyo.ConcreteModel):
    if id(model) in execution_safety_dict:
        printer.warning(f"Resetting execution safety dict for model id {id(model)}, which already existed")
        printer.warning(f"Please double-check that no model-building functions are called multiple times for the same model instance")
        del execution_safety_dict[id(model)]


# Decorator to check that function has not been executed and add it to executionSafetyList
def safetyCheck_AddElementDefinitionsAndBounds(func):
    @functools.wraps(func)  # Preserve the original function's name
    def wrapper(*args, **kwargs):
        # Check that function has not already been executed and add it to dictionary
        execution_safety_list = execution_safety_dict[id(args[0])] = [] if id(args[0]) not in execution_safety_dict else execution_safety_dict[id(args[0])]

        fullFuncName = func.__module__ + '.' + func.__name__
        if fullFuncName not in execution_safety_list:
            execution_safety_list.append(fullFuncName)  # Add function to execution list
        else:
            raise RuntimeError(f"Function {fullFuncName} has already been executed, current execution log: {execution_safety_list}")

        # Store variable list before the call
        variables = set(args[0].component_objects(pyo.Var, active=True))

        # Call the function
        first_stage_variables, second_stage_variables = func(*args, **kwargs)

        # Make sure that all new variables are assigned either to first_stage or second_stage
        new_variables = set(args[0].component_objects(pyo.Var, active=True)) - variables

        for var in first_stage_variables:
            if var not in new_variables:
                raise ValueError(f"Variable {var} was assigned to first_stage but has not been added to the model")
            new_variables.remove(var)

        for var in second_stage_variables:
            if var not in new_variables:
                raise ValueError(f"Variable {var} was assigned to second_stage but has not been added to the model")
            new_variables.remove(var)

        if len(new_variables) > 0:
            raise ValueError(f"Some variables were added with function '{fullFuncName}' but are neither assigned to first_stage nor second_stage.\nPlease check: {[str(v) for v in new_variables]}")

        # Return first stage variables
        return first_stage_variables

    return wrapper


# Decorator to check that all required functions have been executed before executing the function
# Also checks that the function has not already been executed
# required_functions: List of function names that need to have been executed before this function (without the file path)
def safetyCheck_addConstraints(required_functions: list[typing.Callable]):
    def decorator(func):
        @functools.wraps(func)  # Preserve the original function's name
        def wrapper(*args, **kwargs):
            # Check if all required functions have been executed
            execution_safety_list = execution_safety_dict[id(args[0])] = [] if id(args[0]) not in execution_safety_dict else execution_safety_dict[id(args[0])]
            fileName = func.__module__
            fullFuncName = fileName + '.' + func.__name__
            required_functions_adapted = [fileName + '.' + func_name.__name__ for func_name in required_functions]

            # Check if all required functions have been executed
            missing_functions = []
            for func_name in required_functions_adapted:
                if func_name not in execution_safety_list:
                    missing_functions.append(func_name)

            if len(missing_functions) > 0:
                raise RuntimeError(f"Not all required functions for calling {fullFuncName} have been executed\n"
                                   f"Missing following function(s):\n"
                                   f"{missing_functions}\n"
                                   f"----------------------------------------\n"
                                   f"Full list of executed functions: \n"
                                   f"{execution_safety_list}")
            elif fullFuncName in execution_safety_list:
                raise RuntimeError(f"Function {fullFuncName} has already been executed, current execution log: {execution_safety_list}")
            else:
                execution_safety_list.append(fullFuncName)  # Add function to execution list

                # Call the function
                first_stage_objective = func(*args, **kwargs)

                return first_stage_objective

        return wrapper

    return decorator


def plot_unit_commitment(unit_commitment_result_file: str, case_study_folder: str, number_of_hours: int = 24 * 7, start_hour: int = 1, plot_regret: bool = True):
    """
    Plot the unit commitment of a given output file
    :param unit_commitment_result_file: Path to Excel-File containing unit commitment results
    :param case_study_folder: Path to folder containing Power_Hindex file
    :param number_of_hours: Number of hours to plot (default: 24 * 7 = 168)
    :param start_hour: Start hour for the plot (default: 1)
    :param plot_regret: If True, plots the regret solution as well (default: True)
    :return: Nothing (shows plot)
    """
    plt.rcParams['figure.dpi'] = 300  # Set resolution of the plot
    df = pd.read_excel(unit_commitment_result_file)
    df = df.set_index(["case", "rp", "k", "g"])

    # Get original mapping from Power_Hindex
    hindex = ExcelReader.get_Power_Hindex(case_study_folder + "Power_Hindex.xlsx")
    hindex = hindex.reset_index()
    hindex["p_int"] = hindex["p"].str.extract(r'(\d+)').astype(int)  # Extract the integer part of the "p" column
    hindex["rp_int"] = hindex["rp"].str.extract(r'(\d+)').astype(int)  # Extract the integer part of the "rp" column
    hindex["k_int"] = hindex["k"].str.extract(r'(\d+)').astype(int)  # Extract the integer part of the "k" column

    # Filter the dataframe to only include the relevant hours
    hindex = hindex.loc[(hindex["p_int"] >= start_hour) & (hindex["p_int"] <= start_hour + number_of_hours - 1)]

    # Plot the data
    index = [i + 1 for i in range(len(hindex))]

    if plot_regret:
        nr_cases = len(df.index.get_level_values("case").unique())
    else:
        nr_cases = len([case for case in df.index.get_level_values("case").unique() if "regret" not in case])

    fig, axs = plt.subplots(nr_cases, len(df.index.get_level_values("g").unique()), figsize=(6 * len(df.index.get_level_values("g").unique()), 2 * nr_cases))

    i_correction = 0  # Correction for skipped regret cases in the loop below
    for i, case in enumerate(df.index.get_level_values("case").unique()):
        if not plot_regret and "regret" in case:
            i_correction += 1
            continue
        i = i - i_correction  # Adjust index if regret cases are skipped
        for j, g in enumerate(df.index.get_level_values("g").unique()):

            data_vGenP = {}
            data_bar_startup = {}
            data_bar_shutdown = {}
            data_bar_min_uptime_height = {}
            data_bar_min_downtime_bottom = {}
            data_demand = {}
            data_vPNS = {}
            data_vEPS = {}
            data_vCommit = {}

            for counter, (_, row) in enumerate(hindex.iterrows()):
                counter += 1
                rp = row["rp"] if case != "Truth " and "regret" not in case else "rp01"
                k = row["k"] if case != "Truth " and "regret" not in case else row["p"].replace("h", "k")
                data_vGenP[counter] = df.loc[case, rp, k, g]["vGenP"]
                data_vCommit[counter] = df.loc[case, rp, k, g]["vCommit"]
                data_bar_startup[counter] = df.loc[case, rp, k, g]["vStartup"]
                data_bar_shutdown[counter] = df.loc[case, rp, k, g]["vShutdown"]
                data_demand[counter] = df.loc[case, rp, k, g]["pDemandP"]
                data_vPNS[counter] = df.loc[case, rp, k, g]["vPNS"]
                data_vEPS[counter] = df.loc[case, rp, k, g]["vEPS"]

            for counter, (_, row) in enumerate(hindex.iterrows()):
                counter += 1
                data_bar_min_uptime_height[counter] = sum([data_bar_startup[a] for a in [counter - b for b in range(0, int(df.loc[case, rp, k, g]["pMinUpTime"] - 1)) if counter - b > 0]])
                data_bar_min_downtime_bottom[counter] = 1 - sum([data_bar_shutdown[a] for a in [counter - b for b in range(0, int(df.loc[case, rp, k, g]["pMinDownTime"] - 1)) if counter - b > 0]])

            axs2 = axs[i].twinx()
            axs2.set_title(f"{case.replace("-regret", ": Nearest Feasible Truth-Solution")}")
            axs2.set_ylim(0, 3)
            axs2.bar(index, data_bar_startup.values(), color="green", alpha=0.5, bottom=[list(data_vCommit.values())[-1]] + list(data_vCommit.values())[:-1], width=1, label="Startup")
            axs2.bar(index, data_bar_shutdown.values(), color="red", alpha=0.5, bottom=data_vCommit.values(), width=1, label="Shutd.")
            axs2.plot(index, data_vCommit.values(), color="gray", alpha=0.5, label="Commit", linewidth=1.5)
            axs2.set_ylabel("Startup / Shutdown", color="black")

            axs2.bar(index, data_bar_min_uptime_height.values(), color="green", alpha=0.2, width=1)
            axs2.bar(index, bottom=data_bar_min_downtime_bottom.values(), height=[1 - x for x in data_bar_min_downtime_bottom.values()], color="red", alpha=0.2, width=1)

            axs2.hlines(y=1, xmin=0, xmax=len(data_bar_shutdown.values()), color="gray", linestyle=(0, (1, 1)), alpha=0.5)
            axs2.set_yticks([0, 1], ["0", "1"])
            axs2.legend(loc='lower right', fontsize='x-small')

            # Plot demand on second y-axis, add PNS and EPS
            axs[i].set_ylim(-1, 1)
            axs[i].plot(index, data_demand.values(), color="blue", alpha=0.3, label="Demand")
            axs[i].plot(index, data_vGenP.values(), color="black", alpha=0.3, label="Prod.")

            axs[i].bar(index, data_vPNS.values(), color="orange", alpha=0.3, label="PNS", bottom=data_vGenP.values())
            axs[i].bar(index, data_vEPS.values(), color="purple", alpha=0.3, label="EPS", bottom=data_demand.values())
            axs[i].legend(loc='upper right', fontsize='x-small')

            axs[i].hlines(y=0, xmin=0, xmax=len(data_bar_shutdown.values()), color="gray", linestyle=(0, (1, 1)), alpha=0.5)
            axs[i].set_ylabel("Generation / Demand", color="black")
            axs[i].set_yticks([0, 0.5, 1], ["0.0", "0.5", "1.0"])

            # Set ticks and vertical lines
            index_labels = []
            index_positions = []
            axvline_thick_positions = []
            axvline_thin_positions = []
            for x in index:
                if x == index[0]:  # First index
                    index_labels.append(x + start_hour - 1)
                    index_positions.append(x)
                    if (x + start_hour - 2) % 24 == 0:  # If it's the start of a new day, add a thick line, else a thin line
                        axvline_thick_positions.append(x)
                    else:
                        axvline_thin_positions.append(x)
                elif x == index[-1]:  # Last index
                    index_labels.append(x + start_hour - 1)
                    index_positions.append(x)
                    if (x + start_hour - 2) % 24 == 0:  # If it's the start of a new day, add a thick line, else a thin line
                        axvline_thick_positions.append(x)
                    else:
                        axvline_thin_positions.append(x)
                elif (x + start_hour - 2) % 24 == 0:
                    axvline_thick_positions.append(x)  # Every 24th index (i.e., every day)
                    if abs(x - index[0]) > 2 and abs(x - index[-1]) > 2:  # Every 24th index (i.e., every day), if distance to first and last is big enough (to not overlap)
                        index_labels.append(x + start_hour - 1)
                        index_positions.append(x)

            axs[i].set_xticks(index_positions)
            axs[i].set_xticklabels(index_labels)
            for x in axvline_thick_positions:
                axs[i].axvline(x=x, color="gray", linestyle="--", alpha=0.5)
            for x in axvline_thin_positions:
                axs[i].axvline(x=x, color="gray", linestyle="-", alpha=0.2)

    plt.tight_layout()
    plt.show()


def add_UnitCommitmentSlack_And_FixVariables(regret_lego, original_model: pyo.Model, hindex_df: pd.DataFrame, thermalGen_df: pd.DataFrame, PNS_cost: float):
    """
    Adds unit commitment slack variables and constraints to the provided model. This function modifies
    the provided `regret_lego` model by introducing slack variables for startup and shutdown
    correction, adds corresponding constraints and adjusts the objective function to include penalties
    for these deviations.

    :param regret_lego: Model that will be adjusted with new variables, constraints, and adapted
        objective to include unit commitment slack corrections.
    :param original_model: The reference model containing the original startup and shutdown variable
        values, which are being corrected by the slack adjustments integrated into `regret_lego`.
    :param hindex_df: DataFrame containing the mapping of hourly data indices (`h`) to problem indexes (`k`
        and `rp`) for aligning model input data.
    :param thermalGen_df: DataFrame containing attributes related to thermal generators, especially maximum
        production (`MaxProd`).
    :param PNS_cost: A float representing the cost multiplier for power not served (PNS), used as part of the
        penalty in the objective function.
    :return: The function does not return any value. Changes are made directly to the `regret_lego` model.
    """

    # Define helper functions to convert between hourly and problem indices
    def hourly_k_to_rp(k: str, hindex_df: pd.DataFrame) -> str:
        return hindex_df.loc[k.replace("k", "h")]["rp"]

    def hourly_k_to_k(k: str, hindex_df: pd.DataFrame) -> str:
        return hindex_df.loc[k.replace("k", "h")]["k"]

    # Add variables for commit correction
    regret_lego.model.vCommitCorrectHigher = pyo.Var(regret_lego.model.rp, regret_lego.model.k, regret_lego.model.thermalGenerators, doc='Commit correction towards 1 for thermal generator g', domain=pyo.PercentFraction)
    regret_lego.model.vCommitCorrectLower = pyo.Var(regret_lego.model.rp, regret_lego.model.k, regret_lego.model.thermalGenerators, doc='Commit correction towards 0 for thermal generator g', domain=pyo.PercentFraction)

    # Get and adjust Power_hindex from case study
    hindex_df = hindex_df.copy()
    hindex_df = hindex_df.reset_index()
    hindex_df = hindex_df.set_index("p")

    # Add correction constraint which also fixes the commit variable
    regret_lego.model.eCommitCorrect = pyo.Constraint(regret_lego.model.rp, regret_lego.model.k, regret_lego.model.thermalGenerators, doc='Commit correction for thermal generator g',
                                                      rule=lambda m, rp, k, t: m.vCommit[rp, k, t] == (original_model.vCommit[hourly_k_to_rp(k, hindex_df), hourly_k_to_k(k, hindex_df), t].value if not original_model.vCommit[hourly_k_to_rp(k, hindex_df), hourly_k_to_k(k, hindex_df), t].stale else 0) + m.vCommitCorrectHigher[rp, k, t] - m.vCommitCorrectLower[rp, k, t])

    # Add penalty for correcting the commit variable
    regret_lego.model.objective += sum(sum(sum((regret_lego.model.vCommitCorrectHigher[rp, k, t] + regret_lego.model.vCommitCorrectLower[rp, k, t]) * regret_lego.model.pWeight_rp[rp] for rp in regret_lego.model.rp) * regret_lego.model.pWeight_k[k] for k in regret_lego.model.k) * thermalGen_df.loc[t]["MaxProd"] * PNS_cost for t in regret_lego.model.thermalGenerators)


def getUnitCommitmentSlackCost(lego, thermalGen_df: pd.DataFrame, PNS_cost: float) -> float:
    """
    Calculate the unit commitment slack cost based on corrections for startup and
    shutdown values in the model.

    :param lego: LEGO model object containing the Pyomo model and associated
        parameters.
    :param thermalGen_df: DataFrame containing thermal generator data,
        including "MaxProd" values representing maximum production levels.
    :param PNS_cost: Cost associated with Power Not Supplied.
    :return: The total unit commitment slack cost weighted by the given factors.
    """
    return sum(sum(sum((pyo.value(lego.model.vCommitCorrectHigher[rp, k, t]) + pyo.value(lego.model.vCommitCorrectLower[rp, k, t])) * lego.model.pWeight_rp[rp] for rp in lego.model.rp) * lego.model.pWeight_k[k] for k in lego.model.k) * thermalGen_df.loc[t]["MaxProd"] * PNS_cost for t in lego.model.thermalGenerators)


def decompress_mps_file(mps_file_path: Union[str, Path], overwrite_existing_mps: bool = True) -> str:
    """
    Decompresses a .mps.7z file to extract the corresponding .mps file.

    Args:
        mps_file_path: Path to the .mps file (the function will look for .mps.7z)
        overwrite_existing_mps: Whether to overwrite the existing .mps file if it already exists

    Returns:
        str: Path to the extracted .mps file

    Raises:
        FileNotFoundError: If the .mps.7z file doesn't exist
        OSError: If decompression fails
    """
    mps_path = Path(mps_file_path).resolve()
    seven_zip_path = mps_path.with_suffix(mps_path.suffix + ".7z")

    # If .mps file already exists, assume it's already decompressed
    if mps_path.exists():
        if overwrite_existing_mps:
            printer.information(f"Decompressed file already exists: {mps_path}, decompressing anyway and overwriting.")
            mps_path.unlink()  # Remove existing file to allow overwriting
        else:
            printer.information(f"Decompressed file already exists: {mps_path}, skipping decompression as per user request.")
            return str(mps_path)

    # Check 7z file exists
    if not seven_zip_path.exists():
        raise FileNotFoundError(f"Compressed file not found: {seven_zip_path}")

    try:
        with py7zr.SevenZipFile(seven_zip_path, mode='r') as archive:
            # Extract to the parent directory
            archive.extract(path=mps_path.parent)

        if not mps_path.exists():
            raise FileNotFoundError(f"Expected .mps file not found after extraction: {mps_path}")

        return str(mps_path)

    except zipfile.BadZipFile as e:
        raise zipfile.BadZipFile(f"Corrupted zip file: {seven_zip_path}") from e


def compress_mps_file(mps_file_path: Union[str, Path], remove_original: bool = False) -> str:
    """
    Compresses a .mps file to a .mps.7z file.

    Args:
        mps_file_path: Path to the .mps file to compress
        remove_original: Whether to remove the original .mps file after compression

    Returns:
        str: Path to the created .mps.7z file

    Raises:
        FileNotFoundError: If the .mps file doesn't exist
    """
    mps_path = Path(mps_file_path)

    if not mps_path.exists():
        raise FileNotFoundError(f"MPS file not found: {mps_path}")

    seven_zip_path = Path(str(mps_path) + ".7z")

    try:
        # Compress using py7zr
        with py7zr.SevenZipFile(seven_zip_path, 'w') as archive:
            archive.write(mps_path, mps_path.name)

        if remove_original:
            mps_path.unlink()

        return str(seven_zip_path)

    except Exception as e:
        # Clean up partially created 7z file on error
        if seven_zip_path.exists():
            seven_zip_path.unlink()
        raise OSError(f"Compression failed: {str(e)}") from e


class MPSFileManager:
    """
    Context manager that automatically handles MPS file compression/decompression using 7zip.

    Usage:
        # Single file - returns string path directly
        with MPSFileManager('path1.mps') as mps_file:
            # Use the decompressed file (mps_file is a string)
            pass

        # Multiple files - returns list of paths
        with MPSFileManager(['path1.mps', 'path2.mps']) as mps_files:
            # Use the decompressed files (mps_files is a list)
            pass

        # Files are automatically cleaned up when exiting the context

    Args:
        mps_file_paths: Path or list of paths to .mps files (will look for .mps.7z if .mps doesn't exist)
        remove_decompressed_on_exit: Whether to remove decompressed .mps files on exit
        decompress_even_if_mps_exists: Whether to decompress even if .mps file already exists
    """

    def __init__(self, mps_file_paths: Union[str, Path, List[Union[str, Path]]],
                 remove_decompressed_on_exit: bool = True, decompress_even_if_mps_exists: bool = True):
        # Handle single file or list of files
        if isinstance(mps_file_paths, (str, Path)):
            self.mps_file_paths = [Path(mps_file_paths)]
            self.is_single_file = True
        else:
            self.mps_file_paths = [Path(p) for p in mps_file_paths]
            self.is_single_file = False

        self.remove_decompressed_on_exit = remove_decompressed_on_exit
        self.decompress_even_if_mps_exists = decompress_even_if_mps_exists
        self.extracted_files = []
        self.originally_compressed = []  # Files that were compressed and we decompressed

    def __enter__(self):
        for mps_path in self.mps_file_paths:
            seven_zip_path = mps_path.with_suffix(mps_path.suffix + '.7z')

            if mps_path.exists() and not self.decompress_even_if_mps_exists:
                printer.information(f"Decompressed file already exists: {mps_path}, skipping decompression as per user request.")
                self.extracted_files.append(mps_path)
            elif seven_zip_path.exists():
                # File is compressed - decompress it for use
                self.originally_compressed.append(mps_path)
                extracted_path = decompress_mps_file(mps_path)
                self.extracted_files.append(Path(extracted_path))
            elif mps_path.exists() and self.decompress_even_if_mps_exists:
                printer.warning(f"Compressed file not found: {seven_zip_path}, but decompressed file exists: {mps_path} - using it, please check!")
                self.extracted_files.append(mps_path)
            else:
                raise FileNotFoundError(f"Neither {mps_path} nor {seven_zip_path} exists")

        # Return single path or list based on input type
        extracted_paths = [str(f) for f in self.extracted_files]
        if self.is_single_file:
            return extracted_paths[0]
        else:
            return extracted_paths

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.remove_decompressed_on_exit:
            for mps_path in self.originally_compressed:
                if mps_path.exists():
                    mps_path.unlink()  # Delete the decompressed file


def _compute_variable_weight(idx, zoi_i, all_i, all_g, zoi_g, line_weights, hub_connections):
    """
    Compute the weight for a variable based on its index and zone of interest.

    Shared helper function used by both sequential and parallel processing.

    :param idx: Variable index (can be None, scalar, or tuple)
    :param zoi_i: Set of buses in zone of interest
    :param all_i: Set of all buses
    :param all_g: Set of all generators
    :param zoi_g: Set of generators in zone of interest
    :param line_weights: Dict mapping line tuples to weights
    :param hub_connections: Set of hub connection tuples
    :return: Weight (0.0, 0.5, or 1.0)
    """
    if idx is None:
        return 1.0

    if not isinstance(idx, tuple):
        idx = (idx,)

    # Check for line indices using pre-computed weights (most common for large models)
    if len(idx) >= 3:
        for start in range(len(idx) - 2):
            potential_line = (idx[start], idx[start + 1], idx[start + 2])
            if potential_line in line_weights:
                return line_weights[potential_line]

    # Check for hub connection indices
    if hub_connections:
        for start in range(len(idx) - 1):
            potential_hub_conn = (idx[start], idx[start + 1])
            if potential_hub_conn in hub_connections:
                return 1.0 if potential_hub_conn[1] in zoi_i else 0.0

    # Check bus/generator membership directly (avoid creating intermediate sets)
    has_bus_index = False
    has_generator_index = False
    bus_in_zoi = True
    generator_in_zoi = True

    for elem in idx:
        if elem in all_i:
            has_bus_index = True
            if elem not in zoi_i:
                bus_in_zoi = False
        if elem in all_g:
            has_generator_index = True
            if elem not in zoi_g:
                generator_in_zoi = False

    if has_bus_index:
        return 1.0 if bus_in_zoi else 0.0
    if has_generator_index:
        return 1.0 if generator_in_zoi else 0.0

    return 1.0


def _process_variables_chunk(chunk_data):
    """
    Worker function for parallel processing of variable weights.
    Must be at module level to be picklable.

    :param chunk_data: Tuple of (var_indices, var_values, zoi_i, all_i, all_g, zoi_g,
                                  line_weights, hub_connections, line_filter)
    :return: Sum of weighted contributions for this chunk
    """
    var_indices, var_values, var_coefs, zoi_i, all_i, all_g, zoi_g, line_weights, hub_connections, line_filter = chunk_data

    zoi_i = set(zoi_i)
    all_i = set(all_i)
    all_g = set(all_g)
    zoi_g = set(zoi_g)
    hub_connections = set(hub_connections) if hub_connections else set()

    # Compute sum for this chunk
    total = 0.0
    weight_cache = {}

    for idx, val, coef in zip(var_indices, var_values, var_coefs):
        if idx not in weight_cache:
            weight_cache[idx] = _compute_variable_weight(idx, zoi_i, all_i, all_g, zoi_g, line_weights, hub_connections)
        weight = weight_cache[idx]
        if weight > 0.0:
            total += weight * coef * val

    return total


def evaluate_zoi_objective(model: pyo.ConcreteModel, line_filter: str = "both", force_build_expression: bool = False,
                           enable_parallel: bool = True, parallel_threshold: int = 50000) -> Tuple[Optional[pyo.Expression], Optional[float]]:
    """
    Evaluate the objective function for components within the zone of interest (ZOI).

    This function introspects the actual objective expression and filters terms based on
    variable indices. It (should) automatically adapt when the objective changes - please check anyway!

    :param model: The relevant model (can be already solved or not)
    :param line_filter: How to filter transmission lines by ZOI buses.
        "both" (default): include line only if both endpoints are in ZOI. Inter-zone lines
                          (exactly one endpoint in ZOI) get 50% weight.
        "any": include line if at least one endpoint is in ZOI (full weight).
    :param force_build_expression: If True, always build the symbolic expression even if model is solved.
        If False (default), compute value directly when model is solved (faster).
    :param enable_parallel: If True, use multiprocessing for large models (experimental).
        Default True.
    :param parallel_threshold: Minimum number of variables to trigger parallel processing.
        Default 50000.
    :return: Tuple of (expression, value) where:
        - expression: Pyomo expression for the ZOI-filtered objective (None if not built)
        - value: float value if model is solved, else None
    """
    if line_filter not in ("both", "any"):
        raise ValueError(f"line_filter must be 'both' or 'any', got '{line_filter}'")

    zoi_i = set(model.zoi_i)
    all_i = set(model.i)
    all_g = set(model.g)

    zoi_g = {g for g, i in model.gi if i in zoi_i}  # All g in ZOI based on bus location

    # Build line sets for quick lookup
    all_lines = set(model.la)

    # Hub connections: (hub, bus) pairs
    hub_connections = set(model.hubConnections) if hasattr(model, 'hubConnections') else set()

    # Pre-compute line weights for all lines (avoids repeated ZOI membership checks)
    line_weights = {}
    for i, j, c in all_lines:
        i_in_zoi = i in zoi_i
        j_in_zoi = j in zoi_i

        if line_filter == "both":
            if i_in_zoi and j_in_zoi:
                line_weights[(i, j, c)] = 1.0
            elif i_in_zoi or j_in_zoi:
                line_weights[(i, j, c)] = 0.5
            else:
                line_weights[(i, j, c)] = 0.0
        else:  # line_filter == "any"
            if i_in_zoi or j_in_zoi:
                line_weights[(i, j, c)] = 1.0
            else:
                line_weights[(i, j, c)] = 0.0

    def _get_var_weight(var_data: pyo.Var) -> float:
        """
        Determine the weight for a variable in the ZOI objective calculation.

        Returns:
            1.0 if variable fully belongs to ZOI
            0.5 if variable is on inter-zone boundary (line with exactly one endpoint in ZOI)
            0.0 if variable is outside ZOI
        """
        return _compute_variable_weight(var_data.index(), zoi_i, all_i, all_g, zoi_g, line_weights, hub_connections)

    # Decompose objective into linear representation
    repn = generate_standard_repn(model.objective.expr, quadratic=False)

    # Cache variable weights by index to avoid repeated computations
    weight_cache = {}

    # Quick path: compute value directly if model is solved and expression not needed
    if not force_build_expression:
        try:
            # Use parallel processing for large models if enabled
            num_vars = len(repn.linear_vars)
            if enable_parallel and num_vars >= parallel_threshold:
                # Use multiprocessing for large models
                value = repn.constant if repn.constant else 0.0

                # Prepare data for workers (convert to serializable formats)
                var_indices = [var.index() for var in repn.linear_vars]
                var_values = [var.value for var in repn.linear_vars]
                var_coefs = list(repn.linear_coefs)

                # Prepare shared data structures (as tuples/lists for pickling)
                shared_data = (
                    list(zoi_i),
                    list(all_i),
                    list(all_g),
                    list(zoi_g),
                    dict(line_weights),
                    list(hub_connections) if hub_connections else [],
                    line_filter
                )

                # Split work into chunks (one per CPU core)
                # Windows has a limit of 63 handles for WaitForMultipleObjects
                # Pool creates workers + ~2 management handles, so cap at 60 to stay under 63
                max_workers = cpu_count()
                if sys.platform == 'win32':
                    max_workers = min(max_workers, 60)
                n_workers = max_workers
                printer.information(f"Evaluating ZOI objective in parallel using {n_workers} workers...")
                chunk_size = max(1, num_vars // n_workers)
                chunks = []

                for i in range(0, num_vars, chunk_size):
                    chunk = (
                        var_indices[i:i + chunk_size],
                        var_values[i:i + chunk_size],
                        var_coefs[i:i + chunk_size],
                        *shared_data
                    )
                    chunks.append(chunk)

                # Process chunks in parallel
                with Pool(processes=n_workers) as pool:
                    chunk_results = pool.map(_process_variables_chunk, chunks)

                # Sum results from all chunks
                value += sum(chunk_results)
                return None, value

            else:
                # Sequential processing for small models
                value = repn.constant if repn.constant else 0.0
                for coef, var in zip(repn.linear_coefs, repn.linear_vars):
                    idx_key = var.index()
                    if idx_key not in weight_cache:
                        weight_cache[idx_key] = _get_var_weight(var)
                    weight = weight_cache[idx_key]
                    if weight > 0.0:
                        value += weight * coef * var.value
                return None, value
        except (ValueError, AttributeError):
            # Model not solved or variable has no value, fall through to build expression
            pass

    # Slow path: build symbolic expression (needed if model not solved or forced)
    zoi_expr = repn.constant if repn.constant else 0.0

    for coef, var in zip(repn.linear_coefs, repn.linear_vars):
        idx_key = var.index()
        if idx_key not in weight_cache:
            weight_cache[idx_key] = _get_var_weight(var)
        weight = weight_cache[idx_key]
        if weight > 0.0:
            zoi_expr += weight * coef * var

    # Try to evaluate if model is solved
    value = None
    try:
        value = pyo.value(zoi_expr)
    except ValueError:
        pass

    return zoi_expr, value


def extract_zoi_objective_data(model: pyo.ConcreteModel) -> Dict:
    """
    Extract minimal data needed to recalculate ZOI objectives from a solved model.
    This creates a lightweight representation that can be pickled efficiently.

    :param model: Solved Pyomo model
    :return: Dictionary with ZOI objective data
    """
    from pyomo.repn import generate_standard_repn

    printer.information("Extracting ZOI objective data from model...")

    # Decompose objective into linear representation
    repn = generate_standard_repn(model.objective.expr, quadratic=False)

    # Extract variable values with composite keys (var_name, index)
    var_data = {}
    for var in repn.linear_vars:
        var_name = var.parent_component().name
        idx = var.index()
        var_data[(var_name, idx)] = pyo.value(var)

    # Extract sets
    sets_data = {
        'i': list(model.i),
        'g': list(model.g),
        'gi': list(model.gi),
        'la': list(model.la),
        'zoi_i': list(model.zoi_i),
    }

    # Check for hub connections
    if hasattr(model, 'hubConnections'):
        sets_data['hubConnections'] = list(model.hubConnections)
    else:
        sets_data['hubConnections'] = []

    # Extract objective components
    objective_data = {
        'constant': repn.constant if repn.constant else 0.0,
        'linear_vars_info': [(var.parent_component().name, var.index()) for var in repn.linear_vars],
        'linear_coefs': list(repn.linear_coefs),
    }

    # Calculate original ZOI objective
    _, zoi_value = evaluate_zoi_objective(model, line_filter="both")

    zoi_data = {
        'var_values': var_data,
        'sets': sets_data,
        'objective': objective_data,
        'zoi_objective_value': zoi_value,
    }

    printer.success(f"Extracted ZOI objective data (ZOI value: {zoi_value:.2f})")
    return zoi_data


def evaluate_zoi_objective_from_data(zoi_data: Dict, new_zoi_i: Optional[List] = None,
                                      line_filter: str = "both") -> float:
    """
    Recalculate ZOI objective from extracted data with optionally different ZOI definition.

    :param zoi_data: Dictionary returned by extract_zoi_objective_data
    :param new_zoi_i: Optional new ZOI bus set. If None, uses original zoi_i from data
    :param line_filter: How to filter transmission lines ("both" or "any")
    :return: ZOI objective value
    """
    if line_filter not in ("both", "any"):
        raise ValueError(f"line_filter must be 'both' or 'any', got '{line_filter}'")

    # Use provided ZOI or fall back to original
    zoi_i = set(new_zoi_i) if new_zoi_i is not None else set(zoi_data['sets']['zoi_i'])
    all_i = set(zoi_data['sets']['i'])
    all_g = set(zoi_data['sets']['g'])

    # Get zoi_g based on ZOI buses
    gi_set = set(zoi_data['sets']['gi'])
    zoi_g = {g for g, i in gi_set if i in zoi_i}

    # Build line sets
    all_lines = set(zoi_data['sets']['la'])
    hub_connections = set(zoi_data['sets']['hubConnections']) if zoi_data['sets']['hubConnections'] else set()

    # Pre-compute line weights
    line_weights = {}
    for i, j, c in all_lines:
        i_in_zoi = i in zoi_i
        j_in_zoi = j in zoi_i

        if line_filter == "both":
            if i_in_zoi and j_in_zoi:
                line_weights[(i, j, c)] = 1.0
            elif i_in_zoi or j_in_zoi:
                line_weights[(i, j, c)] = 0.5
            else:
                line_weights[(i, j, c)] = 0.0
        else:  # line_filter == "any"
            if i_in_zoi or j_in_zoi:
                line_weights[(i, j, c)] = 1.0
            else:
                line_weights[(i, j, c)] = 0.0

    # Calculate ZOI objective value
    value = zoi_data['objective']['constant']
    var_values = zoi_data['var_values']

    weight_cache = {}

    # Check if we have new format (linear_vars_info) or old format (linear_vars_indices)
    if 'linear_vars_info' in zoi_data['objective']:
        # New format: (var_name, idx) pairs
        for (var_name, idx), coef in zip(zoi_data['objective']['linear_vars_info'],
                                          zoi_data['objective']['linear_coefs']):
            if idx not in weight_cache:
                weight_cache[idx] = _compute_variable_weight(
                    idx, zoi_i, all_i, all_g, zoi_g, line_weights, hub_connections
                )
            weight = weight_cache[idx]
            if weight > 0.0:
                var_key = (var_name, idx)
                value += weight * coef * var_values.get(var_key, 0.0)
    else:
        # Old format: indices only (backward compatibility)
        for idx, coef in zip(zoi_data['objective']['linear_vars_indices'],
                             zoi_data['objective']['linear_coefs']):
            if idx not in weight_cache:
                weight_cache[idx] = _compute_variable_weight(
                    idx, zoi_i, all_i, all_g, zoi_g, line_weights, hub_connections
                )
            weight = weight_cache[idx]
            if weight > 0.0:
                value += weight * coef * var_values.get(idx, 0.0)

    return value


def evaluate_gen_investment_by_technology(model: pyo.ConcreteModel, filter_zoi: bool = True) -> Dict[str, float]:
    """
    Evaluate generator investment capacity by technology.

    Calculates invested capacity as vGenInvest × pMaxProd and aggregates by technology.

    :param model: The Pyomo model with solved vGenInvest values
    :param filter_zoi: If True, only include generators in zone of interest (zoi_i).
                       If False, include all generators.
    :return: Dictionary mapping technology -> total invested capacity
    """
    from collections import defaultdict

    # Get sets
    zoi_i = set(model.zoi_i) if filter_zoi else None

    # Calculate zoi_g if filtering by ZOI
    if filter_zoi and zoi_i:
        zoi_g = {g for g, i in model.gi if i in zoi_i}
    else:
        zoi_g = None

    # Aggregate investments by technology
    tech_capacity = defaultdict(float)

    for g, tec in model.gtec:
        # Skip if filtering by ZOI and generator not in ZOI
        if zoi_g is not None and g not in zoi_g:
            continue

        # Calculate invested capacity: vGenInvest × pMaxProd
        invest_units = pyo.value(model.vGenInvest[g])
        if invest_units is None or invest_units == 0:
            continue

        max_prod = pyo.value(model.pMaxProd[g])
        capacity = invest_units * max_prod

        tech_capacity[tec] += capacity

    return dict(tech_capacity)


if __name__ == "__main__":
    import argparse
    from rich_argparse import RichHelpFormatter

    parser = argparse.ArgumentParser(description="Utility functions for LEGO", formatter_class=RichHelpFormatter)
    parser.add_argument("function", choices=["compress", "decompress"], help="Select function to execute")
    parser.add_argument("mpsFile", help="Path to .mps file (for compress) or .mps.7z file (for decompress)")
    args = parser.parse_args()

    if args.function == "compress":
        printer.information(f"Compressing file: {args.mpsFile}")
        output_path = compress_mps_file(args.mpsFile, remove_original=False)
        printer.information(f"Compressed file created at: {output_path}")
    elif args.function == "decompress":
        printer.information(f"Decompressing file: {args.mpsFile}")
        if os.path.exists(args.mpsFile):
            printer.warning(f"Decompressed file already exists: {args.mpsFile}, decompressing anyway and overwriting.")
        output_path = decompress_mps_file(args.mpsFile, overwrite_existing_mps=True)
        printer.information(f"Decompressed file created at: {output_path}")


def analyze_infeasible_constraints(model) -> None:
    """
    Comprehensive analysis of infeasible constraints using pyomo's diagnostic tools

    :param model: pyomo model object containing the Pyomo model to check
    """
    print("\n" + "=" * 80)
    print("COMPREHENSIVE INFEASIBILITY ANALYSIS")
    print("=" * 80 + "\n")

    # First, check for infeasible variable bounds
    print("-" * 40)
    print("1. VARIABLE BOUNDS ANALYSIS:")
    print("-" * 40)
    var_bound_violations = {}
    total_var_violations = 0

    for var, infeasible in find_infeasible_bounds(model, tol=1e-6):
        var_name = var.name.split('[')[0]
        if var_name not in var_bound_violations:
            var_bound_violations[var_name] = []

        violation_msg = ""
        if infeasible & 4:
            violation_msg = "no value assigned"
        else:
            if infeasible & 1:
                violation_msg += f"value={var.value:.4f} < lower={var.lb:.4f}"
            if infeasible & 2:
                if violation_msg:
                    violation_msg += " AND "
                violation_msg += f"value={var.value:.4f} > upper={var.ub:.4f}"

        var_bound_violations[var_name].append({
            'var': var,
            'violation': violation_msg
        })
        total_var_violations += 1

    if var_bound_violations:
        print(f"Found {total_var_violations} variable bound violations across {len(var_bound_violations)} variable types:")
        for var_name, violations in list(var_bound_violations.items())[:5]:  # Show first 5 types
            print(f"  \n - {var_name}: {len(violations)} violations")
            for i, violation in enumerate(violations[:3]):  # Show first 3 of each type
                var = violation['var']
                index_part = f"[{var.index()}]" if hasattr(var, 'index') and var.index() is not None else ""
                print(f"    {var_name}{index_part}: {violation['violation']}")
            if len(violations) > 3:
                print(f"    ... and {len(violations) - 3} more")
        if len(var_bound_violations) > 5:
            print(f"  ... and {len(var_bound_violations) - 5} more variable types")
    else:
        print("No variable bound violations found.")
    print()

    # Now analyze constraint infeasibilities
    print("-" * 40)
    print("2. CONSTRAINT INFEASIBILITY ANALYSIS:")
    print("-" * 40)

    constraint_groups = {}
    evaluation_error_constraints = {}

    for constr, body_value, infeasible in find_infeasible_constraints(model, tol=1e-6):
        constraint_name = constr.name.split('[')[0]

        if constraint_name not in constraint_groups:
            constraint_groups[constraint_name] = {
                'infeasible': [],
                'eval_errors': 0
            }

        if infeasible & 4:  # Evaluation error
            constraint_groups[constraint_name]['eval_errors'] += 1

            # For evaluation errors, try to identify problematic variables
            if constraint_name not in evaluation_error_constraints:
                evaluation_error_constraints[constraint_name] = {
                    'sample_constraint': constr,
                    'count': 0
                }
            evaluation_error_constraints[constraint_name]['count'] += 1

        else:
            # Regular bound violations
            violation_parts = []
            if infeasible & 1:
                lb = pyo.value(constr.lower, exception=False)
                violation_parts.append(f"body={body_value:.4f} < lower={lb:.4f}")
            if infeasible & 2:
                ub = pyo.value(constr.upper, exception=False)
                violation_parts.append(f"body={body_value:.4f} > upper={ub:.4f}")

            violation_info = " | ".join(violation_parts)
            constraint_groups[constraint_name]['infeasible'].append({
                'constraint': constr,
                'violation': violation_info
            })

    # Count total constraints for context
    total_constraints_by_type = {}
    for constraint in model.component_objects(pyo.Constraint, active=True):
        base_name = constraint.name
        total_constraints_by_type[base_name] = len(list(constraint)) if constraint.is_indexed() else 1

    # Display constraint summary
    total_constraint_types = len(total_constraints_by_type)
    infeasible_constraint_types = len(constraint_groups)
    total_regular_violations = sum(len(group['infeasible']) for group in constraint_groups.values())
    total_eval_errors = sum(group['eval_errors'] for group in constraint_groups.values())

    print(f"CONSTRAINT SUMMARY:")
    print(f"  Total constraint types: {total_constraint_types}")
    print(f"  Constraint types with issues: {infeasible_constraint_types}")
    print(f"  Regular bound violations: {total_regular_violations}")
    print(f"  Evaluation errors: {total_eval_errors}")
    print()

    # Show regular constraint violations first
    if total_regular_violations > 0:
        print("BOUND VIOLATION DETAILS:")
        for constraint_name, info in constraint_groups.items():
            if info['infeasible']:
                violation_count = len(info['infeasible'])
                total_count = total_constraints_by_type.get(constraint_name, "Unknown")

                print(f"  {constraint_name}: {violation_count}/{total_count} violated")
                for i, violation in enumerate(info['infeasible'][:3]):
                    constr = violation['constraint']
                    index_part = f"[{constr.index()}]" if hasattr(constr, 'index') and constr.index() is not None else ""
                    print(f"    {constraint_name}{index_part}: {violation['violation']}")
                if violation_count > 3:
                    print(f"    ... and {violation_count - 3} more")
        print()

    # Show evaluation error details
    if evaluation_error_constraints:
        print("EVALUATION ERROR ANALYSIS:")
        print("These constraints cannot be evaluated (usually due to missing variable values):")

        for constraint_name, info in evaluation_error_constraints.items():
            total_count = total_constraints_by_type.get(constraint_name, "Unknown")
            print(f" \n - {constraint_name}: {info['count']}/{total_count} have evaluation errors")

            # Try to identify variables in a sample constraint
            sample_constr = info['sample_constraint']
            try:
                constraint_vars = list(identify_variables(sample_constr.expr, include_fixed=True))
                unvalued_vars = [v for v in constraint_vars if v.value is None]

                if unvalued_vars:
                    print(f"    Variables without values in this constraint type:")
                    var_types = {}
                    for v in unvalued_vars[:10]:  # Show first 10
                        var_base = v.name.split('[')[0]
                        if var_base not in var_types:
                            var_types[var_base] = 0
                        var_types[var_base] += 1

                    for var_type, count in var_types.items():
                        print(f"      {var_type}: {count} variables without values")
                else:
                    print(f"    All variables have values - constraint expression may have other issues")

            except Exception as e:
                print(f"    Could not analyze constraint variables: {e}")
        print()

    if total_regular_violations == 0 and total_eval_errors == 0:
        print("No infeasible constraints found with current tolerance (1e-6)")

    print("=" * 80)
