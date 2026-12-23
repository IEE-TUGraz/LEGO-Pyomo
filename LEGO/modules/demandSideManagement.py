import typing
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyomo.environ as pyo
from matplotlib.colors import LinearSegmentedColormap
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as ExcelImage

from InOutModule.CaseStudy import CaseStudy
from LEGO import LEGOUtilities


@LEGOUtilities.safetyCheck_AddElementDefinitionsAndBounds
def add_element_definitions_and_bounds(model: pyo.ConcreteModel, cs: CaseStudy) -> typing.Tuple[list[pyo.Var], list[pyo.Var]]:
    # Lists for defining stochastic behavior. First stage variables are common for all scenarios, second stage variables are scenario-specific.
    first_stage_variables = []
    second_stage_variables = []

    # Parameters
    model.pDemandND = pyo.Param(model.rp, model.k, model.i, initialize=cs.dPower_DemandNonDeferrable["value"], doc='Non-deferrable part of the original demand at bus i in representative period rp and timestep k', )
    model.pFlexibleDemand = pyo.Param(model.rp, model.k, model.i, initialize=lambda m, rp, k, i: max(0.0, m.pDemandP[rp, k, i] - m.pDemandND[rp, k, i], ), doc="Flexible part of the original demand profile", )
    model.pShiftCost = pyo.Param(model.i, initialize=cs.dPower_DemandSideManagementPerNode["ShiftCost"], doc="Per-node cost of demand shifting [€/(MW*timestep)]")
    model.pMaxDSMShift = pyo.Param(model.i, initialize=cs.dPower_DemandSideManagementPerNode["MaximumShift"], doc="Maximum amount of timesteps which the demand at this node can be shifted [timestep]")

    # Variables
    model.vDemandIncrease = pyo.Var(model.rp, model.k, model.i, within=pyo.NonNegativeReals, bounds=lambda m, rp, k, i: (0, m.pFlexibleDemand[rp, k, i]), doc="Demand increased (d^+) [MWh]")
    first_stage_variables += [model.vDemandIncrease]
    model.vDemandDecrease = pyo.Var(model.rp, model.k, model.i, within=pyo.NonNegativeReals, bounds=lambda m, rp, k, i: (0, m.pFlexibleDemand[rp, k, i]), doc="Demand decrease (d^-) [MWh]")
    first_stage_variables += [model.vDemandDecrease]
    model.vDemandDeferral = pyo.Var(model.rp, model.k, model.i, within=pyo.Reals, doc="Accumulated demand deferral state (e_t) [MWh]")
    first_stage_variables += [model.vDemandDeferral]

    # Binaries
    model.bIncrease = pyo.Var(model.rp, model.k, model.i, within=pyo.Binary, doc="1 if demand is increased, 0 otherwise (\\delta_t)")
    first_stage_variables += [model.bIncrease]

    # Pre-Calculated helpers
    model.hDSMFutureTimesteps = {i: {k: LEGOUtilities.set_range_cyclic(model.k, model.k.ord(k) + 1, model.k.ord(k) + model.pMaxDSMShift[i], True) for k in model.k} for i in model.i}  # Set of all relevant future timesteps for DSM for each i and k
    model.hDSMPastTimesteps = {i: {k: LEGOUtilities.set_range_cyclic(model.k, model.k.ord(k) - model.pMaxDSMShift[i] + 1, model.k.ord(k), True) for k in model.k} for i in model.i}  # Set of all relevant past timesteps for DSM for each i and k

    return first_stage_variables, second_stage_variables


@LEGOUtilities.safetyCheck_addConstraints([add_element_definitions_and_bounds])
def add_constraints(model: pyo.ConcreteModel, cs: CaseStudy):
    @model.Constraint(model.rp, model.k, model.i, doc="Accumulated demand deferral balance (Constraint 56 in Morales-Espana et al.)")
    def eDemandDeferral(m, rp, k, i):
        return m.vDemandDeferral[rp, k, i] == m.vDemandDeferral[rp, m.k.prevw(k), i] + m.vDemandIncrease[rp, k, i] - m.vDemandDecrease[rp, k, i]

    @model.Constraint(model.rp, model.k, model.i, doc="Deferral bounded by future increased demand (Constraint 57 in Morales-Espana et al.)")
    def eDemandDeferralUpperFutureIncrease(m, rp, k, i):
        return m.vDemandDeferral[rp, k, i] <= sum(m.vDemandIncrease[rp, relevant_k, i] for relevant_k in m.hDSMFutureTimesteps[i][k])

    @model.Constraint(model.rp, model.k, model.i, doc="Deferral bounded by current and past decreased demand (Constraint 58 in Morales-Espana et al.)")
    def eDemandDeferralUpperPastDecrease(m, rp, k, i):
        return m.vDemandDeferral[rp, k, i] <= sum(m.vDemandDecrease[rp, relevant_k, i] for relevant_k in m.hDSMPastTimesteps[i][k])

    @model.Constraint(model.rp, model.k, model.i, doc="Deferral bounded by future decreased demand (Constraint 59 in Morales-Espana et al.)")
    def eDemandDeferralLowerFutureDecrease(m, rp, k, i):
        return m.vDemandDeferral[rp, k, i] >= -sum(m.vDemandDecrease[rp, relevant_k, i] for relevant_k in m.hDSMFutureTimesteps[i][k])

    @model.Constraint(model.rp, model.k, model.i, doc="Deferral bounded by current and past increased demand (Constraint 60 in Morales-Espana et al.)")
    def eDemandDeferralLowerPastIncrease(m, rp, k, i):
        return m.vDemandDeferral[rp, k, i] >= -sum(m.vDemandIncrease[rp, relevant_k, i] for relevant_k in m.hDSMPastTimesteps[i][k])

    @model.Constraint(model.rp, model.k, model.i, doc="Activates the increased-demand upper bound with a binary switch. (Constraint 61 in Morales-Espana et al.)")
    def eDemandIncreaseLimit(m, rp, k, i):
        return m.vDemandIncrease[rp, k, i] <= m.bIncrease[rp, k, i] * m.pFlexibleDemand[rp, k, i]

    @model.Constraint(model.rp, model.k, model.i, doc="Activates the decreased-demand upper bound with a binary switch. (Constraint 62 in Morales-Espana et al.)")
    def eDemandDecreaseLimit(m, rp, k, i):
        return m.vDemandDecrease[rp, k, i] <= (1 - m.bIncrease[rp, k, i]) * m.pFlexibleDemand[rp, k, i]

    # Adjust pDemand for eDC_BalanceP (D^total = (D^nonDeferrable + D^flex) + d^+ - d^-) (modified Constraint 55 in Morales-Espana et al.)
    for rp in model.rp:
        for k in model.k:
            for i in model.i:
                model.eDC_BalanceP_expr[rp, k, i] += model.vDemandDecrease[rp, k, i] - model.vDemandIncrease[rp, k, i]

    # Add shifting cost (only for one side (Increase) since every shifted demand would otherwise be counted twice)
    first_stage_objective = sum(model.vDemandIncrease[rp, k, i] * model.pShiftCost[i] for rp in model.rp for k in model.k for i in model.i)
    second_stage_objective = 0

    # Adjust objective and return first_stage_objective expression
    model.objective.expr += first_stage_objective + second_stage_objective
    return first_stage_objective


# TODO: Check if we need this below

# -----------------------------------------------------------------------------
# _draw_demand_shift_heatmap
#
# Draws one heatmap on an existing Matplotlib axis.
#
# axis: Matplotlib axis receiving the plot.
# shift_matrix: Destination-by-source demand shift matrix.
# timestep_labels: Labels shown on both axes.
# eps: Minimum value shown as a numeric annotation.
# vmin/vmax: Optional heatmap color limits.
# tick_fontsize: Optional axis tick font size.
# returns: The Matplotlib image artist used for the colorbar.
# -----------------------------------------------------------------------------
def _draw_demand_shift_heatmap(
    axis,
    shift_matrix,
    timestep_labels,
    eps,
    vmin=None,
    vmax=None,
    tick_fontsize=None,
):
    # Use a light heatmap and a grey diagonal to distinguish shifts from no change.
    axis.set_facecolor("white")
    axis.figure.patch.set_facecolor("white")
    shift_cmap = LinearSegmentedColormap.from_list(
        "white_yellow_red", ["#ffffff", "#fff3b0", "#fdae61", "#c51b1d"]
    )
    image = axis.imshow(
        shift_matrix,
        cmap=shift_cmap,
        aspect="auto",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
    )

    # Cover the main diagonal with grey blocks.
    for position in range(len(timestep_labels)):
        axis.add_patch(
            plt.Rectangle(
                (position - 0.5, position - 0.5),
                1,
                1,
                facecolor="#bdbdbd",
                edgecolor="#d9d9d9",
                linewidth=0.5,
                zorder=2,
            )
        )

    grid_positions = np.arange(-0.5, len(timestep_labels), 1)
    axis.set_xticks(grid_positions, minor=True)
    axis.set_yticks(grid_positions, minor=True)
    axis.grid(which="minor", color="#d9d9d9", linewidth=0.5, zorder=3)
    axis.tick_params(which="minor", bottom=False, left=False)
    axis.set_xticks(range(len(timestep_labels)), timestep_labels)
    axis.set_yticks(range(len(timestep_labels)), timestep_labels)
    if tick_fontsize is not None:
        axis.tick_params(axis="both", labelsize=tick_fontsize)

    axis.text(
        0.76,
        0.18,
        "Anticipated",
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=28 if tick_fontsize is not None else 40,
        color="#555555",
        alpha=0.45,
        fontweight="bold",
        zorder=1.5,
    )
    axis.text(
        0.22,
        0.82,
        "Delayed",
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=28 if tick_fontsize is not None else 40,
        color="#555555",
        alpha=0.45,
        fontweight="bold",
        zorder=1.5,
    )

    for destination_position in range(len(timestep_labels)):
        for source_position in range(len(timestep_labels)):
            value = shift_matrix[destination_position, source_position]
            if value > eps:
                axis.text(
                    source_position,
                    destination_position,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7 if tick_fontsize else None,
                    zorder=5,
                )
    return image


# -----------------------------------------------------------------------------
# plot_demand_shifts
#
# Saves PNG heatmaps of optimized demand shifts for each representative period.
#
# model: Solved Pyomo model containing DSM shift variables.
# output_dir: Directory receiving the generated PNG files.
# plot_mode: 1 for aggregate/single-node output; 2 for one plot per bus.
# returns: Paths to the generated PNG files.
# -----------------------------------------------------------------------------
def plot_demand_shifts(
    model: pyo.ConcreteModel,
    output_dir: str = "demand_shift_plots",
    plot_mode: int = 2,
):
    # Stop cleanly if the model was not extended with demand-shift variables.
    if not hasattr(model, "vDemandAnticipatedShift"):
        return []
    # Validate supported plotting modes before creating files.
    if plot_mode not in (1, 2):
        raise ValueError("plot_mode must be 1 (single-node) or 2 (network)")

    # Create the output directory and build source/destination timestep mappings.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    timesteps = list(model.k.ordered_data())
    timestep_labels = [str(int(str(k).replace("k", ""))) for k in timesteps]
    timestep_positions = {k: position for position, k in enumerate(timesteps)}
    plot_paths = []
    eps = 1e-6
    plot_targets = (
        [(None, list(model.i))]
        if plot_mode == 1
        else [(bus, [bus]) for bus in model.i]
    )
    single_node_matrices = []

    for rp in model.rp:
        for plot_bus, buses in plot_targets:
            # Rows are destinations and columns are sources.
            shift_matrix = np.zeros((len(timesteps), len(timesteps)))

            # Add anticipated shifts in the lower-triangle direction.
            for rp_pair, source, destination in model.A:
                if rp_pair == rp:
                    shift_matrix[
                        timestep_positions[destination], timestep_positions[source]
                    ] += sum(
                        pyo.value(
                            model.vDemandAnticipatedShift[
                                rp, source, destination, bus
                            ]
                        )
                        for bus in buses
                    )

            # Add delayed shifts in the upper-triangle direction.
            for rp_pair, source, destination in model.D:
                if rp_pair == rp:
                    shift_matrix[
                        timestep_positions[destination], timestep_positions[source]
                    ] += sum(
                        pyo.value(
                            model.vDemandDelayedShift[
                                rp, source, destination, bus
                            ]
                        )
                        for bus in buses
                    )

            if plot_mode == 1:
                single_node_matrices.append((rp, shift_matrix.copy()))
                continue

            figure, axis = plt.subplots(figsize=(12, 10))
            image = _draw_demand_shift_heatmap(
                axis, shift_matrix, timestep_labels, eps
            )
            figure.colorbar(image, ax=axis, label="Shifted demand [GW]")
            bus_label = "all buses" if plot_bus is None else f"bus={plot_bus}"
            axis.set_title(f"Demand shifting: rp={rp}, {bus_label}")
            axis.set_xlabel("Source timestep k")
            axis.set_ylabel("Destination timestep k")
            figure.tight_layout()
            bus_suffix = "all_buses" if plot_bus is None else str(plot_bus)
            filename = f"demand_shifts_{rp}_{bus_suffix}.png".replace("/", "_")
            plot_path = output_path / filename
            figure.savefig(plot_path, dpi=200)
            plt.close(figure)
            plot_paths.append(str(plot_path))

    if single_node_matrices:
        # Use one common color scale for all representative-period aggregate plots.
        color_max = max(float(matrix.max()) for _, matrix in single_node_matrices) or 1.0
        for rp, shift_matrix in single_node_matrices:
            figure, axis = plt.subplots(figsize=(12, 10))
            image = _draw_demand_shift_heatmap(
                axis,
                shift_matrix,
                timestep_labels,
                eps,
                vmin=0,
                vmax=color_max,
            )
            figure.colorbar(image, ax=axis, label="Shifted demand [GW]")
            axis.set_title(f"Demand shifting: rp={rp}, all buses")
            axis.set_xlabel("Source timestep k")
            axis.set_ylabel("Destination timestep k")

            figure.tight_layout()
            filename = f"demand_shifts_{rp}_all_buses.png".replace("/", "_")
            plot_path = output_path / filename
            figure.savefig(plot_path, dpi=200)
            plt.close(figure)
            plot_paths.append(str(plot_path))

        column_count = 4
        row_count = (len(single_node_matrices) + column_count - 1) // column_count
        figure = plt.figure(figsize=(28, 6.5 * row_count))
        grid = figure.add_gridspec(
            row_count,
            column_count + 1,
            width_ratios=[1, 1, 1, 1, 0.08],
            wspace=0.18,
            hspace=0.25,
        )
        axes = np.empty((row_count, column_count), dtype=object)
        for row in range(row_count):
            for column in range(column_count):
                axes[row, column] = figure.add_subplot(grid[row, column])
        colorbar_axis = figure.add_subplot(grid[:, column_count])
        image = None
        for index, (rp, shift_matrix) in enumerate(single_node_matrices):
            axis = axes[index // column_count, index % column_count]
            image = _draw_demand_shift_heatmap(
                axis,
                shift_matrix,
                timestep_labels,
                eps,
                vmin=0,
                vmax=color_max,
                tick_fontsize=7,
            )
            axis.set_title(f"Representative period: {rp}")
            axis.set_xlabel("Source timestep k")
            axis.set_ylabel("Destination timestep k")

        for index in range(len(single_node_matrices), row_count * column_count):
            axes[index // column_count, index % column_count].set_visible(False)

        figure.suptitle("Demand shifting by representative period")
        figure.colorbar(
            image, cax=colorbar_axis, label="Shifted demand [GW]"
        )
        figure.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.05)
        plot_path = output_path / "demand_shifts_all_representative_periods.png"
        figure.savefig(plot_path, dpi=200)
        plt.close(figure)
        plot_paths.append(str(plot_path))

    return plot_paths


# -----------------------------------------------------------------------------
# add_demand_shift_diagrams_to_excel
#
# Embeds individual and combined shift diagrams into an Excel workbook.
#
# model: Solved Pyomo model containing DSM shift variables.
# workbook_path: Existing openpyxl workbook updated in place.
# returns: Names of the worksheets created; an empty list if no shifts exist.
# -----------------------------------------------------------------------------
def add_demand_shift_diagrams_to_excel(
    model: pyo.ConcreteModel, workbook_path: str
) -> list[str]:
    # Stop cleanly if DSM variables are not present in the solved model.
    if not hasattr(model, "vDemandAnticipatedShift"):
        return []

    # Convert timestep labels and positions for consistent diagram axes.
    timesteps = list(model.k.ordered_data())
    timestep_positions = {k: position for position, k in enumerate(timesteps)}
    timestep_labels = []
    for timestep in timesteps:
        label = str(timestep)
        if label.startswith("k"):
            label = label[1:]
        try:
            label = str(int(label))
        except ValueError:
            pass
        timestep_labels.append(label)
    eps = 1e-6
    sheet_names = []
    workbook = load_workbook(workbook_path)
    representative_period_diagrams = []

    for rp in model.rp:
        # Build individual bus/shift diagrams and combined outflow/inflow totals.
        shift_diagrams = []
        combined_outflow = np.zeros(len(timesteps))
        combined_inflow = np.zeros(len(timesteps))
        combined_deferral_changes = np.zeros(len(timesteps))
        feasible_destinations_by_source = {
            source: set() for source in timesteps
        }
        for allowed_set in (model.A, model.D):
            for rp_pair, source, destination in allowed_set:
                if rp_pair == rp:
                    feasible_destinations_by_source[source].add(
                        timestep_positions[destination]
                    )
        for source in timesteps:
            feasible_destinations_by_source[source].add(
                timestep_positions[source]
            )
        combined_feasible_destinations = set()

        for component, shift_type in (
            (model.vDemandAnticipatedShift, "anticipated"),
            (model.vDemandDelayedShift, "delayed"),
        ):
            shift_set = model.A if shift_type == "anticipated" else model.D
            for rp_pair, source, destination in shift_set:
                if rp_pair != rp:
                    continue
                for bus in model.i:
                    # Ignore missing, nonfinite, and numerically negligible values.
                    value = pyo.value(
                        component[rp, source, destination, bus], exception=False
                    )
                    if value is None or not np.isfinite(value) or abs(value) <= eps:
                        continue

                    outflow = np.zeros(len(timesteps))
                    inflow = np.zeros(len(timesteps))
                    deferral_changes = np.zeros(len(timesteps))
                    source_position = timestep_positions[source]
                    destination_position = timestep_positions[destination]
                    outflow[source_position] = -value
                    inflow[destination_position] = value
                    deferral_changes[source_position] = value
                    deferral_changes[destination_position] = -value
                    shift_diagrams.append(
                        (
                            f"Bus {bus}: {shift_type} shift "
                            f"{source} -> {destination}",
                            outflow,
                            inflow,
                            np.cumsum(deferral_changes),
                            sorted(feasible_destinations_by_source[source]),
                        )
                    )
                    combined_outflow += outflow
                    combined_inflow += inflow
                    combined_deferral_changes += deferral_changes
                    combined_feasible_destinations.update(
                        feasible_destinations_by_source[source]
                    )

        if not shift_diagrams:
            continue

        # Append one combined diagram after all individual diagrams.
        shift_diagrams.append(
            (
                "All shifts combined",
                combined_outflow,
                combined_inflow,
                np.cumsum(combined_deferral_changes),
                sorted(combined_feasible_destinations),
            )
        )
        representative_period_diagrams.append((rp, shift_diagrams))

    amplitude_limit = max(
        (
            float(np.max(np.abs(values)))
            for _, diagrams in representative_period_diagrams
            for _, outflow, inflow, deferral, _ in diagrams
            for values in (outflow, inflow, deferral)
        ),
        default=1.0,
    )
    amplitude_limit = (amplitude_limit or 1.0) * 1.1

    # Create a separate worksheet for each representative period.
    for rp, shift_diagrams in representative_period_diagrams:
        figure_height = max(3.2, 2.8 * len(shift_diagrams))
        figure, axes = plt.subplots(
            len(shift_diagrams),
            1,
            figsize=(10, figure_height),
            squeeze=False,
        )
        for axis, (title, outflow, inflow, deferral, feasible_positions) in zip(
            axes[:, 0], shift_diagrams
        ):
            is_combined = title == "All shifts combined"
            if is_combined or not feasible_positions:
                plot_start = 0
                plot_end = len(timesteps)
            else:
                plot_start = max(0, min(feasible_positions) - 1)
                plot_end = min(len(timesteps), max(feasible_positions) + 2)

            positions = np.arange(plot_start, plot_end)
            plot_positions = np.arange(len(positions))
            plot_outflow = outflow[plot_start:plot_end]
            plot_inflow = inflow[plot_start:plot_end]
            plot_deferral = deferral[plot_start:plot_end]
            plot_feasible_positions = [
                position - plot_start
                for position in feasible_positions
                if plot_start <= position < plot_end
            ]
            feasible_ranges = []
            for position in plot_feasible_positions:
                if feasible_ranges and position == feasible_ranges[-1][1] + 1:
                    feasible_ranges[-1][1] = position
                else:
                    feasible_ranges.append([position, position])
            for range_index, (start, end) in enumerate(feasible_ranges):
                axis.axvspan(
                    start - 0.5,
                    end + 0.5,
                    color="#bdbdbd",
                    alpha=0.28,
                    zorder=0,
                    label="τ" if range_index == 0 else "_nolegend_",
                )
            axis.bar(
                plot_positions - 0.18,
                plot_outflow,
                width=0.36,
                color="#58b9b8",
                edgecolor="#187f7e",
                label=r"$d_t^-$",
            )
            axis.bar(
                plot_positions + 0.18,
                plot_inflow,
                width=0.36,
                color="#ff9b50",
                edgecolor="#d66b19",
                label=r"$d_t^+$",
            )
            axis.plot(
                plot_positions,
                plot_deferral,
                color="#304ffe",
                marker="o",
                markersize=3,
                linewidth=1.2,
                label=r"$e_t$",
            )
            axis.axhline(0, color="#555555", linewidth=0.7)
            axis.set_xticks(
                plot_positions, timestep_labels[plot_start:plot_end]
            )
            axis.set_xlim(-0.5, len(plot_positions) - 0.5)
            axis.set_ylim(-amplitude_limit, amplitude_limit)
            axis.set_ylabel("Amplitude [GW]")
            axis.set_title(title, fontsize=9)
            axis.grid(axis="y", color="#dddddd", linewidth=0.5)
            axis.set_xlabel("Time step k")
            axis.legend(loc="upper right", ncol=4, fontsize=8)
        figure.tight_layout()
        for axis, (_, _, _, _, feasible_positions) in zip(
            axes[:, 0], shift_diagrams
        ):
            is_combined = axis.get_title() == "All shifts combined"
            if is_combined or not feasible_positions:
                continue
            plot_start = max(0, min(feasible_positions) - 1)
            plot_end = min(len(timesteps), max(feasible_positions) + 2)
            position = axis.get_position()
            axis.set_position(
                [
                    position.x0,
                    position.y0,
                    position.width * (plot_end - plot_start) / len(timesteps),
                    position.height,
                ]
            )

        image_buffer = BytesIO()
        figure.savefig(image_buffer, format="png", dpi=100, bbox_inches="tight")
        plt.close(figure)
        image_buffer.seek(0)

        sheet_name = f"DSM_{rp}"[:31]
        for invalid_character in "[]:*?/\\":
            sheet_name = sheet_name.replace(invalid_character, "_")
        if sheet_name in workbook.sheetnames:
            suffix = 2
            while (
                f"{sheet_name[: 31 - len(str(suffix)) - 1]}_{suffix}"
                in workbook.sheetnames
            ):
                suffix += 1
            sheet_name = f"{sheet_name[: 31 - len(str(suffix)) - 1]}_{suffix}"

        worksheet = workbook.create_sheet(sheet_name)
        worksheet.sheet_view.showGridLines = False
        worksheet.add_image(ExcelImage(image_buffer), "A1")
        sheet_names.append(sheet_name)

    if sheet_names:
        workbook.save(workbook_path)
    workbook.close()
    return sheet_names
