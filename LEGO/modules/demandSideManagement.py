from io import BytesIO
from pathlib import Path

import pyomo.environ as pyo
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from openpyxl import load_workbook
from openpyxl.drawing.image import Image as ExcelImage

from InOutModule.CaseStudy import CaseStudy
from LEGO import LEGOUtilities

# -----------------------------------------------------------------------------
# Demand-side management components for LEGO Pyomo models.
# Adds flexible-demand parameters, shift variables, deferral state, and
# heatmap and Excel reporting helpers.
# ------------------------------------------------------------------------------

# Fixed maximum number of timesteps for demand anticipation or delay. (for now)
_DSM_SHIFT_TAU = 2


# -----------------------------------------------------------------------------
# add_element_definitions_and_bounds
#
# Adds DSM parameters, variables, sets, and the modified-demand expression.
#
# model: LEGO Pyomo concrete model containing rp, k, i, pDemandP, and scaling parameters.
# cs: Case study providing non-deferrable demand and cost scaling.
# returns: First-stage and second-stage variable lists.
# -----------------------------------------------------------------------------
@LEGOUtilities.safetyCheck_AddElementDefinitionsAndBounds
def add_element_definitions_and_bounds(model: pyo.ConcreteModel, cs: CaseStudy):
    first_stage_variables = []
    second_stage_variables = []

    # -------------------------------------------------------------------------
    # 1) Parameters
    # -------------------------------------------------------------------------

    # Definition of non-deferrable demand (D^0))
    model.pDemandND = pyo.Param(
        model.rp,
        model.k,
        model.i,
        initialize=cs.dPower_DemandNonDeferrable["value"],
        doc='Non-deferrable part of the original demand at bus i in representative period rp and timestep k',
    )

    # Definition of deferrable/flexible demand (D^flex = D^total - D^0)
    model.pFlexibleDemand = pyo.Param(
        model.rp,
        model.k,
        model.i,
        initialize=lambda m, rp, k, i: max(
            0.0, m.pDemandP[rp, k, i] - m.pDemandND[rp, k, i]
        ),
        doc="Flexible part of the original demand profile",
    )

    # Definition of shift costs for anticipated and delayed demand (C^shift)
    lower_shift_cost = 10000
    shift_cost_scale = cs.dGlobal_Parameters["pCostScalingFactor"]
    shift_cost = lower_shift_cost * shift_cost_scale

    # Definition of anticipated demand costs per timestep (C^shift for anticipated demand)
    model.pCostAnticipated = pyo.Param(
        model.rp,
        model.k,
        model.i,
        initialize={
            (rp, k, i): shift_cost
            for rp in model.rp
            for k in model.k
            for i in model.i
        },
        mutable=True,
        doc="Uniform per-timestep cost of anticipated demand shifting [€/MWh scaled by model cost factor]",
    )

    # Definition of delayed demand costs per timestep (C^shift for delayed demand)
    model.pCostDelayed = pyo.Param(
        model.rp,
        model.k,
        model.i,
        initialize={
            (rp, k, i): shift_cost
            for rp in model.rp
            for k in model.k
            for i in model.i
        },
        mutable=True,
        doc="Uniform per-timestep cost of delayed demand shifting [€/MWh scaled by model cost factor]",
    )

    # print("Loaded non-deferrable demand parameter:")
    # print(list(model.pDemandND.items())[:9])'

    # Definition of maximum anticipated demand per timestep (D^flex for anticipated demand)
    model.pMaxAnticipatedDemand = pyo.Param(
        model.rp,
        model.k,
        model.i,
        initialize={
            (rp, k, i): model.pFlexibleDemand[rp, k, i]
            for rp in model.rp
            for k in model.k
            for i in model.i
        },
        mutable=True,
        doc="Maximum anticipated demand per (rp, k, i)",
    )

    # Definition of maximum delayed demand per timestep (D^flex for delayed demand)
    model.pMaxDelayedDemand = pyo.Param(
        model.rp,
        model.k,
        model.i,
        initialize={
            (rp, k, i): model.pFlexibleDemand[rp, k, i]
            for rp in model.rp
            for k in model.k
            for i in model.i
        },
        mutable=True,
        doc="Maximum delayed demand per (rp, k, i)",
    )

    # -------------------------------------------------------------------------
    # 2) Allowed shift combinations
    # -------------------------------------------------------------------------
    
    # -------------------------------------------------------------------------
    # initialize_A
    #
    # Creates source/destination pairs for shifts to earlier timesteps.
    #
    # model: The current Pyomo model.
    # returns: Cyclic tuples for the A set.
    # -------------------------------------------------------------------------
    def initialize_A(model):
        pairs = []
        k_list = list(model.k.ordered_data())
        n_k = len(k_list)
        for rp in model.rp:
            for source_position, source in enumerate(k_list):
                for offset in range(1, _DSM_SHIFT_TAU):
                    destination_position = (source_position - offset) % n_k
                    pairs.append((rp, source, k_list[destination_position]))
        return pairs

    # -------------------------------------------------------------------------
    # initialize_D
    #
    # Creates source/destination pairs for shifts to later timesteps.
    #
    # model: The current Pyomo model.
    # returns: Cyclic tuples for the D set.
    # -------------------------------------------------------------------------
    def initialize_D(model):
        pairs = []
        k_list = list(model.k.ordered_data())
        n_k = len(k_list)
        for rp in model.rp:
            for source_position, source in enumerate(k_list):
                for offset in range(1, _DSM_SHIFT_TAU + 1):
                    destination_position = (source_position + offset) % n_k
                    pairs.append((rp, source, k_list[destination_position]))
        return pairs

    model.A = pyo.Set(
        doc="Demand shifts to an earlier timestep, limited by Tau",
        dimen=3,
        initialize=initialize_A,
    )
    model.D = pyo.Set(
        doc="Demand shifts to a later timestep, limited by Tau",
        dimen=3,
        initialize=initialize_D,
    )

    # -------------------------------------------------------------------------
    # 3) Variables
    # -------------------------------------------------------------------------

    # Definition of anticipated demand variable (d^+)
    model.vDemandAnticipated = pyo.Var(
        model.rp,
        model.k,
        model.i,
        within=pyo.NonNegativeReals,
        bounds=lambda m, rp, k, i: (0, m.pMaxAnticipatedDemand[rp, k, i]),
        initialize=0.0,
    )

    # Definition of delayed demand variable (d^-)
    model.vDemandDelayed = pyo.Var(
        model.rp,
        model.k,
        model.i,
        within=pyo.NonNegativeReals,
        bounds=lambda m, rp, k, i: (0, m.pMaxDelayedDemand[rp, k, i]),
        initialize=0.0,
    )

    # Definition of anticipated demand shift variable (d^+_shift)
    model.vDemandAnticipatedShift = pyo.Var(
        model.A,
        model.i,
        within=pyo.NonNegativeReals,
        initialize=0.0,
        doc="Flexible demand shifted from source to an earlier timestep",
    )

    # Definition of delayed demand shift variable (d^-_shift)
    model.vDemandDelayedShift = pyo.Var(
        model.D,
        model.i,
        within=pyo.NonNegativeReals,
        initialize=0.0,
        doc="Flexible demand shifted from source to a later timestep",
    )

    # Each A/D variable represents one physical source-to-destination shift.

    # Definition of accumulated demand deferral variable (e_t)
    model.vDemandDeferral = pyo.Var(
        model.rp,
        model.k,
        model.i,
        within=pyo.Reals,
        initialize=0.0,
        doc="Accumulated demand deferral state e_t [MWh]",
    )

    # Definition of binary switch for anticipated demand (b^+)
    model.bAnticipate = pyo.Var(
        model.rp,
        model.k,
        model.i,
        within=pyo.Binary,
        initialize=0,
        doc="Binary switch: 1 if demand is anticipated, 0 otherwise",
        )

    # Definition of binary switch for delayed demand (b^-)
    model.bDelay = pyo.Var(
        model.rp,
        model.k,
        model.i,
        within=pyo.Binary,
        initialize=0,
        doc="Binary switch: 1 if demand is delayed, 0 otherwise"
    )

    # -------------------------------------------------------------------------
    # 4) Derived demand expression
    # -------------------------------------------------------------------------

    # Definition of total demand expression (D^total = D^0 + D^flex + d^+ - d^-)
    model.vDemand = pyo.Expression(
        model.rp,
        model.k,
        model.i,
        rule=lambda m, rp, k, i: (
            m.pDemandND[rp, k, i]
            + m.pFlexibleDemand[rp, k, i]
            + m.vDemandAnticipated[rp, k, i]
            - m.vDemandDelayed[rp, k, i]
        ),
    )

    # -------------------------------------------------------------------------
    # 5) Debug prints
    # -------------------------------------------------------------------------

    # Output for rp and k sets
    # print("rp:")
    # for rp in model.rp:
    #     print("  ", rp)
    
    # print("k:")
    # for k in sorted(model.k):
    #     print("  ", k)

    # Output number of values for the sets
    print(f"Counters for sets:")
    print(f"   rp: {len(model.rp)}")
    print(f"   k: {len(model.k)}")
    print(f"   A: {len(model.A)}")
    print(f"   D: {len(model.D)}")

    # print("Anticipating pairs A (source, destination):")
    # for rp in model.rp:
    #     pairs = [
    #         (source, destination)
    #         for rp_pair, source, destination in model.A
    #         if rp_pair == rp
    #     ]
    #     print(f"   rp = {rp}: {pairs}")

    # print("Delaying pairs D (source, destination):")
    # for rp in model.rp:
    #     pairs = [
    #         (source, destination)
    #         for rp_pair, source, destination in model.D
    #         if rp_pair == rp
    #     ]
    #     print(f"   rp = {rp}: {pairs}")

    # print("Demand decomposition:")
    # for rp in model.rp:
    #     for k in sorted(model.k, key=lambda x: model.k.ord(x)):
    #         for i in model.i:
    #             print(
    #                 "rp =", rp,
    #                 "k =", k,
    #                 "i =", i,
    #                 f"pDemandND = {pyo.value(model.pDemandND[rp, k, i]):.3f}, "
    #                 f"D_A = {pyo.value(model.vDemandAnticipated[rp, k, i]):.3f}, "
    #                 f"D_D = {pyo.value(model.vDemandDelayed[rp, k, i]):.3f}, "
    #                 f"C_A = {pyo.value(model.pCostAnticipated[rp, k, i]):.5f}, "
    #                 f"C_D = {pyo.value(model.pCostDelayed[rp, k, i]):.5f}, "
    #                 f"vDemand = {pyo.value(model.vDemand[rp, k, i]):.3f}, "
    #                 f"deferral = {pyo.value(model.vDemandDeferral[rp, k, i]):.2f}, "
    #                 f"bA =", pyo.value(model.bAnticipate[rp, k, i]),
    #                 f"bD =", pyo.value(model.bDelay[rp, k, i]),
    #             )

    # -------------------------------------------------------------------------
    # 6) Return variable components for the safety checker
    # -------------------------------------------------------------------------

    first_stage_variables = [
        model.vDemandAnticipated,
        model.vDemandDelayed,
        model.vDemandAnticipatedShift,
        model.vDemandDelayedShift,
        model.vDemandDeferral,
        model.bAnticipate,
        model.bDelay,
    ]
    return first_stage_variables, second_stage_variables

# -----------------------------------------------------------------------------
# 7) Constraints
# -----------------------------------------------------------------------------

# -----------------------------------------------------------------------------
# add_constraints
#
# Adds demand-shift conservation, deferral, and binary-gate constraints.
#
# model: LEGO Pyomo model containing the DSM components.
# cs: Case study argument required by LEGO's module interface.
# returns: 0.0 as the module-level first-stage objective contribution.
# -----------------------------------------------------------------------------
@LEGOUtilities.safetyCheck_addConstraints([add_element_definitions_and_bounds])
def add_constraints(model: pyo.ConcreteModel, cs: CaseStudy):
    timestep_order = list(model.k.ordered_data())
    timestep_positions = {k: position for position, k in enumerate(timestep_order)}

    # -------------------------------------------------------------------------
    # cyclic_timestep
    #
    # Returns a timestep after cyclically applying an offset.
    #
    # k: Source timestep.
    # offset: Relative timestep offset.
    # returns: The cyclically resolved timestep.
    # -------------------------------------------------------------------------
    def cyclic_timestep(k, offset):
        return timestep_order[
            (timestep_positions[k] + offset) % len(timestep_order)
        ]

    # -------------------------------------------------------------------------
    # eDemandShiftIn
    #
    # Balances anticipated/delayed demand entering a timestep.
    #
    # m/rp/k/i: The model and active index values.
    # returns: The entering-shift equality constraint.
    # -------------------------------------------------------------------------
    @model.Constraint(model.rp, model.k, model.i, doc="Shifted demand entering a timestep")
    def eDemandShiftIn(m, rp, k, i):
        # Anticipated and delayed shifts entering k must equal net anticipated demand at k.
        return m.vDemandAnticipated[rp, k, i] == sum(
            m.vDemandAnticipatedShift[rp, source, destination, i]
            for rp_pair, source, destination in m.A
            if rp_pair == rp and destination == k
        ) + sum(
            m.vDemandDelayedShift[rp, source, destination, i]
            for rp_pair, source, destination in m.D
            if rp_pair == rp and destination == k
        )

    # -------------------------------------------------------------------------
    # eDemandShiftOut
    #
    # Balances anticipated/delayed demand leaving a timestep.
    #
    # m/rp/k/i: The model and active index values.
    # returns: The leaving-shift equality constraint.
    # -------------------------------------------------------------------------
    @model.Constraint(model.rp, model.k, model.i, doc="Shifted demand leaving a timestep")
    def eDemandShiftOut(m, rp, k, i):
        # Anticipated and delayed shifts leaving k must equal net delayed demand at k.
        return m.vDemandDelayed[rp, k, i] == sum(
            m.vDemandDelayedShift[rp, source, destination, i]
            for rp_pair, source, destination in m.D
            if rp_pair == rp and source == k
        ) + sum(
            m.vDemandAnticipatedShift[rp, source, destination, i]
            for rp_pair, source, destination in m.A
            if rp_pair == rp and source == k
        )

    # -------------------------------------------------------------------------
    # eDemandEnergyBalance
    #
    # Conserves flexible demand within each representative period and bus.
    #
    # m/rp/i: The model and active index values.
    # returns: The total anticipation equals total delay constraint.
    # -------------------------------------------------------------------------
    @model.Constraint(model.rp, model.i, doc="Flexible demand is conserved")
    def eDemandEnergyBalance(m, rp, i):
        # Total anticipation and total delay must be equal within every representative period.
        return sum(m.vDemandAnticipated[rp, k, i] for k in m.k) == sum(
            m.vDemandDelayed[rp, k, i] for k in m.k
        )

    # -------------------------------------------------------------------------
    # eDemandDeferral
    #
    # Updates accumulated deferral from net delayed demand.
    #
    # m/rp/k/i: The model and active index values.
    # returns: The deferral-state balance constraint.
    # -------------------------------------------------------------------------
    @model.Constraint(model.rp, model.k, model.i, doc="Accumulated demand deferral balance")
    def eDemandDeferral(m, rp, k, i):
        # Accumulated deferral increases with delay and decreases with anticipation.
        if m.k.ord(k) == 1:
            return m.vDemandDeferral[rp, k, i] == m.vDemandDelayed[rp, k, i] - m.vDemandAnticipated[rp, k, i]
        prev_k = m.k.prev(k)
        return (
            m.vDemandDeferral[rp, k, i]
            == m.vDemandDeferral[rp, prev_k, i]
            + m.vDemandDelayed[rp, k, i]
            - m.vDemandAnticipated[rp, k, i]
        )

    # -------------------------------------------------------------------------
    # eDemandDeferralUpperFutureAnticipated
    #
    # Bounds positive deferral using future anticipated demand.
    #
    # m/rp/k/i: The model and active index values.
    # returns: Equation (57).
    # -------------------------------------------------------------------------
    @model.Constraint(
        model.rp, model.k, model.i,
        doc="Equation (57): deferral bounded by future anticipated demand",
    )
    def eDemandDeferralUpperFutureAnticipated(m, rp, k, i):
        # Positive deferral cannot exceed anticipation available in the next Tau timesteps.
        return m.vDemandDeferral[rp, k, i] <= sum(
            m.vDemandAnticipated[rp, cyclic_timestep(k, offset), i]
            for offset in range(1, _DSM_SHIFT_TAU + 1)
        )

    # -------------------------------------------------------------------------
    # eDemandDeferralUpperPastDelayed
    #
    # Bounds positive deferral using current and past delayed demand.
    #
    # m/rp/k/i: The model and active index values.
    # returns: Equation (58).
    # -------------------------------------------------------------------------
    @model.Constraint(
        model.rp, model.k, model.i,
        doc="Equation (58): deferral bounded by current and past delayed demand",
    )
    def eDemandDeferralUpperPastDelayed(m, rp, k, i):
        # Positive deferral is bounded by current and recently passed delay.
        return m.vDemandDeferral[rp, k, i] <= sum(
            m.vDemandDelayed[rp, cyclic_timestep(k, -offset), i]
            for offset in range(_DSM_SHIFT_TAU)
        )

    # -------------------------------------------------------------------------
    # eDemandDeferralLowerFutureDelayed
    #
    # Bounds negative deferral using future delayed demand.
    #
    # m/rp/k/i: The model and active index values.
    # returns: Equation (59).
    # -------------------------------------------------------------------------
    @model.Constraint(
        model.rp, model.k, model.i,
        doc="Equation (59): deferral bounded by future delayed demand",
    )
    def eDemandDeferralLowerFutureDelayed(m, rp, k, i):
        # Negative deferral is bounded by delay available in the next Tau timesteps.
        return m.vDemandDeferral[rp, k, i] >= -sum(
            m.vDemandDelayed[rp, cyclic_timestep(k, offset), i]
            for offset in range(1, _DSM_SHIFT_TAU + 1)
        )

    # -------------------------------------------------------------------------
    # eDemandDeferralLowerPastAnticipated
    #
    # Bounds negative deferral using current and past anticipated demand.
    #
    # m/rp/k/i: The model and active index values.
    # returns: Equation (60).
    # -------------------------------------------------------------------------
    @model.Constraint(
        model.rp, model.k, model.i,
        doc="Equation (60): deferral bounded by current and past anticipated demand",
    )
    def eDemandDeferralLowerPastAnticipated(m, rp, k, i):
        # Negative deferral is bounded by current and recently passed anticipation.
        return m.vDemandDeferral[rp, k, i] >= -sum(
            m.vDemandAnticipated[rp, cyclic_timestep(k, -offset), i]
            for offset in range(_DSM_SHIFT_TAU)
        )

    # -------------------------------------------------------------------------
    # eAnticipateLimit
    #
    # Activates the anticipated-demand upper bound with a binary switch.
    #
    # m/rp/k/i: The model and active index values.
    # returns: The binary anticipation-limit constraint.
    # -------------------------------------------------------------------------
    @model.Constraint(model.rp, model.k, model.i)
    def eAnticipateLimit(m, rp, k, i):
        # The binary switch activates the maximum amount of anticipated demand.
        return m.vDemandAnticipated[rp, k, i] <= m.bAnticipate[rp, k, i] * m.pMaxAnticipatedDemand[rp, k, i]

    # -------------------------------------------------------------------------
    # eDelayLimit
    #
    # Activates the delayed-demand upper bound with a binary switch.
    #
    # m/rp/k/i: The model and active index values.
    # returns: The binary delay-limit constraint.
    # -------------------------------------------------------------------------
    @model.Constraint(model.rp, model.k, model.i)
    def eDelayLimit(m, rp, k, i):
        # The binary switch activates the maximum amount of delayed demand.
        return m.vDemandDelayed[rp, k, i] <= m.bDelay[rp, k, i] * m.pMaxDelayedDemand[rp, k, i]

    # -------------------------------------------------------------------------
    # eNoBoth
    #
    # Prevents simultaneous anticipation and delay at one timestep.
    #
    # m/rp/k/i: The model and active index values.
    # returns: The mutual-exclusion constraint.
    # -------------------------------------------------------------------------
    @model.Constraint(model.rp, model.k, model.i)
    def eNoBoth(m, rp, k, i):
        # Anticipation and delay cannot be active simultaneously at one timestep.
        return m.bAnticipate[rp, k, i] + m.bDelay[rp, k, i] <= 1

    return 0.0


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
