"""Pure planning helpers for the Image operation."""

from collections.abc import Mapping, Sequence
from math import ceil
from typing import Optional, Union

# DP3 applycal sub-step for each strategy solve type. The combined solution
# product holds one phase000 soltab (the fast and medium phases summed) and
# optionally one amplitude000 soltab, so every phase solve maps to the single
# fastphase step: a second phase step would apply the same phase000 twice.
SOLVE_TYPE_TO_APPLYCAL_STEP = {
    "fast_phase": "fastphase",
    "medium_phase": "fastphase",
    "slow_gains": "slowgain",
    "full_jones": "fulljones",
}


def is_only_pol_I(image_pol: Union[list[str], str, None]) -> bool:
    """Return whether only Stokes I is being imaged."""
    if image_pol is None:
        return False
    if isinstance(image_pol, str):
        return image_pol.lower() == "i"
    if isinstance(image_pol, list):
        return len(image_pol) == 1 and image_pol[0].lower() == "i"
    return False


def build_image_wsclean_control_inputs(
    image_pol: Union[list[str], str, None],
    pol_combine_method: str,
    sector_niters: list[int],
    *,
    disable_clean: bool,
) -> tuple[object, bool, list[int]]:
    """Build WSClean polarization and clean-iteration controls."""
    link_polarizations = False
    join_polarizations = False
    if not is_only_pol_I(image_pol):
        if pol_combine_method == "link":
            # WSClean accepts a reference polarization string for linked cleaning.
            link_polarizations = "I"
        else:
            join_polarizations = True

    wsclean_niter = [0] * len(sector_niters) if disable_clean else list(sector_niters)
    return link_polarizations, join_polarizations, wsclean_niter


def build_image_facet_solution_controls(
    image_pol: Union[list[str], str, None],
    *,
    apply_amplitudes: bool,
    apply_diagonal_solutions: bool,
) -> dict[str, object]:
    """Build WSClean facet solution controls for scalar or diagonal visibilities."""
    controls = {
        "soltabs": "amplitude000,phase000" if apply_amplitudes else "phase000",
        "diagonal_visibilities": False,
        "scalar_visibilities": False,
    }
    if not is_only_pol_I(image_pol):
        return controls

    if apply_amplitudes and apply_diagonal_solutions:
        controls["diagonal_visibilities"] = True
    else:
        controls["scalar_visibilities"] = True
    return controls


def build_image_screen_interval(
    *,
    slow_timestep_sec: float,
    timepersample: float,
    numsamples: int,
) -> list[int]:
    """
    Build the data interval to image when screen solutions are applied.

    IDGCal currently ignores partial final solution intervals during
    calibration, which means those solutions are unavailable during imaging.
    The final partial interval is therefore excluded while keeping at least one
    sample available for the imaging step.
    """
    numsamples_to_remove = ceil(slow_timestep_sec / timepersample)
    return [0, max(1, numsamples - numsamples_to_remove)]


def get_max_divisor_less_than_or_equal(number: int, limit: int) -> int:
    """Return the largest divisor of ``number`` that is no larger than ``limit``."""
    number = max(1, int(number))
    limit = max(1, int(limit))
    for divisor in range(min(number, limit), 0, -1):
        if number % divisor == 0:
            return divisor
    return 1


def adjust_parallel_gridding_tasks(
    num_threads: int,
    parallel_gridding_tasks: int,
    max_work_units: int,
) -> int:
    """
    Match WSClean parallel-gridding tasks to available work units and threads.

    WSClean parallel gridding splits either facets or output channels into task
    groups. The task count should not exceed the available work units or the
    actual WSClean ``-j`` value, and it should preferably divide that value so
    threads are assigned evenly.
    The caller also caps work units by the configured maximum core count.
    """
    capped_tasks = min(
        max(1, int(parallel_gridding_tasks)), max(1, int(max_work_units)), max(1, int(num_threads))
    )
    even_tasks = get_max_divisor_less_than_or_equal(num_threads, capped_tasks)
    # WSClean rounds the threads per task up, so an uneven split uses less than
    # one extra thread per task. That costs less than giving up more than a
    # quarter of the tasks, as happens when the thread count has few divisors.
    return even_tasks if 4 * even_tasks >= 3 * capped_tasks else capped_tasks


def build_image_gridding_controls(
    *,
    facet_count: int,
    shared_facet_rw: bool,
    channels_out: int,
    nnodes: int,
    num_threads: int,
    max_cores: int,
    parallel_gridding_tasks: int,
) -> tuple[bool, int]:
    """Select shared facet I/O and local gridding concurrency for one sector.

    Pass zero facets when facet imaging is disabled. Sharing is used unless it
    would more than halve the gridding concurrency, at any facet count. Both
    candidates respect the same CPU and requested-task limits. This is an
    experimental resource heuristic, not a prediction of the fastest runtime.
    """
    facet_count = int(facet_count)
    max_cores = int(max_cores)
    # A request of zero means one task per eight WSClean threads
    parallel_gridding_tasks = int(parallel_gridding_tasks) or int(num_threads) // 8
    channels_per_node = max(1, int(channels_out) // max(1, int(nnodes)))
    # Without sharing, WSClean grids every facet of every output channel on a
    # node as a separate task. With sharing, it grids the facets of one channel
    # at a time.
    unshared_tasks = adjust_parallel_gridding_tasks(
        num_threads,
        parallel_gridding_tasks,
        min(channels_per_node * max(1, facet_count), max_cores),
    )
    facet_tasks = adjust_parallel_gridding_tasks(
        num_threads, parallel_gridding_tasks, min(facet_count, max_cores)
    )
    # Sharing reads the data of a channel once instead of once per facet. That
    # is taken to be worth at most a factor of two in gridding concurrency.
    use_shared_io = bool(shared_facet_rw and facet_count > 1 and 2 * facet_tasks >= unshared_tasks)
    return use_shared_io, facet_tasks if use_shared_io else unshared_tasks


def build_image_mpi_resource_controls(
    *,
    channels_out: Sequence[int],
    max_nodes: int,
    cpus_per_task: int,
    batch_system: str,
) -> dict[str, list[int]]:
    """
    Build per-sector MPI resource controls for image subworkflows.

    Static Slurm launches can assign all selected nodes to imaging. Other batch
    modes reserve one node for the outer launcher before assigning nodes to each
    MPI WSClean job. WSClean distributes the output channels over the nodes, so
    a sector does not use more nodes than it has output channels.
    """
    nsectors = len(channels_out)
    nsubpipes = min(nsectors, max_nodes)
    if batch_system == "slurm_static":
        nnodes_per_subpipeline = max(1, int(max_nodes / nsubpipes))
    else:
        nnodes_per_subpipeline = max(1, int(max_nodes / nsubpipes) - 1)
    return {
        "mpi_nnodes": [min(nnodes_per_subpipeline, max(1, int(n))) for n in channels_out],
        "mpi_cpus_per_task": [cpus_per_task] * nsectors,
    }


def build_image_prepare_data_steps(
    *,
    preapply_solutions: bool,
    average_visibilities: bool,
    image_bda_timebase: float,
    image_bda_frequencybase: float,
    all_channels_regular: bool,
    apply_screens: bool,
) -> list[str]:
    """
    Build the ordered DP3 steps for preparing imaging visibilities.

    The Image adapter determines whether pre-application has any concrete
    applycal steps and whether observations have regular channels. This helper
    only owns the step-order rules.
    """
    steps = ["applybeam", "shift"]
    if preapply_solutions:
        steps.append("applycal")
    if average_visibilities:
        steps.append("avg")
    bda_requested = image_bda_timebase > 0 or image_bda_frequencybase > 0
    if bda_requested and all_channels_regular and not apply_screens:
        steps.append("bdaavg")
    return steps


def build_image_applycal_steps(
    calibration_strategy: Optional[Mapping[str, list[str]]],
    *,
    dd_h5parm: Optional[str],
    di_h5parm: Optional[str],
    has_fulljones_h5parm: bool,
    use_facets: bool,
    apply_amplitudes: bool,
    apply_normalizations: bool,
    apply_none: bool,
    di_apply_amplitudes: Optional[bool] = None,
    dd_apply_amplitudes: Optional[bool] = None,
    apply_supplied_fulljones: bool = False,
) -> tuple[list[str], Optional[str]]:
    """
    Build prepare-imaging applycal steps and select the h5parm to apply.

    The Image adapter resolves current-cycle h5parm filenames and converts
    selected files to FileRecord payload values. This helper only decides the
    ordered DP3 step names and which non-full-Jones h5parm the selected steps
    share.

    A full-Jones h5parm from a ``full_jones`` solve is applied where that solve
    stands in the strategy. A supplied one (``apply_supplied_fulljones``) is
    not a solve of the strategy, so it is applied where calibration pre-applies
    it: after any DI steps and before any DD steps.
    """
    if apply_none:
        return [], None

    if di_apply_amplitudes is None:
        di_apply_amplitudes = apply_amplitudes
    if dd_apply_amplitudes is None:
        dd_apply_amplitudes = apply_amplitudes

    strategy = calibration_strategy or {}
    di_phase_solves = {
        solve for solve in strategy.get("di", []) if solve in {"fast_phase", "medium_phase"}
    }
    prefer_dd_h5parm = dd_h5parm is not None and any(
        solve != "full_jones" for solve in strategy.get("dd", [])
    )

    steps = []
    first_dd_step = None
    selected_applycal_h5parm = None
    for mode, solves in strategy.items():
        for solve in solves:
            if solve not in SOLVE_TYPE_TO_APPLYCAL_STEP:
                continue
            if solve == "full_jones":
                if has_fulljones_h5parm:
                    steps.append(SOLVE_TYPE_TO_APPLYCAL_STEP[solve])
                continue

            candidate_h5parm = dd_h5parm if mode == "dd" else di_h5parm
            if mode == "dd" and use_facets:
                if candidate_h5parm is not None and selected_applycal_h5parm is None:
                    selected_applycal_h5parm = candidate_h5parm
                continue
            mode_apply_amplitudes = dd_apply_amplitudes if mode == "dd" else di_apply_amplitudes
            if solve == "slow_gains" and not mode_apply_amplitudes:
                continue
            if mode == "di" and solve == "slow_gains" and di_phase_solves:
                continue
            if prefer_dd_h5parm and mode != "dd":
                continue
            if candidate_h5parm is None:
                continue

            if selected_applycal_h5parm is None:
                selected_applycal_h5parm = candidate_h5parm
            if candidate_h5parm == selected_applycal_h5parm:
                step = SOLVE_TYPE_TO_APPLYCAL_STEP[solve]
                if step not in steps:
                    if mode == "dd" and first_dd_step is None:
                        first_dd_step = len(steps)
                    steps.append(step)

    fulljones_step = SOLVE_TYPE_TO_APPLYCAL_STEP["full_jones"]
    if apply_supplied_fulljones and fulljones_step not in steps:
        # Calibration applies a supplied full-Jones file after the DI solutions
        # and solves the DD solutions on the result, so it must come between
        # them: full-Jones and diagonal gains do not commute
        steps.insert(len(steps) if first_dd_step is None else first_dd_step, fulljones_step)

    if apply_normalizations:
        steps.append("normalization")

    return steps, selected_applycal_h5parm
