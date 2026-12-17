"""Shared scientific metadata for supported calibration solve types."""

import itertools
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CalibrationSolveMetadata:
    """Scientific and configuration metadata for one strategy solve type."""

    solution_interval_family: str
    dp3_mode: str
    timestep_key: str
    frequency_step_key: str
    target_timestep_key: str


CALIBRATION_SOLVE_METADATA = {
    "fast_phase": CalibrationSolveMetadata(
        solution_interval_family="fast",
        dp3_mode="scalarphase",
        timestep_key="solint_fast_timestep",
        frequency_step_key="solint_fast_freqstep",
        target_timestep_key="fast_timestep_sec",
    ),
    "medium_phase": CalibrationSolveMetadata(
        solution_interval_family="medium",
        dp3_mode="scalarphase",
        timestep_key="solint_medium_timestep",
        frequency_step_key="solint_medium_freqstep",
        target_timestep_key="medium_timestep_sec",
    ),
    "slow_gains": CalibrationSolveMetadata(
        solution_interval_family="slow",
        dp3_mode="diagonal",
        timestep_key="solint_slow_timestep",
        frequency_step_key="solint_slow_freqstep",
        target_timestep_key="slow_timestep_sec",
    ),
    "full_jones": CalibrationSolveMetadata(
        solution_interval_family="fulljones",
        dp3_mode="fulljones",
        timestep_key="solint_fulljones_timestep",
        frequency_step_key="solint_fulljones_freqstep",
        target_timestep_key="fulljones_timestep_sec",
    ),
}


def wsclean_predict_beam_interval(value) -> float:
    """Return the interval in seconds at which WSClean updates the beam of the model.

    The interval is meant to be at least the integration time of the data; WSClean
    updates the beam at every time sample for any shorter interval.

    Raises
    ------
    ValueError
        If the interval is not positive, or is NaN or infinite
    """
    interval = float(value)
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError(
            f"The wsclean_predict_beam_interval parameter is {value}; it must be a finite "
            "number of seconds > 0"
        )
    return interval


def calibration_channel_reduction(
    channel_step: int,
    channel_sets: int,
    *,
    generate_screens: bool,
    use_image_based_predict: bool,
    use_wsclean_predict: bool,
) -> tuple[int, int]:
    """Return the channel step and the number of channel sets requested for the
    direction-dependent solves of a cycle.

    The solves of a thinned cycle use every Nth channel of the averaged data. The
    solves of a cycle that uses all channels can instead be split into S
    interleaved channel sets, which are solved separately and then merged. A
    thinned cycle is not split further, as each set would have too little signal.
    Screen solves (IDGCal) do not use the DP3 steps, and neither image-based
    prediction path has been tested on thinned data, so all channels are solved
    together with them. The direction-independent solves read model data predicted
    beforehand for all channels, which DP3 cannot thin, so they always use all
    channels together.
    """
    if generate_screens or use_image_based_predict or use_wsclean_predict:
        return 1, 1
    if channel_step > 1:
        return channel_step, 1
    return 1, channel_sets


def calibration_solve_tasks(solve_count: int, nodes: int, solves_per_task: int) -> int:
    """Return the number of tasks over which to spread the solves of a calibration.

    Each task runs up to solves_per_task solves at once on one node. The tasks are a
    multiple of the nodes, so that every node runs as many of them, one after the
    other, and the solves are spread evenly over them: 12 solves of up to 3 per task
    on 5 nodes are 5 tasks of 3, 3, 2, 2 and 2 solves, rather than 4 tasks of 3 that
    leave a node idle.
    """
    nodes = max(1, nodes)
    rounds = math.ceil(solve_count / (nodes * max(1, solves_per_task)))
    return max(1, min(solve_count, nodes * rounds))


def calibration_solve_task_sizes(solve_count: int, tasks: int) -> list[int]:
    """Return how many of the solve_count solves each of the tasks runs.

    The solves are spread evenly: where the tasks do not divide them, the first tasks
    take one solve more than the others.
    """
    size, larger = divmod(solve_count, tasks)
    return [size + (index < larger) for index in range(tasks)]


def channel_block_selections(
    cells: int, blocks: int, margin: int, cell: int = 1
) -> list[tuple[int, int, int, int]]:
    """Return the channel selections of the consecutive blocks that the DD solves of
    a time chunk are split into.

    The band is counted in cells: runs of cell averaged channels that are a whole
    solution interval of every solve, so that no block cuts an interval. The cells
    are spread evenly over the blocks, as the solves over tasks, with at most one
    block per cell. Each block keeps the solutions of its own cells, but also reads
    margin cells on each side (none past the edges of the band), so that its edge
    solutions are smoothed over the same channels as in an unsplit solve. A block
    that would read the whole band gains nothing by the split, so there is then
    one block.

    Returns
    -------
    selections : list of tuple
        For each block in order, (first channel read, channels read, first channel
        kept, channel after the last kept), in averaged channels counted from 0
    """
    blocks = max(1, min(blocks, cells))
    stops = list(itertools.accumulate(calibration_solve_task_sizes(cells, blocks)))
    starts = [0, *stops[:-1]]
    reads = [
        (max(0, start - margin), min(cells, stop + margin)) for start, stop in zip(starts, stops)
    ]
    if (0, cells) in reads:
        return [(0, cells * cell, 0, cells * cell)]
    return [
        (first * cell, (last - first) * cell, start * cell, stop * cell)
        for (first, last), start, stop in zip(reads, starts, stops)
    ]


def thinned_first_channel(channel_step: int) -> int:
    """Return the first of the channels kept when one of every channel_step is used.

    The middle channel of each group of channel_step channels (the lower of the
    middle two for an even step) is kept, so that the kept channels cover the whole
    band and the centres of the solution intervals stay closest to those of all
    channels.
    """
    return (channel_step - 1) // 2
