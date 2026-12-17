"""DP3 calibration memory checks and optional high-risk enforcement."""

import logging
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping, Optional, Union

from rapthor.lib.calibration import CALIBRATION_SOLVE_METADATA
from rapthor.lib.cluster import DP3MemoryEstimate, estimate_dp3_peak_memory, get_available_memory
from rapthor.lib.strategy import default_calibration_strategy

log = logging.getLogger("rapthor")

FAIL_ON_CALIBRATION_OOM_RISK = "fail_on_calibration_oom_risk"


class CalibrationMemoryRiskError(RuntimeError):
    """Raised when strict memory checking identifies a likely calibration OOM."""


@dataclass(frozen=True)
class CalibrationMemoryEstimate:
    """Inputs and memory terms for one DP3 calibration task."""

    mode: str
    solve_type: str
    observation_name: str
    directions: int
    baselines: int
    channels: int
    sampling_interval_seconds: float
    solution_interval_seconds: float
    memory: DP3MemoryEstimate

    @property
    def peak_memory_gb(self) -> float:
        """Estimated peak memory in decimal gigabytes."""
        return self.memory.peak_memory_gb


@dataclass(frozen=True)
class CalibrationMemoryAssessment:
    """Capacity comparison for the largest DP3 calibration task in one cycle."""

    estimate: CalibrationMemoryEstimate
    cycle_number: int
    stage: str
    max_directions: int
    memory_limit_gb: Optional[float]
    memory_source: str

    @property
    def margin_gb(self) -> Optional[float]:
        """Available headroom, or ``None`` when capacity is unknown."""
        if self.memory_limit_gb is None:
            return None
        return self.memory_limit_gb - self.estimate.peak_memory_gb

    @property
    def high_risk(self) -> bool:
        """Whether the estimate is strictly greater than the known limit."""
        return self.margin_gb is not None and self.margin_gb < 0

    @property
    def task_details(self) -> str:
        """Describe the task and its estimated peak memory."""
        estimate = self.estimate
        return (
            f"DP3 calibration memory {self.stage} for cycle {self.cycle_number}: "
            f"{estimate.mode.upper()} {estimate.solve_type} on "
            f"{estimate.observation_name} with {estimate.directions} direction(s) "
            f"(max_directions={self.max_directions}) "
            f"is estimated at {estimate.peak_memory_gb:.3f} GB"
        )

    @property
    def capacity_message(self) -> str:
        """Describe the capacity result used for logging and enforcement."""
        margin = self.margin_gb
        if margin is None:
            return f"{self.task_details}; capacity comparison skipped because {self.memory_source}"

        details = (
            f"{self.task_details} against {self.memory_limit_gb:.3f} GB of {self.memory_source}"
        )
        if margin < 0:
            return f"{details}; likely out of memory by {-margin:.3f} GB"
        return f"{details}; {margin:.3f} GB headroom"

    @property
    def failure_message(self) -> str:
        """Return the actionable error emitted when strict checking is enabled."""
        return (
            f"{self.capacity_message}. Rapthor is stopping because "
            f"{FAIL_ON_CALIBRATION_OOM_RISK}=True. Set "
            f"{FAIL_ON_CALIBRATION_OOM_RISK}=False to continue despite this risk."
        )


def check_calibration_memory(
    field: object,
    cycle_number: int,
    dd_directions: Optional[int],
    strategy_step: Optional[Mapping[str, object]] = None,
) -> Optional[CalibrationMemoryEstimate]:
    """Estimate and log the largest DP3 calibration task for one cycle.

    ``strategy_step`` is supplied for a preflight check. Without it, the current
    resolved observation parameters and field settings are used. Calculation
    failures remain advisory. A known over-limit estimate raises
    :class:`CalibrationMemoryRiskError` when the corresponding cluster option is
    enabled.
    """
    stage = _memory_check_stage(strategy_step)
    try:
        assessment = _assess_calibration_memory(
            field,
            cycle_number,
            dd_directions,
            strategy_step,
            stage,
        )
        if assessment is None:
            return None
        _log_calibration_memory(assessment)
        fail_on_risk = field.parset["cluster_specific"].get(FAIL_ON_CALIBRATION_OOM_RISK, False)
    except Exception as error:
        log.warning(
            "Could not complete the advisory DP3 calibration memory %s for cycle %s: %s. "
            "Processing will continue.",
            stage,
            cycle_number,
            error,
        )
        log.debug("DP3 calibration memory check failure", exc_info=True)
        return None

    if fail_on_risk and assessment.high_risk:
        raise CalibrationMemoryRiskError(assessment.failure_message)
    return assessment.estimate


def concurrent_calibration_solves(
    field: object, mode: str, dd_directions: Optional[int], solve_count: int
) -> int:
    """Return how many of the solve_count DP3 solves of a calibration run at once on a node.

    Up to calibration_solves_per_node solves share a node, but no more than are needed
    to give every node its share of the solves, so that a solve has as many threads as
    possible, no more than the threads of the node (max_threads), and no more than fit
    in the memory of the node by the estimate of the largest solve. If the memory
    cannot be estimated, the solves run one at a time.
    """
    cluster = field.parset["cluster_specific"]
    solves = min(
        cluster["calibration_solves_per_node"],
        math.ceil(solve_count / max(1, cluster["max_nodes"])),
        cluster["max_threads"],
    )
    if solves <= 1:
        return 1
    strategy = field.calibration_strategy or default_calibration_strategy()
    try:
        estimate = _largest_calibration_memory_estimate(
            field, {mode: strategy.get(mode, [])}, dd_directions, None
        )
        memory_limit, memory_source = _memory_limit(field)
    except Exception as error:
        log.warning(
            "The DP3 calibration solves run one at a time on each node, as their memory "
            "could not be estimated: %s",
            error,
        )
        return 1
    if estimate is None or memory_limit is None:
        log.warning(
            "The DP3 calibration solves run one at a time on each node, as the memory "
            "available to them is unknown"
        )
        return 1
    fitting = max(1, int(memory_limit // estimate.peak_memory_gb))
    if fitting < solves:
        log.info(
            "Only %s DP3 calibration solves of %.1f GB each fit in the %.1f GB of %s",
            fitting,
            estimate.peak_memory_gb,
            memory_limit,
            memory_source,
        )
    return min(solves, fitting)


def channel_sets_to_fit_memory(field: object, dd_directions: Optional[int]) -> int:
    """Return how many channel sets let a node hold its DD solves of all channels at once.

    A node runs up to calibration_solves_per_node solves at once (and no more than its
    max_threads), and a solve of one of S interleaved channel sets needs about 1/S of
    the memory of a solve of all channels, by the DP3 memory estimate (the field
    counts the margins of consecutive blocks as well). This is 1 when the solves fit
    unsplit, and when their memory cannot be estimated.
    """
    strategy = field.calibration_strategy or default_calibration_strategy()
    try:
        estimate = _largest_calibration_memory_estimate(
            field, {"dd": strategy.get("dd", [])}, dd_directions, None, channel_divisor=1
        )
        memory_limit, _ = _memory_limit(field)
    except Exception:
        log.debug("The DD solves are not split to fit in memory", exc_info=True)
        return 1
    if estimate is None or not memory_limit:
        return 1
    cluster = field.parset["cluster_specific"]
    solves = min(cluster["calibration_solves_per_node"], cluster["max_threads"])
    return max(1, math.ceil(solves * estimate.peak_memory_gb / memory_limit))


def _memory_check_stage(strategy_step: Optional[Mapping[str, object]]) -> str:
    """Describe whether a check uses configured or resolved calibration inputs."""
    if strategy_step is not None:
        return "pre-flight max_directions upper bound"
    return "resolved facet count"


def _assess_calibration_memory(
    field: object,
    cycle_number: int,
    dd_directions: Optional[int],
    strategy_step: Optional[Mapping[str, object]],
    stage: str,
) -> Optional[CalibrationMemoryAssessment]:
    """Build the capacity assessment for the largest task in one cycle."""
    if not _strategy_setting(field, strategy_step, "do_calibrate"):
        return None

    strategy = _strategy_setting(field, strategy_step, "calibration_strategy")
    strategy = strategy or default_calibration_strategy()
    if not any(strategy.values()):
        return None

    estimate = _largest_calibration_memory_estimate(
        field,
        strategy,
        dd_directions,
        strategy_step,
    )
    if estimate is None:
        return None

    memory_limit, memory_source = _memory_limit(field)
    return CalibrationMemoryAssessment(
        estimate=estimate,
        cycle_number=cycle_number,
        stage=stage,
        max_directions=_strategy_setting(field, strategy_step, "max_directions"),
        memory_limit_gb=memory_limit,
        memory_source=memory_source,
    )


def _strategy_setting(
    field: object,
    strategy_step: Optional[Mapping[str, object]],
    name: str,
) -> object:
    """Read a setting from a strategy step, falling back to the field default."""
    if strategy_step is not None and name in strategy_step:
        return strategy_step[name]
    return getattr(field, name)


def _largest_calibration_memory_estimate(
    field: object,
    strategy: Mapping[str, list[str]],
    dd_directions: Optional[int],
    strategy_step: Optional[Mapping[str, object]],
    channel_divisor: Optional[int] = None,
) -> Optional[CalibrationMemoryEstimate]:
    """Return the largest task estimate without logging or changing field state.

    channel_divisor, if given, replaces the reduction of the channels of the DD solves
    by thinning or channel sets.
    """
    largest = None

    for mode, solves in strategy.items():
        if not solves:
            continue
        directions = 1 if mode == "di" else int(dd_directions)
        if directions <= 0:
            continue

        for solve_type in solves:
            for observation in field.observations:
                solution_interval_seconds = _solution_interval_seconds(
                    field,
                    observation,
                    solve_type,
                    strategy_step,
                )
                estimate = _estimate_calibration_task(
                    mode,
                    solve_type,
                    observation,
                    directions,
                    solution_interval_seconds,
                    _averaging_steps(field, observation, mode, strategy_step, channel_divisor),
                )
                if largest is None or estimate.peak_memory_gb > largest.peak_memory_gb:
                    largest = estimate

    return largest


def _solution_interval_seconds(
    field: object,
    observation: object,
    solve_type: str,
    strategy_step: Optional[Mapping[str, object]],
) -> float:
    """Resolve one solve interval from preflight settings or observation state."""
    metadata = CALIBRATION_SOLVE_METADATA[solve_type]
    if strategy_step is not None:
        return _strategy_setting(field, strategy_step, metadata.target_timestep_key)

    solution_interval_samples = observation.parameters[metadata.timestep_key]
    return solution_interval_samples * observation.timepersample


def _averaging_steps(
    field: object,
    observation: object,
    mode: str,
    strategy_step: Optional[Mapping[str, object]],
    channel_divisor: Optional[int] = None,
) -> tuple[int, int, Union[int, Fraction]]:
    """Return the time and channel averaging steps of the data reaching the solves,
    and the factor by which thinning or channel sets reduce the channels of each solve.

    As in the Calibrate operation, only the DD solves average, are thinned or are split
    into channel sets, and not with WSClean prediction or screens. A preflight check
    runs before the steps are known, so it assumes none of these.
    """
    if (
        strategy_step is not None
        or mode != "dd"
        or field.generate_screens
        or field.use_wsclean_predict
    ):
        return 1, 1, 1
    if channel_divisor is None:
        channel_blocks = observation.parameters.get("calibration_channel_blocks")
        if channel_blocks:
            # The widest consecutive block, margins included, needs the most memory
            channel_divisor = Fraction(
                observation.numchannels // observation.parameters["calibration_freqstep"],
                max(count for _, count, _, _ in channel_blocks),
            )
        else:
            channel_divisor = (
                observation.parameters["calibration_channel_step"]
                * observation.parameters["calibration_channel_sets"]
            )
    return (
        observation.parameters["calibration_timestep"],
        observation.parameters["calibration_freqstep"],
        channel_divisor,
    )


def _estimate_calibration_task(
    mode: str,
    solve_type: str,
    observation: object,
    directions: int,
    solution_interval_seconds: float,
    averaging_steps: tuple[int, int, int],
) -> CalibrationMemoryEstimate:
    """Estimate one observation/solve task using resolved scientific inputs."""
    station_count = len(observation.stations)
    baselines = station_count * (station_count + 1) // 2
    timestep, freqstep, channel_divisor = averaging_steps
    channels = int(observation.numchannels // (freqstep * channel_divisor))
    sampling_interval_seconds = observation.timepersample * timestep
    memory = estimate_dp3_peak_memory(
        baselines=baselines,
        channels=channels,
        solution_interval_seconds=solution_interval_seconds,
        sampling_interval_seconds=sampling_interval_seconds,
        directions=directions,
    )
    return CalibrationMemoryEstimate(
        mode=mode,
        solve_type=solve_type,
        observation_name=observation.name,
        directions=directions,
        baselines=baselines,
        channels=channels,
        sampling_interval_seconds=sampling_interval_seconds,
        solution_interval_seconds=solution_interval_seconds,
        memory=memory,
    )


def _memory_limit(field):
    """Return the applicable memory limit and its user-facing source."""
    configured_limit = field.parset["cluster_specific"]["mem_per_node_gb"]
    if configured_limit > 0:
        return configured_limit, "configured per-node memory"

    try:
        return get_available_memory(), "memory available on current machine"
    except Exception:
        return None, "memory available on current machine could not be determined"


def _log_calibration_memory(assessment):
    """Log the capacity result and detailed calculation terms."""
    estimate = assessment.estimate
    if assessment.memory_limit_gb is None or assessment.high_risk:
        log.warning(assessment.capacity_message)
    else:
        log.info(assessment.capacity_message)

    log.debug(
        "DP3 memory terms for cycle %s: baselines=%s, channels=%s, sampling_interval=%.3f "
        "s, solution_interval=%.3f s, time_steps=%s, visibility_copies=%.3f GB, "
        "weights=%.3f GB, weighted_data=%.3f GB",
        assessment.cycle_number,
        estimate.baselines,
        estimate.channels,
        estimate.sampling_interval_seconds,
        estimate.solution_interval_seconds,
        estimate.memory.time_steps,
        estimate.memory.visibility_copies_gb,
        estimate.memory.weights_gb,
        estimate.memory.weighted_data_gb,
    )
