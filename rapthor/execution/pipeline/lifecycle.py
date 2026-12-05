"""Scheduler-independent process lifecycle helpers."""

import logging
import math
import os

from rapthor.execution.concatenate.measurement_sets import select_concatenation_command
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.outputs import make_product
from rapthor.lib.calibration import CALIBRATION_SOLVE_METADATA
from rapthor.lib.observation import Observation
from rapthor.lib.records import partial_product_path
from rapthor.lib.strategy import default_calibration_strategy

log = logging.getLogger("rapthor")

# The smallest fraction of each observation that selfcal uses (as the default data
# fraction of earlier versions), when min_selfcal_data_minutes is less, so that the
# selfcal images of long observations are about as deep as before
MIN_SELFCAL_DATA_FRACTION = 0.2

# The shortest time range used when only part of an observation is used. The data are
# spread over the observation in ranges of whole solution intervals, but with short
# (phase-only) solves, ranges of one interval would cut the data into many short
# pieces, each a chunk of its own. The ranges can still be split into shorter chunks
# to spread them over the nodes
MIN_RANGE_SECONDS = 600.0


def do_final_pass(field, selfcal_steps, final_step):
    """
    Check the processing state to determine whether a final pass is needed.

    A final pass is needed when selfcal was not done, when the final strategy step
    differs from the last selfcal step, or when the final cycle would use other data
    (other time ranges, or all channels after a thinned selfcal), switch to screens
    (in hybrid mode), do the final WSClean major iteration that selfcal skipped
    (skip_final_major_iteration) or make products that only a final pass makes (QUV
    images, image cubes or residual visibilities).
    """
    if not selfcal_steps:
        return True

    if field.do_check and (field.selfcal_state.diverged or field.selfcal_state.failed):
        log.warning(
            "Selfcal diverged or failed, so skipping final cycle (with a data fraction of %.2f)%s",
            field.parset["final_data_fraction"],
            ". The last images are those of selfcal, which used only some of the channels"
            if field.channels_thinned
            else "",
        )
        return False

    if final_step == selfcal_steps[field.cycle_number - 1]:
        # In hybrid mode, the final cycle switches to screens, so it is not a repeat.
        # Likewise, it never skips the final WSClean major iteration, which selfcal
        # cycles skip by default and without which the image is slightly degraded. The
        # QUV images, image cubes and residual visibilities are made only in a final
        # pass (see run_pipeline_steps)
        if (
            field.dde_mode == "hybrid"
            or field.parset["imaging_specific"]["skip_final_major_iteration"]
            or field.make_quv_images
            or field.save_image_cube
            or field.save_residual_visibilities
        ):
            return True
        final_plan = _chunk_plan(
            field, [final_step], field.parset["final_data_fraction"], shared=False
        )
        return not _is_chunked_as_planned(field.observations, final_plan) or field.channels_thinned

    return True


def chunk_observations(field, steps, data_fraction=None, shared_steps=None):
    """
    Chunk observations in time, choosing the data to use and spreading them over the
    nodes.

    Of each observation, about the requested amount of data is used, in time ranges
    spread evenly over the observation. Each range is the fewest whole solution
    intervals of the longest solve of the steps that share their data (see
    shared_steps) that last at least MIN_RANGE_SECONDS. The number of ranges is the
    requested amount divided by the length of a range, rounded to the nearest whole
    number, but at least one: for example, 32 minutes of 30-minute solves is one range,
    rather than two. When the observation is shorter than the requested amount, or the
    ranges would cover it, all of it is used, in up to one chunk for each node. The
    amount of data, and so the imaging time, does not depend on the number of nodes:
    more nodes calibrate the same data sooner, as each range can be split into chunks
    of whole solution intervals of the steps' own longest solve, as many as there are
    nodes.

    Parameters
    ----------
    field : Field object
        The Field object for this run
    steps : list of dict
        The strategy steps whose solution intervals set the chunks
    data_fraction : float, optional
        The fraction of each observation to use. If None, selfcal's amount is used:
        the min_selfcal_data_minutes of each observation, or MIN_SELFCAL_DATA_FRACTION of
        it if that is more, or all of a shorter one
    shared_steps : list of dict, optional
        The strategy steps that use the same data, chosen with their longest solution
        interval, so that their images can be compared (see rechunk_observations). If
        None, the steps are used
    """
    _set_shared_intervals(field, shared_steps or steps)
    plan = _chunk_plan(field, steps, data_fraction)
    _log_chunk_plan(plan)
    field.update_observations(_chunked_observations(plan))


def rechunk_observations(field, steps, index):
    """
    Chunk observations again for a later selfcal cycle, if its solves need it.

    Each cycle uses the same data, chosen with the longest solution interval of all
    selfcal cycles, chunked for its own calibration solution intervals (see
    chunk_observations). The current observations are kept when the chunks do not
    change, and in a cycle without calibration, which applies the solutions of the
    cycles before it (and so needs their chunks). New chunks are cut from the data
    that the current observations hold: once the outliers are peeled, from the peeled
    data, so that they are not peeled again and every number of nodes calibrates the
    same data.

    Parameters
    ----------
    field : Field object
        The Field object for this run
    steps : list of dict
        The selfcal strategy steps
    index : int
        The index in steps of the step of the cycle to chunk
    """
    step = steps[index]
    if not step["do_calibrate"]:
        return

    plan = _chunk_plan(field, [step], None)
    if _is_chunked_as_planned(field.observations, plan):
        return

    _log_chunk_plan(plan)
    input_filenames = {obs.ms_filename for obs in field.full_observations}
    if all(obs.ms_filename in input_filenames for obs in field.observations):
        field.update_observations(_chunked_observations(plan))
        return

    ranges = _peeled_ranges(field)
    field.update_observations([_chunk_of_ranges(ranges, obs, times) for obs, times in plan])
    # The peeled data are written to DATA
    field.data_colname = "DATA"


def _peeled_ranges(field):
    """
    Return the full observation's and the peeled Measurement Set, and the start and end
    time, of each time range of the peeled data.

    The chunks of a range are contiguous chunks of the same observation (observations
    can overlap in time). When they are in more than one Measurement Set, they are
    joined in time into one beside them, from which the new chunks are cut. A range in
    one Measurement Set (a single chunk, or one joined in an earlier cycle) is used as
    it is.

    The chunks are grouped by the times they were planned with, as the scan of a chunk
    moves its times to those of its first and last samples, which can be missing.
    """
    ranges = []
    for obs in sorted(field.observations, key=lambda obs: (obs.full_ms_filename, _planned(obs))):
        if (
            ranges
            and obs.full_ms_filename == ranges[-1][-1].full_ms_filename
            and abs(_planned(obs)[0] - _planned(ranges[-1][-1])[1] - obs.timepersample)
            < obs.timepersample / 2
        ):
            ranges[-1].append(obs)
        else:
            ranges.append([obs])

    execution_config = ExecutionConfig.from_parset(field.parset)
    peeled_ranges = []
    for chunks in ranges:
        msfiles = list(dict.fromkeys(obs.ms_filename for obs in chunks))
        ms_filename = msfiles[0]
        if len(msfiles) > 1:
            ms_filename = f"{msfiles[0]}_range"
            pipeline_working_dir = os.path.dirname(ms_filename)
            command = select_concatenation_command(
                msfiles,
                partial_product_path(ms_filename),
                concat_property="time",
                overwrite=True,
            )
            make_product(
                ms_filename,
                command,
                "Joined peeled MS",
                pipeline_working_dir,
                execution_config,
                directory=True,
            )
        # The planned chunk times can be just outside those of their first and last
        # samples (see Observation.range_times)
        margin = chunks[0].timepersample / 2
        peeled_ranges.append(
            (
                chunks[0].full_ms_filename,
                ms_filename,
                _planned(chunks[0])[0] - margin,
                _planned(chunks[-1])[1] + margin,
            )
        )
    return peeled_ranges


def _planned(obs):
    """Return the start and end time with which a chunk was planned (see Observation.chunk)."""
    if obs.planned_times is None:
        return obs.starttime, obs.endtime
    _, starttime, endtime = obs.planned_times
    return starttime, endtime


def _chunk_of_ranges(ranges, obs, times):
    """
    Return the chunk of the full observation with the given name and times, cut from the
    range of its peeled data that holds it.
    """
    name, starttime, endtime = times
    for full_ms_filename, ms_filename, range_starttime, range_endtime in ranges:
        if (
            full_ms_filename == obs.ms_filename
            and range_starttime <= starttime
            and endtime <= range_endtime
        ):
            chunk = Observation(ms_filename, starttime=starttime, endtime=endtime, name=name)
            chunk.full_ms_filename = obs.ms_filename
            chunk.planned_times = times
            return chunk
    raise ValueError(f"The peeled data do not hold the planned chunk {name}")


def make_report(field, outfile=None):
    """
    Make a summary report of QA metrics for the run.

    Parameters
    ----------
    field : Field object
        The Field object for this run
    outfile : str
        The filename of the output file
    """
    output_lines = []
    output_lines.extend(_selfcal_report_lines(field))
    output_lines.append("\n")
    output_lines.extend(_calibration_report_lines(field))
    output_lines.append("\n")
    for sector in field.imaging_sectors:
        output_lines.extend(_image_report_lines(sector))
        output_lines.append("\n")

    if outfile is None:
        outfile = os.path.join(field.parset["dir_working"], "logs", "diagnostics.txt")
    with open(outfile, "w") as f:
        f.writelines(output_lines)


def _solution_intervals(field, steps):
    """Return the target interval in seconds and the DD factor of each solve run."""
    intervals = []
    # A step inherits the settings it omits from the steps before it, as field.update
    # carries them forward, and from the field's current settings before those
    settings = {}
    for step in steps:
        settings.update(step)
        if step["do_calibrate"]:
            strategy = step.get("calibration_strategy") or default_calibration_strategy()
            intervals.extend(
                _solution_interval(field, settings, solve)
                for solve in _timed_solves(field, strategy)
            )
    return intervals


def _timed_solves(field, strategy):
    """Yield the solves whose solution intervals the calibration uses."""
    for mode, solves in strategy.items():
        if mode == "dd" and field.generate_screens and solves:
            # Screens are solved at the interval of the first DD solve (its slot sets
            # solint_solve1_timestep, see Calibrate._apply_solve_plan_inputs), and of the
            # slow gains for amplitudes (see execution.calibrate.solves)
            yield solves[0]
            if "slow_gains" in solves:
                yield "slow_gains"
        else:
            yield from solves


def _solution_interval(field, step, solve):
    key = CALIBRATION_SOLVE_METADATA[solve].target_timestep_key
    target_timestep = step.get(key, getattr(field, key))
    # The DD interval factor lengthens all but the full-Jones solution intervals,
    # unless screens are generated (see Observation.set_calibration_parameters)
    if solve == "full_jones" or field.generate_screens:
        return target_timestep, 1
    return target_timestep, field.dd_interval_factor


def _set_shared_intervals(field, steps):
    """Set the longest solution interval of the steps that share their chunks."""
    # The interval is found once, as the steps' intervals can fall back to field
    # settings that later cycles change
    intervals = _solution_intervals(field, steps)
    for obs in field.full_observations:
        obs.shared_interval_timesteps = _chunk_timesteps(obs, intervals)


def _chunk_plan(field, steps, data_fraction, shared=True):
    """
    Return the observation, and the name, start and end time, of each planned chunk.

    If shared is True, the data are chosen with the shared solution interval of each
    observation, so that the steps that share it use the same data, chunked for their
    own intervals (see chunk_observations).
    """
    intervals = _solution_intervals(field, steps)
    # A node count of 0 (unset) can reach here from the execution settings
    max_nodes = max(1, field.parset["cluster_specific"]["max_nodes"])
    plan = []
    for obs, target_timesteps in zip(
        field.full_observations, _target_timesteps(field, data_fraction)
    ):
        interval_timesteps = _chunk_timesteps(obs, intervals)
        range_interval_timesteps = interval_timesteps
        if shared:
            range_interval_timesteps = max(interval_timesteps, obs.shared_interval_timesteps)
        chunk_times = _observation_chunk_times(
            obs, range_interval_timesteps, interval_timesteps, target_timesteps, max_nodes
        )
        plan.extend((obs, times) for times in chunk_times)
    return plan


def _target_timesteps(field, data_fraction):
    """
    Return the amount of data to use of each observation, in time slots.

    If data_fraction is None, selfcal's amount is returned: the
    min_selfcal_data_minutes of each observation, or MIN_SELFCAL_DATA_FRACTION of it
    if that is longer. The chunks round it to whole solution intervals, and use all of
    an observation that is shorter.
    """
    # The amounts are chosen for all the observations together, so that a rule over
    # their combined data (such as one reaching a target noise) can replace this one
    if data_fraction is not None:
        return [data_fraction * obs.numsamples for obs in field.full_observations]
    return [
        max(
            field.parset["min_selfcal_data_minutes"] * 60 / obs.timepersample,
            MIN_SELFCAL_DATA_FRACTION * obs.numsamples,
        )
        for obs in field.full_observations
    ]


def _observation_chunk_times(
    obs, range_interval_timesteps, interval_timesteps, target_timesteps, max_nodes
):
    """
    Return the name, start and end time of each chunk of an observation.

    The data are chosen in ranges of whole solution intervals of range_interval_timesteps
    and chunked in whole solution intervals of interval_timesteps (no longer).
    """
    if target_timesteps < obs.numsamples:
        # Ranges of whole solution intervals and at least MIN_RANGE_SECONDS. Their
        # number is the target divided by the length of a range, rounded to the
        # nearest whole number (a half up), but at least one. It does not depend on
        # the number of nodes, so that more nodes do not use (and image) more data, but
        # calibrate the same data sooner
        range_timesteps = range_interval_timesteps * math.ceil(
            MIN_RANGE_SECONDS / (range_interval_timesteps * obs.timepersample)
        )
        num_ranges = max(1, math.floor(target_timesteps / range_timesteps + 0.5))
        if num_ranges * range_timesteps < obs.numsamples:
            # When there are fewer ranges than nodes, each range is split into as many
            # chunks of whole solution intervals as fit on the nodes at once
            chunks_per_range = max(
                1, min(max_nodes // num_ranges, range_timesteps // interval_timesteps)
            )
            return obs.range_times(
                num_ranges,
                range_timesteps,
                interval_timesteps=interval_timesteps,
                chunks_per_range=chunks_per_range,
            )
    return obs.chunk_times(interval_timesteps, max_chunks=max_nodes)


def _log_chunk_plan(plan):
    """Log the amount of data of each observation that the planned chunks use."""
    for obs in dict.fromkeys(obs for obs, _ in plan):
        chunk_times = [times for chunk_obs, times in plan if chunk_obs is obs]
        num_timesteps = sum(
            round((endtime - starttime) / obs.timepersample) + 1
            for _, starttime, endtime in chunk_times
        )
        obs.log.info(
            "Using %.1f of %.1f min (%.0f%%) of the data in %d chunk%s",
            num_timesteps * obs.timepersample / 60,
            obs.numsamples * obs.timepersample / 60,
            100 * num_timesteps / obs.numsamples,
            len(chunk_times),
            "s" if len(chunk_times) > 1 else "",
        )


def _chunked_observations(plan):
    return [obs.chunk(*times) for obs, times in plan]


def _chunk_timesteps(obs, intervals):
    """Return the longest solution interval in time slots, as DP3 uses it (1 if none)."""
    return max((obs.solution_interval_timesteps(*interval) for interval in intervals), default=1)


def _is_chunked_as_planned(observations, plan):
    # Different solution intervals can give the same chunks, for example when the
    # number of nodes limits them, so compare the chunks themselves. They are compared
    # as planned, before making the chunks scans the data
    return [obs.planned_times for obs in observations] == [times for _, times in plan]


def _selfcal_report_lines(field):
    output_lines = ["Selfcal diagnostics:\n"]
    # The final cycles, which can be repeated, follow the last selfcal cycle
    cycle_number = field.selfcal_cycle_number
    final_cycle = "A final cycle was done." if field.do_final else "A final cycle was not done."
    state = field.selfcal_state
    if cycle_number is None:
        output_lines.append("  No selfcal performed.\n")
    elif state is None:
        output_lines.append(
            f"  Selfcal convergence was not checked in its last cycle (cycle {cycle_number}). "
            f"{final_cycle}\n"
        )
    elif state.diverged:
        output_lines.append(
            f"  Selfcal diverged in cycle {cycle_number}. The final cycle was therefore skipped.\n"
        )
    elif state.failed:
        output_lines.append(
            f"  Selfcal failed due to excessively high noise in cycle {cycle_number}. "
            "The final cycle was therefore skipped.\n"
        )
    elif not state.converged:
        output_lines.append(f"  Selfcal did not converge by cycle {cycle_number}. {final_cycle}\n")
    elif field.do_final:
        output_lines.append(
            f"  Selfcal converged in cycle {cycle_number} and a further, final cycle was done.\n"
        )
    else:
        output_lines.append(
            f"  Selfcal converged in cycle {cycle_number}. "
            "A final cycle was not done as it was not needed.\n"
        )
    return output_lines


def _calibration_report_lines(field):
    output_lines = ["Calibration diagnostics:\n"]
    if not field.calibration_diagnostics:
        output_lines.append("  No calibration done.\n")
        return output_lines

    for index, diagnostics in enumerate(field.calibration_diagnostics):
        if index == 0:
            output_lines.append("  Fraction of solutions flagged:\n")
        output_lines.append(
            f"    cycle {diagnostics['cycle_number']}: "
            f"{diagnostics['solution_flagged_fraction']:.1f}\n"
        )
    return output_lines


def _image_report_lines(sector):
    output_lines = [f"Image diagnostics for {sector.name}:\n"]
    if not sector.diagnostics:
        output_lines.append("  No imaging done.\n")
        return output_lines

    min_rms_lines = ["  Minimum image noise (uJy/beam):\n"]
    median_rms_lines = ["  Median image noise (uJy/beam):\n"]
    dynamic_range_lines = ["  Image dynamic range:\n"]
    nsources_lines = ["  Number of sources found by PyBDSF:\n"]
    for diagnostics in sector.diagnostics:
        min_rms_lines.append(
            f"    cycle {diagnostics['cycle_number']}: "
            f"{diagnostics['min_rms_flat_noise'] * 1e6:.1f} (non-PB-corrected), "
            f"{diagnostics['min_rms_true_sky'] * 1e6:.1f} (PB-corrected), "
            f"{diagnostics['theoretical_rms'] * 1e6:.1f} (theoretical)\n"
        )
        median_rms_lines.append(
            f"    cycle {diagnostics['cycle_number']}: "
            f"{diagnostics['median_rms_flat_noise'] * 1e6:.1f} (non-PB-corrected), "
            f"{diagnostics['median_rms_true_sky'] * 1e6:.1f} (PB-corrected)\n"
        )
        dynamic_range_lines.append(
            f"    cycle {diagnostics['cycle_number']}: "
            f"{diagnostics['dynamic_range_global_true_sky']:.1f}\n"
        )
        nsources_lines.append(
            f"    cycle {diagnostics['cycle_number']}: {diagnostics['nsources']}\n"
        )

    output_lines.extend(min_rms_lines)
    output_lines.extend(median_rms_lines)
    output_lines.extend(dynamic_range_lines)
    output_lines.extend(nsources_lines)
    return output_lines
