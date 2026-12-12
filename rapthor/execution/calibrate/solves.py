"""Calibration solve chunk execution helpers."""

import contextvars
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Mapping, Optional

import h5py

from rapthor.execution.calibrate.commands import (
    CalibrationSolveOptions,
    IdgcalScreenSolveOptions,
    build_calibration_solve_command,
    build_idgcal_solve_phase_and_gain_command,
    build_idgcal_solve_phase_command,
)
from rapthor.execution.calibrate.payloads import CalibrateChunkPayload, CalibratePayload
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.environments import dp3_environment
from rapthor.execution.numa import format_cpu_list, numa_node_cpus, spread_over_numa_nodes
from rapthor.execution.outputs import require_file
from rapthor.execution.payloads import validate_required_list
from rapthor.execution.shell import run_external_command

log = logging.getLogger("rapthor:calibrate")

SOLVE_TYPE_LABELS = {
    "fast_phase": "fast phase",
    "medium_phase": "medium phase",
    "slow_gains": "slow gains",
    "full_jones": "full-Jones",
}


def run_calibrate_chunk(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
    log_suffix: Optional[str] = None,
    cpus: Optional[frozenset[int]] = None,
) -> dict:
    """Run one calibration chunk, adding log_suffix to the name of its output log.

    The DP3 process is kept on ``cpus`` if given.
    """
    config = execution_config or ExecutionConfig(task_runner="sync")
    pipeline_working_dir = str(payload["pipeline_working_dir"])
    command = build_calibrate_chunk_command(payload, chunk)
    # An h5parm left by an earlier attempt must not be taken for an output of this one
    for slot in chunk["solve_slots"]:
        Path(slot["h5parm_path"]).unlink(missing_ok=True)
    run_external_command(
        command,
        pipeline_working_dir,
        config,
        environment=dp3_environment(),
        log_suffix=log_suffix,
        cpus=cpus,
        shell_operation_cls=shell_operation_cls,
    )
    output_records = solve_output_records(payload, chunk)
    offset = thinned_solution_frequency_offset(chunk)
    if offset:
        for record in output_records.values():
            shift_solution_frequencies(record["path"], offset)
    return output_records


def run_calibrate_chunks(
    payload: CalibratePayload,
    chunks: list[CalibrateChunkPayload],
    names: list[str],
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> list[dict]:
    """
    Run several calibration chunks at the same time on one node.

    Each chunk is solved by a DP3 process of its own, with an equal share of the
    threads, and the output of its command is logged under the task name followed
    by its own name. With calibration_numa_binding, the processes are spread over
    the NUMA nodes of the machine and each is kept on the CPUs of its node (see
    spread_over_numa_nodes). All the processes are waited for before an error is
    raised, so that none is left running.
    """
    config = execution_config or ExecutionConfig(task_runner="sync")
    nodes = numa_node_cpus() if config.calibration_numa_binding else {}
    spread = spread_over_numa_nodes(len(chunks), int(payload["max_threads"]), nodes)
    if config.calibration_numa_binding and spread[0][0] is None:
        log.info("Not binding the solves to NUMA nodes, as fewer than two are available")
    with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
        futures = []
        for chunk, name, (node, threads) in zip(chunks, names, spread, strict=True):
            cpus = None if node is None else nodes[node]
            if cpus is not None:
                log.info(
                    "Solving %s on NUMA node %d (CPUs %s) with %d threads",
                    name,
                    node,
                    format_cpu_list(cpus),
                    threads,
                )
            # Each thread runs in a copy of the context of the task, so that the
            # commands are logged to the task
            futures.append(
                executor.submit(
                    contextvars.copy_context().run,
                    run_calibrate_chunk,
                    {**payload, "max_threads": threads},
                    chunk,
                    execution_config,
                    shell_operation_cls,
                    name,
                    cpus,
                )
            )
    return [future.result() for future in futures]


def solve_output_records(payload: CalibratePayload, chunk: CalibrateChunkPayload) -> dict:
    """Return the record of the h5parm of each solve of a chunk, by solve slot."""
    output_records = {}
    for slot in chunk["solve_slots"]:
        label = (
            f"{str(payload['mode']).upper()} solve{slot['slot']} "
            f"{_solve_type_label(slot['solve_type'])} h5parm"
        )
        output_records[f"solve{slot['slot']}"] = require_file(str(slot["h5parm_path"]), label)
    return output_records


def thinned_solution_frequency_offset(chunk: CalibrateChunkPayload) -> float:
    """
    Return the offset in Hz from the solution frequencies of a thinned chunk to the
    centers of the solution intervals of all channels.

    A thinned solve uses one of every channel_step channels, from first_channel on,
    so its solutions lie at the mean frequency of those channels: the center of the
    interval for an odd step, and half a channel below it for an even one. Moving
    them there gives thinned and full solves the same frequency axis, so that their
    solutions are collected together and applied to all channels without ties
    between the nearest solutions.
    """
    channel_step = int(chunk.get("channel_step", 1))
    if channel_step == 1:
        return 0.0
    first_channel = int(chunk["first_channel"])
    return ((channel_step - 1) / 2 - first_channel) * float(chunk["channel_spacing"])


def shift_solution_frequencies(h5parm_path: str, offset: float) -> None:
    """Add an offset in Hz to the frequency axis of every soltab of an h5parm."""
    with h5py.File(h5parm_path, "r+") as solutions:
        for solset in solutions.values():
            for soltab in solset.values():
                if isinstance(soltab, h5py.Group) and "freq" in soltab:
                    soltab["freq"][...] += offset


def run_calibrate_screen_chunk(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Run one IDGCal screen-generation chunk."""
    config = execution_config or ExecutionConfig(task_runner="sync")
    pipeline_working_dir = str(payload["pipeline_working_dir"])
    options = _idgcal_screen_options_for_chunk(payload, chunk)
    if payload.get("has_slow_gain_solve"):
        command = build_idgcal_solve_phase_and_gain_command(options)
    else:
        command = build_idgcal_solve_phase_command(options)
    run_external_command(
        command,
        pipeline_working_dir,
        config,
        shell_operation_cls=shell_operation_cls,
    )
    return require_file(str(chunk["output_h5parm_path"]), "IDGCal screen h5parm")


def build_calibrate_chunk_command(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
) -> list[str]:
    """Build the DP3 calibration command for one calibration chunk."""
    return build_calibration_solve_command(_calibration_options_for_chunk(payload, chunk))


def initialsolutions_soltab(solve_type: str) -> str:
    """Return the DP3 soltab selector for a matching initial-solution product."""
    if solve_type == "full_jones":
        return "[amplitude000,phase000]"
    if solve_type == "slow_gains":
        return "[phase000,amplitude000]"
    return "[phase000]"


def _calibration_options_for_chunk(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
) -> CalibrationSolveOptions:
    return CalibrationSolveOptions(
        msin=str(chunk["msin"]),
        data_colname=str(payload["data_colname"]),
        starttime=None if chunk.get("starttime") is None else str(chunk["starttime"]),
        ntimes=int(chunk["ntimes"]),
        steps=str(payload["dp3_steps"]),
        solve_slots=_solve_slots_for_chunk(payload, chunk),
        num_threads=int(payload["max_threads"]),
        modeldatacolumn=None
        if payload.get("modeldatacolumn") is None or _uses_external_prediction(payload)
        else str(payload["modeldatacolumn"]),
        extradatacolumns=_wsclean_model_columns(payload),
        applycal_steps=payload.get("applycal_steps"),
        applycal_h5parm=payload.get("applycal_h5parm"),
        fulljones_h5parm=payload.get("fulljones_h5parm"),
        normalize_h5parm=payload.get("normalize_h5parm"),
        average_timestep=chunk.get("average_timestep"),
        average_freqstep=chunk.get("average_freqstep"),
        channel_step=int(chunk.get("channel_step", 1)),
        first_channel=int(chunk.get("first_channel", 0)),
        timebase=payload.get("bda_timebase"),
        maxinterval=chunk.get("bda_maxinterval"),
        frequencybase=payload.get("bda_frequencybase"),
        minchannels=chunk.get("bda_minchannels"),
        onebeamperpatch=payload.get("onebeamperpatch"),
        parallelbaselines=payload.get("parallelbaselines"),
        sagecalpredict=payload.get("sagecalpredict"),
        sourcedb=None if _uses_external_prediction(payload) else payload.get("sourcedb"),
        directions=None if _uses_external_prediction(payload) else payload.get("directions"),
        predict_regions=payload.get("predict_regions"),
        predict_images=payload.get("predict_images")
        if payload.get("image_based_predict")
        else None,
        use_array_beam=bool(payload.get("use_array_beam", True)),
    )


def _solve_slots_for_chunk(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
) -> list[Mapping[str, object]]:
    solve_slots = []
    wsclean_model_columns = _wsclean_model_columns(payload)
    for slot in chunk["solve_slots"]:
        solve_type = str(slot["solve_type"])
        smoothnessconstraint = slot["smoothnessconstraint"]
        antennaconstraint = slot["antennaconstraint"]
        if solve_type == "full_jones":
            smoothnessconstraint = smoothnessconstraint or payload.get(
                "smoothnessconstraint_fulljones"
            )
            antennaconstraint = antennaconstraint or "[]"
        slot_options = {
            "slot": slot["slot"],
            "solve_type": solve_type,
            "h5parm": slot["h5parm"],
            "solint": slot["solint"],
            "mode": slot["mode"],
            "nchan": slot["nchan"],
            "solutions_per_direction": slot["solutions_per_direction"],
            "llssolver": payload["llssolver"],
            "maxiter": payload["maxiter"],
            "propagatesolutions": payload["propagatesolutions"],
            "initialsolutions_soltab": initialsolutions_soltab(solve_type),
            "solveralgorithm": payload["solveralgorithm"],
            "solverlbfgs_dof": payload["solverlbfgs_dof"],
            "solverlbfgs_iter": payload["solverlbfgs_iter"],
            "solverlbfgs_minibatches": payload["solverlbfgs_minibatches"],
            "initialsolutions_h5parm": slot.get("initialsolutions_h5parm"),
            "stepsize": payload["stepsize"],
            "stepsigma": payload["stepsigma"],
            "tolerance": payload["tolerance"],
            "uvlambdamin": payload["uvlambdamin"],
            "datause": slot.get("datause"),
            "smoothness_dd_factors": slot["smoothness_dd_factors"],
            "smoothnessconstraint": smoothnessconstraint,
            "smoothnessreffrequency": slot["smoothnessreffrequency"],
            "smoothnessrefdistance": slot["smoothnessrefdistance"],
            "antennaconstraint": antennaconstraint,
            "keepmodel": slot["keepmodel"],
            "reusemodel": slot["reusemodel"],
        }
        if wsclean_model_columns:
            # msin reads the model columns once. Like the model of the DP3
            # predict step, each solve reuses them as kept by the solve before.
            slot_options["reusemodel"] = wsclean_model_columns
        solve_slots.append(slot_options)
    solve_slots[0]["correctfreqsmearing"] = payload["correctfreqsmearing"]
    solve_slots[0]["correcttimesmearing"] = payload["correcttimesmearing"]
    return solve_slots


def _idgcal_screen_options_for_chunk(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
) -> IdgcalScreenSolveOptions:
    model_images = validate_required_list(payload.get("predict_images"), "predict_images")
    return IdgcalScreenSolveOptions(
        msin=str(chunk["msin"]),
        starttime=str(chunk["starttime"]),
        ntimes=int(chunk["ntimes"]),
        h5parm=str(chunk["output_h5parm"]),
        solint_phase=int(chunk["solint_fast"]),
        solint_amplitude=(
            int(chunk["solint_slow"]) if payload.get("has_slow_gain_solve") else None
        ),
        model_images=[str(path) for path in model_images],
        maxiter=int(payload["solverlbfgs_iter"]),
        antennaconstraint=str(payload["idgcal_antennaconstraint"]),
        num_threads=int(payload["max_threads"]),
    )


def _slot_predicts_model(payload: CalibratePayload, slot_options: Mapping[str, object]) -> bool:
    """Return whether this DDECal solve predicts its model from the sky model."""
    if _uses_external_prediction(payload) or payload.get("modeldatacolumn") is not None:
        return False
    return slot_options.get("reusemodel") is None


def _wsclean_model_columns(payload: CalibratePayload) -> Optional[str]:
    """Return the DP3 list of the model columns predicted by WSClean, if any."""
    if not payload.get("wsclean_predict") or payload.get("modeldatacolumn") is None:
        return None
    return str(payload["modeldatacolumn"])


def _uses_external_prediction(payload: CalibratePayload) -> bool:
    """Return whether calibration model data is prepared before the solve command."""
    return bool(payload.get("image_based_predict") or payload.get("wsclean_predict"))


def _solve_type_label(solve_type: object) -> str:
    """Return a human-readable solve type for logs and output errors."""
    return SOLVE_TYPE_LABELS.get(str(solve_type), str(solve_type).replace("_", " "))
