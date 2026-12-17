"""Payload builders for calibration execution."""

import math
import os
from functools import partial
from typing import Mapping, Optional

from rapthor.execution.calibrate.channel_sets import channel_set_h5parm_name
from rapthor.execution.calibrate.payloads import (
    CalibrateChunkPayload,
    CalibrateImagePredictPayload,
    CalibratePayload,
    CalibrateSolveSlotPayload,
)
from rapthor.execution.commands import parse_steps
from rapthor.execution.payloads import (
    assert_serializable_payload,
    optional_file_path,
    validate_basename,
    validate_required_list,
)
from rapthor.lib.calibration import (
    CALIBRATION_SOLVE_METADATA,
    thinned_first_channel,
    wsclean_predict_beam_interval,
)
from rapthor.lib.records import directory_record_path

DEFAULT_WSCLEAN_PREDICT_BANDWIDTH_HZ = 2.0e6
DEFAULT_WSCLEAN_PREDICT_BEAM_INTERVAL_S = 120.0

# These are the DP3 step names supported for the standalone applycal that runs
# before DD solves. `fastphase` applies phase000, `slowgain` applies
# amplitude000, and DI fast+medium already points at the combined phase product.
SUPPORTED_DD_PREAPPLY_STEPS = {"fastphase", "slowgain", "fulljones", "normalization"}
# DI solves only pre-apply the full-Jones solutions
SUPPORTED_DI_PREAPPLY_STEPS = {"fulljones"}
SOLUTION_LABELS_BY_SOLVE_TYPE = {
    "fast_phase": {"fast"},
    "medium_phase": {"medium1", "medium2"},
    "slow_gains": {"slow"},
    "full_jones": {"fulljones"},
}


def calibrate_payload_from_inputs(
    mode: str,
    input_parms: Mapping[str, object],
    pipeline_working_dir: object,
) -> CalibratePayload:
    """Create a serializable Calibrate flow payload from operation inputs."""
    calibration_kind = _supported_calibration_kind(mode, input_parms)
    dp3_steps = parse_steps(input_parms.get("dp3_steps"))
    image_based_predict = bool(input_parms.get("generate_screens")) or _uses_image_based_predict(
        dp3_steps
    )
    wsclean_predict = _uses_wsclean_predict(input_parms)

    pipeline_dir = str(pipeline_working_dir)
    filenames = input_parms.get("timechunk_filename", [])
    starttimes = input_parms.get("starttime", [])
    ntimes = input_parms.get("ntimes", [])

    if calibration_kind == "dd_screen":
        output_h5parms = input_parms.get("output_idgcal_h5parm", [])
        solint_fast = input_parms.get("solint_solve1_timestep", [])
        scatter_inputs = [filenames, starttimes, ntimes, output_h5parms, solint_fast]
        has_slow_gain_solve = bool(input_parms.get("has_slow_gain_solve", False))
        solint_slow = input_parms.get("solint_slow_timestep", [])
        if has_slow_gain_solve:
            scatter_inputs.append(solint_slow)
        if not all(isinstance(value, list) for value in scatter_inputs):
            raise ValueError("Screen-generation scatter inputs must be lists")
        chunk_count = len(output_h5parms)
        if any(len(value) != chunk_count for value in scatter_inputs):
            raise ValueError("Screen-generation scatter inputs must have the same length")

        combined = validate_basename(input_parms.get("combined_h5parms"), "combined_h5parms")
        chunks: list[CalibrateChunkPayload] = []
        for index in range(chunk_count):
            h5parm = validate_basename(
                _scatter_value(output_h5parms, index, "output_idgcal_h5parm"),
                f"output_idgcal_h5parm[{index}]",
            )
            chunk = {
                "msin": directory_record_path(filenames[index]),
                "starttime": str(starttimes[index]),
                "ntimes": int(ntimes[index]),
                "output_h5parm": h5parm,
                "output_h5parm_path": os.path.join(pipeline_dir, h5parm),
                "solint_fast": int(_scatter_value(solint_fast, index, "solint_solve1_timestep")),
            }
            if has_slow_gain_solve:
                chunk["solint_slow"] = int(
                    _scatter_value(solint_slow, index, "solint_slow_timestep")
                )
            chunks.append(chunk)

        payload: CalibratePayload = {
            "mode": mode,
            "use_array_beam": bool(input_parms.get("use_array_beam", True)),
            "calibration_kind": calibration_kind,
            "pipeline_working_dir": pipeline_dir,
            "image_based_predict": True,
            "wsclean_predict": False,
            "image_predict": _image_predict_payload_from_inputs(input_parms, pipeline_dir),
            "max_threads": int(input_parms["max_threads"]),
            "solverlbfgs_iter": int(input_parms["solverlbfgs_iter"]),
            "idgcal_antennaconstraint": str(input_parms["idgcal_antennaconstraint"]),
            "has_slow_gain_solve": has_slow_gain_solve,
            "combined_h5parm": {
                "filename": combined,
                "path": os.path.join(pipeline_dir, combined),
            },
            "chunks": chunks,
        }
        assert_serializable_payload(payload)
        return payload

    solve_slots = _solve_slots_for_kind(calibration_kind, input_parms)
    solve_types = {slot: _solve_type_from_slot(input_parms, slot) for slot in solve_slots}
    phase_solve_count = sum(
        solve_type in {"fast_phase", "medium_phase"} for solve_type in solve_types.values()
    )
    slow_solve_count = sum(solve_type == "slow_gains" for solve_type in solve_types.values())
    first_solve_slot = solve_slots[0]
    first_output_key = f"output_solve{first_solve_slot}_h5parm"
    first_output_h5parms = input_parms.get(first_output_key, [])
    scatter_inputs = [filenames, starttimes, ntimes, first_output_h5parms]
    for slot in solve_slots:
        if slot != first_solve_slot:
            scatter_inputs.append(input_parms.get(f"output_solve{slot}_h5parm", []))
    if not all(isinstance(value, list) for value in scatter_inputs):
        raise ValueError("Calibration scatter inputs must be lists")
    chunk_count = len(first_output_h5parms)
    if any(len(value) != chunk_count for value in scatter_inputs):
        raise ValueError("Calibration scatter inputs must have the same length")

    collected_h5parms = {}
    for slot in solve_slots:
        collected = validate_basename(
            input_parms.get(f"collected_solve{slot}_h5parm"),
            f"collected_solve{slot}_h5parm",
        )
        collected_h5parms[f"solve{slot}"] = {
            "filename": collected,
            "path": os.path.join(pipeline_dir, collected),
        }
    combined_h5parm = None
    if calibration_kind == "di_scalar_phase":
        combined = validate_basename(
            input_parms.get(_phase_combination_input_key(2)),
            _phase_combination_input_key(2),
        )
        combined_h5parm = {"filename": combined, "path": os.path.join(pipeline_dir, combined)}

    combined_h5parms = {}
    for phase_index in range(2, phase_solve_count + 1):
        input_key = _phase_combination_input_key(phase_index)
        combined = validate_basename(
            input_parms.get(input_key),
            input_key,
        )
        combined_h5parms[_phase_combination_key(phase_index)] = {
            "filename": combined,
            "path": os.path.join(pipeline_dir, combined),
        }
    if (
        (phase_solve_count >= 1 and slow_solve_count > 0)
        or phase_solve_count >= 4
        or calibration_kind in {"dd_phase_slow", "di_phase_slow"}
    ):
        combined = validate_basename(
            input_parms.get("combined_h5parms"),
            "combined_h5parms",
        )
        combined_h5parms["final"] = {
            "filename": combined,
            "path": os.path.join(pipeline_dir, combined),
        }

    modeldatacolumn = input_parms.get("modeldatacolumn")
    if modeldatacolumn is not None and (
        not isinstance(modeldatacolumn, str) or not modeldatacolumn
    ):
        raise ValueError("modeldatacolumn must be a non-empty string or None")

    chunks: list[CalibrateChunkPayload] = []
    uses_averaging = "avg" in dp3_steps
    for index in range(chunk_count):
        averaging_steps = {"average_timestep": 1, "average_freqstep": 1}
        if uses_averaging:
            averaging_steps = {
                key: int(_scatter_value(input_parms[key], index, key)) for key in averaging_steps
            }
        chunk_payload = partial(
            _chunk_payload,
            input_parms,
            pipeline_dir,
            solve_slots,
            index,
            averaging_steps=averaging_steps if uses_averaging else None,
            image_based_predict=image_based_predict,
            wsclean_predict=wsclean_predict,
        )
        channel_step = int(
            _optional_scatter_value(input_parms, "calibration_channel_step", index) or 1
        )
        chunk = chunk_payload(
            channel_step=channel_step, first_channel=thinned_first_channel(channel_step)
        )
        channel_sets = int(
            _optional_scatter_value(input_parms, "calibration_channel_sets", index) or 1
        )
        channel_blocks = _optional_scatter_value(input_parms, "calibration_channel_blocks", index)
        if channel_blocks:
            # Block k solves a range of the averaged channels, its own and a margin
            # on each side, into h5parms of its own, and the solutions of its own
            # channels are joined into those of the chunk
            chunk["channel_sets"] = [
                chunk_payload(
                    first_channel=first,
                    channel_count=count,
                    kept_channels=[kept_first, kept_stop],
                    band_channels=channel_blocks[-1][3],
                    set_index=set_index,
                )
                for set_index, (first, count, kept_first, kept_stop) in enumerate(channel_blocks)
            ]
        elif channel_sets > 1:
            # Set s solves channels s, s + S, s + 2S, ... of the averaged data into
            # h5parms of its own, which are merged into those of the chunk
            chunk["channel_sets"] = [
                chunk_payload(
                    channel_step=channel_sets, first_channel=set_index, set_index=set_index
                )
                for set_index in range(channel_sets)
            ]
        chunks.append(chunk)

    payload: CalibratePayload = {
        "mode": mode,
        "use_array_beam": bool(input_parms.get("use_array_beam", True)),
        "calibration_kind": calibration_kind,
        "pipeline_working_dir": pipeline_dir,
        "data_colname": str(input_parms["data_colname"]),
        "modeldatacolumn": modeldatacolumn,
        "dp3_steps": str(input_parms["dp3_steps"]),
        "image_based_predict": image_based_predict,
        "wsclean_predict": wsclean_predict,
        "image_predict": _image_predict_payload_from_inputs(input_parms, pipeline_dir),
        **_solver_payload_from_inputs(input_parms),
        "collected_h5parms": collected_h5parms,
        "combined_h5parm": combined_h5parm,
        "combined_h5parms": combined_h5parms,
        "calibrator_patch_names": [
            str(name) for name in input_parms.get("calibrator_patch_names", [])
        ],
        "calibrator_fluxes": [float(flux) for flux in input_parms.get("calibrator_fluxes", [])],
        "chunks": chunks,
    }
    if "smoothnessconstraint_fulljones" in input_parms:
        payload["smoothnessconstraint_fulljones"] = float(
            input_parms["smoothnessconstraint_fulljones"]
        )
    payload.update(
        {
            "applycal_steps": input_parms.get("applycal_steps"),
            "applycal_h5parm": optional_file_path(
                input_parms.get("applycal_h5parm"), "applycal_h5parm"
            ),
            "fulljones_h5parm": optional_file_path(
                input_parms.get("fulljones_h5parm"), "fulljones_h5parm"
            ),
            "normalize_h5parm": optional_file_path(
                input_parms.get("normalize_h5parm"), "normalize_h5parm"
            ),
            "bda_timebase": input_parms.get("bda_timebase"),
            "bda_frequencybase": input_parms.get("bda_frequencybase"),
            "onebeamperpatch": input_parms.get("onebeamperpatch"),
            "parallelbaselines": input_parms.get("parallelbaselines"),
            "sagecalpredict": input_parms.get("sagecalpredict"),
            "sourcedb": optional_file_path(
                input_parms.get("calibration_skymodel_file"), "calibration_skymodel_file"
            ),
            "directions": None
            if input_parms.get("solve_directions") is None
            else [str(direction) for direction in input_parms["solve_directions"]],
            "has_slow_gain_solve": any(
                solve_type == "slow_gains" for solve_type in solve_types.values()
            ),
            "solution_combine_mode": input_parms.get("solution_combine_mode"),
            "max_normalization_delta": input_parms.get("max_normalization_delta"),
            "scale_normalization_delta": input_parms.get("scale_normalization_delta"),
            "phase_center_ra": input_parms.get("phase_center_ra"),
            "phase_center_dec": input_parms.get("phase_center_dec"),
        }
    )
    assert_serializable_payload(payload)
    return payload


def _chunk_payload(
    input_parms: Mapping[str, object],
    pipeline_dir: str,
    solve_slots: list[int],
    index: int,
    *,
    averaging_steps: Optional[Mapping[str, int]],
    image_based_predict: bool,
    wsclean_predict: bool,
    channel_step: int = 1,
    first_channel: int = 0,
    channel_count: int = 0,
    kept_channels: Optional[list[int]] = None,
    band_channels: int = 0,
    set_index: Optional[int] = None,
) -> CalibrateChunkPayload:
    """
    Return the payload of one time chunk, or of one channel set of it.

    The solves use one of every channel_step averaged channels, starting at
    first_channel, or, given a channel_count, the range of that many averaged
    channels from first_channel on, keeping the solutions of the kept_channels
    [first, stop) of the band_channels. A channel set (set_index) writes h5parms of
    its own.
    """
    first_solve_slot = solve_slots[0]
    last_solve_slot = solve_slots[-1]
    chunk_solve_slots: list[CalibrateSolveSlotPayload] = []
    for slot in solve_slots:
        # Each solve reuses the model kept, and so corrected, by the solve
        # before it. With image-based prediction the model is made before
        # the first solve, which then reuses it as well. The WSClean model
        # columns are named only once they are predicted, so their reuse
        # is set when the chunk command is built. Keeping the model costs
        # DDECal a copy of it, so the last solve does not keep it.
        keepmodel = "True" if slot != last_solve_slot else None
        reusemodel = None
        if image_based_predict:
            reusemodel = "[predict.*]"
        elif slot != first_solve_slot and not wsclean_predict:
            reusemodel = f"[solve{first_solve_slot}.*]"
        chunk_solve_slots.append(
            _solve_slot_from_inputs(
                input_parms,
                pipeline_dir,
                slot=slot,
                index=index,
                keepmodel=keepmodel,
                reusemodel=reusemodel,
                channel_step=channel_step,
                set_index=set_index,
                **(averaging_steps or {}),
            )
        )
    chunk = {
        "msin": directory_record_path(input_parms["timechunk_filename"][index]),
        "starttime": str(input_parms["starttime"][index]),
        "ntimes": int(input_parms["ntimes"][index]),
        "output_h5parm": chunk_solve_slots[0]["h5parm"],
        "output_h5parm_path": chunk_solve_slots[0]["h5parm_path"],
        "solve1_solint": chunk_solve_slots[0]["solint"],
        "solve1_nchan": chunk_solve_slots[0]["nchan"],
        "solve_slots": chunk_solve_slots,
    }
    if averaging_steps is not None:
        chunk.update(averaging_steps)
    if channel_step > 1:
        chunk["channel_step"] = channel_step
        chunk["first_channel"] = first_channel
        chunk["channel_spacing"] = float(
            _scatter_value(
                input_parms["calibration_channel_spacing"], index, "calibration_channel_spacing"
            )
        )
    if channel_count:
        chunk["first_channel"] = first_channel
        chunk["channel_count"] = channel_count
        chunk["kept_channels"] = [int(channel) for channel in kept_channels]
    if "bda_maxinterval" in input_parms:
        chunk["bda_maxinterval"] = _scatter_value(
            input_parms["bda_maxinterval"], index, "bda_maxinterval"
        )
    if "bda_minchannels" in input_parms:
        minchannels = _scatter_value(input_parms["bda_minchannels"], index, "bda_minchannels")
        if channel_count and minchannels is not None:
            # A block gets its share of the minimum number of BDA channels of the
            # band, so that it is averaged as finely as the band would be
            minchannels = math.ceil(int(minchannels) * channel_count / band_channels)
        chunk["bda_minchannels"] = minchannels
    return chunk


def _plain_payload_value(value: object) -> object:
    """Convert array-like scatter values to plain Python containers."""
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        return _plain_payload_value(value.tolist())
    if isinstance(value, tuple):
        return [_plain_payload_value(item) for item in value]
    if isinstance(value, list):
        return [_plain_payload_value(item) for item in value]
    return value


def _scatter_value(value: object, index: int, name: str) -> object:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list")
    if index >= len(value):
        raise ValueError(f"{name} must have at least {index + 1} entries")
    return _plain_payload_value(value[index])


def _optional_scatter_value(input_parms: Mapping[str, object], name: str, index: int) -> object:
    if name not in input_parms:
        return None
    return _scatter_value(input_parms[name], index, name)


def _active_solve_steps(input_parms: Mapping[str, object]) -> list[str]:
    return [step for step in parse_steps(input_parms.get("dp3_steps")) if step.startswith("solve")]


def _first_solve_output(input_parms: Mapping[str, object], slot: int) -> str:
    outputs = input_parms.get(f"output_solve{slot}_h5parm", [])
    return str(outputs[0]) if isinstance(outputs, list) and outputs else ""


def _solve_type_from_slot(input_parms: Mapping[str, object], slot: int) -> str:
    explicit_type = input_parms.get(f"solve{slot}_type")
    if explicit_type is None:
        return "unsupported"

    solve_type = str(explicit_type)
    metadata = CALIBRATION_SOLVE_METADATA.get(solve_type)
    if metadata is None:
        return "unsupported"
    if str(input_parms.get(f"solve{slot}_mode")) != metadata.dp3_mode:
        return "unsupported"

    solution_label = input_parms.get(f"solve{slot}_solution_label")
    if (
        solution_label is None
        or str(solution_label) not in SOLUTION_LABELS_BY_SOLVE_TYPE[solve_type]
    ):
        return "unsupported"
    return solve_type


def _solve_label_from_slot(input_parms: Mapping[str, object], slot: int) -> str:
    label = input_parms.get(f"solve{slot}_solution_label")
    if label is None:
        raise ValueError(f"solve{slot}_solution_label is required")
    return str(label)


def _medium_index_from_slot(input_parms: Mapping[str, object], slot: int) -> Optional[int]:
    medium_index = input_parms.get(f"solve{slot}_medium_index")
    if medium_index is None:
        return None
    return int(medium_index)


def _phase_combination_key(phase_index: int) -> str:
    """Return the payload key for combining phase solves up to this 1-based index."""
    return "phase_" + "_".join(str(index) for index in range(1, phase_index + 1))


def _phase_combination_input_key(phase_index: int) -> str:
    if phase_index == 2:
        return "combined_phase_1_2_h5parm"
    if phase_index == 3:
        return "combined_phase_1_2_3_h5parm"
    raise ValueError(f"Unsupported phase-combination index: {phase_index}")


def _active_solve_types(input_parms: Mapping[str, object]) -> list[str]:
    return [
        _solve_type_from_slot(input_parms, int(step.removeprefix("solve")))
        for step in _active_solve_steps(input_parms)
    ]


def _unsupported_solve_slot_message(
    mode: str,
    active_solves: list[str],
    solve_types: list[str],
    input_parms: Mapping[str, object],
) -> str:
    unsupported_slots = []
    for step, solve_type in zip(active_solves, solve_types):
        if solve_type != "unsupported":
            continue
        slot = int(step.removeprefix("solve"))
        unsupported_slots.append(
            f"{step} type={input_parms.get(f'solve{slot}_type')!r} "
            f"mode={input_parms.get(f'solve{slot}_mode')!r} "
            f"output={_first_solve_output(input_parms, slot)!r}"
        )

    return f"Unsupported {mode.upper()} calibration solve slot(s): " + "; ".join(unsupported_slots)


def _uses_image_based_predict(steps: list[str]) -> bool:
    return "predict" in steps or "applybeam" in steps


def _uses_wsclean_predict(input_parms: Mapping[str, object]) -> bool:
    return bool(input_parms.get("use_wsclean_predict", False))


def _validate_applycal_inputs(
    mode: str,
    steps: list[str],
    input_parms: Mapping[str, object],
) -> None:
    if "applycal" not in steps:
        return
    label = mode.upper()

    applycal_steps_record = input_parms.get("applycal_steps")
    if applycal_steps_record is None:
        raise ValueError(f"{label} pre-application requires applycal_steps")

    applycal_steps = parse_steps(applycal_steps_record)
    if not applycal_steps:
        raise ValueError(f"{label} pre-application requires applycal_steps")

    supported_steps = SUPPORTED_DD_PREAPPLY_STEPS if mode == "dd" else SUPPORTED_DI_PREAPPLY_STEPS
    unsupported_steps = [step for step in applycal_steps if step not in supported_steps]
    if unsupported_steps:
        raise ValueError(
            f"Unsupported {label} pre-apply step(s): " + ",".join(sorted(unsupported_steps))
        )

    missing_inputs = []
    if (
        any(step in {"fastphase", "slowgain"} for step in applycal_steps)
        and input_parms.get("applycal_h5parm") is None
    ):
        missing_inputs.append("applycal_h5parm")
    if "fulljones" in applycal_steps and input_parms.get("fulljones_h5parm") is None:
        missing_inputs.append("fulljones_h5parm")
    if "normalization" in applycal_steps and input_parms.get("normalize_h5parm") is None:
        missing_inputs.append("normalize_h5parm")

    if missing_inputs:
        raise ValueError(f"{label} pre-application requires " + ", ".join(missing_inputs))


def _validate_image_predict_inputs(
    mode: str,
    steps: list[str],
    input_parms: Mapping[str, object],
) -> None:
    uses_dp3_image_predict = _uses_image_based_predict(steps)
    uses_wsclean_predict = _uses_wsclean_predict(input_parms)
    if not (uses_dp3_image_predict or uses_wsclean_predict):
        return
    if mode != "dd":
        raise ValueError("Image-based prediction is only supported for DD calibration")
    # WSClean applies the beam itself when it predicts the model columns, so the
    # WSClean path has neither step. On the DP3 path, WSClean only draws the model
    # images, without the beam, and the predict step does not apply it either
    if uses_dp3_image_predict and ("predict" not in steps or "applybeam" not in steps):
        raise ValueError("DD DP3 image-based prediction requires predict and applybeam steps")
    if uses_wsclean_predict and "avg" in steps:
        # The DP3 averager does not average the extra data columns that hold
        # the WSClean model, so they would no longer match the averaged data.
        raise ValueError("DD WSClean prediction does not support the avg step")
    if "bdaavg" in steps and _uses_dd_intervals(steps, input_parms):
        # DDECal refuses to apply solutions with direction-dependent intervals to
        # the model that it keeps for the next solve, but BDA DDECal applies the
        # wrong ones without an error
        raise ValueError(
            "DD image-based prediction with BDA does not support direction-dependent "
            "solution intervals"
        )

    required = [
        "calibration_skymodel_file",
        "model_image_root",
        "model_image_ra_dec",
        "model_image_imsize",
        "model_image_cellsize",
        "model_image_frequency_bandwidth",
        "num_spectral_terms",
        "ra_mid",
        "dec_mid",
        "facet_region_width_ra",
        "facet_region_width_dec",
        "facet_region_file",
    ]
    missing = [name for name in required if input_parms.get(name) is None]
    if missing:
        raise ValueError("DD image-based prediction requires " + ", ".join(missing))


def _uses_dd_intervals(steps: list[str], input_parms: Mapping[str, object]) -> bool:
    """Return whether a solve has more than one solution interval for a direction."""
    for step in steps:
        if not step.startswith("solve"):
            continue
        values = input_parms.get(f"{step}_solutions_per_direction") or []
        for chunk_values in values:
            if chunk_values is None:
                continue
            if not isinstance(chunk_values, (list, tuple)):
                chunk_values = [chunk_values]
            if any(int(value) > 1 for value in chunk_values):
                return True
    return False


def _validate_screen_inputs(mode: str, input_parms: Mapping[str, object]) -> None:
    if not input_parms.get("generate_screens"):
        return
    if mode != "dd":
        raise ValueError("Screen generation is only supported for DD calibration")

    required = [
        "calibration_skymodel_file",
        "model_image_root",
        "model_image_ra_dec",
        "model_image_imsize",
        "model_image_cellsize",
        "model_image_frequency_bandwidth",
        "num_spectral_terms",
        "ra_mid",
        "dec_mid",
        "facet_region_width_ra",
        "facet_region_width_dec",
        "facet_region_file",
        "output_idgcal_h5parm",
        "solint_solve1_timestep",
        "idgcal_antennaconstraint",
        "combined_h5parms",
    ]
    if input_parms.get("has_slow_gain_solve"):
        required.append("solint_slow_timestep")
    missing = [name for name in required if input_parms.get(name) is None]
    if missing:
        raise ValueError("Screen generation requires " + ", ".join(missing))


def _validate_slow_gain_processing_inputs(input_parms: Mapping[str, object]) -> None:
    required = [
        "max_normalization_delta",
        "scale_normalization_delta",
        "phase_center_ra",
        "phase_center_dec",
    ]
    missing = [name for name in required if input_parms.get(name) is None]
    if missing:
        raise ValueError("Slow-gain processing requires " + ", ".join(missing))


def _validate_fulljones_processing_inputs(input_parms: Mapping[str, object]) -> None:
    required = ["max_normalization_delta"]
    missing = [name for name in required if input_parms.get(name) is None]
    if missing:
        raise ValueError("Full-Jones gain processing requires " + ", ".join(missing))


def _validate_channel_step_inputs(
    mode: str,
    steps: list[str],
    input_parms: Mapping[str, object],
) -> None:
    reductions = [
        *(input_parms.get("calibration_channel_step") or []),
        *(input_parms.get("calibration_channel_sets") or []),
    ]
    if all(int(reduction) == 1 for reduction in reductions):
        return
    # The DI solves read model data predicted for all channels, and screens and
    # image-based prediction have not been tested on thinned data
    if mode != "dd":
        raise ValueError("Only DD calibration can use a channel step or channel sets")
    if (
        input_parms.get("generate_screens")
        or _uses_image_based_predict(steps)
        or _uses_wsclean_predict(input_parms)
    ):
        raise ValueError(
            "A channel step or channel sets are not supported with screens or image-based "
            "prediction"
        )


def _supported_calibration_kind(mode: str, input_parms: Mapping[str, object]) -> str:
    steps = parse_steps(input_parms.get("dp3_steps"))
    _validate_channel_step_inputs(mode, steps, input_parms)
    _validate_screen_inputs(mode, input_parms)
    if input_parms.get("generate_screens"):
        return "dd_screen"
    _validate_applycal_inputs(mode, steps, input_parms)
    _validate_image_predict_inputs(mode, steps, input_parms)

    active_solves = [step for step in steps if step.startswith("solve")]
    if not active_solves:
        raise ValueError("Calibration requires at least one solve step")

    solve_types = _active_solve_types(input_parms)
    if "unsupported" in solve_types:
        raise ValueError(
            _unsupported_solve_slot_message(mode, active_solves, solve_types, input_parms)
        )
    if solve_types.count("slow_gains") > 1:
        raise ValueError("A calibration cycle can contain at most one slow_gains solve")
    if "slow_gains" in solve_types:
        _validate_slow_gain_processing_inputs(input_parms)
    if "full_jones" in solve_types:
        _validate_fulljones_processing_inputs(input_parms)

    if mode == "di":
        if solve_types == ["full_jones"]:
            return "di_fulljones"
        if solve_types == ["fast_phase"]:
            return "di_fast_phase"
        if solve_types == ["slow_gains"]:
            return "di_slow"
        if solve_types == ["fast_phase", "medium_phase"]:
            return "di_scalar_phase"
        if solve_types == ["fast_phase", "medium_phase", "slow_gains"]:
            return "di_phase_slow"
        return "di_calibration"

    if mode == "dd":
        if solve_types == ["fast_phase"]:
            return "dd_fast_phase"
        if solve_types == ["slow_gains"]:
            return "dd_slow"
        if solve_types == ["fast_phase", "medium_phase"]:
            return "dd_phase"
        if solve_types in (
            ["fast_phase", "medium_phase", "slow_gains"],
            ["fast_phase", "medium_phase", "slow_gains", "medium_phase"],
        ):
            return "dd_phase_slow"
        return "dd_calibration"

    raise ValueError("Only DI and DD calibration payloads are supported")


def _solve_slots_for_kind(calibration_kind: str, input_parms: Mapping[str, object]) -> list[int]:
    if calibration_kind == "dd_screen":
        return []
    return [int(step.removeprefix("solve")) for step in _active_solve_steps(input_parms)]


def _solver_payload_from_inputs(input_parms: Mapping[str, object]) -> dict:
    return {
        "max_threads": int(input_parms["max_threads"]),
        "solve_tasks": (
            None if input_parms.get("solve_tasks") is None else int(input_parms["solve_tasks"])
        ),
        "maxiter": int(input_parms["maxiter"]),
        "llssolver": str(input_parms["llssolver"]),
        "propagatesolutions": bool(input_parms["propagatesolutions"]),
        "solveralgorithm": str(input_parms["solveralgorithm"]),
        "solverlbfgs_dof": float(input_parms["solverlbfgs_dof"]),
        "solverlbfgs_iter": int(input_parms["solverlbfgs_iter"]),
        "solverlbfgs_minibatches": int(input_parms["solverlbfgs_minibatches"]),
        "stepsize": float(input_parms["stepsize"]),
        "stepsigma": float(input_parms["stepsigma"]),
        "tolerance": float(input_parms["tolerance"]),
        "uvlambdamin": float(input_parms["uvlambdamin"]),
        "correctfreqsmearing": bool(input_parms["correctfreqsmearing"]),
        "correcttimesmearing": bool(input_parms["correcttimesmearing"]),
    }


def _solve_slot_from_inputs(
    input_parms: Mapping[str, object],
    pipeline_dir: str,
    slot: int,
    index: int,
    keepmodel: Optional[str] = None,
    reusemodel: Optional[str] = None,
    average_timestep: int = 1,
    average_freqstep: int = 1,
    channel_step: int = 1,
    set_index: Optional[int] = None,
) -> CalibrateSolveSlotPayload:
    h5parm = validate_basename(
        _scatter_value(
            input_parms[f"output_solve{slot}_h5parm"], index, f"output_solve{slot}_h5parm"
        ),
        f"output_solve{slot}_h5parm[{index}]",
    )
    if set_index is not None:
        h5parm = channel_set_h5parm_name(h5parm, set_index)
    slot_record = {
        "slot": slot,
        "solve_type": _solve_type_from_slot(input_parms, slot),
        "solution_label": _solve_label_from_slot(input_parms, slot),
        "h5parm": h5parm,
        "h5parm_path": os.path.join(pipeline_dir, h5parm),
        "solint": _averaged_solution_interval(
            input_parms, f"solint_solve{slot}_timestep", index, average_timestep
        ),
        "mode": str(input_parms[f"solve{slot}_mode"]),
        "nchan": _averaged_solution_interval(
            input_parms, f"solint_solve{slot}_freqstep", index, average_freqstep, channel_step
        ),
        "solutions_per_direction": _optional_scatter_value(
            input_parms, f"solve{slot}_solutions_per_direction", index
        ),
        "smoothness_dd_factors": _optional_scatter_value(
            input_parms, f"solve{slot}_smoothness_dd_factors", index
        ),
        "smoothnessconstraint": input_parms.get(f"solve{slot}_smoothnessconstraint"),
        "smoothnessreffrequency": _optional_scatter_value(
            input_parms, f"solve{slot}_smoothnessreffrequency", index
        ),
        "smoothnessrefdistance": input_parms.get(f"solve{slot}_smoothnessrefdistance"),
        "antennaconstraint": input_parms.get(f"solve{slot}_antennaconstraint"),
        "keepmodel": keepmodel,
        "reusemodel": reusemodel,
    }
    medium_index = _medium_index_from_slot(input_parms, slot)
    if medium_index is not None:
        slot_record["medium_index"] = medium_index
    datause_key = f"solve{slot}_datause"
    if datause_key in input_parms:
        slot_record["datause"] = input_parms.get(datause_key)
    initial_h5parm_key = f"solve{slot}_initialsolutions_h5parm"
    if initial_h5parm_key in input_parms:
        slot_record["initialsolutions_h5parm"] = optional_file_path(
            input_parms.get(initial_h5parm_key), initial_h5parm_key
        )
    return slot_record


def _averaged_solution_interval(
    input_parms: Mapping[str, object],
    name: str,
    index: int,
    average_step: int,
    channel_step: int = 1,
) -> int:
    """
    Return a solution interval in averaged time slots or channels.

    The operation inputs count solution intervals in samples of the input data,
    but DP3 counts them in samples of the data that reach the solve, so after an
    averaging step they are smaller by the averaging step, and after thinning
    to every Nth channel by the channel step N as well.
    """
    solution_interval = int(_scatter_value(input_parms[name], index, name))
    if solution_interval % (average_step * channel_step):
        channel_step_text = f" times the channel step {channel_step}" if channel_step > 1 else ""
        raise ValueError(
            f"{name}[{index}] = {solution_interval} is not a multiple of the "
            f"averaging step {average_step}{channel_step_text}"
        )
    return solution_interval // (average_step * channel_step)


def _image_predict_payload_from_inputs(
    input_parms: Mapping[str, object],
    pipeline_dir: str,
) -> Optional[CalibrateImagePredictPayload]:
    steps = parse_steps(input_parms.get("dp3_steps"))
    if (
        not input_parms.get("generate_screens")
        and not _uses_image_based_predict(steps)
        and not _uses_wsclean_predict(input_parms)
    ):
        return None

    model_root = validate_basename(input_parms.get("model_image_root"), "model_image_root")
    numterms = int(input_parms["num_spectral_terms"])
    if numterms < 1:
        raise ValueError("num_spectral_terms must be at least 1")
    max_predict_bandwidth_hz = float(
        input_parms.get("wsclean_predict_bw", DEFAULT_WSCLEAN_PREDICT_BANDWIDTH_HZ)
    )
    if max_predict_bandwidth_hz <= 0:
        raise ValueError("wsclean_predict_bw must be greater than zero")

    region_key = (
        "predict_facet_region_file"
        if _uses_wsclean_predict(input_parms)
        and input_parms.get("predict_facet_region_file") is not None
        else "facet_region_file"
    )
    region_filename = validate_basename(input_parms.get(region_key), region_key)
    image_predict: CalibrateImagePredictPayload = {
        "skymodel": optional_file_path(
            input_parms.get("calibration_skymodel_file"), "calibration_skymodel_file"
        ),
        "model_image_root": model_root,
        "model_image_ra_dec": [
            str(value)
            for value in validate_required_list(
                input_parms.get("model_image_ra_dec"), "model_image_ra_dec", length=2
            )
        ],
        "model_image_imsize": [
            int(value)
            for value in validate_required_list(
                input_parms.get("model_image_imsize"), "model_image_imsize", length=2
            )
        ],
        "model_image_cellsize": input_parms["model_image_cellsize"],
        "model_image_frequency_bandwidth": list(
            validate_required_list(
                input_parms.get("model_image_frequency_bandwidth"),
                "model_image_frequency_bandwidth",
                length=2,
            )
        ),
        "max_predict_bandwidth_hz": max_predict_bandwidth_hz,
        "num_spectral_terms": numterms,
        "model_images": [
            os.path.join(pipeline_dir, f"{model_root}-term-{index}.fits")
            for index in range(numterms)
        ],
        "ra_mid": input_parms["ra_mid"],
        "dec_mid": input_parms["dec_mid"],
        "facet_region_width_ra": input_parms["facet_region_width_ra"],
        "facet_region_width_dec": input_parms["facet_region_width_dec"],
        "facet_region_file": region_filename,
        "facet_region_path": os.path.join(pipeline_dir, region_filename),
    }
    if _uses_wsclean_predict(input_parms):
        image_predict["predict_beam_interval_s"] = wsclean_predict_beam_interval(
            input_parms.get(
                "wsclean_predict_beam_interval", DEFAULT_WSCLEAN_PREDICT_BEAM_INTERVAL_S
            )
        )
    return image_predict
