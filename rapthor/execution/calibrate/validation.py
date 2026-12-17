"""Payload validators for calibration execution."""

import math
from typing import Mapping

from rapthor.execution.calibrate.payloads import (
    CalibrateChunkPayload,
    CalibrateImagePredictPayload,
    CalibratePayload,
    CalibrateSolveSlotPayload,
)
from rapthor.execution.payloads import (
    optional_file_path,
    validate_basename,
    validate_int_list,
    validate_string_list,
)


def validate_calibrate_payload(payload: Mapping[str, object]) -> CalibratePayload:
    """Validate an incoming Calibrate flow payload and return its typed shape."""
    mode = str(payload["mode"])
    if mode not in {"di", "dd"}:
        raise ValueError("mode must be 'di' or 'dd'")
    calibration_kind = str(payload["calibration_kind"])
    supported_kinds = {
        "di_fast_phase",
        "di_calibration",
        "di_fulljones",
        "di_phase_slow",
        "di_scalar_phase",
        "di_slow",
        "dd_fast_phase",
        "dd_calibration",
        "dd_phase",
        "dd_phase_slow",
        "dd_screen",
        "dd_slow",
    }
    if calibration_kind not in supported_kinds:
        raise ValueError("Unsupported calibration kind")
    _ = str(payload["pipeline_working_dir"])
    raw_chunks = payload.get("chunks", [])
    if not isinstance(raw_chunks, list) or not raw_chunks:
        raise ValueError("chunks must be a non-empty list")
    if payload.get("solve_tasks") is not None and int(payload["solve_tasks"]) < 1:
        raise ValueError("solve_tasks must be at least 1")
    for index, chunk in enumerate(raw_chunks):
        if not isinstance(chunk, Mapping):
            raise ValueError(f"chunks[{index}] must be a mapping")
        _validate_calibrate_chunk(chunk, f"chunks[{index}]", screen=calibration_kind == "dd_screen")
    if payload.get("image_based_predict") or payload.get("wsclean_predict"):
        _validate_calibrate_image_predict(payload.get("image_predict"))
    return payload


def _validate_calibrate_solve_slot(
    solve_slot: Mapping[str, object],
    name: str,
) -> CalibrateSolveSlotPayload:
    """Validate one DP3 solve slot inside a calibration chunk payload."""
    _ = int(solve_slot["slot"])
    _ = str(solve_slot["solve_type"])
    _ = str(solve_slot["solution_label"])
    if solve_slot.get("medium_index") is not None:
        _ = int(solve_slot["medium_index"])
    validate_basename(solve_slot["h5parm"], f"{name}.h5parm")
    _ = str(solve_slot["h5parm_path"])
    _ = int(solve_slot["solint"])
    _ = str(solve_slot["mode"])
    _ = int(solve_slot["nchan"])
    for list_key in ("solutions_per_direction", "smoothness_dd_factors"):
        value = solve_slot.get(list_key)
        if value is not None and not isinstance(value, list):
            raise ValueError(f"{name}.{list_key} must be a list")
    return solve_slot


def _validate_calibrate_chunk(
    chunk: Mapping[str, object],
    name: str,
    *,
    screen: bool,
) -> CalibrateChunkPayload:
    """Validate one time-chunk payload for scalar or screen calibration."""
    _ = str(chunk["msin"])
    _ = str(chunk["starttime"])
    _ = int(chunk["ntimes"])
    validate_basename(chunk["output_h5parm"], f"{name}.output_h5parm")
    _ = str(chunk["output_h5parm_path"])
    if screen:
        _ = int(chunk["solint_fast"])
        if "solint_slow" in chunk:
            _ = int(chunk["solint_slow"])
        return chunk

    for key in ("average_timestep", "average_freqstep", "channel_step", "channel_count"):
        if key in chunk and int(chunk[key]) < 1:
            raise ValueError(f"{name}.{key} must be at least 1")
    channel_step = int(chunk.get("channel_step", 1))
    first_channel = int(chunk.get("first_channel", 0))
    # A thinned chunk starts within its first channel step; a block of channels anywhere
    if first_channel < 0 or ("channel_count" not in chunk and first_channel >= channel_step):
        raise ValueError(f"{name}.first_channel must be at least 0 and below channel_step")
    if channel_step > 1 and "channel_count" in chunk:
        raise ValueError(f"{name} cannot both read a range of channels and thin them")
    # The spacing is negative when the channels are listed in decreasing frequency
    channel_spacing = float(chunk.get("channel_spacing", 0))
    if int(chunk.get("channel_step", 1)) > 1 and not (
        math.isfinite(channel_spacing) and channel_spacing != 0
    ):
        raise ValueError(f"{name}.channel_spacing must be a finite number other than 0")

    raw_solve_slots = chunk.get("solve_slots", [])
    if not isinstance(raw_solve_slots, list) or not raw_solve_slots:
        raise ValueError(f"{name}.solve_slots must be a non-empty list")
    for slot_index, solve_slot in enumerate(raw_solve_slots):
        if not isinstance(solve_slot, Mapping):
            raise ValueError(f"{name}.solve_slots[{slot_index}] must be a mapping")
        _validate_calibrate_solve_slot(solve_slot, f"{name}.solve_slots[{slot_index}]")
    if "channel_sets" in chunk:
        _validate_channel_sets(chunk, name)
    return chunk


def _validate_channel_sets(chunk: Mapping[str, object], name: str) -> None:
    """Validate the channel sets of a chunk: S complete chunks with the solves of the
    chunk, either set s solving every Sth channel from channel s, or consecutive
    blocks of channels."""
    channel_sets = chunk["channel_sets"]
    if not isinstance(channel_sets, list) or len(channel_sets) < 2:
        raise ValueError(f"{name}.channel_sets must be a list of at least 2 chunks")
    if int(chunk.get("channel_step", 1)) > 1:
        # A thinned chunk has too little signal to be split further
        raise ValueError(f"{name} is thinned, so it cannot be split into channel sets")
    slots = [slot["slot"] for slot in chunk["solve_slots"]]
    for set_index, set_chunk in enumerate(channel_sets):
        set_name = f"{name}.channel_sets[{set_index}]"
        if not isinstance(set_chunk, Mapping):
            raise ValueError(f"{set_name} must be a mapping")
        _validate_calibrate_chunk(set_chunk, set_name, screen=False)
        if [slot["slot"] for slot in set_chunk["solve_slots"]] != slots:
            raise ValueError(f"{set_name} must have the solve slots of {name}")
    if "channel_count" in channel_sets[0]:
        _validate_channel_blocks(chunk, name)
        return
    for set_index, set_chunk in enumerate(channel_sets):
        if (int(set_chunk.get("channel_step", 1)), int(set_chunk.get("first_channel", 0))) != (
            len(channel_sets),
            set_index,
        ):
            raise ValueError(
                f"{name}.channel_sets[{set_index}] must have channel_step {len(channel_sets)} "
                f"and first_channel {set_index}"
            )


def _validate_channel_blocks(chunk: Mapping[str, object], name: str) -> None:
    """Validate channel sets that are consecutive blocks: each reads channel_count
    channels from first_channel and keeps the solutions of kept_channels, a range of
    them. The kept ranges follow each other from channel 0 to the end of the channels
    read by the last block, and every boundary is a multiple of the solution intervals
    of all solves, as DDECal otherwise moves the edges of its intervals silently."""
    nchans = [int(slot["nchan"]) for slot in chunk["solve_slots"]]
    kept_stop = read_stop = 0
    for set_index, set_chunk in enumerate(chunk["channel_sets"]):
        set_name = f"{name}.channel_sets[{set_index}]"
        if "channel_count" not in set_chunk:
            raise ValueError(f"{set_name} must read a range of channels like the other sets")
        first_channel = int(set_chunk.get("first_channel", 0))
        read_stop = first_channel + int(set_chunk["channel_count"])
        kept = validate_int_list(set_chunk.get("kept_channels"), f"{set_name}.kept_channels", 2)
        if not first_channel <= kept[0] < kept[1] <= read_stop:
            raise ValueError(f"{set_name}.kept_channels must be a range of the channels read")
        if kept[0] != kept_stop:
            raise ValueError(
                f"{set_name}.kept_channels must start at channel {kept_stop}, where those "
                "of the set before end"
            )
        if any(
            channel % nchan for channel in (first_channel, read_stop, *kept) for nchan in nchans
        ):
            raise ValueError(
                f"{set_name} must read and keep whole solution intervals of {nchans} channels"
            )
        kept_stop = kept[1]
    if kept_stop != read_stop:
        raise ValueError(f"{name}.channel_sets must keep the channels up to the last one read")


def _validate_calibrate_image_predict(
    image_predict: object,
) -> CalibrateImagePredictPayload:
    """Validate image-prediction inputs used by image-based calibration solves."""
    if not isinstance(image_predict, Mapping):
        raise ValueError("image_predict must be a mapping")
    _ = optional_file_path(image_predict.get("skymodel"), "image_predict.skymodel")
    validate_basename(image_predict["model_image_root"], "image_predict.model_image_root")
    validate_string_list(
        image_predict.get("model_image_ra_dec"), "image_predict.model_image_ra_dec"
    )
    validate_int_list(
        image_predict.get("model_image_imsize"), "image_predict.model_image_imsize", length=2
    )
    validate_string_list(image_predict.get("model_images"), "image_predict.model_images")
    validate_basename(image_predict["facet_region_file"], "image_predict.facet_region_file")
    _ = str(image_predict["facet_region_path"])
    return image_predict
