"""Merge the calibration solutions of the channel sets of a time chunk.

A time chunk can be solved as S channel sets, each solved by its own DP3
process with the same chain of solves, and for every solve the h5parms of the
sets are merged into the one h5parm the unsplit chunk would write, so that
collection, processing and combining are unchanged.

Interleaved sets: set s holds the channels s, s + S, s + 2S, ... of the whole
band, as a thinned solve with a channel step of S. Its solutions are then moved
to the centres of the solution intervals of all channels (see
:func:`~rapthor.execution.calibrate.solves.run_calibrate_chunk`), so every set
has the solution intervals of the unsplit solve, at the same frequencies, and
the merge averages them. Each set corrects its model with its own earlier
solves, so the merge is exact only to first order. Amplitudes are not flagged
with the phases that lack a reference, as DP3 flags the data wherever an applied
phase is NaN anyway.

Consecutive blocks: block k holds a range of channels, its own and a margin on
each side for the smoothing of the solves, and keeps the solutions of its own.
The merge joins the kept solutions of the blocks along the frequency axis.
"""

import logging
import os
import shutil
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence

import h5py
import numpy as np
from losoto.h5parm import h5parm

from rapthor.execution.calibrate.payloads import CalibrateChunkPayload, CalibratePayload
from rapthor.execution.calibrate.solves import solve_output_records
from rapthor.lib.records import file_record_path, partial_product_path

log = logging.getLogger("rapthor:calibrate")

# DP3 writes these soltab types for the scalarphase and diagonal solves of
# Rapthor; their solutions are averaged as phases and as amplitudes.
MERGED_SOLTAB_TYPES = ("phase", "amplitude")
# Allowance (Hz) for rounding in the solution frequencies of the sets.
FREQUENCY_TOLERANCE = 1.0
# Smallest length of the weighted mean unit vector of the phases of a sample,
# below which the phases of the sets cancel out and the sample is flagged.
MIN_PHASE_RESULTANT = 1e-3
# Length of the mean unit vector below which the fraction of samples is logged,
# as the phases of the sets disagree strongly there. Two sets of equal weight
# have a mean of length cos(d / 2) when their phases differ by d, so 0.5 means
# 120 degrees. The value is a choice for the warning and does not flag anything.
LOW_PHASE_RESULTANT = 0.5
# The phase difference of two sets of equal weight at LOW_PHASE_RESULTANT
LOW_PHASE_DIFFERENCE_DEGREES = float(np.degrees(2.0 * np.arccos(LOW_PHASE_RESULTANT)))
# Largest number of solution values of each set that are merged at a time. The
# solutions are read in slabs of whole time slots, so that the memory used does
# not grow with the length of the observation.
MAX_SLAB_VALUES = 2**22
# The solset that DP3 writes the solutions of a solve into
SOLSET = "sol000"
MERGE_HISTORY = (
    "Merged from the channel sets {inputs}: phases referenced to a station solved in "
    "every contributing set{restored}, then averaged as unit vectors; amplitudes "
    "averaged geometrically; weighted by the solution weights"
)
POL_DIFFERENCE_HISTORY = ", the mean pol difference of that station restored"
JOIN_HISTORY = (
    "Joined from the channel blocks {inputs}: the solutions and weights of the "
    "solution intervals of the channels kept by each block"
)


@dataclass
class _Layout:
    """The type and axes of one soltab of one channel set."""

    soltype: str
    axes: dict[str, np.ndarray]


def channel_set_h5parm_name(name: str, set_index: int) -> str:
    """Return the name of the h5parm that channel set ``set_index`` writes for ``name``.

    For example, set 1 of ``fast_phase_0.h5parm`` writes ``fast_phase_0_set1.h5parm``.
    """
    root, extension = os.path.splitext(name)
    return f"{root}_set{set_index}{extension}"


def merge_channel_set_h5parms(
    inputs: Sequence[str],
    output: str,
    *,
    datause: Optional[str] = None,
    max_slab_values: int = MAX_SLAB_VALUES,
) -> None:
    """Average the h5parms that the channel sets of one solve wrote into ``output``.

    The sets must have the same soltabs, with the same axes and identical time,
    frequency (to within 1 Hz), station, direction and polarization values: their
    solutions must have been moved to the centres of the solution intervals of all
    channels first.

    Per soltab and sample, a solution counts with its weight unless it is
    flagged (weight 0), its value or weight is not finite, or it is an amplitude
    that is not positive. A set contributes to a polarization of a sample only
    where it has solutions in that polarization. Phases are referenced to a
    station solved in every contributing set, because DP3 leaves every set with
    its own phase offset common to all stations, separately for each
    polarization. They are averaged as unit vectors. Where the solves use the
    cross-hand data (``datause`` is ``full``), which constrain the difference
    between the polarizations, the reference is solved in every polarization and
    its mean difference over the sets solved in both polarizations is added
    back. Otherwise each polarization has its own arbitrary offset, so it is
    referenced to a station of its own and the difference is left at 0.
    Amplitudes are averaged geometrically, with the same weights.

    A merged solution is flagged where it is flagged in every set, where the
    sets with solutions there share no solved station to reference the phases
    to, and where the phases of the sets, or their polarization differences that
    are restored, cancel out.

    Parameters
    ----------
    inputs : list of str
        The h5parms of the sets, in set order
    output : str
        The merged h5parm, a copy of the first input with merged solutions
    datause : str, optional
        The DP3 ``datause`` of the solve; None for the DP3 default, ``full``
    max_slab_values : int, optional
        Largest number of solution values of each set merged at a time

    Raises
    ------
    ValueError
        If the sets cannot be merged, including full-Jones solutions, whose
        unitary ambiguity a plain average does not resolve
    """
    layouts = _read_set_layouts(inputs, output)
    for name in layouts[0]:
        _check_soltabs(name, [set_layouts[name] for set_layouts in layouts], inputs)

    restore_pol_difference = datause in (None, "full")
    shutil.copyfile(inputs[0], output)
    for name, layout in layouts[0].items():
        _merge_soltab(inputs, output, name, layout, restore_pol_difference, max_slab_values)
    _add_history(
        output,
        MERGE_HISTORY.format(
            inputs=", ".join(os.path.basename(path) for path in inputs),
            restored=POL_DIFFERENCE_HISTORY if restore_pol_difference else "",
        ),
    )


def concatenate_channel_block_h5parms(
    inputs: Sequence[str],
    channels: Sequence[tuple[int, int, Sequence[int]]],
    output: str,
    *,
    max_slab_values: int = MAX_SLAB_VALUES,
) -> None:
    """Join the h5parms that the channel blocks of one solve wrote into ``output``.

    Block k solved the ``channel_count`` channels from ``first_channel`` on and
    keeps the solutions of the kept channels ``[first, stop)`` of them, given by
    ``channels[k]`` as ``(first_channel, channel_count, kept_channels)``; the kept
    channels of the blocks follow each other over the band. Every soltab, of any
    type, is joined along its frequency axis from the solution intervals of the
    kept channels, values and weights alike, so a solution is flagged where its
    block flagged it.

    The blocks must have the same soltabs, with the same axes and identical
    values of all but the frequency axis, and the kept solution frequencies must
    follow each other at the spacing of the solution intervals (to within 1 Hz).

    Parameters
    ----------
    inputs : list of str
        The h5parms of the blocks, in block order
    channels : list of tuple
        The channels read and kept by each block, in averaged channels
    output : str
        The joined h5parm, a copy of the first input with joined solutions
    max_slab_values : int, optional
        Largest number of solution values written at a time

    Raises
    ------
    ValueError
        If the blocks cannot be joined
    """
    layouts = _read_set_layouts(inputs, output)
    kept = {}
    for name in layouts[0]:
        soltab_layouts = [set_layouts[name] for set_layouts in layouts]
        _check_axes(name, soltab_layouts, inputs)
        kept[name] = [
            _kept_intervals(len(layout.axes["freq"]), selection, name, path)
            for layout, selection, path in zip(soltab_layouts, channels, inputs, strict=True)
        ]
        frequencies = np.concatenate(
            [
                layout.axes["freq"][intervals]
                for layout, intervals in zip(soltab_layouts, kept[name])
            ]
        )
        # A gap or an overlap between the kept intervals of two blocks breaks the
        # even spacing of the solution frequencies (upwards or downwards)
        steps = np.diff(frequencies)
        if len(steps) and (
            abs(steps[0]) <= FREQUENCY_TOLERANCE
            or np.any(np.abs(steps - steps[0]) > FREQUENCY_TOLERANCE)
        ):
            raise ValueError(
                f"The kept solution frequencies of soltab {name} do not follow each other "
                f"evenly across the channel blocks: {frequencies.tolist()}"
            )

    shutil.copyfile(inputs[0], output)
    for name, layout in layouts[0].items():
        _concatenate_soltab(inputs, output, name, layout, kept[name], max_slab_values)
    _add_history(
        output, JOIN_HISTORY.format(inputs=", ".join(os.path.basename(path) for path in inputs))
    )


def merge_chunk_channel_sets(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
    set_records: Sequence[Mapping[str, dict]],
) -> dict:
    """Merge the h5parms of every solve of a chunk solved as channel sets.

    ``set_records`` holds, in set order, the records that each set returned
    from :func:`~rapthor.execution.calibrate.solves.run_calibrate_chunk`. The merged
    h5parms get the names of the solve slots of ``chunk``, and the records
    returned have the same form as those of an unsplit chunk.
    """
    channel_sets = chunk["channel_sets"]
    for slot in chunk["solve_slots"]:
        key = f"solve{slot['slot']}"
        inputs = [file_record_path(records[key]) for records in set_records]
        output = str(slot["h5parm_path"])
        # The merged h5parm gets its name only once complete, so that a stopped
        # merge leaves nothing that looks like a solve output.
        if "channel_count" in channel_sets[0]:
            concatenate_channel_block_h5parms(
                inputs,
                [
                    (int(s["first_channel"]), int(s["channel_count"]), s["kept_channels"])
                    for s in channel_sets
                ],
                partial_product_path(output),
            )
        else:
            merge_channel_set_h5parms(
                inputs, partial_product_path(output), datause=slot.get("datause")
            )
        os.replace(partial_product_path(output), output)
    return solve_output_records(payload, chunk)


def _read_set_layouts(inputs: Sequence[str], output: str) -> list[dict[str, _Layout]]:
    """Return the layouts of the sets, which must have the same soltabs, and check
    that the output is not one of them."""
    if os.path.realpath(output) in {os.path.realpath(path) for path in inputs}:
        # Copying the first set to the output would overwrite another set
        raise ValueError(f"The merged h5parm {output} is one of the channel-set h5parms")
    layouts = [_read_layouts(path) for path in inputs]
    for path, set_layouts in zip(inputs[1:], layouts[1:]):
        if list(set_layouts) != list(layouts[0]):
            raise ValueError(
                f"The soltabs of {path} ({', '.join(set_layouts)}) differ from those of "
                f"{inputs[0]} ({', '.join(layouts[0])})"
            )
    return layouts


def _add_history(output: str, history: str) -> None:
    with h5parm(output, readonly=False) as merged:
        for soltab in merged.getSolset(SOLSET).getSoltabs():
            soltab.addHistory(history)


def _read_layouts(path: str) -> dict[str, _Layout]:
    """Return the type and axes of the soltabs of an h5parm, by name."""
    with h5parm(path) as solutions:
        return {
            soltab.name: _Layout(
                soltype=soltab.getType(),
                axes={
                    axis: np.asarray(soltab.getAxisValues(axis)) for axis in soltab.getAxesNames()
                },
            )
            for soltab in solutions.getSolset(SOLSET).getSoltabs()
        }


def _check_soltabs(name: str, layouts: Sequence[_Layout], inputs: Sequence[str]) -> None:
    """Check that the sets of a soltab can be merged."""
    first = layouts[0]
    if first.soltype not in MERGED_SOLTAB_TYPES:
        raise ValueError(f"Soltab {name} of {inputs[0]} has type {first.soltype}, not merged")
    if len(first.axes.get("pol", ())) == 4:
        raise ValueError(
            f"Soltab {name} of {inputs[0]} holds full-Jones solutions, which cannot be "
            "merged across channel sets"
        )
    _check_axes(name, layouts, inputs)
    for path, layout in zip(inputs, layouts):
        if len(layout.axes["freq"]) != len(first.axes["freq"]):
            raise ValueError(f"Soltab {name} of {path} has a different number of solution blocks")
        offsets = np.abs(layout.axes["freq"] - first.axes["freq"])
        if np.any(offsets > FREQUENCY_TOLERANCE):
            raise ValueError(
                f"The solution frequencies of soltab {name} in {path} differ by up to "
                f"{np.max(offsets)} Hz from those of {inputs[0]}; the solutions of the sets "
                "must be moved to the centres of the solution intervals of all channels first"
            )


def _check_axes(name: str, layouts: Sequence[_Layout], inputs: Sequence[str]) -> None:
    """Check that the sets of a soltab have the same type and axes, finite axis values
    and the same values of all but the frequency axis."""
    first = layouts[0]
    for path, layout in zip(inputs, layouts):
        if layout.soltype != first.soltype or list(layout.axes) != list(first.axes):
            raise ValueError(f"Soltab {name} of {path} differs in type or axes from {inputs[0]}")
        for axis, values in layout.axes.items():
            if np.issubdtype(values.dtype, np.number) and not np.all(np.isfinite(values)):
                raise ValueError(f"The {axis} axis of soltab {name} in {path} is not finite")
            if axis != "freq" and not np.array_equal(values, first.axes[axis]):
                raise ValueError(f"The {axis} axis of soltab {name} differs in {path}")


def _kept_intervals(
    interval_count: int, channels: tuple[int, int, Sequence[int]], name: str, path: str
) -> slice:
    """Return the solution intervals of a block that lie in its kept channels."""
    first_channel, channel_count, (kept_first, kept_stop) = channels
    width, remainder = divmod(channel_count, interval_count)
    if remainder:
        raise ValueError(
            f"The {channel_count} channels of {path} do not divide into the "
            f"{interval_count} solution intervals of soltab {name}"
        )
    if (kept_first - first_channel) % width or (kept_stop - first_channel) % width:
        raise ValueError(
            f"The kept channels {kept_first}-{kept_stop} of {path} are not whole solution "
            f"intervals of {width} channels of soltab {name}"
        )
    return slice((kept_first - first_channel) // width, (kept_stop - first_channel) // width)


def _time_slabs(axes: Mapping[str, Sequence], max_slab_values: int) -> list[slice]:
    """Return slices of the time axis of a soltab with the given axes that hold at most
    max_slab_values values each (whole time slots)."""
    lengths = {axis: len(values) for axis, values in axes.items()}
    values_per_time = int(np.prod(list(lengths.values()))) // max(lengths["time"], 1)
    slab_length = max(1, max_slab_values // max(values_per_time, 1))
    return [slice(start, start + slab_length) for start in range(0, lengths["time"], slab_length)]


def _index(axes: Sequence[str], **selections: slice) -> tuple[slice, ...]:
    """Return the index of a soltab array that selects ``selections`` on the named axes."""
    return tuple(selections.get(axis, slice(None)) for axis in axes)


def _concatenate_soltab(
    inputs: Sequence[str],
    output: str,
    name: str,
    layout: _Layout,
    kept: Sequence[slice],
    max_slab_values: int,
) -> None:
    """Join the kept solution intervals of one soltab of the blocks into ``output``,
    a slab of time slots at a time."""
    axes = list(layout.axes)
    with ExitStack() as stack:
        blocks = [stack.enter_context(h5py.File(path, "r"))[SOLSET][name] for path in inputs]
        joined = stack.enter_context(h5py.File(output, "r+"))[SOLSET][name]
        frequencies = np.concatenate(
            [block["freq"][intervals] for block, intervals in zip(blocks, kept)]
        )
        # The datasets of DP3 cannot be resized, so they are made anew with the
        # joined length of the frequency axis, keeping their attributes (the axes)
        shape = {**dict(zip(axes, joined["val"].shape)), "freq": len(frequencies)}
        for key, data in (("freq", frequencies), ("val", None), ("weight", None)):
            attributes = dict(joined[key].attrs)
            dtype = joined[key].dtype
            del joined[key]
            if data is None:
                joined.create_dataset(key, shape=tuple(shape[axis] for axis in axes), dtype=dtype)
            else:
                joined.create_dataset(key, data=data.astype(dtype))
            joined[key].attrs.update(attributes)
        output_stop = np.cumsum([intervals.stop - intervals.start for intervals in kept])
        for times in _time_slabs({**layout.axes, "freq": frequencies}, max_slab_values):
            for block, intervals, stop in zip(blocks, kept, output_stop):
                output_intervals = slice(stop - (intervals.stop - intervals.start), stop)
                for key in ("val", "weight"):
                    joined[key][_index(axes, time=times, freq=output_intervals)] = block[key][
                        _index(axes, time=times, freq=intervals)
                    ]


def _merge_soltab(
    inputs: Sequence[str],
    output: str,
    name: str,
    layout: _Layout,
    restore_pol_difference: bool,
    max_slab_values: int,
) -> None:
    """Merge one soltab of the sets into ``output``, a slab of time slots at a time."""
    axes = list(layout.axes)
    slabs = [_index(axes, time=times) for times in _time_slabs(layout.axes, max_slab_values)]
    is_phase = layout.soltype == "phase"
    with ExitStack() as stack:
        sets = [stack.enter_context(h5py.File(path, "r"))[SOLSET][name] for path in inputs]
        merged = stack.enter_context(h5py.File(output, "r+"))[SOLSET][name]

        # Polarizations whose difference is not restored are referenced apart
        per_polarization = not restore_pol_difference

        def read(slab):
            return _counted_solutions(
                [_station_first(soltab["val"][slab], axes) for soltab in sets],
                [_station_first(soltab["weight"][slab], axes) for soltab in sets],
                positive=not is_phase,
            )

        # The same reference station wherever possible, over all time slots
        preferred = (
            int(
                np.argmax(sum(_reference_counts(read(slab)[1], per_polarization) for slab in slabs))
            )
            if is_phase
            else 0
        )
        low_resultants = solved_samples = 0
        for slab in slabs:
            values, weights = read(slab)
            if is_phase:
                mean, solved, resultant = _merge_phases(
                    values, weights, preferred, restore_pol_difference
                )
                low_resultants += int(np.sum(solved & (resultant < LOW_PHASE_RESULTANT)))
                solved_samples += int(np.sum(solved))
            else:
                mean, solved = _merge_amplitudes(values, weights)
            merged["val"][slab] = _file_layout(np.where(solved, mean, np.nan), axes)
            merged["weight"][slab] = _file_layout(solved.astype(float), axes)
    if low_resultants:
        log.warning(
            "In %.1f%% of the merged solutions of soltab %s of %s, the phases of the "
            "channel sets differ by more than about %.0f degrees",
            100.0 * low_resultants / solved_samples,
            name,
            os.path.basename(output),
            LOW_PHASE_DIFFERENCE_DEGREES,
        )


def _station_first(array: np.ndarray, axes: Sequence[str]) -> np.ndarray:
    """Return ``array`` with the station axis first and a polarization axis last."""
    if "pol" in axes:
        return np.moveaxis(array, [axes.index("ant"), axes.index("pol")], [0, -1])
    return np.moveaxis(array, axes.index("ant"), 0)[..., None]


def _file_layout(array: np.ndarray, axes: Sequence[str]) -> np.ndarray:
    """Return an array from :func:`_station_first` in the axis order ``axes``."""
    if "pol" in axes:
        return np.moveaxis(array, [0, -1], [axes.index("ant"), axes.index("pol")])
    return np.moveaxis(array[..., 0], 0, axes.index("ant"))


def _counted_solutions(values: list, weights: list, *, positive: bool) -> tuple[list, list]:
    """Return the values and weights of the sets, both 0 where a solution does not count.

    DP3 gives failed solutions the value NaN and the weight 0 (flagged). The
    values are replaced before any arithmetic, as 0 * NaN is NaN.
    """
    counted_values, counted_weights = [], []
    for set_values, set_weights in zip(values, weights):
        set_weights = set_weights.astype(float)
        counted = np.isfinite(set_values) & np.isfinite(set_weights) & (set_weights > 0)
        if positive:
            counted &= set_values > 0
        counted_values.append(np.where(counted, set_values, 0.0))
        counted_weights.append(np.where(counted, set_weights, 0.0))
    return counted_values, counted_weights


def _merge_phases(
    values: list, weights: list, preferred: int, restore_pol_difference: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the mean phases, where they are solved and the length of their mean unit
    vector, from station-first arrays.

    Each set is referenced to the same station, polarization by polarization,
    which removes the offsets that DP3 leaves different in each set. That also
    removes the difference between the polarizations of the reference station.
    The solves constrain it only when they use the cross-hand data, so only then
    is its mean over the sets solved in both polarizations there added back.
    Otherwise each polarization can have a reference station of its own.
    """
    reference, has_reference = _reference_stations(
        _usable_references(weights, per_polarization=not restore_pol_difference), preferred
    )
    phasors, phasor_weights, differences, difference_weights = [], [], [], []
    for set_values, set_weights in zip(values, weights):
        index = np.broadcast_to(reference, (1, *set_values.shape[1:]))
        reference_values = np.take_along_axis(set_values, index, axis=0)
        reference_weights = np.take_along_axis(set_weights, index, axis=0)
        set_weights = set_weights * has_reference
        phasors.append(np.exp(1j * np.where(set_weights > 0, set_values - reference_values, 0.0)))
        phasor_weights.append(set_weights)
        differences.append(np.exp(1j * (reference_values - reference_values[..., :1])))
        difference_weights.append(np.where(reference_weights[..., :1] > 0, reference_weights, 0.0))
    mean, solved, resultant = _circular_mean(phasors, phasor_weights)
    if not restore_pol_difference:
        return mean, solved, resultant
    pol_difference, pol_difference_solved, _ = _circular_mean(differences, difference_weights)
    # Where the first polarization of the reference is flagged in every set
    # there is no difference to restore, and the other polarizations stand alone
    no_first_polarization = sum(w[..., :1] for w in difference_weights) == 0
    pol_difference = np.where(no_first_polarization, 0.0, pol_difference)
    pol_difference_solved |= no_first_polarization
    return np.angle(np.exp(1j * (mean + pol_difference))), solved & pol_difference_solved, resultant


def _circular_mean(phasors: list, weights: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the angle of the weighted mean of unit vectors, where it is defined and
    its length.

    Unlike astropy's circmean, used in h5parm_combination, this also gives the
    length of the mean, which shows where the phases cancel out.
    """
    total = sum(weights)
    mean = sum(w * phasor for phasor, w in zip(phasors, weights)) / np.where(total > 0, total, 1.0)
    resultant = np.abs(mean)
    return np.angle(mean), (total > 0) & (resultant >= MIN_PHASE_RESULTANT), resultant


def _usable_references(weights: list, per_polarization: bool) -> np.ndarray:
    """Return where each station can be the phase reference of a sample.

    The reference must be solved in every set and polarization in which that set
    has solutions at the sample; a set does not contribute to a polarization
    without any there. Per polarization, each polarization can have its own
    reference.
    """
    usable = np.array(True)
    for set_weights in weights:
        solved = set_weights > 0
        contributes = np.any(solved, axis=0, keepdims=True)
        usable = usable & (solved | ~contributes)
    return usable if per_polarization else np.all(usable, axis=-1, keepdims=True)


def _reference_counts(weights: list, per_polarization: bool) -> np.ndarray:
    """Return the number of samples at which each station can be the phase reference.

    Unlike misc.get_reference_station, which ranks the stations of one soltab,
    this needs a station solved in all the contributing sets.
    """
    return np.sum(
        _usable_references(weights, per_polarization), axis=tuple(range(1, weights[0].ndim))
    )


def _reference_stations(usable: np.ndarray, preferred: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the reference station of each sample and where there is one.

    It is the preferred station wherever possible, otherwise the first usable one.
    """
    first_usable = np.argmax(usable, axis=0, keepdims=True)
    reference = np.where(usable[preferred : preferred + 1], preferred, first_usable)
    return reference, np.any(usable, axis=0, keepdims=True)


def _merge_amplitudes(values: list, weights: list) -> tuple[np.ndarray, np.ndarray]:
    """Return the weighted geometric mean amplitudes and where they are solved.

    Rapthor averages amplitudes in log space elsewhere too, as in
    h5parm_combination.average_polarizations.
    """
    total = sum(weights)
    solved = total > 0
    log_sum = sum(w * np.log(np.where(w > 0, v, 1.0)) for v, w in zip(values, weights))
    return np.exp(log_sum / np.where(solved, total, 1.0)), solved
