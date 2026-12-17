"""Tests for merging the calibration solutions of channel sets."""

import os

import numpy as np
import pytest
from losoto.h5parm import h5parm

from rapthor.execution.calibrate.channel_sets import (
    channel_set_h5parm_name,
    concatenate_channel_block_h5parms,
    merge_channel_set_h5parms,
    merge_chunk_channel_sets,
)
from rapthor.lib.records import file_record, partial_product_path
from tests.conftest import write_scalar_h5parm

ANTENNAS = ["CS001", "CS002", "RS003"]
# A band of 12 averaged channels solved in intervals of 2 channels, as 3 consecutive
# blocks of 2 intervals with a margin of 1 interval: (first, count, [kept_first, kept_stop])
CHANNELS = 100e6 + 1e5 * np.arange(12)
INTERVAL_FREQUENCIES = CHANNELS.reshape(6, 2).mean(axis=1)
BLOCKS = [(0, 6, [0, 4]), (2, 8, [4, 8]), (6, 6, [8, 12])]


def _station_values(*values):
    """Return per-station values shaped (time, freq, ant, dir) for one time, block, direction."""
    return np.asarray(values, dtype=float)[None, None, :, None]


def _write_set(tmp_path, index, **options):
    return write_scalar_h5parm(tmp_path / f"solve_set{index}.h5parm", ANTENNAS, **options)


def _read(path, soltab="phase000"):
    """Return the values, weights and frequencies of a soltab."""
    with h5parm(str(path)) as solutions:
        table = solutions.getSolset("sol000").getSoltab(soltab)
        return table.val[:], table.weight[:], np.asarray(table.getAxisValues("freq"))


def _merge(tmp_path, inputs, soltab="phase000", **options):
    """Merge one h5parm per set."""
    output = tmp_path / "merged.h5parm"
    merge_channel_set_h5parms(inputs, str(output), **options)
    return _read(output, soltab)


def _assert_merge_refused(tmp_path, inputs, match, error=ValueError, **options):
    with pytest.raises(error, match=match):
        _merge(tmp_path, inputs, **options)


def _assert_phases_equal(actual, expected):
    np.testing.assert_allclose(np.angle(np.exp(1j * (actual - expected))), 0.0, atol=1e-12)


def test_channel_set_h5parm_name_adds_the_set_index():
    assert channel_set_h5parm_name("fast_phase_0.h5parm", 1) == "fast_phase_0_set1.h5parm"


def test_identical_sets_merge_into_the_same_solutions(tmp_path):
    phases = _station_values(0.0, 0.3, -2.0)
    inputs = [_write_set(tmp_path, index, phases=phases) for index in range(2)]

    values, weights, _ = _merge(tmp_path, inputs)

    _assert_phases_equal(values, phases)
    np.testing.assert_array_equal(weights, 1.0)


def test_phases_either_side_of_pi_average_to_pi(tmp_path):
    inputs = [
        _write_set(tmp_path, 0, phases=_station_values(0.0, np.pi - 0.1, 0.0)),
        _write_set(tmp_path, 1, phases=_station_values(0.0, -np.pi + 0.1, 0.0)),
    ]

    values, _, _ = _merge(tmp_path, inputs)

    _assert_phases_equal(values, _station_values(0.0, np.pi, 0.0))


def test_a_phase_offset_common_to_the_stations_of_a_set_is_removed(tmp_path):
    """DP3 leaves each set with its own arbitrary phase common to all stations."""
    phases = _station_values(0.0, 0.3, -2.0)
    inputs = [
        _write_set(tmp_path, 0, phases=phases),
        _write_set(tmp_path, 1, phases=phases + 1.2),
    ]

    values, _, _ = _merge(tmp_path, inputs)

    _assert_phases_equal(values, phases)


@pytest.mark.parametrize(
    "flagged_set",
    [
        pytest.param({"phases": _station_values(0.0, np.nan, 0.0)}, id="nan"),
        pytest.param({"phases": _station_values(0.0, np.inf, 0.0)}, id="inf"),
        pytest.param({"weights": _station_values(1, np.nan, 1)}, id="nan-weight"),
        pytest.param({"weights": _station_values(1, np.inf, 1)}, id="inf-weight"),
        pytest.param(
            {"phases": _station_values(0.0, 3.0, 0.0), "weights": _station_values(1, 0, 1)},
            id="weight-0",
        ),
    ],
)
def test_a_solution_flagged_in_one_set_is_taken_from_the_others(tmp_path, flagged_set):
    inputs = [
        _write_set(tmp_path, 0, phases=_station_values(0.0, 0.5, 0.0)),
        _write_set(tmp_path, 1, **flagged_set),
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    _assert_phases_equal(values, _station_values(0.0, 0.5, 0.0))
    np.testing.assert_array_equal(weights, 1.0)


def test_a_solution_flagged_in_every_set_stays_flagged(tmp_path):
    phases = _station_values(0.0, np.nan, 0.2)
    inputs = [_write_set(tmp_path, index, phases=phases) for index in range(2)]

    values, weights, _ = _merge(tmp_path, inputs)

    np.testing.assert_array_equal(weights, _station_values(1, 0, 1))
    assert np.isnan(values[0, 0, 1, 0])


def test_phases_are_referenced_to_a_station_solved_in_every_set(tmp_path):
    """The first station, flagged in one set, cannot carry the offset of that set."""
    inputs = [
        _write_set(tmp_path, 0, phases=_station_values(0.0, 0.5, 1.0)),
        _write_set(tmp_path, 1, phases=_station_values(np.nan, 2.5, 3.0)),
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    # Relative to the second station, the sets agree; the first is solved in set 0 only.
    _assert_phases_equal(values, _station_values(-0.5, 0.0, 0.5))
    np.testing.assert_array_equal(weights, 1.0)


def test_phases_are_referenced_to_another_station_where_the_first_choice_is_flagged(tmp_path):
    """The first station is solved in both sets at the first two times only.

    At the third time the second station, solved in both sets there, is the
    reference instead, so that set 1 still counts. Its phase of the third station
    differs from that of set 0 there, which shows in the mean.
    """
    times = (0.0, 10.0, 20.0)
    true_phases = np.array([[0.0, 0.4, -0.3], [0.0, 0.5, -0.2], [0.0, 0.6, -0.1]])
    set0 = true_phases + 1.0
    set0[0:2, 1] = set0[0, 2] = np.nan
    set1 = true_phases - 2.0
    set1[2, 0] = set1[1, 2] = np.nan
    set1[2, 2] += 0.2
    inputs = [
        _write_set(tmp_path, index, phases=phases[:, None, :, None], times=times)
        for index, phases in enumerate((set0, set1))
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    expected = np.array([[0.0, 0.4, -0.3], [0.0, 0.5, -0.2], [-0.6, 0.0, -0.6]])
    _assert_phases_equal(values, expected[:, None, :, None])
    np.testing.assert_array_equal(weights, 1.0)


def test_a_set_without_solutions_at_a_sample_does_not_contribute_there(tmp_path):
    """Set 1 has no solution at the second time, so set 0 alone gives the phases there."""
    times = (0.0, 10.0)
    set0 = np.array([[0.0, 0.4, -0.3], [0.2, 0.7, 0.0]])
    set1 = np.array([[1.0, 1.4, 0.7], [np.nan, np.nan, np.nan]])
    inputs = [
        _write_set(tmp_path, index, phases=phases[:, None, :, None], times=times)
        for index, phases in enumerate((set0, set1))
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    expected = np.array([[0.0, 0.4, -0.3], [0.0, 0.5, -0.2]])
    _assert_phases_equal(values, expected[:, None, :, None])
    np.testing.assert_array_equal(weights, 1.0)


def test_a_sample_whose_sets_share_no_solved_station_is_flagged(tmp_path):
    """Without a common reference station the phase offsets between the sets are unknown."""
    inputs = [
        _write_set(tmp_path, 0, phases=_station_values(0.0, np.nan, np.nan)),
        _write_set(tmp_path, 1, phases=_station_values(np.nan, 0.2, np.nan)),
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    np.testing.assert_array_equal(weights, 0.0)
    assert np.isnan(values).all()


def test_phases_that_cancel_out_are_flagged(tmp_path):
    """Two sets half a turn apart at one station, with equal weights, have no mean phase."""
    inputs = [
        _write_set(tmp_path, 0, phases=_station_values(0.0, 0.5, 0.0)),
        _write_set(tmp_path, 1, phases=_station_values(0.0, 0.5 + np.pi, 0.0)),
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    np.testing.assert_array_equal(weights, _station_values(1, 0, 1))
    assert np.isnan(values[0, 0, 1, 0])


@pytest.mark.parametrize(
    "set1_offsets",
    [pytest.param((0.0, 0.0), id="identical"), pytest.param((1.2, 1.2), id="shifted")],
)
def test_the_phase_differences_between_the_polarizations_are_kept(tmp_path, set1_offsets):
    """A difference between XX and YY phases that the solves constrain is not referenced away."""
    phases = np.array([[0.0, 0.6], [0.3, 0.1], [-1.0, 0.5]])[None, None, :, None, :]
    inputs = [
        _write_set(tmp_path, index, phases=phases + offsets, polarizations=("XX", "YY"))
        for index, offsets in enumerate([(0.0, 0.0), set1_offsets])
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    # Referenced to the XX phase of the first station, in both polarizations.
    _assert_phases_equal(values, phases - phases[:, :, :1, :, :1])
    np.testing.assert_array_equal(weights, 1.0)


def test_offsets_that_differ_by_direction_and_polarization_are_removed(tmp_path):
    """DP3 leaves each set with an arbitrary offset per direction and polarization.

    Relative to the reference station the phases of every polarization match
    the true ones. The difference between the polarizations of the reference is
    the mean of its differences in the sets, as nothing else fixes it.
    """
    rng = np.random.default_rng(5)
    true_phases = rng.uniform(-1.0, 1.0, (1, 1, 3, 2, 2))
    offsets = rng.uniform(-np.pi, np.pi, (2, 1, 1, 1, 2, 2))
    inputs = [
        _write_set(
            tmp_path,
            index,
            phases=true_phases + offsets[index],
            directions=("[Patch_0]", "[Patch_1]"),
            polarizations=("XX", "YY"),
        )
        for index in range(2)
    ]

    values, _, _ = _merge(tmp_path, inputs)

    _assert_phases_equal(values - values[:, :, :1], true_phases - true_phases[:, :, :1])
    set_phases = true_phases + offsets
    set_differences = set_phases[..., :1, :, 1] - set_phases[..., :1, :, 0]
    _assert_phases_equal(
        values[:, :, :1, :, 1] - values[:, :, :1, :, 0],
        np.angle(np.mean(np.exp(1j * set_differences), axis=0)),
    )


def test_polarization_differences_that_cancel_out_are_flagged(tmp_path):
    """Two sets whose YY phases are half a turn from their XX phases in one set and
    equal to them in the other give no YY phase relative to XX."""
    phases = np.array([[0.0, 0.0], [0.3, 0.3], [-1.0, -1.0]])[None, None, :, None, :]
    inputs = [
        _write_set(tmp_path, index, phases=phases + offsets, polarizations=("XX", "YY"))
        for index, offsets in enumerate([(0.0, 0.0), (0.0, np.pi)])
    ]

    values, weights, _ = _merge(tmp_path, inputs, datause="full")

    np.testing.assert_array_equal(weights[..., 0], 1.0)
    np.testing.assert_array_equal(weights[..., 1], 0.0)
    _assert_phases_equal(values[..., 0], phases[..., 0])


def test_polarization_differences_are_not_restored_without_the_cross_hands(tmp_path):
    """With datause=dual the polarizations are solved apart, so each has its own
    arbitrary offset: the sets are merged per polarization, whatever their
    differences."""
    phases = np.array([[0.0, 0.6], [0.3, 0.1], [-1.0, 0.5]])[None, None, :, None, :]
    inputs = [
        _write_set(tmp_path, index, phases=phases + offsets, polarizations=("XX", "YY"))
        for index, offsets in enumerate([(0.0, 0.0), (0.0, np.pi)])
    ]

    values, weights, _ = _merge(tmp_path, inputs, datause="dual")

    _assert_phases_equal(values, phases - phases[:, :, :1])
    np.testing.assert_array_equal(weights, 1.0)
    with h5parm(str(tmp_path / "merged.h5parm")) as merged:
        history = merged.getSolset("sol000").getSoltab("phase000").getHistory()
    assert "pol difference" not in history


@pytest.mark.parametrize("datause, merged", [("dual", True), ("full", False)])
def test_without_the_cross_hands_each_polarization_has_its_own_reference(tmp_path, datause, merged):
    """No station is solved in both polarizations of both sets: station 0 lacks YY
    in set 0, and stations 1 and 2 lack XX in set 1. With datause=dual XX is
    referenced to station 0 and YY to station 1. With the cross hands, restoring
    the polarization difference needs a station solved in both, so the sample is
    flagged."""
    true_phases = np.array([[0.0, 0.6], [0.3, 0.1], [-1.0, 0.5]])[None, None, :, None, :]
    set0 = true_phases.copy()
    set0[..., 0, 0, 1] = np.nan
    set1 = true_phases + np.array([1.2, -0.7])
    set1[..., 1:, 0, 0] = np.nan
    inputs = [
        _write_set(tmp_path, index, phases=phases, polarizations=("XX", "YY"))
        for index, phases in enumerate((set0, set1))
    ]

    values, weights, _ = _merge(tmp_path, inputs, datause=datause)

    if merged:
        # XX relative to station 0, YY relative to station 1
        references = np.stack([true_phases[:, :, 0, :, 0], true_phases[:, :, 1, :, 1]], axis=-1)[
            :, :, None
        ]
        _assert_phases_equal(values, true_phases - references)
        np.testing.assert_array_equal(weights, 1.0)
    else:
        np.testing.assert_array_equal(weights, 0.0)


def test_a_set_without_one_polarization_contributes_to_the_other(tmp_path):
    """Set 1 has no YY solutions at all: it still counts in XX, YY comes from set 0,
    and its polarization difference from set 0 alone."""
    true_phases = np.array([[0.0, 0.6], [0.3, 0.1], [-1.0, 0.5]])[None, None, :, None, :]
    set1 = true_phases + 1.2
    set1[..., 1] = np.nan
    set1[..., 1, 0, 0] += 0.2
    inputs = [
        _write_set(tmp_path, index, phases=phases, polarizations=("XX", "YY"))
        for index, phases in enumerate((true_phases, set1))
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    expected = true_phases - true_phases[:, :, :1, :, :1]
    # The XX phase of the second station is the mean of those of the two sets
    expected[..., 1, 0, 0] += 0.1
    _assert_phases_equal(values, expected)
    np.testing.assert_array_equal(weights, 1.0)


def test_a_polarization_is_merged_where_the_other_is_flagged_in_every_set(tmp_path):
    """Without XX solutions there is no polarization difference to restore."""
    true_phases = np.array([[0.0, 0.6], [0.3, 0.1], [-1.0, 0.5]])[None, None, :, None, :]
    true_phases[..., 0] = np.nan
    inputs = [
        _write_set(tmp_path, index, phases=true_phases + offset, polarizations=("XX", "YY"))
        for index, offset in enumerate((0.0, 1.2))
    ]

    values, weights, _ = _merge(tmp_path, inputs)

    np.testing.assert_array_equal(weights[..., 0], 0.0)
    np.testing.assert_array_equal(weights[..., 1], 1.0)
    _assert_phases_equal(values[..., 1], true_phases[..., 1] - true_phases[:, :, :1, :, 1])


def test_phases_are_averaged_with_their_weights(tmp_path):
    inputs = [
        _write_set(tmp_path, 0, phases=_station_values(0.0, 0.0, 0.0)),
        _write_set(
            tmp_path, 1, phases=_station_values(0.0, 1.0, 0.0), weights=_station_values(3, 3, 3)
        ),
    ]

    values, _, _ = _merge(tmp_path, inputs)

    _assert_phases_equal(values, _station_values(0.0, np.angle(1 + 3 * np.exp(1j)), 0.0))


def test_a_merge_in_slabs_of_time_slots_gives_the_same_solutions(tmp_path):
    """Long observations are merged a few time slots at a time."""
    rng = np.random.default_rng(3)
    times = tuple(10.0 * np.arange(5))
    inputs = [
        _write_set(
            tmp_path,
            index,
            times=times,
            with_amplitudes=True,
            phases=rng.uniform(-1.0, 1.0, (5, 1, 3, 1)),
            amplitudes=rng.uniform(0.5, 1.5, (5, 1, 3, 1)),
            weights=rng.choice([0.0, 1.0, 2.0], (5, 1, 3, 1)),
        )
        for index in range(2)
    ]

    whole = [_merge(tmp_path, inputs, soltab=soltab) for soltab in ("phase000", "amplitude000")]
    # Two time slots of 3 stations at a time
    slabs = [
        _merge(tmp_path, inputs, soltab=soltab, max_slab_values=6)
        for soltab in ("phase000", "amplitude000")
    ]

    for (whole_values, whole_weights, _), (slab_values, slab_weights, _) in zip(whole, slabs):
        np.testing.assert_array_equal(slab_values, whole_values)
        np.testing.assert_array_equal(slab_weights, whole_weights)


def test_sets_that_disagree_widely_are_logged(tmp_path, caplog):
    """A diagnostic of the agreement of the sets: one of three stations has phases
    150 degrees apart in the two sets."""
    inputs = [
        _write_set(tmp_path, 0, phases=_station_values(0.0, 0.0, 0.0)),
        _write_set(tmp_path, 1, phases=_station_values(0.0, np.radians(150.0), 0.0)),
    ]

    with caplog.at_level("WARNING", logger="rapthor:calibrate"):
        _merge(tmp_path, inputs)

    assert "In 33.3% of the merged solutions of soltab phase000" in caplog.text
    assert "differ by more than about 120 degrees" in caplog.text


def test_amplitudes_are_averaged_geometrically_with_their_weights(tmp_path):
    """Diagonal slow gains: both the amplitude and the phase soltabs are merged per pol."""
    polarizations = ("XX", "YY")
    amplitudes = np.ones((1, 1, 3, 1, 2))
    amplitudes[..., 1, 0, :] = [[1.2, 0.8]]
    inputs = [
        _write_set(
            tmp_path,
            0,
            with_amplitudes=True,
            amplitudes=amplitudes,
            polarizations=polarizations,
        ),
        _write_set(
            tmp_path,
            1,
            with_amplitudes=True,
            amplitudes=amplitudes * 2.0,
            weights=np.where(np.arange(2) == 0, 3.0, 1.0),
            polarizations=polarizations,
        ),
    ]

    values, weights, _ = _merge(tmp_path, inputs, soltab="amplitude000")

    # XX: weights 1 and 3, so a * 2**(3/4); YY: weights 1 and 1, so a * 2**(1/2).
    np.testing.assert_allclose(values, amplitudes * 2.0 ** np.array([0.75, 0.5]))
    np.testing.assert_array_equal(weights, 1.0)
    _, phase_weights, _ = _read(tmp_path / "merged.h5parm", "phase000")
    assert phase_weights.shape == amplitudes.shape


@pytest.mark.parametrize("amplitude", [0.0, -1.0])
def test_amplitudes_that_are_not_positive_do_not_count(tmp_path, amplitude):
    inputs = [
        _write_set(tmp_path, 0, with_amplitudes=True, amplitudes=_station_values(1, 1.5, 1)),
        _write_set(tmp_path, 1, with_amplitudes=True, amplitudes=_station_values(1, amplitude, 1)),
    ]

    values, weights, _ = _merge(tmp_path, inputs, soltab="amplitude000")

    np.testing.assert_allclose(values, _station_values(1, 1.5, 1))
    np.testing.assert_array_equal(weights, 1.0)


def test_the_merge_is_recorded_in_the_history_of_each_soltab(tmp_path):
    inputs = [_write_set(tmp_path, index, with_amplitudes=True) for index in range(2)]

    _merge(tmp_path, inputs)

    with h5parm(str(tmp_path / "merged.h5parm")) as solutions:
        for soltab in solutions.getSolset("sol000").getSoltabs():
            history = soltab.getHistory()
            assert "solve_set0.h5parm, solve_set1.h5parm" in history
            assert "averaged as unit vectors" in history
            assert "averaged geometrically" in history


def test_the_merged_solutions_keep_the_frequencies_of_the_sets(tmp_path):
    """The sets were moved to the centres of the solution intervals of all channels,
    which DP3 may give with some rounding."""
    inputs = [
        _write_set(tmp_path, 0, frequencies=[1.0e8, 1.1e8]),
        _write_set(tmp_path, 1, frequencies=[1.0e8 + 0.5, 1.1e8 - 0.5]),
    ]

    _, _, frequencies = _merge(tmp_path, inputs)

    np.testing.assert_allclose(frequencies, [1.0e8, 1.1e8])


def test_sets_at_other_frequencies_are_refused(tmp_path):
    """Sets that were not moved to the centres of the intervals of all channels."""
    inputs = [
        _write_set(tmp_path, 0, frequencies=[1.0e8, 1.1e8]),
        _write_set(tmp_path, 1, frequencies=[1.001e8, 1.101e8]),
    ]

    _assert_merge_refused(tmp_path, inputs, "must be moved to the centres")


def test_a_set_with_non_finite_frequencies_is_refused(tmp_path):
    inputs = [_write_set(tmp_path, 0), _write_set(tmp_path, 1, frequencies=[np.nan])]

    _assert_merge_refused(tmp_path, inputs, "freq axis .* is not finite")


def test_an_output_that_is_one_of_the_sets_is_refused(tmp_path):
    """Copying the first set to the output would otherwise overwrite a set."""
    inputs = [_write_set(tmp_path, index) for index in range(2)]
    os.symlink(inputs[1], tmp_path / "merged.h5parm")

    _assert_merge_refused(tmp_path, inputs, "is one of the channel-set h5parms")
    _assert_phases_equal(_read(inputs[1])[0], 0.0)


@pytest.mark.parametrize(
    ("other_set", "message"),
    [
        pytest.param({"times": (10.0,)}, "time axis", id="time"),
        pytest.param({"directions": ("[Patch_1]",)}, "dir axis", id="direction"),
        pytest.param({"frequencies": (1.0e8, 1.1e8)}, "number of solution blocks", id="blocks"),
        pytest.param({"with_amplitudes": True}, "soltabs", id="soltabs"),
    ],
)
def test_sets_with_different_solution_axes_are_refused(tmp_path, other_set, message):
    inputs = [_write_set(tmp_path, 0), _write_set(tmp_path, 1, **other_set)]

    _assert_merge_refused(tmp_path, inputs, message)


def test_sets_with_different_stations_are_refused(tmp_path):
    inputs = [
        _write_set(tmp_path, 0),
        write_scalar_h5parm(tmp_path / "other.h5parm", ["CS001", "CS002", "RS004"]),
    ]

    _assert_merge_refused(tmp_path, inputs, "ant axis")


def test_a_missing_set_file_is_refused(tmp_path):
    inputs = [_write_set(tmp_path, 0), str(tmp_path / "solve_set1.h5parm")]

    _assert_merge_refused(tmp_path, inputs, "Missing file .*solve_set1.h5parm", error=Exception)


def test_full_jones_solutions_are_refused(tmp_path):
    inputs = [
        _write_set(tmp_path, index, with_amplitudes=True, polarizations=("XX", "XY", "YX", "YY"))
        for index in range(2)
    ]

    _assert_merge_refused(tmp_path, inputs, "full-Jones")


def _write_block(tmp_path, index, block=None, frequencies=INTERVAL_FREQUENCIES, **options):
    """Write the h5parm of a block: the solution intervals it read, out of
    ``frequencies``, the intervals of the whole band."""
    first, count, _ = block or BLOCKS[index]
    return write_scalar_h5parm(
        tmp_path / f"solve_set{index}.h5parm",
        ANTENNAS,
        frequencies=frequencies[first // 2 : (first + count) // 2],
        **options,
    )


def _join(tmp_path, inputs, blocks=BLOCKS, soltab="phase000", **options):
    output = tmp_path / "joined.h5parm"
    concatenate_channel_block_h5parms(inputs, blocks, str(output), **options)
    return _read(output, soltab)


def _block_values(values, block, margin_value):
    """Return the values of a block over the intervals it read: ``values`` of the whole
    band (time, freq, ant, dir, ...) in its kept intervals and ``margin_value`` elsewhere."""
    first, count, (kept_first, kept_stop) = block
    block_values = np.full_like(values[:, first // 2 : (first + count) // 2], margin_value)
    kept = slice((kept_first - first) // 2, (kept_stop - first) // 2)
    block_values[:, kept] = values[:, kept_first // 2 : kept_stop // 2]
    return block_values


@pytest.mark.parametrize("polarizations", [(), ("XX", "YY")], ids=["scalar", "diagonal"])
def test_joined_blocks_hold_the_kept_solutions_of_each_block(tmp_path, polarizations):
    """The margin intervals of the blocks, solved only to smooth their own, are dropped,
    and weights come along with the values."""
    rng = np.random.default_rng(7)
    shape = (2, 6, len(ANTENNAS), 1, *[len(polarizations)] * bool(polarizations))
    phases = rng.uniform(-np.pi, np.pi, shape)
    amplitudes = rng.uniform(0.5, 1.5, shape)
    weights = rng.choice([0.0, 1.0], shape)
    inputs = [
        _write_block(
            tmp_path,
            index,
            with_amplitudes=True,
            phases=_block_values(phases, block, 100.0),
            amplitudes=_block_values(amplitudes, block, 100.0),
            weights=_block_values(weights, block, 0.0),
            times=(0.0, 10.0),
            polarizations=polarizations,
        )
        for index, block in enumerate(BLOCKS)
    ]

    joined_phases, phase_weights, frequencies = _join(tmp_path, inputs)
    joined_amplitudes, amplitude_weights, _ = _join(tmp_path, inputs, soltab="amplitude000")

    np.testing.assert_allclose(frequencies, INTERVAL_FREQUENCIES)
    np.testing.assert_array_equal(joined_phases, phases)
    np.testing.assert_array_equal(joined_amplitudes, amplitudes)
    np.testing.assert_array_equal(phase_weights, weights)
    np.testing.assert_array_equal(amplitude_weights, weights)
    with h5parm(str(tmp_path / "joined.h5parm")) as joined:
        soltab = joined.getSolset("sol000").getSoltab("phase000")
        assert soltab.getAxesNames() == [
            "time",
            "freq",
            "ant",
            "dir",
            *["pol"] * bool(polarizations),
        ]
        assert "Joined from the channel blocks solve_set0.h5parm, solve_set1.h5parm" in (
            soltab.getHistory()
        )


def test_blocks_of_channels_in_decreasing_frequency_are_joined(tmp_path):
    """The channels of a band may be listed downwards in frequency; the blocks follow
    the channel order."""
    frequencies = INTERVAL_FREQUENCIES[::-1]
    inputs = [
        _write_block(tmp_path, index, frequencies=frequencies, phases=0.1 * index)
        for index in range(3)
    ]

    values, _, joined_frequencies = _join(tmp_path, inputs)

    np.testing.assert_allclose(joined_frequencies, frequencies)
    np.testing.assert_allclose(values[0, :, 0, 0], [0.0, 0.0, 0.1, 0.1, 0.2, 0.2])


def test_a_join_in_slabs_of_time_slots_gives_the_same_solutions(tmp_path):
    rng = np.random.default_rng(3)
    inputs = [
        _write_block(
            tmp_path,
            index,
            times=tuple(10.0 * np.arange(5)),
            phases=rng.uniform(-1, 1, (5, 1, 3, 1)),
        )
        for index in range(3)
    ]

    whole_values, whole_weights, _ = _join(tmp_path, inputs)
    # One time slot of 6 intervals and 3 stations at a time
    slab_values, slab_weights, _ = _join(tmp_path, inputs, max_slab_values=18)

    np.testing.assert_array_equal(slab_values, whole_values)
    np.testing.assert_array_equal(slab_weights, whole_weights)


@pytest.mark.parametrize(
    ("blocks", "message"),
    [
        pytest.param(
            [(0, 6, [0, 2]), (2, 8, [4, 8]), (6, 6, [8, 12])], "do not follow each other", id="gap"
        ),
        pytest.param(
            [(0, 6, [0, 6]), (2, 8, [4, 8]), (6, 6, [8, 12])],
            "do not follow each other",
            id="overlap",
        ),
        pytest.param(
            [(0, 5, [0, 4]), (2, 8, [4, 8]), (6, 6, [8, 12])],
            "do not divide",
            id="partial-interval",
        ),
        pytest.param(
            [(0, 6, [0, 3]), (2, 8, [3, 8]), (6, 6, [8, 12])],
            "not whole solution intervals",
            id="kept-splits-an-interval",
        ),
    ],
)
def test_blocks_whose_kept_channels_do_not_fit_together_are_refused(tmp_path, blocks, message):
    inputs = [_write_block(tmp_path, index) for index in range(3)]

    with pytest.raises(ValueError, match=message):
        _join(tmp_path, inputs, blocks)


@pytest.mark.parametrize(
    ("other_block", "message"),
    [
        pytest.param({"with_amplitudes": True}, "soltabs", id="soltabs"),
        pytest.param({"times": (10.0,)}, "time axis", id="time"),
        pytest.param({"polarizations": ("XX", "YY")}, "type or axes", id="axes"),
    ],
)
def test_blocks_with_different_solutions_are_refused(tmp_path, other_block, message):
    inputs = [
        _write_block(tmp_path, 0),
        _write_block(tmp_path, 1, **other_block),
        _write_block(tmp_path, 2),
    ]

    with pytest.raises(ValueError, match=message):
        _join(tmp_path, inputs)


def test_blocks_with_different_stations_are_refused(tmp_path):
    inputs = [_write_block(tmp_path, index) for index in range(3)]
    inputs[1] = write_scalar_h5parm(
        tmp_path / "other.h5parm",
        ["CS001", "CS002", "RS004"],
        frequencies=INTERVAL_FREQUENCIES[1:5],
    )

    with pytest.raises(ValueError, match="ant axis"):
        _join(tmp_path, inputs)


def test_merge_chunk_channel_sets_joins_the_h5parms_of_channel_blocks(tmp_path):
    """A chunk whose sets read a range of channels is joined, not averaged."""
    chunk = {
        "solve_slots": [
            {
                "slot": 1,
                "solve_type": "fast_phase",
                "h5parm": "fast_phase_0.h5parm",
                "h5parm_path": str(tmp_path / "fast_phase_0.h5parm"),
            }
        ],
        "channel_sets": [
            {"first_channel": first, "channel_count": count, "kept_channels": kept}
            for first, count, kept in BLOCKS
        ],
    }
    set_records = [
        {"solve1": file_record(_write_block(tmp_path, index, phases=0.1 * index))}
        for index in range(3)
    ]

    records = merge_chunk_channel_sets({"mode": "dd"}, chunk, set_records)

    assert records == {"solve1": file_record(str(tmp_path / "fast_phase_0.h5parm"))}
    values, _, frequencies = _read(records["solve1"]["path"])
    np.testing.assert_allclose(frequencies, INTERVAL_FREQUENCIES)
    np.testing.assert_allclose(values[0, :, 0, 0], [0.0, 0.0, 0.1, 0.1, 0.2, 0.2])


def test_merge_chunk_channel_sets_writes_the_h5parm_of_each_solve(tmp_path):
    solve_types = {1: "fast_phase", 2: "slow_gains"}
    chunk = {
        "solve_slots": [
            {
                "slot": slot,
                "solve_type": solve_type,
                "h5parm": f"{solve_type}_0.h5parm",
                "h5parm_path": str(tmp_path / f"{solve_type}_0.h5parm"),
                "datause": "single" if solve_type == "fast_phase" else "dual",
            }
            for slot, solve_type in solve_types.items()
        ],
        "channel_sets": [{"channel_step": 2, "first_channel": index} for index in range(2)],
    }
    # YY phases half a turn apart in the two sets, which only a merge that
    # restores the polarization differences would flag
    phases = np.zeros((1, 1, len(ANTENNAS), 1, 2))
    set_records = [
        {
            f"solve{slot}": file_record(
                write_scalar_h5parm(
                    tmp_path / channel_set_h5parm_name(f"{solve_type}_0.h5parm", index),
                    ANTENNAS,
                    phases=phases + (0.0, np.pi * index),
                    polarizations=("XX", "YY"),
                    with_amplitudes=solve_type == "slow_gains",
                    amplitudes=1.0 + index,
                )
            )
            for slot, solve_type in solve_types.items()
        }
        for index in range(2)
    ]

    records = merge_chunk_channel_sets({"mode": "dd"}, chunk, set_records)

    assert records == {
        "solve1": file_record(str(tmp_path / "fast_phase_0.h5parm")),
        "solve2": file_record(str(tmp_path / "slow_gains_0.h5parm")),
    }
    # The geometric mean of the amplitudes 1 and 2 of the two sets.
    np.testing.assert_allclose(_read(records["solve2"]["path"], "amplitude000")[0], np.sqrt(2.0))
    for record in records.values():
        np.testing.assert_array_equal(_read(record["path"])[1], 1.0)
    assert not os.path.exists(partial_product_path(records["solve1"]["path"]))
