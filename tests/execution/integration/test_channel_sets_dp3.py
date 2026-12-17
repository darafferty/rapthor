"""Real DP3 check of the merge of channel-set solutions.

The test MS is solved once over all its channels and once as two interleaved
channel sets, whose solutions are moved to the centres of the solution intervals
of all channels and merged, as in the pipeline, and the merged solutions are
compared with those of the whole band. The sets are cut by hand from
single-channel copies, so that DP3 does not need ``msin.chanstep``, or selected
by DP3 with it, as the pipeline does, without and with frequency averaging.

The MS is also solved as two consecutive channel blocks with a margin, which
only needs the standard channel range options of DP3, and the kept solutions of
the blocks, joined as in the pipeline, are compared with those of the whole band.
"""

import shutil
import subprocess

import casacore.tables as pt
import numpy as np
import pytest
from losoto.h5parm import h5parm

from rapthor.execution.calibrate.channel_sets import (
    concatenate_channel_block_h5parms,
    merge_channel_set_h5parms,
)
from rapthor.execution.calibrate.solves import (
    initialsolutions_soltab,
    shift_solution_frequencies,
    thinned_solution_frequency_offset,
)
from rapthor.execution.commands import dp3_channel_step_options
from tests.execution.conftest import TEST_DIRECTION_NAME, requires_dp3

pytestmark = [pytest.mark.integration, requires_dp3]

CHANNEL_SETS = 2
# Channels per solution block of the whole band; a set has CHANNEL_SETS times fewer.
BLOCK_CHANNELS = 4
# The 8 channels solved in intervals of 2 channels as two consecutive blocks of 2
# intervals with a margin of 1 interval: (first, count, [kept_first, kept_stop])
CHANNEL_BLOCKS = [(0, 6, [0, 4]), (2, 6, [4, 8])]
CHANNEL_BLOCK_INTERVAL_CHANNELS = 2
CHANNEL_WIDTH_HZ = 24414.0625
# DDECal smooths an interval with the intervals within half the smoothness constraint
# of it and one more on each side (KernelSmoother::Smooth). With a constraint of 3.5
# channels, below two intervals of 2 channels, that is just the neighbouring interval,
# which the margin of a block holds; the neighbour weighs exp(-9 (2 / 3.5)^2) = 0.05.
# With 8 channels it is the two intervals beyond as well, more than the margin holds.
CHANNEL_BLOCK_SMOOTHNESS_HZ = 3.5 * CHANNEL_WIDTH_HZ
OVERSIZED_SMOOTHNESS_HZ = 8 * CHANNEL_WIDTH_HZ
# Largest station phase (rad), and largest change of a station phase across the band.
PHASE_RANGE = 1.0
PHASE_CHANGE_RANGE = 0.5
# Range of the station amplitudes, and of their fractional change across the band.
AMPLITUDE_RANGE = (0.8, 1.2)
AMPLITUDE_CHANGE_RANGE = 0.2
# The fast-phase and slow-gain solves, chained and with the data use and solver
# algorithm of the defaults.
SOLVES = {"solve1": ("scalarphase", "single"), "solve2": ("diagonal", "dual")}


def _dp3(*arguments):
    subprocess.run(["DP3", *arguments], check=True)


def _channel_set_ms(msin, set_index, nchan, workdir):
    """Return an MS with channels set_index, set_index + CHANNEL_SETS, ... of ``msin``."""
    channels = []
    for channel in range(set_index, nchan, CHANNEL_SETS):
        channels.append((workdir / f"channel{channel}.ms").as_posix())
        _dp3(
            f"msin={msin}",
            f"msin.startchan={channel}",
            "msin.nchan=1",
            f"msout={channels[-1]}",
            "steps=[]",
        )
    output = (workdir / f"set{set_index}.ms").as_posix()
    _dp3(f"msin=[{','.join(channels)}]", f"msout={output}", "steps=[]")
    return output


def _write_corrupted_point_source(ms, sourcedb, gains_at):
    """Write the model of ``sourcedb``, as the solves predict it, to DATA corrupted by
    the diagonal station gains that ``gains_at(frequencies)`` returns."""
    _dp3(
        f"msin={ms}",
        "msout=.",
        "msout.datacolumn=MODEL_DATA",
        "steps=[predict]",
        f"predict.sourcedb={sourcedb}",
    )
    with pt.table(f"{ms}/SPECTRAL_WINDOW", ack=False) as spw_table:
        frequencies = spw_table.getcol("CHAN_FREQ")[0]
    gains = gains_at(frequencies)  # (station, channel, pol)
    with pt.table(ms, readonly=False, ack=False) as table:
        antenna1, antenna2 = table.getcol("ANTENNA1"), table.getcol("ANTENNA2")
        data = table.getcol("MODEL_DATA")
        data[..., 0] *= gains[antenna1, :, 0] * np.conj(gains[antenna2, :, 0])
        data[..., 3] *= gains[antenna1, :, 1] * np.conj(gains[antenna2, :, 1])
        table.putcol("DATA", data)


def _solve(
    ms,
    sourcedb,
    nchan,
    workdir,
    *,
    average_freqstep=1,
    channel_step=1,
    first_channel=0,
    channel_count=0,
    smoothnessconstraint=None,
    initialsolutions=None,
    maxiter=200,
):
    """Run the chained solves and return their h5parms.

    As in Rapthor's calibration commands, the first solve predicts its model and
    keeps it with its solutions applied, and the second solves against that
    model, so that each set's second solve depends on its own first. The data are
    averaged by ``average_freqstep`` channels and then thinned to one of every
    ``channel_step`` channels from ``first_channel``, or read as the range of
    ``channel_count`` channels from ``first_channel``, with the options of the
    pipeline. The solves are smoothed over ``smoothnessconstraint`` Hz and seeded
    from the h5parms ``initialsolutions`` (by solve name) when given.
    """
    workdir.mkdir()
    h5parms = {name: (workdir / f"{name}.h5parm").as_posix() for name in SOLVES}
    # The null step ends the chain, as an averaged MS cannot be updated
    steps = (["avg"] if average_freqstep > 1 else []) + list(SOLVES) + ["null"]
    steps, channel_options = dp3_channel_step_options(
        f"[{','.join(steps)}]",
        average_freqstep=average_freqstep,
        channel_step=channel_step,
        first_channel=first_channel,
        channel_count=channel_count,
    )
    arguments = [
        f"msin={ms}",
        "msout=",
        f"steps={steps}",
        *(f"{key}={value}" for key, value in channel_options),
        "avg.type=averager",
        "null.type=null",
        f"avg.freqstep={average_freqstep}",
        f"solve1.sourcedb={sourcedb}",
        f"solve1.directions=[{TEST_DIRECTION_NAME}]",
        "solve1.keepmodel=True",
        "solve2.reusemodel=[solve1.*]",
    ]
    for name, (mode, datause) in SOLVES.items():
        arguments += [
            f"{name}.type=ddecal",
            f"{name}.mode={mode}",
            f"{name}.datause={datause}",
            f"{name}.solveralgorithm=directioniterative",
            f"{name}.h5parm={h5parms[name]}",
            f"{name}.solint=2",
            f"{name}.nchan={nchan}",
            f"{name}.maxiter={maxiter}",
            f"{name}.tolerance=1e-8",
        ]
        if smoothnessconstraint is not None:
            arguments.append(f"{name}.smoothnessconstraint={smoothnessconstraint}")
        if initialsolutions is not None:
            solve_type = "fast_phase" if mode == "scalarphase" else "slow_gains"
            arguments += [
                f"{name}.initialsolutions.h5parm={initialsolutions[name]}",
                f"{name}.initialsolutions.soltab={initialsolutions_soltab(solve_type)}",
            ]
    _dp3(*arguments)
    return h5parms


def _soltab(path, name):
    with h5parm(path) as solutions:
        soltab = solutions.getSolset("sol000").getSoltab(name)
        return soltab.val[:], soltab.weight[:], np.asarray(soltab.getAxisValues("freq"))


@pytest.mark.parametrize(
    "selection, average_freqstep, phase_tolerance",
    [
        pytest.param("copies", 1, 0.005, id="hand-cut-sets"),
        pytest.param("reader", 1, 0.005, id="reader"),
        # Each set then has a single averaged channel per solution interval
        pytest.param("reader", 2, 0.01, id="filter-after-averager"),
    ],
)
def test_merged_channel_sets_match_the_solutions_of_the_whole_band(
    request,
    test_ms,
    test_ms_info,
    point_source_skymodel,
    tmp_path,
    selection,
    average_freqstep,
    phase_tolerance,
):
    """Two solution intervals of 4 input channels each. The merge is exact only to
    first order: an interval of the whole band and its sets see the change of the
    gains across the interval slightly differently (by up to phase_tolerance rad)."""
    if selection == "reader":
        request.getfixturevalue("requires_dp3_channel_step")
    frequencies = test_ms_info["frequencies"]
    nstations = len(test_ms_info["antennas"])
    rng = np.random.default_rng(3)
    phases = rng.uniform(-PHASE_RANGE, PHASE_RANGE, (nstations, 1, 2))
    phase_changes = rng.uniform(-PHASE_CHANGE_RANGE, PHASE_CHANGE_RANGE, (nstations, 1, 2))
    amplitudes = rng.uniform(*AMPLITUDE_RANGE, (nstations, 1, 2))
    amplitude_changes = rng.uniform(
        -AMPLITUDE_CHANGE_RANGE, AMPLITUDE_CHANGE_RANGE, (nstations, 1, 2)
    )

    def gains_at(channel_frequencies):
        band_position = ((channel_frequencies - frequencies[0]) / np.ptp(frequencies))[:, None]
        return (
            amplitudes
            * (1.0 + amplitude_changes * band_position)
            * np.exp(1j * (phases + phase_changes * band_position))
        )

    full_ms = (tmp_path / "full.ms").as_posix()
    shutil.copytree(test_ms, full_ms)
    _write_corrupted_point_source(full_ms, point_source_skymodel, gains_at)
    # Solution intervals of BLOCK_CHANNELS input channels
    block = BLOCK_CHANNELS // average_freqstep
    options = {"average_freqstep": average_freqstep}
    full = _solve(full_ms, point_source_skymodel, block, tmp_path / "full", **options)
    sets = []
    for index in range(CHANNEL_SETS):
        if selection == "copies":
            ms = _channel_set_ms(full_ms, index, len(frequencies), tmp_path)
            set_options = {}
        else:
            ms = full_ms
            set_options = {**options, "channel_step": CHANNEL_SETS, "first_channel": index}
        set_h5parms = _solve(
            ms,
            point_source_skymodel,
            block // CHANNEL_SETS,
            tmp_path / f"set{index}",
            **set_options,
        )
        # As the pipeline does after the solve of each set
        set_chunk = {
            "channel_step": CHANNEL_SETS,
            "first_channel": index,
            "channel_spacing": np.diff(frequencies)[0] * average_freqstep,
        }
        for path in set_h5parms.values():
            shift_solution_frequencies(path, thinned_solution_frequency_offset(set_chunk))
        sets.append(set_h5parms)
    for name in SOLVES:
        merged = (tmp_path / f"{name}_merged.h5parm").as_posix()
        merge_channel_set_h5parms(
            [h5parms[name] for h5parms in sets], merged, datause=SOLVES[name][1]
        )

        for soltab in ("phase000", "amplitude000") if name == "solve2" else ("phase000",):
            _assert_merged_matches_whole_band(merged, full[name], soltab, phase_tolerance)


def _solve_whole_band_and_channel_blocks(
    test_ms, test_ms_info, point_source_skymodel, tmp_path, *, seeded=False, **options
):
    """Solve a corrupted copy of the test MS whole, in four solution intervals of 2
    channels, and as the two blocks of CHANNEL_BLOCKS, with the standard channel range
    options of DP3, and join the blocks. Returns the h5parms of the whole band and the
    joined ones, by solve name. ``seeded`` seeds the blocks from the whole band and
    lets them iterate once."""
    frequencies = test_ms_info["frequencies"]
    nstations = len(test_ms_info["antennas"])
    rng = np.random.default_rng(5)
    phases = rng.uniform(-PHASE_RANGE, PHASE_RANGE, (nstations, 1, 2))
    phase_changes = rng.uniform(-PHASE_CHANGE_RANGE, PHASE_CHANGE_RANGE, (nstations, 1, 2))
    amplitudes = rng.uniform(*AMPLITUDE_RANGE, (nstations, 1, 2))

    def gains_at(channel_frequencies):
        band_position = ((channel_frequencies - frequencies[0]) / np.ptp(frequencies))[:, None]
        return amplitudes * np.exp(1j * (phases + phase_changes * band_position))

    full_ms = (tmp_path / "full.ms").as_posix()
    shutil.copytree(test_ms, full_ms)
    _write_corrupted_point_source(full_ms, point_source_skymodel, gains_at)
    full = _solve(
        full_ms,
        point_source_skymodel,
        CHANNEL_BLOCK_INTERVAL_CHANNELS,
        tmp_path / "full",
        **options,
    )
    if seeded:
        options.update(initialsolutions=full, maxiter=1)
    blocks = [
        _solve(
            full_ms,
            point_source_skymodel,
            CHANNEL_BLOCK_INTERVAL_CHANNELS,
            tmp_path / f"block{index}",
            first_channel=first,
            channel_count=count,
            **options,
        )
        for index, (first, count, _) in enumerate(CHANNEL_BLOCKS)
    ]
    joined = {name: (tmp_path / f"{name}_joined.h5parm").as_posix() for name in SOLVES}
    for name in SOLVES:
        concatenate_channel_block_h5parms(
            [h5parms[name] for h5parms in blocks], CHANNEL_BLOCKS, joined[name]
        )
    return full, joined


@pytest.mark.parametrize(
    "smoothnessconstraint, seeded, phase_tolerance",
    [
        pytest.param(None, False, 0.005, id="unsmoothed"),
        # The kept intervals of a block are smoothed with the same neighbours as in
        # the whole band, but the margin interval itself is smoothed with fewer, and
        # the smoothing is iterated, so the kept solutions differ a little (up to
        # about 7 mrad, depending on the DP3 build)
        pytest.param(CHANNEL_BLOCK_SMOOTHNESS_HZ, False, 0.01, id="smoothed"),
        pytest.param(None, True, 0.005, id="seeded-from-the-whole-band"),
    ],
)
def test_joined_channel_blocks_match_the_solutions_of_the_whole_band(
    test_ms,
    test_ms_info,
    point_source_skymodel,
    tmp_path,
    smoothnessconstraint,
    seeded,
    phase_tolerance,
):
    """Two blocks of 2 intervals that each read a margin of 1 interval, which holds
    all the intervals that the smoothing reaches. A block seeded from the h5parm of
    the whole band, which has an interval more than the block, takes the solutions at
    the nearest frequencies, which are those of its own intervals: seeded with the
    answer, a single iteration keeps it."""
    full, joined = _solve_whole_band_and_channel_blocks(
        test_ms,
        test_ms_info,
        point_source_skymodel,
        tmp_path,
        seeded=seeded,
        smoothnessconstraint=smoothnessconstraint,
    )

    for name in SOLVES:
        for soltab in ("phase000", "amplitude000") if name == "solve2" else ("phase000",):
            _assert_merged_matches_whole_band(joined[name], full[name], soltab, phase_tolerance)


def test_joined_channel_blocks_differ_where_the_smoothing_reaches_beyond_the_margin(
    test_ms, test_ms_info, point_source_skymodel, tmp_path
):
    """Why the margin matters: the whole band smooths an interval at the edge of a
    block with intervals that the block does not read."""
    full, joined = _solve_whole_band_and_channel_blocks(
        test_ms,
        test_ms_info,
        point_source_skymodel,
        tmp_path,
        smoothnessconstraint=OVERSIZED_SMOOTHNESS_HZ,
    )

    differences = _phase_differences(joined["solve1"], full["solve1"])
    assert np.max(np.abs(differences)) > 0.01


def _assert_merged_matches_whole_band(merged, full, soltab, phase_tolerance):
    if soltab == "phase000":
        np.testing.assert_allclose(_phase_differences(merged, full), 0.0, atol=phase_tolerance)
    else:
        values, full_values, solved = _matching_solutions(merged, full, soltab)
        np.testing.assert_allclose(values[solved], full_values[solved], rtol=5e-3)


def _phase_differences(merged, full):
    """The differences between the solved phases of two h5parms, relative to the
    first station, as each solve leaves an arbitrary phase per polarization that is
    common to all stations."""
    values, full_values, solved = _matching_solutions(merged, full, "phase000")
    differences = (values - values[:, :, :1]) - (full_values - full_values[:, :, :1])
    return np.angle(np.exp(1j * differences))[solved]


def _matching_solutions(merged, full, soltab):
    """The values of a soltab of two h5parms, after checking that they have the
    same frequencies and weights, and where they are solved."""
    values, weights, frequencies = _soltab(merged, soltab)
    full_values, full_weights, full_frequencies = _soltab(full, soltab)
    assert len(frequencies) == len(full_frequencies)
    np.testing.assert_allclose(frequencies, full_frequencies, rtol=1e-12)
    # The last station of the test MS is flagged, so DP3 flags its solutions.
    np.testing.assert_array_equal(weights, full_weights)
    solved = weights > 0
    assert solved.any(), f"No solutions in {merged}: {soltab}"
    return values, full_values, solved
