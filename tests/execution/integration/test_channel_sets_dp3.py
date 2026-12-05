"""Real DP3 check of the merge of channel-set solutions.

The test MS is solved once over all its channels and once as two interleaved
channel sets, whose solutions are moved to the centres of the solution intervals
of all channels and merged, as in the pipeline, and the merged solutions are
compared with those of the whole band. The sets are cut by hand from
single-channel copies, so that DP3 does not need ``msin.chanstep``, or selected
by DP3 with it, as the pipeline does, without and with frequency averaging.
"""

import shutil
import subprocess

import casacore.tables as pt
import numpy as np
import pytest
from losoto.h5parm import h5parm

from rapthor.execution.calibrate.channel_sets import merge_channel_set_h5parms
from rapthor.execution.calibrate.solves import (
    shift_solution_frequencies,
    thinned_solution_frequency_offset,
)
from rapthor.execution.commands import dp3_channel_step_options
from tests.execution.conftest import TEST_DIRECTION_NAME, requires_dp3

pytestmark = [pytest.mark.integration, requires_dp3]

CHANNEL_SETS = 2
# Channels per solution block of the whole band; a set has CHANNEL_SETS times fewer.
BLOCK_CHANNELS = 4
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


def _solve(ms, sourcedb, nchan, workdir, *, average_freqstep=1, channel_step=1, first_channel=0):
    """Run the chained solves and return their h5parms.

    As in Rapthor's calibration commands, the first solve predicts its model and
    keeps it with its solutions applied, and the second solves against that
    model, so that each set's second solve depends on its own first. The data are
    averaged by ``average_freqstep`` channels and then thinned to one of every
    ``channel_step`` channels from ``first_channel``, with the options of the
    pipeline.
    """
    workdir.mkdir()
    h5parms = {name: (workdir / f"{name}.h5parm").as_posix() for name in SOLVES}
    # The null step ends the chain, as an averaged MS cannot be updated
    steps = (["avg"] if average_freqstep > 1 else []) + list(SOLVES) + ["null"]
    steps, thinning = dp3_channel_step_options(
        f"[{','.join(steps)}]",
        average_freqstep=average_freqstep,
        channel_step=channel_step,
        first_channel=first_channel,
    )
    arguments = [
        f"msin={ms}",
        "msout=",
        f"steps={steps}",
        *(f"{key}={value}" for key, value in thinning),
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
            f"{name}.maxiter=200",
            f"{name}.tolerance=1e-8",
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
            [h5parms[name] for h5parms in sets], merged, channel_sets=CHANNEL_SETS
        )

        for soltab in ("phase000", "amplitude000") if name == "solve2" else ("phase000",):
            _assert_merged_matches_whole_band(merged, full[name], soltab, phase_tolerance)


def _assert_merged_matches_whole_band(merged, full, soltab, phase_tolerance):
    values, weights, frequencies = _soltab(merged, soltab)
    full_values, full_weights, full_frequencies = _soltab(full, soltab)
    assert len(frequencies) == 2
    np.testing.assert_allclose(frequencies, full_frequencies, rtol=1e-12)
    # The last station of the test MS is flagged, so DP3 flags its solutions.
    np.testing.assert_array_equal(weights, full_weights)
    solved = weights > 0
    assert solved.any(), f"No solutions in {merged}: {soltab}"
    if soltab == "phase000":
        # Each solve leaves an arbitrary phase per polarization, common to all
        # stations, so compare the phases relative to the first station.
        differences = (values - values[:, :, :1]) - (full_values - full_values[:, :, :1])
        np.testing.assert_allclose(
            np.angle(np.exp(1j * differences))[solved], 0.0, atol=phase_tolerance
        )
    else:
        np.testing.assert_allclose(values[solved], full_values[solved], rtol=5e-3)
