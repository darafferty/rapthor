"""Real DP3 checks for the calibration solve command.

These tests run the production calibration chunk task (``run_calibrate_chunk``)
with DP3 on the small test Measurement Set, with the data set equal to the
predicted sky model. They verify where the flux-scale normalization reaches the
solve model, that later solves start from the model with the solutions of the
earlier ones applied and that the solve leaves its input MS untouched, not the scientific quality of
the solutions.
"""

import shutil

import casacore.tables as pt
import numpy as np
import pytest
from astropy.coordinates import SkyCoord
from losoto.h5parm import h5parm

from rapthor.execution.calibrate.builders import calibrate_payload_from_inputs
from rapthor.execution.calibrate.collection import (
    collect_strategy_solve_h5parm,
    process_collected_solve_product,
)
from rapthor.execution.calibrate.solves import run_calibrate_chunk
from rapthor.execution.config import ExecutionConfig
from rapthor.lib.miscellaneous import convert_mjd2mvt
from rapthor.lib.records import directory_record
from rapthor.operations.calibrate.plan import (
    build_calibration_dp3_steps,
    build_calibration_preapply_steps,
    build_calibration_solve_plan,
)
from tests.conftest import write_scalar_h5parm
from tests.execution.conftest import TEST_DIRECTION_NAME, TEST_NORMALIZATION, requires_dp3

pytestmark = [pytest.mark.integration, requires_dp3]

# Diagonal gains solved against unscaled data come out at 1 / sqrt(normalization)
# when the model has been scaled by the normalization.
EXPECTED_NORMALIZED_AMPLITUDE = 1.0 / np.sqrt(TEST_NORMALIZATION)
# A DI amplitude pre-applied to the data through the stand-alone applycal step
# divides the data by its square, so the solved gains come out at its inverse.
TEST_DI_AMPLITUDE = 2.0
EXPECTED_PREAPPLIED_AMPLITUDE = 1.0 / TEST_DI_AMPLITUDE
# The default baseline-dependent averaging of calibration, in m: on the test MS, it
# averages the baselines shorter than 20 km in time and those shorter than 5 km in
# frequency
BDA_TIMEBASE = 20000.0
BDA_FREQUENCYBASE = 5000.0


def _solve_slot(slot, solve_type, mode, h5parm_path, **overrides):
    options = {
        "slot": slot,
        "solve_type": solve_type,
        "h5parm": h5parm_path.name,
        "h5parm_path": h5parm_path.as_posix(),
        "solint": 0,
        "mode": mode,
        "nchan": 0,
        "solutions_per_direction": [1],
        "smoothness_dd_factors": [1.0],
        "smoothnessconstraint": 0.0,
        "smoothnessreffrequency": None,
        "smoothnessrefdistance": None,
        "antennaconstraint": "[]",
        "keepmodel": None,
        "reusemodel": None,
        "datause": "full",
    }
    options.update(overrides)
    return options


def _solution_values(h5parm_path, soltab_name):
    """Return the unflagged values of a soltab in the sol000 solset."""
    with h5parm(h5parm_path) as solutions:
        soltab = solutions.getSolset("sol000").getSoltab(soltab_name)
        values = soltab.getValues()[0]
        weights = soltab.getValues(weight=True)[0]
    unflagged_values = values[weights > 0]
    assert unflagged_values.size > 0, f"No unflagged values in {h5parm_path}: {soltab_name}"
    return unflagged_values


@pytest.fixture(scope="module")
def calibrate(predicted_model_ms, test_ms_info, point_source_skymodel, tmp_path_factory):
    """Return a function that runs a fast-phase plus slow-gain chunk with DP3.

    The function takes a name and the normalization h5parm (or None) and returns
    the paths of the fast-phase and slow-gain h5parms written by DP3. With a
    ``di_h5parm`` its amplitudes are pre-applied to the data through the
    stand-alone applycal step, as the pipeline does for DI solutions. With
    ``averaging_steps`` (time slots, channels) the data are averaged before the
    solves, which then solve every averaged sample. With ``channel_step`` (step,
    first channel) the solves use one of every step channels after averaging.
    With ``bda`` (time base, frequency base) the data are averaged with BDA over
    at most 2 time slots. ``initial_h5parms`` (fast phase, slow gain) start the
    solves from earlier solutions. ``starttime`` and ``ntimes`` select a time chunk.
    ``solve_options`` override the options of both solves, and ``maxiter`` limits
    their iterations.
    The step chain comes from the production plan builder.
    """

    def run(
        name,
        normalize_h5parm,
        *,
        msin=None,
        di_h5parm=None,
        averaging_steps=None,
        channel_step=None,
        bda=None,
        initial_h5parms=None,
        solve_options=None,
        starttime=None,
        ntimes=0,
        maxiter=100,
    ):
        workdir = tmp_path_factory.mktemp(name)
        fast = workdir / "fast_phase_0.h5parm"
        slow = workdir / "slow_gain_0.h5parm"
        bda_timebase, bda_frequencybase = bda or (0, 0)
        dp3_steps = build_calibration_dp3_steps(
            bda_timebase,
            bda_frequencybase,
            all_channels_regular=True,
            use_image_based_predict=False,
            solve_steps=["solve1", "solve2"],
            preapply_solutions=(di_h5parm is not None or normalize_h5parm is not None),
            average_visibilities=averaging_steps is not None,
        )
        if di_h5parm is None:
            if normalize_h5parm is None:
                applycal_steps = None
            else:
                applycal_steps = "[normalization]"
        else:
            if normalize_h5parm is None:
                applycal_steps = "[slowgain]"
            else:
                applycal_steps = "[normalization, slowgain]"

        payload = {
            "mode": "dd",
            "calibration_kind": "dd_phase_slow",
            "pipeline_working_dir": workdir.as_posix(),
            "data_colname": "DATA",
            "modeldatacolumn": None,
            "dp3_steps": f"[{','.join(dp3_steps)}]",
            "image_based_predict": False,
            "wsclean_predict": False,
            "max_threads": 2,
            "maxiter": maxiter,
            "llssolver": "qr",
            "propagatesolutions": False,
            "solveralgorithm": "directionsolve",
            "solverlbfgs_dof": 200.0,
            "solverlbfgs_iter": 4,
            "solverlbfgs_minibatches": 1,
            "stepsize": 0.2,
            "stepsigma": 0.0,
            "tolerance": 1e-6,
            "uvlambdamin": 0.0,
            "correctfreqsmearing": False,
            "correcttimesmearing": False,
            "sourcedb": point_source_skymodel,
            "directions": [TEST_DIRECTION_NAME],
            "onebeamperpatch": True,
            "parallelbaselines": False,
            "sagecalpredict": False,
            "applycal_steps": applycal_steps,
            "applycal_h5parm": di_h5parm,
            "fulljones_h5parm": None,
            "normalize_h5parm": normalize_h5parm,
            "bda_timebase": bda_timebase,
            "bda_frequencybase": bda_frequencybase,
        }
        chunk = {
            "msin": predicted_model_ms if msin is None else msin,
            "starttime": test_ms_info["starttime"] if starttime is None else starttime,
            "ntimes": ntimes,
            "solve_slots": [
                _solve_slot(1, "fast_phase", "scalarphase", fast, keepmodel="True"),
                _solve_slot(2, "slow_gains", "diagonal", slow, reusemodel="[solve1.*]"),
            ],
        }
        if averaging_steps is not None:
            chunk["average_timestep"], chunk["average_freqstep"] = averaging_steps
            for slot in chunk["solve_slots"]:
                slot["solint"] = slot["nchan"] = 1
        if channel_step is not None:
            chunk["channel_step"], chunk["first_channel"] = channel_step
            frequencies = test_ms_info["frequencies"]
            chunk["channel_spacing"] = (frequencies[1] - frequencies[0]) * (
                averaging_steps[1] if averaging_steps else 1
            )
        if bda is not None:
            chunk["bda_maxinterval"] = 2.5 * (test_ms_info["times"][1] - test_ms_info["times"][0])
            # One channel per solution interval of 4 input channels, as Rapthor sets it
            chunk["bda_minchannels"] = len(test_ms_info["frequencies"]) // 4
        for slot, initial_h5parm in zip(chunk["solve_slots"], initial_h5parms or ()):
            slot["initialsolutions_h5parm"] = initial_h5parm
        for slot in chunk["solve_slots"]:
            slot.update(solve_options or {})
        records = run_calibrate_chunk(payload, chunk)
        return records["solve1"]["path"], records["solve2"]["path"]

    return run


def test_slow_gain_amplitudes_are_unity_without_normalization(calibrate):
    fast, slow = calibrate("plain", None)

    np.testing.assert_allclose(_solution_values(fast, "phase000"), 0.0, atol=0.02)
    np.testing.assert_allclose(_solution_values(slow, "amplitude000"), 1.0, rtol=1e-4)


def test_slow_gain_amplitudes_absorb_the_inverse_normalization(calibrate, normalization_h5parm):
    """The normalized model reaches the slow-gain solve through the data."""
    fast, slow = calibrate("normalized", normalization_h5parm)

    # A per-frequency scalar on the data leaves the phase-only solve unchanged.
    np.testing.assert_allclose(_solution_values(fast, "phase000"), 0.0, atol=0.02)
    np.testing.assert_allclose(
        _solution_values(slow, "amplitude000"), EXPECTED_NORMALIZED_AMPLITUDE, rtol=1e-4
    )


def test_preapply_chain_leaves_the_input_ms_unchanged(
    calibrate, predicted_model_ms, test_ms_info, tmp_path
):
    """The stand-alone applycal step must not write corrected data back to msin.

    DP3 appends an in-place MS update when msout is empty and a step provides
    data. The calibration input can be an original input MS, so the chain must
    only read it.
    """
    antennas = test_ms_info["antennas"]
    di_h5parm = write_scalar_h5parm(
        tmp_path / "di_solutions.h5",
        antennas,
        with_amplitudes=True,
        amplitudes=TEST_DI_AMPLITUDE,
        directions=[TEST_DIRECTION_NAME],
        times=test_ms_info["times"],
        frequencies=test_ms_info["frequencies"],
    )
    msin = tmp_path / "input.ms"
    shutil.copytree(predicted_model_ms, msin)
    with pt.table(msin.as_posix(), ack=False) as table:
        data_before = table.getcol("DATA")

    _, slow = calibrate("preapply", None, msin=msin.as_posix(), di_h5parm=di_h5parm)

    with pt.table(msin.as_posix(), ack=False) as table:
        np.testing.assert_array_equal(table.getcol("DATA"), data_before)
    # The solve itself did see the pre-applied normalization.
    np.testing.assert_allclose(
        _solution_values(slow, "amplitude000"), EXPECTED_PREAPPLIED_AMPLITUDE, rtol=1e-4
    )


def test_solves_on_averaged_data_give_one_solution_per_averaged_sample(calibrate, test_ms_info):
    """DP3 counts the solution intervals after the averaging step in averaged samples."""
    fast, slow = calibrate("averaged", None, averaging_steps=(2, 4))

    with h5parm(fast) as solutions:
        soltab = solutions.getSolset("sol000").getSoltab("phase000")
        assert len(soltab.time) == len(test_ms_info["times"]) / 2
        assert len(soltab.freq) == len(test_ms_info["frequencies"]) / 4
    np.testing.assert_allclose(_solution_values(fast, "phase000"), 0.0, atol=0.02)
    np.testing.assert_allclose(_solution_values(slow, "amplitude000"), 1.0, rtol=1e-4)


def _solution_frequencies(h5parm_path):
    with h5parm(h5parm_path) as solutions:
        return solutions.getSolset("sol000").getSoltab("phase000").freq


@pytest.mark.usefixtures("requires_dp3_channel_step")
@pytest.mark.parametrize(
    "averaging_steps, channel_step, bda",
    [
        # Channels 0, 2, 4 and 6 in solution intervals of 2 of them, whose solutions
        # DP3 places half a channel below the intervals of all channels
        pytest.param(None, (2, 0), None, id="reader"),
        # Channels 1, 3, 5 and 7, half a channel above
        pytest.param(None, (2, 1), None, id="reader-second-set"),
        # Averaged channels 0-1 and 4-5 of the 4 averaged channels, one per interval
        pytest.param((1, 2), (2, 0), None, id="filter-after-averager"),
        # BDA averages the thinned channels of the short baselines down to one per
        # solution interval. The longest baselines keep theirs, which DDECal counts
        # its solution intervals in, and it places the solutions as for regular data
        pytest.param(None, (2, 0), (1e5, 2e4), id="reader-with-bda"),
        pytest.param(None, (2, 1), (1e5, 2e4), id="reader-second-set-with-bda"),
    ],
)
def test_thinned_solves_use_every_nth_channel(
    calibrate, predicted_model_ms, test_ms_info, averaging_steps, channel_step, bda
):
    """Thinned solves give their solutions at the centers of the solution intervals of
    all channels, which they are moved to from the mean frequency of the channels used."""
    with pt.table(predicted_model_ms, ack=False) as table:
        data_before = table.getcol("DATA")
    # Solution intervals of 4 input channels: 2 thinned channels, or 1 averaged one
    solve_options = None if averaging_steps else {"nchan": 2}

    fast, slow = calibrate(
        f"thinned_{len(averaging_steps or ())}_{channel_step[1]}_{bda is not None}",
        None,
        averaging_steps=averaging_steps,
        channel_step=channel_step,
        bda=bda,
        solve_options=solve_options,
    )

    frequencies = test_ms_info["frequencies"]
    np.testing.assert_allclose(
        _solution_frequencies(fast), [frequencies[:4].mean(), frequencies[4:].mean()]
    )
    np.testing.assert_allclose(_solution_values(fast, "phase000"), 0.0, atol=0.02)
    np.testing.assert_allclose(_solution_values(slow, "amplitude000"), 1.0, rtol=1e-4)
    with pt.table(predicted_model_ms, ack=False) as table:
        np.testing.assert_array_equal(table.getcol("DATA"), data_before)


@pytest.mark.usefixtures("requires_dp3_channel_step")
def test_thinned_chunks_give_solutions_on_one_frequency_axis(calibrate, test_ms_info, tmp_path):
    """The thinned chunks of a calibration solve the same channels, so their collected
    solutions have the frequencies of the solution intervals of all channels."""
    times = test_ms_info["times"]
    fast_phases = []
    for first_time in (0, 3):
        fast, _ = calibrate(
            f"thinned_chunk_{first_time}",
            None,
            channel_step=(2, 0),
            # Solution intervals of 2 of the 4 channels kept, and of 1 time slot
            solve_options={"nchan": 2, "solint": 1},
            starttime=convert_mjd2mvt(times[first_time] - (times[1] - times[0]) / 100),
            ntimes=3,
        )
        fast_phases.append(fast)
    collected = tmp_path / "fast_phases.h5parm"
    payload = {
        "mode": "dd",
        "pipeline_working_dir": tmp_path.as_posix(),
        "collected_h5parms": {"solve1": {"filename": collected.name, "path": collected.as_posix()}},
    }

    collect_strategy_solve_h5parm(
        payload,
        [{"solve1": {"path": path}} for path in fast_phases],
        {"slot": 1, "solve_type": "fast_phase"},
        ExecutionConfig(task_runner="sync"),
    )

    frequencies = test_ms_info["frequencies"]
    with h5parm(collected.as_posix()) as solutions:
        soltab = solutions.getSolset("sol000").getSoltab("phase000")
        np.testing.assert_allclose(soltab.freq, [frequencies[:4].mean(), frequencies[4:].mean()])
        assert len(soltab.time) == len(times)
        # No chunk lacks a frequency of another, so stations are flagged at all times
        # and frequencies or at none
        weights = soltab.getValues(weight=True)[0]
        station_weights = np.moveaxis(weights, soltab.getAxesNames().index("ant"), 0)
        station_weights = station_weights.reshape(len(station_weights), -1)
        np.testing.assert_array_equal(station_weights.min(axis=1), station_weights.max(axis=1))
        assert station_weights.max() > 0


# Phase (rad) and amplitude of the seed solutions, which a seeded solve keeps: the
# phase common to all stations is not constrained by the data, and a single
# iteration moves the amplitude only part of the way to 1
SEED_PHASE = 0.3
SEED_AMPLITUDE = 1.5


def _set_seed_solutions(h5parm_path, soltab_name, value):
    with h5parm(h5parm_path, readonly=False) as solutions:
        soltab = solutions.getSolset("sol000").getSoltab(soltab_name)
        soltab.setValues(np.full(soltab.val.shape, value))


@pytest.mark.usefixtures("requires_dp3_channel_step")
def test_thinned_solutions_seed_a_solve_of_all_channels(calibrate):
    """The solutions of a thinned cycle start the solves of the final cycle, which have
    the same frequencies."""
    thinned = calibrate("thinned_seed", None, channel_step=(2, 0), solve_options={"nchan": 2})
    _set_seed_solutions(thinned[0], "phase000", SEED_PHASE)
    _set_seed_solutions(thinned[1], "phase000", 0.0)
    _set_seed_solutions(thinned[1], "amplitude000", SEED_AMPLITUDE)

    fast, slow = calibrate(
        "seeded", None, initial_h5parms=thinned, solve_options={"nchan": 4}, maxiter=1
    )

    np.testing.assert_array_equal(_solution_frequencies(thinned[0]), _solution_frequencies(fast))
    # Unseeded solves would start from, and stay near, phases of 0 and amplitudes of 1
    np.testing.assert_allclose(_solution_values(fast, "phase000"), SEED_PHASE, atol=0.02)
    assert np.all(_solution_values(slow, "amplitude000") > 1.1)


# Largest station phase (rad) that corrupts the data of the solve-chaining tests.
INJECTED_PHASE_RANGE = 1.0
# Offset (rad) of the second model source from the phase centre, in l and m.
SECOND_SOURCE_OFFSET = 0.01


def _point_source_visibilities(uvw, frequencies, offset):
    """Return unpolarized 1 Jy point-source visibilities, as XX, XY, YX, YY."""
    wavelengths = 2.99792458e8 / frequencies
    phase = -2.0 * np.pi * (uvw[:, 0:1] * offset + uvw[:, 1:2] * offset) / wavelengths
    stokes_i = np.exp(1j * phase).astype(np.complex64)
    visibilities = np.zeros((*stokes_i.shape, 4), dtype=np.complex64)
    visibilities[..., 0] = visibilities[..., 3] = stokes_i
    return visibilities


@pytest.fixture(scope="module")
def model_columns_ms(test_ms, test_ms_info, tmp_path_factory):
    """Return an MS with model columns and phase-corrupted data.

    The facet_1 and facet_2 columns stand in for the WSClean prediction of two
    facets, and MODEL_DATA for the DI prediction of both. DATA holds their sum
    corrupted by known station phases, so that a first phase solve recovers the
    phases and leaves nothing for the later solves to find. The Patch_2 and
    Patch_10 columns hold the same two facets under names whose sorted order is
    not the order of their positions.
    """
    msin = tmp_path_factory.mktemp("model_columns") / "model_columns.ms"
    shutil.copytree(test_ms, msin)
    antennas = test_ms_info["antennas"]
    station_phases = np.random.default_rng(1).uniform(
        -INJECTED_PHASE_RANGE, INJECTED_PHASE_RANGE, len(antennas)
    )
    with pt.table(msin.as_posix(), readonly=False, ack=False) as table:
        uvw = table.getcol("UVW")
        frequencies = test_ms_info["frequencies"]
        models = {
            "facet_1": _point_source_visibilities(uvw, frequencies, 0.0),
            "facet_2": _point_source_visibilities(uvw, frequencies, SECOND_SOURCE_OFFSET),
        }
        models["MODEL_DATA"] = models["facet_1"] + models["facet_2"]
        models["Patch_2"], models["Patch_10"] = models["facet_1"], models["facet_2"]
        for column, model in models.items():
            table.addcols(
                pt.maketabdesc(pt.makearrcoldesc(column, 0j, ndim=2, valuetype="complex"))
            )
            table.putcol(column, model)
        gains = np.exp(
            1j
            * (station_phases[test_ms_info["antenna1"]] - station_phases[test_ms_info["antenna2"]])
        )
        table.putcol("DATA", gains[:, None, None] * models["MODEL_DATA"])
        table.putcol("FLAG", np.zeros_like(table.getcol("FLAG")))
    return msin.as_posix(), dict(zip(antennas, station_phases))


def _relative_solutions(h5parm_path, soltab_name, reference_antenna):
    """Return solutions per station, relative to a reference station for phases."""
    with h5parm(h5parm_path) as solutions:
        soltab = solutions.getSolset("sol000").getSoltab(soltab_name)
        axes = soltab.getAxesNames()
        values = np.moveaxis(soltab.getValues()[0], axes.index("ant"), 0)
        antennas = [str(name) for name in soltab.getAxisValues("ant")]
    if soltab_name.startswith("phase"):
        values = np.angle(np.exp(1j * (values - values[antennas.index(reference_antenna)])))
    return dict(zip(antennas, values))


def _calibrate_payload(tmp_path, msin, test_ms_info, mode, solves, **options):
    """Return a calibration payload made by the production plan and payload builders.

    Every solve covers the whole chunk. ``options`` are ``wsclean_predict``, a
    ``di_h5parm`` to pre-apply, a ``normalize_h5parm`` to request, ``bda`` to average
    the data and model with the default baseline-dependent averaging of calibration,
    ``initialsolutions`` (an h5parm for each slot) to seed the solves and ``maxiter``.
    """
    wsclean_predict = options.get("wsclean_predict", False)
    bda = options.get("bda", False)
    solve_plan = build_calibration_solve_plan(mode, solves)
    preapply_steps = build_calibration_preapply_steps(
        mode,
        has_di_h5parm=options.get("di_h5parm") is not None,
        has_fulljones_h5parm=False,
        apply_amplitudes=False,
        apply_normalizations=options.get("normalize_h5parm") is not None,
    )
    dp3_steps = build_calibration_dp3_steps(
        BDA_TIMEBASE if bda else 0,
        BDA_FREQUENCYBASE if bda else 0,
        all_channels_regular=True,
        use_image_based_predict=False,
        solve_steps=[solve.step for solve in solve_plan],
        preapply_solutions=bool(preapply_steps),
    )
    input_parms = {
        "timechunk_filename": [directory_record(msin)],
        "starttime": [test_ms_info["starttime"]],
        "ntimes": [0],
        "data_colname": "DATA",
        "modeldatacolumn": None if wsclean_predict else "[MODEL_DATA]",
        "use_wsclean_predict": wsclean_predict,
        "dp3_steps": f"[{','.join(dp3_steps)}]",
        "applycal_steps": f"[{','.join(preapply_steps)}]" if preapply_steps else None,
        "applycal_h5parm": options.get("di_h5parm"),
        "normalize_h5parm": options.get("normalize_h5parm"),
        "max_threads": 2,
        "maxiter": options.get("maxiter", 100),
        "llssolver": "qr",
        "propagatesolutions": False,
        "solveralgorithm": "directionsolve",
        "solverlbfgs_dof": 200.0,
        "solverlbfgs_iter": 4,
        "solverlbfgs_minibatches": 1,
        "stepsize": 0.2,
        "stepsigma": 0.0,
        "tolerance": 1e-6,
        "uvlambdamin": 0.0,
        "correctfreqsmearing": False,
        "correcttimesmearing": False,
        "combined_phase_1_2_h5parm": "combined_phases.h5parm",
        "combined_h5parms": "combined_solutions.h5parm",
        "max_normalization_delta": 0.3,
        "scale_normalization_delta": "False",
        "phase_center_ra": test_ms_info["ra"],
        "phase_center_dec": test_ms_info["dec"],
    }
    if bda:
        input_parms.update(
            {
                "bda_timebase": BDA_TIMEBASE,
                "bda_frequencybase": BDA_FREQUENCYBASE,
                # Up to the whole chunk, the solution interval of every solve
                "bda_maxinterval": [60.0],
                "bda_minchannels": [1],
            }
        )
    if wsclean_predict:
        # Only the prediction, which this test does without WSClean, reads these.
        input_parms.update(
            {
                "calibration_skymodel_file": "unused.skymodel",
                "model_image_root": "calibration_model",
                "model_image_ra_dec": ["0.0", "0.0"],
                "model_image_imsize": [64, 64],
                "model_image_cellsize": 0.01,
                "model_image_frequency_bandwidth": [1.3e8, 1.0e6],
                "num_spectral_terms": 1,
                "ra_mid": 0.0,
                "dec_mid": 0.0,
                "facet_region_width_ra": 1.0,
                "facet_region_width_dec": 1.0,
                "facet_region_file": "facets.reg",
            }
        )
    for solve in solve_plan:
        slot = solve.slot
        input_parms.update(
            {
                f"output_solve{slot}_h5parm": solve.output_h5parms(1),
                f"collected_solve{slot}_h5parm": solve.collected_h5parm,
                f"solve{slot}_type": solve.solve_type,
                f"solve{slot}_mode": solve.mode,
                f"solve{slot}_solution_label": solve.solution_label,
                f"solve{slot}_medium_index": solve.medium_index,
                f"solint_solve{slot}_timestep": [0],
                f"solint_solve{slot}_freqstep": [0],
            }
        )
        if slot in options.get("initialsolutions", {}):
            input_parms[f"solve{slot}_initialsolutions_h5parm"] = options["initialsolutions"][slot]
    return calibrate_payload_from_inputs(mode, input_parms, tmp_path.as_posix())


def _run_wsclean_model_solves(model_columns_ms, test_ms_info, tmp_path, **options):
    """Run fast- and medium-phase solves on the facet model columns.

    Return the phases of the two solves, relative to the first station.
    """
    msin, _ = model_columns_ms
    payload = _calibrate_payload(
        tmp_path,
        msin,
        test_ms_info,
        "dd",
        ["fast_phase", "medium_phase"],
        wsclean_predict=True,
        **options,
    )
    # The flow names the model columns once WSClean has predicted them.
    payload["modeldatacolumn"] = "[facet_1,facet_2]"
    records = run_calibrate_chunk(payload, payload["chunks"][0])
    reference = test_ms_info["antennas"][0]
    return [
        _relative_solutions(records[f"solve{slot}"]["path"], "phase000", reference)
        for slot in (1, 2)
    ]


def _assert_phases_match_the_injected_phases(solved, injected_phases, reference):
    for antenna, phase in injected_phases.items():
        expected = np.angle(np.exp(1j * (phase - injected_phases[reference])))
        np.testing.assert_allclose(solved[antenna], expected, atol=0.01)


def test_wsclean_model_solves_start_from_the_model_with_earlier_solutions_applied(
    model_columns_ms, test_ms_info, tmp_path
):
    """A second phase solve on the WSClean path finds no phases left to solve.

    Without solve chaining, the second solve reads the model columns again and
    recovers the full injected phases a second time.
    """
    _, injected_phases = model_columns_ms

    fast, medium = _run_wsclean_model_solves(model_columns_ms, test_ms_info, tmp_path)

    _assert_phases_match_the_injected_phases(fast, injected_phases, test_ms_info["antennas"][0])
    for phases in medium.values():
        np.testing.assert_allclose(phases, 0.0, atol=0.01)


def test_wsclean_model_solves_with_bda_start_from_the_model_with_earlier_solutions_applied(
    model_columns_ms, test_ms_info, tmp_path
):
    """BDA averages the WSClean model columns with the data, so the solves find the
    same phases as without it, and the second solve finds none left."""
    _, injected_phases = model_columns_ms

    fast, medium = _run_wsclean_model_solves(model_columns_ms, test_ms_info, tmp_path, bda=True)

    _assert_phases_match_the_injected_phases(fast, injected_phases, test_ms_info["antennas"][0])
    for phases in medium.values():
        np.testing.assert_allclose(phases, 0.0, atol=0.01)


def _run_dd_fast_phase_solve(model_columns_ms, test_ms_info, tmp_path, **options):
    """Run a DD fast-phase solve on the model columns, read with the data as on the
    WSClean path; return the h5parm and its phases."""
    msin, _ = model_columns_ms
    tmp_path.mkdir()
    payload = _calibrate_payload(
        tmp_path, msin, test_ms_info, "dd", ["fast_phase"], wsclean_predict=True, **options
    )
    # The flow names the model columns once WSClean has predicted them.
    payload["modeldatacolumn"] = "[facet_1,facet_2]"
    h5parm_path = run_calibrate_chunk(payload, payload["chunks"][0])["solve1"]["path"]
    return h5parm_path, _relative_solutions(h5parm_path, "phase000", test_ms_info["antennas"][0])


def test_bda_solve_starts_from_its_initial_solutions(model_columns_ms, test_ms_info, tmp_path):
    """A BDA solve of one iteration, seeded with the solutions of a full solve, keeps
    them. DP3 builds without commit 31211497 ignore the seeds of BDA solves and are
    left far from the injected phases after one iteration, as the unseeded solve is.

    The model is read with the data, so that BDA averages it: DDECal reads a model
    named by ``modeldatacolumns`` at the full resolution, and so cannot use it with
    BDA."""
    _, injected_phases = model_columns_ms
    reference = test_ms_info["antennas"][0]
    seeds, _ = _run_dd_fast_phase_solve(model_columns_ms, test_ms_info, tmp_path / "full")

    _, seeded = _run_dd_fast_phase_solve(
        model_columns_ms,
        test_ms_info,
        tmp_path / "seeded",
        bda=True,
        maxiter=1,
        initialsolutions={1: seeds},
    )
    _, unseeded = _run_dd_fast_phase_solve(
        model_columns_ms, test_ms_info, tmp_path / "unseeded", bda=True, maxiter=1
    )

    _assert_phases_match_the_injected_phases(seeded, injected_phases, reference)
    errors = [
        np.abs(np.angle(np.exp(1j * (unseeded[antenna] - (phase - injected_phases[reference])))))
        for antenna, phase in injected_phases.items()
    ]
    assert np.max(errors) > 0.1


def _offset_position(test_ms_info, offset):
    """Return the RA and Dec (rad) of a source offset by ``offset`` in l and m."""
    dec0 = test_ms_info["dec"]
    n = np.sqrt(1.0 - 2.0 * offset**2)
    dec = np.arcsin(offset * np.cos(dec0) + n * np.sin(dec0))
    ra = test_ms_info["ra"] + np.arctan2(offset, n * np.cos(dec0) - offset * np.sin(dec0))
    return ra, dec


def test_wsclean_model_solutions_are_given_the_patch_positions(
    model_columns_ms, test_ms_info, tmp_path
):
    """The collected solutions of the WSClean model columns hold the patch positions.

    DDECal has no sky position for a model read from a data column, so the
    collection sets them from the calibration sky model. The sorted patch names
    are not in the order of their positions, so a lookup by index would swap them.
    """
    msin, _ = model_columns_ms
    positions = {
        "Patch_2": _offset_position(test_ms_info, 0.0),
        "Patch_10": _offset_position(test_ms_info, SECOND_SOURCE_OFFSET),
    }
    skymodel = tmp_path / "calibration.skymodel"
    lines = ["FORMAT = Name, Type, Patch, Ra, Dec, I"]
    for name, (ra, dec) in positions.items():
        coord = SkyCoord(ra, dec, unit="rad")
        ra_text = coord.ra.to_string(unit="hourangle", sep=":", precision=6)
        dec_text = coord.dec.to_string(unit="deg", sep=".", precision=6, alwayssign=True)
        lines += [
            f" , , {name}, {ra_text}, {dec_text}",
            f"{name}_s, POINT, {name}, {ra_text}, {dec_text}, 1.0",
        ]
    skymodel.write_text("\n".join(lines) + "\n")
    payload = _calibrate_payload(
        tmp_path, msin, test_ms_info, "dd", ["fast_phase"], wsclean_predict=True
    )
    # The flow names the model columns, and the calibration patches, in sorted order.
    payload["modeldatacolumn"] = "[Patch_10,Patch_2]"
    payload["calibrator_patch_names"] = sorted(positions)
    payload["sourcedb"] = skymodel.as_posix()
    chunk = payload["chunks"][0]

    records = run_calibrate_chunk(payload, chunk)
    collected = collect_strategy_solve_h5parm(
        payload, [records], chunk["solve_slots"][0], ExecutionConfig(task_runner="sync")
    )
    processed = process_collected_solve_product(payload, collected)

    with h5parm(processed["combine_record"]["path"]) as solutions:
        # DP3 6.6 writes the direction names in brackets, later versions without
        sources = {
            name.strip("[]"): position
            for name, position in solutions.getSolset("sol000").getSou().items()
        }
    assert sorted(sources) == ["Patch_10", "Patch_2"]
    for name, position in positions.items():
        np.testing.assert_allclose(sources[name], position, atol=1e-6)


def test_wsclean_model_solves_run_when_normalization_is_requested(
    model_columns_ms, test_ms_info, normalization_h5parm, tmp_path
):
    """The stand-alone applycal step applies the normalization to the data.

    DP3 stopped with "Wrong direction name." when that step applied it to the
    model data that msin reads from columns instead.
    """
    _, injected_phases = model_columns_ms
    di_h5parm = write_scalar_h5parm(
        tmp_path / "di_solutions.h5",
        test_ms_info["antennas"],
        directions=[TEST_DIRECTION_NAME],
        times=test_ms_info["times"],
        frequencies=test_ms_info["frequencies"],
    )

    fast, medium = _run_wsclean_model_solves(
        model_columns_ms,
        test_ms_info,
        tmp_path,
        di_h5parm=di_h5parm,
        normalize_h5parm=normalization_h5parm,
    )

    _assert_phases_match_the_injected_phases(fast, injected_phases, test_ms_info["antennas"][0])
    for phases in medium.values():
        np.testing.assert_allclose(phases, 0.0, atol=0.01)


def test_di_model_column_solves_start_from_the_model_with_earlier_solutions_applied(
    model_columns_ms, test_ms_info, tmp_path
):
    """The DI medium-phase and slow-gain solves find no corrections left to solve."""
    msin, injected_phases = model_columns_ms
    payload = _calibrate_payload(
        tmp_path, msin, test_ms_info, "di", ["fast_phase", "medium_phase", "slow_gains"]
    )

    records = run_calibrate_chunk(payload, payload["chunks"][0])

    reference = test_ms_info["antennas"][0]
    fast, medium, slow = (records[f"solve{slot}"]["path"] for slot in (1, 2, 3))
    _assert_phases_match_the_injected_phases(
        _relative_solutions(fast, "phase000", reference), injected_phases, reference
    )
    for h5parm_path in (medium, slow):
        for phases in _relative_solutions(h5parm_path, "phase000", reference).values():
            np.testing.assert_allclose(phases, 0.0, atol=0.01)
    for amplitudes in _relative_solutions(slow, "amplitude000", reference).values():
        np.testing.assert_allclose(amplitudes, 1.0, rtol=1e-3)
