import shutil
from pathlib import Path

import casacore.tables as pt
import lsmtool
import numpy as np
import pytest
from losoto.h5parm import h5parm
from matplotlib import pyplot as plt

from rapthor.execution.pipeline.lifecycle import chunk_observations, rechunk_observations
from rapthor.lib.field import Field, _ensure_skymodel_write_units
from rapthor.lib.observation import Observation
from rapthor.lib.strategy import check_and_adjust_parameters, set_user_strategy
from rapthor.operations.predict import Predict
from tests.conftest import copy_ms_to_later_epoch, copy_ms_to_next_band, write_scalar_h5parm


@pytest.fixture
def field(parset_for_field_test):

    field = Field(parset_for_field_test)
    field.fast_timestep_sec = 32.0
    field.update_skymodels(1, True, target_flux=0.2)
    field.set_obs_parameters()
    field.define_imaging_sectors()
    field.define_outlier_sectors(1)
    yield field


@pytest.fixture
def calibration_strategy_field():
    field = Field.__new__(Field)
    field.calibration_strategy = None
    return field


@pytest.fixture
def corrected_data_ms(test_ms, tmp_path):
    """A copy of the test MS with a CORRECTED_DATA column, which the test MS lacks."""
    target_ms = tmp_path / "corrected_data.ms"
    shutil.copytree(test_ms, target_ms)
    with pt.table(str(target_ms), readonly=False, ack=False) as table:
        table.addcols(pt.makecoldesc("CORRECTED_DATA", table.getcoldesc("DATA")))
        table.putcol("CORRECTED_DATA", table.getcol("DATA"))
    return target_ms


@pytest.fixture
def corrected_data_parset(parset_for_field_test, corrected_data_ms):
    """A parset that reads the input data from CORRECTED_DATA in corrected_data_ms."""
    return {
        **parset_for_field_test,
        "data_colname": "CORRECTED_DATA",
        "mss": [str(corrected_data_ms)],
    }


def test_scan_observations(field):
    assert field.fwhm_ra_deg == 4.500843683229519


def test_scan_observations_uses_mean_station_diameter(
    parset_for_field_test,
    test_ms,
    tmp_path,
):
    second_ms = copy_ms_to_next_band(test_ms, tmp_path / "different_diameter.ms")

    with pt.table(f"{test_ms}::ANTENNA", ack=False) as table:
        first_diameter = float(table.getcol("DISH_DIAMETER")[0])
    with pt.table(f"{second_ms}::ANTENNA", readonly=False, ack=False) as table:
        table.putcol("DISH_DIAMETER", table.getcol("DISH_DIAMETER") * 2.0)

    mixed_field = _field_for(parset_for_field_test, test_ms, second_ms)

    expected_diameter = 1.5 * first_diameter
    mean_reference_frequency = np.mean(
        [observation.referencefreq for observation in mixed_field.full_observations]
    )
    expected_fwhm_ra = 1.1 * (3.0e8 / mean_reference_frequency) / expected_diameter * 180.0 / np.pi
    assert mixed_field.diam == pytest.approx(expected_diameter)
    assert mixed_field.fwhm_ra_deg == pytest.approx(expected_fwhm_ra)


def _field_for(parset_for_field_test, *ms_files):
    return Field(
        {**parset_for_field_test, "mss": [str(ms_file) for ms_file in ms_files]}, minimal=True
    )


def _station_names(ms_file):
    with pt.table(f"{ms_file}::ANTENNA", ack=False) as table:
        return table.getcol("NAME")


def _set_station_names(ms_file, names):
    with pt.table(f"{ms_file}::ANTENNA", readonly=False, ack=False) as table:
        table.putcol("NAME", names)


def test_scan_observations_rejects_a_missing_data_column(
    corrected_data_parset, corrected_data_ms, test_ms
):
    with pytest.raises(ValueError, match=r"CORRECTED_DATA.*test\.ms") as error:
        _field_for(corrected_data_parset, corrected_data_ms, test_ms)

    # Only the MS without the column is listed
    assert corrected_data_ms.name not in str(error.value)


def test_scan_observations_accepts_a_data_column_in_every_ms(corrected_data_parset):
    field = Field(corrected_data_parset, minimal=True)

    assert field.input_data_colname == "CORRECTED_DATA"


def test_scan_observations_with_the_same_stations(parset_for_field_test, test_ms, tmp_path):
    later_epoch = copy_ms_to_later_epoch(test_ms, tmp_path / "later_epoch.ms")

    same_stations_field = _field_for(parset_for_field_test, test_ms, later_epoch)

    assert same_stations_field.stations == _station_names(test_ms)
    assert same_stations_field.observations_share_stations


def test_scan_observations_with_different_stations(parset_for_field_test, test_ms, tmp_path):
    # The later epoch lacks the first station and has one that the first epoch lacks
    later_epoch = copy_ms_to_later_epoch(test_ms, tmp_path / "later_epoch.ms")
    names = _station_names(test_ms)
    _set_station_names(later_epoch, [*names[1:], "NEW_STATION"])

    mixed_field = _field_for(parset_for_field_test, test_ms, later_epoch)

    assert mixed_field.stations == [*names, "NEW_STATION"]
    assert not mixed_field.observations_share_stations


def test_scan_observations_treats_a_different_station_order_as_different(
    parset_for_field_test, test_ms, tmp_path
):
    # Antenna indices differ between such observations, so they cannot be concatenated
    later_epoch = copy_ms_to_later_epoch(test_ms, tmp_path / "later_epoch.ms")
    names = _station_names(test_ms)
    _set_station_names(later_epoch, names[::-1])

    reordered_field = _field_for(parset_for_field_test, test_ms, later_epoch)

    assert reordered_field.stations == names
    assert not reordered_field.observations_share_stations


@pytest.mark.parametrize(
    "dde_mode, rejected",
    [("hybrid", True), ("faceting", False)],
)
def test_scan_observations_rejects_screens_with_different_stations(
    parset_for_field_test, test_ms, tmp_path, dde_mode, rejected
):
    # Screen solutions are collected by position, so the stations must line up
    later_epoch = copy_ms_to_later_epoch(test_ms, tmp_path / "later_epoch.ms")
    _set_station_names(later_epoch, [*_station_names(test_ms)[1:], "NEW_STATION"])
    parset = {**parset_for_field_test, "dde_mode": dde_mode}

    if rejected:
        with pytest.raises(ValueError, match="dde_mode = hybrid"):
            _field_for(parset, test_ms, later_epoch)
    else:
        assert not _field_for(parset, test_ms, later_epoch).observations_share_stations


def test_scan_observations_accepts_bands_of_an_epoch_with_the_same_stations(
    parset_for_field_test, test_ms, tmp_path
):
    other_band = copy_ms_to_next_band(test_ms, tmp_path / "other_band.ms")

    assert _field_for(parset_for_field_test, test_ms, other_band).observations_share_stations


@pytest.mark.parametrize(
    "change_stations",
    [
        pytest.param(lambda names: [*names[1:], "NEW_STATION"], id="different"),
        pytest.param(lambda names: names[::-1], id="reordered"),
    ],
)
def test_scan_observations_rejects_bands_of_an_epoch_with_different_stations(
    parset_for_field_test, test_ms, tmp_path, change_stations
):
    # DP3 concatenates the bands of an epoch, which needs their antenna tables to match
    other_band = copy_ms_to_next_band(test_ms, tmp_path / "other_band.ms")
    _set_station_names(other_band, change_stations(_station_names(test_ms)))

    with pytest.raises(ValueError, match="differ from those in MS .* of the same epoch"):
        _field_for(parset_for_field_test, test_ms, other_band)


def test_regular_frequency_spacing(field):
    assert all(obs.channels_are_regular for obs in field.observations)


def test_imaging_sectors(field):
    assert field.sector_bounds_deg == "[258.558431;57.961675;259.103519;56.885818]"


def test_outlier_sectors(field):
    assert field.outlier_sectors == []


def _chunk_observations(field, chunk_timesteps, **kwargs):
    field.update_observations(
        [
            obs.chunk(*times)
            for obs in field.full_observations
            for times in obs.chunk_times(chunk_timesteps, **kwargs)
        ]
    )


def _select_ranges(field, num_ranges, range_timesteps, **kwargs):
    field.update_observations(
        [
            obs.chunk(*times)
            for obs in field.full_observations
            for times in obs.range_times(num_ranges, range_timesteps, **kwargs)
        ]
    )


def test_chunk_observations(field):
    _select_ranges(field, 1, 5, prefer_high_el_periods=False)
    full_obs = field.full_observations[0]
    obs = field.imaging_sectors[0].observations[0]
    chunked_starttime = full_obs.starttime
    chunked_endtime = full_obs.endtime - full_obs.timepersample
    assert obs.starttime == chunked_starttime
    assert obs.endtime == chunked_endtime


def test_chunk_observations_high_el(field):
    _select_ranges(field, 1, 2, prefer_high_el_periods=True)
    full_obs = field.full_observations[0]
    obs = field.imaging_sectors[0].observations[0]
    chunked_starttime = full_obs.starttime + 2 * full_obs.timepersample
    chunked_endtime = full_obs.endtime - 2 * full_obs.timepersample
    assert obs.numsamples == 2
    assert obs.starttime == chunked_starttime
    assert obs.endtime == chunked_endtime


@pytest.mark.parametrize(
    "num_samples, expected_sizes",
    [
        (3594, [1198, 1198, 1198]),
        (3595, [1198, 1198, 1199]),
        (3596, [1198, 1198, 1200]),
        # The partial interval at the end joins the last chunk
        (4791, [1198, 1198, 2395]),
    ],
)
def test_chunk_observations_full_data_remainder(field, mocker, num_samples, expected_sizes):
    obs = field.full_observations[0]
    obs.endtime += (num_samples - obs.numsamples) * obs.timepersample
    obs.numsamples = num_samples
    create_observation = mocker.patch("rapthor.lib.observation.Observation")

    _chunk_observations(field, 1198)

    boundaries = np.cumsum([0, *expected_sizes])
    starts = [call.kwargs["starttime"] for call in create_observation.call_args_list]
    ends = [call.kwargs["endtime"] for call in create_observation.call_args_list]
    assert starts == pytest.approx(
        obs.starttime + boundaries[:-1] * obs.timepersample, rel=0, abs=0.001
    )
    assert ends == pytest.approx(
        obs.endtime - (num_samples - boundaries[1:]) * obs.timepersample, rel=0, abs=0.001
    )


@pytest.mark.parametrize(
    "num_samples, max_chunks, expected_sizes",
    [(5, None, [2, 3]), (6, None, [2, 2, 2]), (6, 2, [4, 2]), (5, 3, [2, 3])],
)
def test_chunk_observations_with_real_scan(field, num_samples, max_chunks, expected_sizes):
    ms_filename = field.full_observations[0].ms_filename
    with pt.table(ms_filename, ack=False) as table:
        times = np.unique(table.getcol("TIME"))
    obs = Observation(ms_filename, starttime=times[0], endtime=times[num_samples - 1])
    field.full_observations = [obs]

    _chunk_observations(field, 2, max_chunks=max_chunks)

    assert [chunk.numsamples for chunk in field.observations] == expected_sizes
    selected_times = [
        times[(times >= chunk.starttime) & (times <= chunk.endtime)] for chunk in field.observations
    ]
    assert [len(chunk_times) for chunk_times in selected_times] == expected_sizes
    np.testing.assert_array_equal(np.concatenate(selected_times), times[:num_samples])


def test_get_obs_parameters(field):
    obsp = field.get_obs_parameters("starttime")
    assert obsp == ["29Mar2013/13:59:52.907"]


@pytest.mark.parametrize(
    "calibration_strategy, fulljones_h5parm, expected_solution_intervals",
    [
        pytest.param(None, None, ["fast", "medium", "slow"], id="default-strategy"),
        pytest.param({"dd": ["fast_phase"], "di": []}, None, ["fast"], id="fast-phase-only"),
        pytest.param(
            {"dd": ["slow_gains", "medium_phase"], "di": []},
            None,
            ["medium", "slow"],
            id="slow-and-medium",
        ),
        # The DI solutions of the cycle are applied to the averaged data
        pytest.param(
            {"dd": ["slow_gains"], "di": ["fast_phase"]}, None, ["fast", "slow"], id="di-preapply"
        ),
        pytest.param(
            {"di": ["fast_phase", "medium_phase"]}, None, ["fast", "medium"], id="di-only"
        ),
        pytest.param(
            {"dd": ["fast_phase"], "di": []},
            "fulljones.h5",
            ["fast", "fulljones"],
            id="fulljones-preapply",
        ),
    ],
)
def test_set_obs_parameters_averages_for_applied_solutions_and_farthest_calibrator(
    field, monkeypatch, calibration_strategy, fulljones_h5parm, expected_solution_intervals
):
    """Calibration averaging fits the solutions of the cycle and the farthest calibrator."""
    field.calibration_strategy = calibration_strategy
    field.fulljones_h5parm_filename = fulljones_h5parm
    calls = []
    monkeypatch.setattr(
        Observation,
        "set_calibration_averaging_parameters",
        lambda obs, *args, **kwargs: calls.append((obs, *args, kwargs)),
    )

    field.set_obs_parameters()

    assert calls == [
        (
            obs,
            field.parset,
            field.get_calibration_radius(),
            expected_solution_intervals,
            {"applied_solution_spacings": []},
        )
        for obs in field.observations
    ]


@pytest.mark.parametrize(
    "setting, multiples, expected_channel_step",
    [
        pytest.param(None, [8, 8], 4, id="thinned"),
        # The observations use the same channels, so that their solutions match
        pytest.param(None, [8, 6], 2, id="common-step-of-two-observations"),
        pytest.param("generate_screens", [8, 8], 1, id="screens"),
        pytest.param("use_image_based_predict", [8, 8], 1, id="image-based-predict"),
        pytest.param("use_wsclean_predict", [8, 8], 1, id="wsclean-predict"),
    ],
)
def test_set_obs_parameters_thins_the_dd_solves_of_all_observations_alike(
    field, monkeypatch, setting, multiples, expected_channel_step
):
    """Only the DD solves are thinned, only when DP3 solves on its own model, and all
    observations use the same channels."""
    field.calibration_strategy = {"dd": ["slow_gains", "medium_phase"], "di": ["fast_phase"]}
    field.channel_step = 4
    field.observations = [field.observations[0], field.observations[0].copy()]
    if setting is not None:
        setattr(field, setting, True)
    solved_intervals = []
    remaining_multiples = iter(multiples)
    monkeypatch.setattr(
        Observation,
        "get_calibration_channel_step_multiple",
        lambda obs, intervals: (
            solved_intervals.append(sorted(intervals)) or next(remaining_multiples)
        ),
    )

    field.set_obs_parameters()

    assert field.get_obs_parameters("calibration_channel_step") == [expected_channel_step] * 2
    if setting is None:
        assert solved_intervals == [["medium", "slow"]] * 2


@pytest.mark.parametrize(
    "channel_step, setting, multiples, expected_channel_sets",
    [
        pytest.param(1, None, [8, 8], 4, id="split"),
        # The observations use the same sets, so that their solutions match
        pytest.param(1, None, [8, 6], 2, id="common-sets-of-two-observations"),
        # A thinned cycle is not split further
        pytest.param(2, None, [8, 8], 1, id="thinned"),
        pytest.param(1, "generate_screens", [8, 8], 1, id="screens"),
        pytest.param(1, "use_image_based_predict", [8, 8], 1, id="image-based-predict"),
        pytest.param(1, "use_wsclean_predict", [8, 8], 1, id="wsclean-predict"),
    ],
)
def test_set_obs_parameters_splits_the_dd_solves_of_all_observations_alike(
    field, monkeypatch, channel_step, setting, multiples, expected_channel_sets
):
    """Only the DD solves of cycles that use all channels are split into channel sets,
    only when DP3 solves on its own model, and all observations use the same sets."""
    field.calibration_strategy = {"dd": ["slow_gains", "medium_phase"], "di": ["fast_phase"]}
    field.channel_step = channel_step
    field.calibration_channel_sets = 4
    field.parset["cluster_specific"]["max_nodes"] = 8
    field.observations = [field.observations[0], field.observations[0].copy()]
    if setting is not None:
        setattr(field, setting, True)
    remaining_multiples = iter(multiples)
    monkeypatch.setattr(
        Observation,
        "get_calibration_channel_step_multiple",
        lambda obs, intervals: next(remaining_multiples),
    )

    field.set_obs_parameters()

    assert field.get_obs_parameters("calibration_channel_sets") == [expected_channel_sets] * 2
    assert field.get_obs_parameters("calibration_channel_step") == [channel_step] * 2


def test_set_obs_parameters_splits_the_time_chunks_so_that_their_solves_fit_in_memory(
    field, monkeypatch
):
    """The two time chunks fill the two nodes, but the solves of all channels do not fit
    in their memory, so each chunk is split into the sets that do."""
    field.calibration_channel_sets = 4
    field.parset["cluster_specific"]["max_nodes"] = 2
    field.observations = [field.observations[0], field.observations[0].copy()]
    monkeypatch.setattr(
        Observation, "get_calibration_channel_step_multiple", lambda obs, intervals: 8
    )
    monkeypatch.setattr("rapthor.lib.field.channel_sets_to_fit_memory", lambda field, directions: 2)

    field.set_obs_parameters()

    assert field.calibration_channel_sets_for_slots() == 1
    assert field.max_calibration_channel_sets() == 2
    assert field.get_obs_parameters("calibration_channel_sets") == [2, 2]


def test_set_obs_parameters_does_not_round_the_sets_that_fit_in_memory_down(field, monkeypatch):
    """Three sets let the solves fit in memory, but only 2 and 4 divide the solution
    intervals: 2 would not fit, so each chunk is split into 4."""
    field.calibration_channel_sets = 4
    field.parset["cluster_specific"]["max_nodes"] = 2
    field.observations = [field.observations[0], field.observations[0].copy()]
    monkeypatch.setattr(
        Observation, "get_calibration_channel_step_multiple", lambda obs, intervals: 8
    )
    monkeypatch.setattr("rapthor.lib.field.channel_sets_to_fit_memory", lambda field, directions: 3)

    field.set_obs_parameters()

    assert field.calibration_channel_set_range() == (3, 3)
    assert field.get_obs_parameters("calibration_channel_sets") == [4, 4]


@pytest.mark.parametrize(
    "max_nodes, solves_per_node, expected_max_channel_sets, expected_channel_sets",
    [
        pytest.param(8, 1, 4, 4, id="room-for-all-sets"),
        # 3 sets fit in the idle nodes, but only 2 divide the solution intervals
        pytest.param(6, 1, 3, 2, id="room-for-fewer-sets"),
        pytest.param(3, 1, 1, 1, id="no-room"),
        # Each node runs two solves at once
        pytest.param(3, 2, 3, 2, id="room-for-two-solves-per-node"),
    ],
)
def test_set_obs_parameters_splits_the_time_chunks_into_the_idle_solve_slots(
    field,
    monkeypatch,
    max_nodes,
    solves_per_node,
    expected_max_channel_sets,
    expected_channel_sets,
):
    """The sets of each of the two time chunks take one solve slot each, so the chunks
    are split only into the slots that they leave idle, as splitting them further would
    gain no time."""
    field.calibration_channel_sets = 4
    field.parset["cluster_specific"]["max_nodes"] = max_nodes
    field.parset["cluster_specific"]["calibration_solves_per_node"] = solves_per_node
    field.observations = [field.observations[0], field.observations[0].copy()]
    monkeypatch.setattr(
        Observation, "get_calibration_channel_step_multiple", lambda obs, intervals: 8
    )

    field.set_obs_parameters()

    assert field.max_calibration_channel_sets() == expected_max_channel_sets
    assert field.get_obs_parameters("calibration_channel_sets") == [expected_channel_sets] * 2


def _set_channel_block_layouts(field, monkeypatch, cells, margin):
    """Give the two observations 8 unaveraged channels, in cells cells (per observation)
    with a margin of margin cells."""
    field.observations = [field.observations[0], field.observations[0].copy()]
    monkeypatch.setattr(
        Observation,
        "set_calibration_averaging_parameters",
        lambda obs, *args, **kwargs: obs.parameters.update(
            calibration_timestep=1, calibration_freqstep=1
        ),
    )
    monkeypatch.setattr(
        Observation, "get_calibration_channel_step_multiple", lambda obs, intervals: 8
    )
    remaining_cells = iter(cells)
    monkeypatch.setattr(
        Observation,
        "get_calibration_channel_block_cell",
        lambda obs, intervals: 8 // next(remaining_cells),
    )
    monkeypatch.setattr(
        Observation, "get_calibration_channel_block_margin", lambda obs, parset, intervals: margin
    )


@pytest.mark.parametrize(
    "channel_step, cells, margin, expected_channel_sets, expected_blocks",
    [
        # Both observations are split into the 2 cells of the second
        pytest.param(
            1, [4, 2], 0, 2, [(0, 4, 0, 4), (4, 4, 4, 8)], id="cells-of-both-observations"
        ),
        pytest.param(
            1, [8, 8], 1, 4, [(0, 3, 0, 2), (1, 4, 2, 4), (3, 4, 4, 6), (5, 3, 6, 8)], id="margins"
        ),
        # A block would read the whole band
        pytest.param(1, [4, 4], 2, 1, None, id="margins-reach-the-whole-band"),
        pytest.param(1, [1, 8], 0, 1, None, id="one-cell"),
        # A thinned cycle is not split
        pytest.param(2, [8, 8], 0, 1, None, id="thinned"),
    ],
)
def test_set_obs_parameters_splits_the_dd_solves_into_the_blocks_of_all_observations_alike(
    field, monkeypatch, channel_step, cells, margin, expected_channel_sets, expected_blocks
):
    """The DD solves of all observations are split into the same number of consecutive
    channel blocks, at most the cells of any of them, which read their margins."""
    field.calibration_channel_split = "blocks"
    field.calibration_channel_sets = 4
    field.channel_step = channel_step
    field.parset["cluster_specific"]["max_nodes"] = 8
    _set_channel_block_layouts(field, monkeypatch, cells, margin)

    field.set_obs_parameters()

    assert field.get_obs_parameters("calibration_channel_sets") == [expected_channel_sets] * 2
    assert field.get_obs_parameters("calibration_channel_blocks") == [expected_blocks] * 2
    assert field.get_obs_parameters("calibration_channel_step") == [channel_step] * 2


@pytest.mark.parametrize(
    "margin, expected_channel_sets, expected_blocks",
    [
        # Two sets would fit, but with the margins the blocks of 2 and 3 read more than
        # half of the 8 cells, so 4 blocks are needed
        pytest.param(
            1, 4, [(0, 3, 0, 2), (1, 4, 2, 4), (3, 4, 4, 6), (5, 3, 6, 8)], id="more-blocks"
        ),
        # No number of blocks up to 4 reads half of the band or less: the most are used
        pytest.param(3, 4, [(0, 5, 0, 2), (0, 7, 2, 4), (1, 7, 4, 6), (3, 5, 6, 8)], id="none-fit"),
    ],
)
def test_set_obs_parameters_counts_the_margins_of_the_blocks_that_fit_in_memory(
    field, monkeypatch, margin, expected_channel_sets, expected_blocks
):
    """The two time chunks fill the two nodes, and their solves need 2 sets to fit in
    memory: blocks that read at most half of the channels, margins included."""
    field.calibration_channel_split = "blocks"
    field.calibration_channel_sets = 4
    field.parset["cluster_specific"]["max_nodes"] = 2
    _set_channel_block_layouts(field, monkeypatch, [8, 8], margin)
    monkeypatch.setattr("rapthor.lib.field.channel_sets_to_fit_memory", lambda field, directions: 2)

    field.set_obs_parameters()

    assert field.calibration_channel_set_range() == (2, 2)
    assert field.get_obs_parameters("calibration_channel_sets") == [expected_channel_sets] * 2
    assert field.get_obs_parameters("calibration_channel_blocks") == [expected_blocks] * 2


@pytest.mark.parametrize(
    "fulljones_cycle_number, expected_solution_intervals, expected_spacings",
    [
        # A supplied file has no cycle number, so its own grid limits the averaging
        pytest.param(None, ["fast", "fulljones"], [(600.0, 48828.125)], id="supplied-file"),
        # A product of the cycle was solved with the planned intervals
        pytest.param(2, ["fast", "fulljones"], [], id="current-cycle-product"),
        # A product of an earlier cycle is not applied, so it does not limit the averaging
        pytest.param(1, ["fast"], [], id="earlier-cycle-product"),
    ],
)
def test_set_obs_parameters_fits_the_fulljones_solutions_applied_in_the_cycle(
    field, monkeypatch, fulljones_cycle_number, expected_solution_intervals, expected_spacings
):
    field.calibration_strategy = {"dd": ["fast_phase"], "di": []}
    field.fulljones_h5parm_filename = "fulljones.h5"
    field.fulljones_h5parm_cycle_number = fulljones_cycle_number
    field.fulljones_solution_spacing = (600.0, 48828.125)
    calls = []
    monkeypatch.setattr(
        Observation,
        "set_calibration_averaging_parameters",
        lambda obs, parset, radius, solution_intervals, **kwargs: calls.append(
            (solution_intervals, kwargs["applied_solution_spacings"])
        ),
    )

    field.set_obs_parameters(cycle_number=2)

    assert calls == [(expected_solution_intervals, expected_spacings)] * len(field.observations)


def test_set_obs_parameters_fits_a_supplied_fulljones_file_from_an_earlier_run(field, monkeypatch):
    """The path of a supplied file names a cycle of the run that made it, not of this run."""
    fulljones_h5parm = "/old_run/solutions/calibrate_di_3/fulljones-solutions.h5"
    field.calibration_strategy = {"dd": ["fast_phase"], "di": []}
    field.parset["input_fulljones_h5parm"] = fulljones_h5parm
    field.fulljones_h5parm_filename = fulljones_h5parm
    field.fulljones_solution_spacing = (600.0, 48828.125)
    calls = []
    monkeypatch.setattr(
        Observation,
        "set_calibration_averaging_parameters",
        lambda obs, parset, radius, solution_intervals, **kwargs: calls.append(
            (solution_intervals, kwargs["applied_solution_spacings"])
        ),
    )

    field.set_obs_parameters(cycle_number=1)

    assert calls == [(["fast", "fulljones"], [(600.0, 48828.125)])] * len(field.observations)


@pytest.mark.parametrize(
    "calibration_strategy, expected_dd_solution_intervals",
    [
        pytest.param(
            {"dd": ["fast_phase", "medium_phase", "slow_gains"], "di": ["full_jones"]},
            ["fast", "medium", "slow"],
            id="di-full-jones",
        ),
        pytest.param(
            {"dd": ["fast_phase", "full_jones"], "di": []},
            ["fast", "fulljones"],
            id="dd-full-jones",
        ),
    ],
)
def test_set_obs_parameters_limits_bda_by_the_dd_solves(
    field, monkeypatch, calibration_strategy, expected_dd_solution_intervals
):
    """Only the DD solves are done on BDA data, so only their intervals limit it."""
    field.calibration_strategy = calibration_strategy
    calls = []
    monkeypatch.setattr(
        Observation,
        "set_calibration_parameters",
        lambda obs, *args, **kwargs: calls.append(kwargs["dd_solution_intervals"]),
    )
    monkeypatch.setattr(
        Observation, "set_calibration_averaging_parameters", lambda *args, **kwargs: None
    )

    field.set_obs_parameters()

    assert calls == [expected_dd_solution_intervals] * len(field.observations)


def test_set_obs_parameters_does_not_average_by_default(field):
    assert field.get_obs_parameters("calibration_timestep") == [1]
    assert field.get_obs_parameters("calibration_freqstep") == [1]


def test_define_imaging_sectors(field):
    field.define_imaging_sectors()
    assert field.sector_bounds_mid_deg == "[258.841667;57.410833]"


def test_define_outlier_sectors(field):
    field.define_outlier_sectors(1)
    assert field.outlier_sectors == []


def test_define_bright_source_sectors(field):
    field.define_bright_source_sectors(0)
    assert field.bright_source_sectors == []


def test_update_allows_target_number_without_target_flux(field, monkeypatch):
    captured = {}

    def fake_update_skymodels(index, regroup_model, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(field, "update_skymodels", fake_update_skymodels)
    monkeypatch.setattr(field, "remove_skymodels", lambda: None)
    field.lofar_to_true_flux_ratio = 2.0
    field.lofar_to_true_flux_std = 0.1
    field.apply_normalizations = False

    field.update(
        {
            "do_calibrate": True,
            "calibration_strategy": {"di": ["fast_phase"]},
            "regroup_model": True,
            "target_flux": None,
            "max_directions": 1,
            "max_distance": None,
            "peel_bright_sources": False,
            "peel_outliers": False,
            "reweight": False,
            "compress_selfcal_images": False,
            "compress_final_images": False,
        },
        index=2,
    )

    assert captured["target_flux"] is None
    assert captured["target_number"] == 1


def test_update_sets_skymodel_flags_in_repeated_final_cycles(field, monkeypatch):
    captured = {}

    def fake_update_skymodels(index, regroup_model, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(field, "update_skymodels", fake_update_skymodels)
    monkeypatch.setattr(field, "remove_skymodels", lambda: None)

    class Sector:
        name = "sector_1"

    # Set one imaging sector and one outlier sector to simluate
    # the first final cycle
    field.imaging_sectors = [Sector()]
    field.outlier_sectors = [Sector()]

    field.update(
        {
            "do_calibrate": False,
            "regroup_model": False,
            "peel_bright_sources": False,
            "peel_outliers": False,
            "reweight": False,
            "compress_selfcal_images": False,
        },
        index=2,
        final_cycle_number=1,
    )

    assert captured["combine_current_and_initial"] is True
    assert field.imaged_sources_only is False

    # Remove the outlier sector to simluate the removal done by the predict
    # operation (in the first final cycle) before the second final cycle starts
    field.outlier_sectors = []

    field.update(
        {
            "do_calibrate": False,
            "regroup_model": False,
            "peel_bright_sources": False,
            "peel_outliers": False,
            "reweight": False,
            "compress_selfcal_images": False,
        },
        index=3,
        final_cycle_number=2,
    )

    assert captured["combine_current_and_initial"] is False
    assert field.imaged_sources_only is True


def _cycle_step(peel_outliers):
    return {
        "do_calibrate": True,
        "calibration_strategy": {"dd": ["fast_phase"]},
        # The first cycle regroups the input sky model as set in the parset
        "regroup_model": False,
        "target_flux": None,
        "max_directions": 5,
        "max_distance": None,
        "peel_outliers": peel_outliers,
        "peel_bright_sources": False,
        "reweight": False,
        "compress_selfcal_images": False,
        "compress_final_images": False,
    }


def _finish_cycle(field, cycle, tmp_path):
    """Finalize Predict without its workflow, and stand in for Image with sky models
    that hold the input sources inside each imaging sector."""
    if field.do_predict:
        for sector in field.sectors:
            sector.set_prediction_parameters()
        Predict("dd", field, cycle).finalize()
    for sector in field.imaging_sectors:
        skymodel = sector.filter_skymodel(lsmtool.load(field.parset["input_skymodel"]))
        skymodel.group("single")
        skymodel_file = tmp_path / f"{sector.name}_cycle{cycle}_true_sky.txt"
        skymodel.write(str(skymodel_file))
        sector.image_skymodel_file_true_sky = str(skymodel_file)
        sector.image_skymodel_file_apparent_sky = None


@pytest.mark.parametrize(
    "peel_outliers, nsectors",
    [(True, 1), (False, 1), (False, 2)],
    ids=["peeled", "not-peeled", "not-peeled-two-sectors"],
)
def test_final_passes_peel_outliers_once_from_the_input_data(
    corrected_data_parset, tmp_path, peel_outliers, nsectors
):
    """The final pass peels the input data again; its repeat reuses the peeled data.

    The full data of a single node are used, so observations are not chunked. The
    input data are read from the column set in the parset, and the peeled data from
    DATA, in calibration and imaging.
    """
    parset = corrected_data_parset
    parset["cluster_specific"]["max_nodes"] = 1
    # A small imaging sector leaves sources of the input sky model outside it
    parset["imaging_specific"]["grid_width_ra_deg"] = 1.5
    parset["imaging_specific"]["grid_width_dec_deg"] = 1.5
    parset["imaging_specific"]["grid_nsectors_ra"] = nsectors
    field = Field(parset)
    input_ms = [obs.ms_filename for obs in field.full_observations]
    step = _cycle_step(peel_outliers)

    passes = []
    for cycle, final_cycle_number in ((1, 0), (2, 1), (3, 2)):
        if final_cycle_number <= 1:
            chunk_observations(field, [step], 1.0)
        field.update(dict(step), cycle, final_cycle_number=final_cycle_number)
        calibration_skymodel = lsmtool.load(field.calibration_skymodel_file)
        passes.append(
            {
                "calibrated_ms": [obs.ms_filename for obs in field.observations],
                "data_colname": field.data_colname,
                "peels_outliers": bool(field.outlier_sectors and field.peel_outliers),
                "calibration_sources": len(calibration_skymodel),
            }
        )
        _finish_cycle(field, cycle, tmp_path)
        # As Image chooses its data: those chosen by a prediction, or the observations'
        passes[-1]["imaging_data_colname"] = (
            field.imaging_data_colname if field.do_predict else field.data_colname
        )

    assert [obs.ms_filename for obs in field.full_observations] == input_ms
    selfcal, final_pass, repeat = passes
    assert selfcal["calibrated_ms"] == input_ms
    assert final_pass["calibrated_ms"] == input_ms
    assert selfcal["data_colname"] == final_pass["data_colname"] == "CORRECTED_DATA"
    if peel_outliers:
        assert repeat["data_colname"] == "DATA"
        assert [entry["peels_outliers"] for entry in passes] == [True, True, False]
        predict_dir = Path(field.working_dir, "pipelines", "predict_2")
        assert all(Path(ms).parent == predict_dir for ms in repeat["calibrated_ms"])
        # The repeat calibrates only the imaged sources, as the outliers are gone
        assert repeat["calibration_sources"] < final_pass["calibration_sources"]
        assert [entry["imaging_data_colname"] for entry in passes] == ["DATA"] * 3
    else:
        assert [entry["peels_outliers"] for entry in passes] == [False, False, False]
        assert repeat["calibrated_ms"] == input_ms
        # Calibration reads the input data, also after a prediction. With two
        # imaging sectors, imaging reads the data with the other sector subtracted
        assert repeat["data_colname"] == "CORRECTED_DATA"
        imaging_colname = "DATA" if nsectors > 1 else "CORRECTED_DATA"
        assert [entry["imaging_data_colname"] for entry in passes] == [imaging_colname] * 3


def _write_peeled_data(observations, input_ms):
    """Write the peeled data of each chunk, which Predict would write: the chunk's rows
    of the input data, with DATA set to twice CORRECTED_DATA to tell them apart."""
    for obs in observations:
        with pt.table(input_ms, ack=False) as tab:
            with tab.query(f"TIME >= {obs.starttime} && TIME <= {obs.endtime}") as rows:
                rows.copy(obs.ms_filename, deep=True, valuecopy=True)
        with pt.table(obs.ms_filename, readonly=False, ack=False) as tab:
            tab.putcol("DATA", 2 * tab.getcol("CORRECTED_DATA"))


def _rows(observations):
    """Return the time, baseline and DATA of the rows of the observations, in order."""
    rows = []
    for obs in observations:
        with pt.table(obs.ms_filename, ack=False) as tab:
            with tab.query(
                f"TIME >= {obs.starttime} && TIME <= {obs.endtime}",
                sortlist="TIME, ANTENNA1, ANTENNA2",
            ) as selection:
                rows.append(
                    (
                        selection.getcol("TIME"),
                        selection.getcol("ANTENNA1"),
                        selection.getcol("ANTENNA2"),
                        selection.getcol("DATA"),
                    )
                )
    return [np.concatenate(columns) for columns in zip(*rows)]


@pytest.mark.parametrize(
    "first_fast_timestep_sec, second_fast_timestep_sec, num_peeled, num_rechunked",
    [
        pytest.param(20.0, 20.0, 3, 3, id="same_chunks"),
        pytest.param(20.0, 60.0, 3, 1, id="longer_chunks"),
        pytest.param(60.0, 20.0, 1, 3, id="shorter_chunks"),
    ],
)
def test_selfcal_cycle_rechunks_the_peeled_data(
    corrected_data_parset,
    tmp_path,
    first_fast_timestep_sec,
    second_fast_timestep_sec,
    num_peeled,
    num_rechunked,
):
    """The first cycle peels the input data in chunks of its own solves. A later cycle
    with other chunks cuts them from the same peeled data, so it does not peel again
    and calibrates the same data whatever the number of nodes: the peeled chunks of
    each range are joined in time when a new chunk spans them.

    The input data are read from the column set in the parset, and the peeled data
    from DATA.
    """
    parset = corrected_data_parset
    parset["cluster_specific"]["max_nodes"] = 3
    # A small imaging sector leaves sources of the input sky model outside it
    parset["imaging_specific"]["grid_width_ra_deg"] = 1.5
    parset["imaging_specific"]["grid_width_dec_deg"] = 1.5
    field = Field(parset)
    steps = [
        {**_cycle_step(True), "fast_timestep_sec": first_fast_timestep_sec},
        {**_cycle_step(False), "fast_timestep_sec": second_fast_timestep_sec},
    ]
    chunk_observations(field, steps[:1], 1.0)
    field.update(dict(steps[0]), 1)
    _finish_cycle(field, 1, tmp_path)
    peeled = field.observations
    predict_dir = Path(field.working_dir, "pipelines", "predict_1")
    assert len(peeled) == num_peeled
    assert all(Path(obs.ms_filename).parent == predict_dir for obs in peeled)
    _write_peeled_data(peeled, field.full_observations[0].ms_filename)

    rechunk_observations(field, steps, 1)
    field.update(dict(steps[1]), 2)

    assert [step["peel_outliers"] for step in steps] == [True, False]
    assert len(field.observations) == num_rechunked
    assert all(Path(obs.ms_filename).parent == predict_dir for obs in field.observations)
    assert field.data_colname == "DATA"
    assert not (field.outlier_sectors and field.peel_outliers)
    for rechunked_column, peeled_column in zip(_rows(field.observations), _rows(peeled)):
        np.testing.assert_array_equal(rechunked_column, peeled_column)
    if num_rechunked == num_peeled:
        assert field.observations is peeled


def test_selfcal_cycle_rechunks_the_input_data_when_not_peeled(corrected_data_parset, tmp_path):
    """Without peeling, a later cycle with other chunks cuts them from the input data,
    read from the column set in the parset, after a prediction for two imaging
    sectors."""
    parset = corrected_data_parset
    parset["cluster_specific"]["max_nodes"] = 3
    parset["imaging_specific"]["grid_nsectors_ra"] = 2
    field = Field(parset)
    input_ms = [obs.ms_filename for obs in field.full_observations]
    steps = [
        {**_cycle_step(False), "fast_timestep_sec": 20.0},
        {**_cycle_step(False), "fast_timestep_sec": 60.0},
    ]
    chunk_observations(field, steps[:1], 1.0)
    field.update(dict(steps[0]), 1)
    _finish_cycle(field, 1, tmp_path)
    assert field.do_predict
    assert len(field.observations) == 3

    rechunk_observations(field, steps, 1)
    field.update(dict(steps[1]), 2)

    assert [obs.ms_filename for obs in field.observations] == input_ms
    assert field.data_colname == "CORRECTED_DATA"


def test_update_skymodels_allows_target_number_without_target_flux(parset_for_field_test):
    field = Field(parset_for_field_test)

    field.update_skymodels(1, True, target_flux=None, target_number=1)

    assert field.target_flux is not None
    assert len(field.calibrator_patch_names) == 1


def test_update_skymodels_ignores_empty_apparent_sky_without_patches(field, tmp_path, monkeypatch):
    empty_skymodel = "FORMAT = Name, Type, Ra, Dec, I\n"
    true_sky = tmp_path / "sector_1.true_sky.txt"
    apparent_sky = tmp_path / "sector_1.apparent_sky.txt"
    true_sky.write_text(empty_skymodel, encoding="utf-8")
    apparent_sky.write_text(empty_skymodel, encoding="utf-8")

    class Sector:
        name = "sector_1"
        image_skymodel_file_true_sky = true_sky
        image_skymodel_file_apparent_sky = apparent_sky

    class StopAfterSkyModelUpdate(Exception):
        """Stop after make_skymodels captures the apparent-sky argument."""

    captured = {}

    def fake_make_skymodels(skymodel_true_sky, **kwargs):
        captured.update(kwargs)
        raise StopAfterSkyModelUpdate

    field.imaging_sectors = [Sector()]
    field.imaged_sources_only = True
    monkeypatch.setattr(field, "make_skymodels", fake_make_skymodels)

    with pytest.raises(StopAfterSkyModelUpdate):
        field.update_skymodels(6, False)

    assert captured["skymodel_apparent_sky"] is None


def test_update_skymodels_handles_empty_previous_cycle_sky_model(field, tmp_path, monkeypatch):
    empty_skymodel = "FORMAT = Name, Type, Ra, Dec, I\n"
    true_sky = tmp_path / "sector_1.true_sky.txt"
    apparent_sky = tmp_path / "sector_1.apparent_sky.txt"
    true_sky.write_text(empty_skymodel, encoding="utf-8")
    apparent_sky.write_text(empty_skymodel, encoding="utf-8")

    class Sector:
        name = "sector_1"
        image_skymodel_file_true_sky = true_sky
        image_skymodel_file_apparent_sky = apparent_sky

        def __init__(self):
            self.region_calls = []

        def make_vertices_file(self):
            self.region_calls.append(("vertices", None))

        def make_region_file(self, region_file):
            self.region_calls.append(("region", region_file))

    sector = Sector()
    field.imaging_sectors = [sector]
    field.imaged_sources_only = True
    monkeypatch.setattr(field, "plot_overview", lambda *args, **kwargs: None)

    field.update_skymodels(6, False)

    assert field.calibrator_patch_names == []
    assert field.calibrator_fluxes == []
    assert field.calibrator_positions == {}
    assert field.num_patches == 0
    assert field.get_calibration_radius() == 0.0
    assert sector.region_calls == [
        ("vertices", None),
        ("region", str(Path(field.working_dir) / "regions" / "sector_1_region_ds9.reg")),
    ]
    assert field.outlier_sectors == []
    assert field.bright_source_sectors == []
    assert field.predict_sectors == []


def test_empty_skymodel_write_units_are_restored(tmp_path):
    empty_skymodel = tmp_path / "empty_skymodel.txt"
    empty_skymodel.write_text("FORMAT = Name, Type, Ra, Dec, I\n", encoding="utf-8")

    skymodel = lsmtool.load(str(empty_skymodel))
    _ensure_skymodel_write_units(skymodel)

    output_skymodel = tmp_path / "output_skymodel.txt"
    skymodel.write(str(output_skymodel), clobber=True)

    assert output_skymodel.read_text(encoding="utf-8").startswith("FORMAT = Name, Type, Ra, Dec, I")


def test_find_intersecting_sources(field):
    iss = field.find_intersecting_sources()
    assert iss[0].area == pytest.approx(18.37996802132365)


def test_check_selfcal_progress(field):
    assert field.check_selfcal_progress() == (False, False, False)


@pytest.mark.parametrize(
    "theoretical_rms, expected_diverged",
    [
        pytest.param(1.0, True, id="same-data"),
        # Half the channels give sqrt(2) more noise, which is not a divergence
        pytest.param(np.sqrt(2), False, id="half-the-channels"),
    ],
)
def test_check_selfcal_progress_compares_the_noise_relative_to_the_theoretical_noise(
    field, theoretical_rms, expected_diverged
):
    previous = {
        "median_rms_flat_noise": 1.0,
        "theoretical_rms": 1.0,
        "dynamic_range_global_flat_noise": 100.0,
        "nsources": 10,
    }
    current = dict(previous, median_rms_flat_noise=1.3, theoretical_rms=theoretical_rms)
    field.imaging_sectors[0].diagnostics = [previous, current]

    assert field.check_selfcal_progress().diverged is expected_diverged


def test_plot_overview_patches(field):
    plot_filename = "field_overview_1.png"
    plot_path = Path(field.parset["dir_working"]) / "plots" / plot_filename

    assert plot_path.exists()

    plot_path.unlink()  # Remove existing plot to test creation
    plt.close("all")
    field.plot_overview(plot_filename, show_calibration_patches=True)
    assert plot_path.exists()
    assert plt.get_fignums() == []


def test_plot_overview_initial(field):
    plot_filename = "initial_field_overview.png"
    plot_path = Path(field.parset["dir_working"]) / "plots" / plot_filename

    assert plot_path.exists()
    plot_path.unlink()  # Remove existing plot to test creation

    plt.close("all")
    field.plot_overview(plot_filename, show_initial_coverage=True)
    assert plot_path.exists()
    assert plt.get_fignums() == []


def test_plot_overview_initial_near_pole(field):
    plot_filename = "initial_field_overview.png"
    plot_path = Path(field.parset["dir_working"]) / "plots" / plot_filename

    assert plot_path.exists()
    plot_path.unlink()  # Remove existing plot to test creation

    field.dec = 89.5
    plt.close("all")
    field.plot_overview(plot_filename, show_initial_coverage=True)
    assert plot_path.exists()
    assert plt.get_fignums() == []


def _update_field(field, monkeypatch, index, **step):
    """Run Field.update() for one cycle without touching sky models."""
    monkeypatch.setattr(field, "update_skymodels", lambda *args, **kwargs: None)
    monkeypatch.setattr(field, "remove_skymodels", lambda: None)
    field.lofar_to_true_flux_ratio = 1.0
    field.lofar_to_true_flux_std = 0.1
    field.apply_normalizations = False
    step_dict = {
        "do_calibrate": True,
        "regroup_model": False,
        "target_flux": None,
        "max_directions": 1,
        "max_distance": None,
        "peel_bright_sources": False,
        "peel_outliers": False,
        "reweight": False,
        "compress_selfcal_images": False,
        "compress_final_images": False,
    }
    step_dict.update(step)
    field.update(step_dict, index=index)


@pytest.mark.parametrize(
    "strategy_setting",
    [{}, {"calibration_strategy": None}, {"calibration_strategy": {}}],
    ids=["missing", "none", "empty"],
)
def test_update_resolves_omitted_calibration_strategy_for_each_cycle(
    field, monkeypatch, caplog, strategy_setting
):
    """A cycle that omits the strategy gets the default, whatever earlier cycles used."""
    explicit_strategy = {"di": ["fast_phase"], "dd": []}

    with caplog.at_level("INFO", logger="rapthor:field"):
        _update_field(field, monkeypatch, 2)
    assert field.calibration_strategy == {
        "dd": ["fast_phase", "medium_phase", "slow_gains", "medium_phase"],
        "di": [],
    }
    assert field._calibration_strategy_defaulted is True
    assert (
        f"Calibration strategy for cycle 2 (default): {field.calibration_strategy}" in caplog.text
    )

    with caplog.at_level("INFO", logger="rapthor:field"):
        _update_field(field, monkeypatch, 3, calibration_strategy=explicit_strategy)
    assert field.calibration_strategy == explicit_strategy
    assert field._calibration_strategy_defaulted is False
    assert (
        f"Calibration strategy for cycle 3 (from the strategy): {explicit_strategy}" in caplog.text
    )

    # Omitted again: the explicit strategy of cycle 3 must not carry over
    _update_field(field, monkeypatch, 4, **strategy_setting)
    assert field.calibration_strategy == {
        "dd": ["fast_phase", "medium_phase", "slow_gains", "medium_phase"],
        "di": [],
    }
    assert field._calibration_strategy_defaulted is True

    assert all(
        sector.calibration_strategy == field.calibration_strategy
        for sector in field.imaging_sectors
    )


def test_update_marks_an_adjusted_omitted_strategy_as_default(
    field, custom_strategy, monkeypatch, caplog
):
    """A step that went through check_and_adjust_parameters() still counts as defaulted."""
    field.parset["strategy"] = str(custom_strategy)
    strategy_steps = set_user_strategy(field)
    del strategy_steps[1]["calibration_strategy"]
    adjusted_steps = check_and_adjust_parameters(field, strategy_steps)

    with caplog.at_level("INFO", logger="rapthor:field"):
        _update_field(field, monkeypatch, 2, **adjusted_steps[1])

    assert field.calibration_strategy == {
        "dd": ["fast_phase", "medium_phase", "slow_gains", "medium_phase"],
        "di": [],
    }
    assert field._calibration_strategy_defaulted is True
    assert "Calibration strategy for cycle 2 (default)" in caplog.text


def test_update_ignores_legacy_solve_flags_without_calibration_strategy(field, monkeypatch):
    """Legacy flags are translated when the strategy is loaded, not by Field.update()."""
    _update_field(field, monkeypatch, 2, do_slowgain_solve=False, do_fulljones_solve=True)
    assert field.calibration_strategy == {
        "dd": ["fast_phase", "medium_phase", "slow_gains", "medium_phase"],
        "di": [],
    }
    assert field._calibration_strategy_defaulted is True


@pytest.mark.parametrize(
    "strategy_setting",
    [{}, {"calibration_strategy": None}, {"calibration_strategy": {}}],
    ids=["missing", "none", "empty"],
)
@pytest.mark.parametrize("defaulted", [False, True], ids=["explicit-previous", "default-previous"])
def test_update_keeps_last_calibration_strategy_for_image_only_cycle(
    field, monkeypatch, strategy_setting, defaulted
):
    """An image-only cycle applies the solutions of the last calibration."""
    explicit_strategy = {"di": ["slow_gains"], "dd": ["fast_phase"]}
    _update_field(
        field, monkeypatch, 2, calibration_strategy=None if defaulted else explicit_strategy
    )
    previous_strategy = field.calibration_strategy

    _update_field(field, monkeypatch, 3, do_calibrate=False, **strategy_setting)
    assert field.calibration_strategy == previous_strategy
    assert field._calibration_strategy_defaulted is defaulted
    assert all(sector.calibration_strategy == previous_strategy for sector in field.imaging_sectors)

    # A later calibrating cycle without a strategy starts afresh from the default
    _update_field(field, monkeypatch, 4)
    assert field._calibration_strategy_defaulted is True
    assert field.calibration_strategy["dd"] == [
        "fast_phase",
        "medium_phase",
        "slow_gains",
        "medium_phase",
    ]


def test_update_allows_an_explicit_strategy_for_an_image_only_cycle(field, monkeypatch):
    _update_field(field, monkeypatch, 2)
    strategy = {"di": ["slow_gains"], "dd": []}

    _update_field(field, monkeypatch, 3, do_calibrate=False, calibration_strategy=strategy)

    assert field.calibration_strategy == strategy
    assert field._calibration_strategy_defaulted is False
    assert all(sector.calibration_strategy == strategy for sector in field.imaging_sectors)


def test_set_calibration_strategy_default(calibration_strategy_field):
    """The default calibration strategy is explicit and ignores legacy flags."""
    calibration_strategy_field.__dict__.update(
        {
            "do_calibrate": True,
            "do_slowgain_solve": False,
            "do_fulljones_solve": True,
        }
    )
    calibration_strategy_field.set_calibration_strategy()
    assert calibration_strategy_field.calibration_strategy == {
        "dd": ["fast_phase", "medium_phase", "slow_gains", "medium_phase"],
        "di": [],
    }
    assert calibration_strategy_field._calibration_strategy_defaulted is True


def test_set_calibration_strategy_user_provided(calibration_strategy_field):
    """Test that the calibration strategy is set correctly when provided.

    This captures the behaviour of the pipeline using the merged DD/DI classes.
    """
    user_provided_strategy = {
        "di": ["fast_phase", "medium_phase", "slow_gains", "full_jones"],
        "dd": ["fast_phase", "medium_phase", "slow_gains", "full_jones"],
    }
    step_dict = {
        "do_calibrate": True,
        "calibration_strategy": user_provided_strategy,
    }
    calibration_strategy_field.__dict__.update(step_dict)
    calibration_strategy_field.set_calibration_strategy()
    assert calibration_strategy_field.calibration_strategy == user_provided_strategy
    assert calibration_strategy_field._calibration_strategy_defaulted is False


@pytest.mark.parametrize(
    "strategy_items",
    [
        [
            ("di", ["fast_phase", "medium_phase"]),
            ("dd", ["fast_phase", "medium_phase"]),
        ],
        [
            ("dd", ["fast_phase", "medium_phase"]),
            ("di", ["fast_phase", "medium_phase"]),
        ],
    ],
)
def test_strategy_preserves_top_level_order(calibration_strategy_field, strategy_items):
    """Test that the order of the top-level keys in the calibration strategy is preserved when set."""
    user_provided_strategy = dict(strategy_items)
    calibration_strategy_field.__dict__.update(
        {
            "do_calibrate": True,
            "calibration_strategy": user_provided_strategy,
        }
    )
    calibration_strategy_field.set_calibration_strategy()

    assert list(calibration_strategy_field.calibration_strategy.items()) == strategy_items


@pytest.mark.parametrize("didd_order", [("di", "dd"), ("dd", "di")])
def test_set_calibration_strategy_preserves_order_of_di_vs_dd(
    calibration_strategy_field, didd_order
):
    """Test that the calibration strategy preserves the order of DI vs DD keys."""
    user_provided_strategy = {
        didd_order[0]: ["fast_phase", "medium_phase", "slow_gains", "full_jones"],
        didd_order[1]: ["fast_phase", "medium_phase", "slow_gains", "full_jones"],
    }
    step_dict = {"do_calibrate": True, "calibration_strategy": user_provided_strategy}
    calibration_strategy_field.__dict__.update(step_dict)
    calibration_strategy_field.set_calibration_strategy()
    assert list(calibration_strategy_field.calibration_strategy.keys()) == list(
        user_provided_strategy.keys()
    )
    assert calibration_strategy_field.calibration_strategy == user_provided_strategy


@pytest.mark.parametrize(
    "solve_order",
    [
        ("fast_phase", "medium_phase", "slow_gains", "full_jones"),
        ("full_jones", "slow_gains", "medium_phase", "fast_phase"),
    ],
)
def test_set_calibration_strategy_preserves_order_of_solves(
    calibration_strategy_field, solve_order
):
    """Test that the calibration strategy preserves the order of DI vs DD keys."""
    user_provided_strategy = {
        "di": list(solve_order),
        "dd": list(solve_order),
    }
    step_dict = {"do_calibrate": True, "calibration_strategy": user_provided_strategy}
    calibration_strategy_field.__dict__.update(step_dict)
    calibration_strategy_field.set_calibration_strategy()
    assert list(calibration_strategy_field.calibration_strategy.keys()) == list(
        user_provided_strategy.keys()
    )
    for key in user_provided_strategy.keys():
        assert list(calibration_strategy_field.calibration_strategy[key]) == list(
            user_provided_strategy[key]
        )
    assert calibration_strategy_field.calibration_strategy == user_provided_strategy


@pytest.fixture
def solution_state_field():
    """A bare Field with only the solution-file attributes that scan_h5parms reads."""
    field = Field.__new__(Field)
    field.h5parm_filename = None
    field.dd_h5parm_filename = None
    field.di_h5parm_filename = None
    field.fulljones_h5parm_filename = None
    field.apply_amplitudes = False
    field.dd_apply_amplitudes = False
    field.di_apply_amplitudes = False
    return field


ANTENNAS = ["CS001HBA0", "CS002HBA0"]


def test_scan_h5parms_keeps_dd_amplitudes_after_a_phase_only_di_product(
    solution_state_field, tmp_path
):
    """DD slow gains stay applied when a later DI phase solve becomes the current product."""
    field = solution_state_field
    field.dd_h5parm_filename = write_scalar_h5parm(
        tmp_path / "dd.h5", ANTENNAS, with_amplitudes=True
    )
    field.di_h5parm_filename = write_scalar_h5parm(tmp_path / "di.h5", ANTENNAS)
    # Calibrate.finalize() points h5parm_filename at the most recent product.
    field.h5parm_filename = field.di_h5parm_filename

    field.scan_h5parms()

    assert field.dd_apply_amplitudes is True
    assert field.di_apply_amplitudes is False
    assert field.apply_amplitudes is False


def test_scan_h5parms_keeps_di_amplitudes_after_a_phase_only_dd_product(
    solution_state_field, tmp_path
):
    field = solution_state_field
    field.dd_h5parm_filename = write_scalar_h5parm(tmp_path / "dd.h5", ANTENNAS)
    field.di_h5parm_filename = write_scalar_h5parm(
        tmp_path / "di.h5", ANTENNAS, with_amplitudes=True
    )
    field.h5parm_filename = field.dd_h5parm_filename

    field.scan_h5parms()

    assert field.dd_apply_amplitudes is False
    assert field.di_apply_amplitudes is True
    assert field.apply_amplitudes is False


def test_scan_h5parms_treats_a_lone_supplied_h5parm_as_the_dd_product(
    solution_state_field, tmp_path
):
    """An input h5parm without DI or DD ownership keeps the legacy single-flag behaviour."""
    field = solution_state_field
    field.h5parm_filename = write_scalar_h5parm(
        tmp_path / "input.h5", ANTENNAS, with_amplitudes=True
    )

    field.scan_h5parms()

    assert field.apply_amplitudes is True
    assert field.dd_apply_amplitudes is True
    assert field.di_apply_amplitudes is False


def test_scan_h5parms_resets_flags_when_products_are_cleared(solution_state_field, tmp_path):
    field = solution_state_field
    field.dd_apply_amplitudes = True
    field.di_apply_amplitudes = True
    field.apply_amplitudes = True

    field.scan_h5parms()

    assert field.apply_amplitudes is False
    assert field.dd_apply_amplitudes is False
    assert field.di_apply_amplitudes is False


def test_scan_h5parms_rejects_a_scalar_product_without_phases(solution_state_field, tmp_path):
    path = tmp_path / "amplitudes_only.h5"
    with h5parm(str(path), readonly=False) as solutions:
        solset = solutions.makeSolset("sol000")
        solset.makeSoltab(
            "amplitude",
            "amplitude000",
            axesNames=["ant"],
            axesVals=[ANTENNAS],
            vals=np.ones(len(ANTENNAS)),
            weights=np.ones(len(ANTENNAS)),
        )
    solution_state_field.dd_h5parm_filename = str(path)

    with pytest.raises(ValueError, match="phase000"):
        solution_state_field.scan_h5parms()


def test_scan_h5parms_derives_timesteps(solution_state_field, tmp_path):
    field = solution_state_field
    field.fast_timestep_sec = 0
    field.slow_timestep_sec = 0
    field.fulljones_timestep_sec = 0

    path = tmp_path / "field_solutions.h5"
    pols = np.array(["XX", "YY"])  # diagonal solve
    with h5parm(str(path), readonly=False) as solutions:
        solset = solutions.makeSolset("sol000")
        times = np.arange(0, 3600, 600)  # 600 s solution interval
        solset.makeSoltab(
            "amplitude",
            "amplitude000",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
        times = np.arange(0, 3600, 30)  # 30 s solution interval
        solset.makeSoltab(
            "phase",
            "phase000",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
    field.h5parm_filename = str(path)

    path = tmp_path / "fulljones_solutions.h5"
    pols = np.array(["XX", "XY", "YX", "YY"])  # full-Jones solve
    times = np.arange(0, 3600, 600)  # 600 s solution interval
    with h5parm(str(path), readonly=False) as solutions:
        solset = solutions.makeSolset("sol000")
        solset.makeSoltab(
            "amplitude",
            "amplitude000",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
        solset.makeSoltab(
            "phase",
            "phase000",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
    field.fulljones_h5parm_filename = str(path)

    field.scan_h5parms(derive_solution_timesteps=True)

    assert field.fast_timestep_sec == 30
    assert field.slow_timestep_sec == 600
    assert field.fulljones_timestep_sec == 600
    # The full-Jones file has no frequency axis
    assert field.fulljones_solution_spacing == (600.0, None)


def _write_fulljones_h5parm(path, times, frequencies=None):
    """Write a full-Jones h5parm with the given time axis and optional frequency axis."""
    axes = {"ant": ANTENNAS, "time": np.asarray(times, dtype=float)}
    if frequencies is not None:
        axes["freq"] = np.asarray(frequencies, dtype=float)
    axes["pol"] = np.array(["XX", "XY", "YX", "YY"])
    shape = tuple(len(values) for values in axes.values())
    with h5parm(str(path), readonly=False) as solutions:
        solset = solutions.makeSolset("sol000")
        for soltype, name in [("amplitude", "amplitude000"), ("phase", "phase000")]:
            solset.makeSoltab(
                soltype,
                name,
                axesNames=list(axes),
                axesVals=list(axes.values()),
                vals=np.ones(shape),
                weights=np.ones(shape),
            )
    return str(path)


@pytest.mark.parametrize("derive_solution_timesteps", [True, False])
def test_scan_h5parms_records_the_spacing_of_fulljones_solutions(
    solution_state_field, tmp_path, derive_solution_timesteps
):
    """The time and frequency spacing of the full-Jones solutions is always recorded."""
    field = solution_state_field
    field.fulljones_timestep_sec = 32
    field.fulljones_h5parm_filename = _write_fulljones_h5parm(
        tmp_path / "fulljones_solutions.h5",
        times=np.arange(0, 3600, 600),  # 600 s solution interval
        frequencies=np.arange(120e6, 121e6, 48828.125),  # 2 channels of 24414.0625 Hz
    )

    field.scan_h5parms(derive_solution_timesteps=derive_solution_timesteps)

    assert field.fulljones_solution_spacing == (600.0, 48828.125)
    assert field.fulljones_timestep_sec == (600 if derive_solution_timesteps else 32)


def test_scan_h5parms_clears_the_spacing_without_fulljones_solutions(solution_state_field):
    field = solution_state_field
    field.fulljones_solution_spacing = (600.0, 48828.125)

    field.scan_h5parms()

    assert field.fulljones_solution_spacing is None


def test_scan_h5parms_with_single_solution_in_time(solution_state_field, tmp_path):
    field = solution_state_field
    field.fast_timestep_sec = 8
    field.slow_timestep_sec = 32
    field.fulljones_timestep_sec = 32

    path = tmp_path / "field_solutions.h5"
    times = np.array([0])  # single solution
    pols = np.array(["XX", "YY"])  # diagonal solve
    with h5parm(str(path), readonly=False) as solutions:
        solset = solutions.makeSolset("sol000")
        solset.makeSoltab(
            "amplitude",
            "amplitude000",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
        solset.makeSoltab(
            "phase",
            "phase000",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
    field.h5parm_filename = str(path)

    path = tmp_path / "fulljones_solutions.h5"
    pols = np.array(["XX", "XY", "YX", "YY"])  # full-Jones solve
    with h5parm(str(path), readonly=False) as solutions:
        solset = solutions.makeSolset("sol000")
        solset.makeSoltab(
            "amplitude",
            "amplitude000",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
        solset.makeSoltab(
            "phase",
            "phase000",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
    field.fulljones_h5parm_filename = str(path)

    field.scan_h5parms(derive_solution_timesteps=True)

    # Check that initial values are unaltered
    assert field.fast_timestep_sec == 8
    assert field.slow_timestep_sec == 32
    assert field.fulljones_timestep_sec == 32
    # A single solution has no spacing
    assert field.fulljones_solution_spacing == (None, None)


def test_scan_h5parms_with_screen_solutions(solution_state_field, tmp_path):
    field = solution_state_field
    field.fast_timestep_sec = 0
    field.slow_timestep_sec = 0

    path = tmp_path / "field_solutions.h5"
    pols = np.array(["XX", "YY"])  # diagonal solve
    with h5parm(str(path), readonly=False) as solutions:
        solset = solutions.makeSolset("coefficients000")
        times = np.arange(0, 3600, 600)  # 600 s solution interval
        solset.makeSoltab(
            "amplitude",
            "amplitude1_coefficients",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
        times = np.arange(0, 3600, 30)  # 30 s solution interval
        solset.makeSoltab(
            "phase",
            "phase_coefficients",
            axesNames=["ant", "time", "pol"],
            axesVals=[ANTENNAS, times, pols],
            vals=np.ones((len(ANTENNAS), len(times), len(pols))),
            weights=np.ones((len(ANTENNAS), len(times), len(pols))),
        )
    field.h5parm_filename = str(path)

    field.scan_h5parms(derive_solution_timesteps=True)

    assert field.fast_timestep_sec == 30
    assert field.slow_timestep_sec == 600
