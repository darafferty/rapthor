"""
Test cases for the `rapthor.lib.observation` module.
"""

import math
import warnings
from logging import Logger
from unittest import mock

import casacore.tables as pt
import numpy as np
import pytest

from rapthor.execution.pipeline import lifecycle
from rapthor.execution.pipeline.lifecycle import (
    chunk_observations,
    do_final_pass,
    rechunk_observations,
)
from rapthor.lib.observation import Observation, common_channel_step, is_regular_channel_grid

# Time and channel widths of the test MS, for parametrizations that need them
TIMEPERSAMPLE = 10.0139008
CHANNELWIDTH = 24414.0625


@pytest.fixture
def calibration_parset(observation):
    """Create a basic parset dictionary for testing calibration."""
    return {
        "calibration_specific": {
            "fast_freqstep_hz": observation.channelwidth,
            "medium_freqstep_hz": observation.channelwidth,
            "slow_freqstep_hz": observation.channelwidth,
            "fulljones_freqstep_hz": observation.channelwidth,
            "dd_interval_factor": 1,
            "dd_smoothness_factor": 1,
            "fast_smoothnessreffrequency": None,
            "medium_smoothnessreffrequency": None,
        }
    }


@pytest.mark.parametrize(
    "requested_step, multiples, limit, expected_step",
    [
        pytest.param(4, [8], None, 4, id="as-requested"),
        pytest.param(3, [8], None, 2, id="largest-divisor-below-the-request"),
        pytest.param(8, [4], None, 4, id="limited-by-the-multiple"),
        # 8 and 6 channels have only 2 as a common divisor up to 4
        pytest.param(4, [8, 6], None, 2, id="common-divisor-of-two-observations"),
        pytest.param(2, [8, 1], None, 1, id="one-observation-not-thinned"),
        pytest.param(4, [8], 2.5, 2, id="limited"),
    ],
)
def test_common_channel_step_fits_every_observation(
    requested_step, multiples, limit, expected_step
):
    """All observations use the same channels, so their solutions and imaging data match."""
    assert common_channel_step(requested_step, multiples, limit) == expected_step


@pytest.mark.parametrize(
    "requested_step, limit, minimum, expected_step",
    [
        # 2 divides 8 but is below the minimum, so the next divisor up is used
        pytest.param(3, 4, 3, 4, id="smallest-divisor-from-the-minimum"),
        pytest.param(3, None, 3, 4, id="no-limit"),
        pytest.param(4, 4, 3, 4, id="largest-divisor-is-enough"),
        # No divisor of 8 lies from 3 up to 3, so the largest one below is kept
        pytest.param(3, 3, 3, 2, id="no-divisor-up-to-the-limit"),
    ],
)
def test_common_channel_step_keeps_to_a_minimum(requested_step, limit, minimum, expected_step):
    """Channel sets that the memory needs are not rounded down below the minimum."""
    assert common_channel_step(requested_step, [8], limit, minimum=minimum) == expected_step


GRID = 150e6 + 40e3 * np.arange(4)


@pytest.mark.parametrize(
    "frequencies, widths, expected",
    [
        pytest.param(GRID, [40e3] * 4, True, id="grid"),
        pytest.param(GRID[::-1], [40e3] * 4, True, id="decreasing"),
        pytest.param(GRID[:1], [40e3], True, id="one-channel"),
        # Steps of 40, 10 and 10 kHz, which the looser check for BDA accepts
        pytest.param(150e6 + np.array([0, 40e3, 50e3, 60e3]), [40e3] * 4, False, id="gap"),
        pytest.param(GRID + [0, 0, 2.0, 0], [40e3] * 4, False, id="shifted-channel"),
        pytest.param(GRID, [40e3, 40e3, 39e3, 40e3], False, id="narrower-channel"),
    ],
)
def test_is_regular_channel_grid_needs_an_exact_grid(frequencies, widths, expected):
    """Every Nth channel samples the band evenly only on an exact grid."""
    assert is_regular_channel_grid(frequencies, widths) is expected


class TestObservation:
    """
    Test cases for the Observation class.
    """

    hba_reference_frequency = 144e6  # Hardcoded value for HBA antennas.

    def test_constructor(self, observation, test_ms):
        assert observation.ms_filename == test_ms
        assert observation.ms_predict_di_filename is None
        assert observation.ms_predict_nc_filename is None
        assert observation.name == "test.ms"
        assert isinstance(observation.log, Logger)
        assert np.isclose(observation.starttime, 4871282392.906812, rtol=1e-9)
        assert np.isclose(observation.endtime, 4871282443.176593, rtol=1e-9)
        assert observation.numsamples == 6
        assert observation.parameters == {}
        assert observation.antenna == "HBA"
        assert np.isclose(observation.channelwidth, 24414.0625)
        assert observation.numchannels == 8

    def test_copy_returns_independent_observation_with_logger(self, observation):
        copied = observation.copy()

        assert copied is not observation
        assert copied.ms_filename == observation.ms_filename
        assert copied.parameters == observation.parameters
        assert isinstance(copied.log, Logger)
        assert copied.log.name == observation.log.name

        copied.parameters["new_parameter"] = "copy only"

        assert "new_parameter" not in observation.parameters

    def test_scan_ms_populates_measurement_set_metadata(self, observation):
        """scan_ms records the MS time, frequency, pointing, and station metadata."""
        assert bool(observation.startsat_startofms) is True
        assert bool(observation.goesto_endofms) is True
        assert observation.infix == ""
        assert np.isclose(observation.timepersample, 10.0139008)
        assert np.isclose(observation.referencefreq, 134375000.0)
        assert np.isclose(observation.startfreq, 134288024.90234375)
        assert np.isclose(observation.endfreq, 134458923.33984375)
        assert observation.channels_are_regular is True
        assert observation.channels_are_evenly_spaced is True
        assert np.isclose(observation.ra, 24.422081000000002)
        assert np.isclose(observation.dec, 33.15975900000001)
        assert list(observation.stations) == [
            "CS001HBA0",
            "CS002HBA0",
            "CS002HBA1",
            "CS004HBA1",
            "RS106HBA",
            "RS208HBA",
            "RS305HBA",
            "RS307HBA",
        ]
        assert np.isclose(observation.diam, 31.262533139844095)
        assert np.isclose(observation.mean_el_rad, 1.1529779067059374)
        assert np.isclose(observation.high_el_starttime, observation.starttime)
        assert np.isclose(observation.high_el_endtime, observation.endtime)

    def test_data_summary_counts_the_data_of_a_chunk(self, observation):
        """A chunk holds the visibilities of its time slots, channels and baselines."""
        timepersample = observation.timepersample
        # The third to fifth of the six time slots
        chunk = Observation(
            observation.ms_filename,
            starttime=observation.starttime + 2 * timepersample,
            endtime=observation.endtime - timepersample,
            name="test.ms_chunk2",
        )

        summary = chunk.data_summary()

        assert summary == {
            "name": "test.ms_chunk2",
            "time_slots": 3,
            "duration_seconds": pytest.approx(3 * timepersample),
            "channels": 8,
            "baselines": 28,
            "visibilities": 3 * 8 * 28,
        }

    def test_data_summary_counts_only_the_baselines_with_data(self, test_ms, tmp_path):
        """The baselines of a station removed from the data, but not from the ANTENNA
        table, are not counted."""
        filtered_ms = str(tmp_path / "filtered.ms")
        with pt.table(test_ms, ack=False) as tab:
            with tab.query("ANTENNA1 != 0 && ANTENNA2 != 0") as selection:
                selection.copy(filtered_ms, deep=True, valuecopy=True)

        summary = Observation(filtered_ms).data_summary()

        assert summary["baselines"] == 21
        assert summary["visibilities"] == 6 * 8 * 21

    def check_single_timechunk(self, observation, test_ms):
        """Check that the whole observation is calibrated as one time chunk."""
        params = observation.parameters
        assert params["timechunk_filename"] == test_ms
        assert params["predict_di_output_filename"] is None
        assert params["starttime"] == "29Mar2013/13:59:52.907"
        assert params["ntimes"] == 0

    def test_set_calibration_parameters_basic(self, observation, test_ms, calibration_parset):
        """
        Basic set_calibration_parameters() test.
        All solution intervals and all DD factors are 1.
        """
        calibrator_fluxes = [1.0]
        observation.set_calibration_parameters(
            calibration_parset,
            calibrator_fluxes,
            observation.timepersample,
            observation.timepersample,
            observation.timepersample,
            observation.timepersample,
        )

        self.check_single_timechunk(observation, test_ms)

        params = observation.parameters

        for solve_type in ["fast", "medium", "slow", "fulljones"]:
            assert params[f"solint_{solve_type}_timestep"] == 1
            assert params[f"solint_{solve_type}_freqstep"] == 1

        assert params["bda_maxinterval"] == observation.timepersample
        assert params["bda_minchannels"] == observation.numchannels

        for solve_type in ["fast", "medium", "slow"]:
            assert params[f"{solve_type}_solutions_per_direction"] == [1]
            assert params[f"{solve_type}_smoothness_dd_factors"] == [1]

        assert params["fast_smoothnessreffrequency"] == self.hba_reference_frequency
        assert params["medium_smoothnessreffrequency"] == self.hba_reference_frequency

    def test_set_calibration_parameters_solint(self, observation, test_ms):
        """
        Test set_calibration_parameters() with custom solutionn interval settings.
        All solution intervals and all DD factors are larger than 1.
        """

        time_factor = {
            "fast": 3,
            "medium": 5,
            "slow": 7,
            "fulljones": 9,
        }

        freq_factor = {
            "fast": 2,
            "medium": 4,
            "slow": 6,
            "fulljones": 8,
        }
        expected_freq_factor = {
            "fast": 2,
            "medium": 4,
            "slow": 8,  # 6 does not divide 'numchannels', so should be rounded up to 8.
            "fulljones": 8,
        }

        dd_interval_factor = 10
        dd_smoothness_factor = 11

        parset = {
            "calibration_specific": {
                "fast_freqstep_hz": freq_factor["fast"] * observation.channelwidth,
                "medium_freqstep_hz": freq_factor["medium"] * observation.channelwidth,
                "slow_freqstep_hz": freq_factor["slow"] * observation.channelwidth,
                "fulljones_freqstep_hz": freq_factor["fulljones"] * observation.channelwidth,
                "dd_interval_factor": dd_interval_factor,
                "dd_smoothness_factor": dd_smoothness_factor,
                "fast_smoothnessreffrequency": None,
                "medium_smoothnessreffrequency": None,
            }
        }

        calibrator_fluxes = [1.0]
        observation.set_calibration_parameters(
            parset,
            calibrator_fluxes,
            time_factor["fast"] * observation.timepersample,
            time_factor["medium"] * observation.timepersample,
            time_factor["slow"] * observation.timepersample,
            time_factor["fulljones"] * observation.timepersample,
        )

        self.check_single_timechunk(observation, test_ms)

        params = observation.parameters

        for solve_type in ["fast", "medium", "slow", "fulljones"]:
            expected_timestep = time_factor[solve_type]
            if solve_type != "fulljones":
                expected_timestep *= dd_interval_factor
            expected_freqstep = expected_freq_factor[solve_type]
            assert params[f"solint_{solve_type}_timestep"] == expected_timestep
            assert params[f"solint_{solve_type}_freqstep"] == expected_freqstep

        # The fast solution interval is the smallest, so bda_maxinterval and
        # bda_minchannels should be based on that.
        expected_bda_maxinterval = time_factor["fast"] * observation.timepersample
        expected_bda_minchannels = observation.numchannels / expected_freq_factor["fast"]
        assert params["bda_maxinterval"] == expected_bda_maxinterval
        assert params["bda_minchannels"] == expected_bda_minchannels

    @pytest.mark.parametrize(
        "dd_solution_intervals, expected_time_factor, expected_freq_factor",
        [
            # Without a medium-phase solve, the longer medium intervals are ignored
            pytest.param([], 3, 2, id="fast-and-slow"),
            # DP3 stops if the BDA rows are longer than the interval of a solve
            pytest.param(["fast", "medium", "slow"], 1, 1, id="medium-phase"),
            # The full-Jones intervals are not multiplied by the DD interval factor
            pytest.param(["fast", "fulljones"], 2, 1, id="full-jones"),
        ],
    )
    def test_set_calibration_parameters_limits_bda_by_the_dd_solves(
        self, observation, dd_solution_intervals, expected_time_factor, expected_freq_factor
    ):
        time_factor = {"fast": 3, "medium": 1, "slow": 7, "fulljones": 2}
        freq_factor = {"fast": 2, "medium": 1, "slow": 4, "fulljones": 1}
        dd_interval_factor = 5
        parset = {
            "calibration_specific": {
                f"{solve_type}_freqstep_hz": factor * observation.channelwidth
                for solve_type, factor in freq_factor.items()
            }
            | {
                "dd_interval_factor": dd_interval_factor,
                "dd_smoothness_factor": 1,
                "fast_smoothnessreffrequency": None,
                "medium_smoothnessreffrequency": None,
            }
        }

        observation.set_calibration_parameters(
            parset,
            [1.0],
            *(time_factor[solve_type] * observation.timepersample for solve_type in time_factor),
            dd_solution_intervals=dd_solution_intervals,
        )

        params = observation.parameters
        assert params["bda_maxinterval"] == expected_time_factor * observation.timepersample
        assert params["bda_minchannels"] == observation.numchannels / expected_freq_factor

    @pytest.mark.parametrize("generate_screens", [True, False])
    def test_set_calibration_parameters_multiple_fluxes(
        self, observation, test_ms, calibration_parset, generate_screens
    ):
        """Test set_calibration_parameters() with multiple calibrator fluxes."""
        parset = calibration_parset
        parset["calibration_specific"]["dd_interval_factor"] = 4
        parset["calibration_specific"]["dd_smoothness_factor"] = 2

        calibrator_fluxes = [1.0, 1.5, 2.5, 5.0]
        observation.set_calibration_parameters(
            parset,
            calibrator_fluxes,
            observation.timepersample,
            observation.timepersample,
            observation.timepersample,
            observation.timepersample,
            generate_screens=generate_screens,
        )

        self.check_single_timechunk(observation, test_ms)

        params = observation.parameters

        for solve_type in ["fast", "medium", "slow"]:
            solutions_per_direction = params[f"{solve_type}_solutions_per_direction"]
            smoothness_dd_factors = params[f"{solve_type}_smoothness_dd_factors"]

            if generate_screens:
                # When generate_screens is True, the dd factors are always 1.
                # The solutions per direction and smoothness factors are then also all 1.
                assert solutions_per_direction == [1, 1, 1, 1]
                assert smoothness_dd_factors == [1, 1, 1, 1]
            else:
                # The dd_interval_factor limits the solutions per direction to 4.
                assert solutions_per_direction == [1, 2, 2, 4]
                # The dd_smoothness factor limits the minimum value to 1.0/2.0.
                # The inner list is an np.array instead of a plain list now.
                assert (smoothness_dd_factors == [1.0, 1.0 / 1.5, 1.0 / 2.0, 1.0 / 2.0]).all()

    def test_set_calibration_parameters_smoothness_ref_frequency(
        self, observation, test_ms, calibration_parset
    ):
        """Test set_calibration_parameters() with custom smoothness reference frequencies."""
        fast_reference_frequency = 42e6
        medium_reference_frequency = 43e6

        parset = calibration_parset
        parset["calibration_specific"]["fast_smoothnessreffrequency"] = fast_reference_frequency
        parset["calibration_specific"]["medium_smoothnessreffrequency"] = medium_reference_frequency

        calibrator_fluxes = [1.0]
        observation.set_calibration_parameters(
            parset,
            calibrator_fluxes,
            observation.timepersample,
            observation.timepersample,
            observation.timepersample,
            observation.timepersample,
        )

        self.check_single_timechunk(observation, test_ms)

        params = observation.parameters
        assert params["fast_smoothnessreffrequency"] == fast_reference_frequency
        assert params["medium_smoothnessreffrequency"] == medium_reference_frequency

    @staticmethod
    def set_averaging_test_parameters(
        observation,
        calibration_parset,
        *,
        timesteps,
        freqsteps,
        calibrator_fluxes=(1.0,),
        dd_interval_factor=1,
    ):
        """Set the solution intervals in time slots and channels.

        The full-Jones intervals default to 1 time slot and 1 channel.
        """
        settings = calibration_parset["calibration_specific"]
        settings.update(
            {
                "average_visibilities": True,
                "max_peak_smearing": 0.15,
                "dd_interval_factor": dd_interval_factor,
            }
        )
        for solve_type in ["fast", "medium", "slow", "fulljones"]:
            settings[f"{solve_type}_freqstep_hz"] = (
                freqsteps.get(solve_type, 1) * observation.channelwidth
            )
        calibration_parset["imaging_specific"] = {"cellsize_arcsec": 1.5}
        observation.set_calibration_parameters(
            calibration_parset,
            list(calibrator_fluxes),
            timesteps["fast"] * observation.timepersample,
            timesteps["medium"] * observation.timepersample,
            timesteps["slow"] * observation.timepersample,
            timesteps.get("fulljones", 1) * observation.timepersample,
            target_flux=min(calibrator_fluxes),
        )

    def test_set_calibration_averaging_parameters_disabled(self, observation, calibration_parset):
        """Without average_visibilities, the data are not averaged before calibration."""
        steps = {"fast": 6, "medium": 6, "slow": 6}
        freqsteps = {"fast": 8, "medium": 8, "slow": 8}
        self.set_averaging_test_parameters(
            observation, calibration_parset, timesteps=steps, freqsteps=freqsteps
        )
        calibration_parset["calibration_specific"]["average_visibilities"] = False

        observation.set_calibration_averaging_parameters(
            calibration_parset, 0.3, ["fast", "medium", "slow"]
        )

        assert observation.parameters["calibration_timestep"] == 1
        assert observation.parameters["calibration_freqstep"] == 1

    @pytest.mark.parametrize(
        "calibration_radius, expected_timestep, expected_freqstep",
        [
            # Smearing allows 3.3 time slots and 14 channels; the solution
            # intervals allow at most 8 channels.
            pytest.param(0.3, 3, 8, id="time-smearing-limited"),
            # Smearing allows 1.4 time slots and 5.9 channels; 5 channels would
            # not divide the 8 channels of the data and solution intervals.
            pytest.param(0.7, 1, 4, id="frequency-smearing-limited"),
            # A single calibrator at the phase center gives no smearing limit.
            pytest.param(0.0, 6, 8, id="calibrator-at-phase-center"),
        ],
    )
    def test_set_calibration_averaging_parameters_limits_smearing(
        self,
        observation,
        calibration_parset,
        calibration_radius,
        expected_timestep,
        expected_freqstep,
    ):
        """The averaging is as large as the smearing at the farthest calibrator allows."""
        steps = {"fast": 6, "medium": 6, "slow": 6}
        freqsteps = {"fast": 8, "medium": 8, "slow": 8}
        self.set_averaging_test_parameters(
            observation, calibration_parset, timesteps=steps, freqsteps=freqsteps
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")  # e.g. a division by zero at radius 0
            observation.set_calibration_averaging_parameters(
                calibration_parset, calibration_radius, ["fast", "medium", "slow"]
            )

        assert observation.parameters["calibration_timestep"] == expected_timestep
        assert observation.parameters["calibration_freqstep"] == expected_freqstep

    @pytest.mark.parametrize(
        "solution_intervals, expected_timestep, expected_freqstep",
        [
            # Every averaged step must fit the 4 and 6 time slot and the 2 and 8
            # channel solution intervals exactly.
            pytest.param(["fast", "slow"], 2, 2, id="fast-and-slow"),
            # Solves that are not done do not limit the averaging.
            pytest.param(["slow"], 6, 8, id="slow-only"),
            # Applied full-Jones solutions have 1 time slot and 1 channel intervals.
            pytest.param(["slow", "fulljones"], 1, 1, id="fulljones"),
        ],
    )
    def test_set_calibration_averaging_parameters_fits_solution_intervals(
        self,
        observation,
        calibration_parset,
        solution_intervals,
        expected_timestep,
        expected_freqstep,
    ):
        """The averaging divides the solution interval of every solve that is done."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 4, "medium": 5, "slow": 6},
            freqsteps={"fast": 2, "medium": 1, "slow": 8},
        )

        # A radius of 0.05 degrees allows 12 time slots and 82 channels.
        observation.set_calibration_averaging_parameters(
            calibration_parset, 0.05, solution_intervals
        )

        assert observation.parameters["calibration_timestep"] == expected_timestep
        assert observation.parameters["calibration_freqstep"] == expected_freqstep

    def test_set_calibration_averaging_parameters_fits_the_observation(
        self, observation, calibration_parset
    ):
        """The averaging never exceeds the 6 time slots of the observation."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 10, "medium": 10, "slow": 10},
            freqsteps={"fast": 8, "medium": 8, "slow": 8},
        )

        # A radius of 0.05 degrees allows 12 time slots, so 10 would be chosen
        observation.set_calibration_averaging_parameters(
            calibration_parset, 0.05, ["fast", "medium", "slow"]
        )

        assert observation.parameters["calibration_timestep"] == 5

    def test_set_calibration_averaging_parameters_keeps_irregular_channels(
        self, observation, calibration_parset
    ):
        """Irregular channels are not averaged, as the first channel may be the narrowest."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 6, "medium": 6, "slow": 6},
            freqsteps={"fast": 8, "medium": 8, "slow": 8},
        )
        observation.channels_are_regular = False

        # A radius of 0.05 degrees allows 12 time slots and 82 channels
        observation.set_calibration_averaging_parameters(
            calibration_parset, 0.05, ["fast", "medium", "slow"]
        )

        assert observation.parameters["calibration_timestep"] == 6
        assert observation.parameters["calibration_freqstep"] == 1

    def test_set_calibration_averaging_parameters_limits_bda_channels(
        self, observation, calibration_parset
    ):
        """BDA cannot keep more channels than the averaged data have."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 6, "medium": 6, "slow": 6},
            freqsteps={"fast": 1, "medium": 8, "slow": 8},
        )
        # The 1-channel fast interval keeps all 8 channels in BDA
        assert observation.parameters["bda_minchannels"] == 8

        observation.set_calibration_averaging_parameters(calibration_parset, 0.05, ["medium"])

        assert observation.parameters["calibration_freqstep"] == 8
        assert observation.parameters["bda_minchannels"] == 1

    def test_set_calibration_averaging_parameters_fits_direction_dependent_intervals(
        self, observation, calibration_parset
    ):
        """The averaging divides the shorter intervals of bright calibrators."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 3, "medium": 3, "slow": 3},
            freqsteps={"fast": 8, "medium": 8, "slow": 8},
            calibrator_fluxes=(1.0, 2.0),
            dd_interval_factor=2,
        )
        # The 6 time slot interval has 2 solutions for the bright calibrator.
        assert observation.parameters["solint_fast_timestep"] == 6
        assert observation.parameters["fast_solutions_per_direction"] == [1, 2]

        observation.set_calibration_averaging_parameters(calibration_parset, 0.05, ["fast"])

        assert observation.parameters["calibration_timestep"] == 3

    @pytest.mark.parametrize(
        "applied_solution_spacings, expected_timestep, expected_freqstep",
        [
            # The planned intervals alone allow 6 time slots (the observation) and
            # 8 channels.
            pytest.param([], 6, 8, id="no-supplied-solutions"),
            # The averaged time slots must divide the 4 time slots of the supplied
            # solutions, even though the planned full-Jones interval is 60.
            pytest.param([(4 * TIMEPERSAMPLE, None)], 4, 8, id="whole-time-slots"),
            pytest.param(
                [(4 * TIMEPERSAMPLE * (1 + 1e-4), None)], 4, 8, id="nearly-whole-time-slots"
            ),
            # A spacing that is not a whole number of time slots or channels
            # disables the averaging in that dimension.
            pytest.param([(2.5 * TIMEPERSAMPLE, None)], 1, 8, id="fraction-of-a-time-slot"),
            pytest.param([(None, 2 * CHANNELWIDTH)], 6, 2, id="whole-channels"),
            # No averaged channel fits both the 3-channel grid and the 8 channels
            # of the data.
            pytest.param([(None, 3 * CHANNELWIDTH)], 6, 1, id="three-channel-grid"),
            pytest.param([(None, 2.5 * CHANNELWIDTH)], 6, 1, id="fraction-of-a-channel"),
            pytest.param(
                [(2 * TIMEPERSAMPLE, 4 * CHANNELWIDTH), (3 * TIMEPERSAMPLE, 2 * CHANNELWIDTH)],
                1,
                2,
                id="two-files",
            ),
        ],
    )
    def test_set_calibration_averaging_parameters_fits_supplied_solutions(
        self,
        observation,
        calibration_parset,
        applied_solution_spacings,
        expected_timestep,
        expected_freqstep,
    ):
        """The averaging divides the actual grid of supplied (pre-applied) solutions."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 12, "medium": 12, "slow": 12, "fulljones": 60},
            freqsteps={"fast": 8, "medium": 8, "slow": 8, "fulljones": 8},
        )
        assert np.isclose(observation.timepersample, TIMEPERSAMPLE)
        assert np.isclose(observation.channelwidth, CHANNELWIDTH)

        # A radius of 0.05 degrees allows 12 time slots and 82 channels.
        observation.set_calibration_averaging_parameters(
            calibration_parset,
            0.05,
            ["fast", "fulljones"],
            applied_solution_spacings=applied_solution_spacings,
        )

        assert observation.parameters["calibration_timestep"] == expected_timestep
        assert observation.parameters["calibration_freqstep"] == expected_freqstep

    @pytest.mark.parametrize(
        "average_visibilities, calibration_radius, expected_freqstep, expected_multiple",
        [
            # The 4-channel fast-phase and 8-channel slow-gain intervals
            pytest.param(False, 0.7, 1, 4, id="not-averaged"),
            # 4 averaged channels leave 1 averaged channel per fast-phase interval
            pytest.param(True, 0.7, 4, 1, id="averaged-to-the-interval"),
            # 2 averaged channels leave 2 averaged channels per fast-phase interval
            pytest.param(True, 1.4, 2, 2, id="averaged-to-half-the-interval"),
        ],
    )
    def test_get_calibration_channel_step_multiple_divides_the_averaged_intervals(
        self,
        observation,
        calibration_parset,
        average_visibilities,
        calibration_radius,
        expected_freqstep,
        expected_multiple,
    ):
        """The channel step must divide every solved interval after averaging."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 6, "medium": 6, "slow": 6},
            freqsteps={"fast": 4, "medium": 8, "slow": 8},
        )
        calibration_parset["calibration_specific"]["average_visibilities"] = average_visibilities
        observation.set_calibration_averaging_parameters(
            calibration_parset, calibration_radius, ["fast", "slow"]
        )

        multiple = observation.get_calibration_channel_step_multiple(["fast", "slow"])

        assert observation.parameters["calibration_freqstep"] == expected_freqstep
        assert multiple == expected_multiple

    def test_get_calibration_channel_step_multiple_does_not_thin_irregular_channels(
        self, observation, calibration_parset
    ):
        """Every Nth irregular channel would not sample the band evenly."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 6, "medium": 6, "slow": 6},
            freqsteps={"fast": 8, "medium": 8, "slow": 8},
        )
        observation.channels_are_evenly_spaced = False
        observation.set_calibration_averaging_parameters(calibration_parset, 0.05, ["fast"])

        assert observation.get_calibration_channel_step_multiple(["fast"]) == 1

    def test_get_calibration_channel_step_multiple_ignores_applied_solutions(
        self, observation, calibration_parset
    ):
        """Applied solutions are interpolated to the channels used, so they do not limit
        the channel step, only the averaging."""
        self.set_averaging_test_parameters(
            observation,
            calibration_parset,
            timesteps={"fast": 6, "medium": 6, "slow": 6, "fulljones": 6},
            freqsteps={"fast": 8, "medium": 8, "slow": 8, "fulljones": 1},
        )
        observation.set_calibration_averaging_parameters(
            calibration_parset,
            0.05,
            ["fast", "fulljones"],
            applied_solution_spacings=[(None, CHANNELWIDTH)],
        )

        assert observation.parameters["calibration_freqstep"] == 1
        assert observation.get_calibration_channel_step_multiple(["fast"]) == 8

    def test_set_calibration_channel_step_sets_the_channel_sets(self, observation):
        """Channel sets use all channels, so the solves are not thinned."""
        observation.parameters.update(calibration_freqstep=1, bda_minchannels=1)

        observation.set_calibration_channel_step(1, 4)

        assert observation.parameters["calibration_channel_sets"] == 4
        assert observation.parameters["calibration_channel_step"] == 1

    @pytest.mark.parametrize("channel_step", [1, 2, 3, 4])
    def test_set_calibration_channel_step_records_the_averaged_channel_spacing(
        self, observation, channel_step
    ):
        observation.parameters.update(calibration_freqstep=2, bda_minchannels=1)

        observation.set_calibration_channel_step(channel_step)

        assert observation.parameters["calibration_channel_step"] == channel_step
        # The spacing of the channels averaged in pairs
        assert observation.parameters["calibration_channel_spacing"] == pytest.approx(
            2 * CHANNELWIDTH
        )

    def test_set_calibration_channel_step_gives_the_spacing_of_decreasing_frequencies(
        self, observation
    ):
        """The spacing is negative when the channels are listed in decreasing frequency,
        which moves the thinned solutions in the right direction."""
        observation.channelfreqs = observation.channelfreqs[::-1]
        observation.parameters.update(calibration_freqstep=1, bda_minchannels=1)

        observation.set_calibration_channel_step(2)

        assert observation.parameters["calibration_channel_spacing"] == pytest.approx(-CHANNELWIDTH)

    @pytest.mark.parametrize("channel_step, channel_sets", [(1, 1), (4, 1), (1, 4)])
    def test_set_calibration_channel_step_caps_bda_minchannels_at_the_channels_read(
        self, observation, channel_step, channel_sets
    ):
        """The minimum number of BDA channels also counts the solution intervals of
        unused solves, but DP3 refuses one above the channels that a solve reads."""
        observation.parameters.update(calibration_freqstep=1, bda_minchannels=8)

        observation.set_calibration_channel_step(channel_step, channel_sets)

        assert observation.parameters["bda_minchannels"] == 8 // max(channel_step, channel_sets)
        assert observation.parameters["calibration_channel_blocks"] is None

    def test_set_calibration_channel_step_records_the_channel_blocks(self, observation):
        """The blocks are recorded, and the minimum number of BDA channels of the band
        is kept, as each block gets its share of it."""
        observation.parameters.update(calibration_freqstep=1, bda_minchannels=8)
        blocks = [(0, 5, 0, 3), (1, 7, 3, 6), (4, 4, 6, 8)]

        observation.set_calibration_channel_step(1, 3, blocks)

        assert observation.parameters["calibration_channel_sets"] == 3
        assert observation.parameters["calibration_channel_blocks"] == blocks
        assert observation.parameters["bda_minchannels"] == 8

    def test_get_calibration_channel_block_cell_is_a_whole_interval_of_every_solve(
        self, observation
    ):
        """The cell is the least common multiple of the averaged intervals (not their
        greatest common divisor, which the channel step divides)."""
        observation.parameters.update(
            calibration_freqstep=2, solint_fast_freqstep=4, solint_slow_freqstep=6
        )

        assert observation.get_calibration_channel_block_cell(["fast", "slow"]) == 6
        assert observation.get_calibration_channel_step_multiple(["fast", "slow"]) == 1

    def test_get_calibration_channel_block_cell_does_not_split_irregular_channels(
        self, observation
    ):
        """The margins are counted in channels of one spacing."""
        observation.parameters.update(
            calibration_freqstep=1, solint_fast_freqstep=2, fast_smoothness_dd_factors=[1.0]
        )
        parset = {
            "calibration_specific": {
                "fast_smoothnessconstraint": 1e6,
                "calibration_channel_block_margin": 1.0,
            }
        }
        observation.channels_are_evenly_spaced = False

        assert observation.get_calibration_channel_block_cell(["fast"]) == 0
        assert observation.get_calibration_channel_block_margin(parset, ["fast"]) == 0

    @pytest.mark.parametrize(
        "fast_constraint, fast_dd_factors, reference_scaling, slow_constraint, fraction, "
        "expected_margin",
        [
            # The fast constraint is sent divided by the smallest direction factor: DP3
            # smooths over half of 300 kHz plus one 48.8 kHz interval, 4.1 cells of 48.8 kHz
            pytest.param(100e3, [1 / 3, 1.0], None, 200e3, 1.0, 5, id="smallest-dd-factor"),
            # DP3 scales the window by frequency / smoothnessreffrequency, up to 1.5 at
            # the top of the band: 225 kHz plus an interval
            pytest.param(100e3, [1 / 3, 1.0], 1.5, 200e3, 1.0, 6, id="reference-frequency"),
            # DP3's window starts unscaled, so a reference frequency above the band
            # does not shorten the reach
            pytest.param(100e3, [1 / 3, 1.0], 0.5, 200e3, 1.0, 5, id="reference-above-band"),
            # The slow constraint, which has no reference frequency, reaches farthest
            pytest.param(100e3, [1.0, 1.0], 1.5, 400e3, 1.0, 6, id="widest-solve"),
            # Half of 50 kHz plus an interval
            pytest.param(100e3, [1.0, 1.0], None, 50e3, 0.5, 2, id="fraction"),
            pytest.param(100e3, [1.0, 1.0], None, 50e3, 0.0, 0, id="no-margin"),
            # Solves that are not smoothed have no reach
            pytest.param(0.0, [1.0, 1.0], None, 0.0, 1.0, 0, id="no-smoothing"),
        ],
    )
    def test_get_calibration_channel_block_margin_is_a_fraction_of_the_longest_reach(
        self,
        observation,
        fast_constraint,
        fast_dd_factors,
        reference_scaling,
        slow_constraint,
        fraction,
        expected_margin,
    ):
        """The margin is the fraction of the longest reach of the smoothing that DP3
        applies, in whole cells of 2 channels."""
        observation.parameters.update(
            calibration_freqstep=1,
            solint_fast_freqstep=2,
            solint_slow_freqstep=2,
            fast_smoothness_dd_factors=fast_dd_factors,
            slow_smoothness_dd_factors=[1.0, 1.0],
            fast_smoothnessreffrequency=(
                observation.endfreq / reference_scaling if reference_scaling else None
            ),
        )
        parset = {
            "calibration_specific": {
                "fast_smoothnessconstraint": fast_constraint,
                "slow_smoothnessconstraint": slow_constraint,
                "calibration_channel_block_margin": fraction,
            }
        }

        margin = observation.get_calibration_channel_block_margin(parset, ["fast", "slow"])

        assert margin == expected_margin

    def test_set_prediction_parameters(self, observation, test_ms):
        observation.set_prediction_parameters("sector_1", ["patch_a", "patch_b"])

        assert observation.parameters["ms_filename"] == test_ms
        assert observation.parameters["ms_model_filename"] == "test.ms.sector_1_modeldata"
        assert observation.parameters["ms_subtracted_filename"] == "test.ms.sector_1"
        assert observation.ms_subtracted_filename == "test.ms.sector_1"
        assert observation.ms_field == "test.ms_field"
        assert observation.ms_predict_di == "test.ms.sector_1_di.ms"
        assert observation.parameters["patch_names"] == ["patch_a", "patch_b"]
        assert observation.parameters["predict_starttime"] == "29Mar2013/13:59:52.907"
        assert observation.parameters["predict_ntimes"] == 0

    @pytest.mark.parametrize(
        "preapply_dd_solutions, expected_image_timestep, expected_image_freqstep, "
        "expected_minchannels",
        [(False, 2, 1, 2), (True, 2, 8, 1)],
    )
    def test_set_imaging_parameters(
        self,
        observation,
        test_ms,
        preapply_dd_solutions,
        expected_image_timestep,
        expected_image_freqstep,
        expected_minchannels,
    ):
        """Preapplied DD solutions allow more time/frequency averaging."""
        observation.set_imaging_parameters(
            sector_name="sector_1",
            cellsize_arcsec=3.0,
            max_peak_smearing=0.1,
            width_ra=1.2,
            width_dec=0.8,
            # Without preapplied DD solutions, imaging must preserve the fast-solve
            # cadence so solutions can still be applied accurately. That caps the
            # image timestep at the solution interval of 20 s / 10.0139008 s =
            # 1.997, which the solves round to 2 slots. With preapplied DD
            # solutions, the smearing limit of 27.0 s is the active constraint,
            # which is rounded down to 2 slots.
            min_solve_timestep=20.0,
            min_solve_timestep_short_baselines=60.0,
            min_solve_freqstep=observation.channelwidth,
            min_solve_freqstep_short_baselines=observation.channelwidth * 4,
            preapply_dd_solutions=preapply_dd_solutions,
        )

        assert observation.parameters["ms_filename"] == test_ms
        assert observation.parameters["ms_prep_filename"] == "test.sector_1_prep.ms"
        assert observation.parameters["image_freqstep"] == expected_image_freqstep
        assert observation.parameters["image_timestep"] == expected_image_timestep
        # The 60 s short-baseline interval is 6 time slots of 10.0139008 s
        maxinterval = observation.parameters["image_bda_maxinterval"]
        assert math.floor(maxinterval / observation.timepersample) == 6
        # The 4-channel short-baseline interval gives 2 BDA channels, but averaging
        # all 8 channels into one leaves only one
        assert observation.parameters["image_bda_minchannels"] == expected_minchannels

    @pytest.mark.parametrize(
        "average_visibilities, expected_numchannels, expected_minchannels",
        [
            pytest.param(True, 1, 1, id="averaged-to-one-channel"),
            pytest.param(False, 8, 2, id="not-averaged"),
        ],
    )
    def test_set_imaging_parameters_caps_bda_minchannels_at_the_averaged_channels(
        self, observation, average_visibilities, expected_numchannels, expected_minchannels
    ):
        """DP3's BDA averager fails when its minimum exceeds the channels it receives."""
        observation.set_imaging_parameters(
            sector_name="sector_1",
            cellsize_arcsec=3.0,
            max_peak_smearing=0.1,
            width_ra=1.2,
            width_dec=0.8,
            min_solve_timestep=20.0,
            min_solve_timestep_short_baselines=60.0,
            min_solve_freqstep=observation.channelwidth,
            min_solve_freqstep_short_baselines=observation.channelwidth * 4,
            preapply_dd_solutions=True,
            average_visibilities=average_visibilities,
        )

        assert observation.parameters["image_freqstep"] == 8
        assert observation.parameters["image_numchannels"] == expected_numchannels
        assert observation.parameters["image_bda_minchannels"] == expected_minchannels

    def set_test_imaging_parameters(self, observation, preapply_dd_solutions, channel_step):
        observation.set_imaging_parameters(
            sector_name="sector_1",
            cellsize_arcsec=3.0,
            max_peak_smearing=0.1,
            width_ra=1.2,
            width_dec=0.8,
            min_solve_timestep=20.0,
            min_solve_timestep_short_baselines=60.0,
            min_solve_freqstep=observation.channelwidth,
            min_solve_freqstep_short_baselines=observation.channelwidth,
            preapply_dd_solutions=preapply_dd_solutions,
            channel_step=channel_step,
        )

    @pytest.mark.parametrize(
        "channel_step, expected_numchannels",
        [
            pytest.param(1, 8, id="all-channels"),
            pytest.param(2, 4, id="every-second-channel"),
            pytest.param(4, 2, id="every-fourth-channel"),
        ],
    )
    def test_set_imaging_parameters_thins_the_averaged_channels(
        self, observation, channel_step, expected_numchannels
    ):
        self.set_test_imaging_parameters(observation, False, channel_step)

        assert observation.parameters["image_freqstep"] == 1
        assert observation.parameters["image_channel_step"] == channel_step
        assert observation.parameters["image_numchannels"] == expected_numchannels
        # BDA cannot keep more channels than are left
        assert observation.parameters["image_bda_minchannels"] == expected_numchannels

    def test_set_imaging_parameters_rejects_a_step_that_does_not_divide_the_channels(
        self, observation
    ):
        # With preapplied DD solutions, the 8 channels are averaged into one
        with pytest.raises(ValueError, match="channel step 2 does not divide the 1 averaged"):
            self.set_test_imaging_parameters(observation, True, 2)

    @pytest.mark.parametrize("time_slots", [6, 29])
    def test_set_imaging_parameters_gives_the_bda_interval_in_seconds(
        self, observation, time_slots
    ):
        """DP3 takes the maximum BDA interval in seconds and rounds it down to time slots."""
        # 29 time slots of exactly 29 x 10.0139008 s would round down to 28 slots,
        # because of the floating-point error
        observation.numsamples = 100
        observation.set_imaging_parameters(
            sector_name="sector_1",
            cellsize_arcsec=3.0,
            max_peak_smearing=0.1,
            width_ra=1.2,
            width_dec=0.8,
            min_solve_timestep=20.0,
            min_solve_timestep_short_baselines=time_slots * observation.timepersample,
            min_solve_freqstep=observation.channelwidth,
            min_solve_freqstep_short_baselines=observation.channelwidth * 4,
            preapply_dd_solutions=False,
        )

        maxinterval = observation.parameters["image_bda_maxinterval"]
        assert math.floor(maxinterval / observation.timepersample) == time_slots

    def test_set_imaging_parameters_rounds_the_averaging_steps_down(self, observation):
        """The averaging steps never exceed the widths allowed by the smearing limit."""
        # At 150 MHz, 1.5 degrees from the center, with 1.5 arcsec pixels and 15%
        # smearing, the targets are 75.4 kHz and 6.7 s. The nearest steps of 2
        # channels (97.7 kHz) and 3 time slots (6 s) would smear the peak by 18%
        observation.referencefreq = 150e6
        observation.channelwidth = 48828.125
        observation.numchannels = 40
        observation.timepersample = 2.0
        observation.numsamples = 1800
        max_peak_smearing = 0.15
        cellsize_arcsec = 1.5
        radius_deg = 1.5

        observation.set_imaging_parameters(
            sector_name="sector_1",
            cellsize_arcsec=cellsize_arcsec,
            max_peak_smearing=max_peak_smearing,
            width_ra=2 * radius_deg,
            width_dec=2 * radius_deg,
            min_solve_timestep=1e9,
            min_solve_timestep_short_baselines=1e9,
            min_solve_freqstep=1e9,
            min_solve_freqstep_short_baselines=1e9,
            preapply_dd_solutions=True,
        )

        freqstep = observation.parameters["image_freqstep"]
        timestep = observation.parameters["image_timestep"]
        assert (freqstep, timestep) == (1, 3)
        # Each of time and bandwidth smearing gets half of the allowed reduction
        reduction_factor = np.sqrt(1.0 - max_peak_smearing)
        resolution = 3.0 * cellsize_arcsec / 3600.0
        assert (
            observation.get_bandwidth_smearing_factor(
                observation.referencefreq,
                freqstep * observation.channelwidth,
                radius_deg,
                resolution,
            )
            >= reduction_factor
        )
        assert timestep * observation.timepersample <= observation.get_target_timewidth(
            radius_deg, resolution, reduction_factor
        )

    def test_get_target_averaging_widths_splits_smearing(self, observation):
        """Time and bandwidth smearing each get half of the allowed peak reduction."""
        delta_theta = 0.6
        resolution = 3.0 * 3.0 / 3600.0  # three 3-arcsec pixels across the beam
        reduction_factor = np.sqrt(1.0 - 0.1)

        timewidth, bandwidth = observation.get_target_averaging_widths(delta_theta, 3.0, 0.1)

        assert timewidth == pytest.approx(
            observation.get_target_timewidth(delta_theta, resolution, reduction_factor)
        )
        assert bandwidth == pytest.approx(
            observation.get_target_bandwidth(
                observation.referencefreq, delta_theta, resolution, reduction_factor
            )
        )

    def test_get_target_averaging_widths_caps_small_fields(self, observation):
        """Very small fields are capped at 120 s and 2 MHz of averaging."""
        assert observation.get_target_averaging_widths(1e-4, 3.0, 0.1) == (120, 2e6)

    def test_get_max_uvw_wavelengths_takes_absolute_values_in_the_time_range(self, test_ms):
        """The largest u, v and w are taken as absolute values, at the highest frequency,
        of the rows in the observation's time range."""
        with pt.table(test_ms, ack=False) as table:
            times = sorted(set(table.getcol("TIME")))
            uvw = table.query(f"TIME >= {times[3]}").getcol("UVW")
        observation = Observation(test_ms, starttime=times[3])
        wavelength = 299792458.0 / observation.endfreq
        # The largest v of the test MS is negative
        assert np.abs(uvw[:, 1]).max() > uvw[:, 1].max()

        max_uv, max_w = observation.get_max_uvw_wavelengths()

        assert max_uv == pytest.approx(np.abs(uvw[:, :2]).max() / wavelength)
        assert max_w == pytest.approx(np.abs(uvw[:, 2]).max() / wavelength)

    @pytest.mark.parametrize(
        "freqstep, expected",
        [(1, 1), (2, 2), (3, 4), (5, 4), (6, 8), (7, 8), (8, 8), (9, 8)],
    )
    def test_get_nearest_freqstep(self, observation, freqstep, expected):
        assert observation.get_nearest_freqstep(freqstep) == expected

    def test_get_target_timewidth(self, observation):
        """The time smearing helper should match the analytic Rapthor formula."""
        delta_theta = 1.0
        resolution = 0.01
        reduction_factor = 0.9

        expected_delta_time = np.sqrt(
            (1.0 - reduction_factor) / (1.22e-9 * (delta_theta / resolution) ** 2.0)
        )

        assert np.isclose(
            observation.get_target_timewidth(delta_theta, resolution, reduction_factor),
            expected_delta_time,
        )

    def test_get_bandwidth_smearing_factor(self, observation):
        """The bandwidth smearing helper should match the analytic Rapthor formula."""
        freq = 150.0
        delta_freq = 1.0
        delta_theta = 1.0
        resolution = 0.01
        beta = (delta_freq / freq) * (delta_theta / resolution)
        gamma = 2 * (np.log(2) ** 0.5)
        expected_reduction_factor = ((np.pi**0.5) / (gamma * beta)) * (math.erf(beta * gamma / 2.0))

        assert np.isclose(
            observation.get_bandwidth_smearing_factor(freq, delta_freq, delta_theta, resolution),
            expected_reduction_factor,
        )

    @pytest.mark.parametrize(
        "freq, delta_theta, resolution, reduction_factor",
        [
            pytest.param(150.0, 1.0, 0.01, 0.9, id="generic"),
            # HBA at 1, 1.5 and 2.5 degrees with 1.5-arcsec pixels: the widths
            # (about 114, 76 and 45 kHz) are below 0.1% of the frequency
            pytest.param(150e6, 1.0, 4.5 / 3600, np.sqrt(0.85), id="hba-1deg"),
            pytest.param(150e6, 1.5, 4.5 / 3600, np.sqrt(0.85), id="hba-1.5deg"),
            pytest.param(150e6, 2.5, 4.5 / 3600, np.sqrt(0.85), id="hba-2.5deg"),
        ],
    )
    def test_get_target_bandwidth(
        self, observation, freq, delta_theta, resolution, reduction_factor
    ):
        """The target bandwidth is the widest that gives the requested reduction."""
        target_bandwidth = observation.get_target_bandwidth(
            freq, delta_theta, resolution, reduction_factor
        )

        reduction = observation.get_bandwidth_smearing_factor(
            freq, target_bandwidth, delta_theta, resolution
        )
        assert reduction >= reduction_factor
        assert reduction == pytest.approx(reduction_factor, rel=1e-6)

    def test_get_target_bandwidth_at_one_degree_for_hba(self, observation):
        """The smearing limit at 1 degree is about 114 kHz at 150 MHz."""
        target_bandwidth = observation.get_target_bandwidth(150e6, 1.0, 4.5 / 3600, np.sqrt(0.85))

        assert target_bandwidth == pytest.approx(114e3, rel=0.01)


@pytest.fixture
def make_chunking_observation(field, monkeypatch):
    """Create evenly spaced sample midpoints in seconds, starting at zero by default.

    The field must initialize before MS reads are skipped.
    """

    def skip_ms_scan(self):
        self.startsat_startofms = False
        self.goesto_endofms = False

    monkeypatch.setattr(Observation, "scan_ms", skip_ms_scan)

    def make(num_samples, timepersample=10, ms_filename="test.ms", starttime=0):
        sample_times = [starttime + index * timepersample for index in range(num_samples)]
        obs = Observation(ms_filename, starttime=sample_times[0], endtime=sample_times[-1])
        obs.timepersample = timepersample
        obs.numsamples = num_samples
        obs.high_el_starttime = obs.starttime
        obs.high_el_endtime = obs.endtime
        return obs, sample_times

    return make


def samples_in_chunks(sample_times, chunks):
    """List the original sample timestamps selected by each chunk (as a scan of the
    chunk selects them, with >= and <=)."""
    return samples_in_chunk_times(
        sample_times, [(chunk.name, chunk.starttime, chunk.endtime) for chunk in chunks]
    )


def samples_in_chunk_times(sample_times, chunk_times):
    """List the sample timestamps selected by each chunk planned by chunk_times."""
    return [
        [time for time in sample_times if starttime <= time <= endtime]
        for _, starttime, endtime in chunk_times
    ]


@pytest.mark.parametrize(
    "num_samples, max_nodes, expected_chunks",
    [
        pytest.param(6, 1, [[0, 10, 20, 30, 40, 50]], id="one_node_keeps_all_samples"),
        pytest.param(6, 0, [[0, 10, 20, 30, 40, 50]], id="no_node_count_keeps_all_samples"),
        pytest.param(6, 2, [[0, 10, 20], [30, 40, 50]], id="two_equal_chunks"),
        pytest.param(7, 3, [[0, 10, 20], [30, 40], [50, 60]], id="uneven_split_keeps_every_sample"),
        pytest.param(
            8, 3, [[0, 10, 20], [30, 40, 50], [60, 70]], id="uneven_split_with_eight_samples"
        ),
        pytest.param(2, 19, [[0, 10]], id="two_samples_stay_together"),
        pytest.param(3, 19, [[0, 10, 20]], id="avoid_a_one_sample_chunk"),
        pytest.param(4, 19, [[0, 10], [20, 30]], id="at_least_two_samples_per_chunk"),
    ],
)
def test_chunking_full_data(
    field, make_chunking_observation, num_samples, max_nodes, expected_chunks
):
    """Use every sample, sharing work across nodes without making chunks too small."""
    obs, sample_times = make_chunking_observation(num_samples)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = max_nodes

    chunk_observations(field, steps=[], data_fraction=1.0)

    assert samples_in_chunks(sample_times, field.observations) == expected_chunks


def test_chunking_full_data_fills_the_solve_slots_of_the_nodes(field, make_chunking_observation):
    """A node that runs several calibration solves at once takes as many chunks."""
    obs, sample_times = make_chunking_observation(6)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 1
    field.parset["cluster_specific"]["calibration_solves_per_node"] = 3

    chunk_observations(field, steps=[], data_fraction=1.0)

    assert samples_in_chunks(sample_times, field.observations) == [[0, 10], [20, 30], [40, 50]]


def test_chunking_full_data_limits_each_observation_to_node_count(field, make_chunking_observation):
    """Both short and long observations split into two chunks for two nodes."""
    short_obs, short_times = make_chunking_observation(6, ms_filename="short.ms")
    long_obs, long_times = make_chunking_observation(12, ms_filename="long.ms")
    field.full_observations = [short_obs, long_obs]
    field.parset["cluster_specific"]["max_nodes"] = 2

    chunk_observations(field, steps=[], data_fraction=1.0)

    assert len(field.observations) == 4
    short_chunks = [chunk for chunk in field.observations if chunk.ms_filename == "short.ms"]
    long_chunks = [chunk for chunk in field.observations if chunk.ms_filename == "long.ms"]
    assert samples_in_chunks(short_times, short_chunks) == [[0, 10, 20], [30, 40, 50]]
    assert samples_in_chunks(long_times, long_chunks) == [
        [0, 10, 20, 30, 40, 50],
        [60, 70, 80, 90, 100, 110],
    ]


@pytest.mark.parametrize(
    "num_samples, solve_time, expected_chunks",
    [
        pytest.param(2, 30, [[0, 10]], id="too_short_for_one_solve"),
        pytest.param(4, 30, [[0, 10, 20, 30]], id="too_short_for_two_solves"),
        pytest.param(6, 30, [[0, 10, 20], [30, 40, 50]], id="exactly_two_solves"),
        pytest.param(7, 30, [[0, 10, 20], [30, 40, 50, 60]], id="extra_sample_is_kept"),
        pytest.param(6, 31, [[0, 10, 20], [30, 40, 50]], id="solve_rounds_to_three_samples"),
        pytest.param(5, 30, [[0, 10, 20], [30, 40]], id="partial_solve_takes_a_spare_node"),
        pytest.param(8, 31, [[0, 10, 20], [30, 40, 50], [60, 70]], id="partial_solve_at_the_end"),
        pytest.param(5, 20, [[0, 10], [20, 30, 40]], id="one_sample_partial_solve_is_kept"),
        pytest.param(
            11,
            30,
            [[0, 10, 20], [30, 40, 50], [60, 70, 80, 90, 100]],
            id="partial_solve_without_a_spare_node_is_kept",
        ),
        pytest.param(
            12,
            30,
            [[0, 10, 20, 30, 40, 50], [60, 70, 80], [90, 100, 110]],
            id="node_count_spreads_whole_solves",
        ),
        pytest.param(
            23,
            30,
            [
                [0, 10, 20, 30, 40, 50, 60, 70, 80],
                [90, 100, 110, 120, 130, 140],
                [150, 160, 170, 180, 190, 200, 210, 220],
            ],
            id="chunks_differ_by_at_most_one_solve",
        ),
    ],
)
def test_chunking_respects_calibration_duration(
    field, make_chunking_observation, num_samples, solve_time, expected_chunks
):
    """Chunks hold whole solution intervals, as DP3 counts them: a 30-second or a
    31-second solve spans three 10-second samples. Only the end of the observation
    holds a partial interval, in a chunk of its own if a node is spare (and it holds
    two samples), as DP3 solves it on its own either way."""
    obs, sample_times = make_chunking_observation(num_samples)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 3
    steps = [
        {
            "do_calibrate": True,
            "calibration_strategy": {"di": ["full_jones"]},
            "fulljones_timestep_sec": solve_time,
        }
    ]

    chunk_observations(field, steps, data_fraction=1.0)

    assert samples_in_chunks(sample_times, field.observations) == expected_chunks


@pytest.mark.parametrize(
    "step, expected_chunk_count",
    [
        pytest.param(
            {
                "calibration_strategy": {"dd": ["fast_phase", "medium_phase"]},
                "fast_timestep_sec": 10,
                "medium_timestep_sec": 20,
                "slow_timestep_sec": 30,
                "fulljones_timestep_sec": 90,
            },
            3,
            id="phase_only_uses_the_medium_interval",
        ),
        pytest.param(
            {
                "calibration_strategy": {"dd": ["fast_phase", "medium_phase"]},
                "fast_timestep_sec": 10,
            },
            3,
            id="missing_interval_uses_the_field_setting",
        ),
        pytest.param(
            {
                # DP3 rounds 25 s to two samples before multiplying by the factor
                "calibration_strategy": {"dd": ["fast_phase", "medium_phase"]},
                "fast_timestep_sec": 10,
                "medium_timestep_sec": 25,
            },
            3,
            id="factor_multiplies_the_interval_in_samples",
        ),
        pytest.param(
            {
                "calibration_strategy": {"di": ["full_jones"]},
                "slow_timestep_sec": 30,
                "fulljones_timestep_sec": 30,
            },
            4,
            id="full_jones_interval_is_not_multiplied",
        ),
        pytest.param(
            {
                "fast_timestep_sec": 10,
                "medium_timestep_sec": 20,
                "slow_timestep_sec": 30,
                "fulljones_timestep_sec": 90,
            },
            2,
            id="missing_strategy_uses_the_default_solves",
        ),
    ],
)
def test_chunking_uses_the_solves_of_the_strategy(
    field, make_chunking_observation, step, expected_chunk_count
):
    """Chunk by the longest interval solved: 40 s (four samples) for a medium-phase
    solve with a DD interval factor of two, 30 s for full-Jones, 60 s for slow gains."""
    obs, _ = make_chunking_observation(12)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 19
    field.dd_interval_factor = 2
    field.medium_timestep_sec = 20

    chunk_observations(field, [{"do_calibrate": True, **step}], data_fraction=1.0)

    assert len(field.observations) == expected_chunk_count


@pytest.mark.parametrize(
    "dd_solves, expected_chunk_count",
    [
        pytest.param(["fast_phase", "medium_phase"], 6, id="phases"),
        pytest.param(["fast_phase", "medium_phase", "slow_gains"], 4, id="phases_and_gains"),
    ],
)
def test_chunking_follows_the_screen_solves(
    field, make_chunking_observation, dd_solves, expected_chunk_count
):
    """Screens are solved at the 20-second fast-phase interval (two samples), and the
    30-second slow-gain one (three samples) if slow gains are solved, but never at the
    40-second medium-phase one, and without DD solution intervals."""
    obs, _ = make_chunking_observation(12)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 19
    field.dd_interval_factor = 2
    field.generate_screens = True
    step = {
        "do_calibrate": True,
        "calibration_strategy": {"dd": dd_solves},
        "fast_timestep_sec": 20,
        "medium_timestep_sec": 40,
        "slow_timestep_sec": 30,
    }

    chunk_observations(field, [step], data_fraction=1.0)

    assert len(field.observations) == expected_chunk_count


def test_chunking_screens_solve_phases_at_the_first_dd_interval(field, make_chunking_observation):
    """When slow gains are the first DD solve, the screen phases are solved at the
    20-second slow-gain interval (two samples), not the 30-second fast-phase one."""
    obs, _ = make_chunking_observation(12)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 19
    field.generate_screens = True
    step = {
        "do_calibrate": True,
        "calibration_strategy": {"dd": ["slow_gains", "medium_phase"]},
        "fast_timestep_sec": 30,
        "medium_timestep_sec": 40,
        "slow_timestep_sec": 20,
    }

    chunk_observations(field, [step], data_fraction=1.0)

    assert len(field.observations) == 6


def _full_jones_step(fulljones_timestep_sec, **updates):
    return {
        "do_calibrate": True,
        "calibration_strategy": {"di": ["full_jones"]},
        "fulljones_timestep_sec": fulljones_timestep_sec,
        **updates,
    }


def test_selfcal_cycles_chunk_the_whole_observation_for_their_own_solves(
    field, make_chunking_observation
):
    """On three nodes, 69 samples make three chunks for 30-second phase solves and for
    150-second slow-gain solves, but with different edges (24 and 48 samples, or 30
    and 45). Both cycles use all the data, each in chunks of its own solves, so the
    slow-gain cycle chunks again."""
    obs, sample_times = make_chunking_observation(69)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 3
    field.dd_interval_factor = 1
    phase_only = {
        "do_calibrate": True,
        "calibration_strategy": {"dd": ["fast_phase", "medium_phase"]},
        "fast_timestep_sec": 10,
        "medium_timestep_sec": 30,
        "peel_outliers": True,
    }
    slow_gains = {
        **phase_only,
        "calibration_strategy": {"dd": ["fast_phase", "medium_phase", "slow_gains"]},
        "slow_timestep_sec": 150,
        "peel_outliers": False,
    }
    steps = [phase_only, slow_gains]

    chunk_observations(field, steps[:1], data_fraction=1.0, shared_steps=steps)
    observations = field.observations

    chunks = samples_in_chunks(sample_times, observations)
    rechunk_observations(field, steps, 1)

    assert [len(chunk) for chunk in chunks] == [24, 24, 21]
    assert [len(chunk) for chunk in samples_in_chunks(sample_times, field.observations)] == [
        30,
        15,
        24,
    ]


def test_rechunking_does_not_scan_the_data_for_unchanged_chunks(
    field, make_chunking_observation, monkeypatch
):
    """A cycle with the same solves keeps the chunks without scanning the data again,
    although a scan moves the planned chunk times, which start a hundredth of a sample
    before the high-elevation period, to the times of the chunks' samples."""
    obs, _ = make_chunking_observation(720)
    obs.high_el_starttime = 100
    obs.high_el_endtime = 7000
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 1
    steps = [_full_jones_step(600), _full_jones_step(600)]
    chunk_observations(field, steps[:1], shared_steps=steps)
    observations = field.observations
    assert observations[0].starttime == pytest.approx(99.9)
    for chunk in observations:
        chunk.starttime = round(chunk.starttime / 10) * 10
        chunk.endtime = round(chunk.endtime / 10) * 10

    def scan_ms(self):
        raise AssertionError("The data were scanned again")

    monkeypatch.setattr(Observation, "scan_ms", scan_ms)

    rechunk_observations(field, steps, 1)
    assert field.observations is observations


def test_rechunking_keeps_a_chunk_whose_first_sample_is_missing(
    field, make_chunking_observation, monkeypatch
):
    """A scan moves the start of the second of two 6-sample chunks to the next sample
    when the sample at 60 s is missing, and a cycle with the same solves keeps it."""
    obs, _ = make_chunking_observation(12)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 19
    steps = [_full_jones_step(60), _full_jones_step(60)]
    chunk_observations(field, steps[:1], data_fraction=1.0)
    observations = field.observations
    assert observations[1].starttime == 60
    observations[1].starttime = 70

    def scan_ms(self):
        raise AssertionError("The data were scanned again")

    monkeypatch.setattr(Observation, "scan_ms", scan_ms)

    rechunk_observations(field, steps, 1)
    assert field.observations is observations


def test_rechunking_keeps_the_chunks_of_a_cycle_without_calibration(
    field, make_chunking_observation
):
    """An image-only cycle applies the solutions of the cycles before it, so it keeps
    their chunks rather than splitting into the six 2-sample chunks of no solves."""
    obs, _ = make_chunking_observation(12)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 19
    steps = [
        _full_jones_step(60, peel_outliers=True),
        {"do_calibrate": False, "peel_outliers": False},
    ]
    chunk_observations(field, steps[:1], data_fraction=1.0)
    observations = field.observations

    rechunk_observations(field, steps, 1)

    assert field.observations is observations
    assert len(observations) == 2


@pytest.mark.parametrize(
    "fulljones_timestep_sec, max_nodes, expected_chunk_count",
    [
        pytest.param(30, 19, 4, id="shorter_solves_split_into_more_chunks"),
        pytest.param(30, 2, 2, id="node_count_keeps_the_same_chunks"),
    ],
)
def test_rechunking_follows_the_chunks_of_the_cycle(
    field, make_chunking_observation, fulljones_timestep_sec, max_nodes, expected_chunk_count
):
    """A 60-second solve gives two 6-sample chunks; a 30-second solve gives four
    3-sample chunks unless the node count limits them to two again. The steps are
    not changed."""
    obs, _ = make_chunking_observation(12)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = max_nodes
    steps = [_full_jones_step(60), _full_jones_step(fulljones_timestep_sec)]
    chunk_observations(field, steps[:1], data_fraction=1.0)
    observations = field.observations

    rechunk_observations(field, steps, 1)

    assert len(field.observations) == expected_chunk_count
    if expected_chunk_count == len(observations):
        assert field.observations is observations
    assert "peel_outliers" not in steps[-1]


def test_chunking_ignores_solve_duration_when_calibration_is_disabled(
    field, make_chunking_observation
):
    """An unused calibration interval must not prevent splitting across three nodes."""
    obs, sample_times = make_chunking_observation(6)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 3
    steps = [{"do_calibrate": False, "fulljones_timestep_sec": 600}]

    chunk_observations(field, steps, data_fraction=1.0)

    assert samples_in_chunks(sample_times, field.observations) == [[0, 10], [20, 30], [40, 50]]


def test_chunking_calibration_duration_applies_to_each_observation(
    field, make_chunking_observation
):
    """A 60-second solve spans six samples at 10 s/sample, but only three at 20 s/sample.
    In both, the two leftover samples take a spare node."""
    short_interval_obs, short_interval_times = make_chunking_observation(8, 10, "short_interval.ms")
    long_interval_obs, long_interval_times = make_chunking_observation(8, 20, "long_interval.ms")
    field.full_observations = [short_interval_obs, long_interval_obs]
    field.parset["cluster_specific"]["max_nodes"] = 3
    steps = [
        {
            "do_calibrate": True,
            "calibration_strategy": {"di": ["full_jones"]},
            "fulljones_timestep_sec": 60,
        }
    ]

    chunk_observations(field, steps, data_fraction=1.0)

    assert len(field.observations) == 5
    short_interval_chunks = [
        chunk for chunk in field.observations if chunk.ms_filename == "short_interval.ms"
    ]
    long_interval_chunks = [
        chunk for chunk in field.observations if chunk.ms_filename == "long_interval.ms"
    ]
    assert samples_in_chunks(short_interval_times, short_interval_chunks) == [
        [0, 10, 20, 30, 40, 50],
        [60, 70],
    ]
    assert samples_in_chunks(long_interval_times, long_interval_chunks) == [
        [0, 20, 40],
        [60, 80, 100],
        [120, 140],
    ]


def test_chunking_different_sample_intervals_without_calibration(field, make_chunking_observation):
    """Each observation keeps at least two samples per chunk, regardless of sample spacing."""
    short_interval_obs, short_interval_times = make_chunking_observation(4, 10, "short_interval.ms")
    long_interval_obs, long_interval_times = make_chunking_observation(5, 40, "long_interval.ms")
    field.full_observations = [short_interval_obs, long_interval_obs]
    field.parset["cluster_specific"]["max_nodes"] = 19

    chunk_observations(field, steps=[], data_fraction=1.0)

    assert len(field.observations) == 4
    short_interval_chunks = [
        chunk for chunk in field.observations if chunk.ms_filename == "short_interval.ms"
    ]
    long_interval_chunks = [
        chunk for chunk in field.observations if chunk.ms_filename == "long_interval.ms"
    ]
    assert samples_in_chunks(short_interval_times, short_interval_chunks) == [[0, 10], [20, 30]]
    assert samples_in_chunks(long_interval_times, long_interval_chunks) == [[0, 40, 80], [120, 160]]


@pytest.mark.parametrize("num_samples", [10, 11], ids=["equal_gaps", "leftover_sample_at_end"])
def test_chunking_partial_data_leaves_equal_gaps(make_chunking_observation, num_samples):
    """Keep three pairs with two skipped samples per gap; leave any leftover at the end."""
    obs, sample_times = make_chunking_observation(num_samples)

    chunks = obs.range_times(3, 2)

    assert samples_in_chunk_times(sample_times, chunks) == [[0, 10], [40, 50], [80, 90]]


def test_ranges_can_be_split_into_chunks_of_whole_solution_intervals(make_chunking_observation):
    """Two 6-sample ranges of 2-sample solves, each split into three contiguous chunks."""
    obs, sample_times = make_chunking_observation(20)

    chunks = obs.range_times(2, 6, interval_timesteps=2, chunks_per_range=3)

    assert samples_in_chunk_times(sample_times, chunks) == [
        [0, 10],
        [20, 30],
        [40, 50],
        [140, 150],
        [160, 170],
        [180, 190],
    ]


def test_chunking_high_elevation_ranges_keep_every_sample(make_chunking_observation):
    """Four 6-sample ranges of the high-elevation samples 10 to 49 keep all of their
    samples at the MJD times of the test MS."""
    timepersample = 10.0139008
    obs, sample_times = make_chunking_observation(60, timepersample, starttime=4871282393.00695)
    # As scanned: the observation extends a hundredth of a sample beyond its first and
    # last samples, and the high-elevation period is given by the times of samples
    obs.starttime -= timepersample / 100
    obs.endtime += timepersample / 100
    obs.high_el_starttime = sample_times[10]
    obs.high_el_endtime = sample_times[49]

    chunks = obs.range_times(4, 6)

    selected = [
        sample_times[index] for first in (10, 21, 32, 43) for index in range(first, first + 6)
    ]
    kept = samples_in_chunk_times(sample_times, chunks)
    assert [len(chunk) for chunk in kept] == [6] * 4
    assert sum(kept, []) == selected


def test_chunking_partial_data_does_not_create_an_extra_chunk(make_chunking_observation):
    """Keep six of seven samples as three pairs, leaving the last sample unused."""
    obs, sample_times = make_chunking_observation(7)
    obs.starttime = -0.1
    obs.endtime = 60.1
    obs.high_el_starttime = obs.starttime
    obs.high_el_endtime = obs.endtime

    chunks = obs.range_times(3, 2)

    assert samples_in_chunk_times(sample_times, chunks) == [[0, 10], [20, 30], [40, 50]]


@pytest.mark.parametrize(
    "prefer_high_el_periods, expected_chunks",
    [
        pytest.param(True, [[20, 30], [60, 70]], id="select_within_high_elevation_period"),
        pytest.param(False, [[0, 10], [80, 90]], id="select_across_whole_observation"),
    ],
)
def test_chunking_partial_data_can_prefer_high_elevation(
    make_chunking_observation, prefer_high_el_periods, expected_chunks
):
    """Keep four of ten samples, optionally restricting them to the period from 20 to 70 s."""
    obs, sample_times = make_chunking_observation(10)
    obs.high_el_starttime = 20
    obs.high_el_endtime = 70

    chunks = obs.range_times(2, 2, prefer_high_el_periods=prefer_high_el_periods)

    assert samples_in_chunk_times(sample_times, chunks) == expected_chunks


@pytest.mark.parametrize(
    "num_ranges, expected_chunks, expected_starts, expected_ends",
    [
        pytest.param(None, [[0, 10, 20, 30], [40, 50]], [-0.1, 39.9], [30.1, 50.1], id="full_data"),
        pytest.param(2, [[0, 10], [40, 50]], [-0.1, 39.9], [10.1, 50.1], id="partial_data"),
    ],
)
def test_chunking_preserves_timestamp_margin(
    make_chunking_observation, num_ranges, expected_chunks, expected_starts, expected_ends
):
    """Retain the 0.1-second margins used to avoid excluding samples through rounding."""
    obs, sample_times = make_chunking_observation(6)
    obs.starttime = -0.1
    obs.endtime = 50.1
    obs.high_el_starttime = obs.starttime
    obs.high_el_endtime = obs.endtime

    if num_ranges is None:
        chunks = obs.chunk_times(2, max_chunks=2)
    else:
        chunks = obs.range_times(num_ranges, 2)

    assert samples_in_chunk_times(sample_times, chunks) == expected_chunks
    assert [starttime for _, starttime, _ in chunks] == pytest.approx(expected_starts)
    assert [endtime for _, _, endtime in chunks] == pytest.approx(expected_ends)


@pytest.mark.parametrize("data_fraction", [None, 0.01, 0.4])
def test_chunking_uses_all_of_a_short_observation(observation, field, data_fraction):
    """A 1-minute observation (six real MS samples) is shorter than a selected time range
    of at least 10 minutes, so all of it is used, for selfcal or any data fraction."""
    with pt.table(observation.ms_filename, ack=False) as table:
        sample_times = np.unique(table.getcol("TIME")).tolist()
    assert len(sample_times) == 6
    observation.high_el_starttime = observation.starttime
    observation.high_el_endtime = observation.endtime
    field.full_observations = [observation]
    field.parset["cluster_specific"]["max_nodes"] = 19

    chunk_observations(field, [], data_fraction)

    assert samples_in_chunks(sample_times, field.observations) == [
        sample_times[0:2],
        sample_times[2:4],
        sample_times[4:6],
    ]


@pytest.mark.parametrize(
    "max_nodes",
    [
        pytest.param(1, id="one_node"),
        pytest.param(3, id="three_nodes"),
        pytest.param(20, id="twenty_nodes"),
    ],
)
def test_selfcal_uses_about_96_minutes_whatever_the_number_of_nodes(
    field, make_chunking_observation, max_nodes
):
    """Of an 8-hour observation of one-minute samples, selfcal with 10-minute solves uses
    ten 10-minute ranges, spread evenly over the observation: by default, the nearest
    whole number of ranges to 96 minutes (20%), on any number of nodes, so that more
    nodes do not use (and image) more data."""
    obs, sample_times = make_chunking_observation(480, timepersample=60)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = max_nodes

    chunk_observations(field, [_full_jones_step(600)])

    chunks = samples_in_chunks(sample_times, field.observations)
    assert [len(chunk) for chunk in chunks] == [10] * 10
    assert chunks[0][0] == 0
    assert len(set(np.diff([chunk[0] for chunk in chunks]))) == 1


@pytest.mark.parametrize(
    "num_samples, minutes, max_nodes, expected_ranges",
    [
        pytest.param(120, 30, 1, 3, id="2h_uses_30_minutes_on_one_node"),
        pytest.param(120, 30, 3, 3, id="2h_uses_30_minutes_on_three_nodes"),
        pytest.param(120, 30, 5, 3, id="2h_uses_30_minutes_on_five_nodes"),
        pytest.param(480, 30, 3, 10, id="8h_uses_20_percent"),
        pytest.param(480, 120, 1, 12, id="8h_uses_120_minutes"),
    ],
)
def test_selfcal_uses_the_minutes_or_20_percent_if_more(
    field, make_chunking_observation, num_samples, minutes, max_nodes, expected_ranges
):
    """Selfcal uses min_selfcal_data_minutes of each observation, or 20% if that is more:
    30 minutes of a 2-hour observation, but 96 minutes of an 8-hour one, in 10-minute
    ranges of the 10-minute solves, on any number of nodes."""
    obs, sample_times = make_chunking_observation(num_samples, timepersample=60)
    field.full_observations = [obs]
    field.parset["min_selfcal_data_minutes"] = minutes
    field.parset["cluster_specific"]["max_nodes"] = max_nodes

    chunk_observations(field, [_full_jones_step(600)])

    chunks = samples_in_chunks(sample_times, field.observations)
    assert [len(chunk) for chunk in chunks] == [10] * expected_ranges


@pytest.mark.parametrize(
    "num_samples, solve_time, max_nodes, expected_sizes",
    [
        pytest.param(15, 600, 3, [10, 5], id="15_minutes_with_a_partial_solve_on_a_spare_node"),
        pytest.param(13, 600, 3, [10, 3], id="13_minutes_with_a_short_partial_solve"),
        pytest.param(40, 1200, 3, [20, 20], id="whole_ranges_would_cover_it"),
        pytest.param(15, 120, 7, [2] * 6 + [3], id="2_minute_solves_on_seven_nodes"),
    ],
)
def test_selfcal_uses_all_of_a_shorter_observation(
    field, make_chunking_observation, num_samples, solve_time, max_nodes, expected_sizes
):
    """An observation shorter than 30 minutes, or than the ranges nearest to it (two
    20-minute ranges for 30 minutes of a 40-minute one), is used whole, in chunks of
    whole solution intervals on up to one chunk per node, however short (2 minutes for
    2-minute solves on seven nodes, with a 1-minute partial one at the end), and a
    partial interval at the end on a spare node."""
    obs, sample_times = make_chunking_observation(num_samples, timepersample=60)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = max_nodes

    chunk_observations(field, [_full_jones_step(solve_time)])

    chunks = samples_in_chunks(sample_times, field.observations)
    assert [len(chunk) for chunk in chunks] == expected_sizes


@pytest.mark.parametrize("max_nodes", [1, 2, 5])
def test_data_fraction_is_rounded_to_whole_ranges_whatever_the_number_of_nodes(
    field, make_chunking_observation, max_nodes
):
    """32 minutes of a 2-hour observation, with 30-minute solves, is one 30-minute range
    rather than two, on any number of nodes, as a single solve cannot be split."""
    obs, sample_times = make_chunking_observation(120, timepersample=60)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = max_nodes

    chunk_observations(field, [_full_jones_step(1800)], data_fraction=32 / 120)

    chunks = samples_in_chunks(sample_times, field.observations)
    assert [len(chunk) for chunk in chunks] == [30]


def test_selected_ranges_hold_whole_solves_of_at_least_10_minutes(field, make_chunking_observation):
    """With 4-minute solves, each range holds three solves (12 minutes), and eight of
    them make up 96 minutes."""
    obs, sample_times = make_chunking_observation(480, timepersample=60)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 1

    chunk_observations(field, [_full_jones_step(240)])

    chunks = samples_in_chunks(sample_times, field.observations)
    assert [len(chunk) for chunk in chunks] == [12] * 8


@pytest.mark.parametrize(
    "min_selfcal_data_minutes, max_nodes, first_sizes, second_sizes",
    [
        pytest.param(96, 1, [30] * 3, [30] * 3, id="96_minutes_on_one_node"),
        pytest.param(96, 3, [30] * 3, [30] * 3, id="96_minutes_on_three_nodes"),
        pytest.param(96, 5, [30] * 3, [30] * 3, id="96_minutes_on_five_nodes"),
        pytest.param(30, 1, [30], [30], id="30_minutes_on_one_node"),
        pytest.param(30, 3, [10] * 3, [30], id="30_minutes_on_three_nodes"),
        pytest.param(30, 5, [6] * 5, [30], id="30_minutes_on_five_nodes"),
    ],
)
def test_selfcal_cycles_use_the_same_data_in_chunks_of_their_own_solves(
    field, make_chunking_observation, min_selfcal_data_minutes, max_nodes, first_sizes, second_sizes
):
    """In a 2-hour observation, the data are chosen in 30-minute ranges of the longest
    (30-minute) solves of any cycle, three for 96 minutes and one for 30, so that the
    images of all cycles can be compared. When there are fewer ranges than nodes, a
    cycle with 2-minute solves splits each range into as many chunks of whole solves as
    fit on the nodes at once: one 30-minute range into three 10-minute chunks on three
    nodes, or five 6-minute chunks on five. Otherwise the cycles share the same chunks.
    The slow-gain cycle chunks the same data again when they differ."""
    obs, sample_times = make_chunking_observation(120, timepersample=60)
    field.full_observations = [obs]
    field.parset["min_selfcal_data_minutes"] = min_selfcal_data_minutes
    field.parset["cluster_specific"]["max_nodes"] = max_nodes
    steps = [_full_jones_step(120), _full_jones_step(1800)]

    chunk_observations(field, steps[:1], shared_steps=steps)
    observations = field.observations
    first_chunks = samples_in_chunks(sample_times, observations)
    rechunk_observations(field, steps, 1)
    second_chunks = samples_in_chunks(sample_times, field.observations)

    assert [len(chunk) for chunk in first_chunks] == first_sizes
    assert [len(chunk) for chunk in second_chunks] == second_sizes
    assert sum(first_chunks, []) == sum(second_chunks, [])
    if first_sizes == second_sizes:
        assert field.observations is observations


def test_selfcal_cycles_share_the_chunks_of_the_intervals_inherited_from_earlier_steps(
    field, make_chunking_observation
):
    """The second step solves slow gains at the 30-minute interval it inherits from the
    first step, so the first cycle shares its three 30-minute ranges on one node, rather
    than ten 10-minute ranges for the default 10-minute interval."""
    obs, sample_times = make_chunking_observation(480, timepersample=60)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 1
    field.dd_interval_factor = 1
    steps = [
        {
            "do_calibrate": True,
            "calibration_strategy": {"dd": ["fast_phase"]},
            "fast_timestep_sec": 120,
            "slow_timestep_sec": 1800,
        },
        {"do_calibrate": True, "calibration_strategy": {"dd": ["slow_gains"]}},
    ]

    chunk_observations(field, steps[:1], shared_steps=steps)
    observations = field.observations
    # As field.update sets them from the first step
    field.fast_timestep_sec = 120
    field.slow_timestep_sec = 1800

    assert [len(chunk) for chunk in samples_in_chunks(sample_times, observations)] == [30] * 3
    rechunk_observations(field, steps, 1)
    assert field.observations is observations


def test_rechunking_cuts_each_observation_from_its_own_peeled_data(
    field, make_chunking_observation
):
    """Two observations overlap in time. A cycle with shorter solves splits each one's
    peeled data into three chunks, cut from that observation's peeled data (and not
    the other one's, which covers the same times)."""
    first, _ = make_chunking_observation(12, ms_filename="first.ms")
    second, _ = make_chunking_observation(12, ms_filename="second.ms", starttime=50)
    field.full_observations = [first, second]
    field.parset["cluster_specific"]["max_nodes"] = 3
    steps = [_full_jones_step(120), _full_jones_step(40)]
    chunk_observations(field, steps[:1], data_fraction=1.0)
    # Stand in for the peeling of the first cycle, which points each chunk at its
    # peeled data
    for obs in field.observations:
        obs.ms_filename = f"{obs.name}_field"

    rechunk_observations(field, steps, 1)

    assert [obs.ms_filename for obs in field.observations] == (
        ["first.ms_field"] * 3 + ["second.ms_field"] * 3
    )
    assert [obs.full_ms_filename for obs in field.observations] == (
        ["first.ms"] * 3 + ["second.ms"] * 3
    )


def test_rechunking_joins_peeled_chunks_whose_edge_sample_is_missing(
    field, make_chunking_observation, monkeypatch
):
    """A 2-minute observation is peeled in two 1-minute chunks, and the sample at 60
    seconds, the first of the second chunk, is missing, so its scan starts at 70
    seconds. A cycle with 2-minute solves joins both chunks' peeled data, as they are
    contiguous as planned, into one chunk."""
    obs, _ = make_chunking_observation(12)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 2
    steps = [_full_jones_step(60), _full_jones_step(120)]
    chunk_observations(field, steps[:1], data_fraction=1.0)
    # Stand in for the peeling of the first cycle, which points each chunk at its
    # peeled data, and for the scans of the chunks, the second without its first sample
    for chunk in field.observations:
        chunk.ms_filename = f"{chunk.name}_field"
        chunk.timepersample = obs.timepersample
    field.observations[1].starttime = 70
    joined = []
    monkeypatch.setattr(
        lifecycle, "select_concatenation_command", lambda msfiles, *args, **kwargs: msfiles
    )
    monkeypatch.setattr(
        lifecycle,
        "make_product",
        lambda ms_filename, command, *args, **kwargs: joined.append((ms_filename, command)),
    )

    rechunk_observations(field, steps, 1)

    assert joined == [
        ("test.ms_chunk1_field_range", ["test.ms_chunk1_field", "test.ms_chunk2_field"])
    ]
    assert [
        (chunk.ms_filename, chunk.starttime, chunk.endtime) for chunk in field.observations
    ] == [("test.ms_chunk1_field_range", 0, 110)]


@pytest.mark.parametrize(
    "num_samples, final_settings, skip_final_major_iteration, expected",
    [
        pytest.param(15, {}, False, False, id="same_data"),
        pytest.param(480, {}, False, True, id="more_data"),
        pytest.param(15, {"dde_mode": "hybrid"}, False, True, id="same_data_with_screens"),
        pytest.param(15, {}, True, True, id="same_data_with_skipped_final_major_iteration"),
        pytest.param(15, {"save_image_cube": True}, False, True, id="same_data_with_image_cube"),
        pytest.param(
            15,
            {"save_residual_visibilities": True},
            False,
            True,
            id="same_data_with_residual_visibilities",
        ),
        pytest.param(
            15, {"channels_thinned": True}, False, True, id="all_channels_after_thinned_selfcal"
        ),
    ],
)
def test_final_pass_is_needed_for_different_data(
    field,
    make_chunking_observation,
    num_samples,
    final_settings,
    skip_final_major_iteration,
    expected,
):
    """A final step like the last selfcal step needs a final pass only if it uses other
    data: all 8 hours rather than 96 minutes (20%), but not a 15-minute observation,
    unless the final cycle uses all channels after a selfcal that used only some,
    switches to screens (in hybrid mode), does the final WSClean major iteration that
    selfcal skipped (the default) or writes products that only a final pass writes."""
    obs, _ = make_chunking_observation(num_samples, timepersample=60)
    field.full_observations = [obs]
    field.parset["cluster_specific"]["max_nodes"] = 1
    field.parset["final_data_fraction"] = 1.0
    field.parset["imaging_specific"]["skip_final_major_iteration"] = skip_final_major_iteration
    field.cycle_number = 1
    field.do_check = False
    field.make_quv_images = False
    field.dde_mode = "faceting"
    field.save_image_cube = False
    field.save_residual_visibilities = False
    field.channels_thinned = False
    for name, value in final_settings.items():
        setattr(field, name, value)
    steps = [_full_jones_step(600)]
    chunk_observations(field, steps)

    assert do_final_pass(field, steps, dict(steps[0])) is expected
