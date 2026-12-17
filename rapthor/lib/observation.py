"""
Definition of the Observation class that holds parameters for each measurement set
"""

import copy
import functools
import logging
import math
import os

import casacore.tables as pt
import numpy as np
from lsmtool.operations_lib import normalize_ra_dec
from scipy.constants import speed_of_light
from scipy.special import erf

from rapthor.lib import miscellaneous as misc


def get_largest_divisor(number, limit):
    """
    Returns the largest divisor of a number that does not exceed a limit

    Parameters
    ----------
    number : int
        Number to divide
    limit : float
        Maximum allowed divisor

    Returns
    -------
    divisor : int
        Largest divisor of number not exceeding limit, or 1 if there is none
    """
    divisors = [step for step in range(1, int(number) + 1) if number % step == 0]
    return max([step for step in divisors if step <= limit], default=1)


def common_channel_step(requested_step, multiples, limit=None, minimum=1):
    """
    Returns the channel step that all observations of a field use

    All observations keep the same channel numbers, so that observations with the
    same channel frequencies keep the same frequencies after thinning: the solutions
    of their time chunks are collected into one solution table and their imaging
    data are concatenated in time. Observations whose channel frequencies differ
    keep that difference, as without thinning. The step is the largest one up to the
    requested step (and the limit) that divides every multiple. If that is below the
    minimum, it is instead the smallest one from the minimum up to the limit that
    does, where there is one

    Parameters
    ----------
    requested_step : int
        Requested channel step
    multiples : list of int
        For each observation, a number of channels that the step must divide,
        or 1 if its channels must not be thinned
    limit : float, optional
        Maximum allowed step
    minimum : int, optional
        Smallest step that is enough, such as the number of channel sets that lets
        the solves fit in memory

    Returns
    -------
    channel_step : int
        The channel step to use
    """
    if limit is not None:
        requested_step = min(requested_step, limit)
    common = math.gcd(*multiples)
    channel_step = get_largest_divisor(common, requested_step)
    if channel_step < minimum:
        larger = [
            step
            for step in range(int(minimum), common + 1)
            if common % step == 0 and (limit is None or step <= limit)
        ]
        channel_step = min(larger, default=channel_step)
    return channel_step


def is_regular_channel_grid(frequencies, widths, tolerance=1.0):
    """
    Returns whether channels lie on a regular grid: center i at f0 + i * spacing, all
    with the same width, to within a tolerance

    Parameters
    ----------
    frequencies : array of float
        Channel center frequencies in Hz, in the order of the channels
    widths : array of float
        Channel widths in Hz
    tolerance : float, optional
        Largest allowed deviation in Hz

    Returns
    -------
    regular : bool
        True if the channels form a regular grid (always for a single channel)
    """
    frequencies = np.asarray(frequencies, dtype=float)
    widths = np.asarray(widths, dtype=float)
    if len(frequencies) < 2:
        return True
    spacing = (frequencies[-1] - frequencies[0]) / (len(frequencies) - 1)
    grid = frequencies[0] + spacing * np.arange(len(frequencies))
    return bool(
        spacing != 0
        and np.all(np.abs(frequencies - grid) <= tolerance)
        and np.all(np.abs(widths - widths[0]) <= tolerance)
    )


class Observation(object):
    """
    The Observation object contains various MS-related parameters

    Parameters
    ----------
    ms_filename : str
        Filename of the MS file
    starttime : float, optional
        The start time of the observation (in MJD seconds). If None, the start time
        is the start of the MS file. Note: the time is that of the time slot centers
    endtime : float, optional
        The end time of the observation (in MJD seconds). If None, the end time
        is the end of the MS file. Note: the time is that of the time slot centers
    name : str, optional
        The observation's name. If None, the basename of ms_filename is used
    """

    def __init__(self, ms_filename, starttime=None, endtime=None, name=None):
        self.ms_filename = str(ms_filename)
        self.ms_predict_di_filename = None
        self.ms_predict_nc_filename = None
        self.name = name or os.path.basename(self.ms_filename)
        self.log = logging.getLogger(f"rapthor:{self.name}")
        self.starttime = starttime
        self.endtime = endtime
        # The number of time slots in the longest solution interval of the steps that
        # share their chunks (set when the observation is chunked, see
        # chunk_observations)
        self.shared_interval_timesteps = None
        # The name and times with which the observation was planned as a chunk (see
        # chunk), as scan_ms moves the times to those of the first and last samples
        self.planned_times = None
        # The Measurement Set of the full observation that the observation is part of,
        # which stays the same when a chunk is pointed at data written from it, such as
        # its peeled data
        self.full_ms_filename = self.ms_filename
        self.parameters = {}
        self.scan_ms()

        # Define the infix for filenames
        if self.startsat_startofms and self.goesto_endofms:
            # Don't include starttime if observation covers full MS
            self.infix = ""
        else:
            # Include starttime to avoid naming conflicts
            self.infix = f".mjd{int(self.starttime)}"

    def copy(self):
        """
        Returns a copy of the observation
        """
        # The logger's stream handlers are not copyable with deepcopy, so copy
        # them by hand:
        self.log, obs_log = None, self.log
        obs_copy = copy.deepcopy(self)
        obs_copy.log = logging.getLogger(f"rapthor:{self.name}")
        self.log = obs_log

        return obs_copy

    def scan_ms(self):
        """
        Scans input MS and stores info
        """
        # Get time info
        with pt.table(self.ms_filename, ack=False) as tab:
            self.column_names = tab.colnames()
            if self.starttime is None:
                self.starttime = np.min(tab.getcol("TIME"))
            else:
                valid_times = np.where(tab.getcol("TIME") >= self.starttime)[0]
                if len(valid_times) == 0:
                    raise ValueError(
                        f"Start time of {self.starttime} is greater than the last time in the MS"
                    )
                self.starttime = tab.getcol("TIME")[valid_times[0]]
            if self.endtime is None:
                self.endtime = np.max(tab.getcol("TIME"))
            else:
                valid_times = np.where(tab.getcol("TIME") <= self.endtime)[0]
                if len(valid_times) == 0:
                    raise ValueError(
                        f"End time of {self.endtime} is less than the first time in the MS"
                    )
                self.endtime = tab.getcol("TIME")[valid_times[-1]]

            # Expand the time range covered by the observation slightly to avoid
            # rounding issues. For example, DPPP takes ceil(startTimeParset -
            # startTimeMS) when determining which timeslot to start with, so we need to
            # ensure that our start time is slightly less than the true one
            self.timepersample = tab.getcell("EXPOSURE", 0)
            self.starttime -= self.timepersample / 100
            self.endtime += self.timepersample / 100
            self.startsat_startofms = self.starttime <= np.min(tab.getcol("TIME"))
            self.goesto_endofms = self.endtime >= np.max(tab.getcol("TIME"))
            self.numsamples = int(np.ceil((self.endtime - self.starttime) / self.timepersample))

        # Get frequency info
        with pt.table(f"{self.ms_filename}::SPECTRAL_WINDOW", ack=False) as sw:
            self.referencefreq = sw.col("REF_FREQUENCY")[0]
            self.channelfreqs = sw.col("CHAN_FREQ")[0]
            self.startfreq = np.min(sw.col("CHAN_FREQ")[0])
            self.endfreq = np.max(sw.col("CHAN_FREQ")[0])
            self.numchannels = sw.col("NUM_CHAN")[0]
            self.channelwidths = sw.col("CHAN_WIDTH")[0]
            self.channelwidth = sw.col("CHAN_WIDTH")[0][0]

        # Check that the channels are evenly spaced, as the use of baseline-dependent
        # averaging (BDA) during calibration requires it. If the channels are not
        # evenly spaced, BDA will not be used in calibration steps even if activated in the
        # parset
        #
        # Note: the code is based on that used in DP3
        # (see https://git.astron.nl/RD/DP3/-/blob/master/base/DPInfo.cc)
        self.channels_are_regular = True
        if self.numchannels > 1:
            freqstep0 = self.channelfreqs[1] - self.channelfreqs[0]
            atol = 1e3  # use an absolute tolerance of 1 kHz
            for i in range(1, self.numchannels):
                if (self.channelfreqs[i] - self.channelfreqs[i - 1] - freqstep0 >= atol) or (
                    self.channelwidths[i] - self.channelwidths[0] >= atol
                ):
                    self.channels_are_regular = False
        if not self.channels_are_regular:
            self.log.warning(
                "Irregular spacing of channel frequencies found. Baseline-"
                "dependent averaging (if any) will be disabled."
            )
        # Thinning and channel sets keep every Nth channel, which samples the band
        # evenly only when the channels lie on an exact grid
        self.channels_are_evenly_spaced = is_regular_channel_grid(
            self.channelfreqs, self.channelwidths
        )

        # Get pointing info
        with pt.table(self.ms_filename + "::FIELD", ack=False) as obs:
            self.ra, self.dec = normalize_ra_dec(
                np.degrees(float(obs.col("REFERENCE_DIR")[0][0][0])),
                np.degrees(float(obs.col("REFERENCE_DIR")[0][0][1])),
            )

        # Get station names and diameter
        with pt.table(f"{self.ms_filename}::ANTENNA", ack=False) as ant:
            self.stations = ant.col("NAME")[:]
            self.diam = float(ant.col("DISH_DIAMETER")[0])
            if "HBA" in self.stations[0]:
                self.antenna = "HBA"
            elif "LBA" in self.stations[0]:
                self.antenna = "LBA"
            else:
                # Set antenna to HBA to at least let Rapthor proceed.
                self.antenna = "HBA"
                self.log.warning(
                    "Antenna type not recognized (only LBA and HBA data are supported at this time)"
                )

        # Find mean elevation and time range for periods where the elevation
        # falls below the lowest 20% of all values. We sample every 10000 entries to
        # avoid very large arrays (note that for each time slot, there is an entry for
        # each baseline, so a typical HBA LOFAR observation would have around 1500 entries
        # per time slot)
        el_values = pt.taql(
            f"SELECT mscal.azel1()[1] AS el from {self.ms_filename} limit ::10000"
        ).getcol("el")
        self.mean_el_rad = np.mean(el_values)
        times = pt.taql(f"select TIME from {self.ms_filename} limit ::10000").getcol("TIME")
        low_indices = np.sort(el_values.argpartition(len(el_values) // 5)[: len(el_values) // 5])
        if len(low_indices):
            # At least one element is needed for the start and end time check. The check
            # assumes that the elevation either increases smoothly to a maximum and then
            # decreases with time or that it simply increases (or decreases)
            # monotonically. These cases should cover almost all observations. For any
            # other behavior, just fall back to the untrimmed time
            diff = np.diff(low_indices)
            low_at_start = low_indices[0] == 0  # first elevation is low
            low_at_end = low_indices[-1] == len(el_values) - 1  # last elevation is low
            starttime_index = 0  # default to no trim at start
            endtime_index = -1  # default to no trim at end
            if np.all(diff == 1):
                # No gap found (so a single continuous period of low elevations)
                if low_at_start:
                    # Trim the start
                    starttime_index = low_indices[-1]
                elif low_at_end:
                    # Trim the end
                    endtime_index = low_indices[0]
            elif len(np.where(diff != 1)[0]) == 1 and low_at_start and low_at_end:
                # Single gap found (with low elevations at start and end, due to a period
                # of higher elevations in between), so trim both start and end
                #
                # Note: low_indices will look something like:
                #   array([  0,   1,   2,   3,   4,   5,   6,   7,   8,   9, 637, 638,
                #          639, 640, 641, 642, 643, 644, 645, 646, 647])
                # and diff like:
                #   array([  1,   1,   1,   1,   1,   1,   1,   1,   1, 545,   1,   1,
                #            1,   1,   1,   1,   1,   1,   1,   1])
                starttime_index = low_indices[np.argmax(diff)]
                endtime_index = low_indices[np.argmax(diff) + 1]
            self.high_el_starttime = times[starttime_index]
            self.high_el_endtime = times[endtime_index]
        else:
            # Too few times (or none) at lower elevations, so just ignore them
            self.high_el_starttime = self.starttime
            self.high_el_endtime = self.endtime

    def set_calibration_parameters(
        self,
        parset,
        calibrator_fluxes,
        target_fast_timestep,
        target_medium_timestep,
        target_slow_timestep,
        target_fulljones_timestep,
        target_flux=None,
        generate_screens=False,
        dd_solution_intervals=(),
    ):
        """
        Sets the calibration parameters

        Parameters
        ----------
        parset : dict
            Parset with processing parameters
        calibrator_fluxes : list
            List of calibrator apparent flux densities in Jy
        target_fast_timestep : float
            Target solution interval for fast solves in sec
        target_medium_timestep : float
            Target solution interval for medium solves in sec
        target_slow_timestep : float
            Target solution interval for slow solves in sec
        target_fulljones_timestep : float
            Target solution interval for full-Jones solves in sec
        target_flux: float, optional
            Target calibrator flux in Jy. If None, the lowest calibrator flux density
            is used.
        generate_screens : bool, optional
            If True, adjust parameters to account for differences in the way
            solving is done for screens (IDGCal)
        dd_solution_intervals : iterable of str, optional
            Solution interval families ("fast", "medium", "slow" or "fulljones") of
            the DD solves. Besides the fast and slow intervals, the BDA limits fit
            these intervals
        """
        # Get the target solution intervals and maximum factor by which they can
        # be increased when using direction-dependent solution intervals
        target_fast_freqstep = parset["calibration_specific"]["fast_freqstep_hz"]
        target_medium_freqstep = parset["calibration_specific"]["medium_freqstep_hz"]
        target_slow_freqstep = parset["calibration_specific"]["slow_freqstep_hz"]
        target_fulljones_freqstep = parset["calibration_specific"]["fulljones_freqstep_hz"]

        if generate_screens:
            # Screens do not support the direction-dependent smoothness contraint or
            # solve intervals, so disable them
            solve_max_factor = 1
            smoothness_max_factor = 1
        else:
            solve_max_factor = parset["calibration_specific"]["dd_interval_factor"]
            smoothness_max_factor = parset["calibration_specific"]["dd_smoothness_factor"]

        # Each observation is calibrated as one time chunk: observations are chunked
        # beforehand for multi-node runs and data fractions
        if self.antenna == "LBA":
            # For LBA, use the MS files with non-calibrator sources subtracted
            self.parameters["timechunk_filename"] = self.ms_predict_nc_filename
        else:
            # For other data, use the primary MS files
            self.parameters["timechunk_filename"] = self.ms_filename
        self.parameters["predict_di_output_filename"] = self.ms_predict_di_filename
        self.parameters["starttime"] = misc.convert_mjd2mvt(self.starttime)
        # Extend to the end of the observation (0 means to the end of the MS)
        self.parameters["ntimes"] = 0 if self.goesto_endofms else self.numsamples

        # Find solution intervals for fast-phase and gain solves.
        # The solve is split into time chunks instead of frequency chunks, since
        # coverage of the whole band is needed to recover the expected smooth,
        # TEC-like behavior (phase ~ nu^-1). For the same reason, thinned selfcal
        # cycles keep every Nth channel over the whole band rather than a part of
        # it (see set_calibration_averaging_parameters)
        #
        # Note: we don't explicitly check that the resulting solution intervals fit
        # within the observation's size, as this is handled by DP3
        self.set_solution_interval(
            "fast", target_fast_timestep, target_fast_freqstep, solve_max_factor
        )
        self.set_solution_interval(
            "medium", target_medium_timestep, target_medium_freqstep, solve_max_factor
        )
        self.set_solution_interval(
            "slow", target_slow_timestep, target_slow_freqstep, solve_max_factor
        )
        self.set_solution_interval(
            "fulljones", target_fulljones_timestep, target_fulljones_freqstep, 1
        )

        # Define the BDA (baseline-dependent averaging) max interval constraints. They
        # are set to the solution intervals *before* adjusting for the DD intervals
        # to ensure that they match the smallest interval used in the solves (since
        # maxinterval cannot exceed solint in DP3 calibration). A DD medium-phase or
        # full-Jones solve can have the shortest interval, so it limits them too
        bda_solution_intervals = {"fast", "slow", *dd_solution_intervals}
        min_timestep = min(
            # The full-Jones intervals are not adjusted for the DD intervals
            self.parameters[f"solint_{solve_type}_timestep"]
            / (1 if solve_type == "fulljones" else solve_max_factor)
            for solve_type in bda_solution_intervals
        )
        bda_maxinterval = max(1.0, int(min_timestep) * self.timepersample)  # sec
        self.parameters["bda_maxinterval"] = bda_maxinterval

        min_freqstep = min(
            self.parameters[f"solint_{solve_type}_freqstep"]
            for solve_type in bda_solution_intervals
        )
        bda_minchannels = max(1, int(self.numchannels / min_freqstep))  # channels
        self.parameters["bda_minchannels"] = bda_minchannels

        # Define the direction-dependent solution interval list for the fast and
        # slow solves (the full-Jones solve is direction-independent so is not included).
        # The list values are defined as the number of solutions that will be obtained for
        # each base solution interval, with one entry per direction
        input_solint_keys = {
            "slow": "solint_slow_timestep",
            "medium": "solint_medium_timestep",
            "fast": "solint_fast_timestep",
        }
        if target_flux is None:
            target_flux = min(calibrator_fluxes)
        if smoothness_max_factor > 1:
            smoothness_dd_factors = target_flux / np.array(calibrator_fluxes)
            smoothness_dd_factors /= max(smoothness_dd_factors)
            smoothness_dd_factors[smoothness_dd_factors < 1 / smoothness_max_factor] = (
                1 / smoothness_max_factor
            )
        else:
            smoothness_dd_factors = [1] * len(calibrator_fluxes)
        for solve_type in ["fast", "medium", "slow"]:
            solint = self.parameters[input_solint_keys[solve_type]]  # number of time slots

            if solve_max_factor > 1:
                # Find the initial estimate for the number of solutions, relative to that
                # for a source with a flux equal to the target flux and at most
                # solve_max_factor, with the brighter calibrators getting a larger number
                # and the fainter ones a smaller number (smaller numbers give longer
                # solution intervals)
                interval_factors = np.round(np.array(calibrator_fluxes) / target_flux)
                n_solutions = [
                    min(solve_max_factor, max(1, int(factor))) for factor in interval_factors
                ]

                # Calculate the final number per direction, making sure each is a divisor
                # of the solution interval. We choose the lower number that satisfies this
                # requirement, as it will result in a longer solution interval (and
                # therefore a higher SNR) and so is generally safer than going the other
                # way (towards low SNRs)
                solutions_per_direction = []
                for n_sols in n_solutions:
                    while solint % n_sols:
                        n_sols -= 1
                    solutions_per_direction.append(n_sols)
                self.parameters[f"{solve_type}_solutions_per_direction"] = solutions_per_direction

            else:
                self.parameters[f"{solve_type}_solutions_per_direction"] = [1] * len(
                    calibrator_fluxes
                )

            # Set the smoothness_dd_factors so that brighter sources have smaller
            # smoothing factors
            self.parameters[f"{solve_type}_smoothness_dd_factors"] = smoothness_dd_factors

        # Set the smoothnessreffrequency for the fast solves, if not set by the user
        fast_smoothnessreffrequency = parset["calibration_specific"]["fast_smoothnessreffrequency"]
        if fast_smoothnessreffrequency is None:
            if self.antenna == "HBA":
                fast_smoothnessreffrequency = 144e6
            elif self.antenna == "LBA":
                # Select a frequency at the midpoint of the frequency coverage of this observation
                fast_smoothnessreffrequency = (self.startfreq + self.endfreq) / 2.0
        self.parameters["fast_smoothnessreffrequency"] = fast_smoothnessreffrequency
        medium_smoothnessreffrequency = parset["calibration_specific"][
            "medium_smoothnessreffrequency"
        ]
        if medium_smoothnessreffrequency is None:
            medium_smoothnessreffrequency = fast_smoothnessreffrequency
        self.parameters["medium_smoothnessreffrequency"] = medium_smoothnessreffrequency

    def set_calibration_averaging_parameters(
        self, parset, calibration_radius, solution_intervals, applied_solution_spacings=None
    ):
        """
        Sets the time and frequency averaging steps used before the calibration solves

        The steps are the largest ones for which the smearing at the calibrator
        farthest from the phase center stays within the max_peak_smearing limit,
        which do not exceed the observation and which divide every solution interval
        exactly. DP3 counts the solution intervals of solves done on averaged data in
        averaged time slots and channels, and solutions applied to averaged data must
        still vary within their own intervals. Note: set_calibration_parameters()
        must be called first

        Parameters
        ----------
        parset : dict
            Parset with processing parameters
        calibration_radius : float
            Distance in degrees of the farthest calibrator from the phase center
        solution_intervals : list of str
            Solution intervals ('fast', 'medium', 'slow', 'fulljones') of the
            solutions that are solved for or applied on the averaged data
        applied_solution_spacings : list of tuple, optional
            Actual (time spacing in s, frequency spacing in Hz) of the solutions
            in supplied files that are applied on the averaged data, for solutions
            that were not solved with the planned solution intervals. A spacing
            of None in either dimension (a missing axis or a single solution)
            does not limit the averaging
        """
        timestep = 1
        freqstep = 1
        if parset["calibration_specific"]["average_visibilities"]:
            target_timewidth_sec, target_bandwidth_hz = self.get_target_averaging_widths(
                calibration_radius,
                parset["imaging_specific"]["cellsize_arcsec"],
                parset["calibration_specific"]["max_peak_smearing"],
            )

            # Direction-dependent solution intervals split the solution interval of
            # the brighter calibrators into several shorter ones, which the averaged
            # time slots must also fit. The full-Jones solutions are direction
            # independent
            solint_timesteps = [
                self.parameters[f"solint_{interval}_timestep"] // n_solutions
                for interval in solution_intervals
                for n_solutions in self.parameters.get(f"{interval}_solutions_per_direction", [1])
            ]
            solint_freqsteps = [
                self.parameters[f"solint_{interval}_freqstep"] for interval in solution_intervals
            ]

            # The solutions of supplied files have their own grid, which the
            # planned solution intervals need not match. A spacing of a whole
            # number of time slots or channels is one more interval that the
            # averaging must divide; any other spacing disables the averaging in
            # that dimension, since no averaged step fits it (a step of 1). The
            # planned interval of the same solutions is in the lists as well, so
            # the common divisor below still divides the number of channels
            def get_spacing_samples(spacing, sample_width):
                samples = spacing / sample_width
                rounded = round(samples)
                if rounded >= 1 and math.isclose(samples, rounded, rel_tol=1e-3):
                    return rounded
                return 1

            for time_spacing, freq_spacing in applied_solution_spacings or []:
                if time_spacing is not None:
                    solint_timesteps.append(get_spacing_samples(time_spacing, self.timepersample))
                if freq_spacing is not None:
                    solint_freqsteps.append(get_spacing_samples(freq_spacing, self.channelwidth))

            # The frequency solution intervals divide the number of channels, so
            # their divisors do too, as DP3 requires for averaging. The time step
            # must not exceed the length of the (single) time chunk, i.e. the
            # observation, as DP3 would average fewer time slots than Rapthor
            # expects otherwise
            timestep = get_largest_divisor(
                math.gcd(*solint_timesteps),
                min(target_timewidth_sec / self.timepersample, self.numsamples),
            )
            freqstep = get_largest_divisor(
                math.gcd(*solint_freqsteps), target_bandwidth_hz / self.channelwidth
            )
            if not self.channels_are_regular:
                # The steps are based on the width of the first channel, so later
                # wider or more widely spaced channels would average to a larger
                # bandwidth than the smearing limit allows
                self.log.warning(
                    "Irregular spacing of channel frequencies found. The data "
                    "will not be averaged in frequency before calibration."
                )
                freqstep = 1

            # DP3's BDA does not limit the minimum number of channels to the number
            # of averaged channels, so it would add channels otherwise
            averaged_numchannels = self.numchannels // freqstep
            self.parameters["bda_minchannels"] = min(
                self.parameters["bda_minchannels"], averaged_numchannels
            )
            self.log.debug(
                "Using averaging steps of %s channel%s and %s time slot%s for calibration",
                freqstep,
                "s" if freqstep > 1 else "",
                timestep,
                "s" if timestep > 1 else "",
            )

        self.parameters["calibration_timestep"] = timestep
        self.parameters["calibration_freqstep"] = freqstep

    def get_calibration_channel_step_multiple(self, solved_solution_intervals):
        """
        Returns the number of averaged channels that the channel step of the solves
        must divide

        A thinned solve uses one of every N averaged channels, and DP3 counts its
        solution interval in the channels it uses, so N must divide the averaged
        solution intervals of the solves (which the averaging step divides).
        Solutions that are only applied are interpolated to the channels used, so
        they do not limit N. Irregular channels are not thinned, as every Nth one
        would not sample the band evenly. Note: set_calibration_averaging_parameters()
        must be called first

        Parameters
        ----------
        solved_solution_intervals : list of str
            Solution intervals ('fast', 'medium', 'slow') of the solves done on the
            averaged data

        Returns
        -------
        multiple : int
            Number of channels that the channel step must divide, or 1 if the
            channels must not be thinned
        """
        if not self.channels_are_evenly_spaced:
            return 1
        freqstep = self.parameters["calibration_freqstep"]
        return math.gcd(
            *(
                self.parameters[f"solint_{interval}_freqstep"] // freqstep
                for interval in solved_solution_intervals
            )
        )

    def get_calibration_channel_block_cell(self, solved_solution_intervals):
        """
        Returns the number of averaged channels in a cell: the smallest run of
        channels that is a whole solution interval of every solve

        The consecutive channel blocks of the solves are whole cells, so that no
        block cuts a solution interval (DP3 would move the interval boundaries
        otherwise). Each averaged interval divides the averaged channels, so their
        least common multiple does too. Irregular channels are not split, as the
        margins of the blocks are counted in channels of one spacing. Note:
        set_calibration_averaging_parameters() must be called first

        Parameters
        ----------
        solved_solution_intervals : list of str
            Solution intervals ('fast', 'medium', 'slow') of the solves done on the
            averaged data

        Returns
        -------
        cell : int
            Number of averaged channels in a cell, or 0 if the channels must not be
            split
        """
        if not self.channels_are_evenly_spaced:
            return 0
        freqstep = self.parameters["calibration_freqstep"]
        return math.lcm(
            *(
                self.parameters[f"solint_{interval}_freqstep"] // freqstep
                for interval in solved_solution_intervals
            )
        )

    def get_calibration_channel_block_margin(self, parset, solved_solution_intervals):
        """
        Returns the margin that a consecutive channel block of the solves reads on
        each inner side, in cells (see get_calibration_channel_block_cell)

        The smoothness constraint smooths each solution over the solutions within
        its reach: half the smoothnessconstraint as sent to DP3 (which is raised by
        the dd_smoothness_factor for the faintest calibrator), which DP3 scales by
        frequency / smoothnessreffrequency, so it is longest at the top of the band
        (but never shorter than unscaled), plus one solution interval (DP3's
        truncated kernel). A solve without a constraint has no reach. The margin is
        the calibration_channel_block_margin fraction of the longest reach of the solves,
        rounded up to whole cells, so that the edge solutions of a block are smoothed
        over (most of) the solutions that smooth them in an unsplit solve. Note:
        set_calibration_parameters() and set_calibration_averaging_parameters() must
        be called first

        Parameters
        ----------
        parset : dict
            Parset with processing parameters
        solved_solution_intervals : list of str
            Solution intervals ('fast', 'medium', 'slow') of the solves done on the
            averaged data

        Returns
        -------
        margin : int
            Number of cells in the margin, 0 if the channels must not be split
        """
        cell = self.get_calibration_channel_block_cell(solved_solution_intervals)
        if cell == 0:
            return 0
        settings = parset["calibration_specific"]
        reach_hz = 0.0
        for interval in solved_solution_intervals:
            # A solve without a constraint is not smoothed
            if not settings[f"{interval}_smoothnessconstraint"]:
                continue
            # DP3 sums the solutions within half the constraint of each solution, and
            # one more on each side. The constraint is sent divided by the smallest
            # direction factor (see the Calibrate operation); the factors only shape
            # the kernel within that window
            reach = (
                0.5
                * settings[f"{interval}_smoothnessconstraint"]
                / np.min(self.parameters[f"{interval}_smoothness_dd_factors"])
            )
            # DP3 scales the window by frequency / smoothnessreffrequency, which is
            # set only for the solves that use it. Its window starts unscaled at the
            # first solution of a solve and is only ever widened, so it is never
            # narrower than the unscaled window near the edge of a block
            reffrequency = self.parameters.get(f"{interval}_smoothnessreffrequency")
            if reffrequency:
                reach *= max(1.0, self.endfreq / reffrequency)
            reach += self.parameters[f"solint_{interval}_freqstep"] * self.channelwidth
            reach_hz = max(reach_hz, reach)
        cell_hz = cell * self.channelwidth * self.parameters["calibration_freqstep"]
        return math.ceil(settings["calibration_channel_block_margin"] * reach_hz / cell_hz)

    def set_calibration_channel_step(self, channel_step, channel_sets=1, channel_blocks=None):
        """
        Sets the channel step of the solves, which use one of every channel_step
        averaged channels, or the number of channel sets they are split into

        The spacing of the averaged channels is set as well, by which the solution
        frequencies of a thinned solve (or of a channel set) are moved to the centers
        of the solution intervals of all channels, and the minimum number of BDA
        channels is capped at the channels a solve reads. Note:
        set_calibration_parameters() and set_calibration_averaging_parameters()
        must be called first

        Parameters
        ----------
        channel_step : int
            The channel step (see get_calibration_channel_step_multiple)
        channel_sets : int, optional
            The number of channel sets, which must divide the same number of channels
            as the channel step unless they are consecutive blocks. Only one of
            channel_step and channel_sets may be above 1
        channel_blocks : list of tuple, optional
            The channel selections of the channel_sets consecutive blocks that the
            solves are split into (see rapthor.lib.calibration.channel_block_selections),
            or None for interleaved sets
        """
        self.parameters["calibration_channel_step"] = channel_step
        self.parameters["calibration_channel_sets"] = channel_sets
        self.parameters["calibration_channel_blocks"] = channel_blocks
        # The step divides only the intervals of the DD solves, while the minimum
        # number of BDA channels also counts those of unused solves, so it may exceed
        # the channels that a thinned or interleaved solve reads, which DP3 refuses.
        # Each block gets its share of the minimum instead (see the payload builder)
        if not channel_blocks:
            averaged_numchannels = self.numchannels // self.parameters["calibration_freqstep"]
            self.parameters["bda_minchannels"] = min(
                self.parameters["bda_minchannels"],
                averaged_numchannels // max(channel_step, channel_sets),
            )
        # Channels are thinned or split only when they are evenly spaced
        spacing = (
            self.channelfreqs[1] - self.channelfreqs[0]
            if self.numchannels > 1
            else self.channelwidth
        )
        self.parameters["calibration_channel_spacing"] = float(
            spacing * self.parameters["calibration_freqstep"]
        )

    def set_prediction_parameters(self, sector_name, patch_names):
        """
        Sets the prediction parameters

        Parameters
        ----------
        sector_name : str
            Name of sector for which predict is to be done
        patch_names : list
            List of patch names to predict
        """
        self.parameters["ms_filename"] = self.ms_filename

        # The filename of the sector's model data (from predict)
        root_filename = os.path.basename(self.ms_filename)
        ms_model_filename = f"{root_filename}{self.infix}.{sector_name}_modeldata"
        self.parameters["ms_model_filename"] = ms_model_filename

        # The filename of the sector's data with all non-sector sources peeled off
        # and/or with the weights adjusted (i.e., the data used as input for the
        # imaging operation)
        self.ms_subtracted_filename = f"{root_filename}{self.infix}.{sector_name}"
        self.parameters["ms_subtracted_filename"] = self.ms_subtracted_filename

        # The filename of the field data (after subtraction of outlier sources)
        self.ms_field = f"{root_filename}{self.infix}_field"

        # The filename of the model data for direction-independent calibration
        self.ms_predict_di = self.ms_subtracted_filename + "_di.ms"

        # The sky model patch names
        self.parameters["patch_names"] = patch_names

        # The start time and number of times (since an observation can be a part of its
        # associated MS file)
        self.parameters["predict_starttime"] = misc.convert_mjd2mvt(self.starttime)
        if self.goesto_endofms:
            self.parameters["predict_ntimes"] = 0
        else:
            self.parameters["predict_ntimes"] = self.numsamples

    def set_imaging_parameters(
        self,
        sector_name,
        cellsize_arcsec,
        max_peak_smearing,
        width_ra,
        width_dec,
        min_solve_timestep,
        min_solve_timestep_short_baselines,
        min_solve_freqstep,
        min_solve_freqstep_short_baselines,
        preapply_dd_solutions,
        average_visibilities=True,
        channel_step=1,
    ):
        """
        Sets the imaging parameters

        Parameters
        ----------
        sector_name : str
            Name of sector for which predict is to be done
        cellsize_arcsec : float
            Pixel size in arcsec for imaging
        width_ra : float
            Width in RA of image in degrees
        width_dec : float
            Width in Dec of image in degrees
        min_solve_timestep : float
            Minimum solution interval in sec over all solves
        min_solve_timestep_short_baselines : float
            Minimum solution interval in sec over solves relevant for short baselines
        min_solve_freqstep : float
            Minimum solution interval in Hz over all solves
        min_solve_freqstep_short_baselines : float
            Minimum solution interval in Hz over solves relevant for short baselines
        preapply_dd_solutions : bool
            If True, use setup appropriate for case in which all DD
            solutions are preapplied before imaging is done
        average_visibilities : bool, optional
            If True, the data are averaged with the image_freqstep and
            image_timestep steps before imaging
        channel_step : int, optional
            Channel step: the imaging uses one of every channel_step averaged
            channels, starting with the middle one (the lower of the middle two for
            an even step). It must divide the number of averaged channels, which
            the imaging parameters for a step of 1 give
        """
        chan_width_hz = self.channelwidth
        nchan = self.numchannels
        timestep_sec = self.timepersample

        # Set MS filenames for step that prepares the data for imaging
        if "ms_filename" not in self.parameters:
            self.parameters["ms_filename"] = self.ms_filename
        root_filename = os.path.basename(self.ms_filename)
        root_filename = root_filename.removesuffix(".ms").removesuffix(".MS")
        ms_prep_filename = f"{root_filename}{self.infix}.{sector_name}_prep.ms"
        self.parameters["ms_prep_filename"] = ms_prep_filename

        # Get target time and frequency averaging steps.
        #
        # Note: due to a limitation in Dysco, we make sure to have at least 2 time
        # slots after averaging, otherwise the output MS cannot be written with
        # compression
        if self.numsamples == 1:
            raise RuntimeError(
                "Only one time slot is availble for imaging, but at least "
                "two are required. Please supply a measurement set with more "
                "time slots."
            )
        delta_theta_deg = max(width_ra, width_dec) / 2.0
        target_timewidth_sec, target_bandwidth_hz = self.get_target_averaging_widths(
            delta_theta_deg, cellsize_arcsec, max_peak_smearing
        )
        self.log.debug("Target averaging timewidth for imaging is %.1f s", target_timewidth_sec)
        self.log.debug(
            "Target averaging bandwidth for imaging is %.1f MHz",
            target_bandwidth_hz / 1e6,
        )

        # Find the averaging steps for the above target values. The steps are
        # rounded down so that the smearing stays within the limit
        timestep = min(int(target_timewidth_sec / timestep_sec), int(self.numsamples / 2))
        freqstep = target_bandwidth_hz / chan_width_hz

        if not preapply_dd_solutions:
            # Preserve enough resolution to apply every relevant solution during
            # imaging. Normal averaging affects all baselines, so use the smallest
            # interval over all solve types. The intervals are converted to time
            # slots and channels as for the solves, which round them
            timestep = min(timestep, int(round(min_solve_timestep / timestep_sec)))
            freqstep = min(freqstep, self.get_nearest_freqstep(min_solve_freqstep / chan_width_hz))

        # The frequency step must divide the number of channels for DP3
        self.parameters["image_freqstep"] = get_largest_divisor(nchan, freqstep)
        self.parameters["image_timestep"] = max(1, timestep)
        self.log.debug(
            "Using averaging steps of %s channel%s and %s time slot%s "
            "for imaging if averaging visibilities is enabled.",
            self.parameters["image_freqstep"],
            "s" if self.parameters["image_freqstep"] > 1 else "",
            self.parameters["image_timestep"],
            "s" if self.parameters["image_timestep"] > 1 else "",
        )

        # The number of channels that the imaging preparation writes, after
        # thinning to one of every channel_step averaged channels
        averaged_nchan = nchan // (self.parameters["image_freqstep"] if average_visibilities else 1)
        if averaged_nchan % channel_step:
            raise ValueError(
                f"The channel step {channel_step} does not divide the {averaged_nchan} "
                "averaged channels"
            )
        self.parameters["image_channel_step"] = channel_step
        self.parameters["image_numchannels"] = averaged_nchan // channel_step

        # BDA limits apply to the shortest baselines, so only consider solutions
        # that are relevant on those baselines.
        target_maxinterval = max(
            1,
            min(self.numsamples, int(round(min_solve_timestep_short_baselines / timestep_sec))),
        )  # time slots
        # DP3 takes the maximum interval in seconds and rounds it down to whole
        # time slots. Half a time slot is added so that floating-point errors
        # cannot round it down to one time slot fewer
        self.parameters["image_bda_maxinterval"] = (target_maxinterval + 0.5) * timestep_sec

        target_freqstep = min(
            nchan,
            max(
                1,
                self.get_nearest_freqstep(min_solve_freqstep_short_baselines / chan_width_hz),
            ),
        )
        # DP3's BDA averager refuses a minimum number of channels above the number
        # of channels it receives, which the averaging and thinning before it can
        # reduce below the number of solution intervals
        self.parameters["image_bda_minchannels"] = min(
            max(1, int(nchan / target_freqstep)), self.parameters["image_numchannels"]
        )
        self.log.debug(
            "If BDA is enabled, maxinterval = %.1f s and minchannels = %d will be used for imaging",
            target_maxinterval * timestep_sec,
            self.parameters["image_bda_minchannels"],
        )

    def get_max_uvw_wavelengths(self):
        """
        Returns the largest baseline coordinates of the observation

        Returns
        -------
        max_uv : float
            Largest absolute u or v coordinate in wavelengths at the highest channel
            frequency
        max_w : float
            Largest absolute w coordinate in wavelengths at the highest channel
            frequency
        """
        if not hasattr(self, "_max_uvw_m"):
            # Read once, as it reads the UVW column of all rows in the time range
            maxima = pt.taql(
                "SELECT gmax(abs(UVW[0])) AS u, gmax(abs(UVW[1])) AS v, gmax(abs(UVW[2])) AS w "
                f"FROM {self.ms_filename} "
                f"WHERE TIME >= {self.starttime} AND TIME <= {self.endtime}"
            )
            self._max_uvw_m = [float(maxima.getcell(axis, 0)) for axis in ("u", "v", "w")]
        wavelength = speed_of_light / self.endfreq
        max_u, max_v, max_w = self._max_uvw_m
        return max(max_u, max_v) / wavelength, max_w / wavelength

    def get_nearest_freqstep(self, freqstep):
        """
        Gets the nearest frequency step to the target one

        Parameters
        ----------
        freqstep : int
            Target frequency step

        Returns
        -------
        optimum_step : int
            Optimum frequency step nearest to target step
        """
        # Generate a list of possible values for freqstep
        if not hasattr(self, "freq_divisors"):
            tmp_divisors = []
            for step in range(self.numchannels, 0, -1):
                if (self.numchannels % step) == 0:
                    tmp_divisors.append(step)
            self.freq_divisors = np.array(tmp_divisors)

        # Find nearest
        idx = np.argmin(np.abs(self.freq_divisors - freqstep))

        return self.freq_divisors[idx]

    def set_solution_interval(self, solve_type, target_timestep, target_freqstep, solve_max_factor):
        """
        Sets the solution interval for a given solve type

        Parameters
        ----------
        solve_type : str
            Solve type, one of 'fast', 'medium', 'slow', or 'fulljones'
        target_timestep : float
            Target solution interval in seconds
        target_freqstep : float
            Target solution interval in Hz
        solve_max_factor : int
            Maximum factor by which the solution interval can be increased when using
            direction-dependent solution intervals
        """
        timestep = self.solution_interval_timesteps(target_timestep, solve_max_factor)
        freqstep = max(1, self.get_nearest_freqstep(target_freqstep / self.channelwidth))

        self.parameters[f"solint_{solve_type}_timestep"] = timestep
        self.parameters[f"solint_{solve_type}_freqstep"] = freqstep

    def get_target_averaging_widths(self, delta_theta, cellsize_arcsec, max_peak_smearing):
        """
        Returns the time and frequency widths to which the data can be averaged

        The allowed reduction in peak flux density is split evenly between time
        and bandwidth smearing. The widths are limited to 120 s and 2 MHz to avoid
        extreme values for very small fields

        Parameters
        ----------
        delta_theta : float
            Distance from phase center in degrees at which the smearing is evaluated
        cellsize_arcsec : float
            Pixel size in arcsec for imaging
        max_peak_smearing : float
            Maximum allowed reduction in peak flux density due to smearing

        Returns
        -------
        timewidth : float
            Time width in seconds
        bandwidth : float
            Bandwidth in Hz
        """
        if delta_theta == 0.0:
            # There is no smearing at the phase center
            return 120, 2e6

        reduction_factor = np.sqrt(1.0 - max_peak_smearing)
        resolution = 3.0 * cellsize_arcsec / 3600.0  # assume normal sampling of restoring beam
        timewidth = min(120, self.get_target_timewidth(delta_theta, resolution, reduction_factor))
        bandwidth = min(
            2e6,
            self.get_target_bandwidth(
                self.referencefreq, delta_theta, resolution, reduction_factor
            ),
        )

        return timewidth, bandwidth

    def solution_interval_timesteps(self, target_timestep, solve_max_factor):
        """
        Returns the solution interval in time slots that DP3 uses for a target interval

        Parameters
        ----------
        target_timestep : float
            Target solution interval in seconds
        solve_max_factor : int
            Maximum factor by which the solution interval can be increased when using
            direction-dependent solution intervals

        Returns
        -------
        timestep : int
            Solution interval in time slots
        """
        return max(1, int(round(target_timestep / round(self.timepersample)) * solve_max_factor))

    def get_target_timewidth(self, delta_theta, resolution, reduction_factor):
        """
        Returns the time width for given peak flux density reduction factor

        Parameters
        ----------
        delta_theta : float
            Distance from phase center
        resolution : float
            Resolution of restoring beam
        reduction_factor : float
            Ratio of pre-to-post averaging peak flux density

        Returns
        -------
        delta_time : float
            Time width in seconds for target reduction_factor

        """
        delta_time = np.sqrt(
            (1.0 - reduction_factor) / (1.22e-9 * (delta_theta / resolution) ** 2.0)
        )

        return delta_time

    def get_bandwidth_smearing_factor(self, freq, delta_freq, delta_theta, resolution):
        """
        Returns peak flux density reduction factor due to bandwidth smearing

        Parameters
        ----------
        freq : float
            Frequency at which averaging will be done
        delta_freq : float
            Bandwidth over which averaging will be done
        delta_theta : float
            Distance from phase center
        resolution : float
            Resolution of restoring beam

        Returns
        -------
        reduction_facgtor : float
            Ratio of pre-to-post averaging peak flux density

        """
        beta = (delta_freq / freq) * (delta_theta / resolution)
        gamma = 2 * (np.log(2) ** 0.5)
        reduction_factor = ((np.pi**0.5) / (gamma * beta)) * (erf(beta * gamma / 2.0))

        return reduction_factor

    def get_target_bandwidth(self, freq, delta_theta, resolution, reduction_factor):
        """
        Returns the bandwidth for given peak flux density reduction factor

        Parameters
        ----------
        freq : float
            Frequency at which averaging will be done
        delta_theta : float
            Distance from phase center
        resolution : float
            Resolution of restoring beam
        reduction_factor : float
            Ratio of pre-to-post averaging peak flux density

        Returns
        -------
        delta_freq : float
            Bandwidth over which averaging will be done
        """

        # The reduction factor decreases as the bandwidth increases. Double the
        # bandwidth until it is too wide, then bisect, keeping the widest bandwidth
        # that still meets the target reduction_factor (zero always meets it)
        def meets_target(delta_freq):
            return (
                self.get_bandwidth_smearing_factor(freq, delta_freq, delta_theta, resolution)
                >= reduction_factor
            )

        low = 0.0
        high = 1e-3 * freq
        while meets_target(high):
            low, high = high, 2.0 * high
        for _ in range(50):
            middle = (low + high) / 2.0
            if meets_target(middle):
                low = middle
            else:
                high = middle

        return low

    @functools.cached_property
    def num_baselines(self):
        """
        The number of baselines with data in the time range of the observation.

        Autocorrelations are not counted. The baselines are counted in the data, as
        stations removed from the data (by a DP3 filter step, for example) can stay
        in the ANTENNA table.
        """
        query = (
            f"SELECT DISTINCT ANTENNA1, ANTENNA2 FROM {self.ms_filename} "
            f"WHERE ANTENNA1 != ANTENNA2 AND TIME >= {self.starttime} "
            f"AND TIME <= {self.endtime}"
        )
        with pt.taql(query) as baselines:
            return baselines.nrows()

    def data_summary(self):
        """
        Return the amount of data in the observation, as plain values.

        The visibilities are counted for each correlation, over the baselines
        with data in the time range of the observation (without autocorrelations).
        """
        num_baselines = self.num_baselines
        return {
            "name": self.name,
            "time_slots": int(self.numsamples),
            "duration_seconds": float(self.numsamples * self.timepersample),
            "channels": int(self.numchannels),
            "baselines": num_baselines,
            "visibilities": int(self.numsamples * self.numchannels * num_baselines),
        }

    def chunk(self, name, starttime, endtime):
        """
        Return the chunk with the given name and times (see chunk_times).
        """
        if name == self.name:
            chunk = self
        else:
            chunk = Observation(self.ms_filename, starttime=starttime, endtime=endtime, name=name)
        chunk.planned_times = (name, starttime, endtime)
        return chunk

    def chunk_times(self, interval_timesteps, max_chunks=None):
        """
        Plan the chunks of the whole observation, without reading the data.

        Parameters
        ----------
        interval_timesteps : int
            Number of time slots in a solution interval (normally the longest one).
            Chunks hold whole multiples of it, and only the last chunk may hold a
            partial one, or a chunk of its own if fewer than max_chunks would
            otherwise be made
        max_chunks : int, optional
            Maximum number of chunks. The minimum chunk duration may require fewer
            chunks

        Returns
        -------
        chunks : list of (str, float, float)
            The name, start time and end time of each chunk. An observation that is not
            chunked keeps its name and times
        """
        sample_boundaries = _split_into_intervals(
            0, self.numsamples, interval_timesteps, max_chunks
        )
        if len(sample_boundaries) == 1:
            return [(self.name, self.starttime, self.endtime)]
        return self._named_chunk_times(
            self.starttime, self.endtime, self.numsamples, sample_boundaries
        )

    def range_times(
        self,
        num_ranges,
        range_timesteps,
        prefer_high_el_periods=True,
        interval_timesteps=None,
        chunks_per_range=1,
    ):
        """
        Plan chunks of time ranges spread evenly over the observation, without reading
        the data.

        Parameters
        ----------
        num_ranges : int
            Number of time ranges, each of which is a chunk unless it is split (see
            chunks_per_range)
        range_timesteps : int
            Number of time slots in each range
        prefer_high_el_periods : bool, optional
            Prefer periods for which the elevation is in the highest 80% of values for a
            given observation. This option is useful for removing periods of lower
            signal-to-noise (e.g., due to being at lower elevations where ionospheric
            activity can increase and sensitivity decrease). If the ranges do not fit in
            the high-elevation period, they are spread over the whole observation
            instead
        interval_timesteps : int, optional
            Number of time slots in a solution interval (normally the longest one) of
            the chunks. Required if chunks_per_range is more than one
        chunks_per_range : int, optional
            Number of contiguous chunks of whole solution intervals to split each range
            into (see _split_into_intervals)

        Returns
        -------
        chunks : list of (str, float, float)
            The name, start time and end time of each chunk
        """
        # Due to a limitation in Dysco, we make sure to have at least two time slots
        # per observation, otherwise the output MS cannot be written with compression.
        range_timesteps = min(max(range_timesteps, 2), self.numsamples)

        target_starttime = self.starttime
        target_endtime = self.endtime
        num_samples = self.numsamples
        # Add one interval, since starttime and endtime are mid points.
        total_high_el_time = self.high_el_endtime - self.high_el_starttime + self.timepersample
        num_high_el_samples = round(total_high_el_time / self.timepersample)
        if prefer_high_el_periods and num_ranges * range_timesteps <= num_high_el_samples:
            # The high-elevation times can be those of samples. Pad them like the
            # observation's own times (see scan_ms), so that the chunk times derived
            # from them select whole samples, but stay within the observation
            margin = self.timepersample / 100
            target_starttime = max(self.starttime, self.high_el_starttime - margin)
            target_endtime = min(self.endtime, self.high_el_endtime + margin)
            num_samples = num_high_el_samples

        if num_ranges == 1:
            # Center the range at the midpoint (which is generally the most
            # sensitive, near transit)
            firsts = [(num_samples - range_timesteps) // 2]
        else:
            # Spread the ranges across the observation:
            # |range1|---gap---|range2|---gap---|range3|
            # Divide the skipped samples equally between the gaps; leave leftovers at the
            # end.
            num_samples_per_gap = (num_samples - num_ranges * range_timesteps) // (num_ranges - 1)
            num_samples_in_step = num_samples_per_gap + range_timesteps
            firsts = range(0, num_ranges * num_samples_in_step, num_samples_in_step)
        sample_boundaries = [(first, first + range_timesteps) for first in firsts]
        if chunks_per_range > 1:
            sample_boundaries = [
                chunk
                for first, end in sample_boundaries
                for chunk in _split_into_intervals(first, end, interval_timesteps, chunks_per_range)
            ]
        return self._named_chunk_times(
            target_starttime, target_endtime, num_samples, sample_boundaries
        )

    def _named_chunk_times(self, starttime, endtime, num_samples, sample_boundaries):
        """Return the name, start and end time of chunks of the samples of a period."""
        # Start and end times refer to the chunk's first and last samples.
        return [
            (
                f"{os.path.basename(self.ms_filename)}_chunk{index + 1}",
                starttime + first * self.timepersample,
                endtime - (num_samples - end) * self.timepersample,
            )
            for index, (first, end) in enumerate(sample_boundaries)
        ]


def _split_into_intervals(first, end, interval_timesteps, max_chunks=None):
    """
    Return the first and end (exclusive) samples of contiguous chunks of a time range

    The whole solution intervals are divided between the chunks, differing in number
    by at most one, and the last chunk also takes any partial interval at the end
    (as when the range is not chunked), unless a chunk is spare for it (see below).
    The first chunk always holds the most whole intervals and the last the fewest,
    with any others in between (for example 3, 2, 3, 2 and 2 for twelve intervals in
    five chunks), so that the last chunk is not also the largest. Each chunk holds at
    least two time slots, for Dysco.
    """
    num_intervals = (end - first) // interval_timesteps
    num_chunks = max(1, num_intervals // math.ceil(2 / interval_timesteps))
    if max_chunks is not None:
        num_chunks = min(num_chunks, max_chunks)
    # Round the interval boundaries up (ceiling division), so that the first chunk is
    # one of the largest and the last one of the smallest
    boundaries = [
        first - (-index * num_intervals // num_chunks) * interval_timesteps
        for index in range(num_chunks)
    ] + [end]
    # A partial interval takes a spare chunk, so that the last chunk is no longer than
    # one whole interval (with no chunk spare, the last chunk is the best place for it).
    # DP3 solves a partial interval on its own either way, so the solutions do not change
    partial_timesteps = (end - first) % interval_timesteps
    if (
        num_intervals > 0
        and max_chunks is not None
        and num_chunks < max_chunks
        and partial_timesteps >= 2
    ):
        boundaries.insert(-1, end - partial_timesteps)
    return list(zip(boundaries[:-1], boundaries[1:]))
