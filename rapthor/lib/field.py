"""
Definition of the Field class
"""

import copy
import glob
import logging
import os
import re
from collections import namedtuple
from typing import Dict, List

import astropy.units as u
import lsmtool
import lsmtool.skymodel
import matplotlib
import numpy as np
import rtree.index
from astropy.coordinates import Angle, SkyCoord
from astropy.table import vstack
from lsmtool.download_skymodel import download_skymodel
from lsmtool.operations_lib import make_wcs
from shapely.geometry import MultiPolygon, Point, Polygon

from rapthor.lib import miscellaneous as misc
from rapthor.lib.calibration import (
    CALIBRATION_SOLVE_METADATA,
    calibration_channel_reduction,
    channel_block_selections,
)
from rapthor.lib.calibration_memory import channel_sets_to_fit_memory
from rapthor.lib.observation import Observation, common_channel_step
from rapthor.lib.sector import Sector
from rapthor.lib.strategy import default_calibration_strategy

matplotlib.use("Agg")
import mocpy
from astropy.visualization.wcsaxes import SphericalCircle
from losoto.h5parm import h5parm
from lsmtool.facet import read_ds9_region_file, read_from_skymodel
from matplotlib.patches import Ellipse
from matplotlib.pyplot import close, figure

_SKYMODEL_WRITE_UNITS = {
    "Ra": u.deg,
    "Dec": u.deg,
    "I": u.Jy,
    "I-Apparent": u.Jy,
    "Q": u.Jy,
    "U": u.Jy,
    "V": u.Jy,
    "MajorAxis": u.arcsec,
    "MinorAxis": u.arcsec,
    "Orientation": u.deg,
    "ReferenceFrequency": u.Hz,
}


def _ensure_skymodel_write_units(skymodel):
    """Restore unit metadata required when LSMTool writes empty sky models."""
    for column_name, unit in _SKYMODEL_WRITE_UNITS.items():
        if column_name in skymodel.table.colnames and skymodel.table[column_name].unit is None:
            skymodel.table[column_name].unit = unit


class Field(object):
    """
    The Field object stores parameters needed for processing of the field

    Parameters
    ----------
    parset : dict
        Parset with processing parameters
    minimal : bool
        If True, only initialize the minimal set of required parameters
    """

    def __init__(self, parset, minimal=False):
        # Initialize basic attributes. These can be overridden later by the strategy
        # values and/or the operations
        self.name = "field"
        self.log = logging.getLogger(f"rapthor:{self.name}")
        self.parset = parset.copy()
        self.working_dir = self.parset["dir_working"]
        self.ms_filenames = self.parset["mss"]
        self.numMS = len(self.ms_filenames)
        # The column of the input data, that of the data the observations point at, and
        # that of the data imaged after a prediction (the DD predict writes the data it
        # peels or subtracts to DATA)
        self.input_data_colname = self.parset["data_colname"]
        self.data_colname = self.input_data_colname
        self.imaging_data_colname = self.input_data_colname
        self.use_image_based_predict = self.parset["calibration_specific"][
            "use_image_based_predict"
        ]
        self.use_wsclean_predict = self.parset["calibration_specific"]["use_wsclean_predict"]
        self.wsclean_predict_bw = self.parset["calibration_specific"]["wsclean_predict_bw"]
        self.wsclean_predict_beam_interval = self.parset["calibration_specific"][
            "wsclean_predict_beam_interval"
        ]
        self.calibrate_bda_timebase = self.parset["calibration_specific"]["bda_timebase"]
        self.calibrate_bda_frequencybase = self.parset["calibration_specific"]["bda_frequencybase"]
        self.dd_interval_factor = self.parset["calibration_specific"]["dd_interval_factor"]
        self.calibration_channel_sets = self.parset["calibration_specific"][
            "calibration_channel_sets"
        ]
        self.calibration_channel_split = self.parset["calibration_specific"][
            "calibration_channel_split"
        ]
        self.h5parm_filename = self.parset["input_h5parm"]
        self.fulljones_h5parm_filename = self.parset["input_fulljones_h5parm"]
        self.normalize_h5parm = self.parset["input_normalization_h5parm"]
        self.dde_mode = self.parset["dde_mode"]
        self.fast_smoothnessconstraint = self.parset["calibration_specific"][
            "fast_smoothnessconstraint"
        ]
        self.fast_smoothnessreffrequency = self.parset["calibration_specific"][
            "fast_smoothnessreffrequency"
        ]
        self.fast_smoothnessrefdistance = self.parset["calibration_specific"][
            "fast_smoothnessrefdistance"
        ]
        self.medium_smoothnessconstraint = self.parset["calibration_specific"][
            "medium_smoothnessconstraint"
        ]
        self.medium_smoothnessreffrequency = self.parset["calibration_specific"][
            "medium_smoothnessreffrequency"
        ]
        self.medium_smoothnessrefdistance = self.parset["calibration_specific"][
            "medium_smoothnessrefdistance"
        ]
        self.slow_smoothnessconstraint = self.parset["calibration_specific"][
            "slow_smoothnessconstraint"
        ]
        self.smoothnessconstraint_fulljones = self.parset["calibration_specific"][
            "fulljones_smoothnessconstraint"
        ]
        self.propagatesolutions = self.parset["calibration_specific"]["propagatesolutions"]
        self.solveralgorithm = self.parset["calibration_specific"]["solveralgorithm"]
        self.onebeamperpatch = self.parset["calibration_specific"]["onebeamperpatch"]
        self.use_array_beam = self.parset["calibration_specific"]["use_array_beam"]
        self.llssolver = self.parset["calibration_specific"]["llssolver"]
        self.maxiter = self.parset["calibration_specific"]["maxiter"]
        self.stepsize = self.parset["calibration_specific"]["stepsize"]
        self.stepsigma = self.parset["calibration_specific"]["stepsigma"]
        self.tolerance = self.parset["calibration_specific"]["tolerance"]
        self.dde_method = self.parset["imaging_specific"]["dde_method"]
        self.save_visibilities = self.parset["imaging_specific"]["save_visibilities"]
        self.save_residual_visibilities = self.parset["imaging_specific"][
            "save_residual_visibilities"
        ]
        self.average_visibilities = self.parset["imaging_specific"]["average_visibilities"]
        self.save_image_cube = self.parset["imaging_specific"]["save_image_cube"]
        self.save_supplementary_images = self.parset["imaging_specific"][
            "save_supplementary_images"
        ]
        self.compress_selfcal_images = self.parset["imaging_specific"]["compress_selfcal_images"]
        self.compress_final_images = self.parset["imaging_specific"]["compress_final_images"]
        self.use_mpi = self.parset["imaging_specific"]["use_mpi"]
        self.parallelbaselines = self.parset["calibration_specific"]["parallelbaselines"]
        self.sagecalpredict = self.parset["calibration_specific"]["sagecalpredict"]
        self.fast_datause = self.parset["calibration_specific"]["fast_datause"]
        self.medium_datause = self.parset["calibration_specific"]["medium_datause"]
        self.slow_datause = self.parset["calibration_specific"]["slow_datause"]
        self.reweight = self.parset["imaging_specific"]["reweight"]
        self.image_bda_timebase = self.parset["imaging_specific"]["bda_timebase"]
        self.image_bda_frequencybase = self.parset["imaging_specific"]["bda_frequencybase"]
        self.do_multiscale_clean = self.parset["imaging_specific"]["do_multiscale_clean"]
        self.apply_diagonal_solutions = self.parset["imaging_specific"]["apply_diagonal_solutions"]
        self.make_quv_images = self.parset["imaging_specific"]["make_quv_images"]
        self.image_cube_stokes_list = self.parset["imaging_specific"]["image_cube_stokes_list"]
        self.pol_combine_method = self.parset["imaging_specific"]["pol_combine_method"]
        self.disable_iquv_clean = self.parset["imaging_specific"]["disable_iquv_clean"]
        self.model_mosaic_method = self.parset["imaging_specific"]["model_mosaic_method"]
        self.photometry_skymodel = self.parset["imaging_specific"]["photometry_skymodel"]
        self.astrometry_skymodel = self.parset["imaging_specific"]["astrometry_skymodel"]
        self.normalization_skymodels = self.parset["imaging_specific"]["normalization_skymodels"]
        self.normalization_reference_frequencies = self.parset["imaging_specific"][
            "normalization_reference_frequencies"
        ]
        self.solverlbfgs_dof = self.parset["calibration_specific"]["solverlbfgs_dof"]
        self.solverlbfgs_iter = self.parset["calibration_specific"]["solverlbfgs_iter"]
        self.solverlbfgs_minibatches = self.parset["calibration_specific"][
            "solverlbfgs_minibatches"
        ]
        self.correct_smearing_in_calibration = self.parset["calibration_specific"][
            "correct_time_frequency_smearing"
        ]
        self.correct_smearing_in_imaging = self.parset["imaging_specific"][
            "correct_time_frequency_smearing"
        ]
        self.cycle_number = 1
        # The channel step of the data chosen for the current cycle: its
        # direction-dependent solves and imaging use one of every channel_step
        # channels (set by the pipeline when it chooses the data)
        self.channel_step = 1
        # Whether the operations of the selfcal cycles used fewer than all channels
        # (set by the Calibrate and Image operations), which the final cycle then uses
        self.channels_thinned = False
        self.apply_amplitudes = False
        self.di_apply_amplitudes = False
        self.generate_screens = False
        self.apply_screens = False
        self.generate_screens = False
        self.apply_fulljones = False
        # The (time in s, frequency in Hz) spacing of the solutions in the
        # full-Jones file, set by scan_h5parms()
        self.fulljones_solution_spacing = None
        self.apply_normalizations = self.normalize_h5parm is not None
        self.fast_phases_h5parm_filename = None
        self.medium1_phases_h5parm_filename = None
        self.medium2_phases_h5parm_filename = None
        self.slow_gains_h5parm_filename = None
        self.dd_h5parm_filename = None
        self.di_h5parm_filename = None
        self.di_fast_phases_h5parm_filename = None
        self.di_medium1_phases_h5parm_filename = None
        self.di_medium2_phases_h5parm_filename = None
        self.di_slow_gains_h5parm_filename = None
        self.calibration_diagnostics = []
        self.selfcal_state = None
        self.selfcal_cycle_number = None

        # Set strategy parameter defaults
        self.fast_timestep_sec = 32.0
        self.medium_timestep_sec = 120.0
        self.slow_timestep_sec = 600.0
        self.fulljones_timestep_sec = 600.0
        self.convergence_ratio = 0.95
        self.divergence_ratio = 1.1
        self.failure_ratio = 10.0
        self.max_distance = 3.0
        self.max_normalization_delta = 0.3
        self.solve_min_uv_lambda = 150
        self.scale_normalization_delta = True
        self.lofar_to_true_flux_ratio = 1.0
        self.lofar_to_true_flux_std = 0.0
        self.peel_outliers = False
        self.imaged_sources_only = False
        self.peel_bright_sources = False
        self.do_normalize = False
        self.make_image_cube = False
        self.make_residual_visibilities = False
        self.field_image_filename_prev = None
        self.field_image_filename = None
        self.disable_clean = False
        self.calibration_strategy = None

        # Scan MS files to get observation info
        self.scan_observations()

        if not minimal:
            # Scan calibration h5parm files (if any) to get solution info
            self.scan_h5parms(derive_solution_timesteps=True)

            # Set up imaging sectors
            self.makeWCS()
            self.define_imaging_sectors()

    def scan_observations(self):
        """
        Checks input MS files and initializes the associated Observation objects
        """
        suffix = "s" if len(self.ms_filenames) > 1 else ""
        self.log.debug("Scanning input MS file%s...", suffix)
        self.full_observations = []
        for ms_filename in self.ms_filenames:
            self.full_observations.append(Observation(ms_filename))
        self.observations = self.full_observations[:]  # make copy so we don't alter originals

        # Calibration, prediction and imaging read the input data from this column, so
        # check it before any of them runs
        missing_column = [
            obs.ms_filename
            for obs in self.full_observations
            if self.input_data_colname not in obs.column_names
        ]
        if missing_column:
            raise ValueError(
                f"The data column {self.input_data_colname} (set by data_colname) is "
                f"missing from MS file(s): {', '.join(missing_column)}"
            )

        # Define a reference observation for the comparisons below
        obs0 = self.full_observations[0]

        # Check that all observations have the same antenna type
        self.antenna = obs0.antenna
        for obs in self.full_observations:
            if self.antenna != obs.antenna:
                raise ValueError(
                    f"Antenna type for MS {obs.ms_filename} differs from the one for MS "
                    f"{obs0.ms_filename}"
                )

        # Check for multiple epochs
        self.epoch_starttimes = set([obs.starttime for obs in self.full_observations])
        self.log.debug(
            "Input data comprise %s epoch%s",
            len(self.epoch_starttimes),
            "s" if len(self.epoch_starttimes) > 1 else "",
        )
        self.epoch_observations = []
        for i, epoch_starttime in enumerate(self.epoch_starttimes):
            epoch_observations = [
                obs for obs in self.full_observations if obs.starttime == epoch_starttime
            ]
            self.epoch_observations.append(epoch_observations)
            if len(epoch_observations) > 1:
                # Multiple MS files per epoch implies differing frequencies. Check for
                # overlapping frequency coverage and raise error if found
                startfreqs = np.array(
                    [obs.startfreq - obs.channelwidth / 2 for obs in epoch_observations]
                )
                endfreqs = np.array(
                    [obs.endfreq + obs.channelwidth / 2 for obs in epoch_observations]
                )
                msfiles = np.array([obs.ms_filename for obs in epoch_observations])
                sort_ind = np.argsort(startfreqs)
                for j, (startfreq, endfreq) in enumerate(
                    zip(startfreqs[sort_ind][1:], endfreqs[sort_ind][:-1])
                ):
                    if startfreq < endfreq:
                        ms1 = msfiles[sort_ind][j]  # MS file from which endfreq is taken
                        ms2 = msfiles[sort_ind][j + 1]  # MS file from which startfreq is taken
                        raise ValueError(
                            "Overlapping frequency coverage found for the "
                            f"following input MS files: {ms1} and {ms2}"
                        )

                # The MS files of an epoch are concatenated in frequency by DP3, which
                # needs their antenna tables to match
                for obs in epoch_observations[1:]:
                    if list(obs.stations) != list(epoch_observations[0].stations):
                        raise ValueError(
                            f"Stations in MS {obs.ms_filename} differ from those in MS "
                            f"{epoch_observations[0].ms_filename} of the same epoch. The MS "
                            "files of an epoch are concatenated in frequency, which requires "
                            "the same stations in the same order."
                        )

        # Check that all observations have the same pointing up to some tolerance level
        self.ra = obs0.ra
        self.dec = obs0.dec
        separation_tolerance_arcsec = self.parset["separation_tolerance_arcsec"]
        for obs in self.full_observations:
            pointing_difference = misc.angular_separation((self.ra, self.dec), (obs.ra, obs.dec))
            if pointing_difference.arcsecond > separation_tolerance_arcsec:
                raise ValueError(
                    f"Pointing difference of {pointing_difference.arcsecond} arcsec "
                    f"between msfiles {obs0.ms_filename} and {obs.ms_filename} "
                    f"exceeds the max tolerance of {separation_tolerance_arcsec} "
                    "arcsec. Please check the files and adjust the "
                    "separation_tolerance_arcsec option in the parset if necessary."
                )

        # Get the stations across all observations, in the order they are first found. DP3
        # ignores a station that an observation lacks. Observations can be concatenated in
        # time only if their stations match in order, as their antenna indices then agree
        self.stations = list(
            dict.fromkeys(station for obs in self.full_observations for station in obs.stations)
        )
        self.observations_share_stations = all(
            list(obs.stations) == list(obs0.stations) for obs in self.full_observations
        )
        # Screen solutions are collected by position, which needs the same antenna list
        if self.dde_mode == "hybrid" and not self.observations_share_stations:
            raise ValueError(
                "The input observations have different stations, which is not supported "
                "with dde_mode = hybrid."
            )

        # Find mean elevation and FOV over all observations
        self.diam = np.mean([obs.diam for obs in self.full_observations])
        el_rad_list = []
        ref_freq_list = []
        for obs in self.full_observations:
            el_rad_list.append(obs.mean_el_rad)
            ref_freq_list.append(obs.referencefreq)
        sec_el = 1.0 / np.sin(np.mean(el_rad_list))
        self.mean_el_rad = np.mean(el_rad_list)
        self.fwhm_deg = (
            1.1 * ((3.0e8 / np.mean(ref_freq_list)) / self.diam) * 180.0 / np.pi * sec_el
        )
        self.fwhm_ra_deg = self.fwhm_deg / sec_el
        self.fwhm_dec_deg = self.fwhm_deg

        # Warning if parset pointing is different from observation pointing
        parra = self.parset["imaging_specific"]["grid_center_ra"]
        pardec = self.parset["imaging_specific"]["grid_center_dec"]
        if parra is not None and np.abs(parra - self.ra) > self.fwhm_ra_deg / 2.0:
            self.log.warning(
                "Grid_center_ra requested in parset is different from the value in the observation."
            )
        if pardec is not None and np.abs(pardec - self.dec) > self.fwhm_dec_deg / 2.0:
            self.log.warning(
                "Grid_center_dec requested in parset is different from the value in the observation."
            )

        # Set the MS file to use for beam model in sky model correction.
        # This should be the observation that best matches the weighted average
        # beam, so we use that closest to the mid point
        times = [(obs.endtime + obs.starttime) / 2.0 for obs in self.full_observations]
        weights = [(obs.endtime - obs.starttime) for obs in self.full_observations]
        mid_time = np.average(times, weights=weights)
        mid_index = np.argmin(np.abs(np.array(times) - mid_time))
        self.beam_ms_filename = self.full_observations[mid_index].ms_filename

    def update_observations(self, new_observations):
        """
        Update the observations used for processing

        This method should be run when any changes to the observations has been done,
        such as chunking or reseting the observations to the original, full ones.

        Parameters
        ----------
        observations : list of Observation objects
            The list of observations to use for processing
        """
        # Update the field's list of observations
        #
        # Note: self.observations are those that are used in processing;
        # self.full_observations are the original, full obserations and should
        # not be altered. Copy them, as operations change them (for example,
        # Predict points them at the peeled data) and unchunked observations
        # would otherwise be the original objects
        self.observations = [obs.copy() for obs in new_observations]
        # The new observations read the input data, not data written by earlier operations
        self.data_colname = self.input_data_colname

        # Update the copies stored in the imaging sectors (including the full-field
        # sector, used to make the initial sky model). The copies in other (non-
        # imaging) sectors do not need to be updated as they are not used for
        # processing
        sectors_to_update = self.imaging_sectors[
            :
        ]  # make a copy so we don't alter the original list with the append below
        if hasattr(self, "full_field_sector"):
            sectors_to_update.append(self.full_field_sector)
        for sector in sectors_to_update:
            sector.observations = []
            for obs in self.observations:
                cobs = obs.copy()
                sector.observations.append(cobs)

    def set_obs_parameters(self, cycle_number=None):
        """
        Sets parameters for all observations from current parset and sky model

        Parameters
        ----------
        cycle_number : int, optional
            Index of the calibration cycle (counting starts from 1). Full-Jones
            solutions from other cycles are not applied, so they do not limit the
            calibration averaging. If None, any full-Jones solutions limit it.
        """
        # Only the DD solves can be done on averaged data: the DI solves use model
        # data predicted beforehand, which DP3 cannot average together with the data.
        # However, the DI solutions of the cycle and any full-Jones solutions are
        # applied to the averaged data before the DD solves, so their solution
        # intervals limit the averaging as well
        strategy = self.calibration_strategy or default_calibration_strategy()
        solves = [*strategy.get("dd", []), *strategy.get("di", [])]
        solution_intervals = {
            CALIBRATION_SOLVE_METADATA[solve].solution_interval_family for solve in solves
        }
        # Only the DD solves can be done on BDA data, so only their intervals limit it
        dd_solution_intervals = sorted(
            {
                CALIBRATION_SOLVE_METADATA[solve].solution_interval_family
                for solve in strategy.get("dd", [])
            }
        )
        applied_solution_spacings = []
        if self.fulljones_h5parm_filename is not None:
            # As for the calibration pre-apply, only a full-Jones file from the
            # cycle or one without a cycle number is applied
            fulljones_cycle_number = (
                None
                if self.fulljones_h5parm_is_supplied()
                else self.solution_cycle_number(
                    self.fulljones_h5parm_filename,
                    "fulljones_h5parm_cycle_number",
                    include_di_calibration=True,
                )
            )
            if cycle_number is None or fulljones_cycle_number in (None, cycle_number):
                solution_intervals.add("fulljones")
                # A supplied full-Jones file (one without a cycle number) was not
                # solved with the planned full-Jones intervals, so the averaging
                # must fit the actual grid of its solutions as well
                if fulljones_cycle_number is None and self.fulljones_solution_spacing is not None:
                    applied_solution_spacings.append(self.fulljones_solution_spacing)
        solution_intervals = sorted(solution_intervals)
        calibration_radius = self.get_calibration_radius()

        for obs in self.observations:
            obs.set_calibration_parameters(
                self.parset,
                self.calibrator_fluxes,
                self.fast_timestep_sec,
                self.medium_timestep_sec,
                self.slow_timestep_sec,
                self.fulljones_timestep_sec,
                self.target_flux,
                self.generate_screens,
                dd_solution_intervals=dd_solution_intervals,
            )
            obs.set_calibration_averaging_parameters(
                self.parset,
                calibration_radius,
                solution_intervals,
                applied_solution_spacings=applied_solution_spacings,
            )

        # Only the DD solves are thinned or split into channel sets, so only their
        # intervals limit the channel step and the number of sets. Both are the same
        # for all observations, so that their solutions have the same frequencies
        min_channel_sets, max_channel_sets = self.calibration_channel_set_range()
        channel_step, channel_sets = calibration_channel_reduction(
            self.channel_step,
            max_channel_sets,
            generate_screens=self.generate_screens,
            use_image_based_predict=self.use_image_based_predict,
            use_wsclean_predict=self.use_wsclean_predict,
        )
        dd_solution_intervals = {
            CALIBRATION_SOLVE_METADATA[solve].solution_interval_family
            for solve in strategy.get("dd", [])
        }
        channel_blocks = [None] * len(self.observations)
        if channel_sets > 1 and self.calibration_channel_split == "blocks":
            channel_sets, channel_blocks = self._calibration_channel_blocks(
                channel_sets, min_channel_sets, dd_solution_intervals
            )
        elif channel_step > 1 or channel_sets > 1:
            # Each of S channel sets is solved like a thinned solve with a step of S.
            # The solution intervals divide the channels, so the sets then all have
            # the same solution intervals, as their merge needs
            multiples = [
                obs.get_calibration_channel_step_multiple(dd_solution_intervals)
                for obs in self.observations
            ]
            channel_step = common_channel_step(channel_step, multiples)
            # Rounding down to a number that divides the intervals must not leave
            # sets too large for the memory of a node
            channel_sets = common_channel_step(
                channel_sets,
                multiples,
                limit=self.calibration_channel_sets,
                minimum=min_channel_sets if channel_sets > 1 else 1,
            )
        for obs, blocks in zip(self.observations, channel_blocks):
            obs.set_calibration_channel_step(channel_step, channel_sets, blocks)
        # Each observation is calibrated as one time chunk
        self.ntimechunks = len(self.observations)

    def _calibration_channel_blocks(self, channel_sets, min_channel_sets, dd_solution_intervals):
        """
        Returns the number of consecutive channel blocks to split the DD solves of
        every time chunk into, and the channel selections of the blocks of each
        observation

        The blocks are whole cells (see Observation.get_calibration_channel_block_cell)
        that read a margin on each inner side (see
        Observation.get_calibration_channel_block_margin), so there are at most as
        many as the cells of any observation, and all observations are split into the
        same number, as for interleaved sets. A node holds its solves at once only
        when each reads at most 1/min_channel_sets of the channels, margins included,
        so where the blocks read more, there are more of them, up to
        calibration_channel_sets. The solves are not split when a block would read
        the whole band anyway.

        Parameters
        ----------
        channel_sets : int
            The number of blocks to split the solves into
        min_channel_sets : int
            The smallest number of channel sets that lets a node hold its solves (see
            calibration_channel_set_range)
        dd_solution_intervals : list of str
            Solution intervals of the DD solves

        Returns
        -------
        channel_sets : int
            The number of blocks, 1 if the solves are not split
        channel_blocks : list
            For each observation, the selections of its blocks (see
            rapthor.lib.calibration.channel_block_selections), or None if the solves
            are not split
        """
        # The averaged channels, the cell and the margin of each observation
        layouts = [
            (
                obs.numchannels // obs.parameters["calibration_freqstep"],
                obs.get_calibration_channel_block_cell(dd_solution_intervals),
                obs.get_calibration_channel_block_margin(self.parset, dd_solution_intervals),
            )
            for obs in self.observations
        ]
        max_blocks = min(
            self.calibration_channel_sets,
            *(channels // cell if cell else 0 for channels, cell, _ in layouts),
        )
        if max_blocks < 2:
            return 1, [None] * len(layouts)
        for blocks in range(min(channel_sets, max_blocks), max_blocks + 1):
            selections = [
                channel_block_selections(channels // cell, blocks, margin, cell)
                for channels, cell, margin in layouts
            ]
            if all(
                max(count for _, count, _, _ in obs_selections) * min_channel_sets <= channels
                for obs_selections, (channels, _, _) in zip(selections, layouts)
            ):
                break
        if any(len(obs_selections) == 1 for obs_selections in selections):
            return 1, [None] * len(layouts)
        return blocks, selections

    def calibration_solve_slots(self):
        """
        Returns the number of calibration solves that run at the same time

        Returns
        -------
        slots : int
            The number of nodes times the number of solves that each runs at once
        """
        cluster = self.parset["cluster_specific"]
        return max(1, cluster["max_nodes"]) * cluster["calibration_solves_per_node"]

    def max_calibration_channel_sets(self):
        """
        Returns the largest number of channel sets worth splitting each time chunk into

        See calibration_channel_set_range.

        Returns
        -------
        channel_sets : int
            The largest number of channel sets
        """
        return self.calibration_channel_set_range()[1]

    def calibration_channel_set_range(self):
        """
        Returns the smallest and largest numbers of channel sets to split each time
        chunk into

        A chunk is split to fill the solve slots that the time chunks leave idle (see
        calibration_channel_sets_for_slots), but into at most calibration_channel_sets.
        When more sets are allowed, it is split into enough of them that each node can
        hold the solves that it runs at once, as each of S sets needs about 1/S of the
        memory of a solve of all channels. That number is the smallest: fewer sets
        would not fit in memory.

        Returns
        -------
        min_channel_sets : int
            The smallest number of channel sets, 1 when the solves fit unsplit
        max_channel_sets : int
            The largest number of channel sets
        """
        for_slots = self.calibration_channel_sets_for_slots()
        if self.calibration_channel_sets <= max(1, for_slots):
            return 1, self.calibration_channel_sets
        for_memory = min(
            self.calibration_channel_sets,
            channel_sets_to_fit_memory(self, getattr(self, "num_patches", None)),
        )
        return for_memory, max(1, min(self.calibration_channel_sets, max(for_slots, for_memory)))

    def calibration_channel_sets_for_slots(self):
        """
        Returns the number of channel sets that fill the solve slots of each time chunk

        The sets of a chunk take one slot each, so a split gains time only where the
        time chunks leave slots idle: into the slots per chunk, rounded down.

        Returns
        -------
        channel_sets : int
            The number of channel sets
        """
        return self.calibration_solve_slots() // len(self.observations)

    def get_obs_parameters(self, parameter):
        """
        Returns list of parameters for all observations

        Parameters
        ----------
        parameter : str
            Name of parameter to return

        Returns
        -------
        parameters : list
            List of parameters, with one entry for each observation
        """
        return [obs.parameters[parameter] for obs in self.observations]

    def make_skymodels(
        self,
        skymodel_true_sky,
        skymodel_apparent_sky=None,
        regroup=True,
        find_sources=False,
        target_flux=None,
        target_number=None,
        calibrator_max_dist_deg=None,
        index=0,
    ):
        """
        Groups a sky model into source and calibration patches

        Grouping is done on the apparent-flux sky model if available. Note that the
        source names in the true- and apparent-flux models must be the same (i.e., the
        only differences between the two are the fluxes and spectral indices)

        Parameters
        ----------
        skymodel_true_sky : str or LSMTool skymodel object
            Filename of input makesourcedb true-flux sky model file
        skymodel_apparent_sky : str or LSMTool skymodel object, optional
            Filename of input makesourcedb apparent-flux sky model file
        regroup : bool, optional
            If False, the calibration sky model is not regrouped to the target flux.
            Instead, the existing calibration groups are used
        find_sources : bool, optional
            If True, group the sky model by thresholding to find sources. This is not
            needed if the input sky model was filtered by PyBDSF in the imaging
            operation
        target_flux : float, optional
            Target flux in Jy for grouping
        target_number : int, optional
            Target number of patches for grouping
        calibrator_max_dist_deg : float, optional
            Maximum distance in degrees from phase center for grouping
        index : index
            Processing cycle index
        """
        # Save the filename of the calibrator-only sky model from the previous cycle (needed
        # for some operations), if available
        if index > 1:
            dst_dir_prev_cycle = os.path.join(
                self.working_dir, "skymodels", f"calibrate_{index - 1}"
            )
            self.calibration_skymodel_file_prev_cycle = os.path.join(
                dst_dir_prev_cycle, "calibration_skymodel.txt"
            )
            self.calibrators_only_skymodel_file_prev_cycle = os.path.join(
                dst_dir_prev_cycle, "calibrators_only_skymodel.txt"
            )
        else:
            self.calibration_skymodel_file_prev_cycle = None
            self.calibrators_only_skymodel_file_prev_cycle = None

        # Make output directories for new sky models and define filenames
        dst_dir = os.path.join(self.working_dir, "skymodels", f"calibrate_{index}")
        os.makedirs(dst_dir, exist_ok=True)
        self.calibration_skymodel_file = os.path.join(dst_dir, "calibration_skymodel.txt")
        self.calibrators_only_skymodel_file = os.path.join(dst_dir, "calibrators_only_skymodel.txt")
        self.source_skymodel_file = os.path.join(dst_dir, "source_skymodel.txt")
        dst_dir = os.path.join(self.working_dir, "skymodels", f"image_{index}")
        os.makedirs(dst_dir, exist_ok=True)
        self.bright_source_skymodel_file = os.path.join(dst_dir, "bright_source_skymodel.txt")

        # First check whether sky models already exist due to a previous run and attempt
        # to load them
        try:
            self.calibration_skymodel = lsmtool.load(str(self.calibration_skymodel_file))
            self.calibrators_only_skymodel = lsmtool.load(str(self.calibrators_only_skymodel_file))
            self.source_skymodel = lsmtool.load(str(self.source_skymodel_file))

            if self.peel_bright_sources:
                # The bright-source model file may not exist if there are no bright sources,
                # but also if a reset of the imaging operation was done. Unfortunately, there
                # is no way to determine which of these two possibilities is the case. So, if
                # it does not exist, we have to regenerate the sky models
                if os.path.exists(self.bright_source_skymodel_file):
                    self.bright_source_skymodel = lsmtool.load(
                        str(self.bright_source_skymodel_file)
                    )
                    all_skymodels_loaded = True
                else:
                    all_skymodels_loaded = False
            else:
                self.bright_source_skymodel = self.calibrators_only_skymodel
                all_skymodels_loaded = True
        except IOError:
            all_skymodels_loaded = False

        if all_skymodels_loaded:
            # If all the required sky models were loaded from files, return; otherwise,
            # continue on to regenerate the sky models from scratch
            return

        # If sky models do not already exist, make them
        self.log.info("Analyzing sky model...")
        if type(skymodel_true_sky) is not lsmtool.skymodel.SkyModel:
            skymodel_true_sky = lsmtool.load(str(skymodel_true_sky), beamMS=self.beam_ms_filename)
        if skymodel_apparent_sky is not None:
            if type(skymodel_apparent_sky) is not lsmtool.skymodel.SkyModel:
                skymodel_apparent_sky = lsmtool.load(
                    str(skymodel_apparent_sky), beamMS=self.beam_ms_filename
                )

        # Check if any sky models included in rapthor are within the region of the
        # input sky model. If so, concatenate them with the input sky model
        if self.parset["calibration_specific"]["use_included_skymodels"]:
            max_separation_deg = self.fwhm_deg * 2.0
            rapthor_lib_dir = os.path.dirname(os.path.abspath(__file__))
            skymodel_dir = os.path.join(os.path.split(rapthor_lib_dir)[0], "skymodels")
            skymodels = glob.glob(os.path.join(skymodel_dir, "*.skymodel"))
            concat_skymodels = []
            for skymodel in skymodels:
                try:
                    s = lsmtool.load(str(skymodel))
                    dist_deg = s.getDistance(self.ra, self.dec)
                    if any(dist_deg < max_separation_deg):
                        concat_skymodels.append(skymodel)
                except IOError:
                    pass
            matching_radius_deg = 30.0 / 3600.0  # => 30 arcsec
            for s in concat_skymodels:
                skymodel_true_sky.concatenate(
                    s,
                    matchBy="position",
                    radius=matching_radius_deg,
                    keep="from2",
                    inheritPatches=True,
                )
                if skymodel_apparent_sky is not None:
                    skymodel_apparent_sky.concatenate(
                        s,
                        matchBy="position",
                        radius=matching_radius_deg,
                        keep="from2",
                        inheritPatches=True,
                    )

        # If screens are to be generated, we can skip most of the sky model
        # manipulation
        if self.generate_screens:
            calibration_skymodel = skymodel_true_sky
            _ensure_skymodel_write_units(calibration_skymodel)
            calibration_skymodel.write(self.calibration_skymodel_file, clobber=True)
            self.calibration_skymodel = calibration_skymodel
            self.calibrators_only_skymodel = calibration_skymodel
            return

        # If an apparent sky model is given, use it for defining the calibration patches.
        # Otherwise, attenuate the true sky model while grouping into patches
        if skymodel_apparent_sky is not None:
            source_skymodel = skymodel_apparent_sky
            applyBeam_group = False
        else:
            source_skymodel = skymodel_true_sky.copy()
            applyBeam_group = True

        # Make a source sky model, used for source avoidance
        if find_sources:
            self.log.info("Identifying sources...")
            source_skymodel.group("threshold", FWHM="40.0 arcsec", threshold=0.05)
        _ensure_skymodel_write_units(source_skymodel)
        source_skymodel.write(self.source_skymodel_file, clobber=True)
        self.source_skymodel = source_skymodel.copy()  # save and make copy before grouping
        if len(source_skymodel) == 0:
            self.log.warning(
                "Sky model contains no sources; continuing without calibration patches."
            )
            calibration_skymodel = skymodel_true_sky.copy()
            _ensure_skymodel_write_units(calibration_skymodel)
            calibration_skymodel.write(self.calibration_skymodel_file, clobber=True)
            calibration_skymodel.write(self.calibrators_only_skymodel_file, clobber=True)
            calibration_skymodel.write(self.bright_source_skymodel_file, clobber=True)
            self.calibration_skymodel = calibration_skymodel.copy()
            self.calibrators_only_skymodel = calibration_skymodel.copy()
            self.bright_source_skymodel = calibration_skymodel.copy()
            self.target_flux = target_flux
            return

        # Find groups of bright sources to use as basis for calibrator patches
        # and for subtraction if desired. The patch positions are set to the
        # flux-weighted mean position, using the apparent sky model. This position is
        # then propagated and used for the calibrate and predict sky models
        source_skymodel.group(
            "meanshift",
            byPatch=True,
            applyBeam=applyBeam_group,
            lookDistance=0.075,
            groupingDistance=0.01,
        )
        source_skymodel.setPatchPositions(method="wmean")
        patch_dict = source_skymodel.getPatchPositions()

        # Save the model of the bright sources only, for later subtraction before
        # imaging if needed. Note that the bright-source model (like the other predict
        # models) must be a true-sky one, not an apparent one, so we have to transfer its
        # patches to the true-sky version later
        bright_source_skymodel_apparent_sky = source_skymodel.copy()

        # Regroup the true-sky model into calibration patches
        if regroup:
            if self.parset["facet_layout"] is not None:
                # Regroup using the supplied ds9 region file of the facets
                facets = read_ds9_region_file(self.parset["facet_layout"])
                self.log.info(
                    "Read %i patch%s from supplied facet layout file",
                    len(facets),
                    "es" if len(facets) > 1 else "",
                )
                facet_names = []
                facet_patches_dict = {}
                for facet in facets:
                    facet_names.append(facet.name)
                    facet_patches_dict.update({facet.name: [facet.ra, facet.dec]})

                if len(facet_names) > len(skymodel_true_sky):
                    raise ValueError(
                        f"The sky model has {len(skymodel_true_sky)} sources but the input facet "
                        f"layout file has {len(facet_names)} facets. There must be at least "
                        "as many sources in the sky model as facets in the facet layout file."
                    )

                # Update the sky models with the new patches and group using the
                # Voronoi algorithm. We do this by setting the "Patch" column
                # values to a list of the patch names we want (here a simple
                # repeating list is sufficient; it's only necessary that each
                # patch name appear at least once) and the patch positions to
                # those from the facet file. Grouping will then use the new
                # patches
                for skymodel in [skymodel_true_sky, bright_source_skymodel_apparent_sky]:
                    patch_names = facet_names * (len(skymodel) // len(facet_names) + 1)
                    skymodel.setColValues("Patch", patch_names[: len(skymodel)])
                    for i in range(2):
                        # Update the patch positions twice (before and after grouping). We
                        # need to do it after as well since group() changes the positions
                        for patch, pos in facet_patches_dict.items():
                            pos[0] = Angle(pos[0], unit=u.deg)
                            pos[1] = Angle(pos[1], unit=u.deg)
                            skymodel.table.meta[patch] = pos
                        if i == 0:
                            skymodel.group("voronoi", patchNames=facet_names)

                n_removed = len(facet_names) - len(skymodel_true_sky.getPatchNames().tolist())
                if n_removed > 0:
                    # One or more empty facets removed during grouping, so
                    # report this to user
                    self.log.warning(
                        "Removed %i empty patch%s. The facet layout used in "
                        "this cycle will therefore differ from that given in "
                        "the input facet layout file.",
                        n_removed,
                        "es" if n_removed > 1 else "",
                    )
            else:
                # Regroup by tessellating with the bright sources as the tessellation
                # centers.
                # First do some checks:
                if target_flux is None and target_number is None:
                    raise ValueError(
                        "Either the target flux density or the target number "
                        "of directions must be specified when regrouping the "
                        "sky model."
                    )
                if target_flux is not None and target_flux <= 0.0:
                    raise ValueError("The target flux density cannot be less than or equal to 0.")
                if target_number is not None and target_number < 1:
                    raise ValueError("The target number of directions cannot be less than 1.")

                # Apply the distance filter (if any), keeping only patches inside the
                # maximum distance
                if calibrator_max_dist_deg is not None:
                    names, distances = self.get_source_distances(
                        source_skymodel.getPatchPositions()
                    )
                    inside_ind = np.where(distances < calibrator_max_dist_deg)
                    calibrator_names = names[inside_ind]
                else:
                    calibrator_names = source_skymodel.getPatchNames()
                all_names = source_skymodel.getPatchNames()
                keep_ind = np.array(
                    [i for i, name in enumerate(all_names) if name in calibrator_names]
                )
                if len(keep_ind) == 0:
                    raise RuntimeError(
                        f"No sources left in the sky model after applying max source "
                        f"distance of {calibrator_max_dist_deg} degrees. There were "
                        f"{len(all_names)} sources in the model before applying the limit."
                    )
                calibrator_names = all_names[keep_ind]  # to ensure order matches that of fluxes
                all_fluxes = source_skymodel.getColValues(
                    "I", aggregate="sum", applyBeam=applyBeam_group
                )
                fluxes = all_fluxes[keep_ind]

                # Check if target flux can be met in at least one direction
                total_flux = np.sum(fluxes)
                if target_flux is not None and total_flux < target_flux:
                    raise RuntimeError(
                        "There is insufficient flux density in the model to meet "
                        "the target flux density. Please check the sky model "
                        f"(in dir_working/skymodels/calibrate_{index}/) for problems, "
                        "or lower the target flux density and/or increase the "
                        "maximum calibrator distance."
                    )

                # Weight the fluxes by source size (larger sources are down weighted)
                sizes = source_skymodel.getPatchSizes(
                    units="arcsec", weight=True, applyBeam=applyBeam_group
                )
                sizes = sizes[keep_ind]
                sizes[sizes < 1.0] = 1.0
                medianSize = np.median(sizes)
                weights = medianSize / sizes
                weights[weights > 1.0] = 1.0
                weights[weights < 0.5] = 0.5
                fluxes *= weights

                # Determine the flux cut to use to select the bright sources (calibrators)
                if target_number is not None:
                    # Set target_flux so that the target_number-brightest calibrators are
                    # kept
                    if target_number >= len(fluxes):
                        target_number = len(fluxes)
                        target_flux_for_number = np.min(fluxes)
                    else:
                        target_flux_for_number = np.sort(fluxes)[-target_number]

                    if target_flux is None:
                        target_flux = target_flux_for_number
                        self.log.info(
                            "Using a target flux density of %.2f Jy for "
                            "grouping to meet the specified target number of "
                            "directions (%i)",
                            target_flux,
                            target_number,
                        )
                    else:
                        if target_flux_for_number > target_flux and target_number < len(fluxes):
                            # Only use the new target flux if the old value might result
                            # in more than target_number of calibrators
                            self.log.info(
                                "Using a target flux density of %.2f Jy for "
                                "grouping (raised from %.2f Jy to ensure that "
                                "the target number of %i directions is not "
                                "exceeded)",
                                target_flux_for_number,
                                target_flux,
                                target_number,
                            )
                            target_flux = target_flux_for_number
                        else:
                            self.log.info(
                                "Using a target flux density of %.2f Jy for grouping", target_flux
                            )
                else:
                    self.log.info(
                        "Using a target flux density of %.2f Jy for grouping", target_flux
                    )

                # Check if target flux can be met for at least one source
                #
                # Note: the weighted fluxes are used here (with larger sources down-weighted)
                if np.max(fluxes) < target_flux:
                    raise RuntimeError(
                        "No sources found that meet the target flux density (after "
                        "down-weighting larger sources by up to a factor of two). Please "
                        f"check the sky model (in dir_working/skymodels/calibrate_{index}/) "
                        "for problems, or lower the target flux density and/or increase "
                        "the maximum calibrator distance."
                    )

                # Tessellate the model
                calibrator_names = calibrator_names[np.where(fluxes >= target_flux)]
                source_skymodel.group("voronoi", patchNames=calibrator_names)

                # Update the patch positions after the tessellation to ensure they match the
                # ones from the meanshift grouping
                source_skymodel.setPatchPositions(patchDict=patch_dict)

                # Match the bright-source sky model to the tessellated one by selecting
                # only the patches that are present in the tessellated model.
                bright_source_skymodel_apparent_sky.select(
                    f"Patch == [{','.join(source_skymodel.getPatchNames())}]"
                )

                # Transfer patches to the true-flux sky model
                lsmtool.utils.transfer_patches(
                    source_skymodel, skymodel_true_sky, patch_dict=patch_dict
                )
                if len(source_skymodel) != len(skymodel_true_sky):
                    # Tessellate the true-sky model using the new patches and update the
                    # positions as done for source_skymodel above
                    skymodel_true_sky.group("voronoi", patchNames=calibrator_names)
                    skymodel_true_sky.setPatchPositions(patchDict=patch_dict)

                # Rename the patches so that the numbering starts at high Dec, high RA
                # and increases as RA and Dec decrease (i.e., from top-left to bottom-right)
                for model in [
                    source_skymodel,
                    skymodel_true_sky,
                    bright_source_skymodel_apparent_sky,
                ]:
                    misc.rename_skymodel_patches(model)

        # For the bright-source true-sky model, duplicate any selections made above to the
        # apparent-sky model
        bright_source_skymodel = skymodel_true_sky.copy()
        source_names = bright_source_skymodel.getColValues("Name").tolist()
        bright_source_names = bright_source_skymodel_apparent_sky.getColValues("Name").tolist()
        matching_ind = []
        for i, sn in enumerate(bright_source_names):
            matching_ind.append(source_names.index(sn))
        bright_source_skymodel.select(np.array(matching_ind))

        # Transfer patches to the bright-source model. At this point, it is now the
        # model of calibrator sources only, so copy and save it and write it out for
        # later use
        if regroup:
            # Transfer from the apparent-flux sky model (regrouped above)
            lsmtool.utils.transfer_patches(
                bright_source_skymodel_apparent_sky, bright_source_skymodel
            )
        else:
            # Transfer from the true-flux sky model
            patch_dict = skymodel_true_sky.getPatchPositions()
            lsmtool.utils.transfer_patches(
                skymodel_true_sky, bright_source_skymodel, patch_dict=patch_dict
            )
        _ensure_skymodel_write_units(bright_source_skymodel)
        bright_source_skymodel.write(self.calibrators_only_skymodel_file, clobber=True)
        self.calibrators_only_skymodel = bright_source_skymodel.copy()

        # Now remove any bright sources that lie outside the imaged area, as they
        # should not be peeled
        if len(self.imaging_sectors) > 0:
            for i, sector in enumerate(self.imaging_sectors):
                sm = bright_source_skymodel.copy()
                sm = sector.filter_skymodel(sm)
                if i == 0:
                    # For first sector, set filtered sky model
                    filtered_skymodel = sm
                else:
                    # For subsequent sectors, concat
                    if len(sm) > 0:
                        filtered_skymodel.concatenate(sm)
            bright_source_skymodel = filtered_skymodel
            if len(bright_source_skymodel) > 0:
                bright_source_skymodel.setPatchPositions()

        # Write sky models to disk for use in calibration, etc.
        calibration_skymodel = skymodel_true_sky
        _ensure_skymodel_write_units(calibration_skymodel)
        calibration_skymodel.write(self.calibration_skymodel_file, clobber=True)
        self.calibration_skymodel = calibration_skymodel
        if len(bright_source_skymodel) > 0:
            _ensure_skymodel_write_units(bright_source_skymodel)
            bright_source_skymodel.write(self.bright_source_skymodel_file, clobber=True)
        self.bright_source_skymodel = bright_source_skymodel

        # Save the final target flux
        self.target_flux = target_flux

    def update_skymodels(
        self,
        index,
        regroup,
        target_flux=None,
        target_number=None,
        calibrator_max_dist_deg=None,
        combine_current_and_initial=False,
    ):
        """
        Updates the source and calibration sky models from the output sector sky model(s)

        Parameters
        ----------
        index : int
            Processing cycle index (counts starting from 1)
        regroup : bool
            Regroup sky model. In almost all cases, regrouping should be done. The exception is
            when using small imaging sectors when the sources in each sector should be
            grouped into a single patch together.
        target_flux : float, optional
            Target flux in Jy for grouping
        target_number : int, optional
            Target number of patches for grouping
        calibrator_max_dist_deg : float, optional
            Maximum distance in degrees from phase center for grouping
        combine_current_and_initial : bool, optional
            If True, combine the initial and current sky models (needed for the final
            calibration in order to include potential outlier sources)
        """
        # Except for the first cycle, use the results of the previous cycle to
        # update the sky models, etc.
        if index == 1:
            # For the first cycle, use either the input sky model, the model
            # generated by the intial imaging operation, or the one requested for download
            #
            # Note: the flags for generating or downloading the sky model are checked
            # and adjusted, if needed, during the reading of the parset
            moc = None  # default to no multi-order coverage map (which is, for now, LoTSS only)
            if self.parset["generate_initial_skymodel"]:
                self.parset["input_skymodel"] = self.full_field_sector.image_skymodel_file_true_sky
                self.parset["apparent_skymodel"] = (
                    self.full_field_sector.image_skymodel_file_apparent_sky
                )
            elif self.parset["download_initial_skymodel"]:
                catalog = self.parset["download_initial_skymodel_server"].lower()
                self.parset["input_skymodel"] = os.path.join(
                    self.working_dir, "skymodels", f"initial_skymodel_{catalog}.txt"
                )
                self.parset["apparent_skymodel"] = None
                skymodel_cone_params = {
                    "ra": self.ra,
                    "dec": self.dec,
                    "radius": self.parset["download_initial_skymodel_radius"],
                }
                download_skymodel(
                    skymodel_cone_params,
                    skymodel_path=self.parset["input_skymodel"],
                    survey=self.parset["download_initial_skymodel_server"],
                    overwrite=self.parset["download_overwrite_skymodel"],
                )
                if catalog == "lotss":
                    moc = os.path.join(self.working_dir, "skymodels", "dr2-moc.moc")
            elif not self.parset["input_skymodel"]:
                # No sky model to process, so just use minimal settings and return
                self.calibrator_patch_names = []
                self.calibrator_fluxes = []
                self.calibrator_positions = []
                self.num_patches = 0
                self.outlier_sectors = []
                self.bright_source_sectors = []
                self.predict_sectors = []
                self.sectors = self.imaging_sectors
                self.nsectors = len(self.sectors)
                return

            # Plot the field overview showing the initial sky-model coverage
            self.log.info("Plotting field overview with initial sky-model coverage...")
            self.plot_overview("initial_field_overview.png", show_initial_coverage=True, moc=moc)

            self.make_skymodels(
                self.parset["input_skymodel"],
                skymodel_apparent_sky=self.parset["apparent_skymodel"],
                regroup=regroup,
                target_flux=target_flux,
                target_number=target_number,
                find_sources=True,
                calibrator_max_dist_deg=calibrator_max_dist_deg,
                index=index,
            )
        else:
            # Use the imaging sector sky models from the previous cycle to update
            # the master sky model
            self.log.info("Updating sky model...")
            sector_skymodels_apparent_sky = [
                sector.image_skymodel_file_apparent_sky for sector in self.imaging_sectors
            ]
            sector_skymodels_true_sky = [
                sector.image_skymodel_file_true_sky for sector in self.imaging_sectors
            ]
            sector_names = [sector.name for sector in self.imaging_sectors]

            # Concatenate the sky models from all sectors, being careful not to duplicate
            # source and patch names
            for i, (sm, sn) in enumerate(zip(sector_skymodels_true_sky, sector_names)):
                if i == 0:
                    skymodel_true_sky = lsmtool.load(str(sm), beamMS=self.beam_ms_filename)
                    if skymodel_true_sky.hasPatches:
                        patchNames = skymodel_true_sky.getColValues("Patch")
                        new_patchNames = np.array([f"{p}_{sn}" for p in patchNames], dtype="U100")
                        skymodel_true_sky.setColValues("Patch", new_patchNames)
                    sourceNames = skymodel_true_sky.getColValues("Name")
                    new_sourceNames = np.array([f"{s}_{sn}" for s in sourceNames], dtype="U100")
                    skymodel_true_sky.setColValues("Name", new_sourceNames)
                else:
                    skymodel2 = lsmtool.load(str(sm))
                    if skymodel2.hasPatches:
                        patchNames = skymodel2.getColValues("Patch")
                        new_patchNames = np.array([f"{p}_{sn}" for p in patchNames], dtype="U100")
                        skymodel2.setColValues("Patch", new_patchNames)
                    sourceNames = skymodel2.getColValues("Name")
                    new_sourceNames = np.array([f"{s}_{sn}" for s in sourceNames], dtype="U100")
                    skymodel2.setColValues("Name", new_sourceNames)
                    table1 = skymodel_true_sky.table.filled()
                    table2 = skymodel2.table.filled()
                    skymodel_true_sky.table = vstack([table1, table2], metadata_conflicts="silent")
            if skymodel_true_sky.hasPatches:
                skymodel_true_sky._updateGroups()
                skymodel_true_sky.setPatchPositions(method="wmean")

            if sector_skymodels_apparent_sky is not None:
                skymodel_apparent_sky = None
                for sm, sn in zip(sector_skymodels_apparent_sky, sector_names):
                    if sm is None:
                        continue
                    skymodel2 = lsmtool.load(str(sm))
                    if len(skymodel2) == 0:
                        continue
                    if skymodel2.hasPatches:
                        patchNames = skymodel2.getColValues("Patch")
                        new_patchNames = np.array([f"{p}_{sn}" for p in patchNames], dtype="U100")
                        skymodel2.setColValues("Patch", new_patchNames)
                    sourceNames = skymodel2.getColValues("Name")
                    new_sourceNames = np.array([f"{s}_{sn}" for s in sourceNames], dtype="U100")
                    skymodel2.setColValues("Name", new_sourceNames)

                    if skymodel_apparent_sky is None:
                        skymodel_apparent_sky = skymodel2
                    else:
                        table1 = skymodel_apparent_sky.table.filled()
                        table2 = skymodel2.table.filled()
                        skymodel_apparent_sky.table = vstack(
                            [table1, table2], metadata_conflicts="silent"
                        )
                if skymodel_apparent_sky is not None and skymodel_apparent_sky.hasPatches:
                    skymodel_apparent_sky._updateGroups()
                    skymodel_apparent_sky.setPatchPositions(method="wmean")
                elif skymodel_apparent_sky is not None:
                    self.log.warning(
                        "Ignoring apparent sky model for cycle %s because it has no patches.",
                        index,
                    )
                    skymodel_apparent_sky = None
            else:
                skymodel_apparent_sky = None

            # Concatenate the starting sky model with the new one. This step needs to be
            # done if, e.g., this is the final cycle and sources outside of imaged areas
            # must be subtracted, since we have to go back to the original input MS files
            # for which no subtraction has been done) or if all sources (and not only the
            # imaged sources) are to be used in calibration
            if combine_current_and_initial or not self.imaged_sources_only:
                # Load starting sky model and regroup to one patch per entry to ensure
                # any existing patches are removed (otherwise they may propagate to
                # the DD calibrator direction determination, leading to unexpected results)
                skymodel_true_sky_start = lsmtool.load(self.parset["input_skymodel"])
                skymodel_true_sky_start.group("every")

                # Remove sources in the starting sky model that lie in regions covered by
                # any of the imaging sectors
                for sector in self.imaging_sectors:
                    skymodel_true_sky_start = sector.filter_skymodel(
                        skymodel_true_sky_start, invert=True
                    )

                # Concatenate by position. Any entries in the initial sky model that match
                # to one or more entires in the new one will be removed. A fairly large
                # matching radius is used to favor entries in the new model over those in
                # the initial one (i.e., ones from the initial model are only included if
                # they are far from any in the new model and thus not likely to be
                # duplicates)
                if skymodel_true_sky_start:
                    matching_radius_deg = 30.0 / 3600.0  # => 30 arcsec
                    if not skymodel_true_sky.hasPatches:
                        skymodel_true_sky.group("single")
                    skymodel_true_sky.concatenate(
                        skymodel_true_sky_start,
                        matchBy="position",
                        radius=matching_radius_deg,
                        keep="from1",
                    )
                    skymodel_true_sky.setPatchPositions()

                    # Force recalculation of the apparent-flux sky model from the new
                    # true-flux one
                    skymodel_apparent_sky = None

            # Use concatenated sky models to make new calibration model (we set find_sources
            # to False to preserve the source patches defined in the image operation by PyBDSF)
            self.make_skymodels(
                skymodel_true_sky,
                skymodel_apparent_sky=skymodel_apparent_sky,
                regroup=regroup,
                find_sources=False,
                target_flux=target_flux,
                target_number=target_number,
                calibrator_max_dist_deg=calibrator_max_dist_deg,
                index=index,
            )

        # Save the number of calibrators and their names, positions, and flux
        # densities (in Jy) for use in the calibration and imaging operations
        patch_names = self.calibrators_only_skymodel.getPatchNames()
        self.calibrator_patch_names = patch_names.tolist() if patch_names is not None else []
        self.calibrator_fluxes = self.calibrators_only_skymodel.getColValues(
            "I", aggregate="sum"
        ).tolist()
        self.calibrator_positions = self.calibrators_only_skymodel.getPatchPositions() or {}
        self.num_patches = len(self.calibrator_patch_names)
        if not self.generate_screens and self.num_patches > 0:
            suffix = "es" if self.num_patches > 1 else ""
            self.log.info("Using %s calibration patch%s", self.num_patches, suffix)

            # Plot an overview of the field for this cycle, showing the calibration facets
            # (patches)
            self.log.info("Plotting field overview with calibration patches...")
            if index == 1 or combine_current_and_initial:
                # Check the sky model bounds, as they may differ from the sector ones
                check_skymodel_bounds = True
            else:
                # Sky model bounds will always match the sector ones
                check_skymodel_bounds = False
            self.plot_overview(
                f"field_overview_{index}.png",
                show_calibration_patches=True,
                check_skymodel_bounds=check_skymodel_bounds,
            )

            # Adjust sector boundaries to avoid known sources and update their sky models.
            self.adjust_sector_boundaries()
            self.log.info("Making sector sky models (for predicting)...")
            for sector in self.imaging_sectors:
                sector.calibration_skymodel = self.calibration_skymodel.copy()
                sector.make_skymodel(index)

            # Make bright-source sectors containing only the bright sources that may be
            # subtracted before imaging. These sectors, like the outlier sectors above, are not
            # imaged
            self.define_bright_source_sectors(index)

            # Make outlier sectors containing any remaining calibration sources (not
            # included in any imaging or bright-source sector sky model). These sectors are
            # not imaged; they are only used in prediction and subtraction
            self.define_outlier_sectors(index)

            # Make predict sectors containing all calibration sources. These sectors are
            # not imaged; they are only used in prediction for direction-independent solves
            self.define_predict_sectors(index)
        else:
            if not self.generate_screens:
                self.log.info("Using 0 calibration patches")
            self.outlier_sectors = []
            self.bright_source_sectors = []
            self.predict_sectors = []

        # Make imaging sector region and vertices files
        for sector in self.imaging_sectors:
            sector.make_vertices_file()
            sector.make_region_file(
                os.path.join(self.working_dir, "regions", f"{sector.name}_region_ds9.reg")
            )

        # Finally, make a list containing all sectors
        self.sectors = (
            self.imaging_sectors
            + self.outlier_sectors
            + self.bright_source_sectors
            + self.predict_sectors
        )
        self.nsectors = len(self.sectors)

    def remove_skymodels(self):
        """
        Remove sky models to minimize memory usage
        """
        self.calibration_skymodel = None
        self.source_skymodel = None
        self.calibrators_only_skymodel = None
        for sector in self.sectors:
            sector.calibration_skymodel = None
            sector.predict_skymodel = None
            sector.field.source_skymodel = None

    def get_source_distances(self, source_dict: Dict[str, List[float]]):
        """
        Returns source distances in degrees from the phase center

        Parameters
        ----------
        source_dict : dict
            Dict of source patch names and coordinates in degrees
            (e.g., {'name': [RA, Dec]})

        Returns
        -------
        names : numpy array
            Array of source names
        distances : numpy array
            Array of distances from the phase center in degrees
        """
        phase_center_coord = SkyCoord(ra=self.ra * u.degree, dec=self.dec * u.degree)
        names = []
        source_ra = []
        source_dec = []
        for name, coord in source_dict.items():
            names.append(name)
            source_ra.append(coord[0])
            source_dec.append(coord[1])
        source_coord = SkyCoord(ra=source_ra * u.degree, dec=source_dec * u.degree)
        separation = phase_center_coord.separation(source_coord)
        distances = [sep.value for sep in separation]
        return np.array(names), np.array(distances)

    def get_calibration_radius(self):
        """
        Returns the radius in degrees that encloses all calibrators
        """
        if not self.calibrator_positions:
            return 0.0
        _, separation = self.get_source_distances(self.calibrator_positions)
        return np.max(separation)

    def define_imaging_sectors(self):
        """
        Defines the imaging sectors
        """
        self.imaging_sectors = []

        # Determine whether we use a user-supplied list of sectors or a grid
        if len(self.parset["imaging_specific"]["sector_center_ra_list"]) > 0:
            # Use user-supplied list
            sector_center_ra_list = self.parset["imaging_specific"]["sector_center_ra_list"]
            sector_center_dec_list = self.parset["imaging_specific"]["sector_center_dec_list"]
            sector_width_ra_deg_list = self.parset["imaging_specific"]["sector_width_ra_deg_list"]
            sector_width_dec_deg_list = self.parset["imaging_specific"]["sector_width_dec_deg_list"]
            n = 1
            for ra, dec, width_ra, width_dec in zip(
                sector_center_ra_list,
                sector_center_dec_list,
                sector_width_ra_deg_list,
                sector_width_dec_deg_list,
            ):
                name = f"sector_{n}"
                self.imaging_sectors.append(Sector(name, ra, dec, width_ra, width_dec, self))
                n += 1
            self.log.info(
                "Using %s user-defined imaging sector%s",
                len(self.imaging_sectors),
                "s" if len(self.imaging_sectors) > 1 else "",
            )
            self.uses_sector_grid = False
        else:
            # Make a regular grid of sectors
            if self.parset["imaging_specific"]["grid_center_ra"] is None:
                image_ra = self.ra
            else:
                image_ra = self.parset["imaging_specific"]["grid_center_ra"]
            if self.parset["imaging_specific"]["grid_center_dec"] is None:
                image_dec = self.dec
            else:
                image_dec = self.parset["imaging_specific"]["grid_center_dec"]
            if self.parset["imaging_specific"]["grid_width_ra_deg"] is None:
                image_width_ra = self.fwhm_ra_deg * 1.7
            else:
                image_width_ra = self.parset["imaging_specific"]["grid_width_ra_deg"]
            if self.parset["imaging_specific"]["grid_width_dec_deg"] is None:
                image_width_dec = self.fwhm_dec_deg * 1.7
            else:
                image_width_dec = self.parset["imaging_specific"]["grid_width_dec_deg"]

            nsectors_ra = self.parset["imaging_specific"]["grid_nsectors_ra"]
            if nsectors_ra == 0:
                # Force a single sector
                nsectors_ra = 1
                nsectors_dec = 1
            else:
                nsectors_dec = int(np.ceil(image_width_dec / (image_width_ra / nsectors_ra)))

            if nsectors_ra == 1 and nsectors_dec == 1:
                # Make a single sector
                nsectors_dec = 1
                width_ra = image_width_ra
                width_dec = image_width_dec
                center_x, center_y = self.wcs.wcs_world2pix(
                    [image_ra], [image_dec], misc.WCS_ORIGIN
                )
                x = np.array([center_x])
                y = np.array([center_y])
            else:
                # Make the grid
                width_ra = image_width_ra / nsectors_ra
                width_dec = image_width_dec / nsectors_dec
                width_x = width_ra / abs(self.wcs.wcs.cdelt[0])
                width_y = width_dec / abs(self.wcs.wcs.cdelt[1])
                center_x, center_y = self.wcs.wcs_world2pix(
                    [image_ra], [image_dec], misc.WCS_ORIGIN
                )
                min_x = center_x - width_x / 2.0 * (nsectors_ra - 1)
                max_x = center_x + width_x / 2.0 * (nsectors_ra - 1)
                min_y = center_y - width_y / 2.0 * (nsectors_dec - 1)
                max_y = center_y + width_y / 2.0 * (nsectors_dec - 1)
                x = np.linspace(min_x, max_x, nsectors_ra)
                y = np.linspace(min_y, max_y, nsectors_dec)
                x, y = np.meshgrid(x, y)

            # Initialize the sectors in the grid
            n = 1
            for i in range(nsectors_ra):
                for j in range(nsectors_dec):
                    if (
                        self.parset["imaging_specific"]["skip_corner_sectors"]
                        and i in [0, nsectors_ra - 1]
                        and j in [0, nsectors_dec - 1]
                        and nsectors_ra > 2
                        and nsectors_dec > 2
                    ):
                        continue
                    name = f"sector_{n}"
                    ra, dec = self.wcs.wcs_pix2world(x[j, i], y[j, i], misc.WCS_ORIGIN)
                    self.imaging_sectors.append(
                        Sector(name, ra.item(), dec.item(), width_ra, width_dec, self)
                    )
                    n += 1
            if len(self.imaging_sectors) == 1:
                self.log.info("Using 1 imaging sector")
            else:
                self.log.info(
                    "Using %i imaging sectors (%s in RA, %s in Dec)",
                    len(self.imaging_sectors),
                    nsectors_ra,
                    nsectors_dec,
                )
            self.uses_sector_grid = True

        self.define_sector_bounds()

    def define_sector_bounds(self):
        """
        Compute bounding box for all imaging sectors and store as a
        a semi-colon-separated list of [maxRA; minDec; minRA; maxDec] (we use semi-
        colons as otherwise the workflow parset parser will split the list). Also
        store the midpoint as [midRA; midDec].
        Note: this is just once, rather than each time the sector borders are
        adjusted, so that the image sizes do not change with cycle (so
        mask images from previous cycles may be used)
        """
        all_sectors = MultiPolygon([sector.poly_padded for sector in self.imaging_sectors])
        self.sector_bounds_xy = all_sectors.bounds
        max_ra, min_dec = self.wcs.wcs_pix2world(
            self.sector_bounds_xy[0], self.sector_bounds_xy[1], misc.WCS_ORIGIN
        )
        min_ra, max_dec = self.wcs.wcs_pix2world(
            self.sector_bounds_xy[2], self.sector_bounds_xy[3], misc.WCS_ORIGIN
        )
        mid_ra, mid_dec = self.wcs.wcs_pix2world(
            (self.sector_bounds_xy[0] + self.sector_bounds_xy[2]) / 2.0,
            (self.sector_bounds_xy[1] + self.sector_bounds_xy[3]) / 2.0,
            misc.WCS_ORIGIN,
        )
        self.sector_bounds_width_ra = abs(
            (self.sector_bounds_xy[0] - self.sector_bounds_xy[2]) * self.wcs.wcs.cdelt[0]
        )
        self.sector_bounds_width_dec = abs(
            (self.sector_bounds_xy[3] - self.sector_bounds_xy[1]) * self.wcs.wcs.cdelt[1]
        )
        self.sector_bounds_mid_ra = mid_ra.item()
        self.sector_bounds_mid_dec = mid_dec.item()
        self.sector_bounds_deg = f"[{max_ra:.6f};{min_dec:.6f};{min_ra:.6f};{max_dec:.6f}]"
        self.sector_bounds_mid_deg = f"[{mid_ra:.6f};{mid_dec:.6f}]"

    def define_outlier_sectors(self, index):
        """
        Defines the outlier sectors

        Note: these sectors are used only in prediction of the outlier sources

        Parameters
        ----------
        index : int
            Processing cycle index
        """
        self.outlier_sectors = []
        if self.peel_outliers:
            outlier_skymodel = self.make_outlier_skymodel()
            nsources = len(outlier_skymodel)
            if nsources > 0:
                # To allow effecient parallelization, choose the number of sectors to
                # be no more than the maximum number of nodes, but don't allow fewer
                # than ~ 1000 sources per sector if possible
                nsectors = max(
                    min(
                        self.parset["cluster_specific"]["max_nodes"],
                        round(nsources / 1000),
                    ),
                    1,
                )
                for i in range(nsectors):
                    outlier_sector = Sector(f"outlier_{i + 1}", self.ra, self.dec, 1.0, 1.0, self)
                    outlier_sector.is_outlier = True
                    outlier_sector.predict_skymodel = outlier_skymodel.copy()
                    startind = i * int(nsources / nsectors)
                    if i == nsectors - 1:
                        endind = nsources
                    else:
                        endind = startind + int(nsources / nsectors)
                    outlier_sector.predict_skymodel.select(np.array(list(range(startind, endind))))
                    outlier_sector.make_skymodel(index)
                    self.outlier_sectors.append(outlier_sector)

    def define_bright_source_sectors(self, index):
        """
        Defines the bright source sectors

        Note: these sectors are used only in prediction of the bright sources

        Parameters
        ----------
        index : int
            Processing cycle index
        """
        self.bright_source_sectors = []
        if self.peel_bright_sources:
            nsources = len(self.bright_source_skymodel)
            if nsources > 0:
                # To allow effecient parallelization, choose the number of sectors to
                # be no more than the maximum number of nodes, but don't allow fewer
                # than ~ 1000 sources per sector if possible
                nsectors = max(
                    min(
                        self.parset["cluster_specific"]["max_nodes"],
                        round(nsources / 1000),
                    ),
                    1,
                )
                for i in range(nsectors):
                    bright_source_sector = Sector(
                        f"bright_source_{i + 1}", self.ra, self.dec, 1.0, 1.0, self
                    )
                    bright_source_sector.is_bright_source = True
                    bright_source_sector.predict_skymodel = self.bright_source_skymodel.copy()
                    startind = i * int(nsources / nsectors)
                    if i == nsectors - 1:
                        endind = nsources
                    else:
                        endind = startind + int(nsources / nsectors)
                    bright_source_sector.predict_skymodel.select(
                        np.array(list(range(startind, endind)))
                    )
                    bright_source_sector.make_skymodel(index)
                    self.bright_source_sectors.append(bright_source_sector)

    def define_predict_sectors(self, index):
        """
        Defines the predict sectors

        Note: these sectors are used only in prediction of all sources for direction-
        independent solves

        Parameters
        ----------
        index : int
            Processing cycle index
        """
        self.predict_sectors = []
        predict_skymodel = self.calibration_skymodel
        nsources = len(predict_skymodel)
        if nsources > 0:
            # To allow effecient parallelization, choose the number of sectors to be no
            # more than the maximum number of nodes, but don't allow fewer than ~ 1000
            # sources per sector if possible
            nnodes = max(
                min(
                    self.parset["cluster_specific"]["max_nodes"],
                    round(nsources / 1000),
                ),
                1,
            )
            for i in range(nnodes):
                predict_sector = Sector(f"predict_{i + 1}", self.ra, self.dec, 1.0, 1.0, self)
                predict_sector.is_predict = True
                predict_sector.predict_skymodel = predict_skymodel.copy()
                startind = i * int(nsources / nnodes)
                if i == nnodes - 1:
                    endind = nsources
                else:
                    endind = startind + int(nsources / nnodes)
                predict_sector.predict_skymodel.select(np.array(list(range(startind, endind))))
                predict_sector.make_skymodel(index)
                self.predict_sectors.append(predict_sector)

    def define_full_field_sector(self, radius=None):
        """
        Defines the full-field imaging sector, used for generation of the initial
        sky model

        Parameters
        ----------
        radius : float, optional
            Radius in degrees of region to image. If None, an area corresponding
            to 2*FWHM is used
        """
        if radius is None:
            width_ra = self.fwhm_ra_deg * 2
            width_dec = self.fwhm_dec_deg * 2
        else:
            width_ra = radius * 2
            width_dec = radius * 2
        self.full_field_sector = Sector("full_field", self.ra, self.dec, width_ra, width_dec, self)

        # Make sector region and vertices files
        self.full_field_sector.make_vertices_file()
        self.full_field_sector.make_region_file(
            os.path.join(
                self.working_dir, "regions", f"{self.full_field_sector.name}_region_ds9.reg"
            )
        )

    def define_normalize_sector(self):
        """
        Defines the flux-scale normalization imaging sector, used for normalization of
        the overall flux scale
        """
        # Use the imaging sector with the largest area for the analysis
        if not self.imaging_sectors:
            self.normalize_sector = None
        else:
            sector_sizes = [sector.width_ra * sector.width_dec for sector in self.imaging_sectors]
            sector = self.imaging_sectors[np.argmax(sector_sizes)]
            sector.log, sector_log = None, sector.log  # deepcopy cannot copy the log object
            normalize_sector = copy.deepcopy(sector)
            sector.log = sector_log
            normalize_sector.log = logging.getLogger(f"rapthor:{sector.name}")

        self.normalize_sector = normalize_sector

    def find_intersecting_sources(self):
        """
        Finds sources that intersect with the intial sector boundaries

        Returns
        -------
        intersecting_source_polys: list of Polygons
            List of source polygons that intersect one or more sector boundaries
        """
        idx = rtree.index.Index()
        skymodel = self.source_skymodel
        ra, dec = skymodel.getPatchPositions(asArray=True)
        x, y = self.wcs.wcs_world2pix(ra, dec, misc.WCS_ORIGIN)
        sizes = skymodel.getPatchSizes(units="degree")
        minsize = 1  # minimum allowed source size in pixels
        sizes = [max(minsize, s / 2.0 / self.wcs_pixel_scale) for s in sizes]  # radii in pixels

        for i, (xs, ys, ss) in enumerate(zip(x, y, sizes)):
            xmin = xs - ss
            xmax = xs + ss
            ymin = ys - ss
            ymax = ys + ss
            idx.insert(i, (xmin, ymin, xmax, ymax))

        # For each sector side, query the index to find any intersections
        intersecting_ind = []
        buffer = 2  # how many pixels away from each side to check
        for sector in self.imaging_sectors:
            xmin, ymin, xmax, ymax = sector.initial_poly.bounds
            side1 = (xmin - buffer, ymin, xmin + buffer, ymax)
            intersecting_ind.extend(list(idx.intersection(side1)))
            side2 = (xmax - buffer, ymin, xmax + buffer, ymax)
            intersecting_ind.extend(list(idx.intersection(side2)))
            side3 = (xmin, ymin - buffer, xmax, ymin + buffer)
            intersecting_ind.extend(list(idx.intersection(side3)))
            side4 = (xmin, ymax - buffer, xmax, ymax + buffer)
            intersecting_ind.extend(list(idx.intersection(side4)))

        # Make polygons for intersecting sources, with a size = 1.5 * radius of source
        if len(intersecting_ind) > 0:
            xfilt = np.array(x)[(np.array(intersecting_ind),)]
            yfilt = np.array(y)[(np.array(intersecting_ind),)]
            sfilt = np.array(sizes)[(np.array(intersecting_ind),)]
            intersecting_source_polys = [
                Point(xp, yp).buffer(sp * 1.5) for xp, yp, sp in zip(xfilt, yfilt, sfilt)
            ]
        else:
            intersecting_source_polys = []
        return intersecting_source_polys

    def adjust_sector_boundaries(self):
        """
        Adjusts the imaging sector boundaries for overlaping sources

        Note: this adjustment is only done when there are multiple sectors in a
        grid, since its purpose is to ensure that sources don't get split
        between two neighboring sectors
        """
        if len(self.imaging_sectors) > 1 and self.uses_sector_grid:
            self.log.info("Adusting sector boundaries to avoid sources...")
            intersecting_source_polys = self.find_intersecting_sources()
            for sector in self.imaging_sectors:
                # Make sure all sectors start from their initial polygons
                sector.poly = sector.initial_poly
            for sector in self.imaging_sectors:
                # Adjust boundaries for intersection with sources
                for p2 in intersecting_source_polys:
                    poly_bkup = sector.poly
                    if sector.poly.contains(p2.centroid):
                        # If point is inside, union the sector poly with the source one
                        sector.poly = sector.poly.union(p2)
                    else:
                        # If centroid of point is outside, difference the sector poly with
                        # the source one
                        sector.poly = sector.poly.difference(p2)
                    if type(sector.poly) is not Polygon:
                        # use backup
                        sector.poly = poly_bkup

    def make_outlier_skymodel(self, threshold_ratio=0.001, threshold_jy=0.1):
        """
        Make a sky model of any outlier calibration sources, not included in any imaging sector

        Thresholds can be used to avoid unnecessary processing in cases where the total flux
        density of the outlier sky model is negligable (either relative to that in the imaged
        regions or in absolute terms). Note that outlier sources will be considered for processing
        when either threshold is met.

        Parameters
        ----------
        threshold_ratio : float, optional
            The threshold of the ratio of the total flux in outlier sources relative to the total
            flux in imaged sources, above which outlier sources will be considered
        threshold_jy : float, optional
            The threshold (in Jy) of the total flux density of all outlier sources, above which
            outlier sources will be considered

        Returns
        -------
        outlier_skymodel: LSMTool sky model object
            Sky model of the outlier sources
        """
        all_source_names = self.calibration_skymodel.getColValues("Name").tolist()
        sector_flux_jy = 0
        sector_source_names = []
        for sector in self.imaging_sectors:
            skymodel = lsmtool.load(str(sector.predict_skymodel_file))
            sector_flux_jy += np.sum(skymodel.getColValues("I", units="Jy"))
            sector_source_names.extend(skymodel.getColValues("Name").tolist())
        if self.peel_bright_sources:
            # The bright sources were removed from the sector predict sky models, so
            # add them to the list
            sector_source_names.extend(self.bright_source_skymodel.getColValues("Name").tolist())
            sector_flux_jy += np.sum(self.bright_source_skymodel.getColValues("I", units="Jy"))

        outlier_ind = np.array(
            [all_source_names.index(sn) for sn in all_source_names if sn not in sector_source_names]
        )
        outlier_skymodel = self.calibration_skymodel.copy()
        outlier_skymodel.select(outlier_ind, force=True)
        outlier_flux_jy = np.sum(outlier_skymodel.getColValues("I", units="Jy"))
        if (
            len(outlier_skymodel)
            and outlier_flux_jy / sector_flux_jy < threshold_ratio
            and outlier_flux_jy < threshold_jy
        ):
            # Thresholds not met, so remove all sources from the sky model
            outlier_skymodel.select(np.array([]), force=True)

        return outlier_skymodel

    def makeWCS(self):
        """
        Makes simple WCS object
        """
        self.wcs_pixel_scale = misc.WCS_PIXEL_SCALE
        self.wcs = make_wcs(self.ra, self.dec, self.wcs_pixel_scale)

    def fulljones_h5parm_is_supplied(self):
        """
        Return whether the full-Jones h5parm is the one supplied in the parset.

        A supplied file is applied in every cycle until a full_jones solve
        replaces it, wherever it is stored: a file from an earlier run's
        ``calibrate_di_<cycle>`` directory does not belong to that cycle of this
        run. A full_jones solve records the cycle of its own product, also when
        its finalizer runs again on a restart.
        """
        return (
            self.fulljones_h5parm_filename is not None
            and self.fulljones_h5parm_filename == self.parset.get("input_fulljones_h5parm")
            and getattr(self, "fulljones_h5parm_cycle_number", None) is None
        )

    def solution_cycle_number(self, filepath, cycle_attr, *, include_di_calibration=False):
        """
        Return the calibration cycle recorded on the field or encoded in a solution path.

        The cycle attributes are set when Rapthor creates solution files during a
        run. Paths are parsed as a fallback for existing solution records that
        predate the explicit cycle attributes.
        """
        cycle_number = getattr(self, cycle_attr, None)
        if cycle_number is not None:
            return int(cycle_number)

        pattern = (
            r"(?:^|[/\\])calibrate(?:_di)?_(\d+)(?:[/\\]|$)"
            if include_di_calibration
            else r"(?:^|[/\\])calibrate_(\d+)(?:[/\\]|$)"
        )
        match = re.search(pattern, str(filepath))
        if match:
            return int(match.group(1))
        return None

    def _scan_h5parm(self, filename, derive_solution_timesteps=False):
        """
        Check the structure of a solution h5parm.

        Returns True when the file holds amplitude solutions alongside the
        required phase solutions, for either the sol000 or the coefficients000
        (screen) layout.

        Parameters
        ----------
        filename : str
            Filename of h5parm file to scan.
        derive_solution_timesteps : bool
            If True, attempt to derive the solution time steps from the
            solutions. These time steps are stored in the same attributes set
            by the calibration strategy. If this parameter is False or the
            steps cannot be derived, the existing values of these attributes are
            not altered.

        For full-Jones solutions, the actual (time in s, frequency in Hz)
        spacing of the phase solutions is always recorded in
        ``fulljones_solution_spacing``, with None for a missing axis or a
        single solution, since the calibration averaging must fit the grid of
        supplied solutions.
        """
        filename = str(filename)

        def get_timestep(soltab):
            if soltab.time.size > 1:
                return np.min(soltab.time[1:] - soltab.time[:-1])
            else:
                return None

        def get_freqstep(soltab):
            if "freq" in soltab.getAxesNames() and soltab.freq.size > 1:
                return np.min(soltab.freq[1:] - soltab.freq[:-1])
            else:
                return None

        with h5parm(filename) as solutions:
            if "coefficients000" in solutions.getSolsetNames():
                solset = solutions.getSolset("coefficients000")
                if "phase_coefficients" not in solset.getSoltabNames():
                    raise ValueError(
                        f"The screen solutions file {filename!r} must "
                        "have a phase_coefficients soltab."
                    )
                if derive_solution_timesteps:
                    self.fast_timestep_sec = (
                        get_timestep(solset.getSoltab("phase_coefficients"))
                        or self.fast_timestep_sec
                    )
                if "amplitude1_coefficients" in solset.getSoltabNames():
                    if derive_solution_timesteps:
                        self.slow_timestep_sec = (
                            get_timestep(solset.getSoltab("amplitude1_coefficients"))
                            or self.slow_timestep_sec
                        )
                    return True
                else:
                    return False
            if "sol000" in solutions.getSolsetNames():
                solset = solutions.getSolset("sol000")
                if "phase000" not in solset.getSoltabNames():
                    raise ValueError(
                        f"The solutions file {filename!r} must have a phase000 soltab."
                    )
                phase_soltab = solset.getSoltab("phase000")
                is_fulljones = "pol" in phase_soltab.axesNames and phase_soltab.pol.size == 4
                if is_fulljones:
                    self.fulljones_solution_spacing = (
                        get_timestep(phase_soltab),
                        get_freqstep(phase_soltab),
                    )
                if derive_solution_timesteps:
                    if is_fulljones:
                        self.fulljones_timestep_sec = (
                            get_timestep(phase_soltab) or self.fulljones_timestep_sec
                        )
                    else:
                        self.fast_timestep_sec = (
                            get_timestep(phase_soltab) or self.fast_timestep_sec
                        )
                if "amplitude000" in solset.getSoltabNames():
                    if derive_solution_timesteps and not is_fulljones:
                        self.slow_timestep_sec = (
                            get_timestep(solset.getSoltab("amplitude000")) or self.slow_timestep_sec
                        )
                    return True
                else:
                    if is_fulljones:
                        raise ValueError(
                            f"The full-Jones solution file {filename!r} must have"
                            "both a phase000 soltab and an amplitude000 soltab."
                        )
                    return False
            raise ValueError(
                f"The solutions file {filename!r} must have the solutions "
                "stored in the sol000 or coefficients000 solset."
            )

    def scan_h5parms(self, derive_solution_timesteps=False):
        """
        Scans the calibration h5parms

        The basic structure is checked for correctness and for the presence of
        amplitude solutions (which may require different processing steps).

        The DD and DI products are scanned separately: ``dd_apply_amplitudes``
        and ``di_apply_amplitudes`` describe their own files, while
        ``apply_amplitudes`` describes ``h5parm_filename``, which points at the
        most recent product (or the parset-supplied h5parm).

        Parameters
        ----------
        derive_solution_timesteps : bool
            If True, attempt to derive the solution time steps from the
            solutions in ``h5parm_filename`` and ``fulljones_h5parm_filename``.
            The solution spacing of ``fulljones_h5parm_filename`` is recorded
            in ``fulljones_solution_spacing`` either way.
        """
        self.dd_apply_amplitudes = False
        self.di_apply_amplitudes = False
        scanned = {}

        def scan_h5parm(filename, derive_solution_timesteps=False):
            if filename not in scanned:
                scanned[filename] = self._scan_h5parm(
                    filename, derive_solution_timesteps=derive_solution_timesteps
                )
            return scanned[filename]

        if self.h5parm_filename is not None:
            self.apply_amplitudes = scan_h5parm(self.h5parm_filename, derive_solution_timesteps)
        else:
            self.apply_amplitudes = False

        if self.dd_h5parm_filename is not None:
            self.dd_apply_amplitudes = scan_h5parm(self.dd_h5parm_filename)
        elif self.h5parm_filename is not None and self.di_h5parm_filename is None:
            # A supplied h5parm without DI or DD ownership is applied as the DD
            # product (legacy single-file state).
            self.dd_apply_amplitudes = self.apply_amplitudes

        if self.di_h5parm_filename is not None:
            self.di_apply_amplitudes = scan_h5parm(self.di_h5parm_filename)

        if self.fulljones_h5parm_filename is not None:
            self.apply_fulljones = scan_h5parm(
                self.fulljones_h5parm_filename, derive_solution_timesteps
            )
        else:
            self.apply_fulljones = False
            self.fulljones_solution_spacing = None

    def check_selfcal_progress(self):
        """
        Checks whether selfcal has converged or diverged by comparing the current
        image noise to that of the previous cycle. A check is also done on the
        absolute value of the noise.

        Convergence is determined by comparing the noise and dynamic range ratios
        to self.convergence_ratio, which is the minimum ratio of the current noise
        to the previous noise above which selfcal is considered to have
        converged (must be in the range 0.5 -- 2). E.g., self.convergence_ratio
        = 0.95 means that the image noise must decrease by ~ 5% or more from the
        previous cycle for selfcal to be considered as not yet converged. The same
        is true for the dynamic range but reversed (the dynamic range must increase
        by ~ 5% or more from the previous cycle for selfcal to be considered as
        not yet converged).

        Divergence is determined by comparing the noise ratio to
        self.divergence_ratio, which is the minimum ratio of the current noise
        to the previous noise above which selfcal is considered to have diverged
        (must be >= 1). E.g., divergence_ratio = 1.1 means that, if image noise
        worsens by ~ 10% or more from the previous cycle, selfcal is considered
        to have diverged.

        Failure is determined by comparing the absolute value of the noise in
        the current cycle with the theoretical noise. If the ratio of the current
        median noise to the theoretical one is greater than failure_ratio, selfcal
        is considered to have failed.

        Returns
        -------
        selfcal_state : namedtuple
            The selfcal state, with the following elements:
                selfcal_state.converged - True if selfcal has converged in all
                                          sectors
                selfcal_state.diverged - True if selfcal has diverged in one or
                                         more sectors
                selfcal_state.failed - True if selfcal has failed in one or
                                       more sectors
        """
        convergence_ratio = self.convergence_ratio
        divergence_ratio = self.divergence_ratio
        failure_ratio = self.failure_ratio
        SelfcalState = namedtuple("SelfcalState", ["converged", "diverged", "failed"])

        # Check that convergence and divergence limits are sensible
        if convergence_ratio > 2.0:
            self.log.warning(
                "The convergence ratio is set to %.2f but must be <= 2. Using 2.0 instead",
                convergence_ratio,
            )
            convergence_ratio = 2.0
        if convergence_ratio < 0.5:
            self.log.warning(
                "The convergence ratio is set to %.2f but must be >= 0.5. Using 0.5 instead",
                convergence_ratio,
            )
            convergence_ratio = 0.5
        if divergence_ratio < 1.0:
            self.log.warning(
                "The divergence ratio is set to %.2f but must be >= 1. Using 1.0 instead",
                divergence_ratio,
            )
            divergence_ratio = 1.0
        if failure_ratio < 1.0:
            self.log.warning(
                "The failure ratio is set to %.2f but must be >= 1. Using 1.0 instead",
                failure_ratio,
            )
            failure_ratio = 1.0

        if (
            not hasattr(self, "imaging_sectors")
            or not self.imaging_sectors
            or len(self.imaging_sectors[0].diagnostics) <= 1
        ):
            # Either no imaging sectors or no previous cycle, so report not yet
            # converged, diverged, or failed
            return SelfcalState(False, False, False)

        # Get noise, dynamic range, and number of sources from previous and current
        # images of each sector
        converged = []
        diverged = []
        failed = []
        for sector in self.imaging_sectors:
            rmspre = sector.diagnostics[-2]["median_rms_flat_noise"]
            rmspost = sector.diagnostics[-1]["median_rms_flat_noise"]
            rmsideal = sector.diagnostics[-1]["theoretical_rms"]
            # Compare the noise relative to the theoretical noise, which changes when
            # the cycles image different data, such as one of every few channels
            rmsideal_pre = sector.diagnostics[-2].get("theoretical_rms", 0.0)
            if rmsideal > 0 and rmsideal_pre > 0:
                rmspre *= rmsideal / rmsideal_pre
            if rmspre > 0:
                rms_unconverged = rmspost / rmspre < convergence_ratio
                rms_diverged = rmspost / rmspre > divergence_ratio
                self.log.info(
                    "Ratio of current median image noise (non-PB-corrected) to previous image "
                    "noise for %s = %.2f",
                    sector.name,
                    rmspost / rmspre,
                )
            else:
                rms_unconverged = True
                rms_diverged = False
                self.log.warning(
                    "Median image noise found in the previous cycle is 0 "
                    "for %s. Skipping noise convergence check...",
                    sector.name,
                )
            self.log.info(
                "Ratio of current median image noise (non-PB-corrected) to expected "
                "image noise for %s = %.2f",
                sector.name,
                rmspost / rmsideal,
            )

            dynrpre = sector.diagnostics[-2]["dynamic_range_global_flat_noise"]
            dynrpost = sector.diagnostics[-1]["dynamic_range_global_flat_noise"]
            if dynrpre > 0:
                dynr_unconverged = dynrpost / dynrpre > 1 / convergence_ratio
                self.log.info(
                    "Ratio of current image dynamic range (non-PB-corrected) to previous image "
                    "dynamic range for %s = %.2f",
                    sector.name,
                    dynrpost / dynrpre,
                )
            else:
                dynr_unconverged = True
                self.log.warning(
                    "Image dynamic range found in the previous cycle is 0 "
                    "for %s. Skipping dynamic range convergence check...",
                    sector.name,
                )

            nsrcpre = sector.diagnostics[-2]["nsources"]
            nsrcpost = sector.diagnostics[-1]["nsources"]
            if nsrcpre > 0:
                nsrc_unconverged = nsrcpost / nsrcpre > 1 / convergence_ratio
                self.log.info(
                    "Ratio of current number of sources to previous number "
                    "of sources for %s = %.2f",
                    sector.name,
                    nsrcpost / nsrcpre,
                )
            else:
                nsrc_unconverged = True
                self.log.warning(
                    "No sources were found in the previous cycle "
                    "for %s. Skipping source number convergence check...",
                    sector.name,
                )
            if rms_unconverged or dynr_unconverged or nsrc_unconverged:
                # Report not converged (and not diverged)
                converged.append(False)
                diverged.append(False)
            elif rms_diverged:
                # Report diverged (and not converged)
                converged.append(False)
                diverged.append(True)
            else:
                # Report converged (and not diverged)
                converged.append(True)
                diverged.append(False)
            if rmspost > failure_ratio * rmsideal:
                failed.append(True)
            else:
                failed.append(False)

        if any(failed):
            # Report failed
            return SelfcalState(False, False, True)
        elif any(diverged):
            # Report diverged
            return SelfcalState(False, True, False)
        elif all(converged):
            # Report converged
            return SelfcalState(True, False, False)
        else:
            # Report not converged, not diverged, and not failed
            return SelfcalState(False, False, False)

    def update(self, step_dict, index, final_cycle_number=0):
        """
        Updates parameters, sky models, etc. for current cycle

        Parameters
        ----------
        step_dict : dict
            Dict of parameter values for given processing cycle
        index : int
            Index of processing cycle (counting starts from 1)
        final_cycle_number : int, optional
            Index of final processing cycle (counting starts from 1; 0 indicates a non-final cycle)
        """
        # If this is set as the initial final pass, set some peeling/calibration options to
        # the defaults
        if final_cycle_number == 1:
            self.imaged_sources_only = False

        # Resolve before applying the step: an omitted or empty strategy in an
        # image-only cycle must not overwrite the last calibration's strategy.
        self.set_calibration_strategy(step_dict)
        cycle_parameters = {**step_dict, "calibration_strategy": self.calibration_strategy}
        self.__dict__.update(cycle_parameters)
        for sector in self.imaging_sectors:
            sector.__dict__.update(cycle_parameters)

        if self.do_calibrate:
            self.log.info(
                "Calibration strategy for cycle %i (%s): %s",
                index,
                "default" if self._calibration_strategy_defaulted else "from the strategy",
                self.calibration_strategy,
            )

        # Update the sky models
        if index == 1:
            # For the intial cycle, set the regrouping flag if explicity set in the
            # parset (for later cycles, the flag is set directly in the strategy)
            step_dict["regroup_model"] = self.parset["regroup_input_skymodel"]
        if step_dict["regroup_model"] and not self.parset["facet_layout"]:
            # If regrouping is to be done without a facet layout being specified, we
            # adjust the target flux used for calibrator selection by the ratio of
            # (LOFAR / true) fluxes determined in the image operation of the previous
            # selfcal cycle. This adjustment is only done if the fractional change is
            # significant (as measured by the standard deviation in the ratio) and if
            # flux normalization was not done in the imaging (since, if normalization
            # was done, no adjustment should be needed)
            target_flux = step_dict["target_flux"]
            target_number = step_dict["max_directions"]
            calibrator_max_dist_deg = step_dict["max_distance"]
            if self.lofar_to_true_flux_ratio <= 0:
                self.lofar_to_true_flux_ratio = 1.0  # disable adjustment
            if self.lofar_to_true_flux_ratio <= 1:
                fractional_change = 1 / self.lofar_to_true_flux_ratio - 1
            else:
                fractional_change = self.lofar_to_true_flux_ratio - 1
            if (
                target_flux is not None
                and fractional_change > self.lofar_to_true_flux_std
                and not self.apply_normalizations
            ):
                target_flux *= self.lofar_to_true_flux_ratio
                self.log.info(
                    "Adjusting the target flux for calibrator selection "
                    "from %.2f Jy to %.2f Jy to account for the offset found "
                    "in the global flux scale",
                    step_dict["target_flux"],
                    target_flux,
                )
        else:
            target_flux = None
            target_number = None
            calibrator_max_dist_deg = None

        self.update_skymodels(
            index,
            step_dict["regroup_model"],
            target_flux=target_flux,
            target_number=target_number,
            calibrator_max_dist_deg=calibrator_max_dist_deg,
            combine_current_and_initial=(final_cycle_number == 1),
        )
        self.remove_skymodels()  # clean up sky models to reduce memory usage

        # Check whether any sources need to be peeled
        nr_outlier_sectors = len(self.outlier_sectors)
        nr_imaging_sectors = len(self.imaging_sectors)
        nr_bright_source_sectors = len(self.bright_source_sectors)
        if nr_bright_source_sectors == 0:
            self.peel_bright_sources = False
        if nr_outlier_sectors == 0:
            self.peel_outliers = False
            self.imaged_sources_only = True  # No outliers means all sources are imaged

        # Determine whether the main predict operation is needed or not (note:
        # this does not apply to direction-independent or non-calibrator predict
        # operations). It's needed when:
        # - there are two or more imaging sectors
        # - there are one or more outlier sectors (whether or not the outliers will
        #   be peeled for calibration, which is set by self.peel_outliers, they must
        #   still be predicted since they lie outside of the imaged areas)
        # - bright sources will be peeled, set by self.peel_bright_sources
        # - reweighting is to be done (since datasets with all sources subtracted are
        #   needed for this)
        if (
            nr_imaging_sectors > 1
            or nr_outlier_sectors > 0
            or self.peel_bright_sources
            or self.reweight
        ):
            self.do_predict = True
        else:
            self.do_predict = False

        # check whether images are to be compressed
        self.compress_images = (
            self.compress_final_images if final_cycle_number > 0 else self.compress_selfcal_images
        )

    def set_calibration_strategy(self, step_dict=None):
        """
        Sets the calibration strategy for the current cycle.

        A missing, None or empty calibration_strategy uses the default DD
        sequence in a calibrating cycle. Without calibration, it preserves the
        previous strategy for imaging. An explicit strategy overrides either
        behavior.

        Parameters
        ----------
        step_dict : dict, optional
            Strategy parameters of the current cycle. If None, the strategy is
            resolved from the attributes already set on the field
        """
        if step_dict is None:
            requested = self.calibration_strategy
        else:
            requested = step_dict.get("calibration_strategy")
            if not step_dict.get("do_calibrate") and not requested and self.calibration_strategy:
                # Image-only cycle: keep the last calibration's strategy
                return
        self._calibration_strategy_defaulted = not bool(requested)
        self.calibration_strategy = requested or default_calibration_strategy()

    def get_matplotlib_patch(self, wcs=None):
        """
        Returns a matplotlib patch for the field primary-beam FOV polygon

        Parameters
        ----------
        wcs : WCS object, optional
            WCS object defining (RA, Dec) <-> (x, y) transformation. If not given,
            the field's transformation is used

        Returns
        -------
        patch : matplotlib patch object
            The patch for the field polygon
        """
        if wcs is None:
            wcs = self.wcs
            wcs_pixel_scale = self.wcs_pixel_scale  # degrees/pixel
        else:
            # Take the scale (in degrees/pixel) as the average of those of the
            # two axes
            wcs_pixel_scale = (
                wcs.proj_plane_pixel_scales()[0].value + wcs.proj_plane_pixel_scales()[1].value
            ) / 2
        xy_pixel = wcs.wcs_world2pix(self.ra, self.dec, misc.WCS_ORIGIN)
        return Ellipse(
            xy_pixel,
            width=self.fwhm_ra_deg / wcs_pixel_scale,
            height=self.fwhm_dec_deg / wcs_pixel_scale,
            edgecolor="k",
            facecolor="lightgray",
            linestyle=":",
            label="Pointing FWHM",
            linewidth=2,
            alpha=0.5,
        )

    def plot_overview(
        self,
        output_filename,
        show_initial_coverage=False,
        show_calibration_patches=False,
        moc=None,
        check_skymodel_bounds=False,
    ):
        """
        Plots an overview of the field, with optional intial sky-model coverage
        and calibration facets shown

        Parameters
        ----------
        output_filename : str
            Base filename of ouput file, to be output to 'dir_working/plots/'
        show_initial_coverage : bool, optional
            If True, plot the intial sky-model coverage. The plot will be centered
            on the center of the field. If False, the plot will be centered on the
            center of the imaging region(s)
        show_calibration_patches : bool, optional
            If True, plot the calibration patches
        moc : str or None, optional
            If not None, the multi-order coverage map to plot alongside the usual
            quantiies. Only shown if show_initial_coverage = True
        check_skymodel_bounds : bool, optional
            If True (and show_calibration_patches is True), the bounds from the
            calibration sky model are checked when calculating the faceting bounds
        """
        size_ra = self.sector_bounds_width_ra * u.deg
        size_dec = self.sector_bounds_width_dec * u.deg
        if self.parset["generate_initial_skymodel"]:
            initial_skymodel_radius = (
                max(self.full_field_sector.width_ra, self.full_field_sector.width_dec) / 2
            )
        elif self.parset["download_initial_skymodel"]:
            initial_skymodel_radius = self.parset["download_initial_skymodel_radius"]
        else:
            # User-supplied sky model (unknown coverage)
            initial_skymodel_radius = 0
        if show_initial_coverage:
            size_skymodel = initial_skymodel_radius * u.deg
        else:
            size_skymodel = 0 * u.deg

        # Find the minimum size in degrees for the plot (can be overridden by
        # a MOC if given)
        fake_size = size_ra if size_ra > size_dec else size_dec
        fake_size = size_skymodel if size_skymodel > fake_size else fake_size

        # Make the figure and subplot with the appropriate WCS projection
        fig = figure(figsize=(8, 8), dpi=300)
        if moc is not None:
            pmoc = mocpy.MOC.from_fits(moc)
            wcs = mocpy.WCS(
                fig,
                fov=fake_size * 2,
                center=SkyCoord(self.ra * u.deg, self.dec * u.deg, frame="fk5"),
            ).w
        else:
            wcs = self.wcs
        ax = fig.add_subplot(111, projection=wcs)

        # Plot the MOC and initial sky model area
        if show_initial_coverage:
            if moc is not None:
                pmoc.fill(
                    ax=ax,
                    wcs=wcs,
                    linewidth=2,
                    edgecolor="b",
                    facecolor="lightblue",
                    label="Skymodel MOC",
                    alpha=0.5,
                )

            # If sky model was generated or downloaded, indicate the region out
            # to which the initial sky model extends, centered on the field
            if initial_skymodel_radius > 0:
                # Nonzero radius implies model was either generated or downloaded (see
                # above)
                if self.parset["generate_initial_skymodel"]:
                    skymodel_region = self.full_field_sector.get_matplotlib_patch(wcs=wcs)
                    skymodel_region.set(
                        edgecolor="b",
                        facecolor="lightblue",
                        alpha=0.5,
                        label="Initial sky model coverage",
                    )
                elif self.parset["download_initial_skymodel"]:
                    skymodel_region = SphericalCircle(
                        (self.ra * u.deg, self.dec * u.deg),
                        size_skymodel,
                        transform=ax.get_transform("fk5"),
                        label="Initial sky model query cone",
                        edgecolor="b",
                        facecolor="lightblue",
                        linewidth=2,
                        alpha=0.5,
                    )
                ax.add_patch(skymodel_region)

        # Plot the calibration patches (facets)
        if show_calibration_patches:
            # Find the faceting limits defined from the sky model
            if check_skymodel_bounds:
                if initial_skymodel_radius > 0:
                    skymodel_bounds_width_ra = skymodel_bounds_width_dec = (
                        initial_skymodel_radius * 2
                    )  # deg
                else:
                    # User-supplied sky model: estimate the size from the maximum distance
                    # of any patch from the phase center (plus 20% padding)
                    _, distances = self.get_source_distances(self.calibrator_positions)
                    skymodel_bounds_width_ra = skymodel_bounds_width_dec = (
                        2 * 1.2 * np.max(distances)
                    )  # deg
            else:
                skymodel_bounds_width_ra = skymodel_bounds_width_dec = 0

            # Find the faceting limits defined from the sector bounds
            #
            # Note: we need the bounds for the unpadded sector polygons, so we do not
            # use self.sector_bounds_width_ra and self.sector_bounds_width_dec as they
            # were calculated for the padded polygons
            all_sectors = MultiPolygon([sector.poly for sector in self.imaging_sectors])
            bounds_xy = all_sectors.bounds  # pix
            sector_bounds_width_ra = abs((bounds_xy[0] - bounds_xy[2]) * wcs.wcs.cdelt[0])  # deg
            sector_bounds_width_dec = abs((bounds_xy[3] - bounds_xy[1]) * wcs.wcs.cdelt[1])  # deg

            facets = read_from_skymodel(
                self.calibration_skymodel_file,
                self.sector_bounds_mid_ra,
                self.sector_bounds_mid_dec,
                max(skymodel_bounds_width_ra, sector_bounds_width_ra),
                max(skymodel_bounds_width_dec, sector_bounds_width_dec),
                wcs=wcs,
            )
            for i, facet in enumerate(facets):
                facet_patch = facet.get_matplotlib_patch(wcs=wcs)
                label = (
                    "Calibration facets" if i == 0 else None
                )  # first only to avoid multiple lines in legend
                facet_patch.set(edgecolor="b", facecolor="lightblue", alpha=0.5, label=label)
                ax.add_patch(facet_patch)
                xy_sector = wcs.wcs_world2pix(facet.ra, facet.dec, misc.WCS_ORIGIN)
                ax.annotate(
                    facet.name, xy_sector, va="center", ha="center", fontsize="small", color="b"
                )

        # Plot the imaging sectors
        for i, sector in enumerate(self.imaging_sectors):
            sector_patch = sector.get_matplotlib_patch(wcs=wcs)
            label = (
                "Imaging sectors" if i == 0 else None
            )  # first only to avoid multiple lines in legend
            sector_patch.set(label=label)
            ax.add_patch(sector_patch)
            xy_sector = wcs.wcs_world2pix(
                sector.ra, sector.dec + sector.width_dec / 2, misc.WCS_ORIGIN
            )  # center-top
            ax.annotate(sector.name, xy_sector, va="bottom", ha="center", fontsize="large")

        # Plot the observation's FWHM and phase center
        if show_initial_coverage:
            # Plot the primary beam FWHM
            ax.add_patch(self.get_matplotlib_patch(wcs=wcs))

            # Plot the phase center
            ax.scatter(
                self.ra * u.deg,
                self.dec * u.deg,
                marker="s",
                color="k",
                transform=ax.get_transform("fk5"),
                label="Phase center",
            )

        # Set the minimum plot FoV by adding an invisible point and circle. The
        # final FoV will be set either by this circle or the MOC (if given)
        if show_initial_coverage:
            ra = self.ra * u.deg
            dec = self.dec * u.deg
        else:
            ra = self.sector_bounds_mid_ra * u.deg
            dec = self.sector_bounds_mid_dec * u.deg
        ax.scatter(ra, dec, color="none", transform=ax.get_transform("fk5"))
        fake_FoV_circle = SphericalCircle(
            (ra, dec),
            fake_size / 2,
            transform=ax.get_transform("fk5"),
            edgecolor="none",
            facecolor="none",
            linewidth=0,
        )
        ax.add_patch(fake_FoV_circle)

        ax.set(xlabel="Right Ascension [J2000]", ylabel="Declination [J2000]")
        ax.legend(loc="upper left")
        ax.grid()
        try:
            fig.savefig(os.path.join(self.working_dir, "plots", output_filename))
        finally:
            close(fig)
