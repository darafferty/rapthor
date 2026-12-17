"""
Calibration operation adapter.
"""

import os
import shutil

import lsmtool

from rapthor.execution.calibrate.builders import calibrate_payload_from_inputs
from rapthor.execution.calibrate.flow import calibrate_flow
from rapthor.execution.calibrate.prediction import (
    model_image_frequency_bandwidth,
    model_image_geometry,
    model_image_region_widths,
    model_image_spectral_terms,
)
from rapthor.lib import miscellaneous as misc
from rapthor.lib.calibration import (
    calibration_channel_reduction,
    calibration_solve_task_sizes,
    calibration_solve_tasks,
)
from rapthor.lib.calibration_memory import concurrent_calibration_solves
from rapthor.lib.records import DirectoryRecord, FileRecord
from rapthor.operations.calibrate.plan import (
    build_calibration_core_stations,
    build_calibration_dp3_steps,
    build_calibration_preapply_steps,
    build_calibration_solve_plan,
    build_calibration_solve_slot_inputs,
    requested_calibration_solves,
    solution_interval_for_solve_type,
)
from rapthor.operations.flow_execution import FlowOperation, run_prefect_flow


class Calibrate(FlowOperation):
    """
    Class for performing the calibration operation through the Prefect/Dask flow.
    This class is used for both direction-dependent (DD) and direction-independent (DI) calibration, with
    the mode specified by the "mode" parameter in the constructor.
    """

    records_data = True

    def __init__(self, mode, field, index):
        if mode not in ["di", "dd"]:
            raise ValueError(f"Only di and dd mode are supported, chosen: {mode}")
        super().__init__(field, index=index, name="calibrate" if mode == "dd" else "calibrate_di")
        self.mode = mode
        self.use_image_based_predict = False
        self.use_wsclean_predict = False

    def set_parset_parameters(self):
        """
        Define parameters needed by the calibration flow.
        """
        # Base parameters (shared by both DD and DI)
        self.parset_parms = self.flow_parset_parameters(mode=self.mode)

        # Add DD-specific parameters only when needed
        if self.mode == "dd":
            # Set which image-based prediction path is used. Screen generation
            # (IDGCal) needs the model images that the DP3 path draws, so it
            # selects the DP3 path instead of the WSClean path.
            self.use_image_based_predict = (
                self.field.generate_screens or self.field.use_image_based_predict
            )
            self.use_wsclean_predict = bool(
                getattr(self.field, "use_wsclean_predict", False)
                and not self.field.generate_screens
            )

            self.parset_parms.update(
                {
                    "use_image_based_predict": self.use_image_based_predict,
                    "use_wsclean_predict": self.use_wsclean_predict,
                    "generate_screens": self.field.generate_screens,
                }
            )

    def set_input_parameters(self):
        """
        Define inputs passed to the calibration flow.
        """
        # First set the calibration parameters for each observation
        field = self.field
        field.set_obs_parameters(cycle_number=self.index)
        # Get the start times and number of times for the time chunks (fast and slow
        # calibration)
        starttime = field.get_obs_parameters("starttime")
        ntimes = field.get_obs_parameters("ntimes")
        calibration_skymodel_file = field.calibration_skymodel_file

        if self.mode == "dd":
            self.use_image_based_predict = field.generate_screens or field.use_image_based_predict
            self.use_wsclean_predict = bool(
                getattr(field, "use_wsclean_predict", False) and not field.generate_screens
            )
            # --- output h5parm configuration ---
            # Define various output filenames for the solution tables. We save some
            # as attributes since they are needed in finalize()
            self.fast_h5parm = "fast_phases.h5parm"
            self.medium1_h5parm = "medium1_phases.h5parm"
            self.medium2_h5parm = "medium2_phases.h5parm"
            self.slow_h5parm = "slow_gains.h5parm"
            self.combined_phases_h5parm = "combined_fast_medium1_phases.h5parm"
            self.combined_h5parms = "combined_solutions.h5"

            # --- Sky model configuration ---
            # Define the input sky model
            num_spectral_terms = misc.get_max_spectral_terms(calibration_skymodel_file)
            model_image_frequency_bandwidth = model_image_ra_dec = model_image_imsize = None
            model_image_cellsize = None
            facet_region_widths = [None, None]
            # Only the two image-based prediction paths, one of which screen generation
            # also uses, draw model images, and their geometry reads all baseline
            # coordinates of the data
            if self.use_image_based_predict or self.use_wsclean_predict:
                (
                    model_image_frequency_bandwidth,
                    model_image_ra_dec,
                    model_image_imsize,
                    model_image_cellsize,
                    num_spectral_terms,
                ) = self._get_model_image_parameters()
                model_image_frequency_bandwidth = list(model_image_frequency_bandwidth)
                model_image_ra_dec = [str(value) for value in model_image_ra_dec]
                model_image_imsize = [int(value) for value in model_image_imsize]
                facet_region_widths = model_image_region_widths(
                    model_image_imsize, model_image_cellsize
                )  # deg

            core_stations = self._get_core_stations()
            core_antenna_constraint = f"[[{','.join(core_stations)}]]" if core_stations else "[]"
            dd_solve_slot_inputs = self._build_default_dd_solve_slot_inputs()

            solve_plan = self._build_solve_plan()
            self.solve_plan = solve_plan
            has_slow_gain_solve = self._solve_plan_has_slow_gain(solve_plan)
            applycal_inputs = self._build_applycal(field)

            # --- DP3 pipeline steps ---
            dp3_steps = self._build_dp3_steps(
                field.calibrate_bda_timebase,
                field.calibrate_bda_frequencybase,
                has_slow_gain_solve=has_slow_gain_solve,
                solve_steps=[solve.step for solve in solve_plan],
                preapply_solutions=applycal_inputs["applycal_steps"] is not None,
                average_visibilities=self._average_visibilities(),
            )
            # --- Build final flow input dict ---
            self.input_parms = {
                # File inputs / basic run configuration
                # Get the filenames of the input files for each time chunk
                "timechunk_filename": DirectoryRecord(
                    field.get_obs_parameters("timechunk_filename")
                ).to_json(),
                "data_colname": field.data_colname,
                "use_array_beam": field.use_array_beam,
                "modeldatacolumn": None,
                "use_wsclean_predict": self.use_wsclean_predict,
                "generate_screens": field.generate_screens,
                "starttime": starttime,
                "ntimes": ntimes,
                # Solution interval configuration (time + frequency)
                # Get the solution intervals for the calibrations
                "has_slow_gain_solve": has_slow_gain_solve,
                "solint_fast_timestep": field.get_obs_parameters("solint_fast_timestep"),
                "solint_medium_timestep": field.get_obs_parameters("solint_medium_timestep"),
                "solint_slow_timestep": field.get_obs_parameters("solint_slow_timestep"),
                "solint_fast_freqstep": field.get_obs_parameters("solint_fast_freqstep"),
                "solint_medium_freqstep": field.get_obs_parameters("solint_medium_freqstep"),
                "solint_slow_freqstep": field.get_obs_parameters("solint_slow_freqstep"),
                # Calibration outputs (H5parm products)
                "calibrator_patch_names": field.calibrator_patch_names,
                "solve_directions": field.calibrator_patch_names,
                "calibrator_fluxes": field.calibrator_fluxes,
                "output_solve1_h5parm": [
                    f"fast_phase_{i}.h5parm" for i in range(field.ntimechunks)
                ],
                "collected_solve1_h5parm": self.fast_h5parm,
                "output_solve2_h5parm": [
                    f"medium1_phase_{i}.h5parm" for i in range(field.ntimechunks)
                ],
                "output_solve4_h5parm": [
                    f"medium2_phase_{i}.h5parm" for i in range(field.ntimechunks)
                ],
                "collected_solve2_h5parm": self.medium1_h5parm,
                "collected_solve4_h5parm": self.medium2_h5parm,
                "combined_phase_1_2_h5parm": self.combined_phases_h5parm,
                "combined_phase_1_2_3_h5parm": "combined_fast_medium1_medium2_phases.h5parm",
                "output_solve3_h5parm": [f"slow_gain_{i}.h5parm" for i in range(field.ntimechunks)],
                "collected_solve3_h5parm": self.slow_h5parm,
                # Sky model configuration
                "calibration_skymodel_file": FileRecord(calibration_skymodel_file).to_json(),
                "model_image_root": "calibration_model",
                "model_image_ra_dec": model_image_ra_dec,
                "model_image_imsize": model_image_imsize,
                "model_image_cellsize": model_image_cellsize,
                "model_image_frequency_bandwidth": model_image_frequency_bandwidth,
                "wsclean_predict_bw": field.wsclean_predict_bw,
                "wsclean_predict_beam_interval": field.wsclean_predict_beam_interval,
                "num_spectral_terms": num_spectral_terms,
                # Geometry / field setup. The facets cover the model image, which is
                # centered on the phase center.
                "ra_mid": field.ra,
                "dec_mid": field.dec,
                "phase_center_ra": field.ra,
                "phase_center_dec": field.dec,
                "facet_region_width_ra": facet_region_widths[0],
                "facet_region_width_dec": facet_region_widths[1],
                "facet_region_file": "field_facets_ds9.reg",
                "predict_facet_region_file": "predict_field_facets_ds9.reg",
                # Smoothness / regularisation constraints
                **dd_solve_slot_inputs,
                # Applycal / DP3 control flow
                "dp3_steps": f"[{','.join(dp3_steps)}]",
                # --- Applycal + H5parm inputs ---
                # Set the DP3 applycal steps and input H5parm files depending on what
                # solutions need to be applied
                **applycal_inputs,
                # Get the averaging steps, used if the DP3 steps include averaging
                "average_timestep": field.get_obs_parameters("calibration_timestep"),
                "average_freqstep": field.get_obs_parameters("calibration_freqstep"),
                # Get the channel step of the thinned solves, or the number of channel
                # sets of solves split into sets and the selections of consecutive
                # blocks (None for interleaved sets)
                "calibration_channel_step": field.get_obs_parameters("calibration_channel_step"),
                "calibration_channel_sets": field.get_obs_parameters("calibration_channel_sets"),
                "calibration_channel_spacing": field.get_obs_parameters(
                    "calibration_channel_spacing"
                ),
                "calibration_channel_blocks": field.get_obs_parameters(
                    "calibration_channel_blocks"
                ),
                # Get the BDA (baseline-dependent averaging) parameters
                "bda_maxinterval": field.get_obs_parameters("bda_maxinterval"),
                "bda_minchannels": field.get_obs_parameters("bda_minchannels"),
                "bda_timebase": field.calibrate_bda_timebase,
                "bda_frequencybase": field.calibrate_bda_frequencybase,
                # Normalisation / scaling
                "max_normalization_delta": field.max_normalization_delta,
                "scale_normalization_delta": str(field.scale_normalization_delta),
                # Get various calibration solver parameters. Most of these are the same for both fast
                # and slow solves
                # ------------------------------------
                "llssolver": field.llssolver,
                "maxiter": field.maxiter,
                "propagatesolutions": field.propagatesolutions,
                "solveralgorithm": field.solveralgorithm,
                "onebeamperpatch": field.onebeamperpatch,
                "stepsize": field.stepsize,
                "stepsigma": field.stepsigma,
                "tolerance": field.tolerance,
                "uvlambdamin": field.solve_min_uv_lambda,
                "parallelbaselines": field.parallelbaselines,
                "sagecalpredict": field.sagecalpredict,
                "solverlbfgs_dof": field.solverlbfgs_dof,
                "solverlbfgs_iter": field.solverlbfgs_iter,
                "solverlbfgs_minibatches": field.solverlbfgs_minibatches,
                "solve1_mode": "scalarphase",
                "solve2_mode": "scalarphase",
                "solve3_mode": "diagonal",
                "solve4_mode": "scalarphase",
                "solint_solve1_timestep": field.get_obs_parameters("solint_fast_timestep"),
                "solint_solve2_timestep": field.get_obs_parameters("solint_medium_timestep"),
                "solint_solve3_timestep": field.get_obs_parameters("solint_slow_timestep"),
                "solint_solve4_timestep": field.get_obs_parameters("solint_medium_timestep"),
                "solint_solve1_freqstep": field.get_obs_parameters("solint_fast_freqstep"),
                "solint_solve2_freqstep": field.get_obs_parameters("solint_medium_freqstep"),
                "solint_solve3_freqstep": field.get_obs_parameters("solint_slow_freqstep"),
                "solint_solve4_freqstep": field.get_obs_parameters("solint_medium_freqstep"),
                # ------------------------------------
                # Get the size of the imaging area (for use in making the a-term images)
                "sector_bounds_deg": str(field.sector_bounds_deg),
                "sector_bounds_mid_deg": str(field.sector_bounds_mid_deg),
                "combined_h5parms": self.combined_h5parms,
                "idgcal_antennaconstraint": (
                    "[]"  # TODO: set different constraints for phase and gain solves
                ),
                "output_idgcal_h5parm": [f"idgcal_{i}" for i in range(field.ntimechunks)],
                "solution_combine_mode": (
                    "p1p2a2_diagonal" if field.apply_diagonal_solutions else "p1p2a2_scalar"
                ),
                "correctfreqsmearing": field.correct_smearing_in_calibration,
                "correcttimesmearing": field.correct_smearing_in_calibration,
                "max_threads": self.parset["cluster_specific"]["max_threads"],
            }
            self._apply_solve_plan_inputs(
                solve_plan,
                dp3_steps=dp3_steps,
                core_antenna_constraint=core_antenna_constraint,
            )
            self._log_channel_step()
            if any(step > 1 for step in field.get_obs_parameters("calibration_channel_step")):
                field.channels_thinned = True
        elif self.mode == "di":
            solve_plan = self._build_solve_plan()
            self.solve_plan = solve_plan
            has_slow_gain_solve = self._solve_plan_has_slow_gain(solve_plan)

            # Define various output filenames for the solution tables. We save some
            # as attributes since they are needed in finalize()
            self.fulljones_solutions_h5parm = "fulljones_solutions.h5"

            # Set the constraints used in the calibrations
            self.input_parms = {
                # Get the filenames of the input files for each time chunk. These are the
                # output of the predict_di pipeline done before this calibration
                "timechunk_filename": DirectoryRecord(
                    field.get_obs_parameters("predict_di_output_filename")
                ).to_json(),
                "data_colname": "DATA",
                "use_array_beam": field.use_array_beam,
                "calibration_skymodel_file": None,
                "starttime": starttime,
                "ntimes": ntimes,
                # Get the BDA (baseline-dependent averaging) parameters
                "bda_maxinterval": field.get_obs_parameters("bda_maxinterval"),
                "bda_minchannels": field.get_obs_parameters("bda_minchannels"),
                "bda_timebase": field.calibrate_bda_timebase,
                "bda_frequencybase": field.calibrate_bda_frequencybase,
                "onebeamperpatch": field.onebeamperpatch,
                "parallelbaselines": field.parallelbaselines,
                "sagecalpredict": field.sagecalpredict,
                "has_slow_gain_solve": has_slow_gain_solve,
                "normalize_h5parm": None,
                "applycal_steps": None,
                "applycal_h5parm": None,
                "fulljones_h5parm": None,
                # Get the solution intervals for the calibrations
                "solint_fast_timestep": field.get_obs_parameters("solint_fulljones_timestep"),
                "solint_fast_freqstep": field.get_obs_parameters("solint_fulljones_freqstep"),
                "solint_slow_timestep": field.get_obs_parameters("solint_slow_timestep"),
                "solint_slow_freqstep": field.get_obs_parameters("solint_slow_freqstep"),
                "solint_solve1_timestep": field.get_obs_parameters("solint_fulljones_timestep"),
                "solint_solve1_freqstep": field.get_obs_parameters("solint_fulljones_freqstep"),
                "solve1_solutions_per_direction": [None for _ in range(field.ntimechunks)],
                "solve1_smoothness_dd_factors": [None for _ in range(field.ntimechunks)],
                "solve1_smoothnessreffrequency": [0] * field.ntimechunks,
                "solve1_smoothnessrefdistance": None,
                "solve2_solutions_per_direction": [None for _ in range(field.ntimechunks)],
                "solve2_smoothness_dd_factors": [None for _ in range(field.ntimechunks)],
                "solve2_smoothnessreffrequency": [0] * field.ntimechunks,
                "solve2_smoothnessrefdistance": None,
                "solve3_smoothness_dd_factors": [None for _ in range(field.ntimechunks)],
                "solve3_smoothnessreffrequency": [0] * field.ntimechunks,
                "solve2_smoothnessconstraint": 0,
                "solve3_solutions_per_direction": [None for _ in range(field.ntimechunks)],
                "solve3_smoothnessconstraint": 0,
                "solve4_smoothness_dd_factors": [None for _ in range(field.ntimechunks)],
                "solve4_smoothnessreffrequency": [0] * field.ntimechunks,
                "solve4_smoothnessrefdistance": None,
                "solve4_smoothnessconstraint": 0,
                "solve4_solutions_per_direction": [None for _ in range(field.ntimechunks)],
                "output_solve2_h5parm": [
                    f"medium1_phase_{i}.h5parm" for i in range(field.ntimechunks)
                ],
                "output_solve3_h5parm": [f"slow_gain_{i}.h5parm" for i in range(field.ntimechunks)],
                "output_solve4_h5parm": [
                    f"medium2_phase_{i}.h5parm" for i in range(field.ntimechunks)
                ],
                "collected_solve2_h5parm": "unused",
                "collected_solve3_h5parm": "unused",
                "collected_solve4_h5parm": "unused",
                "combined_phase_1_2_h5parm": "unused",
                "combined_phase_1_2_3_h5parm": "unused",
                "combined_h5parms": "unused",
                "solint_solve2_timestep": field.get_obs_parameters("solint_medium_timestep"),
                "solint_solve3_timestep": field.get_obs_parameters("solint_slow_timestep"),
                "solint_solve4_timestep": field.get_obs_parameters("solint_medium_timestep"),
                "solint_solve2_freqstep": field.get_obs_parameters("solint_medium_freqstep"),
                "solint_solve3_freqstep": field.get_obs_parameters("solint_slow_freqstep"),
                "solint_solve4_freqstep": field.get_obs_parameters("solint_medium_freqstep"),
                "solve1_smoothnessconstraint": field.smoothnessconstraint_fulljones,
                # ------------------------------------
                # Get the size of the imaging area (for use in making the a-term images)
                "sector_bounds_deg": str(field.sector_bounds_deg),
                "sector_bounds_mid_deg": str(field.sector_bounds_mid_deg),
                "solve1_mode": "fulljones",
                "solve2_mode": "null",
                "solve3_mode": "null",
                "solve4_mode": "null",
                "modeldatacolumn": "[MODEL_DATA]",
                "calibrator_patch_names": [],
                "solve_directions": None,
                "calibrator_fluxes": [],
                "dp3_steps": "[solve1]",
                "output_solve1_h5parm": [
                    f"fulljones_gain_{i}.h5parm" for i in range(field.ntimechunks)
                ],
                "collected_solve1_h5parm": self.fulljones_solutions_h5parm,
                "smoothnessconstraint_fulljones": field.smoothnessconstraint_fulljones,
                "max_normalization_delta": field.max_normalization_delta,
                "scale_normalization_delta": str(field.scale_normalization_delta),
                "phase_center_ra": field.ra,
                "phase_center_dec": field.dec,
                # Get various calibration solver parameters. Most of these are the same for both fast
                # and slow solves
                # ------------------------------------
                "llssolver": field.llssolver,
                "maxiter": field.maxiter,
                "propagatesolutions": field.propagatesolutions,
                "solveralgorithm": field.solveralgorithm,
                "stepsize": field.stepsize,
                "stepsigma": field.stepsigma,
                "tolerance": field.tolerance,
                "uvlambdamin": field.solve_min_uv_lambda,
                "solverlbfgs_dof": field.solverlbfgs_dof,
                "solverlbfgs_iter": field.solverlbfgs_iter,
                "solverlbfgs_minibatches": field.solverlbfgs_minibatches,
                "solve1_datause": None,
                "solve2_datause": None,
                "solve3_datause": None,
                "solve4_datause": None,
                "solve1_antennaconstraint": "[]",
                "solve2_antennaconstraint": "[]",
                "solve3_antennaconstraint": "[]",
                "solve4_antennaconstraint": "[]",
                "solution_combine_mode": "p1p2a2_scalar",
                # ---------------------------------
                "correctfreqsmearing": field.correct_smearing_in_calibration,
                "correcttimesmearing": field.correct_smearing_in_calibration,
                "max_threads": self.parset["cluster_specific"]["max_threads"],
            }
            di_applycal_inputs = self._build_di_applycal(field, solve_plan)
            self.input_parms.update(di_applycal_inputs)
            dp3_steps = [solve.step for solve in solve_plan]
            if di_applycal_inputs["applycal_steps"] is not None:
                # The null step keeps DP3 from writing the corrected data to the input MS
                dp3_steps = ["applycal", *dp3_steps, "null"]
            self._apply_solve_plan_inputs(solve_plan, dp3_steps=dp3_steps)

            #
            #    "solve1_datause": field.fast_datause ,
            #    "solve2_datause": field.medium_datause,
            #    "solve3_datause": field.slow_datause,
            #    "solve4_datause": field.medium_datause,
        self._set_solve_tasks()

    def _set_solve_tasks(self):
        """
        Set the number of tasks that run the DP3 solves, each several at once on its node.

        The solves are those of the time chunks, or of their channel sets. IDGCal
        screen solves run one per task.
        """
        field = self.field
        if self.mode == "dd" and field.generate_screens:
            return
        if self.mode == "dd":
            solve_count = sum(field.get_obs_parameters("calibration_channel_sets"))
        else:
            solve_count = field.ntimechunks
        solves_per_task = concurrent_calibration_solves(
            field, self.mode, field.num_patches, solve_count
        )
        nodes = self.parset["cluster_specific"]["max_nodes"]
        tasks = calibration_solve_tasks(solve_count, nodes, solves_per_task)
        self.input_parms["solve_tasks"] = tasks
        # Log the tasks as they run: the solves are spread evenly over the tasks, so a
        # task can run fewer than solves_per_task, each with a larger share of the threads
        sizes = sorted(set(calibration_solve_task_sizes(solve_count, tasks)), reverse=True)
        if sizes[0] > 1:
            max_threads = self.input_parms["max_threads"]
            self.log.info(
                "The %s calibration solves run as %s tasks over %s node(s); each task runs "
                "%s solves at the same time on its node, with %s threads each",
                solve_count,
                tasks,
                max(1, nodes),
                " or ".join(str(size) for size in sizes),
                " or ".join(str(max(1, max_threads // size)) for size in sizes),
            )

    def _requested_calibration_solves(self):
        return requested_calibration_solves(
            self.mode,
            getattr(self.field, "calibration_strategy", None),
            strategy_defaulted=getattr(self.field, "_calibration_strategy_defaulted", False),
        )

    def _build_solve_plan(self):
        requested_solves, defaulted_strategy = self._requested_calibration_solves()
        return build_calibration_solve_plan(
            self.mode,
            requested_solves,
            defaulted_strategy=defaulted_strategy,
        )

    def _build_default_dd_solve_slot_inputs(self):
        inputs = {}
        for slot, solve_type in (
            (1, "fast_phase"),
            (2, "medium_phase"),
            (3, "slow_gains"),
            (4, "medium_phase"),
        ):
            inputs.update(
                self._build_field_solve_slot_inputs(
                    slot,
                    solve_type,
                )
            )
        return inputs

    def _build_field_solve_slot_inputs(
        self,
        slot,
        solve_type,
        *,
        antenna_constraint="[]",
    ):
        solution_interval = solution_interval_for_solve_type(solve_type)
        include_smoothness_reference = self._solve_type_uses_smoothness_reference(solve_type)
        smoothnessreffrequency = None
        if include_smoothness_reference:
            smoothnessreffrequency = self.field.get_obs_parameters(
                f"{solution_interval}_smoothnessreffrequency"
            )

        return build_calibration_solve_slot_inputs(
            slot,
            solve_type,
            ntimechunks=self.field.ntimechunks,
            datause=getattr(self.field, f"{solution_interval}_datause"),
            solutions_per_direction=self.field.get_obs_parameters(
                f"{solution_interval}_solutions_per_direction"
            ),
            smoothness_dd_factors=self.field.get_obs_parameters(
                f"{solution_interval}_smoothness_dd_factors"
            ),
            smoothnessconstraint=getattr(self.field, f"{solution_interval}_smoothnessconstraint"),
            antenna_constraint=antenna_constraint,
            include_smoothnessreffrequency=include_smoothness_reference,
            smoothnessreffrequency=smoothnessreffrequency,
            include_smoothnessrefdistance=include_smoothness_reference,
            smoothnessrefdistance=getattr(
                self.field,
                f"{solution_interval}_smoothnessrefdistance",
                None,
            ),
        )

    def _apply_solve_plan_inputs(self, solve_plan, dp3_steps=None, *, core_antenna_constraint="[]"):
        field = self.field
        if dp3_steps is None:
            dp3_steps = [solve.step for solve in solve_plan]
        self.input_parms["dp3_steps"] = f"[{','.join(dp3_steps)}]"
        self.input_parms["has_slow_gain_solve"] = self._solve_plan_has_slow_gain(solve_plan)

        seen_slow_gain = False
        unseeded_solves = False
        slot_map = {solve.slot: solve for solve in solve_plan}
        for slot in range(1, 5):
            solve = slot_map.get(slot)
            output_key = f"output_solve{slot}_h5parm"
            collected_key = f"collected_solve{slot}_h5parm"
            mode_key = f"solve{slot}_mode"
            type_key = f"solve{slot}_type"
            label_key = f"solve{slot}_solution_label"
            medium_index_key = f"solve{slot}_medium_index"
            initial_key = f"solve{slot}_initialsolutions_h5parm"
            timestep_key = f"solint_solve{slot}_timestep"
            freqstep_key = f"solint_solve{slot}_freqstep"

            if solve is None:
                self.input_parms[output_key] = [
                    f"unused_solve{slot}_{index}.h5parm" for index in range(field.ntimechunks)
                ]
                self.input_parms[collected_key] = "unused"
                self.input_parms[mode_key] = "null"
                self.input_parms[type_key] = "unused"
                self.input_parms[label_key] = "unused"
                self.input_parms[medium_index_key] = None
                self.input_parms[initial_key] = None
                self._clear_solve_slot_inputs(slot)
                continue

            self.input_parms[output_key] = solve.output_h5parms(field.ntimechunks)
            self.input_parms[collected_key] = solve.collected_h5parm
            self.input_parms[mode_key] = solve.mode
            self.input_parms[type_key] = solve.solve_type
            self.input_parms[label_key] = solve.solution_label
            self.input_parms[medium_index_key] = solve.medium_index
            initial_record = self._solve_initial_solution_record(solve)
            if initial_record is not None and self.use_wsclean_predict:
                # DDECal has no sky position for the model columns that WSClean
                # predicts, so it would seed every direction from the same
                # h5parm direction: an unseeded solve is safer
                unseeded_solves = True
                initial_record = None
            self.input_parms[initial_key] = initial_record
            self.input_parms[timestep_key] = field.get_obs_parameters(solve.timestep_key)
            self.input_parms[freqstep_key] = field.get_obs_parameters(solve.freqstep_key)
            self._apply_solve_slot_inputs(
                solve,
                antenna_constraint=(
                    core_antenna_constraint
                    if self._solve_uses_antenna_constraint(
                        solve,
                        seen_slow_gain=seen_slow_gain,
                    )
                    else "[]"
                ),
            )
            seen_slow_gain = seen_slow_gain or solve.solve_type == "slow_gains"

        if unseeded_solves:
            self.log.info(
                "The calibration solves do not start from earlier solutions, because "
                "DP3 cannot match the directions of the model predicted by WSClean "
                "to those of the solutions"
            )

        if self.mode == "di":
            self.input_parms["combined_phase_1_2_h5parm"] = "combined_solve1_solve2_di.h5parm"
            self.input_parms["combined_phase_1_2_3_h5parm"] = (
                "combined_solve1_solve2_solve4_di.h5parm"
            )
            self.input_parms["combined_h5parms"] = "combined_di_solutions.h5parm"

    def _clear_solve_slot_inputs(self, slot):
        ntimechunks = self.field.ntimechunks
        default_values = {
            f"solve{slot}_datause": None,
            f"solve{slot}_solutions_per_direction": [None] * ntimechunks,
            f"solve{slot}_smoothness_dd_factors": [None] * ntimechunks,
            f"solve{slot}_smoothnessreffrequency": [0] * ntimechunks,
            f"solve{slot}_smoothnessconstraint": 0,
            f"solve{slot}_antennaconstraint": "[]",
            f"solve{slot}_smoothnessrefdistance": None,
        }
        for key, value in default_values.items():
            if key in self.input_parms:
                self.input_parms[key] = value

    def _remove_solve_smoothness_reference_inputs(self, slot):
        self.input_parms.pop(f"solve{slot}_smoothnessreffrequency", None)
        self.input_parms.pop(f"solve{slot}_smoothnessrefdistance", None)

    def _solve_initial_solution_record(self, solve):
        field = self.field
        if solve.solve_type == "fast_phase":
            attr_name = (
                "di_fast_phases_h5parm_filename"
                if self.mode == "di"
                else "fast_phases_h5parm_filename"
            )
            cycle_attr = "di_h5parm_cycle_number" if self.mode == "di" else "dd_h5parm_cycle_number"
            label = f"{self.mode.upper()} fast-phase"
        elif solve.solve_type == "medium_phase":
            attr_name = (
                (f"di_{solve.solution_label}_phases_h5parm_filename")
                if self.mode == "di"
                else f"{solve.solution_label}_phases_h5parm_filename"
            )
            cycle_attr = "di_h5parm_cycle_number" if self.mode == "di" else "dd_h5parm_cycle_number"
            label = f"{self.mode.upper()} medium-phase"
        elif solve.solve_type == "slow_gains":
            attr_name = (
                "di_slow_gains_h5parm_filename"
                if self.mode == "di"
                else "slow_gains_h5parm_filename"
            )
            cycle_attr = "di_h5parm_cycle_number" if self.mode == "di" else "dd_h5parm_cycle_number"
            label = f"{self.mode.upper()} slow-gain"
        elif solve.solve_type == "full_jones":
            attr_name = "fulljones_h5parm_filename"
            cycle_attr = "fulljones_h5parm_cycle_number"
            label = f"{self.mode.upper()} full-Jones"
        else:
            return None

        filepath = getattr(field, attr_name, None)
        initial_path = self._solve_initial_solution_path(filepath, cycle_attr, label)
        return self._to_file_record_if_exists(initial_path)

    @staticmethod
    def _solve_uses_antenna_constraint(solve, *, seen_slow_gain):
        """Return whether this solve should use the core-station constraint."""
        if solve.solve_type == "fast_phase":
            return True
        return solve.solve_type == "medium_phase" and seen_slow_gain

    @staticmethod
    def _solve_type_uses_smoothness_reference(solve_type):
        return solve_type in {"fast_phase", "medium_phase"}

    @classmethod
    def _solve_uses_smoothness_reference(cls, solve):
        return cls._solve_type_uses_smoothness_reference(solve.solve_type)

    def _apply_solve_slot_inputs(self, solve, *, antenna_constraint="[]"):
        slot = solve.slot
        if self.mode == "di" or solve.solve_type == "full_jones":
            self._clear_solve_slot_inputs(slot)
            self.input_parms[f"solve{slot}_mode"] = solve.mode
            if solve.solve_type == "full_jones":
                self.input_parms[f"solve{slot}_smoothnessconstraint"] = (
                    self.field.smoothnessconstraint_fulljones
                )
            return

        self._clear_solve_slot_inputs(slot)
        if not self._solve_uses_smoothness_reference(solve):
            self._remove_solve_smoothness_reference_inputs(slot)
        self.input_parms.update(
            self._build_field_solve_slot_inputs(
                slot,
                solve.solve_type,
                antenna_constraint=antenna_constraint,
            )
        )

    def _build_dp3_steps(
        self,
        bda_timebase,
        bda_frequencybase,
        has_slow_gain_solve=False,
        solve_steps=None,
        preapply_solutions=False,
        average_visibilities=False,
    ):
        """
        Set the calibration steps depending on whether averaging and
        baseline-dependent averaging are activated (and supported) or not and
        whether solutions are pre-applied. Every chain ends with a "null" step so
        that DP3 never writes the averaged or corrected data back into the input MS.
        """

        all_regular = all(obs.channels_are_regular for obs in self.field.observations)
        return build_calibration_dp3_steps(
            bda_timebase,
            bda_frequencybase,
            all_channels_regular=all_regular,
            use_image_based_predict=self.use_image_based_predict,
            has_slow_gain_solve=has_slow_gain_solve,
            solve_steps=solve_steps,
            preapply_solutions=preapply_solutions,
            average_visibilities=average_visibilities,
        )

    def _log_channel_step(self):
        """
        Log the channel step or channel sets of the DD solves when they are requested.

        Logged here rather than when they are chosen, as the field chooses them
        more than once per cycle.
        """
        field = self.field
        if field.channel_step == 1 and field.calibration_channel_sets == 1:
            return
        if calibration_channel_reduction(
            field.channel_step,
            field.calibration_channel_sets,
            generate_screens=field.generate_screens,
            use_image_based_predict=self.use_image_based_predict,
            use_wsclean_predict=self.use_wsclean_predict,
        ) == (1, 1):
            self.log.warning(
                "The direction-dependent solves use all channels together, as thinning "
                "the channels or splitting them into sets is not supported with screens "
                "or image-based prediction"
            )
            return
        if field.channel_step > 1:
            if field.calibration_channel_sets > 1:
                self.log.info(
                    "The direction-dependent solves of this cycle are thinned, so they "
                    "are not split into channel sets"
                )
            misc.log_channel_steps(
                self.log,
                "The direction-dependent solves",
                field.channel_step,
                field.get_obs_parameters("calibration_channel_step"),
                "the channel step must divide their solution intervals after averaging and "
                "only evenly spaced channels are thinned",
            )
            return
        # All observations are split into the same number of sets, which fill the
        # solve slots that the time chunks leave idle, or let the nodes hold the solves
        requested = field.max_calibration_channel_sets()
        if requested == 1:
            self.log.info(
                "The direction-dependent solves are not split into channel sets, as "
                "their %s time chunks leave too few of the %s solve slots idle",
                field.ntimechunks,
                field.calibration_solve_slots(),
            )
            return
        if requested > field.calibration_channel_sets_for_slots():
            self.log.info(
                "The direction-dependent solves are split into at least %s channel sets, so "
                "that %s solves fit in the memory of a node at once",
                requested,
                self.parset["cluster_specific"]["calibration_solves_per_node"],
            )
        elif requested < field.calibration_channel_sets:
            self.log.info(
                "The %s time chunks of this cycle leave room in the %s solve slots for "
                "%s channel sets each",
                field.ntimechunks,
                field.calibration_solve_slots(),
                requested,
            )
        channel_sets = max(field.get_obs_parameters("calibration_channel_sets"))
        blocks = field.calibration_channel_split == "blocks"
        kind = "channel blocks" if blocks else "channel sets"
        limits = (
            "the blocks are whole solution intervals of every solve, no block may read the "
            "whole band with its margins, and only evenly spaced channels are split"
            if blocks
            else "the number of sets must divide their solution intervals and the number of "
            "channels after averaging, and only evenly spaced channels are split"
        )
        if channel_sets == 1:
            self.log.warning(
                "The direction-dependent solves are not split into %s %s, as %s",
                requested,
                kind,
                limits,
            )
        elif channel_sets < requested:
            self.log.warning(
                "The direction-dependent solves are split into %s %s instead of %s, as %s",
                channel_sets,
                kind,
                requested,
                limits,
            )
        elif not blocks:
            self.log.info(
                "The direction-dependent solves are split into %s channel sets", channel_sets
            )
        if blocks and channel_sets > 1:
            self._log_channel_blocks()

    def _log_channel_blocks(self):
        """
        Log the consecutive channel blocks of the DD solves of the observation whose
        widest block reads the largest part of its band.
        """
        blocks, spacing = max(
            zip(
                self.field.get_obs_parameters("calibration_channel_blocks"),
                self.field.get_obs_parameters("calibration_channel_spacing"),
            ),
            key=lambda item: max(count for _, count, _, _ in item[0]) / item[0][-1][3],
        )
        mhz = abs(spacing) / 1e6
        widest = max(count for _, count, _, _ in blocks)
        self.log.info(
            "The direction-dependent solves are split into %s channel blocks of up to "
            "%.1f MHz with margins of up to %.1f MHz; each block reads up to %.1f MHz "
            "(%.0f%% of the band)",
            len(blocks),
            max(kept_stop - kept_first for _, _, kept_first, kept_stop in blocks) * mhz,
            max(max(kept - first, first + count - stop) for first, count, kept, stop in blocks)
            * mhz,
            widest * mhz,
            100 * widest / blocks[-1][3],
        )

    def _average_visibilities(self):
        """
        Return whether the visibilities are averaged before the DD solves.

        The field sets averaging steps of one when averaging is not activated.
        IDGCal screen solves do not use the DP3 steps, and DP3 cannot average the
        model data columns that WSClean predicts, so neither averages.
        """
        field = self.field
        averaging_steps = [
            *field.get_obs_parameters("calibration_timestep"),
            *field.get_obs_parameters("calibration_freqstep"),
        ]
        if field.generate_screens or all(step == 1 for step in averaging_steps):
            return False
        if self.use_wsclean_predict:
            self.log.warning(
                "Visibilities are not averaged before calibration, because DP3 "
                "cannot average the model data predicted by WSClean"
            )
            return False
        return True

    @staticmethod
    def _solve_plan_has_slow_gain(solve_plan):
        return any(solve.solve_type == "slow_gains" for solve in solve_plan)

    def _build_applycal(self, field):
        """
        Prepare DP3 pre-apply steps used before DD calibration solves.

        The DI h5parm may contain scalar phase solves and/or diagonal slow-gain
        solves. DI phase solutions are applied through DP3's ``fastphase`` step
        because their combined product contains a single ``phase000`` soltab,
        so there is no separate ``mediumphase`` pre-apply step here. Explicit
        ``mediumphase`` application belongs to the imaging prepare-data stage,
        where separate final calibration products may be applied to imaging
        visibilities.

        ``applycal_steps`` drives the stand-alone applycal step that corrects the
        data.
        """
        di_h5parm = self._current_cycle_solution_path(
            getattr(field, "di_h5parm_filename", None),
            "di_h5parm_cycle_number",
            "DI non-full-Jones",
        )
        applycal_h5parm = self._to_file_record_if_exists(di_h5parm)
        fulljones_h5parm = self._to_file_record_if_exists(self._fulljones_preapply_path(field))

        steps = build_calibration_preapply_steps(
            self.mode,
            has_di_h5parm=applycal_h5parm is not None,
            has_fulljones_h5parm=fulljones_h5parm is not None,
            apply_amplitudes=getattr(field, "di_apply_amplitudes", False),
            apply_normalizations=getattr(field, "apply_normalizations", False),
            calibration_strategy=getattr(field, "calibration_strategy", None),
        )
        applycal_steps = f"[{','.join(steps)}]" if steps else None
        return {
            "normalize_h5parm": self._to_file_record_if_exists(field.normalize_h5parm),
            "applycal_steps": applycal_steps,
            "applycal_h5parm": applycal_h5parm,
            "fulljones_h5parm": fulljones_h5parm,
        }

    def _build_di_applycal(self, field, solve_plan):
        """
        Prepare the DP3 pre-apply steps used before DI calibration solves.

        Only the full-Jones solutions are pre-applied, and only when the DI
        solves do not include a full_jones solve, which replaces them.
        """
        fulljones_h5parm = self._to_file_record_if_exists(self._fulljones_preapply_path(field))
        steps = build_calibration_preapply_steps(
            self.mode,
            has_di_h5parm=False,
            has_fulljones_h5parm=fulljones_h5parm is not None,
            apply_amplitudes=False,
            apply_normalizations=False,
            calibration_strategy={"di": [solve.solve_type for solve in solve_plan]},
        )
        return {
            "applycal_steps": f"[{','.join(steps)}]" if steps else None,
            "fulljones_h5parm": fulljones_h5parm if steps else None,
        }

    def _fulljones_preapply_path(self, field):
        if field.fulljones_h5parm_is_supplied():
            return field.fulljones_h5parm_filename
        return self._current_cycle_solution_path(
            field.fulljones_h5parm_filename,
            "fulljones_h5parm_cycle_number",
            "DI full-Jones",
        )

    def _current_cycle_solution_path(self, filepath, cycle_attr, label):
        if filepath is None:
            return None

        cycle_number = self._solution_cycle_number(filepath, cycle_attr)
        if cycle_number is None or cycle_number == self.index:
            return filepath

        self.log.warning(
            "Ignoring %s h5parm %r for calibration cycle %i because it was produced in cycle %i",
            label,
            filepath,
            self.index,
            cycle_number,
        )
        return None

    def _solve_initial_solution_path(self, filepath, cycle_attr, label):
        """
        Return a same-solve h5parm that can seed the current solve.

        DP3's initial-solution input is different from a pre-apply product: it
        seeds the optimizer rather than correcting visibilities before the
        solve. Previous-cycle products may seed matching solves as long as the
        product role and cycle are valid. The direction names and the number of
        directions need not match the current calibration patches: DP3 seeds
        each direction from the nearest direction in the h5parm.
        """
        if filepath is None:
            return None

        cycle_number = self._solution_cycle_number(filepath, cycle_attr)
        if cycle_number is None or cycle_number <= self.index:
            return filepath

        self.log.warning(
            "Ignoring %s initial-solution h5parm %r for calibration cycle %i "
            "because it was produced in future cycle %i",
            label,
            filepath,
            self.index,
            cycle_number,
        )
        return None

    def _solution_cycle_number(self, filepath, cycle_attr):
        path_cycle_number = self.field.solution_cycle_number(
            filepath,
            "_missing_solution_cycle_number",
            include_di_calibration=True,
        )
        if path_cycle_number is not None:
            return path_cycle_number
        return self.field.solution_cycle_number(
            filepath,
            cycle_attr,
            include_di_calibration=True,
        )

    def _get_core_stations(self, include_nearest_remote=True):
        """
        Returns list of station names for core calibration

        Parameters
        ----------
        include_nearest_remote : bool, optional
            If True, include the remote stations nearest to the core

        Returns
        -------
        stations : list
            Station names
        """
        return build_calibration_core_stations(
            self.field.antenna,
            self.field.stations,
            include_nearest_remote=include_nearest_remote,
        )

    def _get_model_image_parameters(self):
        """
        Returns parameters needed for image-based predict

        Returns
        -------
        frequency_bandwidth : [float, float]
            Central frequency and bandwidth as [frequency, bandwidth] of model image in Hz
        center_coords : tuple
            Center of the image as (HHMMSS.S, DDMMSS.S) strings
        size : [int, int]
            Size of image as [RA, Dec] in pixels
        cellsize : float
            Size of image cell (pixel) in degrees/pixel
        num_spectral_terms : int
            Number of spectral terms of the model images
        """
        # The model images are drawn for the whole band of the data, about its centre,
        # so that DP3 evaluates the polynomial that represents each source spectrum only
        # within the band that WSClean fits it to (see model_image_spectral_terms)
        skymodel = lsmtool.load(self.field.calibration_skymodel_file)
        frequency_bandwidth = model_image_frequency_bandwidth(self.field.observations)  # Hz
        num_spectral_terms = model_image_spectral_terms(skymodel, frequency_bandwidth)

        # Neither DP3 nor WSClean reads the center of the model image: both place it at
        # the phase center of the data
        center_coords = [self.field.ra, self.field.dec]  # deg
        max_uvw = [obs.get_max_uvw_wavelengths() for obs in self.field.observations]
        cellsize, size = model_image_geometry(
            skymodel,
            center_coords,
            max(max_uv for max_uv, _ in max_uvw),
            max(max_w for _, max_w in max_uvw),
            imaging_cellsize=self.parset["imaging_specific"]["cellsize_arcsec"] / 3600,  # deg
            # The WSClean path draws one term at a time, for each band
            num_terms=1 if self.use_wsclean_predict else num_spectral_terms,
        )

        # Convert RA and Dec to strings (required by WSClean)
        center_coords = lsmtool.utils.format_coordinates(*center_coords)

        return frequency_bandwidth, center_coords, size, cellsize, num_spectral_terms

    @staticmethod
    def _to_file_record_if_exists(filepath):
        if filepath is not None and os.path.exists(filepath):
            return FileRecord(filepath).to_json()
        return None

    def execute_workflow(self):
        """
        Execute calibration through the Prefect flow and return operation outputs.
        """
        payload = calibrate_payload_from_inputs(
            self.mode,
            self.input_parms,
            self.pipeline_working_dir,
        )
        outputs = run_prefect_flow(calibrate_flow, payload, self.parset)
        return True, outputs

    def finalize(self):
        """
        Finalize this operation
        """
        field = self.field
        # set up directories for copying solutions and plots
        workdir = self.parset["dir_working"]
        # Copy only the plots recorded in the outputs, not those of earlier attempts
        plot_filenames = [
            record["path"]
            for key, records in sorted(self.outputs.items())
            if key.endswith("_plots")
            for record in records
        ]
        sol_dir = os.path.join(workdir, "solutions", self.name)
        plot_dir = os.path.join(workdir, "plots", self.name)

        # Create the directories if they don't exist
        os.makedirs(sol_dir, exist_ok=True)

        self._copy_solutions(self.mode, sol_dir)
        field.scan_h5parms()

        if self.mode == "dd":  # uses solsetname + diagnostics
            solsetname = "coefficients000" if field.generate_screens else "sol000"
            flagged_frac = misc.get_flagged_solution_fraction(
                field.h5parm_filename,
                solsetname=solsetname,
            )

            field.calibration_diagnostics.append(
                {
                    "cycle_number": self.index,
                    "solution_flagged_fraction": flagged_frac,
                }
            )
        elif getattr(field, "fulljones_h5parm_filename", None) is not None:
            flagged_frac = misc.get_flagged_solution_fraction(field.fulljones_h5parm_filename)
        else:
            flagged_frac = misc.get_flagged_solution_fraction(field.h5parm_filename)
        # Log the fraction of flagged solutions.
        self.log.info("Fraction of solutions that are flagged = %.2f", flagged_frac)

        # Copy plots
        self._copy_plots(plot_filenames, plot_dir)

        # Finalize parent
        super().finalize()

    # finalize helper functions
    def _copy_solutions(self, mode, dst_dir):
        """
        Copy calibration solutions into destination directory.
        mode: "dd" or "di"
        """
        field = self.field
        if mode == "dd":
            self._copy_dd_solutions(dst_dir)

        elif mode == "di":
            solve_plan = getattr(self, "solve_plan", None) or self._build_solve_plan()
            fulljones_solve = next(
                (solve for solve in solve_plan if solve.solve_type == "full_jones"), None
            )
            non_fulljones_solves = [
                solve for solve in solve_plan if solve.solve_type != "full_jones"
            ]
            # di_apply_amplitudes is derived from the copied product by
            # Field.scan_h5parms() below, not from the solve plan.
            if fulljones_solve is not None:
                field.fulljones_h5parm_filename = os.path.join(dst_dir, "fulljones-solutions.h5")
                field.fulljones_h5parm_cycle_number = self.index
                if os.path.exists(field.fulljones_h5parm_filename):
                    os.remove(field.fulljones_h5parm_filename)
                collected_fulljones = getattr(
                    self, "fulljones_solutions_h5parm", fulljones_solve.collected_h5parm
                )
                shutil.copy(
                    os.path.join(self.pipeline_working_dir, collected_fulljones),
                    field.fulljones_h5parm_filename,
                )

            if non_fulljones_solves:
                field.di_h5parm_filename = os.path.join(dst_dir, "di-solutions.h5")
                field.h5parm_filename = field.di_h5parm_filename
                field.di_h5parm_cycle_number = self.index
                field.h5parm_cycle_number = self.index
                if os.path.exists(field.di_h5parm_filename):
                    os.remove(field.di_h5parm_filename)
                shutil.copy(
                    os.path.join(
                        self.pipeline_working_dir,
                        self._di_combined_solution(non_fulljones_solves),
                    ),
                    field.di_h5parm_filename,
                )

                for solve in non_fulljones_solves:
                    dst_filename = self._di_solution_destination(field, dst_dir, solve)
                    if os.path.exists(dst_filename):
                        os.remove(dst_filename)
                    shutil.copy(
                        os.path.join(self.pipeline_working_dir, solve.collected_h5parm),
                        dst_filename,
                    )

    def _copy_dd_solutions(self, dst_dir):
        field = self.field
        solve_plan = getattr(self, "solve_plan", None) or self._build_solve_plan()
        _, defaulted_strategy = self._requested_calibration_solves()

        field.h5parm_filename = os.path.join(dst_dir, "field-solutions.h5")
        field.dd_h5parm_filename = field.h5parm_filename
        field.h5parm_cycle_number = self.index
        field.dd_h5parm_cycle_number = self.index
        field.fast_phases_h5parm_filename = os.path.join(dst_dir, "field-solutions-fast-phase.h5")
        field.medium1_phases_h5parm_filename = os.path.join(
            dst_dir, "field-solutions-medium1-phase.h5"
        )
        field.medium2_phases_h5parm_filename = os.path.join(
            dst_dir, "field-solutions-medium2-phase.h5"
        )
        field.slow_gains_h5parm_filename = os.path.join(dst_dir, "field-solutions-slow-gain.h5")

        if os.path.exists(field.h5parm_filename):
            os.remove(field.h5parm_filename)

        active_solution = self._dd_active_solution(solve_plan)
        shutil.copy(
            os.path.join(self.pipeline_working_dir, active_solution),
            field.h5parm_filename,
        )

        if field.generate_screens:
            return

        if defaulted_strategy and not any(solve.solve_type == "slow_gains" for solve in solve_plan):
            solves_to_copy = solve_plan[:1]
        else:
            solves_to_copy = solve_plan

        for solve in solves_to_copy:
            dst_filename = self._dd_solution_destination(field, solve)
            if dst_filename is None:
                continue
            if os.path.exists(dst_filename):
                os.remove(dst_filename)
            shutil.copy(
                os.path.join(self.pipeline_working_dir, self._dd_collected_h5parm(solve)),
                dst_filename,
            )

    def _dd_active_solution(self, solve_plan):
        if self.field.generate_screens:
            return self.combined_h5parms
        has_phase = any(solve.solve_type in {"fast_phase", "medium_phase"} for solve in solve_plan)
        has_slow_gain = any(solve.solve_type == "slow_gains" for solve in solve_plan)
        if has_phase and has_slow_gain:
            return self.combined_h5parms
        if len(solve_plan) > 1:
            return self.combined_phases_h5parm
        return self._dd_collected_h5parm(solve_plan[0])

    def _dd_collected_h5parm(self, solve):
        if solve.solve_type == "fast_phase":
            return getattr(self, "fast_h5parm", solve.collected_h5parm)
        if solve.solve_type == "medium_phase":
            if solve.solution_label == "medium2":
                return getattr(self, "medium2_h5parm", solve.collected_h5parm)
            return getattr(self, "medium1_h5parm", solve.collected_h5parm)
        if solve.solve_type == "slow_gains":
            return getattr(self, "slow_h5parm", solve.collected_h5parm)
        if solve.solve_type == "full_jones":
            return getattr(self, "fulljones_solutions_h5parm", solve.collected_h5parm)
        raise ValueError(f"Unsupported DD solve type: {solve.solve_type}")

    @staticmethod
    def _dd_solution_destination(field, solve):
        if solve.solve_type == "fast_phase":
            return field.fast_phases_h5parm_filename
        if solve.solve_type == "medium_phase":
            if solve.solution_label == "medium2":
                return field.medium2_phases_h5parm_filename
            return field.medium1_phases_h5parm_filename
        if solve.solve_type == "slow_gains":
            return field.slow_gains_h5parm_filename
        if solve.solve_type == "full_jones":
            return None
        raise ValueError(f"Unsupported DD solve type: {solve.solve_type}")

    def _di_combined_solution(self, non_fulljones_solves):
        has_phase = any(
            solve.solve_type in {"fast_phase", "medium_phase"} for solve in non_fulljones_solves
        )
        has_slow_gain = any(solve.solve_type == "slow_gains" for solve in non_fulljones_solves)
        if has_phase and has_slow_gain:
            return "combined_di_solutions.h5parm"
        if len(non_fulljones_solves) > 1:
            return "combined_solve1_solve2_di.h5parm"
        return non_fulljones_solves[0].collected_h5parm

    @staticmethod
    def _di_solution_destination(field, dst_dir, solve):
        if solve.solve_type == "fast_phase":
            field.di_fast_phases_h5parm_filename = os.path.join(
                dst_dir, "di-solutions-fast-phase.h5"
            )
            return field.di_fast_phases_h5parm_filename
        if solve.solve_type == "medium_phase":
            attr_name = (
                "di_medium2_phases_h5parm_filename"
                if solve.solution_label == "medium2"
                else "di_medium1_phases_h5parm_filename"
            )
            filename = (
                "di-solutions-medium2-phase.h5"
                if solve.solution_label == "medium2"
                else "di-solutions-medium1-phase.h5"
            )
            setattr(field, attr_name, os.path.join(dst_dir, filename))
            return getattr(field, attr_name)
        if solve.solve_type == "slow_gains":
            field.di_slow_gains_h5parm_filename = os.path.join(dst_dir, "di-solutions-slow-gain.h5")
            return field.di_slow_gains_h5parm_filename

        raise ValueError(f"Unsupported DI non-full-Jones solve type: {solve.solve_type}")

    @staticmethod
    def _copy_plots(plot_filenames, dst_dir):
        """
        Copy plots into destination directory.
        """
        os.makedirs(dst_dir, exist_ok=True)
        for plot_filename in plot_filenames:
            dst_filename = os.path.join(dst_dir, os.path.basename(plot_filename))
            if os.path.exists(dst_filename):
                os.remove(dst_filename)
            shutil.copy(plot_filename, dst_filename)
