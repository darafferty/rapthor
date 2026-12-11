"""Command builders for calibration execution."""

from dataclasses import dataclass
from typing import Mapping, Optional

from rapthor.execution.commands import (
    append_flag,
    append_key_value,
    append_option_values,
    bracketed_list_token,
    comma_join,
    dp3_channel_step_options,
    parse_steps,
    python_module_command,
)

PLOT_SOLUTIONS_MODULE = "rapthor.execution.calibrate.plotting_cli"
# Width in pixels of the windows in which WSClean draws a sky model (its default)
WSCLEAN_SINC_WINDOW_PIXELS = 127

CALIBRATION_SOLVE_ARGUMENTS = [
    "msout=",
    "applybeam.type=applybeam",
    "applybeam.usemodeldata=True",
    "applybeam.invert=False",
    "applycal.type=applycal",
    "applycal.correction=phase000",
    "applycal.fastphase.correction=phase000",
    "applycal.fastphase.solset=sol000",
    "applycal.slowgain.correction=amplitude000",
    "applycal.slowgain.solset=sol000",
    "applycal.fulljones.correction=fulljones",
    "applycal.fulljones.solset=sol000",
    "applycal.fulljones.soltab=[amplitude000,phase000]",
    "applycal.normalization.correction=amplitude000",
    "applycal.normalization.solset=sol000",
    "applycal.normalization.usemodeldata=True",
    "applycal.normalization.invert=False",
    # The same normalization, applied to the data instead of the model: it
    # divides the data and multiplies the weights by its square, so that the
    # weighted residuals are those against a scaled model. DDECal's frequency
    # smoothing then also weights each channel by the scaled weights
    "applycal.datanormalization.correction=amplitude000",
    "applycal.datanormalization.solset=sol000",
    "applycal.datanormalization.updateweights=True",
    "avg.type=averager",
    "bdaavg.type=bdaaverager",
    "predict.type=wgridderpredict",
    "solve1.type=ddecal",
    "solve1.usebeammodel=True",
    "solve1.beam_interval=120",
    "solve1.initialsolutions.missingantennabehavior=unit",
    "solve1.applycal.normalization.correction=amplitude000",
    "solve1.applycal.normalization.solset=sol000",
    "solve2.type=ddecal",
    "solve2.initialsolutions.missingantennabehavior=unit",
    "solve2.applycal.normalization.correction=amplitude000",
    "solve2.applycal.normalization.solset=sol000",
    "solve3.type=ddecal",
    "solve3.initialsolutions.missingantennabehavior=unit",
    "solve3.applycal.normalization.correction=amplitude000",
    "solve3.applycal.normalization.solset=sol000",
    "solve4.type=ddecal",
    "solve4.initialsolutions.missingantennabehavior=unit",
    "solve4.applycal.normalization.correction=amplitude000",
    "solve4.applycal.normalization.solset=sol000",
]

IDGCAL_PHASE_ARGUMENTS = [
    "msin.datacolumn=DATA",
    "msout=",
    "steps=[solve]",
    "solve.type=python",
    "solve.python.module=idg.idgcaldpstep_phase_only_dirac",
    "solve.python.class=IDGCalDPStepPhaseOnlyDirac",
    "solve.nrcorrelations=4",
    "solve.subgridsize=32",
    "solve.tapersupport=7",
    "solve.wtermsupport=5",
    "solve.atermsupport=5",
    "solve.solverupdategain=0.5",
    "solve.tolerancepinv=1e-9",
    "solve.polynomialdegphase=2",
    "solve.nr_channels_per_block=30",
    "solve.lbfgshistory=10",
    "solve.lbfgsminibatches=3",
    "solve.lbfgsepochs=3",
]

IDGCAL_PHASE_AND_GAIN_ARGUMENTS = [
    *IDGCAL_PHASE_ARGUMENTS[:4],
    "solve.python.module=idg.idgcaldpstep_rapthor_dirac",
    "solve.python.class=IDGCalDPStepRapthorDirac",
    *IDGCAL_PHASE_ARGUMENTS[6:14],
    "solve.polynomialdegamplitude=2",
    *IDGCAL_PHASE_ARGUMENTS[14:],
]

SOLVE_SLOT_ARGUMENTS = [
    ("h5parm", "h5parm"),
    ("solint", "solint"),
    ("mode", "mode"),
    ("nchan", "nchan"),
    ("solutions_per_direction", "solutions_per_direction"),
    ("llssolver", "llssolver"),
    ("maxiter", "maxiter"),
    ("propagatesolutions", "propagatesolutions"),
    ("initialsolutions_h5parm", "initialsolutions.h5parm"),
    ("initialsolutions_soltab", "initialsolutions.soltab"),
    ("solveralgorithm", "solveralgorithm"),
    ("solverlbfgs_dof", "solverlbfgs.dof"),
    ("solverlbfgs_iter", "solverlbfgs.iter"),
    ("solverlbfgs_minibatches", "solverlbfgs.minibatches"),
    ("datause", "datause"),
    ("stepsize", "stepsize"),
    ("stepsigma", "stepsigma"),
    ("tolerance", "tolerance"),
    ("uvlambdamin", "uvlambdamin"),
    ("smoothness_dd_factors", "smoothness_dd_factors"),
    ("smoothnessconstraint", "smoothnessconstraint"),
    ("smoothnessreffrequency", "smoothnessreffrequency"),
    ("smoothnessrefdistance", "smoothnessrefdistance"),
    ("antennaconstraint", "antennaconstraint"),
    ("correctfreqsmearing", "correctfreqsmearing"),
    ("correcttimesmearing", "correcttimesmearing"),
    ("keepmodel", "keepmodel"),
    ("reusemodel", "reusemodel"),
    ("normalize_h5parm", "applycal.normalization.parmdb"),
    ("applycal_steps", "applycal.steps"),
]


@dataclass(frozen=True)
class CalibrationSolveOptions:
    """DP3 calibration options for one calibration chunk."""

    msin: str
    data_colname: str
    starttime: Optional[str]
    ntimes: int
    steps: str
    solve_slots: list[Mapping[str, object]]
    num_threads: int
    modeldatacolumn: Optional[str] = None
    extradatacolumns: Optional[str] = None
    applycal_steps: Optional[str] = None
    applycal_h5parm: Optional[str] = None
    fulljones_h5parm: Optional[str] = None
    normalize_h5parm: Optional[str] = None
    average_timestep: Optional[int] = None
    average_freqstep: Optional[int] = None
    # The solves use one of every channel_step channels after averaging,
    # starting at first_channel
    channel_step: int = 1
    first_channel: int = 0
    timebase: Optional[object] = None
    maxinterval: Optional[object] = None
    frequencybase: Optional[object] = None
    minchannels: Optional[object] = None
    onebeamperpatch: Optional[bool] = None
    parallelbaselines: Optional[bool] = None
    sagecalpredict: Optional[bool] = None
    sourcedb: Optional[str] = None
    directions: Optional[list[str]] = None
    predict_regions: Optional[str] = None
    predict_images: Optional[list[str]] = None
    use_array_beam: bool = True


@dataclass(frozen=True)
class IdgcalScreenSolveOptions:
    """DP3/IDGCal options for one screen-generation chunk."""

    msin: str
    starttime: str
    ntimes: int
    h5parm: str
    solint_phase: int
    model_images: list[str]
    maxiter: int
    antennaconstraint: str
    num_threads: int
    solint_amplitude: Optional[int] = None


@dataclass(frozen=True)
class DrawModelOptions:
    """WSClean options used to draw calibration model images."""

    skymodel: str
    num_terms: int
    name: str
    ra_dec: list[str]
    frequency_bandwidth: list[object]
    cellsize_deg: object
    imsize: list[int]
    num_threads: int


@dataclass(frozen=True)
class CopyChunkOptions:
    """DP3 options that copy the data of one calibration chunk to a new MS."""

    msin: str
    data_colname: str
    starttime: str
    ntimes: int
    msout: str


@dataclass(frozen=True)
class WscleanPredictOptions:
    """WSClean predict options for one copied calibration MS and facet."""

    msin: str
    region_file: str
    model_column: str
    facet: str
    model_root: str
    channels_out: int
    model_storage_manager: str
    num_threads: int
    beam_interval_s: float
    apply_time_frequency_smearing: bool = False
    temp_dir: Optional[str] = None
    # Reordered data are saved by the predictions of all but the last facet of an
    # MS, and reused by all but the first
    reuse_reordered: bool = False
    save_reordered: bool = False


def build_calibration_solve_command(options: CalibrationSolveOptions) -> list[str]:
    """Build the DP3 calibration solve command for one calibration chunk."""
    beam_mode = _beam_mode(options.use_array_beam)
    # The applybeam step applies the beam to an image-based model, so it must use the
    # same beam as the solve's own prediction from the sky model
    command = [
        "DP3",
        *CALIBRATION_SOLVE_ARGUMENTS,
        f"applybeam.beammode={beam_mode}",
        f"solve1.beammode={beam_mode}",
    ]
    if "null" in parse_steps(options.steps):
        command.append("null.type=null")
    # BDA would average thinned channels as if they were adjacent, so thinned
    # data are averaged in time only. Its minimum number of channels then does
    # not apply, and DP3 would refuse one above the number of thinned channels
    thinned = options.channel_step > 1
    frequencybase = 0.0 if thinned else options.frequencybase
    minchannels = None if thinned else options.minchannels
    steps, channel_step_options = dp3_channel_step_options(
        options.steps,
        average_freqstep=options.average_freqstep or 1,
        channel_step=options.channel_step,
        first_channel=options.first_channel,
    )
    common_options = [
        ("msin", options.msin),
        ("msin.datacolumn", options.data_colname),
        ("msin.extradatacolumns", options.extradatacolumns),
        ("msin.starttime", options.starttime),
        ("msin.ntimes", options.ntimes),
        *channel_step_options,
        ("steps", steps),
        ("applycal.steps", options.applycal_steps),
        ("applycal.parmdb", options.applycal_h5parm),
        ("applycal.fulljones.parmdb", options.fulljones_h5parm),
        ("applycal.normalization.parmdb", options.normalize_h5parm),
        (
            "applycal.datanormalization.parmdb",
            options.normalize_h5parm
            if "datanormalization" in parse_steps(options.applycal_steps or "")
            else None,
        ),
        ("avg.timestep", options.average_timestep),
        ("avg.freqstep", options.average_freqstep),
        ("bdaavg.timebase", options.timebase),
        ("bdaavg.maxinterval", options.maxinterval),
        ("bdaavg.frequencybase", frequencybase),
        ("bdaavg.minchannels", minchannels),
        ("solve1.modeldatacolumns", options.modeldatacolumn),
        ("solve1.onebeamperpatch", options.onebeamperpatch),
        ("solve1.parallelbaselines", options.parallelbaselines),
        ("solve1.sagecalpredict", options.sagecalpredict),
        ("predict.regions", options.predict_regions),
        (
            "predict.images",
            None
            if options.predict_images is None
            else bracketed_list_token(options.predict_images),
        ),
        ("solve1.sourcedb", options.sourcedb),
        ("solve1.directions", options.directions),
    ]
    for prefix, value in common_options:
        append_key_value(command, prefix, value)

    for slot in options.solve_slots:
        slot_index = int(slot["slot"])
        for key, suffix in SOLVE_SLOT_ARGUMENTS:
            append_key_value(command, f"solve{slot_index}.{suffix}", slot.get(key))

    append_key_value(command, "numthreads", options.num_threads)
    return command


def build_draw_model_command(options: DrawModelOptions) -> list[str]:
    """Build the WSClean command that draws calibration model images."""
    return [
        "wsclean",
        "-j",
        str(options.num_threads),
        "-draw-model",
        options.skymodel,
        "-draw-spectral-terms",
        str(options.num_terms),
        "-name",
        options.name,
        "-draw-centre",
        *[str(value) for value in options.ra_dec],
        "-draw-frequencies",
        *[str(value) for value in options.frequency_bandwidth],
        "-size",
        *[str(value) for value in options.imsize],
        "-scale",
        str(options.cellsize_deg),
        "-sinc-window-size",
        str(WSCLEAN_SINC_WINDOW_PIXELS),
    ]


def build_copy_chunk_command(options: CopyChunkOptions) -> list[str]:
    """Build the DP3 command that copies one calibration chunk to a new MS.

    The data column that is read becomes the DATA column of the new MS, and DP3
    copies its record of the beam applied to the data with it.
    """
    return [
        "DP3",
        f"msin={options.msin}",
        f"msin.datacolumn={options.data_colname}",
        f"msin.starttime={options.starttime}",
        f"msin.ntimes={options.ntimes}",
        "steps=[]",
        f"msout={options.msout}",
        "msout.overwrite=True",
    ]


def build_wsclean_predict_command(options: WscleanPredictOptions) -> list[str]:
    """Build the WSClean predict command for one facet over the whole band."""
    command = [
        "wsclean",
        "-j",
        str(options.num_threads),
        "-predict",
        "-facet-regions",
        options.region_file,
        # Multiply the true-sky model by the full beam at each facet, divided by the
        # beam that the Measurement Set records as already applied to the data, so
        # that the model matches the data whatever beam has been applied to them.
        # WSClean reads that record from the DATA column, which holds the data
        # that the solves use.
        "-apply-facet-beam",
        "-facet-beam-update",
        str(options.beam_interval_s),
        # Predict from the model image itself, rather than from a copy resampled to
        # the resolution of the longest baseline, which changed the model by up to 1%
        "-no-min-grid-resolution",
    ]
    append_flag(
        command,
        "-apply-time-frequency-smearing",
        options.apply_time_frequency_smearing,
    )
    append_option_values(command, [("-temp-dir", options.temp_dir)])
    command.extend(
        [
            "-model-column",
            options.model_column,
            "-select-facets",
            options.facet,
            "-name",
            options.model_root,
            "-channels-out",
            str(options.channels_out),
            "-model-storage-manager",
            options.model_storage_manager,
            "-parallel-reordering",
            str(options.num_threads),
        ]
    )
    append_flag(command, "-reuse-reordered", options.reuse_reordered)
    append_flag(command, "-save-reordered", options.save_reordered)
    command.append(options.msin)
    return command


def build_idgcal_solve_phase_command(options: IdgcalScreenSolveOptions) -> list[str]:
    """Build the DP3/IDGCal phase-screen solve command for one chunk."""
    return _idgcal_solve_command(IDGCAL_PHASE_ARGUMENTS, options, include_amplitude=False)


def build_idgcal_solve_phase_and_gain_command(options: IdgcalScreenSolveOptions) -> list[str]:
    """Build the DP3/IDGCal phase-and-gain screen solve command for one chunk."""
    return _idgcal_solve_command(
        IDGCAL_PHASE_AND_GAIN_ARGUMENTS,
        options,
        include_amplitude=True,
    )


def build_collect_h5parms_command(inh5parms: list[str], outputh5parm: str) -> list[str]:
    """Build the h5parm collection command."""
    return [
        "H5parm_collector.py",
        "-c",
        comma_join(inh5parms),
        f"--outh5parm={outputh5parm}",
    ]


def build_plot_solutions_command(
    h5parm: str,
    soltype: str,
    root: Optional[str] = None,
    first_dir: bool = False,
    output_dir: Optional[str] = None,
) -> list[str]:
    """Build the solution plotting command."""
    command = python_module_command(PLOT_SOLUTIONS_MODULE, h5parm, soltype)
    if root is not None:
        command.append(f"--root={root}")
    if first_dir:
        command.append("--first-dir")
    if output_dir is not None:
        command.append(f"--output-dir={output_dir}")
    return command


def _beam_mode(use_array_beam: bool) -> str:
    """Return the DP3 beam mode for the model: array factor or full beam."""
    return "array_factor" if use_array_beam else "full"


def _first_model_image(model_images: list[str]) -> str:
    # IDGCal reads one Stokes I image and uses it at all frequencies, so it gets
    # only term-0, the model at the centre of the band of the data; the higher
    # spectral terms are not used
    if not isinstance(model_images, list) or not model_images:
        raise ValueError("model_images must be a non-empty list")
    return str(model_images[0])


def _idgcal_solve_command(
    dp3_arguments: list[str],
    options: IdgcalScreenSolveOptions,
    *,
    include_amplitude: bool,
) -> list[str]:
    if include_amplitude and options.solint_amplitude is None:
        raise ValueError("solint_amplitude is required for phase-and-gain IDGCal solves")
    command = [
        "DP3",
        *dp3_arguments,
        f"msin={options.msin}",
        f"msin.starttime={options.starttime}",
        f"msin.ntimes={options.ntimes}",
        f"solve.h5parm={options.h5parm}",
        f"solve.solintphase={options.solint_phase}",
    ]
    if include_amplitude:
        command.append(f"solve.solintamplitude={options.solint_amplitude}")
    command.extend(
        [
            f"solve.modelimage={_first_model_image(options.model_images)}",
            f"solve.maxiter={options.maxiter}",
            f"solve.antennaconstraint={options.antennaconstraint}",
            f"numthreads={options.num_threads}",
        ]
    )
    return command
