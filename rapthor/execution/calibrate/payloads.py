"""Serializable payload types for calibration execution."""

from typing import Optional, TypedDict


class CalibrateOutputPayload(TypedDict):
    """Serializable filename/path pair for calibration output h5parms."""

    filename: str
    path: str


class CalibrateSolveSlotPayload(TypedDict, total=False):
    """Serializable payload for one DP3 solve slot inside a calibration chunk."""

    slot: int
    solve_type: str
    solution_label: str
    medium_index: Optional[int]
    h5parm: str
    h5parm_path: str
    solint: int
    mode: str
    nchan: int
    solutions_per_direction: Optional[list[object]]
    smoothness_dd_factors: Optional[list[object]]
    smoothnessconstraint: Optional[object]
    smoothnessreffrequency: Optional[object]
    smoothnessrefdistance: Optional[object]
    antennaconstraint: Optional[object]
    keepmodel: Optional[str]
    reusemodel: Optional[str]
    datause: object
    initialsolutions_h5parm: Optional[str]


class CalibrateChunkPayload(TypedDict, total=False):
    """Serializable payload for one calibration or screen-generation chunk."""

    msin: str
    # Left out of a chunk copied for WSClean prediction, which the solve reads whole.
    # Screen generation, which reads the starttime, never uses the copies.
    starttime: str
    ntimes: int
    output_h5parm: str
    output_h5parm_path: str
    solve1_solint: int
    solve1_nchan: int
    solve_slots: list[CalibrateSolveSlotPayload]
    # Averaging steps of the plain DP3 averager that runs before all other steps.
    average_timestep: int
    average_freqstep: int
    # Channel step and first channel of thinned solves, which use every
    # channel_step-th channel after averaging, and the spacing in Hz of the averaged
    # channels. Left out when all channels are used.
    channel_step: int
    first_channel: int
    channel_spacing: float
    # Number of averaged channels read from first_channel on by the solves of a
    # channel block, and the range [first, stop) of them whose solutions the block
    # keeps. Left out when the solves read the channels to the end of the band.
    channel_count: int
    kept_channels: list[int]
    # The chunk payloads of the channel sets of a chunk split into sets, in set
    # order: interleaved sets (channel_step) or consecutive blocks (channel_count).
    # Left out when the chunk is not split.
    channel_sets: list["CalibrateChunkPayload"]
    bda_maxinterval: object
    bda_minchannels: object
    solint_fast: int
    solint_slow: int


class _CalibrateImagePredictPathPayload(TypedDict, total=False):
    """Image-prediction payload keys that only one prediction path sets."""

    # WSClean prediction only. A total=False base stands in for NotRequired, which
    # the typing module of Python 3.9 and 3.10 lacks
    predict_beam_interval_s: float


class CalibrateImagePredictPayload(_CalibrateImagePredictPathPayload):
    """Serializable payload for calibration image-based prediction setup."""

    skymodel: Optional[str]
    model_image_root: str
    model_image_ra_dec: list[str]
    model_image_imsize: list[int]
    model_image_cellsize: object
    model_image_frequency_bandwidth: list[object]
    max_predict_bandwidth_hz: float
    num_spectral_terms: int
    model_images: list[str]
    ra_mid: object
    dec_mid: object
    facet_region_width_ra: object
    facet_region_width_dec: object
    facet_region_file: str
    facet_region_path: str


class CalibratePayload(TypedDict, total=False):
    """Serializable payload submitted to the calibrate flow."""

    mode: str
    use_array_beam: bool
    calibration_kind: str
    pipeline_working_dir: str
    data_colname: str
    modeldatacolumn: Optional[str]
    dp3_steps: str
    # Stand-alone applycal step (corrects the data before the solves).
    applycal_steps: Optional[str]
    applycal_h5parm: Optional[str]
    fulljones_h5parm: Optional[str]
    normalize_h5parm: Optional[str]
    image_based_predict: bool
    wsclean_predict: bool
    image_predict: Optional[CalibrateImagePredictPayload]
    predict_regions: str
    predict_images: list[str]
    has_slow_gain_solve: bool
    max_threads: int
    # Number of tasks over which the solves are spread, each running its solves at the
    # same time and sharing max_threads among them (None: one task per solve)
    solve_tasks: Optional[int]
    maxiter: int
    llssolver: str
    propagatesolutions: bool
    solveralgorithm: str
    solverlbfgs_dof: float
    solverlbfgs_iter: int
    solverlbfgs_minibatches: int
    stepsize: float
    stepsigma: float
    tolerance: float
    uvlambdamin: float
    correctfreqsmearing: bool
    correcttimesmearing: bool
    collected_h5parms: dict[str, CalibrateOutputPayload]
    combined_h5parm: Optional[CalibrateOutputPayload]
    combined_h5parms: dict[str, CalibrateOutputPayload]
    calibrator_patch_names: list[str]
    calibrator_fluxes: list[float]
    chunks: list[CalibrateChunkPayload]
