import copy
import json
import tempfile
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rapthor.execution.capabilities import PreflightError, PreflightIssue, preflight_execution
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.pipeline.flow import (
    PipelineLifecycleHooks,
    PipelineOperationFactories,
    pipeline_flow,
    run_pipeline,
    run_pipeline_preflight,
    run_pipeline_steps,
)
from rapthor.execution.pipeline.plan import (
    SUPPORTED_PIPELINE_FEATURES,
    collect_pipeline_features,
    needs_concatenate_operation,
)
from rapthor.execution.working_dir_lock import WorkingDirectoryInUse, working_directory_lock
from tests.conftest import _get_test_run_root

FIXTURE_DIR = Path(__file__).parent / "fixtures"
REPO_ROOT = Path(__file__).parents[2]


@dataclass
class SelfcalState:
    converged: bool = False
    diverged: bool = False
    failed: bool = False

    def __iter__(self):
        return iter((self.converged, self.diverged, self.failed))


@dataclass
class RecordingField:
    cycle_number: int = 1
    dde_mode: str = "single"
    epoch_observations: list[list[object]] = field(default_factory=lambda: [[object()]])
    use_array_beam: bool = True
    do_check: bool = False
    do_normalize: bool = False
    make_quv_images: bool = False
    disable_iquv_clean: bool = False
    save_image_cube: bool = False
    save_residual_visibilities: bool = False
    use_mpi: bool = False
    generate_screens: bool = False
    apply_screens: bool = False
    num_patches: int = 1
    max_directions: int = 5
    channel_step: int = 1
    data_colname: str = "DATA"
    observations: list[object] = field(default_factory=list)
    image_cube_stokes_list: list[str] = field(default_factory=lambda: ["I"])
    parset: dict = field(
        default_factory=lambda: {
            "imaging_specific": {"skip_final_major_iteration": True},
            "calibration_specific": {
                "calibration_channel_sets": 1,
                "calibration_channel_split": "interleaved",
                "calibration_channel_block_margin": 1.0,
            },
            "selfcal_channel_step": 1,
        }
    )
    convergence_ratio: float = 1.05
    divergence_ratio: float = 1.25
    failure_ratio: float = 2.0
    events: list[dict] = field(default_factory=list)
    selfcal_result: SelfcalState = field(default_factory=SelfcalState)
    updates: list[tuple] = field(default_factory=list)

    @property
    def working_dir(self):
        return self.parset["dir_working"]

    def update(self, step, index, final_cycle_number=0):
        self.__dict__.update(step)
        self.cycle_number_seen = index
        self.final_cycle_number_seen = final_cycle_number
        self.updates.append((index, final_cycle_number, step.get("peel_outliers")))

    def check_selfcal_progress(self):
        return self.selfcal_result

    def define_normalize_sector(self):
        self.normalization_sector_defined = True

    def define_full_field_sector(self, radius):
        self.full_field_radius = radius
        self.events.append({"operation": "define_full_field_sector", "radius": radius})

    def set_obs_parameters(self, cycle_number=None):
        pass


def _record(field, operation, mode, index):
    event = {
        "operation": operation,
        "mode": mode,
        "index": index,
        "di_h5parm": getattr(field, "di_h5parm_filename", None),
        "dd_h5parm": getattr(field, "dd_h5parm_filename", None),
        "predict_di_output": getattr(field, "predict_di_output_filename", None),
        "field_region_file": getattr(field, "field_region_file", None),
        "image_pol": getattr(field, "image_pol", None),
        "disable_clean": getattr(field, "disable_clean", None),
        "make_image_cube": getattr(field, "make_image_cube", None),
        "make_residual_visibilities": getattr(field, "make_residual_visibilities", None),
        "image_cube_stokes_list": list(getattr(field, "image_cube_stokes_list", [])),
        "generate_screens": getattr(field, "generate_screens", None),
        "apply_screens": getattr(field, "apply_screens", None),
        "skip_final_major_iteration": getattr(field, "skip_final_major_iteration", None),
    }
    field.events.append(event)
    return event


class RecordingPredict:
    def __init__(self, mode, field, index):
        self.mode = mode
        self.field = field
        self.index = index

    def run(self):
        _record(self.field, "predict", self.mode, self.index)
        if self.mode == "di":
            self.field.predict_di_output_filename = f"cycle{self.index}-predict-di.ms"
        else:
            self.field.predict_dd_output_filename = f"cycle{self.index}-predict-dd.ms"


class RecordingCalibrate:
    def __init__(self, mode, field, index):
        self.mode = mode
        self.field = field
        self.index = index

    def run(self):
        _record(self.field, "calibrate", self.mode, self.index)
        if self.mode == "di":
            self.field.di_h5parm_filename = f"cycle{self.index}-di-solutions.h5"
            self.field.h5parm_filename = self.field.di_h5parm_filename
        else:
            self.field.dd_h5parm_filename = f"cycle{self.index}-dd-solutions.h5"
            self.field.h5parm_filename = self.field.dd_h5parm_filename
            self.field.field_region_file = f"cycle{self.index}-field_facets_ds9.reg"


class RecordingImage:
    def __init__(self, field, index):
        self.field = field
        self.index = index

    def run(self):
        _record(self.field, "image", None, self.index)
        self.field.image_region_file = f"cycle{self.index}-sector_facets_ds9.reg"


class RecordingMosaic:
    def __init__(self, field, index):
        self.field = field
        self.index = index

    def run(self):
        _record(self.field, "mosaic", None, self.index)


class RecordingImageNormalize:
    def __init__(self, field, index):
        self.field = field
        self.index = index

    def run(self):
        _record(self.field, "image_normalize", None, self.index)


class RecordingConcatenate:
    def __init__(self, field, index):
        self.field = field
        self.index = index

    def run(self):
        _record(self.field, "concatenate", None, self.index)


class RecordingImageInitial:
    def __init__(self, field):
        self.field = field

    def run(self):
        _record(self.field, "image_initial", None, None)


RECORDING_FACTORIES = PipelineOperationFactories(
    predict=RecordingPredict,
    calibrate=RecordingCalibrate,
    image=RecordingImage,
    mosaic=RecordingMosaic,
    image_normalize=RecordingImageNormalize,
    concatenate=RecordingConcatenate,
    image_initial=RecordingImageInitial,
)


def _run_prefect_pipeline(parset, strategy_steps, field_updates=None):
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=strategy_steps,
        supported_features=SUPPORTED_PIPELINE_FEATURES,
        field_updates=field_updates or {},
    )
    field = run_pipeline(
        "input.parset",
        logging_level="debug",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
        execution_config=ExecutionConfig(task_runner="sync"),
    )
    return {
        "field": field,
        "read_files": lifecycle.read_files,
        "logging_levels": lifecycle.logging_levels,
    }


STRATEGY_CASES = [
    pytest.param(
        {"di": ["fast_phase", "medium_phase"]},
        [
            ("predict", "di"),
            ("calibrate", "di"),
            ("image", None),
            ("mosaic", None),
        ],
        {
            "image_di_h5parm": "cycle1-di-solutions.h5",
            "image_dd_h5parm": None,
        },
        id="di-only",
    ),
    pytest.param(
        {"dd": ["fast_phase", "medium_phase"]},
        [
            ("calibrate", "dd"),
            ("image", None),
            ("mosaic", None),
        ],
        {
            "image_di_h5parm": None,
            "image_dd_h5parm": "cycle1-dd-solutions.h5",
            "image_region_file": "cycle1-field_facets_ds9.reg",
        },
        id="dd-only",
    ),
    pytest.param(
        {"di": ["fast_phase", "medium_phase"], "dd": ["fast_phase", "medium_phase"]},
        [
            ("predict", "di"),
            ("calibrate", "di"),
            ("calibrate", "dd"),
            ("image", None),
            ("mosaic", None),
        ],
        {
            "calibrate_dd_di_h5parm": "cycle1-di-solutions.h5",
            "image_di_h5parm": "cycle1-di-solutions.h5",
            "image_dd_h5parm": "cycle1-dd-solutions.h5",
            "image_region_file": "cycle1-field_facets_ds9.reg",
        },
        id="di-then-dd",
    ),
    pytest.param(
        {"dd": ["fast_phase", "medium_phase"], "di": ["fast_phase", "medium_phase"]},
        [
            ("calibrate", "dd"),
            ("predict", "di"),
            ("calibrate", "di"),
            ("image", None),
            ("mosaic", None),
        ],
        {
            "predict_di_dd_h5parm": "cycle1-dd-solutions.h5",
            "image_di_h5parm": "cycle1-di-solutions.h5",
            "image_dd_h5parm": "cycle1-dd-solutions.h5",
            "image_region_file": "cycle1-field_facets_ds9.reg",
        },
        id="dd-then-di",
    ),
]


def _single_step(calibration_strategy, **updates):
    step = {
        "do_calibrate": True,
        "do_predict": False,
        "do_image": True,
        "calibration_strategy": calibration_strategy,
    }
    step.update(updates)
    return step


def _image_step(**updates):
    step = {
        "do_calibrate": False,
        "do_predict": False,
        "do_image": True,
        "do_check": False,
        "peel_outliers": False,
        "peel_bright_sources": False,
    }
    step.update(updates)
    return step


def _pipeline_parset(**updates):
    parset = {
        # The pipeline locks its working directory, so each test needs its own
        "dir_working": tempfile.mkdtemp(prefix="pipeline-flow-", dir=_get_test_run_root()),
        "strategy": "test-strategy",
        "generate_initial_skymodel": False,
        "download_initial_skymodel": False,
        "generate_initial_skymodel_radius": 3.0,
        "generate_initial_skymodel_data_fraction": 0.25,
        "final_data_fraction": 1.0,
        "ntimes_to_repeat_final_cycle": 0,
        "input_h5parm": "input-solutions.h5",
        "input_fulljones_h5parm": None,
        "input_skymodel": None,
        "selfcal_channel_step": 1,
        "imaging_specific": {"skip_final_major_iteration": True},
        "calibration_specific": {
            "calibration_channel_sets": 1,
            "calibration_channel_split": "interleaved",
            "calibration_channel_block_margin": 1.0,
        },
    }
    parset.update(updates)
    return parset


def _merge_feature_matrix():
    return json.loads((FIXTURE_DIR / "supported_merge_feature_matrix.json").read_text())


def _execution_config_from_matrix(entry):
    return ExecutionConfig(**entry.get("execution_config", {"task_runner": "sync"}))


@dataclass
class RecordingPipelineLifecycle:
    parset: dict
    strategy_steps: list[dict]
    final_pass: bool = True
    supported_features: set[str] | None = None
    epoch_observations: list[list[object]] = field(default_factory=lambda: [[object()]])
    read_files: list[object] = field(default_factory=list)
    prepared: list[dict] = field(default_factory=list)
    logging_levels: list[str] = field(default_factory=list)
    preflight_features: set[str] = field(default_factory=set)
    field_updates: dict = field(default_factory=dict)
    field: object = None

    def hooks(self):
        return PipelineLifecycleHooks(
            read_parset=self.read_parset,
            prepare_run=self.prepare_run,
            set_logging_level=self.set_logging_level,
            build_field=self.build_field,
            set_strategy=self.set_strategy,
            validate_strategy=self.validate_strategy,
            preflight_execution=self.preflight_execution,
            chunk_observations=self.chunk_observations,
            rechunk_observations=self.rechunk_observations,
            do_final_pass=self.do_final_pass,
            make_report=self.make_report,
        )

    def read_parset(self, parset_file):
        self.read_files.append(parset_file)
        return self.parset

    def prepare_run(self, parset):
        self.prepared.append(parset)

    def set_logging_level(self, logging_level):
        self.logging_levels.append(logging_level)

    def build_field(self, parset):
        self.field = RecordingField(parset=parset, epoch_observations=self.epoch_observations)
        for name, value in self.field_updates.items():
            setattr(self.field, name, value)
        return self.field

    def set_strategy(self, field):
        field.events.append({"operation": "set_strategy"})
        return self.strategy_steps

    def validate_strategy(self, strategy_steps, parset):
        self.field.events.append(
            {"operation": "validate_strategy", "step_count": len(strategy_steps)}
        )

    def preflight_execution(self, field, strategy_steps, execution_config, requested_features):
        self.preflight_features = set(requested_features)
        field.events.append(
            {
                "operation": "preflight",
                "feature_count": len(requested_features),
                "task_runner": execution_config.task_runner,
            }
        )
        preflight_execution(
            execution_config,
            requested_features=requested_features,
            supported_features=self.supported_features,
        )

    def chunk_observations(self, field, steps, data_fraction=None, shared_steps=None):
        field.events.append(
            {
                "operation": "chunk",
                "channel_step": field.channel_step,
                "step_count": len(steps),
                "shared_step_count": len(shared_steps or steps),
                "data_fraction": data_fraction,
            }
        )

    def rechunk_observations(self, field, steps, index):
        field.events.append(
            {
                "operation": "rechunk",
                # The cycle number, as recorded by the operations
                "index": index + 1,
                "step_count": len(steps),
            }
        )

    def do_final_pass(self, field, selfcal_steps, final_step):
        field.events.append(
            {
                "operation": "do_final_pass",
                "selfcal_step_count": len(selfcal_steps),
                "final_do_image": final_step["do_image"],
            }
        )
        return self.final_pass

    def make_report(self, field):
        field.events.append({"operation": "report"})


def _assert_strategy_handoffs(field, expected_order, expected_handoffs):
    assert [(event["operation"], event["mode"]) for event in field.events] == expected_order

    image_event = next(event for event in field.events if event["operation"] == "image")
    assert image_event["di_h5parm"] == expected_handoffs["image_di_h5parm"]
    assert image_event["dd_h5parm"] == expected_handoffs["image_dd_h5parm"]
    if "image_region_file" in expected_handoffs:
        assert image_event["field_region_file"] == expected_handoffs["image_region_file"]

    predict_di_events = [
        event for event in field.events if event["operation"] == "predict" and event["mode"] == "di"
    ]
    if "predict_di_dd_h5parm" in expected_handoffs:
        assert predict_di_events[0]["dd_h5parm"] == expected_handoffs["predict_di_dd_h5parm"]

    calibrate_dd_events = [
        event
        for event in field.events
        if event["operation"] == "calibrate" and event["mode"] == "dd"
    ]
    if "calibrate_dd_di_h5parm" in expected_handoffs:
        assert calibrate_dd_events[0]["di_h5parm"] == expected_handoffs["calibrate_dd_di_h5parm"]


@pytest.mark.parametrize("calibration_strategy, expected_order, expected_handoffs", STRATEGY_CASES)
def test_run_pipeline_steps_calibration_strategy_handoffs(
    calibration_strategy, expected_order, expected_handoffs
):
    field = RecordingField()

    run_pipeline_steps(
        field,
        [_single_step(calibration_strategy)],
        operation_factories=RECORDING_FACTORIES,
    )

    _assert_strategy_handoffs(field, expected_order, expected_handoffs)


def test_run_pipeline_preflight_checks_calibration_memory_for_each_cycle(monkeypatch):
    calls = []
    field = RecordingField(max_directions=4)
    steps = [
        {"do_calibrate": True, "max_directions": 3},
        {"do_calibrate": False},
    ]
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.preflight_execution",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.check_calibration_memory",
        lambda field, cycle, directions, step: calls.append((cycle, directions, step)),
    )

    run_pipeline_preflight(field, steps, ExecutionConfig(task_runner="sync"), set())

    assert calls == [(1, 3, steps[0]), (2, 4, steps[1])]


@pytest.mark.parametrize("supported", [True, False])
@pytest.mark.parametrize(
    "selfcal_channel_step, channel_sets, split, expected_option",
    [
        pytest.param(2, 1, "interleaved", "selfcal_channel_step", id="thinning"),
        pytest.param(1, 2, "interleaved", "calibration_channel_sets", id="channel-sets"),
        pytest.param(
            2, 2, "interleaved", "selfcal_channel_step and calibration_channel_sets", id="both"
        ),
        # Consecutive blocks are plain channel ranges, which every DP3 reads
        pytest.param(2, 2, "blocks", "selfcal_channel_step", id="thinning-and-blocks"),
    ],
)
def test_run_pipeline_preflight_checks_that_dp3_can_thin_channels(
    monkeypatch, supported, selfcal_channel_step, channel_sets, split, expected_option
):
    """A DP3 without the channel step would solve and image all channels."""
    probed = []
    field = RecordingField(
        data_colname="CORRECTED_DATA", observations=[SimpleNamespace(ms_filename="input.ms")]
    )
    field.parset["selfcal_channel_step"] = selfcal_channel_step
    field.parset["calibration_specific"]["calibration_channel_sets"] = channel_sets
    field.parset["calibration_specific"]["calibration_channel_split"] = split
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.preflight_execution", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.check_calibration_memory", lambda *args: None
    )
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.check_dp3_channel_step",
        lambda msin, data_colname, option: (
            probed.append((msin, data_colname))
            or (
                None
                if supported
                else PreflightIssue("dp3_missing_channel_step", "no chanstep", option)
            )
        ),
    )
    steps = [{"do_calibrate": True}]

    if supported:
        run_pipeline_preflight(field, steps, ExecutionConfig(task_runner="sync"), set())
    else:
        with pytest.raises(PreflightError) as exc:
            run_pipeline_preflight(field, steps, ExecutionConfig(task_runner="sync"), set())
        assert [(issue.code, issue.option) for issue in exc.value.issues] == [
            ("dp3_missing_channel_step", expected_option)
        ]
        assert "no chanstep" in exc.value.issues[0].message
    # DP3 reads the data column of the run, which the input may hold alone
    assert probed == [("input.ms", "CORRECTED_DATA")]


@pytest.mark.parametrize(
    "selfcal_channel_step, channel_sets, split, steps",
    [
        pytest.param(1, 1, "interleaved", [{"do_calibrate": True}], id="all-channels"),
        # The preflight before the concatenation, which uses all channels
        pytest.param(2, 1, "interleaved", [], id="no-steps"),
        pytest.param(1, 2, "interleaved", [], id="no-steps-with-channel-sets"),
        # Consecutive blocks need no special DP3
        pytest.param(1, 2, "blocks", [{"do_calibrate": True}], id="channel-blocks"),
    ],
)
def test_run_pipeline_preflight_does_not_probe_dp3_without_thinned_steps(
    monkeypatch, selfcal_channel_step, channel_sets, split, steps
):
    field = RecordingField()
    field.parset["selfcal_channel_step"] = selfcal_channel_step
    field.parset["calibration_specific"]["calibration_channel_sets"] = channel_sets
    field.parset["calibration_specific"]["calibration_channel_split"] = split
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.preflight_execution", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.check_calibration_memory", lambda *args: None
    )
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.check_dp3_channel_step",
        lambda *args, **kwargs: pytest.fail("DP3 was probed"),
    )

    run_pipeline_preflight(field, steps, ExecutionConfig(task_runner="sync"), set())


def test_run_pipeline_steps_checks_resolved_memory_before_calibration(monkeypatch):
    calls = []
    field = RecordingField()
    field.set_obs_parameters = lambda cycle_number: calls.append(("resolve", cycle_number))
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.check_calibration_memory",
        lambda checked_field, cycle, directions: calls.append(
            ("memory", checked_field, cycle, directions)
        ),
    )

    run_pipeline_steps(
        field,
        [_single_step({"dd": ["fast_phase"]}, do_image=False)],
        operation_factories=RECORDING_FACTORIES,
    )

    assert calls == [("resolve", 1), ("memory", field, 1, 1)]


def test_run_pipeline_steps_stops_after_selfcal_converges():
    field = RecordingField(selfcal_result=SelfcalState(converged=True))
    steps = [
        _single_step({"dd": ["fast_phase"]}, do_check=True),
        _single_step({"di": ["fast_phase"]}, do_check=True),
    ]

    run_pipeline_steps(field, steps, operation_factories=RECORDING_FACTORIES)

    assert [(event["operation"], event["mode"]) for event in field.events] == [
        ("calibrate", "dd"),
        ("image", None),
        ("mosaic", None),
    ]
    assert field.selfcal_state.converged is True
    assert field.cycle_number == 1


def test_run_pipeline_steps_final_cycles_keep_the_selfcal_result():
    """The final cycles do not check convergence, so they keep the result of selfcal."""
    field = RecordingField(selfcal_result=SelfcalState(converged=True))
    steps = [
        _single_step({"dd": ["fast_phase"]}, do_check=False),
        _single_step({"dd": ["fast_phase"]}, do_check=True),
    ]
    run_pipeline_steps(field, steps, operation_factories=RECORDING_FACTORIES)

    for final_cycle_number in (1, 2):
        field.cycle_number += 1
        run_pipeline_steps(
            field,
            [_single_step({"dd": ["fast_phase"]}, do_check=False)],
            final_cycle_number=final_cycle_number,
            operation_factories=RECORDING_FACTORIES,
        )

    assert field.selfcal_state.converged is True
    assert field.selfcal_cycle_number == 2
    assert field.cycle_number == 4


@pytest.mark.parametrize(
    "selfcal_state, expected_flag",
    [
        pytest.param(SelfcalState(diverged=True), "diverged", id="diverged"),
        pytest.param(SelfcalState(failed=True), "failed", id="failed"),
    ],
)
def test_run_pipeline_steps_stops_after_selfcal_diverges_or_fails(selfcal_state, expected_flag):
    field = RecordingField(selfcal_result=selfcal_state)
    steps = [
        _single_step({"dd": ["fast_phase"]}, do_check=True),
        _single_step({"di": ["fast_phase"]}, do_check=True),
    ]

    run_pipeline_steps(field, steps, operation_factories=RECORDING_FACTORIES)

    assert [(event["operation"], event["mode"]) for event in field.events] == [
        ("calibrate", "dd"),
        ("image", None),
        ("mosaic", None),
    ]
    assert getattr(field.selfcal_state, expected_flag) is True
    assert field.cycle_number == 1


def test_collect_pipeline_features_describes_strategy_and_runtime_options():
    parset = _pipeline_parset(
        generate_initial_skymodel=True,
        ntimes_to_repeat_final_cycle=1,
        imaging_specific={
            "skip_final_major_iteration": True,
            "shared_facet_rw": "True",
            "use_mpi": "True",
        },
    )
    field = RecordingField(
        dde_mode="hybrid",
        epoch_observations=[["obs-a", "obs-b"]],
        make_quv_images=True,
        disable_iquv_clean=True,
        save_image_cube=True,
        use_mpi=True,
        parset=parset,
    )
    steps = [
        _single_step(
            {"dd": ["fast_phase"], "di": ["full_jones"]},
            do_predict=True,
            do_normalize=True,
            do_check=True,
            peel_outliers=True,
            peel_bright_sources=True,
        ),
        _image_step(),
    ]

    features = collect_pipeline_features(field, steps, parset)

    assert {
        "calibration",
        "calibration_dd",
        "calibration_di",
        "calibration_dd_then_di",
        "clean_disabled_full_stokes",
        "concatenate",
        "final_cycle",
        "full_stokes_imaging",
        "hybrid_screens",
        "image",
        "image_cube",
        "initial_skymodel",
        "mpi_wsclean",
        "normalize",
        "peel_bright_sources",
        "peel_outliers",
        "predict_dd",
        "repeat_final_cycle",
        "selfcal",
        "selfcal_check",
        "shared_facet_rw",
        "solve_dd_fast_phase",
        "solve_di_full_jones",
    } <= features


@pytest.mark.parametrize(
    "strategy_setting",
    [{}, {"calibration_strategy": None}, {"calibration_strategy": {}}],
    ids=["missing", "none", "empty"],
)
def test_collect_pipeline_features_resolves_default_calibration_strategy(strategy_setting):
    steps = [{"do_calibrate": True, **strategy_setting}]

    features = collect_pipeline_features(RecordingField(), steps, {})

    assert features == {
        "calibration",
        "calibration_dd",
        "solve_dd_fast_phase",
        "solve_dd_medium_phase",
        "solve_dd_slow_gains",
        "final_cycle",
    }
    assert steps == [{"do_calibrate": True, **strategy_setting}]


def test_collect_pipeline_features_keeps_explicit_empty_solve_lists():
    steps = [{"do_calibrate": True, "calibration_strategy": {"di": [], "dd": []}}]

    assert collect_pipeline_features(RecordingField(), steps, {}) == {"calibration", "final_cycle"}


def test_supported_merge_feature_matrix_entries_pass_process_preflight():
    matrix = _merge_feature_matrix()

    assert matrix["supported"], "The supported merge matrix must not be empty"
    for entry in matrix["supported"]:
        features = set(entry["features"])
        fixture_paths = [REPO_ROOT / fixture_ref for fixture_ref in entry["fixture_refs"]]

        assert features <= SUPPORTED_PIPELINE_FEATURES, entry["id"]
        assert fixture_paths, entry["id"]
        assert all(path.exists() for path in fixture_paths), entry["id"]
        assert entry["test_types"], entry["id"]

        preflight_execution(
            _execution_config_from_matrix(entry),
            requested_features=features,
            supported_features=SUPPORTED_PIPELINE_FEATURES,
        )


def test_deferred_merge_feature_matrix_entries_fail_process_preflight():
    matrix = _merge_feature_matrix()

    assert matrix["deferred"], "The deferred merge matrix must not be empty"
    for entry in matrix["deferred"]:
        fixture_paths = [REPO_ROOT / fixture_ref for fixture_ref in entry["fixture_refs"]]

        assert fixture_paths, entry["id"]
        assert all(path.exists() for path in fixture_paths), entry["id"]
        assert entry["expected_issue_codes"], entry["id"]
        assert entry["test_types"], entry["id"]

        with pytest.raises(PreflightError) as exc:
            preflight_execution(
                _execution_config_from_matrix(entry),
                requested_features=entry["features"],
                supported_features=SUPPORTED_PIPELINE_FEATURES,
            )

        assert [issue.code for issue in exc.value.issues] == entry["expected_issue_codes"]


def test_run_pipeline_preflight_rejects_unsupported_feature_before_operations():
    parset = _pipeline_parset()
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step(do_normalize=True)],
        supported_features={"final_cycle", "image"},
    )

    with pytest.raises(PreflightError) as exc:
        run_pipeline(
            "input.parset",
            operation_factories=RECORDING_FACTORIES,
            lifecycle_hooks=lifecycle.hooks(),
            execution_config=ExecutionConfig(task_runner="sync"),
        )

    assert exc.value.issues[0].code == "unsupported_feature"
    assert "normalize" in exc.value.issues[0].message
    assert "normalize" in lifecycle.preflight_features
    assert [
        event["operation"]
        for event in lifecycle.field.events
        if event["operation"] in {"image_normalize", "image", "mosaic"}
    ] == []


def test_run_pipeline_preflight_rejects_runtime_before_operations():
    parset = _pipeline_parset()
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
    )

    with pytest.raises(PreflightError) as exc:
        run_pipeline(
            "input.parset",
            operation_factories=RECORDING_FACTORIES,
            lifecycle_hooks=lifecycle.hooks(),
            execution_config=ExecutionConfig(task_runner="sync", use_container=True),
        )

    assert exc.value.issues[0].code == "unsupported_container"
    assert [
        event["operation"]
        for event in lifecycle.field.events
        if event["operation"] in {"image", "mosaic"}
    ] == []


@pytest.mark.parametrize(
    ("epoch_observations", "use_array_beam", "expected"),
    [
        ([["obs-a"]], True, False),
        ([["obs-a", "obs-b"]], True, True),
        ([["obs-a"]], False, True),
    ],
    ids=["single-ms-array-beam", "bands-to-concatenate", "full-beam"],
)
def test_run_pipeline_runs_concatenate_to_concatenate_or_undo_the_beam(
    epoch_observations, use_array_beam, expected
):
    """With the full beam, the Concatenate operation also runs when no epoch is
    concatenated: it undoes the beam applied to the input data, so that calibration and
    prediction treat the data alike whether or not they are concatenated."""
    lifecycle = RecordingPipelineLifecycle(
        parset=_pipeline_parset(),
        strategy_steps=[_image_step()],
        epoch_observations=epoch_observations,
        field_updates={"use_array_beam": use_array_beam},
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
        execution_config=ExecutionConfig(task_runner="sync"),
    )

    concatenated = [event for event in field.events if event["operation"] == "concatenate"]
    assert len(concatenated) == (1 if expected else 0)
    assert ("concatenate" in lifecycle.preflight_features) is expected
    assert needs_concatenate_operation(field) is expected


def _finished_operations(parset, *names):
    pipelines_dir = Path(parset["dir_working"]) / "pipelines"
    for name in names:
        (pipelines_dir / name).mkdir(parents=True)
        (pipelines_dir / name / ".done").touch()


@pytest.mark.parametrize(
    ("finished_operations", "refused"),
    [
        (["calibrate_1", "predict_1", "image_1"], True),
        (["concatenate_1", "calibrate_1"], False),
    ],
    ids=["started-without-concatenate", "concatenate-finished-first"],
)
def test_run_pipeline_resumes_a_full_beam_run_only_if_concatenate_finished_first(
    finished_operations, refused
):
    """A full-beam run is resumed in a working directory with finished operations.

    If Concatenate did not finish there, the run was started without it, by an earlier
    version of Rapthor or with the array beam, so the finished operations used the data
    with the beam still applied, which Concatenate would change. Rapthor then stops
    before running anything and names them. If Concatenate finished, the run resumes:
    as on any resumed run, every operation is called in turn, and the finished ones,
    here concatenate_1 and calibrate_1, only reload their outputs.
    """
    parset = _pipeline_parset()
    _finished_operations(parset, *finished_operations)
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
        field_updates={"use_array_beam": False},
    )
    expectation = (
        pytest.raises(ValueError, match=rf"{', '.join(finished_operations)}.*rapthor -r")
        if refused
        else nullcontext()
    )

    with expectation:
        run_pipeline(
            "input.parset",
            operation_factories=RECORDING_FACTORIES,
            lifecycle_hooks=lifecycle.hooks(),
            execution_config=ExecutionConfig(task_runner="sync"),
        )

    concatenated = any(event["operation"] == "concatenate" for event in lifecycle.field.events)
    assert concatenated is not refused


def test_run_pipeline_preflight_supports_shared_facet_rw():
    parset = _pipeline_parset(
        imaging_specific={"skip_final_major_iteration": True, "shared_facet_rw": "True"}
    )
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
        execution_config=ExecutionConfig(task_runner="sync"),
    )

    assert field is lifecycle.field
    assert "shared_facet_rw" in lifecycle.preflight_features
    assert [
        event["operation"] for event in field.events if event["operation"] in {"image", "mosaic"}
    ] == ["image", "mosaic"]


def test_run_pipeline_syncs_effective_execution_config_to_operation_parset():
    parset = _pipeline_parset(
        cluster_specific={
            "prefect_task_runner": "local_dask",
            "dask_scheduler": None,
            "dask_dashboard_address": None,
        }
    )
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
    )
    execution_config = ExecutionConfig(
        task_runner="external_dask",
        dask_scheduler="tcp://127.0.0.1:8786",
        dask_dashboard_address=":8787",
        local_dask_workers=2,
        cpus_per_task=4,
        run_tags=("demo", "rich"),
        local_scratch_dir="/configured/scratch",
        keep_temporary_files=True,
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
        execution_config=execution_config,
    )

    assert field.parset["cluster_specific"]["prefect_task_runner"] == "external_dask"
    assert field.parset["cluster_specific"]["dask_scheduler"] == "tcp://127.0.0.1:8786"
    assert field.parset["cluster_specific"]["dask_dashboard_address"] == ":8787"
    assert field.parset["cluster_specific"]["prefect_run_tags"] == "demo,rich"
    assert field.parset["cluster_specific"]["local_dask_workers"] == 2
    assert field.parset["cluster_specific"]["cpus_per_task"] == 4
    operation_config = ExecutionConfig.from_parset(field.parset)
    assert operation_config.local_scratch_dir == "/configured/scratch"
    assert operation_config.keep_temporary_files is True


def test_run_pipeline_lifecycle_runs_initial_selfcal_and_repeated_final_cycles():
    parset = _pipeline_parset(
        generate_initial_skymodel=True,
        ntimes_to_repeat_final_cycle=1,
    )
    strategy_steps = [
        _single_step(
            {"di": ["fast_phase"]},
            peel_outliers=True,
            peel_bright_sources=False,
        ),
        _image_step(),
    ]
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=strategy_steps,
        epoch_observations=[["obs-a", "obs-b"]],
    )

    field = run_pipeline(
        "input.parset",
        logging_level="debug",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
    )

    assert field is lifecycle.field
    assert lifecycle.read_files == ["input.parset"]
    assert lifecycle.logging_levels == ["debug"]
    assert field.full_field_radius == parset["generate_initial_skymodel_radius"]
    assert field.do_final is True
    assert field.cycle_number == 3

    operation_events = [
        event
        for event in field.events
        if event["operation"]
        in {
            "concatenate",
            "image_initial",
            "predict",
            "calibrate",
            "image",
            "mosaic",
        }
    ]
    assert [
        (event["operation"], event.get("mode"), event.get("index")) for event in operation_events
    ] == [
        ("concatenate", None, 1),
        ("image_initial", None, None),
        ("predict", "di", 1),
        ("calibrate", "di", 1),
        ("image", None, 1),
        ("mosaic", None, 1),
        ("image", None, 2),
        ("mosaic", None, 2),
        ("image", None, 3),
        ("mosaic", None, 3),
    ]

    chunk_events = [event for event in field.events if event["operation"] == "chunk"]
    assert [(event["step_count"], event["data_fraction"]) for event in chunk_events] == [
        (0, parset["generate_initial_skymodel_data_fraction"]),
        # Selfcal chooses its own amount of data
        (1, None),
        (1, parset["final_data_fraction"]),
    ]
    assert field.events[-1]["operation"] == "report"


def test_run_pipeline_thins_the_channels_of_selfcal_but_not_of_the_final_cycle():
    """The initial sky model and selfcal use the channels that selfcal_channel_step
    chooses; the final cycles use all channels."""
    parset = _pipeline_parset(
        generate_initial_skymodel=True, ntimes_to_repeat_final_cycle=1, selfcal_channel_step=4
    )
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_single_step({"dd": ["fast_phase"]}, peel_outliers=False), _image_step()],
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
    )

    chunks = [event for event in field.events if event["operation"] == "chunk"]
    assert [(event["data_fraction"], event["channel_step"]) for event in chunks] == [
        (parset["generate_initial_skymodel_data_fraction"], 4),
        (None, 4),
        (parset["final_data_fraction"], 1),
    ]
    assert field.channel_step == 1


def _channel_options_parset(
    selfcal_channel_step=1, channel_sets=1, split="interleaved", block_margin=1.0
):
    return _pipeline_parset(
        selfcal_channel_step=selfcal_channel_step,
        calibration_specific={
            "calibration_channel_sets": channel_sets,
            "calibration_channel_split": split,
            "calibration_channel_block_margin": block_margin,
        },
    )


@pytest.mark.parametrize(
    "record, options, expected_message",
    [
        pytest.param(None, (2, 1), r"selfcal_channel_step = 1 \(now 2\)", id="no-record"),
        pytest.param({}, (2, 1), r"selfcal_channel_step = 1 \(now 2\)", id="not-recorded"),
        pytest.param(
            {"selfcal_channel_step": 2},
            (1, 1),
            r"selfcal_channel_step = 2 \(now 1\)",
            id="thinned-before",
        ),
        pytest.param(
            {"selfcal_channel_step": 2},
            (4, 1),
            r"selfcal_channel_step = 2 \(now 4\)",
            id="other-step",
        ),
        # A record without the channel sets was written before they existed
        pytest.param(
            {"selfcal_channel_step": 1},
            (1, 2),
            r"calibration_channel_sets = 1 \(now 2\)",
            id="channel-sets",
        ),
        # A record without the split method was written when the sets were always
        # interleaved
        pytest.param(
            {"selfcal_channel_step": 1, "calibration_channel_sets": 2},
            (1, 2, "blocks"),
            r"calibration_channel_split = interleaved \(now blocks\)",
            id="channel-blocks",
        ),
        pytest.param(
            {
                "selfcal_channel_step": 1,
                "calibration_channel_sets": 2,
                "calibration_channel_split": "blocks",
            },
            (1, 2, "blocks", 0.5),
            r"calibration_channel_block_margin = 1.0 \(now 0.5\)",
            id="block-margin",
        ),
    ],
)
def test_run_pipeline_refuses_to_resume_with_other_channel_options(
    record, options, expected_message
):
    """Products of a run with another channel step hold other channels, and solutions
    merged from other channel sets differ. Runs without a record of an option used its
    first default."""
    parset = _channel_options_parset(*options)
    _finished_operations(parset, "calibrate_1")
    if record is not None:
        (Path(parset["dir_working"]) / "pipelines" / "channel_options.json").write_text(
            json.dumps(record)
        )
    lifecycle = RecordingPipelineLifecycle(parset=parset, strategy_steps=[_image_step()])

    with pytest.raises(ValueError, match=rf"{expected_message}.*calibrate_1.*rapthor -r"):
        run_pipeline(
            "input.parset",
            operation_factories=RECORDING_FACTORIES,
            lifecycle_hooks=lifecycle.hooks(),
        )


@pytest.mark.parametrize("started", [(), ("concatenate_1",)])
def test_run_pipeline_records_the_channel_options_of_a_new_run(started):
    parset = _channel_options_parset(selfcal_channel_step=2, channel_sets=4, split="blocks")
    _finished_operations(parset, *started)
    lifecycle = RecordingPipelineLifecycle(parset=parset, strategy_steps=[_image_step()])

    run_pipeline(
        "input.parset", operation_factories=RECORDING_FACTORIES, lifecycle_hooks=lifecycle.hooks()
    )
    # A resumed run with the same options is accepted
    _finished_operations(parset, "image_1")
    run_pipeline(
        "input.parset", operation_factories=RECORDING_FACTORIES, lifecycle_hooks=lifecycle.hooks()
    )

    record = Path(parset["dir_working"]) / "pipelines" / "channel_options.json"
    assert json.loads(record.read_text()) == {
        "selfcal_channel_step": 2,
        "calibration_channel_sets": 4,
        "calibration_channel_split": "blocks",
        "calibration_channel_block_margin": 1.0,
    }


def test_run_pipeline_repeats_final_cycle_on_the_data_of_the_cycle_before():
    """Only the first final cycle starts again from the input data, with the outlier
    peeling of the first selfcal cycle; its repeats reuse the data before them."""
    parset = _pipeline_parset(ntimes_to_repeat_final_cycle=2)
    selfcal_steps = [_single_step({"dd": ["fast_phase"]}, do_check=True, peel_outliers=True)] * 3
    final_step = _single_step({"dd": ["fast_phase"]}, do_check=False, peel_outliers=False)
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[*selfcal_steps, final_step],
        # Selfcal stops after its first cycle
        field_updates={"selfcal_result": SelfcalState(converged=True)},
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
    )

    assert field.updates == [(1, 0, True), (2, 1, True), (3, 2, True), (4, 3, True)]
    # The data is chunked for the only selfcal cycle run and for the first final cycle
    chunks = [event["data_fraction"] for event in field.events if event["operation"] == "chunk"]
    assert chunks == [None, parset["final_data_fraction"]]
    calibrated = [event["index"] for event in field.events if event["operation"] == "calibrate"]
    assert calibrated == [1, 2, 3, 4]


def test_run_pipeline_chunks_each_selfcal_cycle_before_it_starts():
    """The first selfcal cycle is chunked sharing the chunks of all of selfcal.
    Each later cycle is passed to the re-chunk hook before it starts, and runs with
    its own step. The flow leaves the strategy unchanged."""
    parset = _pipeline_parset()
    selfcal_steps = [
        _single_step({"dd": ["fast_phase"]}, peel_outliers=True),
        _single_step({"dd": ["fast_phase", "medium_phase"]}, peel_outliers=False),
        _single_step({"dd": ["fast_phase", "medium_phase", "slow_gains"]}, peel_outliers=False),
    ]
    strategy_steps = [*selfcal_steps, _image_step()]
    original_strategy = copy.deepcopy(strategy_steps)
    lifecycle = RecordingPipelineLifecycle(
        parset=parset, strategy_steps=strategy_steps, final_pass=False
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
    )

    events = [
        (event["operation"], event.get("index"), event.get("data_fraction"))
        for event in field.events
        if event["operation"] in {"chunk", "rechunk", "calibrate"}
    ]
    assert events == [
        ("chunk", None, None),
        ("calibrate", 1, None),
        ("rechunk", 2, None),
        ("calibrate", 2, None),
        ("rechunk", 3, None),
        ("calibrate", 3, None),
    ]
    # The first cycle is chunked for its own solves, sharing the chunks of all selfcal
    # steps; the later cycles receive all of the steps with their index
    chunks = [event for event in field.events if event["operation"] == "chunk"]
    assert [(event["step_count"], event["shared_step_count"]) for event in chunks] == [(1, 3)]
    rechunks = [event for event in field.events if event["operation"] == "rechunk"]
    assert [event["step_count"] for event in rechunks] == [3, 3]
    assert field.updates == [(1, 0, True), (2, 0, False), (3, 0, False)]
    assert strategy_steps == original_strategy


def test_run_pipeline_refuses_to_start_with_a_locked_working_directory():
    parset = _pipeline_parset()
    lifecycle = RecordingPipelineLifecycle(parset=parset, strategy_steps=[_image_step()])

    with working_directory_lock(parset["dir_working"], "a Rapthor test", required=True):
        with pytest.raises(WorkingDirectoryInUse, match="locked by a Rapthor test"):
            run_pipeline(
                "input.parset",
                operation_factories=RECORDING_FACTORIES,
                lifecycle_hooks=lifecycle.hooks(),
            )

    assert lifecycle.prepared == []
    assert lifecycle.field is None


def test_run_pipeline_locks_the_working_directory_before_preparing_the_run():
    parset = _pipeline_parset()
    lifecycle = RecordingPipelineLifecycle(parset=parset, strategy_steps=[_image_step()])

    def prepare_run(prepared_parset):
        # The run must already hold the lock when it opens its log
        with pytest.raises(WorkingDirectoryInUse, match="locked by a Rapthor run"):
            with working_directory_lock(prepared_parset["dir_working"], "a probe", required=True):
                pass
        lifecycle.prepare_run(prepared_parset)

    hooks = replace(lifecycle.hooks(), prepare_run=prepare_run)
    run_pipeline("input.parset", operation_factories=RECORDING_FACTORIES, lifecycle_hooks=hooks)

    assert lifecycle.prepared == [parset]


def test_run_pipeline_publishes_plot_artifacts_after_operations_and_report(monkeypatch):
    parset = _pipeline_parset(input_h5parm="input-solutions.h5")
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
    )

    def fake_publish_plot_artifacts(field, publish_index=True):
        field.events.append(
            {
                "operation": "publish_plot_artifacts",
                "publish_index": publish_index,
            }
        )
        return []

    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.publish_plot_artifacts_for_field",
        fake_publish_plot_artifacts,
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
    )

    assert [
        (event["operation"], event.get("publish_index"))
        for event in field.events
        if event["operation"] in {"image", "mosaic", "report", "publish_plot_artifacts"}
    ] == [
        ("image", None),
        ("publish_plot_artifacts", False),
        ("mosaic", None),
        ("publish_plot_artifacts", False),
        ("report", None),
        ("publish_plot_artifacts", True),
    ]


@pytest.mark.parametrize(
    "parset_updates, final_step_updates, expected_message",
    [
        pytest.param(
            {"input_h5parm": None},
            {},
            "no calibration solutions were provided",
            id="missing-input-h5parm",
        ),
        pytest.param(
            {"input_h5parm": "input-solutions.h5", "input_skymodel": None},
            {"peel_outliers": True},
            "sky model was provided",
            id="peel-outliers-without-input-skymodel",
        ),
        pytest.param(
            {"input_h5parm": "input-solutions.h5", "input_skymodel": None},
            {"peel_bright_sources": True},
            "sky model was provided",
            id="peel-bright-sources-without-input-skymodel",
        ),
    ],
)
def test_run_pipeline_final_only_validation_failures(
    parset_updates, final_step_updates, expected_message
):
    parset = _pipeline_parset(**parset_updates)
    strategy_steps = [_image_step(**final_step_updates)]

    with pytest.raises(ValueError, match=expected_message) as prefect_exc:
        _run_prefect_pipeline(
            copy.deepcopy(parset),
            copy.deepcopy(strategy_steps),
        )

    assert expected_message in str(prefect_exc.value)


def test_run_pipeline_skips_initial_skymodel_generation_without_calibration_step():
    parset = _pipeline_parset(generate_initial_skymodel=True)
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
    )

    assert field is lifecycle.field
    assert field.parset["generate_initial_skymodel"] is False
    assert not hasattr(field, "full_field_radius")
    assert [
        event["operation"]
        for event in field.events
        if event["operation"] in {"define_full_field_sector", "image_initial"}
    ] == []
    assert [
        event["operation"] for event in field.events if event["operation"] in {"image", "mosaic"}
    ] == ["image", "mosaic"]


@pytest.mark.parametrize(
    "solution_inputs",
    [
        {"input_h5parm": "input-solutions.h5"},
        {"input_h5parm": None, "input_fulljones_h5parm": "fulljones-solutions.h5"},
    ],
    ids=["input-h5parm", "input-fulljones-h5parm-only"],
)
def test_pipeline_flow_runs_no_selfcal_image_only_strategy(prefect_server, solution_inputs):
    parset = _pipeline_parset(**solution_inputs)
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
    )

    field = pipeline_flow(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
        execution_config=ExecutionConfig(task_runner="sync"),
    )

    assert field is lifecycle.field
    assert field.final_cycle_number_seen == 1
    assert field.cycle_number == 1
    # The field is updated for the cycle in the sky-model processing task
    tasks_log = Path(parset["dir_working"]) / "logs" / "tasks.jsonl"
    lines = tasks_log.read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["task_run_name"] == "process_skymodels_1"
    assert parset["generate_initial_skymodel"] is False
    assert parset["download_initial_skymodel"] is False
    assert [
        (event["operation"], event.get("mode"), event.get("index"))
        for event in field.events
        if event["operation"] in {"predict", "calibrate", "image", "mosaic"}
    ] == [
        ("image", None, 1),
        ("mosaic", None, 1),
    ]


def test_run_pipeline_rejects_image_only_final_without_input_h5parm():
    parset = _pipeline_parset(input_h5parm=None)
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
    )

    with pytest.raises(ValueError, match="no calibration solutions were provided"):
        run_pipeline(
            "input.parset",
            operation_factories=RECORDING_FACTORIES,
            lifecycle_hooks=lifecycle.hooks(),
        )


def test_run_pipeline_rejects_image_only_hybrid_final_with_only_fulljones_solutions():
    parset = _pipeline_parset(input_h5parm=None, input_fulljones_h5parm="fulljones-solutions.h5")
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step()],
        field_updates={"dde_mode": "hybrid"},
    )

    with pytest.raises(ValueError, match="no screen solutions were provided"):
        run_pipeline(
            "input.parset",
            operation_factories=RECORDING_FACTORIES,
            lifecycle_hooks=lifecycle.hooks(),
        )


def test_pipeline_flow_rejects_image_only_peeling_without_input_skymodel(prefect_server):
    parset = _pipeline_parset(input_h5parm="input-solutions.h5", input_skymodel=None)
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[_image_step(peel_outliers=True)],
    )

    with pytest.raises(ValueError, match="sky model was provided"):
        pipeline_flow(
            "input.parset",
            operation_factories=RECORDING_FACTORIES,
            lifecycle_hooks=lifecycle.hooks(),
            execution_config=ExecutionConfig(task_runner="sync"),
        )


def test_run_pipeline_final_hybrid_screens_skip_dd_predict_and_set_image_flags():
    parset = _pipeline_parset(
        input_h5parm="input-solutions.h5",
        input_skymodel="input.sky",
    )
    final_step = _image_step(do_predict=True, peel_outliers=True)
    lifecycle = RecordingPipelineLifecycle(
        parset=parset,
        strategy_steps=[final_step],
        field_updates={
            "dde_mode": "hybrid",
            "make_quv_images": True,
            "disable_iquv_clean": True,
            "save_image_cube": True,
            "save_residual_visibilities": True,
            "image_cube_stokes_list": ["I", "Q", "U", "V", "XX"],
        },
    )

    field = run_pipeline(
        "input.parset",
        operation_factories=RECORDING_FACTORIES,
        lifecycle_hooks=lifecycle.hooks(),
        execution_config=ExecutionConfig(task_runner="sync"),
    )

    operation_events = [
        event for event in field.events if event["operation"] in {"predict", "image", "mosaic"}
    ]
    assert [(event["operation"], event["mode"]) for event in operation_events] == [
        ("image", None),
        ("mosaic", None),
    ]
    assert final_step["peel_outliers"] is False

    image_event = next(event for event in operation_events if event["operation"] == "image")
    assert image_event["image_pol"] == "IQUV"
    assert image_event["disable_clean"] is True
    assert image_event["make_image_cube"] is True
    assert image_event["make_residual_visibilities"] is True
    assert image_event["image_cube_stokes_list"] == ["I", "Q", "U", "V"]
    assert image_event["generate_screens"] is True
    assert image_event["apply_screens"] is True
    assert image_event["skip_final_major_iteration"] is False
