"""
Test cases for the image operation modules.
"""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from rapthor.lib.records import file_record
from rapthor.lib.strategy import set_image_strategy, set_selfcal_strategy
from rapthor.operations.image.base import Image
from rapthor.operations.image.diagnostics import report_sector_diagnostics
from rapthor.operations.image.initial import ImageInitial
from rapthor.operations.image.normalize import ImageNormalize
from rapthor.operations.image.plan import (
    adjust_parallel_gridding_tasks,
    build_image_applycal_steps,
    build_image_facet_solution_controls,
    build_image_gridding_controls,
    build_image_mpi_resource_controls,
    build_image_prepare_data_steps,
    build_image_screen_interval,
    build_image_wsclean_control_inputs,
    get_max_divisor_less_than_or_equal,
)


def _mock_image_flow(monkeypatch, expected_outputs):
    """
    Monkeypatch the image Prefect flow to return expected output records.
    This allows operation finalizer tests to run without external imaging tools.
    """

    def materialize(pipeline_dir, value):
        if isinstance(value, list):
            return [materialize(pipeline_dir, item) for item in value]
        path = pipeline_dir / value
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if path.suffix == ".json" else "image")
        return file_record(path)

    def materialize_file(path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}" if path.suffix == ".json" else "image")
        return file_record(path)

    def fake_image_flow(payload, **kwargs):
        pipeline_dir = Path(payload["pipeline_working_dir"])
        sectors = payload["sectors"]
        outputs = {key: materialize(pipeline_dir, value) for key, value in expected_outputs.items()}
        outputs.setdefault("sector_diagnostic_plots", [[] for _ in sectors])
        outputs.setdefault("sector_offsets", [None for _ in sectors])
        outputs.setdefault("visibilities", [[] for _ in sectors])

        if any(sector["save_source_list"] for sector in sectors):
            outputs.setdefault(
                "sector_skymodels",
                [
                    [
                        materialize_file(pipeline_dir / f"{sector['image_name']}-sources.txt"),
                        materialize_file(pipeline_dir / f"{sector['image_name']}-sources-pb.txt"),
                    ]
                    for sector in sectors
                ],
            )
        if any(sector["save_filtered_model_image"] for sector in sectors):
            outputs["sector_skymodel_image_fits"] = [
                materialize_file(sector["filtered_model_image_path"]) for sector in sectors
            ]
        if any(sector["use_facets"] for sector in sectors):
            outputs["sector_region_file"] = [
                materialize_file(sector["facet_region_path"]) for sector in sectors
            ]
        if any(sector["make_image_cube"] for sector in sectors):
            outputs["sector_image_cubes"] = [
                [materialize_file(cube_spec["path"]) for cube_spec in sector["image_cube_specs"]]
                for sector in sectors
            ]
            outputs["sector_image_cube_beams"] = [
                [
                    materialize_file(f"{cube_spec['path']}_beams.txt")
                    for cube_spec in sector["image_cube_specs"]
                ]
                for sector in sectors
            ]
            outputs["sector_image_cube_frequencies"] = [
                [
                    materialize_file(f"{cube_spec['path']}_frequencies.txt")
                    for cube_spec in sector["image_cube_specs"]
                ]
                for sector in sectors
            ]
        if any(sector["normalize_flux_scale"] for sector in sectors):
            outputs["sector_source_catalog"] = [
                materialize_file(sector["output_source_catalog_path"]) for sector in sectors
            ]
            outputs["sector_normalize_h5parm"] = [
                materialize_file(sector["output_normalize_h5parm_path"]) for sector in sectors
            ]
        return outputs

    monkeypatch.setattr("rapthor.operations.image.base.image_flow", fake_image_flow)


def _prepare_field_for_image(field, h5parm_filename="nonexisting_h5parm_file.h5"):
    """
    Prepare the field object for an image operation by setting necessary parameters
    and scanning observations. This is a common setup for image-related tests.
    """
    field.parset["regroup_input_skymodel"] = False
    field.h5parm_filename = str(h5parm_filename)
    field.scan_observations()
    steps = set_selfcal_strategy(field)
    field.update(steps[0], index=1, final_cycle_number=0)
    field.do_predict = False
    field.image_pol = "I"
    field.skip_final_major_iteration = True


def _configure_dd_amplitudes_then_di_phases(field, dd_h5parm, tmp_path):
    """Field state after a DD slow-gain solve followed by a DI phase-only solve.

    Field.scan_h5parms() leaves the legacy flag following h5parm_filename (the
    DI product) while the DD flag keeps the DD product's own amplitudes.
    """
    di_h5parm = tmp_path / "di-solutions.h5"
    di_h5parm.touch()
    _prepare_field_for_image(field, h5parm_filename=di_h5parm)
    field.dd_h5parm_filename = str(dd_h5parm)
    field.dd_h5parm_cycle_number = 1
    field.di_h5parm_filename = str(di_h5parm)
    field.di_h5parm_cycle_number = 1
    field.calibration_strategy = {"dd": ["fast_phase", "slow_gains"], "di": ["fast_phase"]}
    field.apply_amplitudes = False
    field.dd_apply_amplitudes = True
    field.di_apply_amplitudes = False
    return di_h5parm


def _prepare_field_for_initial_image(field):
    """
    Prepare the field object for an initial image operation.
    """
    field.do_predict = False
    field.skip_final_major_iteration = True
    field.scan_observations()
    field.define_full_field_sector()
    field.image_pol = "I"


def _prepare_field_for_normalize_image(field):
    """
    Prepare the field object for a normalize image operation.
    """
    field.do_predict = False
    field.scan_observations()
    field.define_normalize_sector()
    field.image_pol = "I"
    field.apply_screens = False
    field.skip_final_major_iteration = False


def _initialize_operation(
    operation,
    do_predict=None,
    apply_none=None,
    use_facets=None,
):
    """
    Set parameters for the given operation based on the provided arguments.
    This allows us to customize the operation setup for different test cases.
    """
    if do_predict is not None:
        operation.do_predict = do_predict
    if apply_none is not None:
        operation.apply_none = apply_none
    if use_facets is not None:
        operation.use_facets = use_facets
    operation.set_parset_parameters()
    operation.set_input_parameters()
    return operation


def _mock_facet_count(monkeypatch, facet_count):
    """
    Set the number of facets that are found inside the image of every sector.
    """
    monkeypatch.setattr(
        "rapthor.operations.image.base.count_facets_in_image",
        lambda *args, **kwargs: facet_count,
    )


@pytest.fixture
def h5parm_file(tmp_path):
    """
    Fixture to create a temporary fake h5parm file for testing.
    """
    h5parm = tmp_path / "h5parm_file.h5"
    h5parm.touch()
    return h5parm


@pytest.fixture
def image(field, monkeypatch, expected_image_output):
    """
    Create an instance of the Image operation.
    """
    _prepare_field_for_image(field)
    _mock_image_flow(monkeypatch, expected_image_output)
    return _initialize_operation(Image(field=field, index=1), do_predict=False)


@pytest.fixture
def image_last_cycle(field, monkeypatch, expected_image_output_last_cycle):
    """
    Create an instance of the Image operation for the last cycle.
    """
    _prepare_field_for_image(field)
    _mock_image_flow(monkeypatch, expected_image_output_last_cycle)
    return _initialize_operation(Image(field=field, index=1), do_predict=False)


@pytest.fixture
def image_initial(field, monkeypatch, expected_image_output):
    """
    Create an instance of the ImageInitial operation.
    """
    _mock_image_flow(monkeypatch, expected_image_output)
    _prepare_field_for_initial_image(field)
    return _initialize_operation(ImageInitial(field))


@pytest.fixture
def image_normalize(field, monkeypatch, expected_image_output):
    """
    Create an instance of the ImageNormalize operation.
    """
    _mock_image_flow(monkeypatch, expected_image_output)
    _prepare_field_for_normalize_image(field)
    return _initialize_operation(ImageNormalize(field, index=1), do_predict=False)


def spy_sector_channel_steps(monkeypatch, sectors):
    """Record the channel step that each sector's imaging parameters are set with."""
    calls = []
    for sector in sectors:
        set_imaging_parameters = sector.set_imaging_parameters

        def spy(*args, set_imaging_parameters=set_imaging_parameters, **kwargs):
            calls.append(kwargs["channel_step"])
            set_imaging_parameters(*args, **kwargs)

        monkeypatch.setattr(sector, "set_imaging_parameters", spy)
    return calls


class TestImage:
    def test_set_parset_parameters(self, field):
        _prepare_field_for_image(field)
        image = Image(field=field, index=1)
        image.set_parset_parameters()
        assert image.parset_parms["use_mpi"] == field.parset["imaging_specific"]["use_mpi"]
        assert image.parset_parms["pipeline_working_dir"] is not None

    def test_set_input_parameters(self, field):
        _prepare_field_for_image(field)
        image = Image(field=field, index=1)
        image.set_parset_parameters()
        image.set_input_parameters()
        assert image.input_parms["obs_filename"] is not None
        assert image.input_parms["image_name"] is not None
        first_observation = field.observations[0]
        assert image.input_parms["interval"] == build_image_screen_interval(
            slow_timestep_sec=field.slow_timestep_sec,
            timepersample=first_observation.timepersample,
            numsamples=first_observation.numsamples,
        )

    def test_set_input_parameters_images_the_channels_of_the_cycle(
        self, field, monkeypatch, caplog
    ):
        """Imaging uses the channel step chosen for the data of the cycle."""
        _prepare_field_for_image(field)
        field.channel_step = 4
        calls = spy_sector_channel_steps(monkeypatch, field.imaging_sectors)
        image = Image(field=field, index=1)
        image.set_parset_parameters()
        with caplog.at_level("INFO"):
            image.set_input_parameters()

        assert calls == [4] * len(field.imaging_sectors)
        # A thinned cycle needs a final cycle with all channels
        assert field.channels_thinned is any(
            step > 1 for steps in image.input_parms["image_channel_step"] for step in steps
        )
        assert "The images use one of every" in caplog.text
        assert image.input_parms["image_channel_step"] == [
            sector.get_obs_parameters("image_channel_step") for sector in field.imaging_sectors
        ]
        assert image.input_parms["image_first_channel"] == [
            sector.get_obs_parameters("image_first_channel") for sector in field.imaging_sectors
        ]

    def test_observations_with_the_same_stations_are_concatenated(self, field):
        _prepare_field_for_image(field)
        field.make_residual_visibilities = True
        image = Image(field, index=1)
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["concat_in_time"] is True
        assert image.make_residual_visibilities is True

    def test_observations_with_different_stations_are_not_concatenated(self, field, caplog):
        _prepare_field_for_image(field)
        field.make_residual_visibilities = True
        field.observations_share_stations = False
        image = Image(field, index=1)
        with caplog.at_level("WARNING"):
            image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["concat_in_time"] is False
        assert image.make_residual_visibilities is False
        assert image.parset_parms["make_residual_visibilities"] is False
        assert "residual visibilities" in caplog.text

    def test_set_input_parameters_keeps_original_observations_for_diagnostics(self, field):
        _prepare_field_for_image(field)
        field.do_predict = True
        for sector in field.imaging_sectors:
            for obs in sector.observations:
                obs.ms_imaging_filename = f"{obs.ms_filename}.predicted"

        image = Image(field=field, index=1)
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["obs_filename"][0][0]["path"].endswith(".predicted")
        assert (
            image.input_parms["obs_original_filename"][0][0]["path"]
            == field.imaging_sectors[0].observations[0].ms_filename
        )

    @pytest.mark.parametrize(
        "do_predict, expected_colname", [(True, "DATA"), (False, "CORRECTED_DATA")]
    )
    def test_set_input_parameters_reads_the_column_of_the_imaged_data(
        self, field, do_predict, expected_colname
    ):
        """With a prediction, imaging reads the data the prediction chose for it (here
        subtracted data, in DATA), and otherwise the observations' data."""
        _prepare_field_for_image(field)
        field.data_colname = "CORRECTED_DATA"
        field.imaging_data_colname = "DATA"
        field.do_predict = do_predict
        for sector in field.imaging_sectors:
            for obs in sector.observations:
                obs.ms_imaging_filename = f"{obs.ms_filename}.subtracted"

        image = Image(field=field, index=1)
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["data_colname"] == expected_colname

    def test_finalize(self, image):
        image.run()
        image.finalize()

    @pytest.mark.parametrize("keep_temporary_files", [False, True])
    def test_finalize_uses_matching_diagnostics_for_each_sector(
        self, field, monkeypatch, keep_temporary_files
    ):
        field.parset["cluster_specific"]["keep_temporary_files"] = keep_temporary_files
        _prepare_field_for_image(field)
        first_sector = field.imaging_sectors[0]
        second_sector = deepcopy(first_sector)
        second_sector.name = "sector_2"
        second_sector.diagnostics = []
        field.imaging_sectors = [first_sector, second_sector]
        expected_outputs = {
            "sector_I_images": [
                [
                    "sector_1-MFS-I-image-pb.fits",
                    "sector_1-MFS-I-image-pb-ast.fits",
                    "sector_1-MFS-I-image.fits",
                ],
                [
                    "sector_2-MFS-I-image-pb.fits",
                    "sector_2-MFS-I-image-pb-ast.fits",
                    "sector_2-MFS-I-image.fits",
                ],
            ],
            "sector_extra_images": [
                [
                    "sector_1-MFS-I-residual.fits",
                    "sector_1-MFS-I-model-pb.fits",
                    "sector_1-MFS-I-dirty.fits",
                ],
                [
                    "sector_2-MFS-I-residual.fits",
                    "sector_2-MFS-I-model-pb.fits",
                    "sector_2-MFS-I-dirty.fits",
                ],
            ],
            "filtered_skymodel_true_sky": ["sector_1.true_sky.txt", "sector_2.true_sky.txt"],
            "filtered_skymodel_apparent_sky": [
                "sector_1.apparent_sky.txt",
                "sector_2.apparent_sky.txt",
            ],
            "pybdsf_catalog": ["sector_1.source_catalog.fits", "sector_2.source_catalog.fits"],
            "sector_diagnostics": ["sector_1_diagnostics.json", "sector_2_diagnostics.json"],
            "sector_offsets": ["sector_1_offsets.json", "sector_2_offsets.json"],
            "source_filtering_mask": ["sector_1_mask.fits", "sector_2_mask.fits"],
        }
        _mock_image_flow(monkeypatch, expected_outputs)
        image = _initialize_operation(Image(field=field, index=1), do_predict=False)

        success, outputs = image.execute_workflow()
        assert success
        Path(outputs["sector_diagnostics"][0]["path"]).write_text(json.dumps({"sector": 1}))
        Path(outputs["sector_diagnostics"][1]["path"]).write_text(json.dumps({"sector": 2}))
        image.outputs = outputs

        image.finalize()

        assert first_sector.diagnostics == [{"sector": 1, "cycle_number": 1}]
        assert second_sector.diagnostics == [{"sector": 2, "cycle_number": 1}]
        # The diagnostics files are moved to plots/image_1 and kept on cleanup
        plots_dir = Path(field.parset["dir_working"]) / "plots" / "image_1"
        expected_offsets = [file_record(plots_dir / f"sector_{n}_offsets.json") for n in (1, 2)]
        assert image.outputs["sector_offsets"] == expected_offsets
        assert image.outputs["sector_diagnostics"][1] == file_record(
            plots_dir / "sector_2_diagnostics.json"
        )
        assert all(Path(record["path"]).is_file() for record in expected_offsets)

        # A resumed run finalizes the operation again from its stored outputs
        image.store_outputs()
        resumed_image = Image(field=field, index=1)
        resumed_image.run()
        assert second_sector.diagnostics[-1] == {"sector": 2, "cycle_number": 1}
        assert resumed_image.outputs["sector_offsets"] == expected_offsets
        assert all(
            json.loads(Path(record["path"]).read_text()) == {} for record in expected_offsets
        )

    def test_run(self, image):
        image.run()
        assert image.is_done()

    def test_wsclean_resources_are_logged_when_imaging_runs(self, image, caplog):
        with caplog.at_level("INFO"):
            image.run()
        assert caplog.text.count("WSClean resources for sector_1: facets=1,") == 1

        # On a restart, a finished operation is set up again but does not run
        caplog.clear()
        with caplog.at_level("INFO"):
            image.run()
        assert "WSClean resources" not in caplog.text

    @pytest.mark.parametrize(
        ("shared_facet_rw", "use_facets", "facet_count", "expected_local", "expected_mpi"),
        [
            (True, True, 6, (True, 6), (True, 6)),
            (True, True, 5, (True, 4), (True, 4)),
            (True, True, 4, (True, 4), (True, 4)),
            (True, True, 3, (True, 3), (True, 3)),
            (True, True, 2, (False, 6), (True, 2)),
            (True, True, 1, (False, 4), (False, 1)),
            (True, True, 0, (False, 4), (False, 1)),
            (True, False, 6, (False, 4), (False, 1)),
            (False, True, 6, (False, 6), (False, 6)),
        ],
    )
    @pytest.mark.parametrize("use_mpi", [True, False])
    def test_setting_shared_facet_rw(
        self,
        field,
        monkeypatch,
        h5parm_file,
        shared_facet_rw,
        use_facets,
        facet_count,
        expected_local,
        expected_mpi,
        use_mpi,
    ):
        field.parset["imaging_specific"]["use_mpi"] = use_mpi
        field.use_mpi = use_mpi
        field.parset["imaging_specific"]["shared_facet_rw"] = shared_facet_rw
        field.parset["cluster_specific"]["parallel_gridding_tasks"] = 6
        field.parset["cluster_specific"]["max_cores"] = 12
        field.parset["cluster_specific"]["max_threads"] = 12
        field.parset["cluster_specific"]["cpus_per_task"] = 12
        field.parset["cluster_specific"]["batch_system"] = (
            "slurm_static" if use_mpi else "single_machine"
        )
        field.parset["cluster_specific"]["max_nodes"] = 3 if use_mpi else 1
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        _mock_facet_count(monkeypatch, facet_count)
        image = _initialize_operation(
            Image(field, index=1),
            do_predict=False,
            use_facets=use_facets,
        )
        expected_shared, expected_gridding = expected_mpi if use_mpi else expected_local
        assert image.input_parms["channels_out"] == [4]
        assert image.input_parms["shared_facet_rw"] == [expected_shared]
        assert image.input_parms["parallel_gridding_tasks"] == [expected_gridding]
        if use_mpi:
            assert image.input_parms["mpi_nnodes"] == [3]
            assert image.input_parms["mpi_cpus_per_task"] == [12]

    @pytest.mark.parametrize(
        ("timebase", "frequencybase", "channels_are_regular"),
        [
            (0.0, 0.0, True),
            (20000.0, 0.0, True),
            (0.0, 5000.0, True),
            (20000.0, 5000.0, True),
            # BDA is not applied to observations with irregular channels
            (20000.0, 5000.0, False),
        ],
    )
    def test_shared_facet_rw_is_used_with_bda(
        self,
        field,
        monkeypatch,
        expected_image_output,
        h5parm_file,
        caplog,
        timebase,
        frequencybase,
        channels_are_regular,
    ):
        field.parset["imaging_specific"]["shared_facet_rw"] = True
        field.parset["cluster_specific"].update(
            parallel_gridding_tasks=6, max_cores=12, max_threads=12
        )
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.image_bda_timebase = timebase
        field.image_bda_frequencybase = frequencybase
        field.observations[0].channels_are_regular = channels_are_regular
        _mock_facet_count(monkeypatch, 6)
        _mock_image_flow(monkeypatch, expected_image_output)
        with caplog.at_level("WARNING"):
            image = _initialize_operation(Image(field, index=1), do_predict=False, use_facets=True)

        uses_bda = (timebase > 0 or frequencybase > 0) and channels_are_regular
        assert ("bdaavg" in image.input_parms["prepare_data_steps"]) is uses_bda
        assert image.input_parms["shared_facet_rw"] == [True]
        with caplog.at_level("WARNING"):
            image.run()
        assert "Shared facet reads and writes" not in caplog.text

    @pytest.mark.parametrize(
        ("nodes", "expected"),
        [
            (1, [(False, 16), (False, 24), (False, 24), (True, 12), (True, 24)]),
            (3, [(False, 6), (False, 12), (False, 24), (True, 12), (True, 24)]),
            (5, [(False, 4), (False, 8), (False, 24), (True, 12), (True, 24)]),
            (10, [(False, 2), (True, 2), (True, 6), (True, 12), (True, 24)]),
            (20, [(False, 1), (True, 2), (True, 6), (True, 12), (True, 24)]),
        ],
    )
    def test_benchmark_gridding_policy(self, nodes, expected):
        for facets, controls in zip([1, 2, 6, 12, 24], expected):
            assert (
                build_image_gridding_controls(
                    facet_count=facets,
                    shared_facet_rw=True,
                    channels_out=20,
                    nnodes=nodes,
                    num_threads=192,
                    max_cores=192,
                    parallel_gridding_tasks=24,
                )
                == controls
            )

    @pytest.mark.parametrize(
        ("facets", "expected"),
        [(11, (False, 24)), (12, (True, 12)), (23, (True, 23)), (24, (True, 24))],
    )
    def test_gridding_policy_shares_unless_it_more_than_halves_the_gridders(self, facets, expected):
        assert (
            build_image_gridding_controls(
                facet_count=facets,
                shared_facet_rw=True,
                channels_out=20,
                nnodes=3,
                num_threads=192,
                max_cores=192,
                parallel_gridding_tasks=24,
            )
            == expected
        )

    def test_gridding_policy_accepts_numbers_as_strings(self):
        assert build_image_gridding_controls(
            facet_count="24",
            shared_facet_rw=True,
            channels_out="20",
            nnodes="3",
            num_threads="192",
            max_cores="192",
            parallel_gridding_tasks="24",
        ) == (True, 24)

    @pytest.mark.parametrize("nodes", [1, 3, 5, 10, 20])
    @pytest.mark.parametrize("facets", [2, 4, 12, 16])
    def test_gridding_policy_honours_explicitly_disabled_sharing(self, nodes, facets):
        shared, _ = build_image_gridding_controls(
            facet_count=facets,
            shared_facet_rw=False,
            channels_out=20,
            nnodes=nodes,
            num_threads=192,
            max_cores=192,
            parallel_gridding_tasks=24,
        )
        assert shared is False

    @pytest.mark.parametrize(
        ("nodes", "threads", "channels_out", "facets", "requested", "expected"),
        [
            (1, 64, 4, 30, 8, 8),
            (4, 64, 4, 30, 8, 8),
            (6, 48, 6, 40, 6, 6),
            (3, 192, 20, 30, 24, 24),
            (20, 192, 20, 12, 24, 12),
        ],
    )
    def test_gridding_policy_grids_facets_in_parallel_without_sharing(
        self, nodes, threads, channels_out, facets, requested, expected
    ):
        # Without shared I/O, WSClean grids every facet of every output channel
        # as a separate task, so adding nodes must not serialise the facets
        assert build_image_gridding_controls(
            facet_count=facets,
            shared_facet_rw=False,
            channels_out=channels_out,
            nnodes=nodes,
            num_threads=threads,
            max_cores=threads,
            parallel_gridding_tasks=requested,
        ) == (False, expected)

    @pytest.mark.parametrize(
        ("use_mpi", "max_threads", "cpus_per_task", "max_cores", "requested", "facets", "expected"),
        [
            (False, 8, 192, 192, 24, 2, (False, 8)),
            (False, 10, 192, 192, 6, 2, (False, 5)),
            (False, 192, 192, 4, 24, 2, (True, 2)),
            (True, 192, 8, 192, 24, 2, (False, 8)),
            (True, 192, 10, 192, 24, 2, (False, 10)),
            (True, 8, 192, 192, 24, 2, (False, 12)),
            (True, 192, 192, 4, 24, 2, (True, 2)),
            (True, 192, 192, 192, 2, 2, (True, 2)),
            (True, 192, 1, 192, 24, 2, (True, 1)),
            (False, 8, 192, 192, 24, 12, (True, 8)),
            (True, 192, 10, 192, 24, 12, (True, 10)),
            (True, 192, 4, 192, 24, 4, (True, 4)),
            (False, 4, 192, 192, 24, 4, (True, 4)),
            (True, 192, 192, 2, 24, 2, (True, 2)),
            # A request of 0 means one task per eight WSClean threads
            (False, 16, 96, 96, 0, 12, (True, 2)),
            (True, 16, 96, 96, 0, 12, (True, 12)),
        ],
    )
    def test_gridding_policy_uses_wsclean_threads_and_respects_limits(
        self,
        field,
        use_mpi,
        max_threads,
        cpus_per_task,
        max_cores,
        requested,
        facets,
        expected,
    ):
        field.use_mpi = use_mpi
        field.parset["imaging_specific"].update(use_mpi=use_mpi, shared_facet_rw=True)
        field.parset["cluster_specific"].update(
            batch_system="slurm_static" if use_mpi else "single_machine",
            max_nodes=3 if use_mpi else 1,
            max_cores=max_cores,
            max_threads=max_threads,
            cpus_per_task=cpus_per_task,
            parallel_gridding_tasks=requested,
        )
        image = Image(field, index=1)
        image.facet_counts = [facets]
        image.input_parms = {
            "channels_out": [20],
            "max_threads": max_threads,
            "mpi_nnodes": [3],
            "mpi_cpus_per_task": [cpus_per_task],
        }

        assert image._gridding_controls_for_sector(0, True) == expected

    def test_gridding_policy_uses_one_gridder_for_screens(self, field):
        field.parset["cluster_specific"].update(max_cores=192, parallel_gridding_tasks=24)
        image = Image(field, index=1)
        image.apply_screens = True
        image.facet_counts = [0]
        image.input_parms = {"channels_out": [20], "max_threads": 192}

        assert image._gridding_controls_for_sector(0, True) == (False, 1)

    @pytest.mark.parametrize("solution_attr", ["di_h5parm_filename", "fulljones_h5parm_filename"])
    def test_set_parset_parameters_disables_facets_without_dd_facet_h5parm(
        self, field, h5parm_file, solution_attr
    ):
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        setattr(field, solution_attr, str(h5parm_file))
        if solution_attr == "di_h5parm_filename":
            field.h5parm_filename = str(h5parm_file)
        else:
            field.h5parm_filename = None

        image = Image(field, index=1)
        image.set_parset_parameters()

        assert image.use_facets is False

    def test_set_parset_parameters_disables_facets_for_previous_cycle_dd_h5parm(self, field):
        _prepare_field_for_image(field)
        field.h5parm_filename = "/work/solutions/calibrate_2/field-solutions.h5"
        field.dd_h5parm_filename = "/work/solutions/calibrate_2/field-solutions.h5"
        field.dd_h5parm_cycle_number = 2

        image = Image(field, index=3)
        image.set_parset_parameters()

        assert image.use_facets is False

    def test_input_h5parm_without_sky_model_is_preapplied_as_di(self, field, h5parm_file):
        """A user-supplied DI h5parm can be pre-applied without facet directions."""
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.parset["input_skymodel"] = None
        field.parset["facet_layout"] = None
        field.h5parm_filename = str(h5parm_file)
        field.dd_h5parm_filename = None
        field.di_h5parm_filename = None
        field.calibration_strategy = {"di": ["fast_phase"]}
        field.do_image = True
        field.do_calibrate = False

        image = Image(field, index=1)
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.use_facets is False
        assert image.input_parms["prepare_data_applycal_steps"] == "[fastphase]"
        assert "applycal" in image.input_parms["prepare_data_steps"]
        assert image.input_parms["prepare_data_h5parm"]["path"] == str(h5parm_file)
        assert "skymodel" not in image.input_parms

    def test_input_di_slow_h5parm_without_sky_model_uses_di_amplitude_flag(
        self, field, h5parm_file
    ):
        """DI slow-gain pre-apply follows the supplied h5parm amplitude content."""
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.parset["input_skymodel"] = None
        field.parset["facet_layout"] = None
        field.h5parm_filename = str(h5parm_file)
        field.dd_h5parm_filename = None
        field.di_h5parm_filename = None
        field.calibration_strategy = {"di": ["slow_gains"]}
        field.apply_amplitudes = True
        field.do_image = True
        field.do_calibrate = False

        image = Image(field, index=1)
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.use_facets is False
        assert image.input_parms["prepare_data_applycal_steps"] == "[slowgain]"
        assert image.input_parms["prepare_data_h5parm"]["path"] == str(h5parm_file)

    def test_save_model_image(self, field):
        # This is the required setup to configure an Image operation
        # avoiding any other setting will make it throw an expeception
        # refactoring of the fild and image classes seems advisable here
        field.parset["imaging_specific"]["save_filtered_model_image"] = True
        _prepare_field_for_image(field)
        image = _initialize_operation(
            Image(field, index=1),
            do_predict=False,
            apply_none=True,
            use_facets=False,
        )

        assert image.input_parms["save_filtered_model_image"]

    def test_diagnostic_skymodels(self, field):
        """Test to check that the paths to the comparison sky models are set"""
        field.photometry_skymodel = "path/to/photometry_skymodel.txt"
        field.astrometry_skymodel = "path/to/astrometry_skymodel.txt"
        _prepare_field_for_image(field)
        image = _initialize_operation(
            Image(field, index=1),
            do_predict=False,
            apply_none=True,
            use_facets=False,
        )

        assert image.input_parms["photometry_skymodel"]["path"] == "path/to/photometry_skymodel.txt"
        assert image.input_parms["astrometry_skymodel"]["path"] == "path/to/astrometry_skymodel.txt"

    @pytest.mark.parametrize("allow_internet_access", [True, False])
    def test_allow_internet_access(
        self, field, allow_internet_access, monkeypatch, expected_image_output
    ):
        """Test to check that the allow_internet_access flag is set"""
        field.parset["cluster_specific"]["allow_internet_access"] = allow_internet_access
        _prepare_field_for_image(field)
        image = _initialize_operation(
            Image(field, index=1),
            do_predict=False,
            apply_none=True,
            use_facets=False,
        )

        assert image.input_parms["allow_internet_access"] is allow_internet_access
        assert image.parset_parms["allow_internet_access"] is allow_internet_access
        assert image.allow_internet_access is allow_internet_access

        _mock_image_flow(monkeypatch, expected_image_output)
        image.run()
        assert image.is_done()

    def test_finalize_without_diagnostic_plots(self, image):
        image.run()
        assert image.is_done()
        image.outputs["sector_diagnostic_plots"][0] = None  # Simulate missing diagnostic plots
        # Handles missing diagnostic plots gracefully without raising an exception
        image.finalize()

    @pytest.mark.parametrize("save_visibilities", [True, False])
    def test_finalize_save_visibilities(self, image, save_visibilities):
        image.field.save_visibilities = save_visibilities
        image.run()
        assert image.is_done()

    def test_sector_extra_images_on_last_cycle(self, image_last_cycle):
        image_last_cycle.run()
        assert image_last_cycle.is_done()
        # Check that the expected I, Q, U, V images are in the outputs
        sector_1 = image_last_cycle.field.imaging_sectors[0]
        assert sector_1.name == "sector_1", (
            f"Expected sector name 'sector_1', got '{sector_1.name}'"
        )
        for pol in ["I", "Q", "U", "V"]:
            assert hasattr(sector_1, f"{pol}_image_file_true_sky"), (
                f"Expected {pol}_image_file_true_sky to be set in sector_1"
            )

    def test_sector_save_supplementary_images_null_mask(self, image):
        image.field.save_supplementary_images = True
        image.set_input_parameters()
        image.run()
        assert image.is_done()
        # Simulate a null mask output and check that it is handled gracefully
        image.outputs["source_filtering_mask"] = [None]
        sector_1 = image.field.imaging_sectors[0]
        assert hasattr(sector_1, "filtering_mask_file"), (
            "Expected filtering_mask_file to be set in sector_1"
        )

    def test_sector_save_supplementary_images(self, image):
        image.field.save_supplementary_images = True
        image.set_input_parameters()
        image.run()
        assert image.is_done()
        sector_1 = image.field.imaging_sectors[0]
        assert hasattr(sector_1, "filtering_mask_file"), (
            "Expected filtering_mask_file to be set in sector_1"
        )
        assert isinstance(sector_1.filtering_mask_file, (str, Path)), (
            f"Expected filtering_mask_file to be a string, got {type(sector_1.filtering_mask_file)}"
        )

    def test_find_in_file_list(self):
        # Test the find_in_file_list method with a sample file list
        file_list = [
            "sector_1-MFS-I-image-pb.fits",
            "sector_1-MFS-I-image-pb-ast.fits",
            "sector_1-MFS-I-image.fits",
            "sector_1-MFS-Q-image-pb.fits",
            "sector_1-MFS-Q-image.fits",
            "sector_1-MFS-U-image-pb.fits",
            "sector_1-MFS-U-image.fits",
            "sector_1-MFS-V-image-pb.fits",
            "sector_1-MFS-V-image.fits",
        ]
        type_path_map = Image.find_in_file_list(file_list)
        expected_map = {
            "image_file_true_sky": [
                "sector_1-MFS-I-image-pb.fits",
                "sector_1-MFS-Q-image-pb.fits",
                "sector_1-MFS-U-image-pb.fits",
                "sector_1-MFS-V-image-pb.fits",
            ],
            "image_file_true_sky_astcorr": [
                "sector_1-MFS-I-image-pb-ast.fits",
            ],
            "image_file_apparent_sky": [
                "sector_1-MFS-I-image.fits",
                "sector_1-MFS-Q-image.fits",
                "sector_1-MFS-U-image.fits",
                "sector_1-MFS-V-image.fits",
            ],
        }
        assert type_path_map == expected_map, f"Expected {expected_map}, got {type_path_map}"

    @pytest.mark.parametrize("pol", ["I", "Q", "U", "V", "X"])
    def test_derive_pol_from_filename(self, pol):
        filename = f"sector_1-MFS-{pol}-image-pb.fits"
        derived_pol = Image.derive_pol_from_filename(filename)
        expected_pol = pol if pol in "IQUV" else "I"
        assert derived_pol == expected_pol, (
            f"Expected polarization '{expected_pol}', got '{derived_pol}'"
        )

    @pytest.mark.parametrize(
        "calibration_strategy, apply_none, apply_normalizations, apply_amplitudes, expected_steps",
        [
            (
                {"dd": ["fast_phase", "medium_phase"], "di": ["full_jones"]},
                True,
                True,
                False,
                None,
            ),
            (
                {"dd": ["fast_phase", "medium_phase"], "di": ["full_jones"]},
                False,
                False,
                False,
                "[fulljones,fastphase]",
            ),
            (
                {"dd": ["fast_phase", "medium_phase"]},
                False,
                True,
                False,
                "[fastphase,normalization]",
            ),
            (
                {"dd": ["slow_gains"]},
                False,
                True,
                True,
                "[slowgain,normalization]",
            ),
            (
                {"dd": ["fast_phase", "medium_phase", "slow_gains"], "di": ["full_jones"]},
                False,
                True,
                True,
                "[fulljones,fastphase,slowgain,normalization]",
            ),
            (
                {},
                False,
                True,
                False,
                "[normalization]",
            ),
            (
                {},
                False,
                False,
                False,
                None,
            ),
            (
                {"dd": ["fast_phase", "medium_phase"], "di": []},
                False,
                True,
                False,
                "[fastphase,normalization]",
            ),
            (
                {"dd": ["medium_phase", "fast_phase"]},
                False,
                True,
                False,
                "[fastphase,normalization]",
            ),
            (
                {"dd": ["slow_gains", "fast_phase"], "di": ["full_jones"]},
                False,
                True,
                True,
                "[fulljones,slowgain,fastphase,normalization]",
            ),
            (
                {"di": ["full_jones"], "dd": ["fast_phase", "slow_gains"]},
                False,
                True,
                True,
                "[fulljones,fastphase,slowgain,normalization]",
            ),
            # Cases with apply_normalizations=False: normalization step should be absent
            (
                {"dd": ["fast_phase", "medium_phase"]},
                False,
                False,
                False,
                "[fastphase]",
            ),
            (
                {"dd": ["slow_gains"]},
                False,
                False,
                True,
                "[slowgain]",
            ),
            (
                {"dd": ["fast_phase", "medium_phase", "slow_gains"], "di": ["full_jones"]},
                False,
                False,
                True,
                "[fulljones,fastphase,slowgain]",
            ),
            (
                {"di": ["full_jones"], "dd": ["fast_phase", "slow_gains"]},
                False,
                False,
                True,
                "[fulljones,fastphase,slowgain]",
            ),
            # DI-only cases (no DD solutions)
            (
                {"di": ["full_jones"]},
                False,
                True,
                False,
                "[fulljones,normalization]",
            ),
            (
                {"di": ["full_jones"]},
                False,
                False,
                False,
                "[fulljones]",
            ),
            # DI slow_gains cases
            (
                {"di": ["slow_gains"]},
                False,
                True,
                True,
                "[slowgain,normalization]",
            ),
            (
                {"di": ["slow_gains"]},
                False,
                False,
                True,
                "[slowgain]",
            ),
            (
                {"di": ["fast_phase", "medium_phase", "slow_gains"]},
                False,
                False,
                True,
                "[fastphase]",
            ),
            (
                {"di": ["slow_gains", "full_jones"]},
                False,
                True,
                True,
                "[fulljones,slowgain,normalization]",
            ),
            (
                {"di": ["slow_gains", "full_jones"]},
                False,
                False,
                True,
                "[fulljones,slowgain]",
            ),
            # Edge case: slow_gains in strategy but no amplitude solutions present
            # (e.g. the slow-gain solve failed). slowgain must be omitted to prevent
            # DP3 from crashing when amplitude000 is absent from the H5parm.
            (
                {"dd": ["fast_phase", "medium_phase", "slow_gains"]},
                False,
                False,
                False,
                "[fastphase]",
            ),
        ],
    )
    def test_build_applycal_steps(
        self,
        field,
        h5parm_file,
        calibration_strategy,
        apply_none,
        apply_normalizations,
        apply_amplitudes,
        expected_steps,
    ):
        """Test that _build_applycal_steps returns the correct DP3 step string."""
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        image = Image(field=field, index=1)
        image.set_parset_parameters()
        image.use_facets = False
        image.apply_none = apply_none
        image.apply_normalizations = apply_normalizations
        field.calibration_strategy = calibration_strategy

        image.apply_amplitudes = apply_amplitudes
        field.apply_amplitudes = apply_amplitudes
        field.di_apply_amplitudes = apply_amplitudes

        # Create a temporary fake normalize/fulljones h5parm so FileRecord can resolve it,
        # but only when the respective calibration was actually performed.
        if apply_normalizations:
            field.normalize_h5parm = str(h5parm_file)
        if "full_jones" in calibration_strategy.get("di", []):
            field.fulljones_h5parm_filename = str(h5parm_file)

        steps, _, _, _ = image._build_applycal_steps()
        assert steps == expected_steps

    def test_build_applycal_steps_applies_the_combined_dd_phases_once(self, field, h5parm_file):
        """The combined DD product holds one phase000, so one phase step must apply it."""
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.dd_h5parm_filename = str(h5parm_file)
        field.calibration_strategy = {"dd": ["fast_phase", "medium_phase", "slow_gains"]}
        field.dd_apply_amplitudes = True

        image = Image(field=field, index=1)
        image.use_facets = False
        image.apply_normalizations = False
        image.set_parset_parameters()
        image.apply_amplitudes = field.dd_apply_amplitudes

        steps, _, _, _ = image._build_applycal_steps()

        assert steps == "[fastphase,slowgain]"

    def test_build_image_applycal_steps_collapses_dd_phase_solves_to_one_step(self):
        steps, selected_h5parm = build_image_applycal_steps(
            {"dd": ["fast_phase", "medium_phase", "slow_gains", "medium_phase"]},
            dd_h5parm="dd-solutions.h5",
            di_h5parm=None,
            has_fulljones_h5parm=False,
            use_facets=False,
            apply_amplitudes=True,
            apply_normalizations=True,
            apply_none=False,
        )

        assert steps == ["fastphase", "slowgain", "normalization"]
        assert selected_h5parm == "dd-solutions.h5"

    def test_build_applycal_steps_prefers_dd_h5parm_when_mixed(self, field, h5parm_file, tmp_path):
        """DD products are selected over DI products when both exist."""
        di_h5parm = tmp_path / "di-solutions.h5"
        di_h5parm.touch()
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.dd_h5parm_filename = str(h5parm_file)
        field.di_h5parm_filename = str(di_h5parm)
        field.calibration_strategy = {
            "di": ["fast_phase"],
            "dd": ["fast_phase", "slow_gains"],
        }

        image = Image(field=field, index=1)
        image.use_facets = False
        image.set_parset_parameters()
        image.apply_amplitudes = True

        steps, _, _, _ = image._build_applycal_steps()

        assert steps == "[fastphase,slowgain]"
        assert image._selected_applycal_h5parm == str(h5parm_file)

    def test_build_image_applycal_steps_prefers_dd_h5parm_plan(self):
        steps, selected_h5parm = build_image_applycal_steps(
            {"di": ["fast_phase"], "dd": ["fast_phase", "slow_gains"]},
            dd_h5parm="dd-solutions.h5",
            di_h5parm="di-solutions.h5",
            has_fulljones_h5parm=False,
            use_facets=False,
            apply_amplitudes=True,
            apply_normalizations=False,
            apply_none=False,
        )

        assert steps == ["fastphase", "slowgain"]
        assert selected_h5parm == "dd-solutions.h5"

    @pytest.mark.parametrize(
        "calibration_strategy, dd_h5parm, di_h5parm, use_facets, expected_steps",
        [
            (
                {"dd": ["fast_phase", "slow_gains"]},
                "dd-solutions.h5",
                None,
                False,
                ["fulljones", "fastphase", "slowgain", "normalization"],
            ),
            (
                {"di": ["slow_gains"]},
                None,
                "di-solutions.h5",
                False,
                ["fulljones", "slowgain", "normalization"],
            ),
            (
                {"dd": ["fast_phase", "slow_gains"]},
                "dd-solutions.h5",
                None,
                True,
                ["fulljones", "normalization"],
            ),
            (
                {"dd": ["fast_phase", "slow_gains"], "di": ["full_jones"]},
                "dd-solutions.h5",
                None,
                False,
                ["fulljones", "fastphase", "slowgain", "normalization"],
            ),
        ],
        ids=["before-dd-steps", "before-di-steps", "facets", "with-full-jones-solve"],
    )
    def test_build_image_applycal_steps_places_supplied_fulljones(
        self, calibration_strategy, dd_h5parm, di_h5parm, use_facets, expected_steps
    ):
        """A supplied full-Jones file is applied first, as calibration pre-applies it.

        Calibration removes it from the data before the DI and DD solves. A
        full_jones solve in the strategy does not move the step.
        """
        steps, selected_h5parm = build_image_applycal_steps(
            calibration_strategy,
            dd_h5parm=dd_h5parm,
            di_h5parm=di_h5parm,
            has_fulljones_h5parm=True,
            use_facets=use_facets,
            apply_amplitudes=True,
            apply_normalizations=True,
            apply_none=False,
            apply_supplied_fulljones=True,
        )

        assert steps == expected_steps
        assert selected_h5parm == (dd_h5parm or di_h5parm)

    @pytest.mark.parametrize(
        "preapply, average, bda_timebase, bda_frequencybase, regular, screens, expected_steps",
        [
            (False, True, 10.0, 0.0, True, False, ["applybeam", "shift", "avg", "bdaavg"]),
            (False, True, 0.0, 10.0, True, False, ["applybeam", "shift", "avg", "bdaavg"]),
            (True, True, 10.0, 0.0, True, True, ["applybeam", "shift", "applycal", "avg"]),
            (True, False, 10.0, 0.0, False, False, ["applybeam", "shift", "applycal"]),
        ],
    )
    def test_build_image_prepare_data_steps(
        self,
        preapply,
        average,
        bda_timebase,
        bda_frequencybase,
        regular,
        screens,
        expected_steps,
    ):
        assert (
            build_image_prepare_data_steps(
                preapply_solutions=preapply,
                average_visibilities=average,
                image_bda_timebase=bda_timebase,
                image_bda_frequencybase=bda_frequencybase,
                all_channels_regular=regular,
                apply_screens=screens,
            )
            == expected_steps
        )

    @pytest.mark.parametrize(
        "image_pol, combine_method, niters, disable_clean, expected",
        [
            ("I", "link", [100, 200], False, (False, False, [100, 200])),
            ("IQUV", "link", [100, 200], False, ("I", False, [100, 200])),
            (["I", "Q"], "join", [100, 200], True, (False, True, [0, 0])),
        ],
    )
    def test_build_image_wsclean_control_inputs(
        self, image_pol, combine_method, niters, disable_clean, expected
    ):
        assert (
            build_image_wsclean_control_inputs(
                image_pol,
                combine_method,
                niters,
                disable_clean=disable_clean,
            )
            == expected
        )

    @pytest.mark.parametrize(
        "image_pol, apply_amplitudes, apply_diagonal, expected",
        [
            (
                "I",
                False,
                False,
                {
                    "soltabs": "phase000",
                    "diagonal_visibilities": False,
                    "scalar_visibilities": True,
                },
            ),
            (
                "I",
                True,
                True,
                {
                    "soltabs": "amplitude000,phase000",
                    "diagonal_visibilities": True,
                    "scalar_visibilities": False,
                },
            ),
            (
                "I",
                True,
                False,
                {
                    "soltabs": "amplitude000,phase000",
                    "diagonal_visibilities": False,
                    "scalar_visibilities": True,
                },
            ),
            (
                "IQUV",
                True,
                True,
                {
                    "soltabs": "amplitude000,phase000",
                    "diagonal_visibilities": False,
                    "scalar_visibilities": False,
                },
            ),
        ],
    )
    def test_build_image_facet_solution_controls(
        self, image_pol, apply_amplitudes, apply_diagonal, expected
    ):
        assert (
            build_image_facet_solution_controls(
                image_pol,
                apply_amplitudes=apply_amplitudes,
                apply_diagonal_solutions=apply_diagonal,
            )
            == expected
        )

    @pytest.mark.parametrize(
        "slow_timestep_sec, timepersample, numsamples, expected",
        [
            (10.0, 2.0, 20, [0, 15]),
            (11.0, 2.0, 20, [0, 14]),
            (10.0, 2.0, 3, [0, 1]),
        ],
    )
    def test_build_image_screen_interval(
        self, slow_timestep_sec, timepersample, numsamples, expected
    ):
        assert (
            build_image_screen_interval(
                slow_timestep_sec=slow_timestep_sec,
                timepersample=timepersample,
                numsamples=numsamples,
            )
            == expected
        )

    @pytest.mark.parametrize(
        "batch_system, max_nodes, channels_out, expected_nnodes",
        [
            ("slurm_static", 8, [20, 20], [4, 4]),
            ("slurm", 8, [20, 20], [3, 3]),
            ("slurm", 2, [20, 20, 20, 20], [1, 1, 1, 1]),
            # WSClean gives a node no work beyond one output channel per node
            ("slurm_static", 12, [4, 20], [4, 6]),
        ],
    )
    def test_build_image_mpi_resource_controls(
        self, batch_system, max_nodes, channels_out, expected_nnodes
    ):
        assert build_image_mpi_resource_controls(
            channels_out=channels_out,
            max_nodes=max_nodes,
            cpus_per_task=12,
            batch_system=batch_system,
        ) == {
            "mpi_nnodes": expected_nnodes,
            "mpi_cpus_per_task": [12] * len(channels_out),
        }

    def test_build_applycal_steps_uses_dd_h5parm_for_facets_without_preapply(
        self, field, h5parm_file
    ):
        """Facet imaging receives the DD h5parm but does not preapply DD solves."""
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.dd_h5parm_filename = str(h5parm_file)
        field.calibration_strategy = {"dd": ["fast_phase", "medium_phase", "slow_gains"]}

        image = Image(field=field, index=1)
        image.set_parset_parameters()
        image.use_facets = True
        image.apply_amplitudes = True
        image.apply_normalizations = False

        steps, _, _, _ = image._build_applycal_steps()

        assert steps is None
        assert image._selected_applycal_h5parm is None
        assert image._selected_imaging_h5parm == str(h5parm_file)

    def test_build_image_applycal_steps_selects_facets_h5parm_without_preapply(self):
        steps, selected_h5parm = build_image_applycal_steps(
            {"dd": ["fast_phase", "medium_phase", "slow_gains"]},
            dd_h5parm="dd-solutions.h5",
            di_h5parm=None,
            has_fulljones_h5parm=False,
            use_facets=True,
            apply_amplitudes=True,
            apply_normalizations=False,
            apply_none=False,
        )

        assert steps == []
        assert selected_h5parm == "dd-solutions.h5"

    def test_build_applycal_steps_ignores_previous_cycle_dd_h5parm(self, field):
        _prepare_field_for_image(field)
        field.h5parm_filename = "/work/solutions/calibrate_2/field-solutions.h5"
        field.dd_h5parm_filename = "/work/solutions/calibrate_2/field-solutions.h5"
        field.dd_h5parm_cycle_number = 2
        field.calibration_strategy = {"dd": ["fast_phase", "medium_phase", "slow_gains"]}

        image = Image(field=field, index=3)
        image.use_facets = False
        image.set_parset_parameters()
        image.apply_amplitudes = True
        image.apply_normalizations = False

        steps, _, _, _ = image._build_applycal_steps()

        assert steps is None
        assert image._selected_applycal_h5parm is None
        assert image._selected_imaging_h5parm is None

    def test_build_applycal_steps_ignores_previous_cycle_fulljones_after_calibration(
        self, field, h5parm_file
    ):
        """Do not silently apply an old full-Jones product after a new solve cycle."""
        _prepare_field_for_image(field)
        field.fulljones_h5parm_filename = str(h5parm_file)
        field.fulljones_h5parm_cycle_number = 1
        field.calibration_strategy = {"di": ["full_jones"]}
        field.do_image = True
        field.do_calibrate = True

        image = Image(field=field, index=2)
        image.use_facets = False
        image.apply_normalizations = False
        image.set_parset_parameters()

        steps, _, fulljones_h5parm, _ = image._build_applycal_steps()

        assert steps is None
        assert fulljones_h5parm is None

    @pytest.mark.parametrize("with_input_h5parm", [False, True], ids=["fulljones-only", "both"])
    def test_build_applycal_steps_applies_supplied_fulljones_in_image_only_run(
        self, field, h5parm_file, tmp_path, with_input_h5parm
    ):
        """A supplied input_fulljones_h5parm is applied when the strategy only images.

        The image strategy sets no calibration_strategy, so the field falls back to
        the default one, which has no full-Jones solve. The supplied file has no
        cycle number and must still be applied, as the CWL version did.
        """
        input_h5parm = tmp_path / "input_h5parm.h5"
        input_h5parm.touch()
        field.parset["regroup_input_skymodel"] = False
        field.h5parm_filename = str(input_h5parm) if with_input_h5parm else None
        field.parset["input_fulljones_h5parm"] = str(h5parm_file)
        field.fulljones_h5parm_filename = str(h5parm_file)
        field.scan_observations()
        steps = set_image_strategy(field)
        field.update(steps[0], index=1, final_cycle_number=0)
        field.do_predict = False
        field.image_pol = "I"
        field.skip_final_major_iteration = True

        image = Image(field=field, index=1)
        image.use_facets = False
        image.apply_normalizations = False
        image.set_parset_parameters()

        steps, _, fulljones_h5parm, _ = image._build_applycal_steps()

        assert steps is not None
        assert "fulljones" in steps.strip("[]").split(",")
        assert fulljones_h5parm is not None
        assert fulljones_h5parm["path"] == str(h5parm_file)

    def test_image_only_run_with_only_supplied_fulljones_and_single_dde_method(
        self, field, h5parm_file
    ):
        """An image-only run with only full-Jones solutions selects no DD direction.

        Without a sky model the sectors have no central patch. The full-Jones
        solutions are still applied before averaging, so the data are averaged
        as when the DD solutions are pre-applied.
        """
        field.parset["regroup_input_skymodel"] = False
        field.h5parm_filename = None
        field.parset["input_fulljones_h5parm"] = str(h5parm_file)
        field.fulljones_h5parm_filename = str(h5parm_file)
        field.scan_observations()
        steps = set_image_strategy(field)
        field.update(steps[0], index=1, final_cycle_number=0)
        field.image_pol = "I"
        field.skip_final_major_iteration = True
        field.dde_method = "single"
        for sector in field.imaging_sectors:
            # As without a sky model
            del sector.central_patch

        image = _initialize_operation(Image(field=field, index=1), do_predict=False)

        assert image.preapply_dd_solutions is True
        assert "central_patch_name" not in image.input_parms
        assert image.input_parms["prepare_data_applycal_steps"] == "[fulljones]"
        assert image.input_parms["fulljones_h5parm"]["path"] == str(h5parm_file)

    @pytest.mark.parametrize(
        "do_calibrate, use_facets, solution_dir, supplied, expected_steps",
        [
            (True, False, "input", True, "[fulljones,fastphase]"),
            (False, False, "input", True, "[fulljones,fastphase]"),
            (False, True, "input", True, "[fulljones]"),
            (True, False, "old_run/solutions/calibrate_di_3", True, "[fulljones,fastphase]"),
            (False, False, "old_run/solutions/calibrate_3", True, "[fulljones,fastphase]"),
            (False, False, "solutions/calibrate_di_1", False, "[fastphase]"),
        ],
        ids=[
            "supplied-calibrating",
            "supplied-image-only",
            "supplied-facets",
            "supplied-from-earlier-di-run-calibrating",
            "supplied-from-earlier-dd-run-image-only",
            "solved-in-cycle-1",
        ],
    )
    def test_build_applycal_steps_fulljones_outside_strategy(
        self,
        field,
        h5parm_file,
        tmp_path,
        do_calibrate,
        use_facets,
        solution_dir,
        supplied,
        expected_steps,
    ):
        """Only the supplied full-Jones file is applied when the strategy has no full-Jones solve.

        A file from Rapthor's own full-Jones solve belongs to the cycle that made it:
        a later strategy without that solve calibrated without it.
        """
        fulljones_h5parm = tmp_path / solution_dir / "fulljones-solutions.h5"
        fulljones_h5parm.parent.mkdir(parents=True)
        fulljones_h5parm.touch()
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.dd_h5parm_filename = str(h5parm_file)
        field.dd_h5parm_cycle_number = 2 if do_calibrate else 1
        field.fulljones_h5parm_filename = str(fulljones_h5parm)
        if supplied:
            field.parset["input_fulljones_h5parm"] = str(fulljones_h5parm)
        else:
            field.fulljones_h5parm_cycle_number = 1
        field.calibration_strategy = {"dd": ["fast_phase"]}
        field.do_image = True
        field.do_calibrate = do_calibrate

        image = Image(field=field, index=2)
        image.use_facets = use_facets
        image.apply_normalizations = False
        image.set_parset_parameters()

        steps, _, fulljones_record, _ = image._build_applycal_steps()

        assert steps == expected_steps
        if "fulljones" in expected_steps:
            assert fulljones_record["path"] == str(fulljones_h5parm)
        else:
            assert fulljones_record is None

    def test_set_input_parameters_dd_slow_only_facets_get_h5parm(self, field, h5parm_file):
        """Single DD slow-gain phase solves still provide an h5parm to WSClean facets."""
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.dd_h5parm_filename = str(h5parm_file)
        field.calibration_strategy = {"dd": ["slow_gains"]}
        field.apply_amplitudes = True
        field.dd_apply_amplitudes = True
        field.apply_diagonal_solutions = True

        image = Image(field=field, index=1)
        image.use_facets = True
        image.apply_normalizations = False
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["prepare_data_applycal_steps"] is None
        assert image.input_parms["prepare_data_h5parm"] is None
        assert image.input_parms["h5parm"]["path"] == str(h5parm_file)
        assert image.input_parms["soltabs"] == "amplitude000,phase000"
        assert image.input_parms["diagonal_visibilities"] is True
        assert image.input_parms["scalar_visibilities"] is False

    def test_set_input_parameters_preapplies_di_slow_and_images_with_dd_facets(
        self, field, h5parm_file, tmp_path
    ):
        """DI slow gains are pre-applied while DD gains remain WSClean facet inputs."""
        di_h5parm = tmp_path / "di-solutions.h5"
        di_h5parm.touch()
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.di_h5parm_filename = str(di_h5parm)
        field.di_h5parm_cycle_number = 1
        field.di_apply_amplitudes = True
        field.dd_h5parm_filename = str(h5parm_file)
        field.dd_h5parm_cycle_number = 1
        field.calibration_strategy = {"di": ["slow_gains"], "dd": ["fast_phase"]}
        field.apply_amplitudes = False

        image = Image(field=field, index=1)
        image.use_facets = True
        image.apply_normalizations = False
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["prepare_data_applycal_steps"] == "[slowgain]"
        assert image.input_parms["prepare_data_h5parm"]["path"] == str(di_h5parm)
        assert image.input_parms["h5parm"]["path"] == str(h5parm_file)
        assert image._selected_applycal_h5parm == str(di_h5parm)
        assert image._selected_imaging_h5parm == str(h5parm_file)

    def test_set_input_parameters_keeps_dd_amplitudes_after_di_phase_solve(
        self, field, h5parm_file, tmp_path
    ):
        """A DD slow-gain product stays applied when a DI phase solve is the latest product."""
        di_h5parm = _configure_dd_amplitudes_then_di_phases(field, h5parm_file, tmp_path)

        image = Image(field=field, index=1)
        image.use_facets = False
        image.apply_normalizations = False
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["prepare_data_applycal_steps"] == "[fastphase,slowgain]"
        assert image.input_parms["prepare_data_h5parm"]["path"] == str(h5parm_file)

    def test_set_input_parameters_images_dd_amplitudes_with_facets_after_di_phase_solve(
        self, field, h5parm_file, tmp_path
    ):
        """WSClean facet imaging applies the DD amplitudes even when a DI phase solve came last."""
        di_h5parm = _configure_dd_amplitudes_then_di_phases(field, h5parm_file, tmp_path)
        field.apply_diagonal_solutions = True

        image = Image(field=field, index=1)
        image.use_facets = True
        image.apply_normalizations = False
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["h5parm"]["path"] == str(h5parm_file)
        assert image.input_parms["soltabs"] == "amplitude000,phase000"
        assert image.input_parms["prepare_data_applycal_steps"] == "[fastphase]"
        assert image.input_parms["prepare_data_h5parm"]["path"] == str(di_h5parm)

    def test_image_only_cycle_can_reuse_previous_cycle_solutions(
        self, field, h5parm_file, tmp_path
    ):
        """Explicit image-only cycles carry forward prior calibration products."""
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        previous_calibration_skymodel = field.calibration_skymodel_file
        current_calibration_skymodel = tmp_path / "calibrate_2" / "calibration_skymodel.txt"
        current_calibration_skymodel.parent.mkdir()
        current_calibration_skymodel.write_text("FORMAT = Name, Type, Ra, Dec, I\n")
        field.calibration_skymodel_file = str(current_calibration_skymodel)
        field.calibration_skymodel_file_prev_cycle = previous_calibration_skymodel
        field.dd_h5parm_filename = str(h5parm_file)
        field.dd_h5parm_cycle_number = 1
        field.fulljones_h5parm_filename = str(h5parm_file)
        field.fulljones_h5parm_cycle_number = 1
        field.calibration_strategy = {"dd": ["fast_phase"]}
        field.do_image = True
        field.do_calibrate = False

        image = Image(field=field, index=2)
        image.use_facets = True
        image.apply_normalizations = False
        image.set_parset_parameters()
        image.set_input_parameters()

        assert image.input_parms["prepare_data_applycal_steps"] is None
        assert image.input_parms["h5parm"]["path"] == str(h5parm_file)
        assert image.input_parms["fulljones_h5parm"] is None
        assert image.input_parms["skymodel"]["path"] == previous_calibration_skymodel

    def test_image_operation_sets_mask_file(
        self, field, h5parm_file, monkeypatch, expected_image_output
    ):
        """
        Test that running an image operation with a mocked image flow
        sets sector.I_mask_file to the correct value when use_clean_mask
        is set to True in the parset.
        """
        field.parset["imaging_specific"]["use_clean_mask"] = True
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        _mock_image_flow(monkeypatch, expected_image_output)
        image = _initialize_operation(Image(field=field, index=1), do_predict=False)
        image.run()

        # Check that the sector's mask_filename is set
        sector = field.imaging_sectors[0]
        assert sector.I_mask_file is not None
        assert "mask.fits" in sector.I_mask_file
        assert "sector_1" in sector.I_mask_file

    @pytest.mark.parametrize("use_clean_mask", [True, False])
    def test_image_with_previous_mask(
        self, field, h5parm_file, monkeypatch, expected_image_output, use_clean_mask
    ):
        """
        Test that a second image operation uses the mask from the first one.
        The first image operation mocks the image flow, and the second one checks
        that previous_mask_filename is set correctly in input_parms.
        """
        field.parset["imaging_specific"]["use_clean_mask"] = use_clean_mask
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        _mock_image_flow(monkeypatch, expected_image_output)

        # First image operation
        image1 = _initialize_operation(Image(field=field, index=1), do_predict=False)
        image1.run()

        # Get the mask file from the first operation
        sector = field.imaging_sectors[0]
        first_mask_file = sector.I_mask_file
        if use_clean_mask:
            assert first_mask_file is not None
        else:
            assert first_mask_file is None

        # Second image operation - simulate reusing the mask from first operation
        # Create a new Image operation with index=2 but don't call field.update()
        image2 = Image(field=field, index=2)
        image2.set_parset_parameters()
        image2.set_input_parameters()

        # Check that previous_mask_filename is set to the mask from the first operation
        assert image2.input_parms["previous_mask_filename"] is not None

        # previous_mask_filename should be a list with one element for one sector
        previous_masks = image2.input_parms["previous_mask_filename"]
        assert isinstance(previous_masks, list)
        assert len(previous_masks) == 1
        # The first mask should be set to the File record from the first operation's mask
        if use_clean_mask:
            assert previous_masks[0] is not None
        else:
            assert previous_masks[0] is None


class TestImageInitial:
    def test_set_parset_parameters(self, image_initial):
        assert image_initial.parset_parms["apply_screens"] is False
        assert image_initial.parset_parms["use_facets"] is False
        assert image_initial.parset_parms["save_source_list"] is True
        assert image_initial.parset_parms["preapply_dd_solutions"] is False
        assert image_initial.parset_parms["make_image_cube"] is False
        assert image_initial.parset_parms["compress_images"] is (
            image_initial.field.compress_selfcal_images
        )

    def test_set_input_parameters(self, image_initial):
        assert image_initial.input_parms["image_name"] == [
            image_initial.field.full_field_sector.name
        ]
        assert image_initial.input_parms["pol"] == "I"
        assert image_initial.input_parms["save_source_list"] is True
        assert image_initial.input_parms["skip_final_iteration"] is True
        assert image_initial.input_parms["apply_time_frequency_smearing"] is False
        assert image_initial.do_predict is False
        assert image_initial.do_multiscale_clean is True
        assert image_initial.apply_amplitudes is False
        assert image_initial.apply_fulljones is False
        assert image_initial.apply_normalizations is False
        assert image_initial.correct_smearing_in_imaging is False
        assert image_initial.skip_final_major_iteration is True
        assert image_initial.disable_clean is False

    @pytest.mark.parametrize("correct_smearing_in_imaging", [True, False])
    def test_initial_image_with_correct_smearing_in_imaging_true(
        self, field, correct_smearing_in_imaging
    ):
        """
        Regression test for smearing not being disabled when correct_smearing_in_imaging=True.
        """
        field.correct_smearing_in_imaging = correct_smearing_in_imaging
        _prepare_field_for_initial_image(field)

        image_initial = _initialize_operation(ImageInitial(field))

        assert image_initial.input_parms["apply_time_frequency_smearing"] is False
        assert image_initial.correct_smearing_in_imaging is False

    def test_run(self, image_initial):
        image_initial.run()
        assert image_initial.is_done()

    def test_finalize_saves_astrometry_offsets(self, image_initial):
        image_initial.run()

        plots_dir = Path(image_initial.parset["dir_working"]) / "plots" / "initial_image"
        assert image_initial.outputs["sector_offsets"] == [
            file_record(plots_dir / "sector_1_offsets.txt")
        ]
        assert (plots_dir / "sector_1_offsets.txt").is_file()

    @pytest.mark.parametrize("dde_method", ["single", "full"])
    def test_initial_image_with_dde_method_single_does_not_raise(self, field, dde_method):
        """
        Regression test for AttributeError when generate_initial_image=True.
        """
        # Set dde_method to 'single' to trigger the bug condition
        field.parset["imaging_specific"]["dde_method"] = dde_method
        field.dde_method = dde_method  # Ensure the field attribute is also set
        _prepare_field_for_initial_image(field)

        image_initial = _initialize_operation(ImageInitial(field))

        # This should NOT raise AttributeError: 'Sector' object has no attribute 'central_patch'
        # The bug causes this to fail because preapply_dd_solutions is incorrectly True
        # Verify apply_none is True and preapply_dd_solutions is False
        assert image_initial.apply_none is True, "apply_none should be True for ImageInitial"
        assert image_initial.preapply_dd_solutions is False, (
            "preapply_dd_solutions should be False for ImageInitial even with dde_method='single'"
        )

    def test_initial_image_save_model_image(self, field):
        field.parset["imaging_specific"]["save_filtered_model_image"] = True
        _prepare_field_for_initial_image(field)
        image_initial = _initialize_operation(ImageInitial(field))

        assert image_initial.input_parms["save_filtered_model_image"]

    def test_finalize_without_diagnostic_plots(self, image_initial):
        image_initial.run()
        assert image_initial.is_done()
        # Simulate missing diagnostic plots
        image_initial.outputs["sector_diagnostic_plots"][0] = None
        # Handles missing diagnostic plots gracefully without raising
        # an exception
        image_initial.finalize()


class TestImageNormalize:
    def test_set_input_parameters_images_all_channels(self, field, monkeypatch):
        """The normalizations are applied in every later cycle, so they use all channels."""
        _prepare_field_for_normalize_image(field)
        field.channel_step = 4
        calls = spy_sector_channel_steps(monkeypatch, [field.normalize_sector])
        image_normalize = ImageNormalize(field=field, index=1)
        image_normalize.set_parset_parameters()
        image_normalize.set_input_parameters()

        assert calls == [1]

    def test_set_parset_parameters(self, field):
        _prepare_field_for_normalize_image(field)
        image_normalize = ImageNormalize(field=field, index=1)
        image_normalize.set_parset_parameters()
        assert (
            image_normalize.parset_parms["use_mpi"] == field.parset["imaging_specific"]["use_mpi"]
        )
        assert image_normalize.parset_parms["pipeline_working_dir"] is not None
        assert image_normalize.parset_parms["normalize_flux_scale"] is True
        assert image_normalize.parset_parms["image_cube_stokes_list"] == ["I"]

    def test_set_input_parameters(self, field):
        _prepare_field_for_normalize_image(field)
        image_normalize = ImageNormalize(field=field, index=1)
        image_normalize.set_parset_parameters()
        image_normalize.set_input_parameters()
        assert image_normalize.field.normalize_sector.auto_mask == 5.0
        assert image_normalize.field.normalize_sector.auto_mask_nmiter == 2.0
        assert image_normalize.field.normalize_sector.threshisl == 4.0
        assert image_normalize.field.normalize_sector.threshpix == 5.0
        assert image_normalize.field.normalize_sector.max_nmiter == 8
        assert image_normalize.field.normalize_sector.max_wsclean_nchannels == 8
        assert image_normalize.field.normalize_sector.channel_width_hz == 4e6
        assert image_normalize.field.normalize_sector.channel_width_hz == 4e6

        assert image_normalize.apply_normalizations is False
        assert image_normalize.do_predict is False
        assert image_normalize.do_multiscale_clean is False
        assert image_normalize.imaging_parameters["cellsize_arcsec"] == 6.0
        assert image_normalize.imaging_parameters["robust"] == -0.5
        assert image_normalize.imaging_parameters["taper_arcsec"] == 24.0

    @pytest.mark.parametrize("supplied", [True, False], ids=["supplied", "none"])
    def test_supplied_fulljones_is_applied_without_scalar_solutions(
        self, field, h5parm_file, supplied
    ):
        """The normalization image is corrected like the images it normalizes.

        Without scalar solutions, a supplied full-Jones file is still applied to the
        later images, so the flux scale must be measured on data corrected by it.
        """
        _prepare_field_for_normalize_image(field)
        field.h5parm_filename = None
        field.dde_method = "single"
        if supplied:
            field.parset["input_fulljones_h5parm"] = str(h5parm_file)
            field.fulljones_h5parm_filename = str(h5parm_file)

        image_norm = _initialize_operation(ImageNormalize(field, index=1), do_predict=False)

        assert image_norm.apply_none is not supplied
        # No solutions are applied after the averaging
        assert image_norm.preapply_dd_solutions is True
        assert "central_patch_name" not in image_norm.input_parms
        if supplied:
            assert image_norm.input_parms["prepare_data_applycal_steps"] == "[fulljones]"
            assert image_norm.input_parms["fulljones_h5parm"]["path"] == str(h5parm_file)
        else:
            assert image_norm.input_parms["prepare_data_applycal_steps"] is None

    def test_finalize(self, image_normalize):
        image_normalize.run()
        image_normalize.finalize()

    def test_finalize_saves_diagnostics_for_publishing(self, image_normalize):
        image_normalize.run()

        plots_dir = Path(image_normalize.parset["dir_working"]) / "plots" / image_normalize.name
        diagnostics_path = Path(image_normalize.outputs["sector_diagnostics"][0]["path"])
        assert diagnostics_path.parent == plots_dir
        assert diagnostics_path.is_file()

    def test_run(self, image_normalize):
        image_normalize.run()
        assert image_normalize.is_done()

    def test_facets_are_counted_in_the_image_that_wsclean_makes(
        self, field, monkeypatch, h5parm_file
    ):
        # From the second cycle, the normalization sector is copied from an
        # imaging sector with its image size, and imaged with 6" pixels
        # instead, without a new image size
        _prepare_field_for_image(field, h5parm_filename=h5parm_file)
        field.imaging_sectors[0].imsize = [400, 300]
        field.define_normalize_sector()
        image_sizes = []

        def fake_count_facets_in_image(facets, **image):
            image_sizes.append((image["image_width_ra"], image["image_width_dec"]))
            return 1

        monkeypatch.setattr(
            "rapthor.operations.image.base.count_facets_in_image", fake_count_facets_in_image
        )
        _initialize_operation(ImageNormalize(field, index=1), do_predict=False, use_facets=True)

        assert image_sizes == [(pytest.approx(400 * 6 / 3600), pytest.approx(300 * 6 / 3600))]

    def test_save_model_image(self, field):
        field.parset["imaging_specific"]["save_filtered_model_image"] = True
        _prepare_field_for_normalize_image(field)
        image_norm = _initialize_operation(ImageNormalize(field, index=1), do_predict=False)
        assert image_norm.input_parms["save_filtered_model_image"]

    def test_run_with_execute_mock(self, field):
        field.parset["imaging_specific"]["save_filtered_model_image"] = True
        _prepare_field_for_normalize_image(field)

    def test_normalization_skymodel(self, field):
        """Test to check that the paths to the normalization sky models are set"""
        field.normalization_skymodels = [
            "path/to/normalization_skymodel_1.txt",
            "path/to/normalization_skymodel_2.txt",
        ]
        field.normalization_reference_frequencies = [142000000.0, 142001000.0]
        _prepare_field_for_normalize_image(field)
        image_norm = _initialize_operation(ImageNormalize(field, index=1))
        assert (
            image_norm.input_parms["normalization_skymodels"][0]["path"]
            == "path/to/normalization_skymodel_1.txt"
        )
        assert (
            image_norm.input_parms["normalization_skymodels"][1]["path"]
            == "path/to/normalization_skymodel_2.txt"
        )
        assert image_norm.input_parms["normalization_reference_frequencies"] == [
            142000000.0,
            142001000.0,
        ]

    @pytest.mark.parametrize("allow_internet_access", [True, False])
    def test_allow_internet_access(
        self, field, allow_internet_access, monkeypatch, expected_image_output
    ):
        """Test to check that the allow_internet_access flag is set for ImageNormalize"""
        field.parset["cluster_specific"]["allow_internet_access"] = allow_internet_access
        _prepare_field_for_normalize_image(field)
        image_norm = _initialize_operation(ImageNormalize(field, index=1))

        assert image_norm.input_parms["allow_internet_access"] is allow_internet_access
        assert image_norm.parset_parms["allow_internet_access"] is allow_internet_access
        assert image_norm.allow_internet_access is allow_internet_access

        _mock_image_flow(monkeypatch, expected_image_output)
        image_norm.run()
        assert image_norm.is_done()


def test_report_sector_diagnostics_returns_best_non_nvss_flux_ratio(mocker):
    diagnostics = {
        "theoretical_rms": 1.0e-5,
        "min_rms_flat_noise": 2.0e-5,
        "median_rms_flat_noise": 3.0e-5,
        "dynamic_range_global_flat_noise": 10.0,
        "min_rms_true_sky": 2.5e-5,
        "median_rms_true_sky": 3.5e-5,
        "dynamic_range_global_true_sky": 12.0,
        "nsources": 10,
        "freq": 150.0e6,
        "beam_fwhm": [0.001, 0.002, 45.0],
        "unflagged_data_fraction": 0.9,
        "meanClippedRatio_TGSS": 1.2,
        "stdClippedRatio_TGSS": 0.2,
        "meanClippedRatio_LOTSS": 0.95,
        "stdClippedRatio_LOTSS": 0.05,
        "meanClippedRatio_NVSS": 0.8,
        "stdClippedRatio_NVSS": 0.01,
        "meanClippedRAOffsetDeg": 1.0 / 3600.0,
        "stdClippedRAOffsetDeg": 0.1 / 3600.0,
        "meanClippedDecOffsetDeg": -2.0 / 3600.0,
        "stdClippedDecOffsetDeg": 0.2 / 3600.0,
    }
    log = mocker.Mock()

    ratio, std = report_sector_diagnostics("sector_1", diagnostics, log)

    assert ratio == 0.95
    assert std == 0.1
    log.warning.assert_not_called()


@pytest.mark.parametrize(
    ("source_finding", "expected"),
    [
        pytest.param(None, "Number of sources found by PyBDSF = 10", id="pybdsf"),
        pytest.param({"selected": "hebog"}, "Number of sources found by Hebog = 10", id="hebog"),
        pytest.param(
            {
                "selected": "hebog",
                "comparison": {"pybdsf": {"source_count": 9}, "matched_source_count": 8},
            },
            "Number of sources found by Hebog = 10 (PyBDSF found 9, 8 matched)",
            id="dual-run",
        ),
    ],
)
def test_report_sector_diagnostics_names_the_source_finder(mocker, source_finding, expected):
    """The source count names the finder whose sources Rapthor used."""
    diagnostics = {
        "theoretical_rms": 1.0e-5,
        "min_rms_flat_noise": 2.0e-5,
        "median_rms_flat_noise": 3.0e-5,
        "dynamic_range_global_flat_noise": 10.0,
        "min_rms_true_sky": 2.5e-5,
        "median_rms_true_sky": 3.5e-5,
        "dynamic_range_global_true_sky": 12.0,
        "nsources": 10,
        "freq": 150.0e6,
        "beam_fwhm": [0.001, 0.002, 45.0],
        "unflagged_data_fraction": 0.9,
    }
    if source_finding is not None:
        diagnostics["source_finding"] = source_finding
    log = mocker.Mock()

    report_sector_diagnostics("sector_1", diagnostics, log)

    messages = [call.args[0] % call.args[1:] for call in log.info.call_args_list]
    assert f"    {expected}" in messages


@pytest.mark.parametrize(
    ("number", "limit", "expected"),
    [
        (12, 12, 12),
        (12, 7, 6),
        (12, 5, 4),
        (11, 10, 1),
        (0, 8, 1),
    ],
)
def test_get_max_divisor_less_than_or_equal(number, limit, expected):
    assert get_max_divisor_less_than_or_equal(number, limit) == expected


@pytest.mark.parametrize(
    ("num_threads", "requested_tasks", "max_work_units", "expected"),
    [
        (12, 8, 5, 4),
        (12, 6, 6, 6),
        (12, 99, 3, 3),
        (192, 24, 20, 16),
        (0, 0, 0, 1),
        # No divisor of the thread count is close to the allowed task count
        (11, 8, 4, 4),
        (47, 8, 30, 8),
        (94, 11, 30, 11),
        (192, 24, 23, 23),
        # Never more tasks than threads
        (4, 24, 30, 4),
    ],
)
def test_adjust_parallel_gridding_tasks_caps_to_work_units_and_prefers_thread_divisor(
    num_threads, requested_tasks, max_work_units, expected
):
    assert adjust_parallel_gridding_tasks(num_threads, requested_tasks, max_work_units) == expected


@pytest.mark.parametrize("image_pol, makes_filtered_model", [("I", True), ("IQUV", False)])
def test_filtered_model_image_is_made_only_for_stokes_i(
    field, monkeypatch, image_pol, makes_filtered_model
):
    # With Stokes QUV there is no filtered sky model to draw, and the image of
    # an earlier cycle must not be mosaicked as this cycle's product
    field.parset["imaging_specific"]["save_filtered_model_image"] = True
    _prepare_field_for_image(field)
    field.image_pol = image_pol
    sector = field.imaging_sectors[0]
    sector.filtered_model_file_apparent_sky = "image_0/sector_1-filtered-model.fits"
    _mock_image_flow(
        monkeypatch,
        {
            "sector_I_images": [["sector_1-MFS-I-image-pb.fits", "sector_1-MFS-I-image.fits"]],
            "sector_extra_images": [[f"sector_1-MFS-{pol}-model-pb.fits" for pol in image_pol]],
            "filtered_skymodel_true_sky": ["sector_1.true_sky.txt"],
            "filtered_skymodel_apparent_sky": ["sector_1.apparent_sky.txt"],
            "pybdsf_catalog": ["sector_1.source_catalog.fits"],
            "sector_diagnostics": ["sector_1_diagnostics.json"],
        },
    )
    image = _initialize_operation(Image(field=field, index=1), do_predict=False)

    assert image.input_parms["save_filtered_model_image"] is makes_filtered_model
    image.run()
    filtered_model = getattr(sector, "filtered_model_file_apparent_sky", None)
    assert (filtered_model is not None) is makes_filtered_model
    assert filtered_model != "image_0/sector_1-filtered-model.fits"
