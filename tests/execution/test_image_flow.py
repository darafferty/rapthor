import json
import os
import shlex
from copy import deepcopy
from pathlib import Path

import pytest

import rapthor.execution.image.diagnostics as image_diagnostics_module
import rapthor.execution.image.outputs as image_outputs_module
import rapthor.execution.image.preparation as image_preparation_module
import rapthor.execution.image.sector as image_sector_module
import rapthor.execution.image.wsclean as image_wsclean_module
import rapthor.operations.image.base as image_operation_module
from rapthor.execution.commands import build_fpack_command, normalize_command
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.image.builders import image_payload_from_inputs
from rapthor.execution.image.commands import (
    ATERM_CONFIG_FILENAME,
    CUBE_CATALOG_MODULE,
    FILTER_SKYMODEL_MODULE,
    PrepareImagingDataOptions,
    WscleanFacetOptions,
    WscleanOptions,
    WscleanScreenOptions,
    build_aterm_config_content,
    build_filter_skymodel_command,
    build_make_catalog_from_image_cube_command,
    build_make_residual_visibilities_command,
    build_prepare_imaging_data_command,
    build_wsclean_facets_command,
    build_wsclean_mpi_facets_command,
    build_wsclean_mpi_no_dde_command,
    build_wsclean_mpi_screens_command,
    build_wsclean_no_dde_command,
    build_wsclean_restore_command,
    build_wsclean_screens_command,
)
from rapthor.execution.image.diagnostics import _imaged_channel_steps
from rapthor.execution.image.flow import (
    image_flow,
    image_sector_concatenate_task,
    image_sector_diagnostics_task,
    image_sector_filter_skymodel_task,
    image_sector_finalize_task,
    image_sector_finish_wsclean_task,
    image_sector_prepare_outputs_task,
    image_sector_prepare_visibility_task,
    image_sector_wsclean_task,
)
from rapthor.execution.image.validation import validate_image_payload
from rapthor.lib.field import Field as RapthorField
from rapthor.lib.records import directory_record, file_record, validate_output_record
from rapthor.operations.image.base import Image
from rapthor.operations.image.initial import ImageInitial
from rapthor.operations.image.normalize import ImageNormalize
from tests.execution.conftest import run_flow_for_test

FIXTURE_DIR = Path(__file__).parent / "fixtures"
CUBE_CATALOG_COMMAND_PREFIX = ["python3", "-m", CUBE_CATALOG_MODULE]
CUBE_CATALOG_COMMAND_NAME = " ".join(CUBE_CATALOG_COMMAND_PREFIX)
FILTER_SKYMODEL_COMMAND_PREFIX = ["python3", "-m", FILTER_SKYMODEL_MODULE]
FILTER_SKYMODEL_COMMAND_NAME = " ".join(FILTER_SKYMODEL_COMMAND_PREFIX)


def _is_cube_catalog_command(command: list[str]) -> bool:
    """Return whether command tokens invoke the image-cube catalog adapter."""
    return command[: len(CUBE_CATALOG_COMMAND_PREFIX)] == CUBE_CATALOG_COMMAND_PREFIX


def _cube_catalog_args(command: list[str]) -> list[str]:
    """Return image-cube catalog adapter arguments without the Python module prefix."""
    assert _is_cube_catalog_command(command)
    return command[len(CUBE_CATALOG_COMMAND_PREFIX) :]


def _is_filter_skymodel_command(command: list[str]) -> bool:
    """Return whether command tokens invoke the skymodel filter adapter."""
    return command[: len(FILTER_SKYMODEL_COMMAND_PREFIX)] == FILTER_SKYMODEL_COMMAND_PREFIX


def _filter_skymodel_args(command: list[str]) -> list[str]:
    """Return skymodel filter adapter arguments without the Python module prefix."""
    assert _is_filter_skymodel_command(command)
    return command[len(FILTER_SKYMODEL_COMMAND_PREFIX) :]


def _command_name(command: list[str]) -> str:
    """Return a readable command name for assertions."""
    if _is_cube_catalog_command(command):
        return CUBE_CATALOG_COMMAND_NAME
    if _is_filter_skymodel_command(command):
        return FILTER_SKYMODEL_COMMAND_NAME
    return command[0]


def _sector_i_image_records(root: Path, stem: str = "sector_1-MFS-I", compressed: bool = False):
    """Return non-PB, PB, and astrometry-corrected PB image records for Stokes I."""
    suffix = ".fits.fz" if compressed else ".fits"
    return [
        file_record(root / f"{stem}-image{suffix}"),
        file_record(root / f"{stem}-image-pb{suffix}"),
        file_record(root / f"{stem}-image-pb-ast{suffix}"),
    ]


@pytest.fixture(autouse=True)
def fake_direct_image_helpers(monkeypatch):
    calls = {
        "blank_image": [],
        "calculate_image_diagnostics": [],
        "make_image_cube": [],
        "make_region_file": [],
        "normalize_flux_scale": [],
        "restore_skymodel": [],
        "ensure_image_beam": [],
        "select_concatenation_command": [],
    }

    def fake_blank_image(
        output_image,
        input_image=None,
        vertices_file=None,
        reference_ra_deg=None,
        reference_dec_deg=None,
        cellsize_deg=None,
        imsize=None,
    ):
        calls["blank_image"].append(
            {
                "output_image": output_image,
                "input_image": input_image,
                "vertices_file": vertices_file,
                "reference_ra_deg": reference_ra_deg,
                "reference_dec_deg": reference_dec_deg,
                "cellsize_deg": cellsize_deg,
                "imsize": imsize,
            }
        )
        output_path = Path(output_image)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("mask")

    def fake_make_region_file(
        skymodel,
        ra_mid,
        dec_mid,
        width_ra,
        width_dec,
        region_file,
        *,
        enclose_names=True,
    ):
        calls["make_region_file"].append(
            {
                "skymodel": skymodel,
                "ra_mid": ra_mid,
                "dec_mid": dec_mid,
                "width_ra": width_ra,
                "width_dec": width_dec,
                "region_file": region_file,
                "enclose_names": enclose_names,
            }
        )
        region_path = Path(region_file)
        region_path.parent.mkdir(parents=True, exist_ok=True)
        region_path.write_text("region")

    def fake_ensure_image_beam(fits_image_filename, beam_size_arcsec):
        calls["ensure_image_beam"].append(
            {
                "fits_image_filename": fits_image_filename,
                "beam_size_arcsec": beam_size_arcsec,
            }
        )
        Path(fits_image_filename).touch(exist_ok=True)

    def fake_make_image_cube(input_image_filenames, output_image_filename):
        calls["make_image_cube"].append(
            {
                "input_image_filenames": list(input_image_filenames),
                "output_image_filename": output_image_filename,
            }
        )
        output_path = Path(output_image_filename)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("cube")
        Path(f"{output_image_filename}_beams.txt").write_text("beams")
        Path(f"{output_image_filename}_frequencies.txt").write_text("frequencies")

    def fake_normalize_flux_scale(source_catalog, ms_file, output_h5parm, **kwargs):
        calls["normalize_flux_scale"].append(
            {
                "source_catalog": source_catalog,
                "ms_file": ms_file,
                "output_h5parm": output_h5parm,
                "kwargs": kwargs,
            }
        )
        output_path = Path(output_h5parm)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("h5parm")

    def fake_restore_skymodel(source_catalog, reference_image, output_image):
        calls["restore_skymodel"].append(
            {
                "source_catalog": str(source_catalog),
                "reference_image": str(reference_image),
                "output_image": str(output_image),
            }
        )
        output_path = Path(output_image)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("model image")

    def fake_calculate_image_diagnostics(
        flat_noise_image,
        flat_noise_rms_image,
        true_sky_image,
        true_sky_rms_image,
        input_catalog,
        obs_ms,
        obs_starttime,
        obs_ntimes,
        diagnostics_file,
        output_root,
        **kwargs,
    ):
        calls["calculate_image_diagnostics"].append(
            {
                "flat_noise_image": flat_noise_image,
                "flat_noise_rms_image": flat_noise_rms_image,
                "true_sky_image": true_sky_image,
                "true_sky_rms_image": true_sky_rms_image,
                "input_catalog": input_catalog,
                "obs_ms": list(obs_ms),
                "obs_starttime": list(obs_starttime),
                "obs_ntimes": list(obs_ntimes),
                "diagnostics_file": diagnostics_file,
                "output_root": output_root,
                "kwargs": kwargs,
            }
        )
        Path(f"{output_root}.image_diagnostics.json").write_text("{}")
        Path(f"{output_root}.astrometry_offsets.json").write_text("{}")
        Path(f"{output_root}.photometry.pdf").write_text("plot")

    def fake_select_concatenation_command(
        msfiles,
        output_file,
        data_colname="DATA",
        concat_property="frequency",
        overwrite=False,
    ):
        calls["select_concatenation_command"].append(
            {
                "msfiles": list(msfiles),
                "output_file": output_file,
                "data_colname": data_colname,
                "concat_property": concat_property,
                "overwrite": overwrite,
            }
        )
        return [
            "taql",
            "select",
            "from",
            "[" + ",".join(f'"{msfile}"' for msfile in msfiles) + "]",
            "giving",
            f'"{output_file}"',
            "AS",
            "PLAIN",
        ]

    monkeypatch.setattr(image_preparation_module, "blank_image", fake_blank_image)
    monkeypatch.setattr(
        image_preparation_module,
        "select_concatenation_command",
        fake_select_concatenation_command,
    )
    monkeypatch.setattr(
        image_preparation_module,
        "make_ds9_region_from_skymodel",
        fake_make_region_file,
    )
    monkeypatch.setattr(image_wsclean_module, "ensure_image_beam", fake_ensure_image_beam)
    monkeypatch.setattr(image_outputs_module, "make_image_cube", fake_make_image_cube)
    monkeypatch.setattr(image_outputs_module, "normalize_flux_scale", fake_normalize_flux_scale)
    monkeypatch.setattr(image_outputs_module, "restore_skymodel", fake_restore_skymodel)
    monkeypatch.setattr(
        image_diagnostics_module,
        "calculate_image_diagnostics",
        fake_calculate_image_diagnostics,
    )
    return calls


@pytest.fixture
def fake_image_shell_operation_cls():
    class FakeImageShellOperation:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.instances.append(self)

        def run(self):
            tokens = shlex.split(self.kwargs["commands"][-1])
            cwd = Path(self.kwargs["working_dir"])
            if tokens[0] == "DP3":
                output_name = next(
                    token.split("=", 1)[1] for token in tokens if token.startswith("msout=")
                )
                (cwd / output_name).mkdir(parents=True, exist_ok=True)
            elif tokens[0] == "taql":
                output_path = Path(tokens[tokens.index("giving") + 1].strip("\"'"))
                if not output_path.is_absolute():
                    output_path = cwd / output_path
                output_path.mkdir(parents=True, exist_ok=True)
            elif tokens[0] in {"wsclean", "mpirun"}:
                if tokens[0] == "wsclean" and "-restore-list" in tokens:
                    (cwd / tokens[-1]).write_text("restored image")
                    return "OK"
                if tokens[0] == "mpirun":
                    tokens = ["wsclean"] + tokens[tokens.index("wsclean-mp") + 1 :]
                image_name = tokens[tokens.index("-name") + 1]
                pol = tokens[tokens.index("-pol") + 1].upper()
                temp_dir = Path(tokens[tokens.index("-temp-dir") + 1])
                if not temp_dir.is_absolute():
                    temp_dir = cwd / temp_dir
                assert temp_dir.is_dir()
                (temp_dir / "wsclean.tmp").write_text("temporary")
                channels_out = int(tokens[tokens.index("-channels-out") + 1])
                if pol == "I":
                    for suffix in [
                        "-MFS-I-image.fits",
                        "-MFS-I-image-pb.fits",
                        "-MFS-I-residual.fits",
                        "-MFS-I-model-pb.fits",
                        "-MFS-I-dirty.fits",
                    ]:
                        (cwd / f"{image_name}{suffix}").write_text("image")
                    for channel in range(channels_out):
                        (cwd / f"{image_name}-{channel:04d}-I-image-pb.fits").write_text("channel")
                else:
                    for suffix in ["-MFS-image.fits", "-MFS-image-pb.fits"]:
                        (cwd / f"{image_name}{suffix}").write_text("image")
                    for stokes in "QUV":
                        for suffix in ["image.fits", "image-pb.fits"]:
                            (cwd / f"{image_name}-MFS-{stokes}-{suffix}").write_text("image")
                    for stokes in "IQUV":
                        for suffix in ["residual.fits", "model-pb.fits", "dirty.fits"]:
                            (cwd / f"{image_name}-MFS-{stokes}-{suffix}").write_text("image")
                    for channel in range(channels_out):
                        (cwd / f"{image_name}-{channel:04d}-image-pb.fits").write_text("channel")
                        for stokes in "QUV":
                            (cwd / f"{image_name}-{channel:04d}-{stokes}-image-pb.fits").write_text(
                                "channel"
                            )
                if "-save-source-list" in tokens:
                    for suffix in ["-sources.txt", "-sources-pb.txt"]:
                        (cwd / f"{image_name}{suffix}").write_text("skymodel")
            elif tokens[0] == "fpack":
                assert Path(tokens[-1]).is_file()
                Path(tokens[tokens.index("-O") + 1]).write_text("compressed")
            elif _is_filter_skymodel_command(tokens):
                filter_args = _filter_skymodel_args(tokens)
                output_root = Path(filter_args[4])
                for suffix in [
                    ".true_sky.txt",
                    ".apparent_sky.txt",
                    ".flat_noise_rms.fits",
                    ".true_sky_rms.fits",
                    ".source_catalog.fits",
                ]:
                    Path(f"{output_root}{suffix}").write_text("filter")
                Path(f"{output_root}.image_diagnostics.json").write_text("{}")
                true_sky_image = Path(filter_args[1])
                (output_root.parent / f"{true_sky_image.name}.mask.fits").write_text("mask")
            elif _is_cube_catalog_command(tokens):
                catalog_args = _cube_catalog_args(tokens)
                output_catalog = Path(catalog_args[3])
                output_catalog.parent.mkdir(parents=True, exist_ok=True)
                output_catalog.write_text("catalog")
            else:
                raise AssertionError(f"Unexpected command: {tokens[0]}")
            return "OK"

    return FakeImageShellOperation


class NoOutputShellOperation:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def run(self):
        return "OK"


class FailingShellOperation:
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def run(self):
        raise RuntimeError("image failed")


class ObservationStub:
    def __init__(self, ms_filename: str, starttime: float, numsamples: int):
        self.ms_filename = ms_filename
        self.starttime = starttime
        self.numsamples = numsamples
        self.timepersample = 1.0
        self.channels_are_regular = True
        self.parameters = {}

    def data_summary(self):
        return {
            "name": "obs.ms",
            "time_slots": self.numsamples,
            "duration_seconds": self.numsamples * self.timepersample,
            "channels": 1,
            "baselines": 1,
            "visibilities": self.numsamples,
        }


class SectorStub:
    def __init__(self, observations=None):
        self.name = "sector_1"
        self.diagnostics = []
        self.observations = observations or []
        self.I_mask_file = None
        self.ra = 123.0
        self.dec = 45.0
        self.wsclean_nchannels = 4
        self.wsclean_deconvolution_channels = 2
        self.wsclean_spectral_poly_order = 2
        self.imsize = [1024, 1024]
        self.width_ra = 2.0
        self.width_dec = 2.5
        self.vertices_file = "/data/sector_1.vertices"
        self.region_file = None
        self.wsclean_niter = 1000
        self.wsclean_nmiter = 5
        self.robust = -0.5
        self.cellsize_deg = 0.001
        self.min_uv_lambda = 80.0
        self.max_uv_lambda = 1000000.0
        self.mgain = 0.85
        self.taper_arcsec = 0.0
        self.local_rms_strength = 0.0
        self.local_rms_window = 25.0
        self.local_rms_method = "rms-with-min"
        self.auto_mask = 5.0
        self.auto_mask_nmiter = 1
        self.idg_mode = "cpu"
        self.mem_limit_gb = 8.0
        self.threshisl = 4.0
        self.threshpix = 5.0
        self.multiscale = True
        self.dd_psf_grid = [1, 1]

    def set_imaging_parameters(
        self,
        do_multiscale=False,
        recalculate_imsize=False,
        imaging_parameters=None,
        preapply_dd_solutions=False,
        channel_step=1,
    ):
        self.multiscale = bool(do_multiscale)
        for index, obs in enumerate(self.observations):
            obs.parameters["ms_filename"] = obs.ms_filename
            obs.parameters["ms_prep_filename"] = f"{self.name}_obs_{index}_prep.ms"
            obs.parameters["image_freqstep"] = 4
            obs.parameters["image_timestep"] = 2
            obs.parameters["image_bda_maxinterval"] = 8
            obs.parameters["image_bda_minchannels"] = 3
            obs.parameters["image_channel_step"] = channel_step
            obs.parameters["image_first_channel"] = (channel_step - 1) // 2

    def get_obs_parameters(self, name):
        if name == "ms_filename":
            return [obs.ms_filename for obs in self.observations]
        return [obs.parameters[name] for obs in self.observations]


class FieldStub:
    solution_cycle_number = RapthorField.solution_cycle_number
    fulljones_h5parm_is_supplied = RapthorField.fulljones_h5parm_is_supplied

    def __init__(self, tmp_path):
        self.parset = _operation_parset(tmp_path)
        self.observations = [
            ObservationStub("obs_0.ms", 59000.0, 10),
            ObservationStub("obs_1.ms", 59001.0, 12),
        ]
        self.full_observations = self.observations
        self.make_image_cube = False
        self.make_residual_visibilities = False
        self.full_field_sector = SectorStub(self.observations)
        self.imaging_sectors = [SectorStub(self.observations)]
        self.normalize_sector = SectorStub(self.observations)
        self.save_supplementary_images = False
        self.save_visibilities = False
        self.save_residual_visibilities = False
        self.observations_share_stations = True
        self.image_pol = "I"
        self.lofar_to_true_flux_ratio = None
        self.lofar_to_true_flux_std = None
        self.normalize_flux_scale = True
        self.apply_normalizations = False
        self.image_cube_stokes_list = ["I"]
        self.compress_images = False
        self.compress_selfcal_images = False
        self.apply_screens = False
        self.dde_method = "none"
        self.h5parm_filename = None
        self.dd_h5parm_filename = None
        self.di_h5parm_filename = None
        self.fulljones_h5parm_filename = None
        self.calibration_strategy = {}
        self.normalize_h5parm = None
        self.photometry_skymodel = None
        self.astrometry_skymodel = None
        self.use_mpi = False
        self.do_predict = False
        self.do_multiscale_clean = True
        self.pol_combine_method = "join"
        self.apply_amplitudes = False
        self.apply_fulljones = False
        self.apply_diagonal_solutions = False
        self.peel_bright_sources = False
        self.average_visibilities = True
        self.channel_step = 1
        self.image_bda_timebase = 10.0
        self.image_bda_frequencybase = 0.0
        self.slow_timestep_sec = 0.0
        self.data_colname = "DATA"
        self.skip_final_major_iteration = True
        self.correct_smearing_in_imaging = False
        self.disable_clean = False
        self.ra = 123.0
        self.dec = 45.0
        self.calibration_skymodel_file = "/data/calibration.skymodel"
        self.bright_source_skymodel_file = "/data/bright_sources_pb.txt"
        self.normalization_skymodels = None
        self.normalization_reference_frequencies = None

    def get_calibration_radius(self):
        return 1.0


def _operation_parset(tmp_path):
    return {
        "dir_working": str(tmp_path / "working"),
        "cluster_specific": {
            "debug_workflow": False,
            "keep_temporary_files": False,
            "max_nodes": 1,
            "batch_system": "single_machine",
            "cpus_per_task": 1,
            "mem_per_node_gb": 0,
            "local_scratch_dir": None,
            "global_scratch_dir": None,
            "use_container": False,
            "container_type": "docker",
            "max_cores": 1,
            "max_threads": 4,
            "deconvolution_threads": 2,
            "parallel_gridding_tasks": 3,
            "allow_internet_access": False,
            "prefect_task_runner": "sync",
        },
        "imaging_specific": {
            "use_clean_mask": False,
            "save_filtered_model_image": False,
            "filter_skymodel": False,
            "source_finder": "bdsf",
            "shared_facet_rw": False,
        },
    }


def _image_input_parms():
    return {
        "obs_filename": [
            [
                directory_record("/data/obs_0.ms"),
                directory_record("/data/obs_1.ms"),
            ]
        ],
        "obs_original_filename": [
            [
                directory_record("/data/obs_0.ms"),
                directory_record("/data/obs_1.ms"),
            ]
        ],
        "data_colname": "DATA",
        "prepare_filename": [["sector_1_obs_0_prep.ms", "sector_1_obs_1_prep.ms"]],
        "concat_filename": ["sector_1_concat.ms"],
        "previous_mask_filename": [None],
        "mask_filename": ["sector_1_mask.fits"],
        "starttime": [["50000.0", "50010.0"]],
        "ntimes": [[10, 12]],
        "image_freqstep": [[4, 4]],
        "image_timestep": [[2, 2]],
        "image_maxinterval": [[8, 8]],
        "image_timebase": [10.0],
        "image_minchannels": [[3, 3]],
        "image_frequencybase": [5.0],
        "phasecenter": ["'[123.0deg, 45.0deg]'"],
        "image_name": ["sector_1"],
        "pol": "I",
        "save_source_list": True,
        "link_polarizations": False,
        "join_polarizations": False,
        "prepare_data_steps": "[applybeam,shift,avg,bdaavg]",
        "prepare_data_applycal_steps": None,
        "prepare_data_h5parm": None,
        "h5parm": None,
        "fulljones_h5parm": None,
        "input_normalize_h5parm": None,
        "channels_out": [4],
        "deconvolution_channels": [2],
        "fit_spectral_pol": [2],
        "ra": [123.0],
        "dec": [45.0],
        "wsclean_imsize": [[1024, 1024]],
        "vertices_file": [file_record("/data/sector_1.vertices")],
        "region_file": [None],
        "wsclean_niter": [1000],
        "wsclean_nmiter": [5],
        "skip_final_iteration": True,
        "robust": [-0.5],
        "cellsize_deg": [0.001],
        "min_uv_lambda": [80.0],
        "max_uv_lambda": [1000000.0],
        "mgain": [0.85],
        "taper_arcsec": [0.0],
        "local_rms_strength": [0.0],
        "local_rms_window": [25.0],
        "local_rms_method": ["rms-with-min"],
        "auto_mask": [5.0],
        "auto_mask_nmiter": [1],
        "idg_mode": ["cpu"],
        "wsclean_mem": [8.0],
        "threshisl": [4.0],
        "threshpix": [5.0],
        "filter_by_mask": False,
        "source_finder": "bdsf",
        "do_multiscale": [True],
        "dd_psf_grid": [[1, 1]],
        "apply_time_frequency_smearing": False,
        "interval": [0, 10],
        "max_threads": 4,
        "filter_skymodel_ncores": 4,
        "deconvolution_threads": 2,
        "parallel_gridding_tasks": [3],
        "save_filtered_model_image": False,
        "filtered_model_image_name": ["sector_1-MFS-filtered-model.fits.fz"],
        "allow_internet_access": False,
        "photometry_skymodel": None,
        "astrometry_skymodel": None,
        "peel_bright_sources": False,
        "shared_facet_rw": [False],
    }


def _facet_image_input_parms():
    input_parms = _image_input_parms()
    input_parms.update(
        {
            "h5parm": file_record("/data/facet-solutions.h5"),
            "skymodel": file_record("/data/calibration.skymodel"),
            "ra_mid": [123.0],
            "dec_mid": [45.0],
            "width_ra": [2.0],
            "width_dec": [2.5],
            "facet_region_file": ["sector_1_facets_ds9.reg"],
            "soltabs": "phase000",
            "scalar_visibilities": True,
            "diagonal_visibilities": False,
            "shared_facet_rw": [True],
        }
    )
    return input_parms


def _screens_image_input_parms():
    input_parms = _image_input_parms()
    input_parms.update(
        {
            "h5parm": file_record("/data/screen-solutions.h5"),
            "prepare_data_steps": "[applybeam,shift,avg]",
            "image_maxinterval": [[None, None]],
            "interval": [0, 9],
        }
    )
    return input_parms


def _filtered_model_image_input_parms():
    input_parms = _image_input_parms()
    input_parms["save_filtered_model_image"] = True
    return input_parms


def _bright_peeling_image_input_parms():
    input_parms = _image_input_parms()
    input_parms["peel_bright_sources"] = True
    input_parms["bright_skymodel_pb"] = file_record("/data/bright_sources_pb.txt")
    return input_parms


def _image_cube_input_parms():
    input_parms = _image_input_parms()
    input_parms["image_I_cube_name"] = ["sector_1_I_freq_cube.fits"]
    return input_parms


def _full_stokes_image_input_parms():
    input_parms = _image_input_parms()
    input_parms["pol"] = "IQUV"
    input_parms["save_source_list"] = False
    input_parms["join_polarizations"] = True
    return input_parms


def _linked_full_stokes_image_input_parms():
    input_parms = _full_stokes_image_input_parms()
    input_parms["join_polarizations"] = False
    input_parms["link_polarizations"] = "I"
    return input_parms


def _full_stokes_image_cube_input_parms():
    input_parms = _full_stokes_image_input_parms()
    input_parms["image_I_cube_name"] = ["sector_1_I_freq_cube.fits"]
    input_parms["image_Q_cube_name"] = ["sector_1_Q_freq_cube.fits"]
    input_parms["image_U_cube_name"] = ["sector_1_U_freq_cube.fits"]
    input_parms["image_V_cube_name"] = ["sector_1_V_freq_cube.fits"]
    return input_parms


def _normalize_image_input_parms():
    input_parms = _image_cube_input_parms()
    input_parms["save_source_list"] = False
    input_parms["output_source_catalog"] = ["sector_1_source_catalog.fits"]
    input_parms["output_normalize_h5parm"] = ["sector_1_normalize.h5parm"]
    return input_parms


def _clean_disabled_image_input_parms():
    input_parms = _image_input_parms()
    input_parms["wsclean_niter"] = [0]
    return input_parms


def _mpi_image_input_parms():
    input_parms = _image_input_parms()
    input_parms["mpi_nnodes"] = [2]
    input_parms["mpi_cpus_per_task"] = [3]
    return input_parms


def _mpi_facet_image_input_parms():
    input_parms = _facet_image_input_parms()
    input_parms["mpi_nnodes"] = [2]
    input_parms["mpi_cpus_per_task"] = [3]
    return input_parms


def _mpi_screens_image_input_parms():
    input_parms = _screens_image_input_parms()
    input_parms["mpi_nnodes"] = [2]
    input_parms["mpi_cpus_per_task"] = [3]
    return input_parms


def _two_sector_image_input_parms():
    input_parms = deepcopy(_image_input_parms())
    per_sector_keys = [
        "obs_filename",
        "obs_original_filename",
        "prepare_filename",
        "concat_filename",
        "previous_mask_filename",
        "mask_filename",
        "starttime",
        "ntimes",
        "image_freqstep",
        "image_timestep",
        "image_maxinterval",
        "image_timebase",
        "image_minchannels",
        "image_frequencybase",
        "phasecenter",
        "image_name",
        "channels_out",
        "deconvolution_channels",
        "fit_spectral_pol",
        "ra",
        "dec",
        "wsclean_imsize",
        "vertices_file",
        "region_file",
        "wsclean_niter",
        "wsclean_nmiter",
        "robust",
        "cellsize_deg",
        "min_uv_lambda",
        "max_uv_lambda",
        "mgain",
        "taper_arcsec",
        "local_rms_strength",
        "local_rms_window",
        "local_rms_method",
        "auto_mask",
        "auto_mask_nmiter",
        "idg_mode",
        "wsclean_mem",
        "threshisl",
        "threshpix",
        "do_multiscale",
        "dd_psf_grid",
        "parallel_gridding_tasks",
        "filtered_model_image_name",
    ]
    for key in per_sector_keys:
        input_parms[key].append(deepcopy(input_parms[key][0]))
    input_parms["prepare_filename"][1] = ["sector_2_obs_0_prep.ms", "sector_2_obs_1_prep.ms"]
    input_parms["concat_filename"][1] = "sector_2_concat.ms"
    input_parms["mask_filename"][1] = "sector_2_mask.fits"
    input_parms["image_name"][1] = "sector_2"
    input_parms["vertices_file"][1] = file_record("/data/sector_2.vertices")
    input_parms["filtered_model_image_name"][1] = "sector_2-MFS-filtered-model.fits.fz"
    return input_parms


def _image_plots_dir(operation):
    # Image.finalize() moves the image diagnostics here
    return Path(operation.parset["dir_working"]) / "plots" / f"image_{operation.index}"


def _diagnostics_outputs(diagnostics_dir):
    return {
        "sector_diagnostics": [file_record(diagnostics_dir / "sector_1.image_diagnostics.json")],
        "sector_offsets": [file_record(diagnostics_dir / "sector_1.astrometry_offsets.json")],
        "sector_diagnostic_plots": [[file_record(diagnostics_dir / "sector_1.photometry.pdf")]],
    }


def _expected_image_operation_outputs(operation):
    pipeline_dir = Path(operation.pipeline_working_dir)
    return {
        "filtered_skymodel_true_sky": [file_record(pipeline_dir / "sector_1.true_sky.txt")],
        "filtered_skymodel_apparent_sky": [file_record(pipeline_dir / "sector_1.apparent_sky.txt")],
        "pybdsf_catalog": [file_record(pipeline_dir / "sector_1.source_catalog.fits")],
        **_diagnostics_outputs(_image_plots_dir(operation)),
        "visibilities": [
            [
                directory_record(pipeline_dir / "sector_1_obs_0_prep.ms"),
                directory_record(pipeline_dir / "sector_1_obs_1_prep.ms"),
            ]
        ],
        "sector_I_images": [_sector_i_image_records(pipeline_dir)],
        "sector_extra_images": [
            [
                file_record(pipeline_dir / "sector_1-MFS-I-residual.fits"),
                file_record(pipeline_dir / "sector_1-MFS-I-model-pb.fits"),
                file_record(pipeline_dir / "sector_1-MFS-I-dirty.fits"),
            ]
        ],
        "source_filtering_mask": [
            file_record(pipeline_dir / "sector_1-MFS-I-image-pb.fits.mask.fits")
        ],
        "sector_skymodels": [
            [
                file_record(pipeline_dir / "sector_1-sources.txt"),
                file_record(pipeline_dir / "sector_1-sources-pb.txt"),
            ]
        ],
    }


def _with_residual_visibility_output(outputs, operation):
    pipeline_dir = Path(operation.pipeline_working_dir)
    outputs = deepcopy(outputs)
    outputs["residual_visibilities"] = [directory_record(pipeline_dir / "sector_1_resid.ms")]
    return outputs


def _expected_full_stokes_image_operation_outputs(operation):
    pipeline_dir = Path(operation.pipeline_working_dir)
    extra_images = []
    for suffix in [
        "Q-image.fits",
        "U-image.fits",
        "V-image.fits",
        "Q-image-pb.fits",
        "U-image-pb.fits",
        "V-image-pb.fits",
        "I-residual.fits",
        "Q-residual.fits",
        "U-residual.fits",
        "V-residual.fits",
        "I-model-pb.fits",
        "Q-model-pb.fits",
        "U-model-pb.fits",
        "V-model-pb.fits",
        "I-dirty.fits",
        "Q-dirty.fits",
        "U-dirty.fits",
        "V-dirty.fits",
    ]:
        extra_images.append(file_record(pipeline_dir / f"sector_1-MFS-{suffix}"))

    return {
        "filtered_skymodel_true_sky": [file_record(pipeline_dir / "sector_1.true_sky.txt")],
        "filtered_skymodel_apparent_sky": [file_record(pipeline_dir / "sector_1.apparent_sky.txt")],
        "pybdsf_catalog": [file_record(pipeline_dir / "sector_1.source_catalog.fits")],
        **_diagnostics_outputs(_image_plots_dir(operation)),
        "visibilities": [
            [
                directory_record(pipeline_dir / "sector_1_obs_0_prep.ms"),
                directory_record(pipeline_dir / "sector_1_obs_1_prep.ms"),
            ]
        ],
        "sector_I_images": [_sector_i_image_records(pipeline_dir, stem="sector_1-MFS")],
        "sector_extra_images": [extra_images],
        "source_filtering_mask": [
            file_record(pipeline_dir / "sector_1-MFS-image-pb.fits.mask.fits")
        ],
    }


def _expected_compressed_image_operation_outputs(operation):
    pipeline_dir = Path(operation.pipeline_working_dir)
    return {
        "filtered_skymodel_true_sky": [file_record(pipeline_dir / "sector_1.true_sky.txt")],
        "filtered_skymodel_apparent_sky": [file_record(pipeline_dir / "sector_1.apparent_sky.txt")],
        "pybdsf_catalog": [file_record(pipeline_dir / "sector_1.source_catalog.fits")],
        **_diagnostics_outputs(_image_plots_dir(operation)),
        "visibilities": [
            [
                directory_record(pipeline_dir / "sector_1_obs_0_prep.ms"),
                directory_record(pipeline_dir / "sector_1_obs_1_prep.ms"),
            ]
        ],
        "sector_I_images": [_sector_i_image_records(pipeline_dir, compressed=True)],
        "sector_extra_images": [
            [
                file_record(pipeline_dir / "sector_1-MFS-I-residual.fits.fz"),
                file_record(pipeline_dir / "sector_1-MFS-I-model-pb.fits.fz"),
                file_record(pipeline_dir / "sector_1-MFS-I-dirty.fits.fz"),
            ]
        ],
        "source_filtering_mask": [
            file_record(pipeline_dir / "sector_1-MFS-I-image-pb.fits.mask.fits")
        ],
        "sector_skymodels": [
            [
                file_record(pipeline_dir / "sector_1-sources.txt"),
                file_record(pipeline_dir / "sector_1-sources-pb.txt"),
            ]
        ],
        "sector_skymodel_image_fits": [
            file_record(pipeline_dir / "sector_1-MFS-filtered-model.fits.fz")
        ],
    }


def _expected_facet_image_operation_outputs(operation):
    outputs = _expected_image_operation_outputs(operation)
    outputs["sector_region_file"] = [
        file_record(Path(operation.pipeline_working_dir) / "sector_1_facets_ds9.reg")
    ]
    return outputs


def _expected_image_cube_operation_outputs(operation):
    pipeline_dir = Path(operation.pipeline_working_dir)
    outputs = _expected_image_operation_outputs(operation)
    outputs["sector_image_cubes"] = [[file_record(pipeline_dir / "sector_1_I_freq_cube.fits")]]
    outputs["sector_image_cube_beams"] = [
        [file_record(pipeline_dir / "sector_1_I_freq_cube.fits_beams.txt")]
    ]
    outputs["sector_image_cube_frequencies"] = [
        [file_record(pipeline_dir / "sector_1_I_freq_cube.fits_frequencies.txt")]
    ]
    return outputs


def _expected_normalize_image_operation_outputs(operation):
    pipeline_dir = Path(operation.pipeline_working_dir)
    outputs = _expected_image_cube_operation_outputs(operation)
    outputs.pop("sector_skymodels")
    # ImageNormalize.finalize() moves the image diagnostics to plots/normalize_<index>
    plots_dir = Path(operation.parset["dir_working"]) / "plots" / operation.name
    outputs.update(_diagnostics_outputs(plots_dir))
    outputs["sector_source_catalog"] = [file_record(pipeline_dir / "sector_1_source_catalog.fits")]
    outputs["sector_normalize_h5parm"] = [file_record(pipeline_dir / "sector_1_normalize.h5parm")]
    return outputs


def _materialize_image_operation_outputs(value):
    if isinstance(value, dict) and "class" not in value:
        for item in value.values():
            _materialize_image_operation_outputs(item)
        return
    if isinstance(value, list):
        for item in value:
            _materialize_image_operation_outputs(item)
        return
    if value is None:
        return
    if value["class"] == "Directory":
        Path(value["path"]).mkdir(parents=True, exist_ok=True)
        return
    path = Path(value["path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}" if path.suffix == ".json" else "image")


def _wsclean_options(**overrides) -> WscleanOptions:
    values = {
        "msin": ["sector_1_concat.ms"],
        "name": "sector_1",
        "mask": "sector_1_mask.fits",
        "imsize": [1024, 1024],
        "niter": 1000,
        "nmiter": 5,
        "robust": -0.5,
        "min_uv_lambda": 80.0,
        "max_uv_lambda": 1000000.0,
        "mgain": 0.85,
        "multiscale": True,
        "save_source_list": True,
        "pol": "I",
        "link_polarizations": None,
        "join_polarizations": False,
        "skip_final_iteration": True,
        "cellsize_deg": 0.001,
        "channels_out": 4,
        "deconvolution_channels": 2,
        "fit_spectral_pol": 2,
        "taper_arcsec": 0.0,
        "local_rms_strength": 0.0,
        "local_rms_window": 25.0,
        "local_rms_method": "rms-with-min",
        "memory_gb": 8.0,
        "auto_mask": 5.0,
        "auto_mask_nmiter": 1,
        "idg_mode": "cpu",
        "num_threads": 4,
        "num_deconvolution_threads": 2,
        "num_gridding_tasks": 3,
        "dd_psf_grid": [1, 1],
        "apply_time_frequency_smearing": False,
        "temp_dir": "sector_1_wsclean_tmp",
    }
    values.update(overrides)
    return WscleanOptions(**values)


def _prepare_imaging_data_options(**overrides) -> PrepareImagingDataOptions:
    values = {
        "msin": "obs_0.ms",
        "data_colname": "DATA",
        "msout": "sector_1_obs_0_prep.ms",
        "starttime": "50000.0",
        "ntimes": 10,
        "phasecenter": "'[123.0deg, 45.0deg]'",
        "freqstep": 4,
        "timestep": 2,
        "beamdir": "'[123.0deg, 45.0deg]'",
        "num_threads": 4,
        "steps": "[applybeam,shift,avg,bdaavg]",
    }
    values.update(overrides)
    return PrepareImagingDataOptions(**values)


def test_image_command_builders_match_reference_fixtures():
    commands = json.loads((FIXTURE_DIR / "command_reference.json").read_text())

    assert (
        normalize_command(
            build_prepare_imaging_data_command(
                _prepare_imaging_data_options(maxinterval=8, timebase=10.0)
            )
        )
        == commands["image"]["prepare_imaging_data"]
    )
    assert "bdaavg.frequencybase=5.0" in build_prepare_imaging_data_command(
        _prepare_imaging_data_options(frequencybase=5.0)
    )
    assert "bdaavg.minchannels=3" in build_prepare_imaging_data_command(
        _prepare_imaging_data_options(minchannels=3)
    )
    assert (
        normalize_command(
            build_fpack_command(
                "sector_1-MFS-I-image.fits", ".sector_1-MFS-I-image.fits.fz.partial"
            )
        )
        == commands["image"]["compress_sector_image"]
    )
    assert (
        normalize_command(
            build_wsclean_restore_command(
                residual_image="sector_1-MFS-I-image-pb.fits",
                source_list="bright_sources_pb.txt",
                output_image="sector_1-MFS-I-image-pb.fits",
                numthreads=4,
            )
        )
        == commands["image"]["wsclean_restore"]
    )
    assert (
        normalize_command(build_wsclean_no_dde_command(_wsclean_options()))
        == commands["image"]["wsclean_no_dde"]
    )
    assert (
        normalize_command(
            build_make_residual_visibilities_command(
                msin="sector_1_concat.ms",
                msout="sector_1_resid.ms",
                numthreads=4,
            )
        )
        == commands["image"]["make_residual_visibilities"]
    )
    assert (
        normalize_command(
            build_wsclean_facets_command(
                WscleanFacetOptions(
                    common=_wsclean_options(),
                    scalar_visibilities=True,
                    diagonal_visibilities=False,
                    h5parm="facet-solutions.h5",
                    soltabs="phase000",
                    region_file="sector_1_facets_ds9.reg",
                    num_gridding_tasks=3,
                    shared_facet_reads=True,
                    shared_facet_writes=True,
                )
            )
        )
        == commands["image"]["wsclean_facets"]
    )
    assert (
        normalize_command(
            build_wsclean_screens_command(
                WscleanScreenOptions(
                    common=_wsclean_options(),
                    interval=[0, 9],
                )
            )
        )
        == commands["image"]["wsclean_screens"]
    )


@pytest.mark.parametrize(
    "steps, freqstep, expected_steps, expected_thinning",
    [
        pytest.param(
            "[applybeam,shift,bdaavg]",
            4,
            "[applybeam,shift,bdaavg]",
            ["msin.startchan=1", "msin.chanstep=4"],
            id="reader-without-averaging",
        ),
        pytest.param(
            "[applybeam,shift,avg,bdaavg]",
            1,
            "[applybeam,shift,avg,bdaavg]",
            ["msin.startchan=1", "msin.chanstep=4"],
            id="reader-with-time-averaging-only",
        ),
        pytest.param(
            "[applybeam,shift,avg,bdaavg]",
            4,
            "[applybeam,shift,avg,thin,bdaavg]",
            ["thin.type=filter", "thin.startchan=1", "thin.chanstep=4"],
            id="filter-after-frequency-averaging",
        ),
    ],
)
def test_prepare_imaging_data_command_thins_after_frequency_averaging(
    steps, freqstep, expected_steps, expected_thinning
):
    """Averaged thinned channels would smear, so the channels are thinned after averaging,
    and BDA averages them in time only."""
    command = build_prepare_imaging_data_command(
        _prepare_imaging_data_options(
            steps=steps, freqstep=freqstep, frequencybase=5.0, channel_step=4, first_channel=1
        )
    )

    assert f"steps={expected_steps}" in command
    assert [
        token for token in command if token.startswith(("msin.startchan", "msin.chanstep", "thin."))
    ] == expected_thinning
    assert "bdaavg.frequencybase=0.0" in command


def test_image_payload_from_inputs_carries_the_channel_steps_to_the_preparation(tmp_path):
    input_parms = _image_input_parms()
    input_parms["image_channel_step"] = [[2, 1]]
    input_parms["image_first_channel"] = [[0, 0]]

    payload = image_payload_from_inputs(input_parms, tmp_path)

    prepare_tasks = validate_image_payload(payload)["sectors"][0]["prepare_tasks"]
    assert [(task["channel_step"], task["first_channel"]) for task in prepare_tasks] == [
        (2, 0),
        (1, 0),
    ]


@pytest.mark.parametrize(
    "prepare_data_steps, expected_averaging_step",
    [("[applybeam,shift,avg,bdaavg]", 4), ("[applybeam,shift,bdaavg]", 1)],
)
def test_image_diagnostics_get_the_imaged_channels_of_each_observation(
    tmp_path, prepare_data_steps, expected_averaging_step
):
    input_parms = _image_input_parms()
    input_parms["prepare_data_steps"] = prepare_data_steps
    unthinned_sector = image_payload_from_inputs(input_parms, tmp_path)["sectors"][0]
    input_parms["image_channel_step"] = [[2, 1]]
    input_parms["image_first_channel"] = [[0, 0]]
    thinned_sector = image_payload_from_inputs(input_parms, tmp_path)["sectors"][0]

    assert _imaged_channel_steps(unthinned_sector) is None
    assert _imaged_channel_steps(thinned_sector) == [
        (expected_averaging_step, 2, 0),
        (expected_averaging_step, 1, 0),
    ]


def test_validate_image_payload_rejects_a_first_channel_beyond_the_channel_step(tmp_path):
    input_parms = _image_input_parms()
    input_parms["image_channel_step"] = [[2, 1]]
    input_parms["image_first_channel"] = [[2, 0]]
    payload = image_payload_from_inputs(input_parms, tmp_path)

    with pytest.raises(ValueError, match=r"prepare_tasks\[0\] needs a channel_step"):
        validate_image_payload(payload)


def test_prepare_imaging_data_command_strips_wrapping_shell_quotes_from_directions():
    command = normalize_command(
        build_prepare_imaging_data_command(
            _prepare_imaging_data_options(beamdir='"[123.0deg, 45.0deg]"')
        )
    )

    assert "shift.phasecenter=[123.0deg, 45.0deg]" in command
    assert "applybeam.direction=[123.0deg, 45.0deg]" in command


def test_wsclean_command_builders_preserve_full_stokes_options():
    command = normalize_command(
        build_wsclean_no_dde_command(
            _wsclean_options(save_source_list=False, pol="IQUV", join_polarizations=True)
        )
    )

    assert command[command.index("-pol") + 1] == "IQUV"
    assert "-join-polarizations" in command
    assert "-link-polarizations" not in command
    assert "-save-source-list" not in command

    linked_command = normalize_command(
        build_wsclean_no_dde_command(
            _wsclean_options(save_source_list=False, pol="IQUV", link_polarizations="I")
        )
    )

    assert linked_command[linked_command.index("-link-polarizations") + 1] == "I"
    assert "-join-polarizations" not in linked_command


def test_wsclean_command_builders_reorder_frequency_bda_input():
    common = _wsclean_options(reorder=True)
    commands = [
        build_wsclean_no_dde_command(common),
        build_wsclean_facets_command(
            WscleanFacetOptions(
                common=common,
                scalar_visibilities=True,
                diagonal_visibilities=False,
                h5parm="facet-solutions.h5",
                soltabs="phase000",
                region_file="sector_1_facets_ds9.reg",
                num_gridding_tasks=3,
                shared_facet_reads=False,
                shared_facet_writes=False,
            )
        ),
        build_wsclean_screens_command(WscleanScreenOptions(common=common, interval=[0, 9])),
    ]

    assert all("-reorder" in command for command in commands)


def test_wsclean_command_keeps_model_data_when_residual_visibilities_are_requested():
    command = normalize_command(
        build_wsclean_no_dde_command(_wsclean_options(update_model_required=True))
    )

    assert "-no-update-model-required" not in command


@pytest.mark.parametrize("shared", [False, True])
def test_wsclean_mpi_facets_command_keeps_the_facets_of_a_channel_together(shared):
    options = WscleanFacetOptions(
        common=_wsclean_options(),
        scalar_visibilities=True,
        diagonal_visibilities=False,
        h5parm="facet-solutions.h5",
        soltabs="phase000",
        region_file="sector_1_facets_ds9.reg",
        num_gridding_tasks=3,
        shared_facet_reads=shared,
        shared_facet_writes=shared,
    )
    serial_command = normalize_command(build_wsclean_facets_command(options))
    mpi_command = normalize_command(build_wsclean_mpi_facets_command(mpi_nnodes=2, options=options))

    # Without compound tasks WSClean sends single facets to the nodes, and
    # nodes wait for work. Shared reads and writes already imply compound tasks.
    assert ("-compound-tasks" in mpi_command) is not shared
    assert "-compound-tasks" not in serial_command
    assert mpi_command[-1] == serial_command[-1]


def test_wsclean_mpi_command_builders_use_mpirun_launcher():
    common_options = _wsclean_options(num_threads=3)

    command = normalize_command(
        build_wsclean_mpi_no_dde_command(mpi_nnodes=2, options=common_options)
    )
    assert command[:10] == [
        "mpirun",
        "--bind-to",
        "none",
        "-x",
        "OPENBLAS_NUM_THREADS",
        "-npernode",
        "1",
        "-np",
        "2",
        "wsclean-mp",
    ]
    assert command[command.index("-j") + 1] == "3"
    assert "-apply-primary-beam" in command

    facet_command = normalize_command(
        build_wsclean_mpi_facets_command(
            mpi_nnodes=2,
            options=WscleanFacetOptions(
                common=common_options,
                scalar_visibilities=True,
                diagonal_visibilities=False,
                h5parm="facet-solutions.h5",
                soltabs="phase000",
                region_file="sector_1_facets_ds9.reg",
                num_gridding_tasks=7,
                shared_facet_reads=True,
                shared_facet_writes=True,
            ),
        )
    )
    assert facet_command[:10] == command[:10]
    assert "-apply-facet-solutions" in facet_command
    assert "-facet-regions" in facet_command
    assert facet_command[facet_command.index("-parallel-gridding") + 1] == "7"
    assert "-shared-facet-reads" in facet_command
    assert "-shared-facet-writes" in facet_command

    screen_command = normalize_command(
        build_wsclean_mpi_screens_command(
            mpi_nnodes=2,
            options=WscleanScreenOptions(common=common_options, interval=[0, 9]),
        )
    )
    assert screen_command[:10] == command[:10]
    assert screen_command[screen_command.index("-gridder") + 1] == "idg"
    assert screen_command[screen_command.index("-aterm-config") + 1] == ATERM_CONFIG_FILENAME
    assert "-apply-primary-beam" not in screen_command
    assert "-apply-facet-beam" not in screen_command


def test_image_support_command_builders_create_expected_tokens():
    assert build_aterm_config_content("/data/screen-solutions.h5") == (
        "aterms = [idgcalsolutions, beam]\n"
        "idgcalsolutions.type = h5parm\n"
        "idgcalsolutions.files = [/data/screen-solutions.h5]\n"
        "idgcalsolutions.update_interval = 8\n"
        "beam.differential = true\n"
        "beam.update_interval = 120\n"
        "beam.usechannelfreq = true\n"
    )
    assert build_wsclean_restore_command(
        "sector_1-MFS-I-image-pb.fits",
        "bright_sources_pb.txt",
        "sector_1-MFS-I-image-pb.fits",
        4,
    ) == [
        "wsclean",
        "-j",
        "4",
        "-restore-list",
        "sector_1-MFS-I-image-pb.fits",
        "bright_sources_pb.txt",
        "sector_1-MFS-I-image-pb.fits",
    ]
    assert build_filter_skymodel_command(
        "sector_1-MFS-I-image.fits",
        "sector_1-MFS-I-image-pb.fits",
        "sector_1-sources-pb.txt",
        "sector_1-sources.txt",
        "sector_1",
        "sector_1.vertices",
        ["obs_0.ms", "obs_1.ms"],
        4.0,
        5.0,
        False,
        "bdsf",
        4,
    ) == [
        *FILTER_SKYMODEL_COMMAND_PREFIX,
        "sector_1-MFS-I-image.fits",
        "sector_1-MFS-I-image-pb.fits",
        "sector_1-sources-pb.txt",
        "sector_1-sources.txt",
        "sector_1",
        "sector_1.vertices",
        "obs_0.ms,obs_1.ms",
        "--threshisl=4.0",
        "--threshpix=5.0",
        "--filter_by_mask=False",
        "--source_finder=bdsf",
        "--ncores=4",
    ]
    assert "--bright_true_sky_skymodel=bright_sources_pb.txt" in build_filter_skymodel_command(
        "sector_1-MFS-I-image.fits",
        "sector_1-MFS-I-image-pb.fits",
        "sector_1-sources-pb.txt",
        "sector_1-sources.txt",
        "sector_1",
        "sector_1.vertices",
        ["obs_0.ms", "obs_1.ms"],
        4.0,
        5.0,
        False,
        "bdsf",
        4,
        bright_true_sky_skymodel="bright_sources_pb.txt",
    )
    assert build_make_catalog_from_image_cube_command(
        "sector_1_I_freq_cube.fits",
        "sector_1_I_freq_cube.fits_beams.txt",
        "sector_1_I_freq_cube.fits_frequencies.txt",
        "sector_1_source_catalog.fits",
        4.0,
        5.0,
        4,
    ) == [
        *CUBE_CATALOG_COMMAND_PREFIX,
        "sector_1_I_freq_cube.fits",
        "sector_1_I_freq_cube.fits_beams.txt",
        "sector_1_I_freq_cube.fits_frequencies.txt",
        "sector_1_source_catalog.fits",
        "--threshisl=4.0",
        "--threshpix=5.0",
        "--ncores=4",
    ]


def test_image_payload_from_inputs_builds_serializable_no_dde_payload(tmp_path):
    payload = image_payload_from_inputs(_image_input_parms(), tmp_path)

    assert payload["mode"] == "no_dde_stokes_i"
    assert payload["pipeline_working_dir"] == str(tmp_path)
    assert len(payload["sectors"]) == 1
    sector = payload["sectors"][0]
    assert sector["image_name"] == "sector_1"
    assert sector["concat_path"] == str(tmp_path / "sector_1_concat.ms")
    assert sector["make_residual_visibilities"] is False
    assert sector["residual_filename"] is None
    assert sector["residual_path"] is None
    assert sector["mask_path"] == str(tmp_path / "sector_1_mask.fits")
    assert sector["frequencybase"] == 5.0
    assert sector["max_threads"] == 4
    assert sector["filter_skymodel_ncores"] == 4
    assert sector["deconvolution_threads"] == 2
    assert sector["prepare_tasks"][0] == {
        "msin": "/data/obs_0.ms",
        "msout": "sector_1_obs_0_prep.ms",
        "msout_path": str(tmp_path / "sector_1_obs_0_prep.ms"),
        "starttime": "50000.0",
        "ntimes": 10,
        "freqstep": 4,
        "timestep": 2,
        "maxinterval": 8,
        "minchannels": 3,
        "channel_step": 1,
        "first_channel": 0,
    }
    assert sector["obs_original_paths"] == ["/data/obs_0.ms", "/data/obs_1.ms"]


def test_image_payload_from_inputs_keeps_the_bda_interval_in_seconds(tmp_path):
    input_parms = _image_input_parms()
    input_parms["image_maxinterval"] = [[60.58, 60.58]]

    payload = image_payload_from_inputs(input_parms, tmp_path)

    # DP3 rounds the interval in seconds down to whole time slots, so it must not
    # be truncated to whole seconds before
    assert payload["sectors"][0]["prepare_tasks"][0]["maxinterval"] == 60.58
    validated = validate_image_payload(payload)
    assert validated["sectors"][0]["prepare_tasks"][0]["maxinterval"] == 60.58


def test_image_payload_from_inputs_adds_residual_visibility_output(tmp_path):
    input_parms = _image_input_parms()
    input_parms["residual_filename"] = ["sector_1_resid.ms"]

    payload = image_payload_from_inputs(
        input_parms,
        tmp_path,
        make_residual_visibilities=True,
    )

    sector = payload["sectors"][0]
    assert sector["make_residual_visibilities"] is True
    assert sector["residual_filename"] == "sector_1_resid.ms"
    assert sector["residual_path"] == str(tmp_path / "sector_1_resid.ms")


def test_image_payload_from_inputs_keeps_original_observations_for_diagnostics(tmp_path):
    input_parms = _image_input_parms()
    input_parms["obs_filename"] = [
        [
            directory_record("/data/predict_1/obs_0.sector_1.ms"),
            directory_record("/data/predict_1/obs_1.sector_1.ms"),
        ]
    ]
    input_parms["obs_original_filename"] = [
        [
            directory_record("/data/obs_0.ms"),
            directory_record("/data/obs_1.ms"),
        ]
    ]

    payload = image_payload_from_inputs(input_parms, tmp_path)

    sector = payload["sectors"][0]
    assert [task["msin"] for task in sector["prepare_tasks"]] == [
        "/data/predict_1/obs_0.sector_1.ms",
        "/data/predict_1/obs_1.sector_1.ms",
    ]
    assert sector["obs_original_paths"] == ["/data/obs_0.ms", "/data/obs_1.ms"]


def test_image_payload_from_inputs_builds_serializable_facet_payload(tmp_path):
    payload = image_payload_from_inputs(_facet_image_input_parms(), tmp_path, use_facets=True)

    assert payload["mode"] == "facet_stokes_i"
    sector = payload["sectors"][0]
    assert sector["use_facets"] is True
    assert sector["h5parm"] == "/data/facet-solutions.h5"
    assert sector["prepare_data_h5parm"] is None
    assert sector["facet_skymodel"] == "/data/calibration.skymodel"
    assert sector["facet_region_filename"] == "sector_1_facets_ds9.reg"
    assert sector["facet_region_path"] == str(tmp_path / "sector_1_facets_ds9.reg")
    assert sector["ra_mid"] == 123.0
    assert sector["dec_mid"] == 45.0
    assert sector["width_ra"] == 2.0
    assert sector["width_dec"] == 2.5
    assert sector["soltabs"] == "phase000"
    assert sector["parallel_gridding_tasks"] == 3
    assert sector["scalar_visibilities"] is True
    assert sector["diagonal_visibilities"] is False
    assert sector["shared_facet_reads"] is True
    assert sector["shared_facet_writes"] is True


def test_image_payload_from_inputs_keeps_prepare_and_facet_h5parms_separate(tmp_path):
    input_parms = _facet_image_input_parms()
    input_parms["prepare_data_steps"] = "[applybeam,shift,applycal]"
    input_parms["prepare_data_applycal_steps"] = "[slowgain]"
    input_parms["prepare_data_h5parm"] = file_record("/data/di-solutions.h5")

    payload = image_payload_from_inputs(input_parms, tmp_path, use_facets=True)

    sector = payload["sectors"][0]
    assert sector["prepare_data_h5parm"] == "/data/di-solutions.h5"
    assert sector["h5parm"] == "/data/facet-solutions.h5"


@pytest.mark.parametrize("shared_facet_rw", [True, [], [True, False], [None], ["False"]])
def test_image_payload_from_inputs_rejects_invalid_sector_sharing(tmp_path, shared_facet_rw):
    input_parms = _facet_image_input_parms()
    input_parms["shared_facet_rw"] = shared_facet_rw

    with pytest.raises(ValueError, match="shared_facet_rw"):
        image_payload_from_inputs(input_parms, tmp_path, use_facets=True)


def test_facet_image_operation_plans_sharing_per_sector(tmp_path, monkeypatch):
    facets_in_image = {123.0: 3, 124.0: 2}
    read = []
    counted = []

    def fake_read_facets(*skymodel_and_box):
        read.append(skymodel_and_box)
        return "facets"

    def fake_count_facets_in_image(facets, **image):
        counted.append((facets, image))
        return facets_in_image[image["image_ra"]]

    monkeypatch.setattr(image_operation_module, "read_facets", fake_read_facets)
    monkeypatch.setattr(image_operation_module, "count_facets_in_image", fake_count_facets_in_image)
    field = FieldStub(tmp_path)
    field.dde_method = "full"
    field.dd_h5parm_filename = "/data/facet-solutions.h5"
    field.calibration_strategy = {"dd": ["fast_phase"]}
    field.parset["imaging_specific"]["shared_facet_rw"] = True
    field.use_mpi = True
    field.parset["cluster_specific"].update(
        batch_system="slurm_static",
        max_nodes=6,
        cpus_per_task=192,
        max_cores=192,
        # Planning for max_threads instead of cpus_per_task would give 18 tasks
        max_threads=40,
        parallel_gridding_tasks=24,
    )
    second_sector = deepcopy(field.imaging_sectors[0])
    second_sector.name = "sector_2"
    second_sector.ra = 124.0
    field.imaging_sectors.append(second_sector)
    field.imaging_sectors[0].wsclean_nchannels = 20
    second_sector.wsclean_nchannels = 3
    operation = Image(field, index=1)
    operation.set_parset_parameters()
    operation.set_input_parameters()

    # The facets are read once, for the sky model and the bounding box that
    # the facet region files of both sectors are made from
    assert read == [
        (
            "/data/calibration.skymodel",
            operation.input_parms["ra_mid"][0],
            operation.input_parms["dec_mid"][0],
            operation.input_parms["width_ra"][0],
            operation.input_parms["width_dec"][0],
        )
    ]
    # They are counted inside the image that WSClean makes for each sector
    assert counted[1] == (
        "facets",
        {
            "image_ra": 124.0,
            "image_dec": second_sector.dec,
            "image_width_ra": 1024 * second_sector.cellsize_deg,
            "image_width_dec": 1024 * second_sector.cellsize_deg,
            "cellsize_deg": second_sector.cellsize_deg,
        },
    )
    assert operation.input_parms["mpi_nnodes"] == [3, 3]
    assert operation.input_parms["shared_facet_rw"] == [False, True]
    assert operation.input_parms["parallel_gridding_tasks"] == [16, 2]
    payload = image_payload_from_inputs(
        operation.input_parms, operation.pipeline_working_dir, use_facets=True, use_mpi=True
    )
    assert json.loads(json.dumps(payload)) == payload
    for index, (sector, expected_shared, expected_tasks) in enumerate(
        zip(payload["sectors"], [False, True], [16, 2])
    ):
        assert sector["shared_facet_reads"] is expected_shared
        assert sector["shared_facet_writes"] is expected_shared
        command = image_wsclean_module._select_wsclean_command_for_sector(
            sector,
            directory_record(sector["concat_path"]),
            file_record(sector["mask_path"]),
            file_record(sector["facet_region_path"]),
            str(tmp_path / "wsclean_tmp"),
        )
        assert ("-shared-facet-reads" in command) is expected_shared
        assert ("-shared-facet-writes" in command) is expected_shared
        assert ("-compound-tasks" in command) is not expected_shared
        assert command[command.index("-parallel-gridding") + 1] == str(expected_tasks)
        # The tasks are planned for the number of threads that WSClean gets
        assert command[command.index("-j") + 1] == "192"
        assert operation._wsclean_threads_for_sector(index) == 192


def test_image_payload_from_inputs_builds_serializable_screen_payload(tmp_path):
    payload = image_payload_from_inputs(_screens_image_input_parms(), tmp_path, apply_screens=True)

    assert payload["mode"] == "screens_stokes_i"
    sector = payload["sectors"][0]
    assert sector["apply_screens"] is True
    assert sector["use_facets"] is False
    assert sector["h5parm"] == "/data/screen-solutions.h5"
    assert sector["interval"] == [0, 9]
    assert sector["prepare_tasks"][0]["maxinterval"] is None


def test_image_payload_from_inputs_builds_full_stokes_payload(tmp_path):
    payload = image_payload_from_inputs(_full_stokes_image_input_parms(), tmp_path)

    assert payload["mode"] == "no_dde_full_stokes"
    sector = payload["sectors"][0]
    assert sector["pol"] == "IQUV"
    assert sector["save_source_list"] is False
    assert sector["join_polarizations"] is True
    assert sector["link_polarizations"] is False


def test_image_payload_from_inputs_builds_mpi_payload(tmp_path):
    payload = image_payload_from_inputs(_mpi_image_input_parms(), tmp_path, use_mpi=True)

    assert payload["mode"] == "no_dde_stokes_i"
    assert payload["use_mpi"] is True
    sector = payload["sectors"][0]
    assert sector["use_mpi"] is True
    assert sector["mpi_nnodes"] == 2
    assert sector["mpi_cpus_per_task"] == 3


def test_image_payload_from_inputs_builds_compressed_payload(tmp_path):
    payload = image_payload_from_inputs(_image_input_parms(), tmp_path, compress_images=True)

    sector = payload["sectors"][0]
    assert payload["mode"] == "no_dde_stokes_i"
    assert sector["compress_images"] is True
    assert sector["save_filtered_model_image"] is False


def test_image_payload_from_inputs_builds_filtered_model_payload(tmp_path):
    payload = image_payload_from_inputs(_filtered_model_image_input_parms(), tmp_path)

    sector = payload["sectors"][0]
    assert sector["save_filtered_model_image"] is True
    assert sector["filtered_model_image_filename"] == "sector_1-MFS-filtered-model.fits.fz"
    assert sector["filtered_model_image_path"] == str(
        tmp_path / "sector_1-MFS-filtered-model.fits.fz"
    )


def test_image_payload_from_inputs_builds_bright_peeling_payload(tmp_path):
    payload = image_payload_from_inputs(_bright_peeling_image_input_parms(), tmp_path)

    sector = payload["sectors"][0]
    assert sector["peel_bright_sources"] is True
    assert sector["bright_skymodel_pb"] == "/data/bright_sources_pb.txt"


def test_image_payload_from_inputs_builds_image_cube_payload(tmp_path):
    payload = image_payload_from_inputs(_image_cube_input_parms(), tmp_path, make_image_cube=True)

    sector = payload["sectors"][0]
    assert sector["make_image_cube"] is True
    assert sector["normalize_flux_scale"] is False
    assert sector["image_I_cube_filename"] == "sector_1_I_freq_cube.fits"
    assert sector["image_I_cube_path"] == str(tmp_path / "sector_1_I_freq_cube.fits")
    assert sector["image_cube_specs"] == [
        {
            "pol": "I",
            "filename": "sector_1_I_freq_cube.fits",
            "path": str(tmp_path / "sector_1_I_freq_cube.fits"),
        }
    ]


def test_image_payload_from_inputs_builds_full_stokes_image_cube_payload(tmp_path):
    payload = image_payload_from_inputs(
        _full_stokes_image_cube_input_parms(), tmp_path, make_image_cube=True
    )

    assert payload["mode"] == "no_dde_full_stokes"
    assert payload["sectors"][0]["image_cube_specs"] == [
        {
            "pol": "I",
            "filename": "sector_1_I_freq_cube.fits",
            "path": str(tmp_path / "sector_1_I_freq_cube.fits"),
        },
        {
            "pol": "Q",
            "filename": "sector_1_Q_freq_cube.fits",
            "path": str(tmp_path / "sector_1_Q_freq_cube.fits"),
        },
        {
            "pol": "U",
            "filename": "sector_1_U_freq_cube.fits",
            "path": str(tmp_path / "sector_1_U_freq_cube.fits"),
        },
        {
            "pol": "V",
            "filename": "sector_1_V_freq_cube.fits",
            "path": str(tmp_path / "sector_1_V_freq_cube.fits"),
        },
    ]


def test_image_payload_from_inputs_builds_normalization_payload(tmp_path):
    input_parms = _normalize_image_input_parms()
    input_parms["normalization_skymodels"] = [
        file_record(tmp_path / "reference_true_sky.txt"),
        file_record(tmp_path / "reference_apparent_sky.txt"),
    ]
    input_parms["normalization_reference_frequencies"] = [134375000.0, 150000000.0]

    payload = image_payload_from_inputs(
        input_parms,
        tmp_path,
        make_image_cube=True,
        normalize_flux_scale=True,
    )

    sector = payload["sectors"][0]
    assert sector["make_image_cube"] is True
    assert sector["normalize_flux_scale"] is True
    assert sector["save_source_list"] is False
    assert sector["output_source_catalog_filename"] == "sector_1_source_catalog.fits"
    assert sector["output_source_catalog_path"] == str(tmp_path / "sector_1_source_catalog.fits")
    assert sector["output_normalize_h5parm_filename"] == "sector_1_normalize.h5parm"
    assert sector["output_normalize_h5parm_path"] == str(tmp_path / "sector_1_normalize.h5parm")
    assert sector["normalization_skymodels"] == [
        str(tmp_path / "reference_true_sky.txt"),
        str(tmp_path / "reference_apparent_sky.txt"),
    ]
    assert sector["normalization_reference_frequencies"] == [134375000.0, 150000000.0]


def test_image_payload_from_inputs_rejects_unsupported_modes(tmp_path):
    with pytest.raises(ValueError, match="cannot both"):
        image_payload_from_inputs(
            _facet_image_input_parms(), tmp_path, apply_screens=True, use_facets=True
        )

    input_parms = _image_input_parms()
    input_parms["pol"] = {"invalid": "pol"}
    with pytest.raises(ValueError, match="pol must be"):
        image_payload_from_inputs(input_parms, tmp_path)

    with pytest.raises(ValueError, match="mpi_nnodes"):
        image_payload_from_inputs(_image_input_parms(), tmp_path, use_mpi=True)

    with pytest.raises(ValueError, match="requires make_image_cube"):
        image_payload_from_inputs(
            _normalize_image_input_parms(), tmp_path, normalize_flux_scale=True
        )

    input_parms = _image_input_parms()
    input_parms["peel_bright_sources"] = True
    with pytest.raises(ValueError, match="bright_skymodel_pb"):
        image_payload_from_inputs(input_parms, tmp_path)


def test_image_payload_from_inputs_requires_facet_inputs(tmp_path):
    input_parms = _facet_image_input_parms()
    input_parms["h5parm"] = None
    with pytest.raises(ValueError, match="h5parm"):
        image_payload_from_inputs(input_parms, tmp_path, use_facets=True)

    input_parms = _facet_image_input_parms()
    del input_parms["soltabs"]
    with pytest.raises(ValueError, match="soltabs"):
        image_payload_from_inputs(input_parms, tmp_path, use_facets=True)


def test_image_payload_from_inputs_requires_screen_inputs(tmp_path):
    input_parms = _screens_image_input_parms()
    input_parms["h5parm"] = None
    with pytest.raises(ValueError, match="h5parm"):
        image_payload_from_inputs(input_parms, tmp_path, apply_screens=True)

    input_parms = _screens_image_input_parms()
    input_parms["interval"] = [0]
    with pytest.raises(ValueError, match="interval"):
        image_payload_from_inputs(input_parms, tmp_path, apply_screens=True)


def test_image_payload_from_inputs_requires_filtered_model_filename(tmp_path):
    input_parms = _filtered_model_image_input_parms()
    input_parms["filtered_model_image_name"] = ["nested/sector_1-filtered.fits.fz"]
    with pytest.raises(ValueError, match="filtered_model_image_name"):
        image_payload_from_inputs(input_parms, tmp_path)


def test_run_image_flow_executes_no_dde_commands_and_returns_records(
    prefect_server,
    tmp_path,
    monkeypatch,
    fake_image_shell_operation_cls,
    fake_direct_image_helpers,
):
    fits_published = []
    postage_published = []
    for name in ("sector_1-MFS-I-psf.fits", "sector_1-sources-fpb.txt"):
        (tmp_path / name).write_text("intermediate")
    protected_paths = [
        tmp_path / "output.json",
        tmp_path / "logs" / "wsclean.log",
        tmp_path / ".rapthor-artifacts" / "preview.png",
        tmp_path / "other_sector-0000-image.fits",
    ]
    for path in protected_paths:
        path.parent.mkdir(exist_ok=True)
        path.write_text("retain")

    def fake_publish_fits_image_artifacts(records, root_dir, *, clip_percentile):
        fits_published.append(
            ([Path(record["path"]).name for record in records], root_dir, clip_percentile)
        )
        return []

    def fake_publish_fits_postage_stamp_artifacts(
        image_record,
        source_catalog_record,
        root_dir,
        *,
        max_sources,
        stamp_size_px,
        clip_percentile,
    ):
        postage_published.append(
            (
                Path(image_record["path"]).name,
                Path(source_catalog_record["path"]).name,
                root_dir,
                max_sources,
                stamp_size_px,
                clip_percentile,
            )
        )
        return []

    monkeypatch.setattr(
        image_sector_module,
        "publish_fits_image_artifacts",
        fake_publish_fits_image_artifacts,
    )
    monkeypatch.setattr(
        image_sector_module,
        "publish_fits_postage_stamp_artifacts",
        fake_publish_fits_postage_stamp_artifacts,
    )

    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(
            task_runner="sync",
            publish_fits_previews=True,
            publish_postage_stamp_previews=True,
            postage_stamp_preview_count=2,
            postage_stamp_preview_size_px=64,
            fits_preview_clip_percentile=99.8,
        ),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    intermediates = [
        "sector_1_concat.ms",
        "sector_1_mask.fits",
        "sector_1-0000-I-image-pb.fits",
        "sector_1-MFS-I-psf.fits",
        "sector_1-sources-fpb.txt",
        "sector_1.flat_noise_rms.fits",
        "sector_1.true_sky_rms.fits",
    ]
    assert all(not (tmp_path / name).exists() for name in intermediates)
    assert all(path.read_text() == "retain" for path in protected_paths)
    for record in outputs["sector_I_images"][0] + outputs["sector_extra_images"][0]:
        assert Path(record["path"]).is_file()
    for record in outputs["visibilities"][0]:
        assert Path(record["path"]).is_dir()
    assert outputs["visibilities"] == [
        [
            directory_record(tmp_path / "sector_1_obs_0_prep.ms"),
            directory_record(tmp_path / "sector_1_obs_1_prep.ms"),
        ]
    ]
    assert outputs["filtered_skymodel_true_sky"] == [
        file_record(tmp_path / "sector_1.true_sky.txt")
    ]
    assert outputs["filtered_skymodel_apparent_sky"] == [
        file_record(tmp_path / "sector_1.apparent_sky.txt")
    ]
    assert outputs["pybdsf_catalog"] == [file_record(tmp_path / "sector_1.source_catalog.fits")]
    assert outputs["sector_diagnostics"] == [
        file_record(tmp_path / "sector_1.image_diagnostics.json")
    ]
    assert len(fits_published) == 1
    assert fits_published[0][1] == str(tmp_path)
    assert fits_published[0][2] == 99.8
    assert "sector_1-MFS-I-image.fits" in fits_published[0][0]
    assert "sector_1-MFS-I-image-pb.fits" in fits_published[0][0]
    assert "sector_1-MFS-I-image-pb-ast.fits" in fits_published[0][0]
    assert "sector_1.flat_noise_rms.fits" in fits_published[0][0]
    assert "sector_1.true_sky_rms.fits" in fits_published[0][0]
    assert postage_published == [
        (
            "sector_1-MFS-I-image-pb.fits",
            "sector_1.source_catalog.fits",
            str(tmp_path),
            2,
            64,
            99.8,
        )
    ]
    validate_output_record(outputs["sector_I_images"])
    commands = [
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
    ]
    command_names = [_command_name(command) for command in commands]
    assert command_names == [
        "DP3",
        "DP3",
        "taql",
        "wsclean",
        FILTER_SKYMODEL_COMMAND_NAME,
    ]
    assert fake_direct_image_helpers["select_concatenation_command"] == [
        {
            "msfiles": [
                str(tmp_path / "sector_1_obs_0_prep.ms"),
                str(tmp_path / "sector_1_obs_1_prep.ms"),
            ],
            "output_file": str(tmp_path / ".sector_1_concat.ms.partial"),
            "data_colname": "DATA",
            "concat_property": "time",
            "overwrite": True,
        }
    ]
    assert not (tmp_path / ".sector_1_concat.ms.partial").exists()
    assert fake_direct_image_helpers["blank_image"] == [
        {
            "output_image": str(tmp_path / "sector_1_mask.fits"),
            "input_image": None,
            "vertices_file": "/data/sector_1.vertices",
            "reference_ra_deg": 123.0,
            "reference_dec_deg": 45.0,
            "cellsize_deg": 0.001,
            "imsize": [1024, 1024],
        }
    ]
    assert {
        (call["fits_image_filename"], call["beam_size_arcsec"])
        for call in fake_direct_image_helpers["ensure_image_beam"]
    } == {
        (str(tmp_path / "sector_1-MFS-I-image.fits"), 0.0),
        (str(tmp_path / "sector_1-MFS-I-image-pb.fits"), 0.0),
    }
    filter_command = commands[-1]
    filter_args = _filter_skymodel_args(filter_command)
    assert filter_args[4] == str(tmp_path / "sector_1")
    assert "--ncores=4" in filter_command
    assert fake_direct_image_helpers["calculate_image_diagnostics"][0]["output_root"] == str(
        tmp_path / "sector_1"
    )


def test_run_image_flow_can_skip_fits_preview_artifacts(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    fits_published = []
    postage_published = []

    def fake_publish_fits_image_artifacts(records, root_dir, *, clip_percentile):
        fits_published.append((records, root_dir, clip_percentile))
        return []

    def fake_publish_fits_postage_stamp_artifacts(
        image_record,
        source_catalog_record,
        root_dir,
        *,
        max_sources,
        stamp_size_px,
        clip_percentile,
    ):
        postage_published.append(
            (
                Path(image_record["path"]).name,
                Path(source_catalog_record["path"]).name,
                root_dir,
                max_sources,
                stamp_size_px,
                clip_percentile,
            )
        )
        return []

    monkeypatch.setattr(
        image_sector_module,
        "publish_fits_image_artifacts",
        fake_publish_fits_image_artifacts,
    )
    monkeypatch.setattr(
        image_sector_module,
        "publish_fits_postage_stamp_artifacts",
        fake_publish_fits_postage_stamp_artifacts,
    )

    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(
            task_runner="sync",
            publish_fits_previews=False,
            publish_postage_stamp_previews=True,
            postage_stamp_preview_count=1,
            postage_stamp_preview_size_px=32,
        ),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    assert fits_published == []
    assert postage_published == [
        (
            "sector_1-MFS-I-image-pb.fits",
            "sector_1.source_catalog.fits",
            str(tmp_path),
            1,
            32,
            99.9,
        )
    ]


@pytest.mark.parametrize("ncores", [1, 4])
def test_filter_skymodel_products_isolates_allocator_and_native_threads(
    tmp_path, monkeypatch, fake_image_shell_operation_cls, ncores
):
    monkeypatch.setenv("MALLOC_TRIM_THRESHOLD_", "65536")
    thread_variables = (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    )
    for variable in thread_variables:
        monkeypatch.setenv(variable, "192")
    original_environment = dict(os.environ)
    sector = image_payload_from_inputs(_image_input_parms(), tmp_path)["sectors"][0]
    sector["filter_skymodel_ncores"] = ncores

    outputs = image_outputs_module.filter_skymodel_products(
        sector,
        "sector_1",
        file_record(tmp_path / "sector_1-MFS-I-image.fits"),
        file_record(tmp_path / "sector_1-MFS-I-image-pb.fits"),
        file_record(tmp_path / "sector_1-sources.txt"),
        file_record(tmp_path / "sector_1-sources-pb.txt"),
        str(tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert len(fake_image_shell_operation_cls.instances) == 1
    launch = fake_image_shell_operation_cls.instances[0].kwargs
    assert launch["commands"][0] == "unset -- MALLOC_TRIM_THRESHOLD_"
    command = shlex.split(launch["commands"][-1])
    assert _is_filter_skymodel_command(command)
    assert f"--ncores={ncores}" in command
    assert launch["env"] == {
        **{variable: "1" for variable in thread_variables},
        **dict.fromkeys(("TMPDIR", "TMP", "TEMP"), "/tmp"),
    }
    assert outputs[0] == file_record(tmp_path / "sector_1.true_sky.txt")
    assert dict(os.environ) == original_environment


def test_run_image_flow_uses_filter_skymodel_subprocess(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    input_parms = _image_input_parms()
    input_parms["filter_skymodel_ncores"] = 2

    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(input_parms, tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["filtered_skymodel_true_sky"] == [
        file_record(tmp_path / "sector_1.true_sky.txt")
    ]
    command_tokens = [
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert [_command_name(tokens) for tokens in command_tokens] == [
        "DP3",
        "DP3",
        "taql",
        "wsclean",
        FILTER_SKYMODEL_COMMAND_NAME,
    ]
    filter_command = command_tokens[-1]
    assert _filter_skymodel_args(filter_command)[:6] == [
        str(tmp_path / "sector_1-MFS-I-image.fits"),
        str(tmp_path / "sector_1-MFS-I-image-pb.fits"),
        str(tmp_path / "sector_1-sources-pb.txt"),
        str(tmp_path / "sector_1-sources.txt"),
        str(tmp_path / "sector_1"),
        "/data/sector_1.vertices",
    ]
    assert "--ncores=2" in filter_command


def test_run_image_flow_rejects_invalid_prepare_task_payload(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    payload = image_payload_from_inputs(_image_input_parms(), tmp_path)
    payload["sectors"][0]["prepare_tasks"] = ["not-a-task"]

    with pytest.raises(ValueError, match="prepare_tasks"):
        run_flow_for_test(
            image_flow,
            payload,
            execution_config=ExecutionConfig(task_runner="sync"),
            shell_operation_cls=fake_image_shell_operation_cls,
        )

    assert fake_image_shell_operation_cls.instances == []


def test_run_image_flow_allows_missing_source_filtering_mask(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    class FilterWithoutMaskShellOperation(fake_image_shell_operation_cls):
        def run(self):
            result = super().run()
            command = shlex.split(self.kwargs["commands"][-1])
            if _is_filter_skymodel_command(command):
                true_sky_image = _filter_skymodel_args(command)[1]
                Path(f"{true_sky_image}.mask.fits").unlink()
            return result

    payload = image_payload_from_inputs(_image_input_parms(), tmp_path)
    payload["sectors"][0]["max_threads"] = 1
    payload["sectors"][0]["filter_skymodel_ncores"] = 1

    outputs = run_flow_for_test(
        image_flow,
        payload,
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=FilterWithoutMaskShellOperation,
    )

    assert outputs["source_filtering_mask"] == [None]
    validate_output_record(outputs["source_filtering_mask"], allow_none=True)


def test_run_image_flow_reuses_existing_wsclean_products_on_restart(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    for ms_name in ["sector_1_obs_0_prep.ms", "sector_1_obs_1_prep.ms", "sector_1_concat.ms"]:
        (tmp_path / ms_name).mkdir()
    for filename in [
        "sector_1_mask.fits",
        "sector_1-MFS-I-image.fits",
        "sector_1-MFS-I-image-pb.fits",
        "sector_1-sources.txt",
        "sector_1-sources-pb.txt",
    ]:
        (tmp_path / filename).write_text("existing")

    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert command_names == [FILTER_SKYMODEL_COMMAND_NAME]


def test_run_image_flow_restart_reuses_complete_measurement_sets(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    payload = image_payload_from_inputs(_image_input_parms(), tmp_path)

    class WscleanFailsShellOperation(fake_image_shell_operation_cls):
        def run(self):
            if shlex.split(self.kwargs["commands"][-1])[0] == "wsclean":
                raise RuntimeError("image failed")
            return super().run()

    with pytest.raises(RuntimeError, match="image failed"):
        run_flow_for_test(
            image_flow,
            payload,
            execution_config=ExecutionConfig(task_runner="sync"),
            shell_operation_cls=WscleanFailsShellOperation,
        )
    assert (tmp_path / "sector_1_concat.ms").is_dir()
    fake_image_shell_operation_cls.instances.clear()

    outputs = run_flow_for_test(
        image_flow,
        payload,
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert command_names == ["wsclean", FILTER_SKYMODEL_COMMAND_NAME]
    assert outputs["visibilities"] == [
        [
            directory_record(tmp_path / "sector_1_obs_0_prep.ms"),
            directory_record(tmp_path / "sector_1_obs_1_prep.ms"),
        ]
    ]
    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]


def test_run_image_flow_restores_bright_sources_before_filtering(
    prefect_server, tmp_path, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_bright_peeling_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    commands = [
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
    ]
    command_names = [_command_name(command) for command in commands]
    assert command_names == [
        "DP3",
        "DP3",
        "taql",
        "wsclean",
        "wsclean",
        "wsclean",
        FILTER_SKYMODEL_COMMAND_NAME,
    ]
    restore_commands = [
        command for command in commands if command[0] == "wsclean" and "-restore-list" in command
    ]
    assert restore_commands == [
        [
            "wsclean",
            "-j",
            "4",
            "-restore-list",
            str(tmp_path / "sector_1-MFS-I-image-pb.fits"),
            "/data/bright_sources_pb.txt",
            "sector_1-MFS-I-image-pb.fits",
        ],
        [
            "wsclean",
            "-j",
            "4",
            "-restore-list",
            str(tmp_path / "sector_1-MFS-I-image.fits"),
            "/data/bright_sources_pb.txt",
            "sector_1-MFS-I-image.fits",
        ],
    ]
    filter_command = next(command for command in commands if _is_filter_skymodel_command(command))
    assert "--bright_true_sky_skymodel=/data/bright_sources_pb.txt" in filter_command


def test_run_image_flow_executes_facet_commands_and_returns_region_file(
    prefect_server, tmp_path, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_facet_image_input_parms(), tmp_path, use_facets=True),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_region_file"] == [file_record(tmp_path / "sector_1_facets_ds9.reg")]
    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert command_names == [
        "DP3",
        "DP3",
        "taql",
        "wsclean",
        FILTER_SKYMODEL_COMMAND_NAME,
    ]
    assert fake_direct_image_helpers["make_region_file"] == [
        {
            "skymodel": "/data/calibration.skymodel",
            "ra_mid": 123.0,
            "dec_mid": 45.0,
            "width_ra": 2.0,
            "width_dec": 2.5,
            "region_file": str(tmp_path / "sector_1_facets_ds9.reg"),
            "enclose_names": True,
        }
    ]
    facet_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )
    assert "-apply-facet-beam" in facet_command
    assert "-apply-facet-solutions" in facet_command
    assert "-scalar-visibilities" in facet_command
    assert "-shared-facet-reads" in facet_command
    assert "-shared-facet-writes" in facet_command
    assert "-diagonal-visibilities" not in facet_command


@pytest.mark.parametrize("keep_temporary_files", [False, True])
def test_run_image_flow_executes_screen_commands_and_writes_aterm_config(
    prefect_server, tmp_path, fake_image_shell_operation_cls, keep_temporary_files
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_screens_image_input_parms(), tmp_path, apply_screens=True),
        execution_config=ExecutionConfig(
            task_runner="sync", keep_temporary_files=keep_temporary_files
        ),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    aterm_config = tmp_path / ATERM_CONFIG_FILENAME
    assert aterm_config.exists() is keep_temporary_files
    if keep_temporary_files:
        assert aterm_config.read_text() == build_aterm_config_content("/data/screen-solutions.h5")
    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert command_names == [
        "DP3",
        "DP3",
        "taql",
        "wsclean",
        FILTER_SKYMODEL_COMMAND_NAME,
    ]
    screen_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )
    assert screen_command[screen_command.index("-gridder") + 1] == "idg"
    assert screen_command[screen_command.index("-aterm-config") + 1] == ATERM_CONFIG_FILENAME
    assert screen_command[screen_command.index("-interval") + 1 :][0:2] == ["0", "9"]
    assert "-apply-primary-beam" not in screen_command
    assert "-apply-facet-beam" not in screen_command


@pytest.mark.parametrize("max_threads", [1, 6])
def test_run_image_flow_sets_ducc0_num_threads_for_non_mpi_wsclean(
    prefect_server, tmp_path, fake_image_shell_operation_cls, max_threads
):
    input_parms = _image_input_parms()
    input_parms["max_threads"] = max_threads
    run_flow_for_test(
        image_flow,
        image_payload_from_inputs(input_parms, tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    wsclean_instance = next(
        instance
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )
    wsclean_command = shlex.split(wsclean_instance.kwargs["commands"][-1])
    assert wsclean_command[wsclean_command.index("-j") + 1] == str(max_threads)
    assert wsclean_instance.kwargs["env"] == {
        "DUCC0_NUM_THREADS": str(max_threads),
        **dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(tmp_path / "sector_1_wsclean_tmp")),
    }
    assert wsclean_instance.kwargs["commands"][0] == "unset -- MALLOC_TRIM_THRESHOLD_"


def test_run_image_flow_supports_full_stokes_no_dde(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_full_stokes_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path, stem="sector_1-MFS")]
    extra_images = outputs["sector_extra_images"][0]
    assert file_record(tmp_path / "sector_1-MFS-Q-image.fits") in extra_images
    assert file_record(tmp_path / "sector_1-MFS-U-image-pb.fits") in extra_images
    assert file_record(tmp_path / "sector_1-MFS-V-dirty.fits") in extra_images
    assert outputs["source_filtering_mask"] == [
        file_record(tmp_path / "sector_1-MFS-image-pb.fits.mask.fits")
    ]
    assert "sector_skymodels" not in outputs
    wsclean_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )
    assert wsclean_command[wsclean_command.index("-pol") + 1] == "IQUV"
    assert "-join-polarizations" in wsclean_command
    assert "-save-source-list" not in wsclean_command


def test_run_image_flow_supports_linked_full_stokes(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_linked_full_stokes_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    wsclean_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )
    assert wsclean_command[wsclean_command.index("-link-polarizations") + 1] == "I"
    assert "-join-polarizations" not in wsclean_command


def test_run_image_flow_supports_mpi_no_dde(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_mpi_image_input_parms(), tmp_path, use_mpi=True),
        execution_config=ExecutionConfig(task_runner="sync", max_nodes=2, cpus_per_task=3),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    mpi_instance = next(
        instance
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "mpirun"
    )
    mpi_command = shlex.split(mpi_instance.kwargs["commands"][-1])
    assert mpi_command[:10] == [
        "mpirun",
        "--bind-to",
        "none",
        "-x",
        "OPENBLAS_NUM_THREADS",
        "-npernode",
        "1",
        "-np",
        "2",
        "wsclean-mp",
    ]
    assert mpi_command[mpi_command.index("-j") + 1] == "3"
    assert mpi_instance.kwargs["env"] == {
        "OMP_NUM_THREADS": "3",
        "OPENBLAS_NUM_THREADS": "1",
        **dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(tmp_path / "sector_1_wsclean_tmp")),
    }
    assert mpi_instance.kwargs["commands"][0] == "unset -- MALLOC_TRIM_THRESHOLD_"


def test_run_image_flow_rejects_oversubscribed_mpi_wsclean(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    with pytest.raises(ValueError, match="requests 2 MPI processes"):
        run_flow_for_test(
            image_flow,
            image_payload_from_inputs(_mpi_image_input_parms(), tmp_path, use_mpi=True),
            execution_config=ExecutionConfig(task_runner="sync", max_nodes=1, cpus_per_task=3),
            shell_operation_cls=fake_image_shell_operation_cls,
        )

    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert "mpirun" not in command_names


def test_run_image_flow_supports_mpi_facets(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(
            _mpi_facet_image_input_parms(), tmp_path, use_facets=True, use_mpi=True
        ),
        execution_config=ExecutionConfig(task_runner="sync", max_nodes=2, cpus_per_task=3),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_region_file"] == [file_record(tmp_path / "sector_1_facets_ds9.reg")]
    mpi_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "mpirun"
    )
    assert "wsclean-mp" in mpi_command
    assert "-apply-facet-solutions" in mpi_command
    assert "-facet-regions" in mpi_command
    assert mpi_command[mpi_command.index("-parallel-gridding") + 1] == "3"
    assert "-shared-facet-reads" in mpi_command
    assert "-shared-facet-writes" in mpi_command


def test_run_image_flow_supports_mpi_screens(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(
            _mpi_screens_image_input_parms(), tmp_path, apply_screens=True, use_mpi=True
        ),
        execution_config=ExecutionConfig(task_runner="sync", max_nodes=2, cpus_per_task=3),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    mpi_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "mpirun"
    )
    assert "wsclean-mp" in mpi_command
    assert mpi_command[mpi_command.index("-gridder") + 1] == "idg"
    assert mpi_command[mpi_command.index("-aterm-config") + 1] == ATERM_CONFIG_FILENAME


def test_run_image_flow_returns_compressed_image_outputs(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_image_input_parms(), tmp_path, compress_images=True),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path, compressed=True)]
    assert outputs["sector_extra_images"] == [
        [
            file_record(tmp_path / "sector_1-MFS-I-residual.fits.fz"),
            file_record(tmp_path / "sector_1-MFS-I-model-pb.fits.fz"),
            file_record(tmp_path / "sector_1-MFS-I-dirty.fits.fz"),
        ]
    ]
    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert (
        command_names
        == [
            "DP3",
            "DP3",
            "taql",
            "wsclean",
            FILTER_SKYMODEL_COMMAND_NAME,
        ]
        + ["fpack"] * 6
    )
    fpack_commands = [
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if _command_name(shlex.split(instance.kwargs["commands"][-1])) == "fpack"
    ]

    def fpack(name, *options):
        return [
            "fpack",
            *options,
            "-O",
            str(tmp_path / f".{name}.fz.partial"),
            str(tmp_path / name),
        ]

    # Each image is compressed on its own; the model image without loss.
    assert fpack_commands == [
        fpack("sector_1-MFS-I-image.fits"),
        fpack("sector_1-MFS-I-image-pb.fits"),
        fpack("sector_1-MFS-I-image-pb-ast.fits"),
        fpack("sector_1-MFS-I-residual.fits"),
        fpack("sector_1-MFS-I-model-pb.fits", "-g", "-q", "0"),
        fpack("sector_1-MFS-I-dirty.fits"),
    ]
    assert not list(tmp_path.glob(".*.partial"))


def test_run_image_flow_restart_compresses_images_again(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    payload = image_payload_from_inputs(_image_input_parms(), tmp_path, compress_images=True)
    # Keep the uncompressed images, so that WSClean is not run again.
    config = ExecutionConfig(task_runner="sync", keep_temporary_files=True)
    # A compressed image left by fpack when it was stopped.
    stopped = tmp_path / "sector_1-MFS-I-image.fits.fz"
    stopped.write_text("partial")

    def fpack_inputs():
        commands = [
            shlex.split(instance.kwargs["commands"][-1])
            for instance in fake_image_shell_operation_cls.instances
        ]
        fake_image_shell_operation_cls.instances.clear()
        return [Path(command[-1]).name for command in commands if command[0] == "fpack"]

    first = run_flow_for_test(
        image_flow,
        payload,
        execution_config=config,
        shell_operation_cls=fake_image_shell_operation_cls,
    )
    assert len(fpack_inputs()) == 6
    assert stopped.read_text() == "compressed"

    # Some images are written again by every attempt, so all are compressed again.
    second = run_flow_for_test(
        image_flow,
        payload,
        execution_config=config,
        shell_operation_cls=fake_image_shell_operation_cls,
    )
    assert second["sector_I_images"] == first["sector_I_images"]
    assert second["sector_extra_images"] == first["sector_extra_images"]
    assert len(fpack_inputs()) == 6


def test_run_image_flow_returns_filtered_model_image(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_filtered_model_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_skymodel_image_fits"] == [
        file_record(tmp_path / "sector_1-MFS-filtered-model.fits.fz")
    ]
    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert command_names == [
        "DP3",
        "DP3",
        "taql",
        "wsclean",
        FILTER_SKYMODEL_COMMAND_NAME,
    ]


def test_run_image_flow_supports_clean_disabled_stokes_i(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_clean_disabled_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_I_images"] == [_sector_i_image_records(tmp_path)]
    wsclean_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )
    assert wsclean_command[wsclean_command.index("-niter") + 1] == "0"


def test_run_image_flow_cleans_isolated_wsclean_temp_dirs(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_two_sector_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert len(outputs["sector_I_images"]) == 2
    temp_dirs = [
        Path(command[command.index("-temp-dir") + 1])
        for command in [
            shlex.split(instance.kwargs["commands"][-1])
            for instance in fake_image_shell_operation_cls.instances
            if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
        ]
    ]
    assert temp_dirs == [
        tmp_path / "sector_1_wsclean_tmp",
        tmp_path / "sector_2_wsclean_tmp",
    ]
    assert len(set(temp_dirs)) == 2
    assert all(not temp_dir.exists() for temp_dir in temp_dirs)


def _input_parms_with_mixed_stations(input_parms):
    return {**input_parms, "concat_in_time": False}


def _wsclean_command_for_sector(sector, concat_path, pipeline_dir, shell_operation_cls):
    image_wsclean_module.run_or_reuse_wsclean_images(
        sector,
        {"path": concat_path},
        {"path": "mask.fits"},
        None,
        str(sector["image_name"]),
        str(pipeline_dir),
        ExecutionConfig(task_runner="sync", max_nodes=2, cpus_per_task=3),
        shell_operation_cls=shell_operation_cls,
    )
    return shlex.split(shell_operation_cls.instances[-1].kwargs["commands"][-1])


@pytest.mark.parametrize("use_mpi", [False, True])
def test_wsclean_images_every_prepared_observation_with_different_stations(
    tmp_path, fake_image_shell_operation_cls, use_mpi
):
    inputs = _mpi_image_input_parms() if use_mpi else _image_input_parms()
    sector = image_payload_from_inputs(
        _input_parms_with_mixed_stations(inputs), tmp_path, use_mpi=use_mpi
    )["sectors"][0]
    prepared = [task["msout_path"] for task in sector["prepare_tasks"]]

    command = _wsclean_command_for_sector(
        sector, prepared[0], tmp_path, fake_image_shell_operation_cls
    )

    assert len(prepared) == 2
    assert command[-2:] == prepared


def test_wsclean_images_the_concatenated_data_with_the_same_stations(
    tmp_path, fake_image_shell_operation_cls
):
    sector = image_payload_from_inputs(_image_input_parms(), tmp_path)["sectors"][0]
    assert sector["concat_in_time"]

    command = _wsclean_command_for_sector(
        sector, sector["concat_path"], tmp_path, fake_image_shell_operation_cls
    )

    assert command[-1] == sector["concat_path"]
    assert not any(path.endswith("_prep.ms") for path in command)


@pytest.mark.parametrize(
    "concat_in_time, other_ms_files",
    [(True, []), (False, ["sector_1_obs_1_prep.ms"])],
)
def test_normalization_covers_the_bands_of_every_imaged_measurement_set(
    tmp_path, monkeypatch, concat_in_time, other_ms_files
):
    sector = image_payload_from_inputs(
        {**_image_input_parms(), "concat_in_time": concat_in_time}, tmp_path
    )["sectors"][0]
    sector["normalization_skymodels"] = None
    sector["normalization_reference_frequencies"] = None
    sector["output_normalize_h5parm_path"] = str(tmp_path / "normalization.h5parm")
    calls = []

    def fake_normalize_flux_scale(source_catalog, ms_file, output_h5parm, **kwargs):
        calls.append({"ms_file": ms_file, **kwargs})
        Path(output_h5parm).write_text("h5parm")

    monkeypatch.setattr(image_outputs_module, "normalize_flux_scale", fake_normalize_flux_scale)

    image_outputs_module.make_normalization_record(
        {"path": "catalog.fits"}, {"path": "imaged.ms"}, sector
    )

    assert calls[0]["ms_file"] == "imaged.ms"
    assert [Path(path).name for path in calls[0]["other_ms_files"]] == other_ms_files


def test_image_payload_rejects_residual_visibilities_with_different_stations(tmp_path):
    with pytest.raises(ValueError, match="Residual visibilities require"):
        image_payload_from_inputs(
            _input_parms_with_mixed_stations(_image_input_parms()),
            tmp_path,
            make_residual_visibilities=True,
        )


def test_image_flow_runs_without_concatenating_different_stations(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    pipeline_dir = tmp_path / "work"
    pipeline_dir.mkdir()
    payload = image_payload_from_inputs(
        _input_parms_with_mixed_stations(_image_input_parms()), pipeline_dir
    )

    run_flow_for_test(
        image_flow,
        payload,
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    commands = [
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert not any(command[0] == "taql" for command in commands)
    wsclean_command = next(command for command in commands if command[0] == "wsclean")
    sector = payload["sectors"][0]
    assert wsclean_command[-2:] == [task["msout_path"] for task in sector["prepare_tasks"]]


@pytest.mark.parametrize(
    "mpi, local, global_, expected",
    [
        (False, True, True, "local"),
        (False, False, True, "work"),
        (True, True, True, "global"),
        (True, True, False, "work"),
    ],
)
def test_wsclean_scratch_uses_local_for_serial_and_shared_for_mpi(
    tmp_path, fake_image_shell_operation_cls, mpi, local, global_, expected
):
    pipeline_dir = tmp_path / "work"
    pipeline_dir.mkdir()
    config = ExecutionConfig(
        task_runner="sync",
        max_nodes=2,
        cpus_per_task=3,
        local_scratch_dir=str(tmp_path / "local") if local else None,
        global_scratch_dir=str(tmp_path / "global") if global_ else None,
    )
    inputs = _mpi_image_input_parms() if mpi else _image_input_parms()
    sector = image_payload_from_inputs(inputs, pipeline_dir, use_mpi=mpi)["sectors"][0]
    nonpb, pb, created = image_wsclean_module.run_or_reuse_wsclean_images(
        sector,
        {"path": "input.ms"},
        {"path": "mask.fits"},
        None,
        str(sector["image_name"]),
        str(pipeline_dir),
        config,
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    wsclean_instance = next(
        instance
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] in {"wsclean", "mpirun"}
    )
    command = shlex.split(wsclean_instance.kwargs["commands"][-1])
    temporary_directory = Path(command[command.index("-temp-dir") + 1])
    assert temporary_directory.parent == tmp_path / expected
    assert not temporary_directory.exists()
    for key in ("TMPDIR", "TMP", "TEMP"):
        assert wsclean_instance.kwargs["env"][key] == str(temporary_directory)
    assert [nonpb, pb] == _sector_i_image_records(pipeline_dir)[:2]
    assert created


@pytest.mark.parametrize("fail", [False, True])
def test_wsclean_keeps_requested_scratch_on_success_and_failure(
    tmp_path, fake_image_shell_operation_cls, fail
):
    class RetainedScratchShellOperation(fake_image_shell_operation_cls):
        instances = []

        def run(self):
            tokens = shlex.split(self.kwargs["commands"][-1])
            if tokens[0] == "wsclean" and fail:
                temporary_directory = Path(tokens[tokens.index("-temp-dir") + 1])
                (temporary_directory / "wsclean.tmp").write_text("temporary")
                raise RuntimeError("wsclean failed")
            return super().run()

    def run_image():
        sector = image_payload_from_inputs(_image_input_parms(), tmp_path)["sectors"][0]
        return image_wsclean_module.run_or_reuse_wsclean_images(
            sector,
            {"path": "input.ms"},
            {"path": "mask.fits"},
            None,
            str(sector["image_name"]),
            str(tmp_path),
            ExecutionConfig(
                task_runner="sync",
                local_scratch_dir=str(tmp_path / "scratch"),
                keep_temporary_files=True,
            ),
            shell_operation_cls=RetainedScratchShellOperation,
        )

    if fail:
        with pytest.raises(RuntimeError, match="wsclean failed"):
            run_image()
    else:
        run_image()
    command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in RetainedScratchShellOperation.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )
    temporary_directory = Path(command[command.index("-temp-dir") + 1])
    assert (temporary_directory / "wsclean.tmp").is_file()


@pytest.mark.parametrize("tool", ["filter", "catalog"])
def test_pybdsf_commands_keep_temporary_socket_paths_short(
    tmp_path, fake_image_shell_operation_cls, tool
):
    config = ExecutionConfig(local_scratch_dir=str(tmp_path / ("deep-" + "x" * 100)))
    if tool == "filter":
        sector = image_payload_from_inputs(_image_input_parms(), tmp_path)["sectors"][0]
        sector["filter_skymodel_ncores"] = 2
        image_outputs_module.filter_skymodel_products(
            sector,
            str(sector["image_name"]),
            {"path": str(tmp_path / "image.fits")},
            {"path": str(tmp_path / "image-pb.fits")},
            {"path": "apparent.txt"},
            {"path": "true.txt"},
            str(tmp_path),
            config,
            shell_operation_cls=fake_image_shell_operation_cls,
        )
    else:
        sector = image_payload_from_inputs(
            _normalize_image_input_parms(),
            tmp_path,
            make_image_cube=True,
            normalize_flux_scale=True,
        )["sectors"][0]
        image_outputs_module.make_image_cube_catalog_record(
            {"path": str(tmp_path / "cube.fits")},
            {"path": "beams.txt"},
            {"path": "frequencies.txt"},
            sector,
            config,
            shell_operation_cls=fake_image_shell_operation_cls,
        )

    launch = fake_image_shell_operation_cls.instances[-1].kwargs
    expected = dict.fromkeys(("TMPDIR", "TMP", "TEMP"), "/tmp")
    if tool == "filter":
        expected.update(
            dict.fromkeys(
                ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"),
                "1",
            )
        )
        assert launch["commands"][0] == "unset -- MALLOC_TRIM_THRESHOLD_"
    assert launch["env"] == expected


def test_run_image_flow_cleans_wsclean_temp_dir_on_failure(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    class FailingWscleanShellOperation(fake_image_shell_operation_cls):
        instances = []

        def run(self):
            tokens = shlex.split(self.kwargs["commands"][-1])
            if tokens[0] == "wsclean":
                temp_dir = Path(tokens[tokens.index("-temp-dir") + 1])
                temp_dir.mkdir(parents=True, exist_ok=True)
                (temp_dir / "wsclean.tmp").write_text("temporary")
                raise RuntimeError("wsclean failed")
            return super().run()

    with pytest.raises(RuntimeError, match="wsclean failed"):
        run_flow_for_test(
            image_flow,
            image_payload_from_inputs(_image_input_parms(), tmp_path),
            execution_config=ExecutionConfig(task_runner="sync"),
            shell_operation_cls=FailingWscleanShellOperation,
        )

    assert not (tmp_path / "sector_1_wsclean_tmp").exists()


def test_run_image_flow_returns_image_cube_outputs(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_image_cube_input_parms(), tmp_path, make_image_cube=True),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_image_cubes"] == [[file_record(tmp_path / "sector_1_I_freq_cube.fits")]]
    assert outputs["sector_image_cube_beams"] == [
        [file_record(tmp_path / "sector_1_I_freq_cube.fits_beams.txt")]
    ]
    assert outputs["sector_image_cube_frequencies"] == [
        [file_record(tmp_path / "sector_1_I_freq_cube.fits_frequencies.txt")]
    ]
    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert command_names == [
        "DP3",
        "DP3",
        "taql",
        "wsclean",
        FILTER_SKYMODEL_COMMAND_NAME,
    ]


def test_run_image_flow_returns_full_stokes_image_cube_outputs(
    prefect_server, tmp_path, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(
            _full_stokes_image_cube_input_parms(), tmp_path, make_image_cube=True
        ),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_image_cubes"] == [
        [
            file_record(tmp_path / "sector_1_I_freq_cube.fits"),
            file_record(tmp_path / "sector_1_Q_freq_cube.fits"),
            file_record(tmp_path / "sector_1_U_freq_cube.fits"),
            file_record(tmp_path / "sector_1_V_freq_cube.fits"),
        ]
    ]
    make_cube_calls = fake_direct_image_helpers["make_image_cube"]
    assert [Path(call["output_image_filename"]).name for call in make_cube_calls] == [
        "sector_1_I_freq_cube.fits",
        "sector_1_Q_freq_cube.fits",
        "sector_1_U_freq_cube.fits",
        "sector_1_V_freq_cube.fits",
    ]
    assert make_cube_calls[0]["input_image_filenames"] == [
        str(tmp_path / "sector_1-0000-image-pb.fits"),
        str(tmp_path / "sector_1-0001-image-pb.fits"),
        str(tmp_path / "sector_1-0002-image-pb.fits"),
        str(tmp_path / "sector_1-0003-image-pb.fits"),
    ]
    assert make_cube_calls[1]["input_image_filenames"] == [
        str(tmp_path / "sector_1-0000-Q-image-pb.fits"),
        str(tmp_path / "sector_1-0001-Q-image-pb.fits"),
        str(tmp_path / "sector_1-0002-Q-image-pb.fits"),
        str(tmp_path / "sector_1-0003-Q-image-pb.fits"),
    ]


def test_run_image_flow_returns_normalization_outputs(
    prefect_server,
    tmp_path,
    fake_image_shell_operation_cls,
    fake_direct_image_helpers,
):
    input_parms = _normalize_image_input_parms()
    input_parms["normalization_skymodels"] = [
        file_record(tmp_path / "reference_true_sky.txt"),
        file_record(tmp_path / "reference_apparent_sky.txt"),
    ]
    input_parms["normalization_reference_frequencies"] = [134375000.0, 150000000.0]

    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(
            input_parms,
            tmp_path,
            make_image_cube=True,
            normalize_flux_scale=True,
        ),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    assert outputs["sector_source_catalog"] == [
        file_record(tmp_path / "sector_1_source_catalog.fits")
    ]
    assert outputs["sector_normalize_h5parm"] == [
        file_record(tmp_path / "sector_1_normalize.h5parm")
    ]
    normalize_call = fake_direct_image_helpers["normalize_flux_scale"][0]
    assert normalize_call["kwargs"]["reference_skymodels"] == [
        str(tmp_path / "reference_true_sky.txt"),
        str(tmp_path / "reference_apparent_sky.txt"),
    ]
    assert normalize_call["kwargs"]["reference_skymodels_frequencies"] == [
        134375000.0,
        150000000.0,
    ]
    assert "sector_skymodels" not in outputs
    command_names = [
        _command_name(shlex.split(instance.kwargs["commands"][-1]))
        for instance in fake_image_shell_operation_cls.instances
    ]
    assert command_names == [
        "DP3",
        "DP3",
        "taql",
        "wsclean",
        FILTER_SKYMODEL_COMMAND_NAME,
        CUBE_CATALOG_COMMAND_NAME,
    ]


def test_image_sector_tasks_split_preparation_and_post_wsclean_work(
    tmp_path, fake_image_shell_operation_cls
):
    payload = image_payload_from_inputs(_image_input_parms(), tmp_path)
    sector = payload["sectors"][0]
    config = ExecutionConfig(task_runner="sync")

    prepare_visibility_fn = getattr(
        image_sector_prepare_visibility_task,
        "fn",
        image_sector_prepare_visibility_task,
    )
    concatenate_fn = getattr(image_sector_concatenate_task, "fn", image_sector_concatenate_task)
    wsclean_fn = getattr(image_sector_wsclean_task, "fn", image_sector_wsclean_task)
    finish_wsclean_fn = getattr(
        image_sector_finish_wsclean_task,
        "fn",
        image_sector_finish_wsclean_task,
    )
    prepare_outputs_fn = getattr(
        image_sector_prepare_outputs_task,
        "fn",
        image_sector_prepare_outputs_task,
    )
    filter_fn = getattr(image_sector_filter_skymodel_task, "fn", image_sector_filter_skymodel_task)
    diagnostics_fn = getattr(image_sector_diagnostics_task, "fn", image_sector_diagnostics_task)
    finalize_fn = getattr(image_sector_finalize_task, "fn", image_sector_finalize_task)

    prepared_records = [
        prepare_visibility_fn(
            sector,
            prepare_task,
            str(tmp_path),
            execution_config=config,
            shell_operation_cls=fake_image_shell_operation_cls,
        )
        for prepare_task in sector["prepare_tasks"]
    ]
    concat_record = concatenate_fn(
        sector,
        prepared_records,
        str(tmp_path),
        execution_config=config,
        shell_operation_cls=fake_image_shell_operation_cls,
    )
    image_products = wsclean_fn(
        sector,
        concat_record,
        str(tmp_path),
        execution_config=config,
        shell_operation_cls=fake_image_shell_operation_cls,
    )
    image_products = finish_wsclean_fn(
        sector,
        image_products,
        str(tmp_path),
        execution_config=config,
        shell_operation_cls=fake_image_shell_operation_cls,
    )
    prepared = prepare_outputs_fn(
        prepared_records,
        concat_record,
        image_products,
        str(tmp_path),
    )
    filtered = filter_fn(
        sector,
        prepared,
        str(tmp_path),
        execution_config=config,
        shell_operation_cls=fake_image_shell_operation_cls,
    )
    diagnostics = diagnostics_fn(
        sector,
        prepared,
        filtered,
        str(tmp_path),
    )
    output = finalize_fn(
        sector,
        prepared,
        filtered,
        diagnostics,
        str(tmp_path),
        execution_config=config,
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    validate_output_record(prepared["sector_images"])
    validate_output_record(prepared["prepared_records"])
    validate_output_record(filtered["filtered_true_sky"])
    validate_output_record(filtered["filtered_apparent_sky"])
    validate_output_record(diagnostics["diagnostics"])
    validate_output_record(diagnostics["diagnostic_plots"])
    assert prepared["wsclean_ran"] is True
    assert output["sector_I_images"] == _sector_i_image_records(tmp_path)
    assert output["visibilities"] == [
        directory_record(tmp_path / "sector_1_obs_0_prep.ms"),
        directory_record(tmp_path / "sector_1_obs_1_prep.ms"),
    ]
    assert output["sector_diagnostics"] == file_record(tmp_path / "sector_1.image_diagnostics.json")


def test_image_prefect_flow_entrypoint_runs_with_mocked_shell(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )

    outputs = image_flow(
        image_payload_from_inputs(_image_input_parms(), tmp_path),
        execution_config=ExecutionConfig(task_runner="sync"),
    )

    assert outputs["sector_I_images"][0] == _sector_i_image_records(tmp_path)
    assert len(fake_image_shell_operation_cls.instances) == 5


def test_image_flow_creates_residual_visibilities(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    input_parms = _image_input_parms()
    input_parms["residual_filename"] = ["sector_1_resid.ms"]

    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(
            input_parms,
            tmp_path,
            make_residual_visibilities=True,
        ),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    commands = [
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
    ]
    wsclean_command = next(command for command in commands if command[0] == "wsclean")
    residual_command = next(
        command for command in commands if "msin.extradatacolumns=[MODEL_DATA]" in command
    )

    assert "-no-update-model-required" not in wsclean_command
    assert "msout=sector_1_resid.ms" in residual_command
    assert outputs["residual_visibilities"] == [directory_record(tmp_path / "sector_1_resid.ms")]
    assert len(fake_image_shell_operation_cls.instances) == 6


def test_run_image_flow_fails_when_expected_output_is_missing(prefect_server, tmp_path):
    with pytest.raises(FileNotFoundError, match="Prepared imaging MS"):
        run_flow_for_test(
            image_flow,
            image_payload_from_inputs(_image_input_parms(), tmp_path),
            execution_config=ExecutionConfig(task_runner="sync"),
            shell_operation_cls=NoOutputShellOperation,
        )


def test_image_reference_output_fixture_matches_output_contract():
    outputs = json.loads((FIXTURE_DIR / "output_reference.json").read_text())

    for value in outputs["image_no_dde"].values():
        validate_output_record(value, allow_none=True)
    for value in outputs["image_facets"].values():
        validate_output_record(value, allow_none=True)
    for value in outputs["image_screens"].values():
        validate_output_record(value, allow_none=True)
    for value in outputs["image_compressed"].values():
        validate_output_record(value, allow_none=True)
    for value in outputs["image_filtered_model"].values():
        validate_output_record(value, allow_none=True)
    for value in outputs["image_full_stokes"].values():
        validate_output_record(value, allow_none=True)
    for value in outputs["image_cube"].values():
        validate_output_record(value, allow_none=True)
    for value in outputs["image_normalize"].values():
        validate_output_record(value, allow_none=True)


def test_image_initial_finalizer_accepts_prefect_outputs(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    field = FieldStub(tmp_path)
    operation = ImageInitial(field)
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(_image_input_parms(), operation.pipeline_working_dir),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    operation.outputs = outputs
    operation.finalize()

    skymodel_dir = Path(field.parset["dir_working"]) / "skymodels" / "initial_image"
    image_dir = Path(field.parset["dir_working"]) / "images" / "initial_image"
    assert field.full_field_sector.image_skymodel_file_true_sky == str(
        skymodel_dir / "sector_1.true_sky.txt"
    )
    assert (skymodel_dir / "sector_1.true_sky.txt").is_file()
    assert (image_dir / "sector_1-MFS-I-image.fits").is_file()
    assert field.full_field_sector.diagnostics == [{}]
    assert field.lofar_to_true_flux_ratio == 1.0
    assert field.lofar_to_true_flux_std == 0.0
    assert Path(operation.done_file).is_file()


def test_image_finalizer_accepts_prefect_outputs_for_selfcal(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    field = FieldStub(tmp_path)
    field.parset["imaging_specific"]["save_filtered_model_image"] = True
    field.save_supplementary_images = True
    field.save_visibilities = True
    operation = Image(field, index=1)
    operation.set_parset_parameters()
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(
            _filtered_model_image_input_parms(),
            operation.pipeline_working_dir,
            compress_images=True,
        ),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    operation.outputs = outputs
    operation.finalize()

    sector = field.imaging_sectors[0]
    pipeline_dir = Path(operation.pipeline_working_dir)
    skymodel_dir = Path(field.parset["dir_working"]) / "skymodels" / "image_1"
    visibility_dir = Path(field.parset["dir_working"]) / "visibilities" / "image_1" / sector.name
    diagnostics_dir = Path(field.parset["dir_working"]) / "plots" / "image_1"

    assert sector.I_image_file_apparent_sky == str(pipeline_dir / "sector_1-MFS-I-image.fits.fz")
    assert sector.I_image_file_true_sky == str(pipeline_dir / "sector_1-MFS-I-image-pb.fits.fz")
    assert sector.I_image_file_true_sky_astcorr == str(
        pipeline_dir / "sector_1-MFS-I-image-pb-ast.fits.fz"
    )
    assert sector.I_model_file_true_sky == str(pipeline_dir / "sector_1-MFS-I-model-pb.fits.fz")
    assert sector.I_residual_file_apparent_sky == str(
        pipeline_dir / "sector_1-MFS-I-residual.fits.fz"
    )
    assert sector.I_dirty_file_apparent_sky == str(pipeline_dir / "sector_1-MFS-I-dirty.fits.fz")
    assert sector.filtering_mask_file == str(
        pipeline_dir / "sector_1-MFS-I-image-pb.fits.mask.fits"
    )
    assert sector.filtered_model_file_apparent_sky == str(
        pipeline_dir / "sector_1-MFS-filtered-model.fits.fz"
    )
    assert sector.image_skymodel_file_true_sky == str(skymodel_dir / "sector_1.true_sky.txt")
    assert sector.image_skymodel_file_apparent_sky == str(
        skymodel_dir / "sector_1.apparent_sky.txt"
    )
    assert (skymodel_dir / "sector_1.true_sky.txt").is_file()
    assert (skymodel_dir / "sector_1.apparent_sky.txt").is_file()
    assert (skymodel_dir / "sector_1.source_catalog.fits").is_file()
    assert (visibility_dir / "sector_1_obs_0_prep.ms").is_dir()
    assert (visibility_dir / "sector_1_obs_1_prep.ms").is_dir()
    assert (diagnostics_dir / "sector_1.image_diagnostics.json").is_file()
    assert sector.diagnostics == [{"cycle_number": 1}]
    assert field.lofar_to_true_flux_ratio == 1.0
    assert field.lofar_to_true_flux_std == 0.0
    assert Path(operation.done_file).is_file()


def test_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_image_operation_outputs(operation)
    sector = field.imaging_sectors[0]
    skymodel_dir = Path(field.parset["dir_working"]) / "skymodels" / "image_1"
    diagnostics_dir = Path(field.parset["dir_working"]) / "plots" / "image_1"

    assert operation.outputs == expected_outputs
    assert json.loads(Path(operation.outputs_file).read_text()) == expected_outputs
    assert Path(operation.done_file).is_file()
    assert Path(operation.pipeline_inputs_file).is_file()
    assert sector.I_image_file_apparent_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-I-image.fits"
    )
    assert sector.I_image_file_true_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-I-image-pb.fits"
    )
    assert sector.I_image_file_true_sky_astcorr == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-I-image-pb-ast.fits"
    )
    assert sector.image_skymodel_file_true_sky == str(skymodel_dir / "sector_1.true_sky.txt")
    assert (skymodel_dir / "sector_1.true_sky.txt").is_file()
    assert (diagnostics_dir / "sector_1.image_diagnostics.json").is_file()
    assert sector.diagnostics == [{"cycle_number": 1}]
    assert field.lofar_to_true_flux_ratio == 1.0
    assert field.lofar_to_true_flux_std == 0.0
    assert len(fake_image_shell_operation_cls.instances) == 5


def test_image_operation_run_saves_residual_visibilities(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.save_residual_visibilities = True
    field.make_residual_visibilities = True
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _with_residual_visibility_output(
        _expected_image_operation_outputs(operation),
        operation,
    )
    residual_dir = (
        Path(field.parset["dir_working"])
        / "visibilities"
        / "image_1"
        / field.imaging_sectors[0].name
    )

    assert operation.outputs == expected_outputs
    assert (residual_dir / "sector_1_resid.ms").is_dir()
    assert len(fake_image_shell_operation_cls.instances) == 6


def test_bright_peeling_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.peel_bright_sources = True
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_image_operation_outputs(operation)
    commands = [
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
    ]
    restore_commands = [
        command for command in commands if command[0] == "wsclean" and "-restore-list" in command
    ]

    assert operation.outputs == expected_outputs
    assert Path(operation.done_file).is_file()
    assert len(restore_commands) == 2
    assert all("/data/bright_sources_pb.txt" in command for command in restore_commands)
    filter_command = next(command for command in commands if _is_filter_skymodel_command(command))
    assert "--bright_true_sky_skymodel=/data/bright_sources_pb.txt" in filter_command


def test_image_operation_run_reuses_prefect_outputs_when_done(
    tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    operation = Image(field, index=1)
    expected_outputs = _expected_image_operation_outputs(operation)
    _materialize_image_operation_outputs(expected_outputs)
    Path(operation.done_file).touch()
    Path(operation.outputs_file).write_text(json.dumps(expected_outputs))

    operation.run()

    sector = field.imaging_sectors[0]
    skymodel_dir = Path(field.parset["dir_working"]) / "skymodels" / "image_1"
    assert operation.outputs == expected_outputs
    assert Path(operation.done_file).is_file()
    assert sector.I_image_file_apparent_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-I-image.fits"
    )
    assert sector.image_skymodel_file_true_sky == str(skymodel_dir / "sector_1.true_sky.txt")
    assert (skymodel_dir / "sector_1.true_sky.txt").is_file()
    assert sector.diagnostics == [{"cycle_number": 1}]
    assert fake_image_shell_operation_cls.instances == []


@pytest.mark.parametrize(
    "shell_operation_cls, expected_message",
    [
        pytest.param(FailingShellOperation, "image failed", id="shell-failure"),
        pytest.param(
            NoOutputShellOperation,
            "Prepared imaging MS",
            id="missing-prepared-ms-output",
        ),
    ],
)
def test_image_operation_run_failure_does_not_mark_done(
    prefect_server, tmp_path, monkeypatch, shell_operation_cls, expected_message
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    operation = Image(field, index=1)
    sector = field.imaging_sectors[0]

    with pytest.raises((FileNotFoundError, RuntimeError), match=expected_message):
        operation.run()

    assert Path(operation.pipeline_inputs_file).is_file()
    assert not Path(operation.done_file).exists()
    assert not Path(operation.outputs_file).exists()
    assert operation.outputs == {}
    assert not hasattr(sector, "I_image_file_apparent_sky")
    assert not hasattr(sector, "image_skymodel_file_true_sky")
    assert sector.diagnostics == []
    assert field.lofar_to_true_flux_ratio is None
    assert field.lofar_to_true_flux_std is None


def test_full_stokes_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.image_pol = "IQUV"
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_full_stokes_image_operation_outputs(operation)
    sector = field.imaging_sectors[0]

    assert operation.outputs == expected_outputs
    assert json.loads(Path(operation.outputs_file).read_text()) == expected_outputs
    assert Path(operation.done_file).is_file()
    assert Path(operation.pipeline_inputs_file).is_file()
    assert sector.I_image_file_apparent_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-image.fits"
    )
    assert sector.I_image_file_true_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-image-pb.fits"
    )
    assert sector.I_image_file_true_sky_astcorr == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-image-pb-ast.fits"
    )
    assert sector.Q_image_file_apparent_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-Q-image.fits"
    )
    assert sector.U_model_file_true_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-U-model-pb.fits"
    )
    assert sector.V_dirty_file_apparent_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-V-dirty.fits"
    )
    assert not hasattr(sector, "image_skymodel_file_true_sky")
    assert not hasattr(sector, "image_skymodel_file_apparent_sky")
    assert sector.diagnostics == [{"cycle_number": 1}]
    assert field.lofar_to_true_flux_ratio == 1.0
    assert field.lofar_to_true_flux_std == 0.0
    assert len(fake_image_shell_operation_cls.instances) == 5


def test_compressed_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.compress_images = True
    field.parset["imaging_specific"]["save_filtered_model_image"] = True
    field.save_supplementary_images = True
    field.save_visibilities = True
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_compressed_image_operation_outputs(operation)
    sector = field.imaging_sectors[0]
    pipeline_dir = Path(operation.pipeline_working_dir)
    skymodel_dir = Path(field.parset["dir_working"]) / "skymodels" / "image_1"
    visibility_dir = Path(field.parset["dir_working"]) / "visibilities" / "image_1" / sector.name
    diagnostics_dir = Path(field.parset["dir_working"]) / "plots" / "image_1"
    command_names = [
        shlex.split(instance.kwargs["commands"][-1])[0]
        for instance in fake_image_shell_operation_cls.instances
    ]

    assert operation.outputs == expected_outputs
    assert json.loads(Path(operation.outputs_file).read_text()) == expected_outputs
    assert Path(operation.done_file).is_file()
    assert Path(operation.pipeline_inputs_file).is_file()
    assert sector.I_image_file_apparent_sky == str(pipeline_dir / "sector_1-MFS-I-image.fits.fz")
    assert sector.I_image_file_true_sky == str(pipeline_dir / "sector_1-MFS-I-image-pb.fits.fz")
    assert sector.I_image_file_true_sky_astcorr == str(
        pipeline_dir / "sector_1-MFS-I-image-pb-ast.fits.fz"
    )
    assert sector.I_model_file_true_sky == str(pipeline_dir / "sector_1-MFS-I-model-pb.fits.fz")
    assert sector.I_residual_file_apparent_sky == str(
        pipeline_dir / "sector_1-MFS-I-residual.fits.fz"
    )
    assert sector.I_dirty_file_apparent_sky == str(pipeline_dir / "sector_1-MFS-I-dirty.fits.fz")
    assert sector.filtering_mask_file == str(
        pipeline_dir / "sector_1-MFS-I-image-pb.fits.mask.fits"
    )
    assert sector.filtered_model_file_apparent_sky == str(
        pipeline_dir / "sector_1-MFS-filtered-model.fits.fz"
    )
    assert sector.image_skymodel_file_true_sky == str(skymodel_dir / "sector_1.true_sky.txt")
    assert sector.image_skymodel_file_apparent_sky == str(
        skymodel_dir / "sector_1.apparent_sky.txt"
    )
    assert (skymodel_dir / "sector_1.true_sky.txt").is_file()
    assert (skymodel_dir / "sector_1.apparent_sky.txt").is_file()
    assert (skymodel_dir / "sector_1.source_catalog.fits").is_file()
    assert (visibility_dir / "sector_1_obs_0_prep.ms").is_dir()
    assert (visibility_dir / "sector_1_obs_1_prep.ms").is_dir()
    assert (diagnostics_dir / "sector_1.image_diagnostics.json").is_file()
    assert sector.diagnostics == [{"cycle_number": 1}]
    assert field.lofar_to_true_flux_ratio == 1.0
    assert field.lofar_to_true_flux_std == 0.0
    assert fake_direct_image_helpers["restore_skymodel"]
    assert "fpack" in command_names


def test_clean_disabled_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.disable_clean = True
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_image_operation_outputs(operation)
    sector = field.imaging_sectors[0]
    wsclean_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )

    assert operation.outputs == expected_outputs
    assert json.loads(Path(operation.outputs_file).read_text()) == expected_outputs
    assert Path(operation.done_file).is_file()
    assert Path(operation.pipeline_inputs_file).is_file()
    assert wsclean_command[wsclean_command.index("-niter") + 1] == "0"
    assert sector.I_image_file_apparent_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-I-image.fits"
    )
    assert sector.I_image_file_true_sky == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-I-image-pb.fits"
    )
    assert sector.I_image_file_true_sky_astcorr == str(
        Path(operation.pipeline_working_dir) / "sector_1-MFS-I-image-pb-ast.fits"
    )
    assert sector.diagnostics == [{"cycle_number": 1}]
    assert field.lofar_to_true_flux_ratio == 1.0
    assert field.lofar_to_true_flux_std == 0.0


def test_facet_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.dde_method = "full"
    field.dd_h5parm_filename = "/data/facet-solutions.h5"
    field.calibration_strategy = {"dd": ["fast_phase"]}
    field.parset["imaging_specific"]["shared_facet_rw"] = True
    monkeypatch.setattr(image_operation_module, "read_facets", lambda *args: [])
    monkeypatch.setattr(image_operation_module, "count_facets_in_image", lambda *args, **kw: 2)
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_facet_image_operation_outputs(operation)
    region_dir = Path(field.parset["dir_working"]) / "regions" / "image_1"
    wsclean_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )

    assert operation.outputs == expected_outputs
    assert Path(operation.done_file).is_file()
    assert fake_direct_image_helpers["make_region_file"][0]["skymodel"] == (
        "/data/calibration.skymodel"
    )
    assert fake_direct_image_helpers["make_region_file"][0]["region_file"] == str(
        Path(operation.pipeline_working_dir) / "sector_1_facets_ds9.reg"
    )
    assert "-apply-facet-beam" in wsclean_command
    assert "-apply-facet-solutions" in wsclean_command
    assert "/data/facet-solutions.h5" in wsclean_command
    assert "-facet-regions" in wsclean_command
    assert "-shared-facet-reads" in wsclean_command
    assert "-shared-facet-writes" in wsclean_command
    # The tasks are planned for the number of threads that WSClean gets
    assert wsclean_command[wsclean_command.index("-j") + 1] == "4"
    assert operation._wsclean_threads_for_sector(0) == 4
    assert (region_dir / "sector_1_facets_ds9.reg").is_file()


def test_screen_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.apply_screens = True
    field.dd_h5parm_filename = "/data/screen-solutions.h5"
    field.calibration_strategy = {"dd": ["fast_phase"]}
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_image_operation_outputs(operation)
    wsclean_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "wsclean"
    )
    prepare_commands = [
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "DP3"
    ]

    assert operation.outputs == expected_outputs
    assert Path(operation.done_file).is_file()
    assert "-aterm-config" in wsclean_command
    assert wsclean_command[wsclean_command.index("-aterm-config") + 1] == ATERM_CONFIG_FILENAME
    assert not (Path(operation.pipeline_working_dir) / ATERM_CONFIG_FILENAME).exists()
    assert any("steps=[applybeam,shift,applycal,avg]" in command for command in prepare_commands)


def test_image_cube_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.make_image_cube = True
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_image_cube_operation_outputs(operation)
    image_dir = Path(field.parset["dir_working"]) / "images" / "image_1"

    assert operation.outputs == expected_outputs
    assert Path(operation.done_file).is_file()
    assert Path(fake_direct_image_helpers["make_image_cube"][0]["output_image_filename"]).name == (
        "sector_1_I_freq_cube.fits"
    )
    assert (image_dir / "sector_1_I_freq_cube.fits").is_file()
    assert (image_dir / "sector_1_I_freq_cube.fits_beams.txt").is_file()
    assert (image_dir / "sector_1_I_freq_cube.fits_frequencies.txt").is_file()


def test_normalize_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    operation = ImageNormalize(field, index=1)

    operation.run()

    expected_outputs = _expected_normalize_image_operation_outputs(operation)
    solutions_dir = Path(field.parset["dir_working"]) / "solutions" / "normalize_1"
    image_dir = Path(field.parset["dir_working"]) / "images" / "normalize_1"
    assert operation.outputs == expected_outputs
    assert json.loads(Path(operation.outputs_file).read_text()) == expected_outputs
    assert Path(operation.done_file).is_file()
    assert fake_direct_image_helpers["make_image_cube"]
    catalog_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if _is_cube_catalog_command(shlex.split(instance.kwargs["commands"][-1]))
    )
    assert "--ncores=4" in catalog_command
    assert fake_direct_image_helpers["normalize_flux_scale"]
    assert field.normalize_h5parm == str(solutions_dir / "sector_1_normalize.h5parm")
    assert (solutions_dir / "sector_1_normalize.h5parm").is_file()
    assert (image_dir / "sector_1_I_freq_cube.fits").is_file()
    assert field.normalize_flux_scale is False
    assert field.apply_normalizations is True


def test_mpi_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    field = FieldStub(tmp_path)
    field.use_mpi = True
    field.parset["cluster_specific"]["max_nodes"] = 3
    field.parset["cluster_specific"]["cpus_per_task"] = 2
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_image_operation_outputs(operation)
    mpi_command = next(
        shlex.split(instance.kwargs["commands"][-1])
        for instance in fake_image_shell_operation_cls.instances
        if shlex.split(instance.kwargs["commands"][-1])[0] == "mpirun"
    )

    assert operation.outputs == expected_outputs
    assert Path(operation.done_file).is_file()
    assert "wsclean-mp" in mpi_command
    assert mpi_command[mpi_command.index("-np") + 1] == "2"


def test_previous_mask_image_operation_run_uses_prefect_flow(
    prefect_server, tmp_path, monkeypatch, fake_image_shell_operation_cls, fake_direct_image_helpers
):
    monkeypatch.setattr(
        "rapthor.execution.shell._load_shell_operation_cls",
        lambda: fake_image_shell_operation_cls,
    )
    previous_mask = tmp_path / "previous-mask.fits"
    previous_mask.write_text("previous mask")
    field = FieldStub(tmp_path)
    field.parset["imaging_specific"]["use_clean_mask"] = True
    field.imaging_sectors[0].I_mask_file = str(previous_mask)
    operation = Image(field, index=1)

    operation.run()

    expected_outputs = _expected_image_operation_outputs(operation)
    sector = field.imaging_sectors[0]
    mask_dir = Path(field.parset["dir_working"]) / "images" / "image_1" / "sector_1"

    assert operation.outputs == expected_outputs
    assert Path(operation.done_file).is_file()
    assert fake_direct_image_helpers["blank_image"][0]["input_image"] == str(previous_mask)
    assert sector.I_mask_file == str(mask_dir / "sector_1-MFS-I-image-pb.fits.mask.fits")
    assert (mask_dir / "sector_1-MFS-I-image-pb.fits.mask.fits").is_file()


def test_image_finalizer_accepts_prefect_outputs_for_full_stokes(
    prefect_server, tmp_path, fake_image_shell_operation_cls
):
    field = FieldStub(tmp_path)
    field.image_pol = "IQUV"
    operation = Image(field, index=1)
    outputs = run_flow_for_test(
        image_flow,
        image_payload_from_inputs(
            _full_stokes_image_input_parms(),
            operation.pipeline_working_dir,
        ),
        execution_config=ExecutionConfig(task_runner="sync"),
        shell_operation_cls=fake_image_shell_operation_cls,
    )

    operation.outputs = outputs
    operation.finalize()

    sector = field.imaging_sectors[0]
    pipeline_dir = Path(operation.pipeline_working_dir)
    skymodel_dir = Path(field.parset["dir_working"]) / "skymodels" / "image_1"
    assert sector.I_image_file_apparent_sky == str(pipeline_dir / "sector_1-MFS-image.fits")
    assert sector.I_image_file_true_sky == str(pipeline_dir / "sector_1-MFS-image-pb.fits")
    assert sector.I_image_file_true_sky_astcorr == str(
        pipeline_dir / "sector_1-MFS-image-pb-ast.fits"
    )
    assert sector.Q_image_file_apparent_sky == str(pipeline_dir / "sector_1-MFS-Q-image.fits")
    assert sector.Q_image_file_true_sky == str(pipeline_dir / "sector_1-MFS-Q-image-pb.fits")
    assert sector.U_model_file_true_sky == str(pipeline_dir / "sector_1-MFS-U-model-pb.fits")
    assert sector.V_dirty_file_apparent_sky == str(pipeline_dir / "sector_1-MFS-V-dirty.fits")
    assert not hasattr(sector, "image_skymodel_file_true_sky")
    assert not hasattr(sector, "image_skymodel_file_apparent_sky")
    assert (skymodel_dir / "sector_1.source_catalog.fits").is_file()
    assert Path(operation.done_file).is_file()


def test_image_normalize_finalizer_accepts_prefect_outputs(tmp_path):
    field = FieldStub(tmp_path)
    operation = ImageNormalize(field, index=1)
    operation.outputs = _expected_normalize_image_operation_outputs(operation)
    _materialize_image_operation_outputs(operation.outputs)

    operation.finalize()

    solutions_dir = Path(field.parset["dir_working"]) / "solutions" / "normalize_1"
    image_dir = Path(field.parset["dir_working"]) / "images" / "normalize_1"
    assert field.normalize_h5parm == str(solutions_dir / "sector_1_normalize.h5parm")
    assert (solutions_dir / "sector_1_normalize.h5parm").is_file()
    assert (image_dir / "sector_1_I_freq_cube.fits").is_file()
    assert (image_dir / "sector_1_I_freq_cube.fits_beams.txt").is_file()
    assert (image_dir / "sector_1_I_freq_cube.fits_frequencies.txt").is_file()
    assert field.normalize_flux_scale is False
    assert field.apply_normalizations is True
    assert Path(operation.done_file).is_file()


def test_image_payload_preserves_hebog_options(tmp_path):
    parameters = _image_input_parms()
    parameters.update(
        source_finder="hebog", hebog_profile="compact", hebog_background="zero", hebog_dual_run=True
    )
    payload = image_payload_from_inputs(parameters, tmp_path)
    sector = payload["sectors"][0]
    assert (sector["hebog_profile"], sector["hebog_background"], sector["hebog_dual_run"]) == (
        "compact",
        "zero",
        True,
    )


def test_image_payload_defaults_hebog_to_continuum_with_zero_background(tmp_path):
    parameters = _image_input_parms()
    parameters.update(source_finder="hebog")
    for setting in ("hebog_profile", "hebog_background"):
        parameters.pop(setting, None)
    sector = image_payload_from_inputs(parameters, tmp_path)["sectors"][0]
    assert (sector["hebog_profile"], sector["hebog_background"]) == ("continuum", "zero")


@pytest.mark.parametrize(
    "setting,value",
    [("hebog_profile", "invalid"), ("hebog_background", "invalid"), ("hebog_dual_run", "false")],
)
def test_image_payload_refuses_invalid_hebog_options(tmp_path, setting, value):
    parameters = _image_input_parms()
    parameters.update(source_finder="hebog")
    parameters[setting] = value
    from rapthor.execution.image.validation import validate_image_payload

    with pytest.raises(ValueError, match=setting):
        validate_image_payload(image_payload_from_inputs(parameters, tmp_path))


def test_image_payload_refuses_hebog_options_for_dual_run_with_another_backend(tmp_path):
    from rapthor.execution.image.validation import validate_image_payload

    parameters = _image_input_parms()
    parameters.update(source_finder="bdsf", hebog_dual_run=True)
    with pytest.raises(ValueError, match="hebog_dual_run requires source_finder = hebog"):
        validate_image_payload(image_payload_from_inputs(parameters, tmp_path))
