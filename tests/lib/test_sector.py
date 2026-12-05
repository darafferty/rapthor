"""Tests for the `rapthor.lib.sector` module."""

from pathlib import Path

import numpy as np
import pytest
from matplotlib.patches import Polygon

import rapthor.lib.sector as sector_module


def test_sector_initializes_closed_polygons_and_observation_copies(sector, field):
    assert sector.name == "test_sector"
    assert sector.vertices_file.endswith("regions/test_sector_vertices.npy")
    assert sector.poly.exterior.is_ring
    assert sector.initial_poly.exterior.is_ring
    assert sector.poly_padded.area > sector.poly.area
    assert len(sector.observations) == len(field.observations)
    assert sector.observations[0] is not field.observations[0]


def test_set_prediction_parameters_forwards_sector_name_and_patches(sector, monkeypatch):
    calls = []
    sector.patches = ["[patch_0]", "[patch_1]"]

    for observation in sector.observations:
        monkeypatch.setattr(
            observation,
            "set_prediction_parameters",
            lambda name, patches, observation=observation: calls.append(
                (observation.name, name, patches)
            ),
        )

    sector.set_prediction_parameters()

    assert calls == [
        (observation.name, sector.name, sector.patches) for observation in sector.observations
    ]


@pytest.fixture
def imaging_sector(sector):
    """The test sector with the strategy values that imaging needs."""
    sector.channel_width_hz = 4e6
    sector.max_nmiter = 12
    sector.field.fast_timestep_sec = 20.0
    sector.field.medium_timestep_sec = 60.0
    sector.field.slow_timestep_sec = 120.0
    sector.field.fulljones_timestep_sec = 240.0
    calibration_parameters = sector.field.parset["calibration_specific"]
    calibration_parameters["fast_freqstep_hz"] = 100e3
    calibration_parameters["medium_freqstep_hz"] = 400e3
    calibration_parameters["slow_freqstep_hz"] = 800e3
    calibration_parameters["fulljones_freqstep_hz"] = 1.6e6
    return sector


def fake_observation_imaging_parameters(monkeypatch, sector, numchannels, calls=None):
    """Replace the observations' imaging setup by one whose averaged data have
    numchannels channels (one value for all observations, or one each)."""
    if isinstance(numchannels, int):
        numchannels = [numchannels] * len(sector.observations)
    for observation, obs_numchannels in zip(sector.observations, numchannels):

        def set_imaging_parameters(
            *args, observation=observation, obs_numchannels=obs_numchannels, **kwargs
        ):
            channel_step = kwargs.get("channel_step", 1)
            observation.parameters["image_numchannels"] = obs_numchannels // channel_step
            observation.parameters["image_channel_step"] = channel_step
            if calls is not None:
                calls.append((args, kwargs))

        monkeypatch.setattr(observation, "set_imaging_parameters", set_imaging_parameters)


def test_set_imaging_parameters_uses_short_baseline_solution_limits(imaging_sector, monkeypatch):
    sector = imaging_sector
    calls = []
    fake_observation_imaging_parameters(monkeypatch, sector, 8, calls)
    sector.field.average_visibilities = False

    sector.set_imaging_parameters(preapply_dd_solutions=True)

    assert len(calls) == len(sector.observations)
    for args, kwargs in calls:
        assert args[5:9] == (20.0, 60.0, 100e3, 400e3)
        assert args[9] is True
        assert kwargs == {"average_visibilities": False, "channel_step": 1}


@pytest.mark.parametrize(
    "prepared_channels, channel_width_hz, expected_channels_out",
    [
        pytest.param(8, 1e3, 8, id="narrow-channels-limited-by-prepared-channels"),
        pytest.param(8, 1e9, 4, id="wide-channels-raised-to-four"),
        pytest.param(2, 1e9, 2, id="fewer-than-four-prepared-channels"),
        # WSClean makes MFS images only from two or more output channels
        pytest.param(1, 1e9, 2, id="one-prepared-channel"),
    ],
)
def test_set_imaging_parameters_limits_channels_out_to_the_prepared_channels(
    imaging_sector, monkeypatch, prepared_channels, channel_width_hz, expected_channels_out
):
    """WSClean cannot make more output channels than the prepared data have."""
    sector = imaging_sector
    sector.channel_width_hz = channel_width_hz
    fake_observation_imaging_parameters(monkeypatch, sector, prepared_channels)

    sector.set_imaging_parameters()

    assert sector.wsclean_nchannels == expected_channels_out
    assert sector.wsclean_deconvolution_channels == min(4, expected_channels_out)


def test_get_nwavelengths_scales_with_cell_size_and_time(sector):
    cellsize_deg = 1.0 / 3600.0
    timestep_sec = 10.0

    result = sector.get_nwavelengths(cellsize_deg, timestep_sec)

    max_baseline = 1 / (3 * cellsize_deg * np.pi / 180)
    expected = int(max_baseline * 2 * np.pi * timestep_sec / (24 * 60 * 60) / 4)
    assert result == expected


def test_filter_skymodel_delegates_to_lsmtool_facet_filter(sector, monkeypatch):
    calls = []
    skymodel = object()
    filtered_skymodel = object()

    def fake_filter_skymodel(poly, skymodel_arg, wcs, invert=False):
        calls.append((poly, skymodel_arg, wcs, invert))
        return filtered_skymodel

    monkeypatch.setattr(sector_module.facet, "filter_skymodel", fake_filter_skymodel)

    assert sector.filter_skymodel(skymodel, invert=True) is filtered_skymodel
    assert calls == [(sector.poly, skymodel, sector.field.wcs, True)]


def test_get_obs_parameters_returns_values_for_each_observation(sector):
    for index, observation in enumerate(sector.observations):
        observation.parameters["image_timestep"] = index + 1

    assert sector.get_obs_parameters("image_timestep") == [
        index + 1 for index in range(len(sector.observations))
    ]


def test_get_vertices_radec_returns_closed_sector_boundary(sector):
    ra_vertices, dec_vertices = sector.get_vertices_radec()

    assert len(ra_vertices) == len(dec_vertices)
    assert ra_vertices[0] == pytest.approx(ra_vertices[-1])
    assert dec_vertices[0] == pytest.approx(dec_vertices[-1])


def test_make_vertices_file_writes_radec_vertices(sector):
    sector.make_vertices_file()

    vertices = np.load(sector.vertices_file)
    assert vertices.shape == (5, 2)
    assert vertices[0, 0] == pytest.approx(vertices[-1, 0])
    assert vertices[0, 1] == pytest.approx(vertices[-1, 1])


def test_make_region_file_writes_ds9_and_casa_formats(sector, tmp_path):
    ds9_file = tmp_path / "sector.reg"
    casa_file = tmp_path / "sector.crtf"

    sector.make_region_file(ds9_file)
    sector.make_region_file(casa_file, region_format="casa")

    assert "polygon(" in ds9_file.read_text(encoding="utf-8")
    assert f"text={{{sector.name}}}" in ds9_file.read_text(encoding="utf-8")
    assert casa_file.read_text(encoding="utf-8").startswith("#CRTFv0")
    assert "poly[" in casa_file.read_text(encoding="utf-8")


def test_get_matplotlib_patch_returns_polygon_with_sector_label(sector):
    patch = sector.get_matplotlib_patch()

    assert isinstance(patch, Polygon)
    assert patch.get_label() == sector.name
    assert patch.get_xy().shape[1] == 2


def test_get_distance_to_obs_center_includes_center_and_vertices(sector):
    min_distance, max_distance = sector.get_distance_to_obs_center()

    assert min_distance == pytest.approx(0.0)
    assert max_distance > min_distance


def test_initialize_vertices_can_rebuild_polygon_after_size_change(sector):
    old_area = sector.poly.area
    sector.width_ra *= 2

    sector.intialize_vertices()

    assert sector.poly.area > old_area
    assert sector.poly_padded.area > sector.poly.area
    assert Path(sector.vertices_file).name == "test_sector_vertices.npy"


@pytest.mark.parametrize(
    "numchannels, channels_are_evenly_spaced, expected_channel_step",
    [
        pytest.param([16, 16], [True, True], 4, id="as-requested"),
        # A common divisor of both observations
        pytest.param([16, 12], [True, True], 2, id="common-step-of-two-observations"),
        # At least 4 channels are left for the output channels
        pytest.param([8, 8], [True, True], 2, id="limited-by-the-output-channels"),
        pytest.param([16, 16], [True, False], 1, id="irregular-channels"),
    ],
)
def test_set_imaging_parameters_thins_all_observations_alike(
    imaging_sector, monkeypatch, numchannels, channels_are_evenly_spaced, expected_channel_step
):
    """The prepared data of the observations are concatenated in time, so they keep the
    same channels."""
    sector = imaging_sector
    sector.observations = [sector.observations[0], sector.observations[0].copy()]
    for observation, regular in zip(sector.observations, channels_are_evenly_spaced):
        observation.channels_are_evenly_spaced = regular
    fake_observation_imaging_parameters(monkeypatch, sector, numchannels)

    sector.set_imaging_parameters(channel_step=4)

    assert sector.get_obs_parameters("image_channel_step") == [expected_channel_step] * 2
    assert sector.get_obs_parameters("image_numchannels") == [
        count // expected_channel_step for count in numchannels
    ]


def test_set_imaging_parameters_scales_the_major_iterations_with_the_imaged_bandwidth(
    imaging_sector, monkeypatch
):
    """Thinned data are less sensitive, so they need fewer major iterations, while the
    output channels still cover the whole band."""
    imaging_sector.max_nmiter = 100
    for observation in imaging_sector.observations:
        # A wide band, so that the bandwidth sets the number of major iterations
        observation.channelwidth = 400e6
    fake_observation_imaging_parameters(monkeypatch, imaging_sector, 16)
    nmiter = {}
    for channel_step in (1, 4):
        imaging_sector.set_imaging_parameters(channel_step=channel_step)
        nmiter[channel_step] = imaging_sector.wsclean_nmiter

    # The iterations scale with the square root of the imaged bandwidth
    assert nmiter[4] == pytest.approx(nmiter[1] / 2, abs=1)
