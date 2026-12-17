"""Real DP3 and WSClean checks of the beam that the calibration predictions apply.

The calibration model is predicted from the sky model inside the DP3 solve, from
model images with DP3 (``use_image_based_predict``) or with WSClean
(``use_wsclean_predict``). DP3 applies the array factor with ``use_array_beam``
and the full beam without it, in both of its predictions. WSClean always applies
the full beam, divided by the beam that the Measurement Set records as already
applied to the data. The tests run the production command builders and WSClean
prediction task on copies of the small test Measurement Set, for a sky model with
a source at the phase centre and one 1.5 degrees away, where the beam differs from
the beam at the phase centre. Each model is written by the production solve
command, so the checks also show that the solve does not apply the beam again to
a model predicted from images. Further tests check the spectra of the sources in the
models.
"""

import math
import shutil
import subprocess
from pathlib import Path

import casacore.tables as pt
import lsmtool
import numpy as np
import pytest

from rapthor.execution.calibrate.prediction import (
    copy_wsclean_predict_chunk,
    draw_predict_model_images,
    draw_wsclean_predict_model,
    make_predict_region_file,
    model_image_frequency_bandwidth,
    model_image_geometry,
    model_image_region_widths,
    model_image_spectral_terms,
    plan_wsclean_predict_models,
    prepare_wsclean_predict_chunk,
    write_draw_model_skymodel,
    wsclean_predict_facet_info,
)
from rapthor.execution.calibrate.solves import build_calibrate_chunk_command
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.environments import dp3_environment
from rapthor.execution.shell import run_external_command
from rapthor.lib.observation import Observation
from tests.execution.conftest import requires_dp3

pytestmark = [
    pytest.mark.integration,
    requires_dp3,
    pytest.mark.skipif(shutil.which("wsclean") is None, reason="WSClean is not available"),
]

SOURCE_OFFSET_DEG = 1.5
PATCH_NAMES = ["centre", "offset"]
# The offset source lies due north of the image centre, exactly 600 pixels away
# with this cell size, so the model images place it where the sky model does. The
# cells (9 arcsec) are small enough for the longest baselines (1e4 wavelengths),
# and the image is large enough to keep the source away from its edges, where
# WSClean's gridding is less accurate.
CELLSIZE_DEG = math.degrees(math.sin(math.radians(SOURCE_OFFSET_DEG))) / 600
IMAGE_SIZE = 2048
# Largest difference from the reference model, relative to its peak amplitude.
# With the beam updated at every time sample, the image-based predictions agree to
# 2e-5, and WSClean to 8e-5 when a beam has been applied to the data. Applying the
# other beam mode, or ignoring the beam already applied, changes the model by
# about 20% (checked).
TOLERANCE = 3e-4
# For Gaussian sources (see the test of the sampled model image)
GAUSSIAN_TOLERANCE = 5e-3
# The WSClean path predicts each band with the flux at its centre, which for a
# spectral index of -0.8 differs from the spectrum by 0.8 * 0.1 MHz / 134 MHz = 6e-4
# at the edges of the 0.2-MHz band of the test MS (5e-4 measured)
WSCLEAN_BAND_TOLERANCE = 1e-3
# The DP3 path represents a logarithmic spectrum across the band to 0.1% (see
# model_image_spectral_terms)
WIDE_BAND_TOLERANCE = 1e-3


def _solve_slot(workdir, **overrides):
    slot = {
        "slot": 1,
        "solve_type": "fast_phase",
        "solution_label": "fast_phase",
        "h5parm": "fast_phase_0.h5parm",
        "h5parm_path": (workdir / "fast_phase_0.h5parm").as_posix(),
        "solint": 0,
        "mode": "scalarphase",
        "nchan": 0,
        "solutions_per_direction": [1, 1],
        "smoothness_dd_factors": [1.0, 1.0],
        "smoothnessconstraint": 0.0,
        "smoothnessreffrequency": None,
        "smoothnessrefdistance": None,
        "antennaconstraint": "[]",
        "keepmodel": None,
        "reusemodel": None,
        "datause": "full",
    }
    slot.update(overrides)
    return slot


def _write_sky_model(
    test_ms_info, path, offset_fwhm_arcsec=None, spectral_indices=None, frequency=None
):
    """Write the two-source sky model, using the model image centre as positions.

    The offset source is a circular Gaussian if ``offset_fwhm_arcsec`` is given. The
    sources have flat spectra, or the logarithmic ``spectral_indices`` of each source
    about ``frequency`` (by default, the mean frequency of the test MS).
    """
    ra, dec = lsmtool.utils.format_coordinates(
        math.degrees(test_ms_info["ra"]), math.degrees(test_ms_info["dec"])
    )
    dec_deg = math.degrees(test_ms_info["dec"])
    _, offset_dec = lsmtool.utils.format_coordinates(0.0, dec_deg + SOURCE_OFFSET_DEG)
    frequency = frequency or float(np.mean(test_ms_info["frequencies"]))
    spectra = (
        ["[], false"] * len(PATCH_NAMES)
        if spectral_indices is None
        else [f"{indices}, true" for indices in spectral_indices]
    )
    lines = [
        "FORMAT = Name, Type, Patch, Ra, Dec, I, SpectralIndex='[]', LogarithmicSI, "
        f"ReferenceFrequency='{frequency}', MajorAxis, MinorAxis, Orientation",
        "",
    ]
    for patch, source_dec, spectrum in zip(PATCH_NAMES, [dec, offset_dec], spectra):
        shape = f"POINT, {{patch}}, {{ra}}, {{source_dec}}, 1.0, {spectrum}, , , , "
        if patch == "offset" and offset_fwhm_arcsec is not None:
            fwhm = offset_fwhm_arcsec
            shape = (
                f"GAUSSIAN, {{patch}}, {{ra}}, {{source_dec}}, 1.0, {spectrum}, , "
                f"{fwhm}, {fwhm}, 0.0"
            )
        lines.append(f" , , {patch}, {ra}, {source_dec}")
        lines.append(f"{patch}_src, " + shape.format(patch=patch, ra=ra, source_dec=source_dec))
    path.write_text("\n".join(lines) + "\n")
    return {"skymodel": path.as_posix(), "ra_dec": [ra, dec]}


@pytest.fixture(scope="module")
def sky(test_ms_info, tmp_path_factory):
    return _write_sky_model(
        test_ms_info, tmp_path_factory.mktemp("beam_skymodel") / "calibration.skymodel"
    )


@pytest.fixture
def predict_model(test_ms, test_ms_info, sky, tmp_path):
    """Return a function that predicts the summed model of one prediction path."""

    def predict(
        path,
        use_array_beam=False,
        applied_beam=None,
        geometry=None,
        sky_model=None,
        center=None,
        band_mhz=None,
    ):
        cellsize, imsize = geometry or (CELLSIZE_DEG, [IMAGE_SIZE, IMAGE_SIZE])
        sky_model = sky_model or sky
        center = center or sky_model["ra_dec"]
        region_widths = model_image_region_widths(imsize, cellsize)
        workdir = tmp_path / (
            f"{path}_{use_array_beam}_{applied_beam}_{cellsize * 3600:.4f}_"
            f"{Path(sky_model['skymodel']).stem}_{center[1]}_{band_mhz and '-'.join(map(str, band_mhz))}"
        )
        workdir.mkdir()
        msin = _copy_test_ms(test_ms, workdir, applied_beam, band_mhz)
        # As the calibration operation does
        frequency_bandwidth = model_image_frequency_bandwidth([Observation(msin)])
        num_spectral_terms = model_image_spectral_terms(
            lsmtool.load(sky_model["skymodel"]), frequency_bandwidth
        )
        payload = {
            "mode": "dd",
            "calibration_kind": "dd_fast_phase",
            "use_array_beam": use_array_beam,
            "pipeline_working_dir": workdir.as_posix(),
            "data_colname": "DATA",
            "modeldatacolumn": None,
            "image_based_predict": path == "dp3_image",
            "wsclean_predict": path == "wsclean",
            "max_threads": 2,
            "maxiter": 1,
            "llssolver": "qr",
            "propagatesolutions": False,
            "solveralgorithm": "directionsolve",
            "solverlbfgs_dof": 200.0,
            "solverlbfgs_iter": 4,
            "solverlbfgs_minibatches": 1,
            "stepsize": 0.2,
            "stepsigma": 0.0,
            "tolerance": 1e-6,
            "uvlambdamin": 0.0,
            "correctfreqsmearing": False,
            "correcttimesmearing": False,
            "sourcedb": sky_model["skymodel"],
            "directions": [f"[{name}]" for name in PATCH_NAMES],
            "onebeamperpatch": False,
            "parallelbaselines": False,
            "sagecalpredict": False,
            "image_predict": {
                "skymodel": sky_model["skymodel"],
                "model_image_root": "calibration_model",
                "model_image_ra_dec": center,
                "model_image_imsize": imsize,
                "model_image_cellsize": cellsize,
                "model_image_frequency_bandwidth": frequency_bandwidth,
                "max_predict_bandwidth_hz": 2e6,
                # Update the beam at every time sample, as the reference does
                "predict_beam_interval_s": 0.0,
                "num_spectral_terms": num_spectral_terms,
                "model_images": [
                    (workdir / f"calibration_model-term-{term}.fits").as_posix()
                    for term in range(num_spectral_terms)
                ],
                "ra_mid": math.degrees(test_ms_info["ra"]),
                "dec_mid": math.degrees(test_ms_info["dec"]),
                "facet_region_width_ra": region_widths[0],
                "facet_region_width_dec": region_widths[1],
                "facet_region_file": "field_facets_ds9.reg",
                "facet_region_path": (workdir / "field_facets_ds9.reg").as_posix(),
            },
        }
        chunk = {
            "msin": msin,
            "starttime": test_ms_info["starttime"],
            "ntimes": 0,
            "solve_slots": [_solve_slot(workdir)],
        }
        config = ExecutionConfig(task_runner="sync")
        region_record = make_predict_region_file(payload)
        if path != "component":
            write_draw_model_skymodel(payload)

        if path == "wsclean":
            facet_info = wsclean_predict_facet_info(region_record)
            payload["dp3_steps"] = "[solve1]"
            payload["modeldatacolumn"] = facet_info["modeldatacolumn"]
            payload["chunks"] = [chunk]
            [model] = plan_wsclean_predict_models(payload)
            for band_index in range(len(model["bands"])):
                draw_wsclean_predict_model(payload, model, band_index, config)
            chunk = copy_wsclean_predict_chunk(payload, chunk, 0, config)
            chunk = prepare_wsclean_predict_chunk(payload, chunk, 0, facet_info, model, config)
        elif path == "dp3_image":
            payload["dp3_steps"] = "[predict,applybeam,solve1]"
            payload["predict_regions"] = region_record["path"]
            payload["predict_images"] = [
                record["path"] for record in draw_predict_model_images(payload, config)
            ]
            chunk["solve_slots"] = [_solve_slot(workdir, reusemodel="[predict.*]")]
        else:
            payload["dp3_steps"] = "[solve1]"
        # Write the model that the solve would fit instead of solving. The solve
        # evaluates the beam in the middle of each 120-s interval, which for this
        # 1-minute observation lies after its end and changes the model by up to 3%,
        # so evaluate it at every time sample instead.
        command = [
            *build_calibrate_chunk_command(payload, chunk),
            "solve1.onlypredict=True",
            "solve1.beam_interval=0",
            "msout=.",
            "msout.datacolumn=MODEL",
        ]
        run_external_command(command, workdir.as_posix(), config, environment=dp3_environment())
        with pt.table(chunk["msin"], ack=False) as table:
            return table.getcol("MODEL")

    return predict


def _copy_test_ms(test_ms, workdir, applied_beam, band_mhz=None):
    """Copy the test MS, optionally applying a beam at the phase centre, as LINC can.

    DP3 records the applied beam in the keywords of the DATA column. If ``band_mhz`` is
    given, the channels are spread evenly over that band instead.
    """
    msin = (workdir / "input.ms").as_posix()
    shutil.copytree(test_ms, msin)
    if band_mhz is not None:
        with pt.table(f"{msin}::SPECTRAL_WINDOW", readonly=False, ack=False) as table:
            num_channels = table.getcol("NUM_CHAN")[0]
            low, high = (frequency * 1e6 for frequency in band_mhz)
            width = (high - low) / num_channels
            frequencies = low + width * (np.arange(num_channels) + 0.5)
            table.putcol("CHAN_FREQ", frequencies[np.newaxis])
            for column in ("CHAN_WIDTH", "EFFECTIVE_BW", "RESOLUTION"):
                table.putcol(column, np.full((1, num_channels), width))
            table.putcol("REF_FREQUENCY", np.array([(low + high) / 2]))
            table.putcol("TOTAL_BANDWIDTH", np.array([high - low]))
    if applied_beam is not None:
        subprocess.run(
            [
                "DP3",
                f"msin={msin}",
                "msout=.",
                "steps=[applybeam]",
                f"applybeam.beammode={applied_beam}",
            ],
            check=True,
            capture_output=True,
        )
    return msin


@pytest.fixture
def full_beam_model_relative_to_element_beam(test_ms, sky, tmp_path):
    """Predict the model with the full beam, divided by the element beam at the phase centre.

    This is the model for data to which the element beam has been applied.
    """
    msin = _copy_test_ms(test_ms, tmp_path, None)
    subprocess.run(
        [
            "DP3",
            f"msin={msin}",
            "msout=.",
            "msout.datacolumn=MODEL",
            "steps=[predict,applybeam]",
            f"predict.sourcedb={sky['skymodel']}",
            "predict.usebeammodel=True",
            "predict.beammode=full",
            "applybeam.beammode=element",
            "applybeam.invert=True",
        ],
        check=True,
        capture_output=True,
    )
    with pt.table(msin, ack=False) as table:
        return table.getcol("MODEL")


def _relative_difference(model, reference):
    return np.max(np.abs(model - reference)) / np.max(np.abs(reference))


@pytest.mark.parametrize(
    "use_array_beam", [pytest.param(True, id="array-beam"), pytest.param(False, id="full-beam")]
)
def test_dp3_image_prediction_applies_the_beam_of_the_component_prediction(
    predict_model, use_array_beam
):
    component = predict_model("component", use_array_beam)

    image_based = predict_model("dp3_image", use_array_beam)

    assert _relative_difference(image_based, component) < TOLERANCE
    assert _relative_difference(predict_model("component", not use_array_beam), component) > 0.1


def test_wsclean_prediction_applies_the_full_beam_without_an_applied_beam(predict_model):
    full_beam = predict_model("component", use_array_beam=False)

    wsclean = predict_model("wsclean")

    assert _relative_difference(wsclean, full_beam) < TOLERANCE


def test_wsclean_prediction_divides_by_the_applied_element_beam(
    predict_model, full_beam_model_relative_to_element_beam
):
    reference = full_beam_model_relative_to_element_beam

    wsclean = predict_model("wsclean", applied_beam="element")

    assert _relative_difference(wsclean, reference) < TOLERANCE
    assert _relative_difference(predict_model("component", use_array_beam=False), reference) > 0.1


def test_wsclean_prediction_from_model_image_with_small_cells(predict_model):
    """Cells smaller than the longest baselines need, 7.2 rather than 9 arcsec, leave the
    model unchanged: WSClean predicts from the model image itself. Resampling it to the
    resolution of the longest baseline, as WSClean does by default, changed it by up to 1%."""
    full_beam = predict_model("component", use_array_beam=False)

    wsclean = predict_model("wsclean", geometry=(0.8 * CELLSIZE_DEG, [2560, 2560]))

    assert _relative_difference(wsclean, full_beam) < TOLERANCE


@pytest.mark.parametrize(
    "offset_fwhm_arcsec",
    [None, 6.0, 12.0],
    ids=["point", "gaussian_6arcsec", "gaussian_12arcsec"],
)
@pytest.mark.parametrize("path", ["dp3_image", "wsclean"])
def test_prediction_from_sampled_model_image_matches_component_prediction_at_its_edge(
    predict_model, test_ms, test_ms_info, tmp_path, path, offset_fwhm_arcsec
):
    """With the cells and size that Rapthor gives the model image for the longest
    baselines of the data, the offset source lies 64 pixels (plus three standard
    deviations of a Gaussian) from the image edge, away from a pixel centre. WSClean
    draws a Gaussian this small from its transform, which is correct only up to 0.4
    cycles per pixel.

    The point source agrees to 6e-5; with a margin of one pixel it was wrong by about
    30%. The Gaussians agree to 1.8e-3 (6 arcsec) and 3.1e-3 (12 arcsec), and were
    wrong by 36% and 10% with the cells of the earlier rule. Cells four times smaller
    leave these errors unchanged, so they come from a small difference between
    WSClean's drawing of a Gaussian and DP3's prediction of it, not from the cells."""
    sky_model = _write_sky_model(
        test_ms_info, tmp_path / f"sky_{offset_fwhm_arcsec}.skymodel", offset_fwhm_arcsec
    )
    geometry = model_image_geometry(
        lsmtool.load(sky_model["skymodel"]),
        [math.degrees(test_ms_info[key]) for key in ("ra", "dec")],
        *Observation(test_ms).get_max_uvw_wavelengths(),
    )
    component = predict_model("component", use_array_beam=False, sky_model=sky_model)

    image_based = predict_model(path, use_array_beam=False, geometry=geometry, sky_model=sky_model)

    tolerance = TOLERANCE if offset_fwhm_arcsec is None else GAUSSIAN_TOLERANCE
    assert _relative_difference(image_based, component) < tolerance


@pytest.mark.parametrize("path", ["dp3_image", "wsclean"])
def test_prediction_places_the_model_image_at_the_phase_centre(predict_model, test_ms_info, path):
    """Neither DP3 nor WSClean reads the centre of the model image: both place it at the
    phase centre. A model image drawn 0.05 degrees north of the phase centre therefore
    gives a model with the sources displaced, so Rapthor centres the model images on the
    phase centre."""
    ra, dec = (math.degrees(test_ms_info[key]) for key in ("ra", "dec"))
    component = predict_model("component", use_array_beam=False)

    shifted = predict_model(
        path,
        use_array_beam=False,
        center=list(lsmtool.utils.format_coordinates(ra, dec + 0.05)),
    )

    assert _relative_difference(shifted, component) > 1.0


@pytest.mark.parametrize(
    "path, tolerance",
    [
        pytest.param("dp3_image", TOLERANCE, id="dp3_image"),
        pytest.param("wsclean", WSCLEAN_BAND_TOLERANCE, id="wsclean"),
    ],
)
def test_prediction_of_sources_with_different_numbers_of_spectral_terms(
    predict_model, test_ms_info, tmp_path, path, tolerance
):
    """The DP3 path draws as many spectral terms as the source with the most has. WSClean
    read the terms that the other source lacks past the end of its list, which made the
    model wrong by a factor of 1e24, so the sources are drawn with lists padded with
    zeros. The WSClean path draws only the first term."""
    sky_model = _write_sky_model(
        test_ms_info, tmp_path / "spectra.skymodel", spectral_indices=["[-0.8]", "[-0.8, -0.3]"]
    )
    component = predict_model("component", sky_model=sky_model)

    image_based = predict_model(path, sky_model=sky_model)

    assert _relative_difference(image_based, component) < tolerance


# The model images of the wide-band test are sampled for its highest frequency, 190 MHz,
# at which the longest baselines reach 1.4e4 wavelengths. With these cells the offset
# source lies exactly 1000 pixels north of the centre.
WIDE_BAND_GEOMETRY = (0.6 * CELLSIZE_DEG, [3200, 3200])


@pytest.mark.parametrize(
    ("band_mhz", "reference_mhz"),
    [
        pytest.param((110, 190), 150, id="hba"),
        pytest.param((30, 80), 55, id="lba"),
        # WSClean converts each spectrum from the reference frequency of the sky model
        # to a polynomial about the centre of the band
        pytest.param((120, 168), 150, id="hba-reference-off-centre"),
    ],
)
def test_dp3_image_prediction_follows_logarithmic_spectra_across_a_wide_band(
    predict_model, test_ms_info, tmp_path, band_mhz, reference_mhz
):
    """The model images are drawn for the whole band, about its centre, with enough
    spectral terms that their polynomial follows a logarithmic spectrum of index -0.8
    to 0.1%. They were drawn over 1 MHz about the reference frequency of the sky model,
    the band centre in the first two cases, so DP3 extrapolated their polynomial of
    three terms across the band, and the model differed by up to 0.7% (110-190 MHz) and
    3.6% (30-80 MHz) of its peak. It now agrees to 4e-4 and 3e-4."""
    sky_model = _write_sky_model(
        test_ms_info,
        tmp_path / "spectra.skymodel",
        spectral_indices=["[-0.8]", "[-0.8, -0.3]"],
        frequency=1e6 * reference_mhz,
    )
    component = predict_model(
        "component", sky_model=sky_model, geometry=WIDE_BAND_GEOMETRY, band_mhz=band_mhz
    )

    image_based = predict_model(
        "dp3_image", sky_model=sky_model, geometry=WIDE_BAND_GEOMETRY, band_mhz=band_mhz
    )

    assert _relative_difference(image_based, component) < WIDE_BAND_TOLERANCE
