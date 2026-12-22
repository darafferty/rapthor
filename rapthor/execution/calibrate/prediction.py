"""Image-based prediction preparation for calibration execution."""

import logging
import math
import os
import shutil
from pathlib import Path
from typing import Mapping

import numpy as np

from rapthor.execution.calibrate.commands import (
    WSCLEAN_SINC_WINDOW_PIXELS,
    CopyChunkOptions,
    DrawModelOptions,
    WscleanPredictOptions,
    build_copy_chunk_command,
    build_draw_model_command,
    build_wsclean_predict_command,
)
from rapthor.execution.calibrate.payloads import CalibrateImagePredictPayload, CalibratePayload
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.draw_model import check_draw_model_threads, draw_model_threads
from rapthor.execution.outputs import require_directory, require_file
from rapthor.execution.regions import make_ds9_region_from_skymodel
from rapthor.execution.scratch import task_temporary_directory, temporary_environment
from rapthor.execution.shell import run_external_command

log = logging.getLogger("rapthor:calibrate")

# A source is drawn over the pixels up to half a sinc window from its own, plus its
# offset within that pixel
MODEL_IMAGE_MARGIN_PIXELS = WSCLEAN_SINC_WINDOW_PIXELS // 2 + 1
# Above this size per axis (1 GiB per image), a model image is reported as large
MAX_MODEL_IMAGE_SIZE = 16384
# The model images are reported as large above this size of all their terms
MAX_MODEL_IMAGE_BYTES = 4 * MAX_MODEL_IMAGE_SIZE**2
# A model image that would be large has cells no smaller than the imaging cells
# divided by this factor, as in the CWL version
MODEL_IMAGE_IMAGING_OVERSAMPLING = 3
# What to do when the model images are too large to draw
DRAW_MODEL_REMEDY = (
    "Run the calibration on a node with more memory, or predict the calibration model "
    "from the sky model instead of from model images."
)
# The model images represent a logarithmic spectrum of this spectral index, typical of
# the sources, to this accuracy relative to the spectrum across the band, with at most
# this many spectral terms (each a model image)
LOGARITHMIC_SPECTRUM_INDEX = -0.8
LOGARITHMIC_SPECTRUM_TOLERANCE = 1e-3
MAX_SPECTRAL_TERMS = 8
WSCLEAN_MODEL_STORAGE_MANAGER = "default"
WSCLEAN_PREDICT_MODEL_ROOT = "wsclean_predict_model_{model}"
WSCLEAN_PREDICT_CHUNK_MS = "wsclean_predict_chunk_{chunk}.ms"
# Holds the reordered data when there is no local scratch directory
WSCLEAN_PREDICT_CHUNK_TEMP_DIR = "wsclean_predict_chunk_{chunk}_tmp"
# The copy of the sky model that the model images of both prediction paths are drawn
# from
DRAW_MODEL_SKYMODEL = "{root}-skymodel.txt"


def prediction_intermediate_paths(payload: Mapping) -> list:
    """List the prediction products owned by this calibration workflow."""
    image_predict = payload.get("image_predict")
    if not image_predict or not (
        payload.get("image_based_predict") or payload.get("wsclean_predict")
    ):
        return []
    paths = [image_predict["facet_region_path"]]
    paths.append(_draw_model_skymodel_path(payload, image_predict))
    if payload.get("image_based_predict"):
        paths.extend(payload["predict_images"])
    if payload.get("wsclean_predict"):
        root = Path(payload["pipeline_working_dir"])
        # The chunk copies, also those left by an earlier failed run with more chunks.
        # The flow keeps the input MS, even if its name matches
        paths.extend(root.glob(WSCLEAN_PREDICT_CHUNK_MS.format(chunk="*")))
        pattern = WSCLEAN_PREDICT_MODEL_ROOT.format(model="*")
        paths.extend(root.glob(f"{pattern}.fits"))
    return paths


def make_predict_region_file(payload: CalibratePayload) -> dict:
    """Create the facet region file used by image-based calibration prediction."""
    return _run_make_region_file(_image_predict_payload(payload))


def write_draw_model_skymodel(payload: CalibratePayload) -> dict:
    """Write the copy of the calibration sky model that the model images are drawn from.

    Both prediction paths draw from this copy, so it must be written before any model
    image is drawn. A rerun writes it again. See ``_write_padded_skymodel``.
    """
    image_predict = _image_predict_payload(payload)
    skymodel = _draw_model_skymodel_path(payload, image_predict)
    _write_padded_skymodel(
        str(image_predict["skymodel"]), int(image_predict["num_spectral_terms"]), skymodel
    )
    return require_file(skymodel, "Calibration sky model to draw")


def draw_predict_model_images(
    payload: CalibratePayload,
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
) -> list[dict]:
    """Draw model images for DP3 image-based calibration prediction.

    The sky model must have been written by ``write_draw_model_skymodel``.
    """
    return _run_draw_model(
        payload,
        _image_predict_payload(payload),
        execution_config,
        shell_operation_cls=shell_operation_cls,
    )


def wsclean_predict_facet_info(region_record: Mapping[str, object]) -> dict:
    """Return facet names and DP3 model-column token for WSClean prediction."""
    patch_names = _patch_names_from_region(str(region_record["path"]))
    return {
        "patch_names": patch_names,
        "modeldatacolumn": _patch_list_token(patch_names),
    }


def plan_wsclean_predict_models(payload: CalibratePayload) -> list[dict]:
    """Plan the WSClean model images, once for each set of channels of the chunks.

    Each model is drawn in narrow bands that all chunks with its channels share.
    """
    image_predict = _image_predict_payload(payload)
    max_bandwidth_hz = float(image_predict["max_predict_bandwidth_hz"])
    models = {}
    for index, chunk in enumerate(payload["chunks"]):
        # WSClean's -channels-out splits the channels in order of frequency, whatever
        # their order in the MS
        frequencies = tuple(sorted(_measurement_set_channel_frequencies(str(chunk["msin"]))))
        if frequencies not in models:
            name = WSCLEAN_PREDICT_MODEL_ROOT.format(model=len(models) + 1)
            models[frequencies] = {
                "name": os.path.join(str(payload["pipeline_working_dir"]), name),
                "bands": _frequency_bands(list(frequencies), max_bandwidth_hz=max_bandwidth_hz),
                "chunks": [],
            }
        models[frequencies]["chunks"].append(index)
    return list(models.values())


def draw_wsclean_predict_model(
    payload: CalibratePayload,
    model: Mapping[str, object],
    band_index: int,
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
) -> dict:
    """Draw the model image of one band of a planned WSClean model.

    The sky model must have been written by ``write_draw_model_skymodel``. Its spectral
    indices are padded to the terms of the DP3 path, which changes nothing in a single
    term.
    """
    image_predict = _image_predict_payload(payload)
    bands = list(model["bands"])
    model_root = _band_model_name(str(model["name"]), band_index, len(bands))
    options = _wsclean_draw_model_options(
        payload,
        image_predict,
        _drawn_skymodel(payload, image_predict),
        model_root=model_root,
        frequency_bandwidth=list(bands[band_index]["frequency_bandwidth"]),
    )
    check_draw_model_threads(
        options.imsize, options.num_terms, "The calibration model image", DRAW_MODEL_REMEDY
    )
    command = build_draw_model_command(options)
    run_external_command(
        command,
        str(payload["pipeline_working_dir"]),
        execution_config,
        shell_operation_cls=shell_operation_cls,
    )
    return _ensure_wsclean_model_fits(model_root)


def copy_wsclean_predict_chunk(
    payload: CalibratePayload,
    chunk: Mapping[str, object],
    chunk_index: int,
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
) -> dict:
    """Copy the data of one calibration chunk to a new MS for WSClean to predict into.

    WSClean predicts every row of a Measurement Set, and several chunks can share
    one, so it is given only the rows of the chunk. The returned chunk reads the
    whole new MS, whose DATA column holds the data that the solves use.
    """
    pipeline_dir = str(payload["pipeline_working_dir"])
    msout = os.path.join(pipeline_dir, WSCLEAN_PREDICT_CHUNK_MS.format(chunk=chunk_index + 1))
    command = build_copy_chunk_command(
        CopyChunkOptions(
            msin=str(chunk["msin"]),
            data_colname=str(payload["data_colname"]),
            starttime=str(chunk["starttime"]),
            ntimes=int(chunk["ntimes"]),
            msout=msout,
        )
    )
    run_external_command(
        command,
        pipeline_dir,
        execution_config,
        shell_operation_cls=shell_operation_cls,
    )
    require_directory(msout, "WSClean prediction chunk MS")
    copied_chunk = {key: value for key, value in chunk.items() if key != "starttime"}
    copied_chunk.update({"msin": msout, "ntimes": 0})
    return copied_chunk


def prepare_wsclean_predict_chunk(
    payload: CalibratePayload,
    chunk: Mapping[str, object],
    chunk_index: int,
    facet_info: Mapping[str, object],
    model: Mapping[str, object],
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
) -> dict:
    """Predict the WSClean model column of each facet into the copied MS of one chunk.

    The model images of all bands of ``model`` must have been drawn. Each facet is
    predicted over the whole band. The first prediction reorders the data and the
    others reuse them, so the reordered data stay in one temporary directory on the
    worker.
    """
    image_predict = _image_predict_payload(payload)
    patch_names = [str(name) for name in facet_info["patch_names"]]
    pipeline_dir = str(payload["pipeline_working_dir"])
    time_frequency_smearing = bool(
        payload.get("correctfreqsmearing") or payload.get("correcttimesmearing")
    )
    with task_temporary_directory(
        execution_config,
        name=f"wsclean-predict-{chunk_index + 1}",
        fallback_path=os.path.join(
            pipeline_dir, WSCLEAN_PREDICT_CHUNK_TEMP_DIR.format(chunk=chunk_index + 1)
        ),
    ) as temp_dir:
        for facet_index, patch_name in enumerate(patch_names):
            predict_command = build_wsclean_predict_command(
                WscleanPredictOptions(
                    msin=str(chunk["msin"]),
                    region_file=str(image_predict["facet_region_path"]),
                    model_column=patch_name,
                    facet=patch_name,
                    model_root=str(model["name"]),
                    channels_out=len(model["bands"]),
                    model_storage_manager=WSCLEAN_MODEL_STORAGE_MANAGER,
                    num_threads=int(payload["max_threads"]),
                    beam_interval_s=float(image_predict["predict_beam_interval_s"]),
                    apply_time_frequency_smearing=time_frequency_smearing,
                    temp_dir=temp_dir,
                    reuse_reordered=facet_index > 0,
                    save_reordered=facet_index < len(patch_names) - 1,
                )
            )
            run_external_command(
                predict_command,
                pipeline_dir,
                execution_config,
                shell_operation_cls=shell_operation_cls,
                environment=temporary_environment(temp_dir),
            )
    return dict(chunk)


def model_image_geometry(
    skymodel,
    center_coords,
    max_uv_wavelengths,
    max_w_wavelengths,
    num_terms=1,
    imaging_cellsize=None,
):
    """
    Return the cell size and size of a model image that samples a sky model for prediction

    WSClean draws each point source as a sinc function in a Hann window of
    ``WSCLEAN_SINC_WINDOW_PIXELS`` pixels, and each Gaussian source narrower than 50
    pixels from its transform on a grid of that many pixels. These must lie inside the
    image, so the image covers the farthest source (or three standard deviations of a
    Gaussian source) along each axis, in WSClean's SIN projection, with half a window
    beyond.

    The cells are s = 0.4 / (max(|u|, |v|) + d |w|), so that the visibilities of the
    longest baseline, spread over +-|w| d by the w term at the image edge d, stay
    within 0.4 cycles per pixel. The Gaussians are drawn correctly only up to 0.4
    cycles per pixel, where the Tukey window of their transform starts to fall; the
    point sources up to 0.5 - 2 / 127, the half-width of the main lobe of the Hann
    window's transform. WSClean's "Sky Model Resampling" documentation
    (https://wsclean.readthedocs.io/en/latest/skymodel_resampling.html) gives a rule
    for the point sources only, and writes the w term without the base cell. The cells
    suit all baselines of the data, also when they are larger than the cells of the
    images made in the imaging step.

    An image of these cells that would be larger than ``MAX_MODEL_IMAGE_SIZE`` pixels
    on a side or, with all its terms, ``MAX_MODEL_IMAGE_BYTES``, which could exhaust the
    memory, gets cells no smaller than
    ``imaging_cellsize`` / ``MODEL_IMAGE_IMAGING_OVERSAMPLING`` instead, as the CWL
    version used for every image. The model is then correct only for the shorter
    baselines that these cells sample.

    The SIN projection shows only the hemisphere in front of the image center, so a
    sky model with a source on the far side, or whose image would reach beyond the
    horizon, at l^2 + m^2 = 1, cannot be drawn: a ValueError is raised for it.

    Parameters
    ----------
    skymodel : LSMTool skymodel object
        The sky model
    center_coords : [float, float]
        The RA and Dec of the image center in degrees
    max_uv_wavelengths : float
        Largest absolute u or v coordinate of the data in wavelengths
    max_w_wavelengths : float
        Largest absolute w coordinate of the data in wavelengths
    num_terms : int, optional
        Number of spectral terms drawn at once, each an image of this size, for which
        a large image is reported
    imaging_cellsize : float, optional
        Size of the cells of the images made in the imaging step in degrees/pixel,
        which limits the cells of a large image

    Returns
    -------
    cellsize : float
        Size of an image cell (pixel) in degrees/pixel
    size : [int, int]
        Size of the image as [RA, Dec] in pixels
    """
    ra = np.radians(skymodel.get_col_values("RA"))
    dec = np.radians(skymodel.get_col_values("Dec"))
    ra_center, dec_center = np.radians(center_coords)
    cosine_l = np.cos(dec) * np.sin(ra - ra_center)
    cosine_m = np.sin(dec) * np.cos(dec_center) - np.cos(dec) * np.sin(dec_center) * np.cos(
        ra - ra_center
    )
    extents = 0.0
    if "MajorAxis" in skymodel.get_col_names():
        fwhm = np.radians(skymodel.get_col_values("MajorAxis", units="degree"))
        extents = 3 * fwhm / (2 * np.sqrt(2 * np.log(2)))
    half_widths = [float(np.max(np.abs(offsets) + extents)) for offsets in (cosine_l, cosine_m)]
    cosine_n = np.sin(dec) * np.sin(dec_center) + np.cos(dec) * np.cos(dec_center) * np.cos(
        ra - ra_center
    )

    max_frequency = 0.4  # cycles per pixel
    # The margin is at most this wide, as the w term only makes the cells smaller
    image_half_width = (
        max(half_widths) + MODEL_IMAGE_MARGIN_PIXELS * max_frequency / max_uv_wavelengths
    )
    cellsize = max_frequency / (max_uv_wavelengths + image_half_width * max_w_wavelengths)
    size = _model_image_size(half_widths, cellsize)
    sampled_uv_wavelengths = max_uv_wavelengths
    if imaging_cellsize is not None and _is_large_model_image(size, num_terms):
        limited_cellsize = math.radians(imaging_cellsize) / MODEL_IMAGE_IMAGING_OVERSAMPLING
        if limited_cellsize > cellsize:
            cellsize = limited_cellsize
            size = _model_image_size(half_widths, cellsize)
            image_half_width = max(half_widths) + MODEL_IMAGE_MARGIN_PIXELS * cellsize
            sampled_uv_wavelengths = max(
                0.0, max_frequency / cellsize - image_half_width * max_w_wavelengths
            )
            log.warning(
                "A calibration model image that samples baselines of up to %.0f "
                "wavelengths would be larger than %i pixels on a side or, with its %i "
                "spectral term(s), %.0f GB, so its cells are 1/%i of the imaging cells "
                "(%.3f arcsec) instead. The model is then correct only for baselines of up "
                "to about %.0f wavelengths",
                max_uv_wavelengths,
                MAX_MODEL_IMAGE_SIZE,
                num_terms,
                MAX_MODEL_IMAGE_BYTES / 1024.0**3,
                MODEL_IMAGE_IMAGING_OVERSAMPLING,
                math.degrees(cellsize) * 3600,
                sampled_uv_wavelengths,
            )
    # The facet region box is put on the image corners (see model_image_region_widths)
    corner_radius_squared = sum(((pixels + 1) * cellsize / 2) ** 2 for pixels in size)
    if np.min(cosine_n) <= 0 or corner_radius_squared >= 1:
        max_distance = math.degrees(float(np.max(np.arccos(np.clip(cosine_n, -1.0, 1.0)))))
        raise ValueError(
            "The calibration model image, which covers the sources of the sky model up to "
            f"{max_distance:.1f} degrees from the phase center and the extent of their "
            "Gaussians, would reach beyond the horizon of the SIN projection in which "
            "WSClean draws it. Remove the distant sources from the calibration sky model, "
            "or predict the calibration model from the sky model instead of from model "
            "images."
        )
    if _is_large_model_image(size, num_terms):
        image_bytes = _model_image_bytes(size, num_terms)
        log.warning(
            "The calibration model image is %i x %i pixels of %.3f arcsec, to sample "
            "baselines of up to %.0f wavelengths for sources up to %.2f degrees from its "
            "center, with %i spectral term(s) (%.1f GB). Drawing it needs about this much "
            "memory for each WSClean thread, and drawing and predicting it can take a lot "
            "of time",
            *size,
            math.degrees(cellsize) * 3600,
            sampled_uv_wavelengths,
            math.degrees(max(half_widths)),
            num_terms,
            image_bytes / 1024.0**3,
        )
    return math.degrees(cellsize), size


def _model_image_size(half_widths, cellsize):
    """Return the size in pixels of a model image of the given half-widths and cells."""
    # DP3 pads an image to a multiple of 4 pixels, and predicted a wrong model from the
    # even images that it padded (sizes of 2 modulo 4)
    return [
        4 * math.ceil((math.ceil(half_width / cellsize) + MODEL_IMAGE_MARGIN_PIXELS) / 2)
        for half_width in half_widths
    ]


def _model_image_bytes(size, num_terms):
    """Return the memory in bytes of all spectral terms of a model image."""
    # WSClean keeps every term for each thread that draws them, and DP3 reads them all
    return 4 * num_terms * size[0] * size[1]


def _is_large_model_image(size, num_terms):
    """Return whether a model image is reported as large."""
    return (
        max(size) > MAX_MODEL_IMAGE_SIZE
        or _model_image_bytes(size, num_terms) > MAX_MODEL_IMAGE_BYTES
    )


def model_image_frequency_bandwidth(observations):
    """
    Return the centre and width, as [frequency, bandwidth] in Hz, of the band of all
    channels of the observations, from the lower edge of the lowest to the upper edge of
    the highest

    Parameters
    ----------
    observations : list of Observation objects
        The observations
    """
    low = min(obs.startfreq - obs.channelwidth / 2 for obs in observations)
    high = max(obs.endfreq + obs.channelwidth / 2 for obs in observations)
    return [float(low + high) / 2, float(high - low)]


def model_image_spectral_terms(skymodel, frequency_bandwidth):
    """
    Return the number of spectral terms of the model images for DP3 image-based prediction

    WSClean draws the spectrum of each source as a polynomial in (f / f_c - 1) about the
    centre f_c of the band, which it writes as the frequency of the images and about
    which DP3 evaluates the polynomial at each channel. WSClean converts an ordinary
    polynomial spectrum (LogarithmicSI = false) to this polynomial exactly, so it needs
    only its own terms. It represents a logarithmic spectrum by the polynomial through
    the spectrum at as many frequencies, evenly spaced from the lower to the upper edge
    of the band, as the source has terms (all drawn terms, as the sources are padded
    with zeros: see ``_write_padded_skymodel``). Between them, the polynomial departs from
    the spectrum, the more so the wider the band. So a sky model with logarithmic
    spectra is drawn with at least the fewest terms for which this polynomial of a
    spectrum of spectral index ``LOGARITHMIC_SPECTRUM_INDEX`` stays within
    ``LOGARITHMIC_SPECTRUM_TOLERANCE`` of the spectrum across the band, but no more than
    ``MAX_SPECTRAL_TERMS``: 4 terms for 120-168 or 110-190 MHz, 6 for 30-80 MHz and 8
    across two octaves (within 0.06%). A wider band is drawn with 8 terms, with a
    warning, as for 15-90 MHz (within 0.4%) and 10-90 MHz (1.5%). A steeper spectrum
    departs further: for an index of -2 with these terms, by 0.9% for 30-80 MHz and
    1.6% across two octaves.

    Parameters
    ----------
    skymodel : LSMTool skymodel object
        The sky model
    frequency_bandwidth : [float, float]
        Central frequency and bandwidth of the model images in Hz
    """
    if "SpectralIndex" not in skymodel.get_col_names():
        return 1
    num_terms = skymodel.get_col_values("SpectralIndex").shape[1] + 1
    if num_terms == 1 or not np.any(_logarithmic_spectra(skymodel)):
        return num_terms
    if num_terms >= MAX_SPECTRAL_TERMS:
        return num_terms

    centre, bandwidth = (float(value) for value in frequency_bandwidth)
    for band_terms in range(num_terms, MAX_SPECTRAL_TERMS + 1):
        error = _logarithmic_spectrum_error(centre, bandwidth, band_terms)
        if error <= LOGARITHMIC_SPECTRUM_TOLERANCE:
            return band_terms
    log.warning(
        "The calibration model images are drawn with %i spectral terms, the most, which "
        "follow a logarithmic spectrum of spectral index %.1f to %.2f%% across the band of "
        "%.1f-%.1f MHz, rather than to %.2f%%. Steeper spectra are followed less closely",
        MAX_SPECTRAL_TERMS,
        LOGARITHMIC_SPECTRUM_INDEX,
        100 * error,
        (centre - bandwidth / 2) / 1e6,
        (centre + bandwidth / 2) / 1e6,
        100 * LOGARITHMIC_SPECTRUM_TOLERANCE,
    )
    return MAX_SPECTRAL_TERMS


def _logarithmic_spectrum_error(centre, bandwidth, num_terms):
    """Return the largest relative error across the band of the polynomial of
    ``num_terms`` terms that WSClean draws for a logarithmic spectrum of spectral index
    ``LOGARITHMIC_SPECTRUM_INDEX`` (see ``model_image_spectral_terms``)."""
    frequencies = centre + bandwidth * np.linspace(-0.5, 0.5, 101)
    spectrum = (frequencies / centre) ** LOGARITHMIC_SPECTRUM_INDEX
    samples = centre + bandwidth * np.linspace(-0.5, 0.5, num_terms)
    polynomial = np.polynomial.Polynomial.fit(
        samples / centre - 1, (samples / centre) ** LOGARITHMIC_SPECTRUM_INDEX, num_terms - 1
    )
    return float(np.max(np.abs(polynomial(frequencies / centre - 1) / spectrum - 1)))


def model_image_region_widths(size, cellsize):
    """
    Return the widths, as [RA, Dec] in degrees, of the facet region box that covers a
    model image

    WSClean draws the image in the SIN projection, in which its corners lie at
    direction cosines (l, m) = (+-x, +-y) from its center for half-widths x and y,
    whereas the box is made in the TAN projection (see ``read_facets``). The box
    corners are put on the image corners, at x / n and y / n in TAN, with n =
    sqrt(1 - x^2 - y^2). WSClean and DP3 join the facet vertices with straight lines
    in the image, so the facets cover the image up to its edges. As the center of an
    image of N pixels is pixel N / 2, counted from 0, the image reaches half a pixel
    further on one side, which the box covers on both.

    Parameters
    ----------
    size : [int, int]
        Size of the image as [RA, Dec] in pixels
    cellsize : float
        Size of an image cell (pixel) in degrees/pixel
    """
    half_widths = [math.radians((pixels + 1) * cellsize) / 2 for pixels in size]
    n = math.sqrt(1 - sum(half_width**2 for half_width in half_widths))
    return [2 * math.degrees(half_width / n) for half_width in half_widths]


def _run_make_region_file(
    image_predict: CalibrateImagePredictPayload,
) -> dict:
    make_ds9_region_from_skymodel(
        str(image_predict["skymodel"]),
        float(image_predict["ra_mid"]),
        float(image_predict["dec_mid"]),
        float(image_predict["facet_region_width_ra"]),
        float(image_predict["facet_region_width_dec"]),
        str(image_predict["facet_region_path"]),
        enclose_names=False,
    )
    return require_file(str(image_predict["facet_region_path"]), "Calibration region file")


def _run_draw_model(
    payload: CalibratePayload,
    image_predict: CalibrateImagePredictPayload,
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
) -> list[dict]:
    pipeline_working_dir = str(payload["pipeline_working_dir"])
    skymodel = _drawn_skymodel(payload, image_predict)
    options = _draw_model_options(payload, image_predict, skymodel)
    check_draw_model_threads(
        options.imsize, options.num_terms, "The calibration model image", DRAW_MODEL_REMEDY
    )
    command = build_draw_model_command(options)
    run_external_command(
        command,
        pipeline_working_dir,
        execution_config,
        shell_operation_cls=shell_operation_cls,
    )
    return [require_file(path, "Calibration model image") for path in image_predict["model_images"]]


def _draw_model_skymodel_path(payload: Mapping, image_predict: CalibrateImagePredictPayload) -> str:
    root = DRAW_MODEL_SKYMODEL.format(root=image_predict["model_image_root"])
    return os.path.join(str(payload["pipeline_working_dir"]), root)


def _drawn_skymodel(payload: Mapping, image_predict: CalibrateImagePredictPayload) -> str:
    """Return the copy of the sky model that ``write_draw_model_skymodel`` wrote."""
    skymodel = _draw_model_skymodel_path(payload, image_predict)
    return require_file(skymodel, "Calibration sky model to draw")["path"]


def _write_padded_skymodel(skymodel_file: str, num_terms: int, output_file: str) -> None:
    """Write a copy of a sky model in which every source has ``num_terms - 1`` spectral
    indices and an explicit ``LogarithmicSI`` value.

    WSClean's -draw-model reads spectral term k of each source for the image of term k,
    past the end of the list of a source with fewer terms, which gives arbitrary values.
    LSMTool writes only the spectral indices of each source, without the zeros that pad
    the shorter lists, and leaves out a list equal to the default of the FORMAT line,
    which WSClean does not read. So the zeros are written explicitly, without a default.
    WSClean also ignores the default of ``LogarithmicSI``, and reads every value but
    ``false`` as true, so each source is given ``true`` or ``false`` as DP3 reads its
    value (see ``_logarithmic_spectra``).
    """
    import lsmtool
    from astropy.table import Column

    skymodel = lsmtool.load(skymodel_file)
    if num_terms > 1:
        spectral_indices = skymodel.get_col_values("SpectralIndex")
        padded = np.zeros((spectral_indices.shape[0], num_terms - 1))
        padded[:, : spectral_indices.shape[1]] = spectral_indices
        skymodel.table.replace_column("SpectralIndex", Column(padded))
        skymodel.table.meta.pop("SpectralIndex", None)
    logarithmic = Column(np.where(_logarithmic_spectra(skymodel), "true", "false"))
    if "LogarithmicSI" in skymodel.table.colnames:
        skymodel.table.replace_column("LogarithmicSI", logarithmic)
    else:
        skymodel.table.add_column(logarithmic, name="LogarithmicSI")
    skymodel.table.meta.pop("LogarithmicSI", None)
    skymodel.write(output_file, clobber=True)


def _logarithmic_spectra(skymodel) -> np.ndarray:
    """Return whether the spectral indices of each source of a sky model are logarithmic,
    as DP3 reads its ``LogarithmicSI`` values.

    DP3 reads a value by its first character, in either case: t, y or 1 for true, and
    f, n or 0 for false. It reads a blank value as the default of the FORMAT line, or as
    true without one, and LSMTool fills blank values with that default when it loads the
    sky model.
    """
    default = skymodel.table.meta.get("LogarithmicSI")
    if "LogarithmicSI" not in skymodel.get_col_names():
        return np.full(len(skymodel), _logarithmic_value(default))
    values = np.ma.filled(np.ma.asarray(skymodel.get_col_values("LogarithmicSI")), "")
    return np.array([_logarithmic_value(value, default) for value in values], dtype=bool)


def _logarithmic_value(value, default=None) -> bool:
    """Return a ``LogarithmicSI`` value as DP3 reads it (see ``_logarithmic_spectra``)."""
    text = "" if value is None else str(value).strip().strip("'\"")
    if not text:
        return True if default is None else _logarithmic_value(default)
    first = text[0].lower()
    if first in "ty1":
        return True
    if first in "fn0":
        return False
    raise ValueError(f"LogarithmicSI value {value!r} is not a boolean value")


def _band_model_name(model_name: str, band_index: int, band_count: int) -> str:
    """Return the name of a band's model image, as WSClean's -channels-out reads it."""
    return model_name if band_count == 1 else f"{model_name}-{band_index:04d}"


def _image_predict_payload(payload: CalibratePayload) -> CalibrateImagePredictPayload:
    """Return the image-prediction payload or raise a clear contract error."""
    image_predict = payload.get("image_predict")
    if not isinstance(image_predict, Mapping):
        raise ValueError("Image-based prediction payload is missing")
    return image_predict


def _draw_model_options(
    payload: CalibratePayload,
    image_predict: CalibrateImagePredictPayload,
    skymodel: str,
) -> DrawModelOptions:
    return DrawModelOptions(
        skymodel=skymodel,
        num_terms=int(image_predict["num_spectral_terms"]),
        name=str(image_predict["model_image_root"]),
        ra_dec=list(image_predict["model_image_ra_dec"]),
        frequency_bandwidth=list(image_predict["model_image_frequency_bandwidth"]),
        cellsize_deg=image_predict["model_image_cellsize"],
        imsize=list(image_predict["model_image_imsize"]),
        num_threads=draw_model_threads(payload["max_threads"]),
    )


def _wsclean_draw_model_options(
    payload: CalibratePayload,
    image_predict: CalibrateImagePredictPayload,
    skymodel: str,
    *,
    model_root: str,
    frequency_bandwidth: list[object],
) -> DrawModelOptions:
    return DrawModelOptions(
        skymodel=skymodel,
        num_terms=1,
        name=model_root,
        ra_dec=list(image_predict["model_image_ra_dec"]),
        frequency_bandwidth=frequency_bandwidth,
        cellsize_deg=image_predict["model_image_cellsize"],
        imsize=list(image_predict["model_image_imsize"]),
        num_threads=draw_model_threads(payload["max_threads"]),
    )


def _patch_names_from_region(region_file: str) -> list[str]:
    """Return facet names from a DS9 region file in WSClean column order."""
    from lsmtool.facet import read_ds9_region_file

    facet_regions = read_ds9_region_file(region_file)
    patch_names = [facet.name for facet in facet_regions if facet.name]
    if not patch_names:
        raise ValueError(f"No named facets were found in {region_file}")
    return patch_names


def _patch_list_token(patch_names: list[str]) -> str:
    """Return patch names in the DP3 model-column list syntax."""
    return "[" + ",".join(str(name) for name in patch_names) + "]"


def _measurement_set_channel_frequencies(msin: str) -> list[float]:
    """Read channel centre frequencies from a Measurement Set."""
    import casacore.tables as pt

    with pt.table(f"{msin}::SPECTRAL_WINDOW", ack=False) as table:
        frequencies = table.getcol("CHAN_FREQ")
    if len(frequencies) == 0:
        raise ValueError(f"SPECTRAL_WINDOW has no CHAN_FREQ rows: {msin}")
    return [float(value) for value in frequencies[0]]


def _frequency_bands(
    frequencies: list[float],
    *,
    max_bandwidth_hz: float,
) -> list[dict[str, object]]:
    """Split channels into narrow WSClean model-image frequency bands.

    A single channel, whose width is not known here, is given the widest band, as
    WSClean fits a logarithmic spectrum across the band (see
    ``model_image_spectral_terms``).
    """
    if len(frequencies) == 1:
        return [{"frequency_bandwidth": [frequencies[0], max_bandwidth_hz]}]

    channel_widths = [
        abs(next_frequency - frequency)
        for frequency, next_frequency in zip(frequencies, frequencies[1:])
    ]
    channel_width = max(min(channel_widths), 1.0)
    total_bandwidth = abs(max(frequencies) - min(frequencies)) + channel_width
    band_count = min(len(frequencies), max(1, math.ceil(total_bandwidth / max_bandwidth_hz)))

    bands = []
    for start_channel, end_channel in _wsclean_channel_ranges(len(frequencies), band_count):
        band_frequencies = frequencies[start_channel:end_channel]
        bandwidth = abs(max(band_frequencies) - min(band_frequencies)) + channel_width
        bands.append(
            {
                "frequency_bandwidth": [
                    sum(band_frequencies) / len(band_frequencies),
                    bandwidth,
                ],
            }
        )
    return bands


def _wsclean_channel_ranges(channel_count: int, band_count: int) -> list[tuple[int, int]]:
    """Return the end-exclusive channel ranges of WSClean's ``-channels-out`` bands.

    WSClean starts band ``k`` of ``N`` at channel ``floor(k * n / N)`` for ``n``
    channels, so a model drawn for each of these ranges matches its band.
    """
    edges = [band * channel_count // band_count for band in range(band_count + 1)]
    return list(zip(edges, edges[1:]))


def _ensure_wsclean_model_fits(model_root: str) -> dict:
    """Expose WSClean's drawn term-0 model using the filename predict expects.

    With -apply-facet-beam, WSClean predicts from the true-sky model
    ``<name>-model-fpb.fits`` instead of ``<name>-model.fits``. The drawn model
    is a true-sky model, as the sky model fluxes are.
    """
    root = Path(model_root)
    term_model = root.with_name(f"{root.name}-term-0.fits")
    predict_model = root.with_name(f"{root.name}-model-fpb.fits")
    require_file(str(term_model), "WSClean predict model image")

    if predict_model.exists() or predict_model.is_symlink():
        predict_model.unlink()
    try:
        predict_model.symlink_to(term_model.name)
    except OSError:
        shutil.copyfile(term_model, predict_model)
    return require_file(str(predict_model), "WSClean predict model image link")
