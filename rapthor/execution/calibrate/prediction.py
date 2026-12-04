"""Image-based prediction preparation for calibration execution."""

import math
import os
import shutil
from pathlib import Path
from typing import Mapping

import numpy as np

from rapthor.execution.calibrate.collection import adjust_h5parm_sources
from rapthor.execution.calibrate.commands import (
    CopyChunkOptions,
    DrawModelOptions,
    WscleanPredictOptions,
    build_copy_chunk_command,
    build_draw_model_command,
    build_wsclean_predict_command,
)
from rapthor.execution.calibrate.payloads import CalibrateImagePredictPayload, CalibratePayload
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.outputs import require_directory, require_file
from rapthor.execution.regions import make_ds9_region_from_skymodel
from rapthor.execution.scratch import task_temporary_directory, temporary_environment
from rapthor.execution.shell import run_external_command
from rapthor.lib.records import file_record

WSCLEAN_MODEL_STORAGE_MANAGER = "default"
WSCLEAN_PREDICT_MODEL_ROOT = "wsclean_predict_model_{model}"
WSCLEAN_PREDICT_CHUNK_MS = "wsclean_predict_chunk_{chunk}.ms"


def prediction_intermediate_paths(payload: Mapping) -> list:
    """List the prediction products owned by this calibration workflow."""
    image_predict = payload.get("image_predict")
    if not image_predict or not (
        payload.get("image_based_predict") or payload.get("wsclean_predict")
    ):
        return []
    paths = [image_predict["facet_region_path"]]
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


def draw_predict_model_images(
    payload: CalibratePayload,
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
) -> list[dict]:
    """Draw model images for DP3 image-based calibration prediction."""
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
        frequencies = tuple(_measurement_set_channel_frequencies(str(chunk["msin"])))
        if frequencies not in models:
            name = WSCLEAN_PREDICT_MODEL_ROOT.format(model=len(models) + 1)
            models[frequencies] = {
                "name": os.path.join(str(payload["pipeline_working_dir"]), name),
                "bands": _frequency_bands(
                    list(frequencies),
                    list(image_predict["model_image_frequency_bandwidth"]),
                    max_bandwidth_hz=max_bandwidth_hz,
                ),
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
    """Draw the model image of one band of a planned WSClean model."""
    image_predict = _image_predict_payload(payload)
    bands = list(model["bands"])
    model_root = _band_model_name(str(model["name"]), band_index, len(bands))
    command = build_draw_model_command(
        _wsclean_draw_model_options(
            payload,
            image_predict,
            model_root=model_root,
            frequency_bandwidth=list(bands[band_index]["frequency_bandwidth"]),
        )
    )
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
    """Predict the WSClean model columns into the copied MS of one chunk.

    The model images of all bands of ``model`` must have been drawn.
    """
    _run_wsclean_predict_for_chunk(
        payload,
        _image_predict_payload(payload),
        chunk,
        chunk_index,
        [str(name) for name in facet_info["patch_names"]],
        model,
        execution_config,
        shell_operation_cls=shell_operation_cls,
    )
    return dict(chunk)


def adjust_prediction_normalization_h5parm(payload: CalibratePayload) -> str:
    """Adjust a normalization h5parm to the prediction source coordinates."""
    normalize_h5parm = payload.get("normalize_h5parm")
    if not normalize_h5parm:
        raise ValueError("normalize_h5parm is required for normalization adjustment")
    normalize_record = adjust_h5parm_sources(
        file_record(str(normalize_h5parm)),
        payload,
        "Adjusted normalization h5parm",
    )
    return str(normalize_record["path"])


def covering_image_size(skymodel, center_coords, cellsize):
    """
    Return the size in pixels, as [RA, Dec], of an image that covers all of the sources
    of a sky model

    WSClean draws each source at the pixel nearest to its direction cosines from the
    image center (in the SIN projection), so a pixel is kept on each side of the
    farthest source (or Gaussian extent) along each axis.

    Parameters
    ----------
    skymodel : LSMTool skymodel object
        The sky model
    center_coords : [float, float]
        The RA and Dec of the image center in degrees
    cellsize : float
        The size of an image cell (pixel) in degrees/pixel
    """
    ra = np.radians(skymodel.getColValues("RA"))
    dec = np.radians(skymodel.getColValues("Dec"))
    ra_center, dec_center = np.radians(center_coords)
    cosine_l = np.cos(dec) * np.sin(ra - ra_center)
    cosine_m = np.sin(dec) * np.cos(dec_center) - np.cos(dec) * np.sin(dec_center) * np.cos(
        ra - ra_center
    )
    # WSClean also draws Gaussian sources over the pixels around them, so cover them to
    # three standard deviations of their major axes
    extents = 0.0
    if "MajorAxis" in skymodel.getColNames():
        fwhm = np.radians(skymodel.getColValues("MajorAxis", units="degree"))
        extents = 3 * fwhm / (2 * np.sqrt(2 * np.log(2)))
    return [
        2 * (int(np.ceil(np.max(np.abs(offsets) + extents) / np.radians(cellsize))) + 1)
        for offsets in (cosine_l, cosine_m)
    ]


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
    command = build_draw_model_command(_draw_model_options(payload, image_predict))
    run_external_command(
        command,
        pipeline_working_dir,
        execution_config,
        shell_operation_cls=shell_operation_cls,
    )
    return [require_file(path, "Calibration model image") for path in image_predict["model_images"]]


def _run_wsclean_predict_for_chunk(
    payload: CalibratePayload,
    image_predict: CalibrateImagePredictPayload,
    chunk: Mapping[str, object],
    chunk_index: int,
    patch_names: list[str],
    model: Mapping[str, object],
    execution_config: ExecutionConfig,
    shell_operation_cls=None,
) -> None:
    """Predict the facets of each model band into a copied MS."""
    pipeline_dir = str(payload["pipeline_working_dir"])
    copied_msin = str(chunk["msin"])
    bands = list(model["bands"])
    time_frequency_smearing = bool(
        payload.get("correctfreqsmearing") or payload.get("correcttimesmearing")
    )

    for frequency_index, band in enumerate(bands):
        model_root = _band_model_name(str(model["name"]), frequency_index, len(bands))
        for patch_name in patch_names:
            with task_temporary_directory(
                execution_config,
                name=f"wsclean-predict-{chunk_index + 1}-{frequency_index + 1}-{patch_name}",
            ) as temp_dir:
                predict_command = build_wsclean_predict_command(
                    WscleanPredictOptions(
                        msin=copied_msin,
                        region_file=str(image_predict["facet_region_path"]),
                        model_column=str(patch_name),
                        facet=str(patch_name),
                        model_root=model_root,
                        channel_range=tuple(band["channel_range"]),
                        model_storage_manager=WSCLEAN_MODEL_STORAGE_MANAGER,
                        num_threads=int(payload["max_threads"]),
                        beam_interval_s=float(image_predict["predict_beam_interval_s"]),
                        apply_time_frequency_smearing=time_frequency_smearing,
                        temp_dir=temp_dir,
                    )
                )
                run_external_command(
                    predict_command,
                    pipeline_dir,
                    execution_config,
                    shell_operation_cls=shell_operation_cls,
                    environment=temporary_environment(temp_dir) if temp_dir is not None else None,
                )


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
) -> DrawModelOptions:
    return DrawModelOptions(
        skymodel=str(image_predict["skymodel"]),
        num_terms=int(image_predict["num_spectral_terms"]),
        name=str(image_predict["model_image_root"]),
        ra_dec=list(image_predict["model_image_ra_dec"]),
        frequency_bandwidth=list(image_predict["model_image_frequency_bandwidth"]),
        cellsize_deg=image_predict["model_image_cellsize"],
        imsize=list(image_predict["model_image_imsize"]),
        num_threads=int(payload["max_threads"]),
    )


def _wsclean_draw_model_options(
    payload: CalibratePayload,
    image_predict: CalibrateImagePredictPayload,
    *,
    model_root: str,
    frequency_bandwidth: list[object],
) -> DrawModelOptions:
    return DrawModelOptions(
        skymodel=str(image_predict["skymodel"]),
        num_terms=1,
        name=model_root,
        ra_dec=list(image_predict["model_image_ra_dec"]),
        frequency_bandwidth=frequency_bandwidth,
        cellsize_deg=image_predict["model_image_cellsize"],
        imsize=list(image_predict["model_image_imsize"]),
        num_threads=int(payload["max_threads"]),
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
    fallback_frequency_bandwidth: list[object],
    *,
    max_bandwidth_hz: float,
) -> list[dict[str, object]]:
    """Split channels into narrow WSClean model-image frequency bands."""
    if len(frequencies) == 1:
        return [
            {
                "frequency_bandwidth": [frequencies[0], float(fallback_frequency_bandwidth[1])],
                "channel_range": [0, 1],
            }
        ]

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
                "channel_range": [start_channel, end_channel],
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
