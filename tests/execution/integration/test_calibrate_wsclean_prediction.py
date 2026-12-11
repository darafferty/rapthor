"""Real DP3 and WSClean checks of the data that WSClean predicts calibration models into."""

import math
import shutil
import subprocess

import casacore.tables as pt
import lsmtool
import numpy as np
import pytest

from rapthor.execution.calibrate.prediction import (
    _wsclean_channel_ranges,
    copy_wsclean_predict_chunk,
    draw_wsclean_predict_model,
    make_predict_region_file,
    plan_wsclean_predict_models,
    prepare_wsclean_predict_chunk,
    wsclean_predict_facet_info,
)
from rapthor.execution.config import ExecutionConfig
from rapthor.lib import miscellaneous as misc
from tests.execution.conftest import requires_dp3

pytestmark = [pytest.mark.integration, requires_dp3]


def test_copied_chunk_holds_the_chunk_rows_of_the_solve_data_column(
    test_ms, test_ms_info, tmp_path
):
    """The copy holds the rows that the solve would read, with the column it would read
    as DATA, so WSClean predicts only those rows and reads the beam applied to them."""
    msin = (tmp_path / "input.ms").as_posix()
    shutil.copytree(test_ms, msin)
    # Write the data, with the element beam applied, to another column, as LINC can
    subprocess.run(
        [
            "DP3",
            f"msin={msin}",
            "msout=.",
            "msout.datacolumn=CORRECTED_DATA",
            "steps=[applybeam]",
            "applybeam.beammode=element",
        ],
        check=True,
        capture_output=True,
    )
    times = test_ms_info["times"]
    interval = times[1] - times[0]
    chunk = {
        "msin": msin,
        # Times 2 to 4 of the 6, starting just before the first, as Observation does
        "starttime": misc.convert_mjd2mvt(times[1] - interval / 100),
        "ntimes": 3,
    }
    payload = {"pipeline_working_dir": tmp_path.as_posix(), "data_colname": "CORRECTED_DATA"}

    copied = copy_wsclean_predict_chunk(payload, chunk, 0, ExecutionConfig(task_runner="sync"))

    with (
        pt.table(msin, ack=False) as source,
        pt.table(copied["msin"], ack=False) as copy,
    ):
        selection = source.query(f"TIME >= {times[1]} && TIME <= {times[3]}")
        assert copy.nrows() == selection.nrows() > 0
        for column, source_column in [
            ("DATA", "CORRECTED_DATA"),
            ("FLAG", "FLAG"),
            ("WEIGHT_SPECTRUM", "WEIGHT_SPECTRUM"),
            ("UVW", "UVW"),
            ("TIME", "TIME"),
            ("ANTENNA1", "ANTENNA1"),
            ("ANTENNA2", "ANTENNA2"),
        ]:
            np.testing.assert_array_equal(copy.getcol(column), selection.getcol(source_column))
        source_keywords = source.getcolkeywords("CORRECTED_DATA")
        copy_keywords = copy.getcolkeywords("DATA")
    assert source_keywords["LOFAR_APPLIED_BEAM_MODE"] == "Element"
    assert copy_keywords["LOFAR_APPLIED_BEAM_MODE"] == "Element"
    for angle in ("m0", "m1"):
        assert copy_keywords["LOFAR_APPLIED_BEAM_DIR"][angle]["value"] == pytest.approx(
            source_keywords["LOFAR_APPLIED_BEAM_DIR"][angle]["value"]
        )


@pytest.mark.skipif(shutil.which("wsclean") is None, reason="WSClean is not available")
def test_full_band_prediction_reusing_reordered_data_matches_prediction_per_band(
    test_ms, test_ms_info, tmp_path
):
    """One prediction per facet over the whole band, reusing the data reordered for the
    first facet, gives the model of one prediction per facet and band without
    reordering. The 8 channels are split into 3 bands, which WSClean's -channels-out
    starts at channels 0, 2 and 5."""
    ra, dec = (math.degrees(test_ms_info[key]) for key in ("ra", "dec"))
    skymodel = tmp_path / "calibration.skymodel"
    lines = [
        "FORMAT = Name, Type, Patch, Ra, Dec, I, ReferenceFrequency='134e6'",
        "",
    ]
    for patch, offset in [("centre", 0.0), ("north", 0.5), ("east", -0.4)]:
        source_ra, source_dec = lsmtool.utils.format_coordinates(
            ra + (offset if patch == "east" else 0.0) / math.cos(math.radians(dec)),
            dec + (offset if patch == "north" else 0.0),
        )
        lines.append(f" , , {patch}, {source_ra}, {source_dec}")
        lines.append(f"{patch}_src, POINT, {patch}, {source_ra}, {source_dec}, 1.0, ")
    skymodel.write_text("\n".join(lines) + "\n")
    payload = {
        "pipeline_working_dir": tmp_path.as_posix(),
        "data_colname": "DATA",
        "max_threads": 2,
        "correctfreqsmearing": False,
        "correcttimesmearing": False,
        "image_predict": {
            "skymodel": skymodel.as_posix(),
            "model_image_ra_dec": list(lsmtool.utils.format_coordinates(ra, dec)),
            "model_image_imsize": [512, 512],
            "model_image_cellsize": 9 / 3600,
            "model_image_frequency_bandwidth": [134e6, 1e6],
            "max_predict_bandwidth_hz": 75e3,
            "predict_beam_interval_s": 120.0,
            "ra_mid": ra,
            "dec_mid": dec,
            "facet_region_width_ra": 2.0,
            "facet_region_width_dec": 2.0,
            "facet_region_file": "facets.reg",
            "facet_region_path": (tmp_path / "facets.reg").as_posix(),
        },
        "chunks": [{"msin": test_ms, "starttime": test_ms_info["starttime"], "ntimes": 0}],
    }
    config = ExecutionConfig(task_runner="sync")
    facet_info = wsclean_predict_facet_info(make_predict_region_file(payload))
    [model] = plan_wsclean_predict_models(payload)
    channel_ranges = _wsclean_channel_ranges(8, len(model["bands"]))
    assert channel_ranges == [(0, 2), (2, 5), (5, 8)]
    for band_index in range(len(model["bands"])):
        draw_wsclean_predict_model(payload, model, band_index, config)
    full_band = copy_wsclean_predict_chunk(payload, payload["chunks"][0], 0, config)
    per_band = copy_wsclean_predict_chunk(payload, payload["chunks"][0], 1, config)

    prepare_wsclean_predict_chunk(payload, full_band, 0, facet_info, model, config)
    for band_index, channel_range in enumerate(channel_ranges):
        for patch in facet_info["patch_names"]:
            subprocess.run(
                [
                    "wsclean",
                    "-j",
                    "2",
                    "-predict",
                    "-facet-regions",
                    payload["image_predict"]["facet_region_path"],
                    "-apply-facet-beam",
                    "-facet-beam-update",
                    "120",
                    "-model-column",
                    patch,
                    "-select-facets",
                    patch,
                    "-name",
                    f"{model['name']}-{band_index:04d}",
                    "-channel-range",
                    *[str(channel) for channel in channel_range],
                    "-no-reorder",
                    per_band["msin"],
                ],
                cwd=tmp_path,
                check=True,
                capture_output=True,
            )

    with (
        pt.table(full_band["msin"], ack=False) as full_band_table,
        pt.table(per_band["msin"], ack=False) as per_band_table,
    ):
        for patch in facet_info["patch_names"]:
            model_data = full_band_table.getcol(patch)
            assert np.abs(model_data).min() > 0
            np.testing.assert_array_equal(model_data, per_band_table.getcol(patch))
    assert not list(tmp_path.glob("*_tmp"))
