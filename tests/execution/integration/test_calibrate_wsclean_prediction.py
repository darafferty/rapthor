"""Real DP3 and WSClean checks of the data that WSClean predicts calibration models into."""

import shutil
import subprocess

import casacore.tables as pt
import numpy as np
import pytest

from rapthor.execution.calibrate.prediction import copy_wsclean_predict_chunk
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
