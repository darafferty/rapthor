"""Real fpack checks for parallel image compression and restarts."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.image.outputs import compress_image_records
from rapthor.lib.records import file_record

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(shutil.which("fpack") is None, reason="fpack is not available"),
]


def test_compression_restart_replaces_a_stopped_output(tmp_path):
    images = [tmp_path / "sector_1-MFS-I-image.fits", tmp_path / "sector_1-MFS-I-model-pb.fits"]
    for image in images:
        fits.PrimaryHDU(np.random.default_rng(1).random((64, 64), dtype=np.float32)).writeto(image)
    # A previous attempt left a stale compressed image and an unfinished one.
    (tmp_path / "sector_1-MFS-I-image.fits.fz").write_bytes(b"SIMPLE")
    partial = tmp_path / ".sector_1-MFS-I-model-pb.fits.fz.partial"
    partial.write_bytes(b"SIMPLE")

    def compress(max_threads):
        return compress_image_records(
            [file_record(images[0])],
            [file_record(images[1])],
            str(tmp_path),
            ExecutionConfig(task_runner="sync"),
            max_threads=max_threads,
        )

    records = compress(max_threads=2)
    assert not partial.exists()
    assert records == (
        [file_record(f"{images[0]}.fz")],
        [file_record(f"{images[1]}.fz")],
    )
    for image in images:
        with fits.open(f"{image}.fz") as compressed, fits.open(image) as original:
            assert compressed[1].data.shape == original[0].data.shape
            # Only the model image is compressed without loss
            exact = np.array_equal(compressed[1].data, original[0].data)
            assert exact is image.name.endswith("model-pb.fits")

    # A single-threaded restart must also recompress the images.
    new_model = np.ones((64, 64), dtype=np.float32)
    fits.PrimaryHDU(new_model).writeto(images[1], overwrite=True)
    assert compress(max_threads=1) == records
    with fits.open(f"{images[1]}.fz") as compressed:
        np.testing.assert_array_equal(compressed[1].data, new_model)


def test_parallel_compression_logs_each_image_without_gnu_time(tmp_path, monkeypatch):
    monkeypatch.setattr("rapthor.execution.shell._gnu_time_path", lambda: None)
    work = tmp_path / "pipelines" / "image_1"
    work.mkdir(parents=True)
    images = [work / "image.fits", work / "image-pb.fits"]
    for image in images:
        fits.PrimaryHDU(np.ones((64, 64), dtype=np.float32)).writeto(image)

    compress_image_records(
        [file_record(image) for image in images],
        [],
        str(work),
        ExecutionConfig(task_runner="sync"),
        max_threads=2,
    )

    commands = (tmp_path / "logs" / "commands.jsonl").read_text().splitlines()
    assert len(commands) == 2
    for line in commands:
        record = json.loads(line)
        output = Path(record["output_log"]).read_text()
        assert output.count("Command:") == 1
        assert record["command_string"] in output
        assert "Exit status: 0" in output
        assert record["duration_seconds"] >= 0
        assert "resource_metrics" not in record["profile"]
