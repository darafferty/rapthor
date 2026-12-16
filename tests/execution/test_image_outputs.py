import shlex
import threading
from pathlib import Path

import pytest

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.image.outputs import compress_image_records, mfs_extra_image_patterns
from rapthor.execution.outputs import (
    file_records_for_required_patterns,
    first_existing_file,
    optional_first_existing_file,
    require_directory,
    require_file,
)
from rapthor.execution.shell import ShellCommandError
from rapthor.lib.records import directory_record, file_record


def test_output_helpers_require_expected_paths(tmp_path):
    image = tmp_path / "sector_1-MFS-I-image.fits"
    image.write_text("image")
    ms = tmp_path / "sector_1_concat.ms"
    ms.mkdir()

    assert require_file(str(image), "image") == file_record(image)
    assert require_directory(str(ms), "measurement set") == directory_record(ms)

    with pytest.raises(FileNotFoundError, match="missing image"):
        require_file(str(tmp_path / "missing.fits"), "missing image")
    with pytest.raises(FileNotFoundError, match="missing directory"):
        require_directory(str(tmp_path / "missing.ms"), "missing directory")


def test_output_helpers_find_matching_files_in_sorted_order(tmp_path):
    second = tmp_path / "sector_1-MFS-U-image.fits"
    first = tmp_path / "sector_1-MFS-Q-image.fits"
    second.write_text("image")
    first.write_text("image")
    patterns = [str(tmp_path / "sector_1-MFS-[QUV]-image.fits")]

    assert first_existing_file(patterns, "extra image") == file_record(first)
    assert file_records_for_required_patterns(patterns, "extra image") == [
        file_record(first),
        file_record(second),
    ]
    assert optional_first_existing_file([str(tmp_path / "missing-*.fits")]) is None


def test_mfs_extra_image_patterns_include_compressed_suffix(tmp_path):
    patterns = [
        Path(pattern).name
        for pattern in mfs_extra_image_patterns("sector_1", str(tmp_path), compressed=True)
    ]

    assert "sector_1-MFS-[QUV]-image.fits.fz" in patterns
    assert "sector_1-MFS-*dirty.fits.fz" in patterns


def test_compression_limits_workers_and_keeps_image_order(tmp_path, monkeypatch):
    names = ["image", "image-pb", "residual", "model-pb"]
    images = [tmp_path / f"sector_1-MFS-I-{name}.fits" for name in names]
    workers = []
    extra_started = threading.Event()

    def fake_fpack(command, *args, **kwargs):
        workers.append(threading.get_ident())
        # The second image must finish before the first, freeing a worker for the third.
        if command[-1] == str(images[0]):
            assert extra_started.wait(timeout=10)
        elif command[-1] == str(images[2]):
            extra_started.set()
        Path(command[command.index("-O") + 1]).write_text("compressed")

    monkeypatch.setattr("rapthor.execution.outputs.run_external_command", fake_fpack)

    records = compress_image_records(
        [file_record(image) for image in images[:2]],
        [file_record(image) for image in images[2:]],
        str(tmp_path),
        ExecutionConfig(task_runner="sync"),
        max_threads=2,
    )

    assert len(set(workers)) == 2
    assert records == (
        [file_record(f"{image}.fz") for image in images[:2]],
        [file_record(f"{image}.fz") for image in images[2:]],
    )


def test_failed_compression_keeps_inputs_and_only_publishes_complete_images(tmp_path):
    images = [tmp_path / "image.fits", tmp_path / "image-pb.fits"]
    for image in images:
        image.write_text("original")
    scratch = tmp_path / "scratch"
    started = threading.Barrier(2, timeout=10)

    class FailingFpack:
        def __init__(self, commands, env, **kwargs):
            self.command = shlex.split(commands[-1])
            self.scratch = Path(env["TMPDIR"])

        def run(self):
            (self.scratch / "temp").touch(exist_ok=False)
            started.wait()
            output = Path(self.command[self.command.index("-O") + 1])
            if self.command[-1] == str(images[0]):
                output.write_text("partial")
                raise ShellCommandError("fpack failed", 1)
            output.write_text("complete")

    with pytest.raises(ShellCommandError, match="fpack failed"):
        compress_image_records(
            [file_record(image) for image in images],
            [],
            str(tmp_path),
            ExecutionConfig(task_runner="sync", local_scratch_dir=str(scratch)),
            shell_operation_cls=FailingFpack,
            max_threads=2,
        )

    assert all(image.read_text() == "original" for image in images)
    assert not (tmp_path / "image.fits.fz").exists()
    assert (tmp_path / "image-pb.fits.fz").read_text() == "complete"
    assert not list(scratch.iterdir())
