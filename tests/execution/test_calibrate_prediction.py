import os
import shlex
from pathlib import Path

import lsmtool
import pytest

import rapthor.execution.calibrate.prediction as calibrate_prediction
from rapthor.execution.config import ExecutionConfig


@pytest.mark.parametrize(
    ("frequencies", "fallback_bandwidth", "max_bandwidth", "expected_bands"),
    [
        pytest.param(
            [150_000_000.0],
            1_000_000.0,
            2_000_000.0,
            [[150_000_000.0, 1_000_000.0]],
            id="single-channel",
        ),
        pytest.param(
            [100.0, 110.0, 120.0, 130.0],
            40.0,
            20.0,
            [[105.0, 20.0], [125.0, 20.0]],
            id="exact-division",
        ),
        # Channels 0-1, 2-4 and 5-7, as WSClean's -channels-out 3 splits them
        pytest.param(
            [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0],
            80.0,
            30.0,
            [[105.0, 20.0], [130.0, 30.0], [160.0, 30.0]],
            id="uneven-division",
        ),
        # WSClean splits the channels in order of frequency, whatever their order
        pytest.param(
            [170.0, 160.0, 150.0, 140.0, 130.0, 120.0, 110.0, 100.0],
            80.0,
            30.0,
            [[105.0, 20.0], [130.0, 30.0], [160.0, 30.0]],
            id="descending-frequencies",
        ),
    ],
)
def test_wsclean_prediction_bands_match_wsclean_output_channels(
    monkeypatch,
    tmp_path,
    frequencies,
    fallback_bandwidth,
    max_bandwidth,
    expected_bands,
):
    """Each band is drawn at the centre and width of the channels that WSClean gives it."""
    monkeypatch.setattr(
        calibrate_prediction,
        "_measurement_set_channel_frequencies",
        lambda _msin: frequencies,
    )
    payload = _wsclean_payload(tmp_path, ["input.ms"])
    payload["image_predict"]["model_image_frequency_bandwidth"] = [
        frequencies[0],
        fallback_bandwidth,
    ]
    payload["image_predict"]["max_predict_bandwidth_hz"] = max_bandwidth

    [model] = calibrate_prediction.plan_wsclean_predict_models(payload)

    assert [band["frequency_bandwidth"] for band in model["bands"]] == expected_bands


def test_wsclean_prediction_models_are_planned_once_per_set_of_channels(monkeypatch, tmp_path):
    """Chunks with the same channels share the model images of their bands."""
    channels = {
        "epoch_1_part_1.ms": [100.0, 110.0],
        "epoch_1_part_2.ms": [100.0, 110.0],
        "epoch_2.ms": [200.0, 210.0, 220.0, 230.0],
    }
    monkeypatch.setattr(
        calibrate_prediction, "_measurement_set_channel_frequencies", channels.__getitem__
    )
    payload = _wsclean_payload(tmp_path, ["epoch_1_part_1.ms", "epoch_2.ms", "epoch_1_part_2.ms"])
    payload["image_predict"]["max_predict_bandwidth_hz"] = 25.0

    models = calibrate_prediction.plan_wsclean_predict_models(payload)

    assert [(model["name"], len(model["bands"]), model["chunks"]) for model in models] == [
        (str(tmp_path / "wsclean_predict_model_1"), 1, [0, 2]),
        (str(tmp_path / "wsclean_predict_model_2"), 2, [1]),
    ]


@pytest.mark.parametrize(
    ("band_count", "expected_name"),
    [(1, "wsclean_predict_model_1"), (3, "wsclean_predict_model_1-0002")],
    ids=["single-band", "several-bands"],
)
def test_draw_wsclean_predict_model_names_the_band_image_as_wsclean_reads_it(
    tmp_path, band_count, expected_name
):
    """WSClean's -channels-out N reads <name>-NNNN-model-fpb.fits, and <name>-model-fpb.fits
    for a single band."""
    commands = []

    class RecordingShellOperation:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run(self):
            command = shlex.split(self.kwargs["commands"][-1])
            commands.append(command)
            Path(f"{command[command.index('-name') + 1]}-term-0.fits").write_text("model")

    payload = _wsclean_payload(tmp_path, ["input.ms"])
    model = {
        "name": str(tmp_path / "wsclean_predict_model_1"),
        "bands": [{"frequency_bandwidth": [100.0 + 10 * band, 10.0]} for band in range(band_count)],
        "chunks": [0],
    }

    record = calibrate_prediction.draw_wsclean_predict_model(
        payload,
        model,
        band_count - 1,
        ExecutionConfig(),
        shell_operation_cls=RecordingShellOperation,
    )

    [command] = commands
    assert command[command.index("-name") + 1] == str(tmp_path / expected_name)
    assert command[command.index("-draw-frequencies") + 1 :][:2] == [
        str(100.0 + 10 * (band_count - 1)),
        "10.0",
    ]
    assert record["path"] == str(tmp_path / f"{expected_name}-model-fpb.fits")
    assert Path(record["path"]).read_text() == "model"


def _wsclean_payload(workdir, msins):
    return {
        "pipeline_working_dir": str(workdir),
        "max_threads": 1,
        "chunks": [{"msin": msin} for msin in msins],
        "image_predict": {
            "skymodel": "model.txt",
            "facet_region_path": "facets.reg",
            "model_image_ra_dec": ["12:00:00.0", "+45.00.00.0"],
            "model_image_frequency_bandwidth": [150_000_000.0, 1_000_000.0],
            "max_predict_bandwidth_hz": 2_000_000.0,
            "predict_beam_interval_s": 120.0,
            "model_image_cellsize": 0.001,
            "model_image_imsize": [16, 16],
        },
    }


@pytest.mark.parametrize(
    ("channel_count", "band_count", "expected_ranges"),
    [
        pytest.param(8, 3, [(0, 2), (2, 5), (5, 8)], id="8-channels-3-bands"),
        pytest.param(10, 3, [(0, 3), (3, 6), (6, 10)], id="10-channels-3-bands"),
        pytest.param(9, 4, [(0, 2), (2, 4), (4, 6), (6, 9)], id="9-channels-4-bands"),
        pytest.param(1, 1, [(0, 1)], id="single-channel"),
    ],
)
def test_wsclean_channel_ranges_match_wsclean_output_channels(
    channel_count, band_count, expected_ranges
):
    """WSClean's -channels-out puts band k of N at channel floor(k * n / N)."""
    assert (
        calibrate_prediction._wsclean_channel_ranges(channel_count, band_count) == expected_ranges
    )


def test_copy_wsclean_predict_chunk_copies_the_chunk_rows_of_the_solve_data_column(tmp_path):
    commands = []

    class RecordingShellOperation:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run(self):
            command = shlex.split(self.kwargs["commands"][-1])
            commands.append(command)
            Path(command[-2].removeprefix("msout=")).mkdir()

    payload = {"pipeline_working_dir": str(tmp_path), "data_colname": "CORRECTED_DATA"}
    chunk = {"msin": "/data/obs.ms", "starttime": "01Jan2026/00:10:00.0", "ntimes": 12}

    copied = calibrate_prediction.copy_wsclean_predict_chunk(
        payload, chunk, 1, ExecutionConfig(), shell_operation_cls=RecordingShellOperation
    )

    chunk_ms = str(tmp_path / "wsclean_predict_chunk_2.ms")
    assert commands == [
        [
            "DP3",
            "msin=/data/obs.ms",
            "msin.datacolumn=CORRECTED_DATA",
            "msin.starttime=01Jan2026/00:10:00.0",
            "msin.ntimes=12",
            "steps=[]",
            f"msout={chunk_ms}",
            "msout.overwrite=True",
        ]
    ]
    # The solves read the whole copy
    assert copied == {"msin": chunk_ms, "ntimes": 0}


@pytest.mark.parametrize(
    "scratch_option, keep_temporary_files",
    [("local_scratch_dir", False), ("local_scratch_dir", True), (None, False)],
)
@pytest.mark.parametrize("fail_prediction", [False, True])
def test_wsclean_prediction_reuses_the_reordered_data_in_one_owned_scratch_directory(
    tmp_path, scratch_option, keep_temporary_files, fail_prediction
):
    """The facets of a chunk share the data reordered for the first facet, kept in one
    temporary directory of the worker, which is removed also when a prediction fails.
    Without local scratch, the directory is in the pipeline working directory."""
    workdir = tmp_path / "working"
    workdir.mkdir()
    input_ms = tmp_path / "input.ms"
    input_ms.mkdir()
    scratch = tmp_path / "local-scratch"
    scratch.mkdir()
    unrelated_file = scratch / "another-job.txt"
    unrelated_file.write_text("preserve")
    inherited_tmpdir = os.environ.get("TMPDIR")
    commands = []

    class RecordingShellOperation:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run(self):
            command = shlex.split(self.kwargs["commands"][-1])
            commands.append(command)
            temp_dir = Path(command[command.index("-temp-dir") + 1])
            assert temp_dir.is_dir()
            for variable in ("TMPDIR", "TMP", "TEMP"):
                assert self.kwargs["env"][variable] == str(temp_dir)
            if "-reuse-reordered" in command:
                assert (temp_dir / "reordered-data").read_text() == "temporary"
            else:
                (temp_dir / "reordered-data").write_text("temporary")
            if fail_prediction and "-reuse-reordered" in command:
                raise RuntimeError("predict failed")

    config_kwargs = {"keep_temporary_files": keep_temporary_files}
    if scratch_option is not None:
        config_kwargs[scratch_option] = str(scratch)
    config = ExecutionConfig(**config_kwargs)
    payload = _wsclean_payload(workdir, [str(input_ms)])
    model = {
        "name": str(workdir / "wsclean_predict_model_1"),
        "bands": [{"frequency_bandwidth": [150_000_000.0, 1_000_000.0]}],
        "chunks": [0],
    }

    def predict():
        return calibrate_prediction.prepare_wsclean_predict_chunk(
            payload,
            {"msin": str(input_ms)},
            0,
            {"patch_names": ["patch1", "patch2", "patch3"]},
            model,
            config,
            shell_operation_cls=RecordingShellOperation,
        )

    if fail_prediction:
        with pytest.raises(RuntimeError, match="predict failed"):
            predict()
    else:
        assert predict() == {"msin": str(input_ms)}
        assert [
            ("-save-reordered" in command, "-reuse-reordered" in command) for command in commands
        ] == [(True, False), (True, True), (False, True)]
    [temp_dir] = {Path(command[command.index("-temp-dir") + 1]) for command in commands}
    if scratch_option is None:
        assert temp_dir == workdir / "wsclean_predict_chunk_1_tmp"
    else:
        assert temp_dir.parent == scratch
    assert temp_dir.exists() == keep_temporary_files
    if not keep_temporary_files:
        assert list(scratch.iterdir()) == [unrelated_file]
    assert unrelated_file.read_text() == "preserve"
    assert os.environ.get("TMPDIR") == inherited_tmpdir


def _sky_model(tmp_path, *sources, columns="Name, Type, Ra, Dec, I"):
    path = tmp_path / "sky.txt"
    path.write_text(f"FORMAT = {columns}\n" + "".join(f"{source}\n" for source in sources))
    return lsmtool.load(str(path))


# 1.5-arcsec pixels, so that the sizes can be checked by hand
CELLSIZE = 1.5 / 3600  # deg/pixel


@pytest.mark.parametrize(
    ("sources", "center", "expected_size"),
    [
        # A pixel on each side of the source
        pytest.param(["a, POINT, 10.0, 0.0, 1.0"], (10.0, 0.0), [2, 2], id="source_at_center"),
        # l = sin(1 deg) = 2399.88 pixels, rounded up to 2400, plus a pixel, on each side
        pytest.param(["a, POINT, 11.0, 0.0, 1.0"], (10.0, 0.0), [4802, 2], id="source_east"),
        # The image is centered, so the farthest source on either side sets each axis:
        # m = sin(0.5 deg) = 1199.98 pixels
        pytest.param(
            ["a, POINT, 9.0, 0.0, 1.0", "b, POINT, 10.0, 0.5, 1.0"],
            (10.0, 0.0),
            [4802, 2402],
            id="sources_west_and_north",
        ),
        # At a Dec of 60 deg, 2 deg of RA is 1 deg on the sky: l = cos(60 deg) sin(2 deg)
        # = 2399.51 pixels. The source also lies north of the center in the projection,
        # as the circle of constant Dec curves away from the center: m = 36.27 pixels
        pytest.param(
            ["a, POINT, 12.0, 60.0, 1.0"], (10.0, 60.0), [4802, 76], id="source_east_at_high_dec"
        ),
    ],
)
def test_covering_image_size_covers_each_source_in_wsclean_projection(
    tmp_path, sources, center, expected_size
):
    skymodel = _sky_model(tmp_path, *sources)

    assert calibrate_prediction.covering_image_size(skymodel, center, CELLSIZE) == expected_size


def test_covering_image_size_covers_three_standard_deviations_of_gaussian_sources(tmp_path):
    # A 60-arcsec Gaussian at the center: 3 sigma = 3 * 60 / 2.355 = 76.4 arcsec, or 50.96
    # pixels, rounded up to 51, plus a pixel, on each side and along both axes. The point
    # source 1 deg east has no extent
    skymodel = _sky_model(
        tmp_path,
        "gauss, GAUSSIAN, 10.0, 0.0, 1.0, 60.0, 30.0, 0.0",
        "point, POINT, 11.0, 0.0, 1.0, 0.0, 0.0, 0.0",
        columns="Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation",
    )

    assert calibrate_prediction.covering_image_size(skymodel, (10.0, 0.0), CELLSIZE) == [
        4802,
        104,
    ]
