import math
import os
import shlex
from pathlib import Path
from types import SimpleNamespace

import lsmtool
import pytest

import rapthor.execution.calibrate.prediction as calibrate_prediction
import rapthor.execution.draw_model as draw_model
from rapthor.execution.config import ExecutionConfig


@pytest.mark.parametrize(
    ("frequencies", "max_bandwidth", "expected_bands"),
    [
        # A single channel is given the widest band
        pytest.param(
            [150_000_000.0],
            2_000_000.0,
            [[150_000_000.0, 2_000_000.0]],
            id="single-channel",
        ),
        pytest.param(
            [100.0, 110.0, 120.0, 130.0],
            20.0,
            [[105.0, 20.0], [125.0, 20.0]],
            id="exact-division",
        ),
        # Channels 0-1, 2-4 and 5-7, as WSClean's -channels-out 3 splits them
        pytest.param(
            [100.0, 110.0, 120.0, 130.0, 140.0, 150.0, 160.0, 170.0],
            30.0,
            [[105.0, 20.0], [130.0, 30.0], [160.0, 30.0]],
            id="uneven-division",
        ),
        # WSClean splits the channels in order of frequency, whatever their order
        pytest.param(
            [170.0, 160.0, 150.0, 140.0, 130.0, 120.0, 110.0, 100.0],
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
    skymodel = _write_draw_skymodel(tmp_path, payload)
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
    # The bands are drawn from the copy of the sky model that the DP3 path draws from
    assert command[command.index("-draw-model") + 1] == skymodel
    assert command[command.index("-draw-frequencies") + 1 :][:2] == [
        str(100.0 + 10 * (band_count - 1)),
        "10.0",
    ]
    assert record["path"] == str(tmp_path / f"{expected_name}-model-fpb.fits")
    assert Path(record["path"]).read_text() == "model"


def test_dp3_model_images_are_drawn_with_every_spectral_term_of_every_source(tmp_path):
    """WSClean reads spectral term k of each source for the image of term k, also past the
    end of a shorter list, so the sources of the copy it draws from all have the drawn
    terms, padded with zeros. A list equal to the default of the FORMAT line, which
    WSClean ignores, is written too."""
    skymodel = tmp_path / "calibration.skymodel"
    skymodel.write_text(
        "FORMAT = Name, Type, Ra, Dec, I, SpectralIndex='[0.0, 0.0]', LogarithmicSI, "
        "ReferenceFrequency='144e6'\n"
        "short, POINT, 10.0, 0.0, 1.0, [-0.8], true\n"
        "long, POINT, 10.0, 0.5, 1.0, [-0.8, -0.3], true\n"
        "default, POINT, 10.0, 1.0, 1.0, [0.0, 0.0], false\n"
    )
    commands = []

    class RecordingShellOperation:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run(self):
            commands.append(shlex.split(self.kwargs["commands"][-1]))
            for path in payload["image_predict"]["model_images"]:
                Path(path).write_text("model")

    payload = _wsclean_payload(tmp_path, ["input.ms"])
    payload["image_predict"].update(
        {
            "skymodel": str(skymodel),
            "model_image_root": "calibration_model",
            "num_spectral_terms": 3,
            "model_images": [str(tmp_path / f"calibration_model-term-{k}.fits") for k in range(3)],
        }
    )

    calibrate_prediction.write_draw_model_skymodel(payload)
    calibrate_prediction.draw_predict_model_images(
        payload, ExecutionConfig(), shell_operation_cls=RecordingShellOperation
    )

    [command] = commands
    drawn = Path(command[command.index("-draw-model") + 1])
    assert drawn == tmp_path / "calibration_model-skymodel.txt"
    spectral_indices = {
        line.split(",")[0]: line[line.index("[") : line.index("]") + 1]
        for line in drawn.read_text().splitlines()
        if "POINT" in line
    }
    assert spectral_indices == {
        "short": "[-0.8, 0.0]",
        "long": "[-0.8, -0.3]",
        "default": "[0.0, 0.0]",
    }
    for path in ("image_based_predict", "wsclean_predict"):
        assert drawn.as_posix() in calibrate_prediction.prediction_intermediate_paths(
            {**payload, path: True, "predict_images": []}
        )


def test_drawn_sky_model_gives_every_source_the_logarithmic_si_that_dp3_reads(tmp_path):
    """WSClean reads every LogarithmicSI value but a lower-case false as true, also a blank
    one under a default of false in the FORMAT line, whereas DP3 reads a value by its first
    character and a blank one as the default. So the copy that WSClean draws from gives
    every source an explicit true or false, as DP3 reads it, without a default."""
    skymodel = tmp_path / "calibration.skymodel"
    skymodel.write_text(
        "FORMAT = Name, Type, Ra, Dec, I, SpectralIndex, LogarithmicSI='false', "
        "ReferenceFrequency='144e6'\n"
        "blank, POINT, 10.0, 0.0, 1.0, [-0.8], \n"
        "upper, POINT, 10.0, 0.5, 1.0, [-0.8], False\n"
        "lower, POINT, 10.0, 1.0, 1.0, [-0.8], true\n"
        "yes, POINT, 10.0, 1.5, 1.0, [-0.8], Y\n"
        "zero, POINT, 10.0, 2.0, 1.0, [-0.8], 0\n"
    )
    drawn = tmp_path / "drawn.skymodel"

    calibrate_prediction._write_padded_skymodel(str(skymodel), 2, str(drawn))

    lines = drawn.read_text().splitlines()
    assert "LogarithmicSI," in lines[0]
    assert {
        line.split(",")[0]: line.rsplit(",", 1)[1].strip() for line in lines if "POINT" in line
    } == {
        "blank": "false",
        "upper": "false",
        "lower": "true",
        "yes": "true",
        "zero": "false",
    }


def _write_draw_skymodel(tmp_path, payload):
    """Write the copy of a one-source sky model that the model images are drawn from."""
    skymodel = tmp_path / "calibration.skymodel"
    skymodel.write_text("FORMAT = Name, Type, Ra, Dec, I\na, POINT, 10.0, 0.0, 1.0\n")
    payload["image_predict"]["skymodel"] = str(skymodel)
    return calibrate_prediction.write_draw_model_skymodel(payload)["path"]


def _wsclean_payload(workdir, msins):
    return {
        "pipeline_working_dir": str(workdir),
        "max_threads": 1,
        "chunks": [{"msin": msin} for msin in msins],
        "image_predict": {
            "skymodel": "model.txt",
            "facet_region_path": "facets.reg",
            "model_image_root": "calibration_model",
            "num_spectral_terms": 1,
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


def test_model_images_are_drawn_for_the_band_of_all_observations():
    """The band reaches from the lower edge of the lowest channel to the upper edge of
    the highest, here 120-168 MHz."""
    observations = [
        SimpleNamespace(startfreq=144.05e6, endfreq=167.95e6, channelwidth=0.1e6),
        SimpleNamespace(startfreq=120.05e6, endfreq=143.95e6, channelwidth=0.1e6),
    ]

    frequency_bandwidth = calibrate_prediction.model_image_frequency_bandwidth(observations)

    assert frequency_bandwidth == pytest.approx([144e6, 48e6])


SPECTRAL_COLUMNS = "Name, Type, Ra, Dec, I, SpectralIndex, LogarithmicSI, ReferenceFrequency"


@pytest.mark.parametrize(
    ("spectral_indices", "logarithmic", "band_mhz", "expected_terms"),
    [
        pytest.param(None, None, (110, 190), 1, id="no-spectral-indices"),
        # WSClean converts an ordinary polynomial exactly, whatever the band
        pytest.param(["[-0.8]", "[-0.8, 0.1]"], "false", (30, 80), 3, id="ordinary-polynomial"),
        # A logarithmic spectrum needs more terms the wider the band, as WSClean fits it
        # through as many frequencies spread across the band
        pytest.param(["[-0.8]", "[]"], "true", (134.3, 134.5), 2, id="logarithmic-0.2-MHz"),
        pytest.param(["[-0.8]", "[]"], "true", (120, 168), 4, id="logarithmic-hba-48-MHz"),
        pytest.param(["[-0.8]", "[]"], "true", (110, 190), 4, id="logarithmic-hba-80-MHz"),
        pytest.param(["[-0.8]", "[]"], "true", (30, 80), 6, id="logarithmic-lba-30-80-MHz"),
        pytest.param(["[-0.8]", "[]"], "true", (10, 90), 8, id="logarithmic-at-most-8-terms"),
        # A source with more terms keeps them all
        pytest.param(
            ["[-0.8, 0.1, 0.0, 0.0, 0.0]", "[]"], "true", (120, 168), 6, id="logarithmic-own-terms"
        ),
    ],
)
def test_model_images_have_the_spectral_terms_to_follow_the_source_spectra_across_the_band(
    tmp_path, spectral_indices, logarithmic, band_mhz, expected_terms
):
    """A logarithmic spectrum of index -0.8 stays within 0.1% of the polynomial that
    represents it across the band."""
    if spectral_indices is None:
        skymodel = _sky_model(tmp_path, "a, POINT, 10.0, 0.0, 1.0")
    else:
        skymodel = _sky_model(
            tmp_path,
            *(
                f"{name}, POINT, 10.0, 0.0, 1.0, {indices}, {logarithmic}, 144e6"
                for name, indices in zip("ab", spectral_indices)
            ),
            columns=SPECTRAL_COLUMNS,
        )
    low, high = (frequency * 1e6 for frequency in band_mhz)

    num_terms = calibrate_prediction.model_image_spectral_terms(
        skymodel, [(low + high) / 2, high - low]
    )

    assert num_terms == expected_terms


@pytest.mark.parametrize(
    ("columns", "logarithmic", "expected_terms"),
    [
        pytest.param(SPECTRAL_COLUMNS, "False", 2, id="upper-case-false"),
        pytest.param(SPECTRAL_COLUMNS, "0", 2, id="zero"),
        pytest.param(SPECTRAL_COLUMNS, "", 6, id="blank"),
        pytest.param(
            SPECTRAL_COLUMNS.replace("LogarithmicSI", "LogarithmicSI='false'"),
            "",
            2,
            id="blank-under-default-false",
        ),
    ],
)
def test_model_image_spectral_terms_read_logarithmic_si_as_dp3_does(
    tmp_path, columns, logarithmic, expected_terms
):
    """DP3 reads a LogarithmicSI value by its first character and a blank value as the
    default of the FORMAT line, or true, and the sources are drawn so (see
    _write_padded_skymodel)."""
    skymodel = _sky_model(
        tmp_path, f"a, POINT, 10.0, 0.0, 1.0, [-0.8], {logarithmic}, 144e6", columns=columns
    )

    num_terms = calibrate_prediction.model_image_spectral_terms(skymodel, [55e6, 50e6])

    assert num_terms == expected_terms


@pytest.mark.parametrize(
    ("band_mhz", "warned"),
    [pytest.param((30, 80), False, id="30-80-MHz"), pytest.param((10, 90), True, id="10-90-MHz")],
)
def test_model_images_drawn_with_the_most_spectral_terms_are_reported(
    tmp_path, caplog, band_mhz, warned
):
    """At 10-90 MHz, 8 terms follow a spectral index of -0.8 to 1.5% only."""
    skymodel = _sky_model(
        tmp_path, "a, POINT, 10.0, 0.0, 1.0, [-0.8], true, 144e6", columns=SPECTRAL_COLUMNS
    )
    low, high = (frequency * 1e6 for frequency in band_mhz)

    with caplog.at_level("WARNING", logger="rapthor:calibrate"):
        num_terms = calibrate_prediction.model_image_spectral_terms(
            skymodel, [(low + high) / 2, high - low]
        )

    assert num_terms == (8 if warned else 6)
    assert ("drawn with 8 spectral terms" in caplog.text) is warned
    if warned:
        assert "to 1.47% across the band of 10.0-90.0 MHz" in caplog.text


@pytest.mark.parametrize("path", ["dp3_image", "wsclean"])
@pytest.mark.parametrize(
    ("memory_bytes", "expected_threads"),
    [
        pytest.param(None, "2", id="at-least-two-threads"),
        # Three 16 x 16 images of 1024 bytes for each of two threads fit in half of
        # 12288 bytes, but not of 12287
        pytest.param(12288, "2", id="two-threads-fit"),
        pytest.param(12287, None, id="one-thread-only"),
    ],
)
def test_calibration_model_images_are_drawn_with_at_least_two_threads(
    tmp_path, monkeypatch, path, memory_bytes, expected_threads
):
    """WSClean 3.7 -draw-model hangs with one thread. WSClean keeps every drawn term for
    each thread, and uses fewer threads when they do not fit in half of the memory."""
    commands = []

    class RecordingShellOperation:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def run(self):
            command = shlex.split(self.kwargs["commands"][-1])
            commands.append(command)
            root = command[command.index("-name") + 1]
            for term in range(int(command[command.index("-draw-spectral-terms") + 1])):
                (tmp_path / f"{Path(root).name}-term-{term}.fits").write_text("model")

    monkeypatch.setattr(draw_model, "physical_memory_bytes", lambda: memory_bytes)
    payload = _wsclean_payload(tmp_path, ["input.ms"])
    _sky_model(tmp_path, "a, POINT, 10.0, 0.0, 1.0, [-0.8], true, 144e6", columns=SPECTRAL_COLUMNS)
    payload["image_predict"].update(
        {
            "skymodel": str(tmp_path / "sky.txt"),
            "model_image_root": "calibration_model",
            "num_spectral_terms": 3,
            "model_images": [str(tmp_path / f"calibration_model-term-{k}.fits") for k in range(3)],
        }
    )
    calibrate_prediction.write_draw_model_skymodel(payload)
    if path == "dp3_image":

        def draw():
            calibrate_prediction.draw_predict_model_images(
                payload, ExecutionConfig(), shell_operation_cls=RecordingShellOperation
            )

    else:
        # The WSClean path draws one term of each band, so three bands need as much
        # memory as three terms
        payload["image_predict"]["model_image_imsize"] = [16, 48]
        model = {
            "name": str(tmp_path / "wsclean_predict_model_1"),
            "bands": [{"frequency_bandwidth": [150e6, 2e6]}],
            "chunks": [0],
        }

        def draw():
            calibrate_prediction.draw_wsclean_predict_model(
                payload, model, 0, ExecutionConfig(), shell_operation_cls=RecordingShellOperation
            )

    if expected_threads is None:
        with pytest.raises(RuntimeError, match="calibration model image .* too large"):
            draw()
        assert commands == []
    else:
        draw()
        [command] = commands
        assert command[command.index("-j") + 1] == expected_threads


# Baselines of up to 1e4 wavelengths need cells of 0.4 / 1e4 rad (8.251 arcsec), so
# that they reach 0.4 cycles per pixel
MAX_UV_WAVELENGTHS = 1e4
CELLSIZE_DEG = math.degrees(4e-5)


# The size of each axis is a multiple of 4 pixels, which DP3 needs to place the model
@pytest.mark.parametrize(
    ("sources", "center", "expected_size"),
    [
        # 64 pixels on each side of the source, for WSClean's sinc window
        pytest.param(["a, POINT, 10.0, 0.0, 1.0"], (10.0, 0.0), [128, 128], id="source_at_center"),
        # l = sin(1 deg) = 436.31 pixels, rounded up to 437, plus 64, on each side: 1002,
        # rounded up to 1004
        pytest.param(["a, POINT, 11.0, 0.0, 1.0"], (10.0, 0.0), [1004, 128], id="source_east"),
        # The image is centered, so the farthest source on either side sets each axis:
        # m = sin(0.5 deg) = 218.16 pixels
        pytest.param(
            ["a, POINT, 9.0, 0.0, 1.0", "b, POINT, 10.0, 0.5, 1.0"],
            (10.0, 0.0),
            [1004, 568],
            id="sources_west_and_north",
        ),
        # At a Dec of 60 deg, 2 deg of RA is 1 deg on the sky: l = cos(60 deg) sin(2 deg)
        # = 436.24 pixels. The source also lies north of the center in the projection,
        # as the circle of constant Dec curves away from the center: m = 6.59 pixels
        pytest.param(
            ["a, POINT, 12.0, 60.0, 1.0"], (10.0, 60.0), [1004, 144], id="source_east_at_high_dec"
        ),
    ],
)
def test_model_image_geometry_covers_each_source_in_wsclean_projection(
    tmp_path, sources, center, expected_size
):
    skymodel = _sky_model(tmp_path, *sources)

    cellsize, size = calibrate_prediction.model_image_geometry(
        skymodel, center, MAX_UV_WAVELENGTHS, 0.0
    )

    assert cellsize == pytest.approx(CELLSIZE_DEG)
    assert size == expected_size


def test_model_image_geometry_covers_three_standard_deviations_of_gaussian_sources(tmp_path):
    # A 60-arcsec Gaussian at the center: 3 sigma = 3 * 60 / 2.355 = 76.4 arcsec, or 9.26
    # pixels, rounded up to 10, plus 64, on each side and along both axes: 148. The
    # point source 1 deg east has no extent
    skymodel = _sky_model(
        tmp_path,
        "gauss, GAUSSIAN, 10.0, 0.0, 1.0, 60.0, 30.0, 0.0",
        "point, POINT, 11.0, 0.0, 1.0, 0.0, 0.0, 0.0",
        columns="Name, Type, Ra, Dec, I, MajorAxis, MinorAxis, Orientation",
    )

    _, size = calibrate_prediction.model_image_geometry(
        skymodel, (10.0, 0.0), MAX_UV_WAVELENGTHS, 0.0
    )

    assert size == [1004, 148]


def test_model_image_geometry_leaves_room_for_the_w_term_at_the_image_edge(tmp_path):
    # The image reaches d = sin(1 deg) + 64 * 4e-5 = 0.020012 from its center, where a w
    # of 1e4 wavelengths spreads a visibility over +-200.1 wavelengths, so the cells
    # shrink to s = 0.4 / 10200.1 rad, or 8.089 arcsec
    skymodel = _sky_model(tmp_path, "a, POINT, 11.0, 0.0, 1.0")

    cellsize, size = calibrate_prediction.model_image_geometry(
        skymodel, (10.0, 0.0), MAX_UV_WAVELENGTHS, 1e4
    )

    assert cellsize * 3600 == pytest.approx(8.089, abs=1e-3)
    # l = 445.04 pixels, rounded up to 446, plus 64, on each side
    assert size == [1020, 128]


def test_model_image_geometry_warns_about_a_large_image(tmp_path, caplog):
    # Baselines of 1e6 wavelengths need cells of 0.08 arcsec: 44000 pixels per degree
    skymodel = _sky_model(tmp_path, "a, POINT, 11.0, 0.0, 1.0")

    with caplog.at_level("WARNING", logger="rapthor:calibrate"):
        _, size = calibrate_prediction.model_image_geometry(skymodel, (10.0, 0.0), 1e6, 0.0)

    assert size[0] > calibrate_prediction.MAX_MODEL_IMAGE_SIZE
    assert f"model image is {size[0]} x {size[1]} pixels" in caplog.text


def test_model_image_geometry_warns_about_a_large_image_of_many_spectral_terms(tmp_path, caplog):
    """Each spectral term is one more image that WSClean keeps for each thread that draws
    them: here 8 images of 1.2e8 pixels, of 0.45 GB each."""
    # Baselines of 1e6 wavelengths need cells of 0.08 arcsec: 44000 pixels per degree
    skymodel = _sky_model(tmp_path, "a, POINT, 10.125, 0.125, 1.0")

    with caplog.at_level("WARNING", logger="rapthor:calibrate"):
        _, size = calibrate_prediction.model_image_geometry(
            skymodel, (10.0, 0.0), 1e6, 0.0, num_terms=8
        )

    assert max(size) < calibrate_prediction.MAX_MODEL_IMAGE_SIZE
    assert "with 8 spectral term(s) (3.6 GB)" in caplog.text


@pytest.mark.parametrize(
    "source, distance",
    [
        # l = 1: the image would reach the horizon
        pytest.param("a, POINT, 100.0, 0.0, 1.0", 90.0, id="at_the_horizon"),
        # l = m = 0, but on the far side of the sky
        pytest.param("a, POINT, 190.0, 0.0, 1.0", 180.0, id="on_the_far_side"),
    ],
)
def test_model_image_geometry_rejects_a_sky_model_beyond_the_horizon(tmp_path, source, distance):
    skymodel = _sky_model(tmp_path, "b, POINT, 11.0, 0.0, 1.0", source)

    with pytest.raises(ValueError, match=f"up to {distance:.1f} degrees .* beyond the horizon"):
        calibrate_prediction.model_image_geometry(skymodel, (10.0, 0.0), MAX_UV_WAVELENGTHS, 0.0)


def test_model_image_geometry_limits_the_cells_of_a_large_image_by_the_imaging_cells(
    tmp_path, caplog
):
    """An image of 0.08 arcsec cells would be 44000 pixels wide, so it gets cells of a
    third of the 1.5 arcsec imaging cells, which sample baselines of up to 0.4 / 0.5
    arcsec = 165012 wavelengths."""
    skymodel = _sky_model(tmp_path, "a, POINT, 11.0, 0.0, 1.0")

    with caplog.at_level("WARNING", logger="rapthor:calibrate"):
        cellsize, size = calibrate_prediction.model_image_geometry(
            skymodel, (10.0, 0.0), 1e6, 0.0, imaging_cellsize=1.5 / 3600
        )

    assert cellsize * 3600 == pytest.approx(0.5)
    assert max(size) <= calibrate_prediction.MAX_MODEL_IMAGE_SIZE
    assert "1/3 of the imaging cells (0.500 arcsec)" in caplog.text
    assert "only for baselines of up to about 165012 wavelengths" in caplog.text
    assert "model image is" not in caplog.text


def test_model_image_geometry_keeps_the_cells_of_a_large_image_finer_than_the_limit(
    tmp_path, caplog
):
    """A third of 0.15 arcsec imaging cells is finer than the 0.08 arcsec cells that
    the baselines need, so the image keeps those and is still reported as large."""
    skymodel = _sky_model(tmp_path, "a, POINT, 11.0, 0.0, 1.0")

    with caplog.at_level("WARNING", logger="rapthor:calibrate"):
        cellsize, size = calibrate_prediction.model_image_geometry(
            skymodel, (10.0, 0.0), 1e6, 0.0, imaging_cellsize=0.15 / 3600
        )

    assert cellsize * 3600 == pytest.approx(math.degrees(0.4 / 1e6) * 3600, rel=1e-3)
    assert size[0] > calibrate_prediction.MAX_MODEL_IMAGE_SIZE
    assert "imaging cells" not in caplog.text
    assert f"model image is {size[0]} x {size[1]} pixels" in caplog.text


def test_model_image_geometry_ignores_the_imaging_cells_for_an_image_that_is_not_large(
    tmp_path,
):
    skymodel = _sky_model(tmp_path, "a, POINT, 11.0, 0.0, 1.0")

    cellsize, _ = calibrate_prediction.model_image_geometry(
        skymodel, (10.0, 0.0), MAX_UV_WAVELENGTHS, 0.0, imaging_cellsize=60.0 / 3600
    )

    assert cellsize == pytest.approx(CELLSIZE_DEG)


def test_model_image_geometry_limits_the_cells_of_an_image_of_many_large_spectral_terms(
    tmp_path, caplog
):
    """The 8 terms of 0.45 GB each together exceed 1 GB, so the image gets cells of a
    third of the 1.5 arcsec imaging cells."""
    skymodel = _sky_model(tmp_path, "a, POINT, 10.125, 0.125, 1.0")

    with caplog.at_level("WARNING", logger="rapthor:calibrate"):
        cellsize, _ = calibrate_prediction.model_image_geometry(
            skymodel, (10.0, 0.0), 1e6, 0.0, num_terms=8, imaging_cellsize=1.5 / 3600
        )

    assert cellsize * 3600 == pytest.approx(0.5)
    assert "with its 8 spectral term(s), 1 GB, so its cells are 1/3" in caplog.text
    assert "model image is" not in caplog.text


@pytest.mark.parametrize(
    ("widths", "uncovered"),
    [
        pytest.param(None, False, id="model_image_region_widths"),
        # A box as wide as the image in the TAN projection misses its edges
        pytest.param([10.0, 5.0], True, id="image_widths"),
    ],
)
def test_facet_region_covers_the_model_image_up_to_its_edges(tmp_path, widths, uncovered):
    """The facets cover the 10 by 5 degree model image, drawn in WSClean's SIN
    projection, without leaving out a pixel and with little to spare."""
    from astropy.wcs import WCS
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union

    from rapthor.execution.regions import read_facets

    center = (150.0, 60.0)
    size, cellsize = [1000, 500], 0.01
    skymodel = tmp_path / "patches.txt"
    patches = [
        (name, *lsmtool.utils.format_coordinates(ra, dec))
        for name, ra, dec in [("a", 142.0, 58.0), ("b", 157.0, 61.5), ("c", 150.0, 60.0)]
    ]
    skymodel.write_text(
        "FORMAT = Name, Type, Patch, Ra, Dec, I\n"
        + "".join(
            f" , , {name}, {ra}, {dec}\n{name}_src, POINT, {name}, {ra}, {dec}, 1.0\n"
            for name, ra, dec in patches
        )
    )
    widths = widths or calibrate_prediction.model_image_region_widths(size, cellsize)
    facets = read_facets(str(skymodel), *center, *widths)
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ["RA---SIN", "DEC--SIN"]
    wcs.wcs.crval = center
    wcs.wcs.crpix = [size[0] / 2 + 1, size[1] / 2 + 1]
    wcs.wcs.cdelt = [-cellsize, cellsize]
    image = box(-0.5, -0.5, size[0] - 0.5, size[1] - 0.5)

    covered = unary_union([Polygon(wcs.wcs_world2pix(facet.vertices, 0)) for facet in facets])

    assert len(facets) == 3
    assert (image.difference(covered).area > 0.01) is uncovered
    assert covered.area < 1.01 * image.area
