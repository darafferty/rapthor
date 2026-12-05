import json
from pathlib import Path

import pytest

from rapthor.execution.commands import (
    append_flag,
    append_key_value,
    append_option_value,
    append_option_values,
    append_prefixed_value,
    bool_token,
    bracketed_list_token,
    build_fpack_command,
    comma_join,
    command_to_string,
    dp3_channel_step_options,
    normalize_command,
    python_module_command,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def test_bool_token_uses_external_tool_spelling():
    assert bool_token(True) == "True"
    assert bool_token(False) == "False"


def test_comma_join_builds_one_command_token():
    assert comma_join(["model_a.ms", "model_b.ms", 3]) == "model_a.ms,model_b.ms,3"


def test_bracketed_list_token_builds_dp3_style_list():
    assert bracketed_list_token(["Dir00", "Dir01"]) == "[Dir00,Dir01]"


def test_append_prefixed_value_skips_missing_optional_values():
    command = ["DP3"]

    append_prefixed_value(command, "applycal.parmdb=", None)
    append_prefixed_value(command, "applycal.steps=", "fastphase")

    assert command == ["DP3", "applycal.steps=fastphase"]


def test_append_option_value_adds_separate_tokens():
    command = ["wsclean"]

    append_option_value(command, "-name", "sector_0")

    assert command == ["wsclean", "-name", "sector_0"]


def test_append_flag_only_adds_enabled_flags():
    command = ["wsclean"]

    append_flag(command, "-multiscale", True)
    append_flag(command, "-save-source-list", False)

    assert command == ["wsclean", "-multiscale"]


def test_append_option_values_expands_list_values():
    command = ["wsclean"]

    append_option_values(
        command,
        [
            ("-name", "sector_0"),
            ("-size", [1024, 2048]),
            ("-parallel-gridding", None),
        ],
    )

    assert command == ["wsclean", "-name", "sector_0", "-size", "1024", "2048"]


def test_append_key_value_uses_dp3_bool_and_list_tokens():
    command = ["DP3"]

    append_key_value(command, "solve.onebeamperpatch", True)
    append_key_value(command, "solve.directions", ["Dir00", "Dir01"])
    append_key_value(command, "applycal.parmdb", None)

    assert command == [
        "DP3",
        "solve.onebeamperpatch=True",
        "solve.directions=[Dir00,Dir01]",
    ]


def test_append_key_value_skips_lists_containing_optional_values():
    command = ["DP3"]

    append_key_value(command, "solve.modeldatacolumns", ["MODEL_DATA", None])

    assert command == ["DP3"]


def test_python_module_command_builds_module_adapter_command():
    assert python_module_command("rapthor.execution.image.helper_cli", "input.ms", 4) == [
        "python3",
        "-m",
        "rapthor.execution.image.helper_cli",
        "input.ms",
        "4",
    ]


def test_build_fpack_command_compresses_without_loss_only_on_request():
    assert build_fpack_command("image.fits", ".image.fits.fz.partial") == [
        "fpack",
        "-O",
        ".image.fits.fz.partial",
        "image.fits",
    ]
    assert build_fpack_command("model.fits", ".model.fits.fz.partial", lossless=True) == [
        "fpack",
        "-g",
        "-q",
        "0",
        "-O",
        ".model.fits.fz.partial",
        "model.fits",
    ]


def test_normalize_command_splits_shell_string():
    assert normalize_command("DP3 msin=[input.ms] msout=output.ms") == [
        "DP3",
        "msin=[input.ms]",
        "msout=output.ms",
    ]


def test_command_to_string_quotes_tokens_when_needed():
    assert command_to_string(["echo", "hello world"]) == "echo 'hello world'"


def test_concatenate_command_matches_initial_reference_fixture():
    commands = json.loads((FIXTURE_DIR / "command_reference.json").read_text())
    expected = commands["concatenate"]["concat_ms_files"]

    assert normalize_command(
        [
            "DP3",
            "msin=[epoch_0_input_0.ms,epoch_0_input_1.ms]",
            "msin.datacolumn=DATA",
            "msout=epoch_0_concatenated.ms",
            "steps=[]",
            "msin.orderms=False",
            "msin.missingdata=True",
            "msout.storagemanager=Dysco",
        ]
    ) == normalize_command(expected)


@pytest.mark.parametrize(
    "steps, average_freqstep, channel_step, expected_steps, expected_options",
    [
        pytest.param("[solve1,null]", 1, 1, "[solve1,null]", [], id="all-channels"),
        pytest.param(
            "[solve1,null]",
            1,
            4,
            "[solve1,null]",
            [("msin.startchan", 1), ("msin.chanstep", 4)],
            id="reader-without-averaging",
        ),
        pytest.param(
            "[avg,solve1,null]",
            1,
            4,
            "[avg,solve1,null]",
            [("msin.startchan", 1), ("msin.chanstep", 4)],
            id="reader-with-time-averaging-only",
        ),
        pytest.param(
            "[avg,applycal,solve1,null]",
            2,
            4,
            "[avg,thin,applycal,solve1,null]",
            [("thin.type", "filter"), ("thin.startchan", 1), ("thin.chanstep", 4)],
            id="filter-after-frequency-averaging",
        ),
    ],
)
def test_dp3_channel_step_options_thin_after_frequency_averaging(
    steps, average_freqstep, channel_step, expected_steps, expected_options
):
    """Averaged thinned channels would smear, so the channels are thinned after averaging."""
    assert dp3_channel_step_options(
        steps, average_freqstep=average_freqstep, channel_step=channel_step, first_channel=1
    ) == (expected_steps, expected_options)
