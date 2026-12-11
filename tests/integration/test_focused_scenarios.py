"""Focused integration scenarios that protect migration-sensitive workflows."""

import configparser
import json
import subprocess
from pathlib import Path

import casacore.tables as pt
import numpy as np
import pytest
from astropy.io import fits

from rapthor.execution.image.commands import (
    PrepareImagingDataOptions,
    build_prepare_imaging_data_command,
)
from rapthor.lib.miscellaneous import convert_mjd2mvt
from tests.conftest import copy_ms_to_later_epoch, copy_ms_to_next_band

from .utils import (
    assert_h5parm_has_solutions,
    assert_ms_data_and_flags_unchanged,
    find_command_records,
    first_command_arguments,
    get_working_dir_from_parset,
    read_from_ms,
    run_rapthor,
    update_parset_path,
)


def _read_parset(parset_path):
    parset = configparser.ConfigParser()
    parset.read(parset_path)
    return parset


def _disable_calibration_bda(parset_path):
    """Turn off baseline-dependent averaging for the calibration solves.

    The integration template only sets the imaging BDA options, so the solves run
    with the default calibration BDA. Without BDA the DD solve chain has no
    averaging step, and the trailing null step is the only thing that stops DP3
    from writing pre-applied data back into the input MS.
    """
    parset = _read_parset(parset_path)
    parset["calibration"]["bda_timebase"] = "0.0"
    parset["calibration"]["bda_frequencybase"] = "0.0"
    with Path(parset_path).open("w") as fp:
        parset.write(fp)


def _set_calibration_averaging(parset_path, average_visibilities):
    """Turn the averaging before the calibration solves on or off.

    The integration template only sets the imaging average_visibilities option,
    which update_parset_path would change instead, so the calibration one is set
    here.
    """
    parset = _read_parset(parset_path)
    parset["calibration"]["average_visibilities"] = str(average_visibilities)
    with Path(parset_path).open("w") as fp:
        parset.write(fp)


def _image_pipeline_inputs(working_dir, image_name):
    inputs_path = Path(working_dir) / "pipelines" / image_name / "pipeline_inputs.json"
    assert inputs_path.exists(), f"Expected image pipeline inputs at {inputs_path}"
    return json.loads(inputs_path.read_text(encoding="utf-8"))


def _assert_wsclean_applies_h5parm(working_dir, operation, h5parm, *, diagonal=False):
    wsclean_commands = find_command_records(
        working_dir,
        operation=operation,
        executable="wsclean",
        contains="-apply-facet-solutions",
    )
    assert wsclean_commands
    assert any(str(h5parm) in record.command for record in wsclean_commands)
    if diagonal:
        assert any("-diagonal-visibilities" in record.command for record in wsclean_commands)


def _option_value(command, option):
    return command[command.index(option) + 1]


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
@pytest.mark.parametrize(
    "predict_option, prediction_steps",
    [
        pytest.param("use_image_based_predict", ["predict", "applybeam"], id="dp3_image"),
        pytest.param("use_wsclean_predict", [], id="wsclean"),
    ],
)
def test_rapthor_run_image_based_prediction_with_calibration_bda(
    generated_parset_path, calibrate_only_strategy_path, predict_option, prediction_steps
):
    """The DD solves average the predicted model with the data, after the beam."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(calibrate_only_strategy_path),
            predict_option: "True",
        },
    )
    # The template sets only the imaging BDA options, so the calibration uses the
    # default BDA
    assert "bda_timebase" not in _read_parset(updated_parset_path)["calibration"]

    output = run_rapthor(updated_parset_path)

    assert "Operation calibrate_1 completed" in output
    assert "Switching off BDA" not in output
    working_dir = Path(get_working_dir_from_parset(updated_parset_path))
    solve_commands = find_command_records(
        working_dir, operation="calibrate_1", executable="DP3", contains="solve1.type=ddecal"
    )
    assert solve_commands
    for record in solve_commands:
        # The regular averager, used before the DD solves of the DP3 path, comes first
        steps = [
            step for step in _option_value_from_token(record.command, "steps") if step != "avg"
        ]
        steps_before_solves = steps[: steps.index("solve1")]
        assert steps_before_solves[: len(prediction_steps)] == prediction_steps
        assert steps_before_solves[-1] == "bdaavg"
    assert_h5parm_has_solutions(
        working_dir / "solutions" / "calibrate_1" / "field-solutions.h5",
        expected_soltabs=("phase000",),
    )


def _option_value_from_token(command, name):
    """Return the list of a DP3 ``name=[a,b]`` argument."""
    (token,) = [argument for argument in command if argument.startswith(f"{name}=")]
    return token.split("=", 1)[1].strip("[]").split(",")


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_wsclean_predicts_into_averaged_chunk_copies(
    generated_parset_path,
    single_loop_strategy_path,
    tmp_path,
):
    """With the default averaging before the calibration solves, the data are
    averaged when they are copied, WSClean predicts the model into the averaged
    copies, and the solves read them without averaging again."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path),
            "use_wsclean_predict": "True",
            "reweight": "False",
        },
    )
    _set_calibration_averaging(updated_parset_path, True)

    output = run_rapthor(updated_parset_path)

    assert "Operation calibrate_1 completed" in output
    working_dir = Path(get_working_dir_from_parset(updated_parset_path))
    copy_commands = find_command_records(
        working_dir, operation="calibrate_1", executable="DP3", contains="msout.overwrite=True"
    )
    assert len(copy_commands) == 1
    copy_command = copy_commands[0].command
    assert "steps=[avg]" in copy_command
    [freqstep] = _option_value_from_token(copy_command, "avg.freqstep")
    assert int(freqstep) > 1
    [chunk_ms] = _option_value_from_token(copy_command, "msout")
    # WSClean predicts into the averaged copy
    predict_commands = [
        record
        for record in find_command_records(
            working_dir, operation="calibrate_1", executable="wsclean"
        )
        if "-predict" in record.command
    ]
    assert predict_commands
    assert all(record.command[-1] == chunk_ms for record in predict_commands)
    solve_commands = find_command_records(
        working_dir, operation="calibrate_1", executable="DP3", contains="solve1.type=ddecal"
    )
    assert solve_commands
    for record in solve_commands:
        assert "avg" not in _option_value_from_token(record.command, "steps")
        assert f"msin={chunk_ms}" in record.command
    assert (working_dir / "solutions" / "calibrate_1" / "field-solutions.h5").is_file()


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_wsclean_predicts_multiple_frequency_bands(
    generated_parset_path,
    single_loop_strategy_path,
    test_ms,
    tmp_path,
):
    """WSClean prediction covers every MS channel across multiple narrow bands, for
    each of two calibration chunks (one per epoch), drawing each band once."""
    later_epoch = copy_ms_to_later_epoch(test_ms, tmp_path / "later_epoch.ms")
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path),
            "input_ms": f"[{test_ms}, {later_epoch}]",
            "use_wsclean_predict": "True",
            "wsclean_predict_bw": "75000.0",
            "reweight": "False",
        },
    )
    # The calibration would otherwise average the 8 channels into one
    _set_calibration_averaging(updated_parset_path, False)

    output = run_rapthor(updated_parset_path)

    assert "Operation calibrate_1 completed" in output
    assert "Operation image_1 completed" in output
    working_dir = Path(get_working_dir_from_parset(updated_parset_path))
    copy_commands = find_command_records(
        working_dir, operation="calibrate_1", executable="DP3", contains="steps=[]"
    )
    assert len(copy_commands) == 2
    # The 8 channels are split into 3 bands, each drawn once for both chunks
    draw_commands = find_command_records(
        working_dir, operation="calibrate_1", executable="wsclean", contains="-draw-model"
    )
    assert sorted(_option_value(record.command, "-name")[-5:] for record in draw_commands) == [
        "-0000",
        "-0001",
        "-0002",
    ]
    # Match the option itself, as "-predict" can also appear in the file paths
    predict_commands = [
        record
        for record in find_command_records(
            working_dir, operation="calibrate_1", executable="wsclean"
        )
        if "-predict" in record.command
    ]
    assert predict_commands
    assert all(_option_value(record.command, "-channels-out") == "3" for record in predict_commands)
    # Each chunk's data are reordered once, by the prediction of its first facet
    chunk_measurement_sets = {record.command[-1] for record in predict_commands}
    assert len(chunk_measurement_sets) == 2
    assert sorted(
        record.command[-1]
        for record in predict_commands
        if "-reuse-reordered" not in record.command
    ) == sorted(chunk_measurement_sets)
    assert (working_dir / "solutions" / "calibrate_1" / "field-solutions.h5").is_file()
    assert sorted((working_dir / "images" / "image_1").glob("*-MFS-image.fits"))


@pytest.mark.integration
def test_prepare_frequency_only_imaging_bda_with_dp3(test_ms, tmp_path):
    """The production DP3 command preserves the configured minimum channels."""
    prepared_ms = tmp_path / "frequency_bda.ms"
    with pt.table(str(test_ms), ack=False) as table:
        starttime = convert_mjd2mvt(float(table.getcell("TIME", 0)))
        input_channel_count = table.getcell("DATA", 0).shape[0]

    command = build_prepare_imaging_data_command(
        PrepareImagingDataOptions(
            msin=str(test_ms),
            data_colname="DATA",
            msout=str(prepared_ms),
            starttime=starttime,
            ntimes=0,
            phasecenter="'[24.422081deg, 33.159759deg]'",
            freqstep=1,
            timestep=1,
            beamdir="'[24.422081deg, 33.159759deg]'",
            num_threads=2,
            steps="[bdaavg]",
            minchannels=4,
            maxinterval=6,
            timebase=0.0,
            frequencybase=1000.0,
        )
    )

    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)

    assert "steps=[bdaavg]" in command
    assert "bdaavg.timebase=0.0" in command
    assert "bdaavg.frequencybase=1000.0" in command
    assert "bdaavg.minchannels=4" in command
    assert prepared_ms.is_dir()
    with pt.table(f"{prepared_ms}::SPECTRAL_WINDOW", ack=False) as table:
        prepared_channel_counts = table.getcol("NUM_CHAN")
    assert prepared_channel_counts.min() >= 4
    assert prepared_channel_counts.min() < input_channel_count


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_frequency_only_imaging_bda(
    generated_parset_path,
    single_loop_strategy_path,
):
    """Image frequency-BDA data with WSClean and produce a primary-beam image."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path),
            "reweight": "False",
            "average_visibilities": "False",
            "bda_timebase": "0.0",
            "bda_frequencybase": "1000.0",
            "fast_freqstep_hz": "50000.0",
            "slow_freqstep_hz": "50000.0",
            # Inspect the concatenated BDA spectral windows after imaging has finished.
            "keep_temporary_files": "True",
        },
    )

    output = run_rapthor(updated_parset_path)

    assert "Operation image_1 completed" in output
    working_dir = Path(get_working_dir_from_parset(updated_parset_path))
    dp3_arguments = first_command_arguments(
        working_dir,
        operation="image_1",
        executable="DP3",
        contains="bdaavg.frequencybase",
    )
    assert dp3_arguments["steps"] == "[applybeam,shift,bdaavg]"
    assert dp3_arguments["bdaavg.timebase"] == "0.0"
    assert dp3_arguments["bdaavg.frequencybase"] == "1000.0"
    assert dp3_arguments["bdaavg.minchannels"] == "4"

    imaging_ms = working_dir / "pipelines" / "image_1" / "sector_1_concat.ms"
    with pt.table(f"{imaging_ms}::SPECTRAL_WINDOW", ack=False) as table:
        spectral_window_count = table.nrows()
        imaging_channel_counts = table.getcol("NUM_CHAN")
    assert spectral_window_count > 1
    assert imaging_channel_counts.min() >= 4

    wsclean_commands = find_command_records(
        working_dir,
        operation="image_1",
        executable="wsclean",
        contains="-reorder",
    )
    assert wsclean_commands
    assert all("-reorder" in record.command for record in wsclean_commands)
    assert all(
        "-apply-primary-beam" in record.command or "-apply-facet-beam" in record.command
        for record in wsclean_commands
    )

    primary_beam_images = sorted((working_dir / "images" / "image_1").glob("*-MFS*-image-pb.fits*"))
    assert primary_beam_images
    with fits.open(primary_beam_images[0], memmap=False) as hdul:
        image_data = next(hdu.data for hdu in hdul if hdu.data is not None)
    assert np.isfinite(image_data).any()


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_concatenates_multiple_measurement_sets(
    generated_parset_path,
    single_loop_strategy_path,
    tmp_path,
):
    """Run a small reduction where an epoch contains multiple Measurement Sets."""
    generated_parset = _read_parset(generated_parset_path)
    input_ms = Path(generated_parset["global"]["input_ms"])
    shifted_input_ms = copy_ms_to_next_band(input_ms, tmp_path / "test_shifted_frequency.ms")
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path),
            "input_ms": f"[{input_ms}, {shifted_input_ms}]",
        },
    )

    output = run_rapthor(updated_parset_path)

    assert "Operation concatenate_1 completed" in output
    assert "Operation image_1 completed" in output
    working_dir = get_working_dir_from_parset(updated_parset_path)
    concat_commands = find_command_records(
        working_dir,
        operation="concatenate_1",
        executable="DP3",
    )
    assert concat_commands


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_image_only_with_supplied_h5parm_and_skymodel(
    generated_parset_path,
    calibrate_only_strategy_path,
    image_only_strategy_path,
    tmp_path,
):
    """Produce real solutions, then run an image-only pass with supplied inputs."""
    producer_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(calibrate_only_strategy_path),
        },
    )
    run_rapthor(producer_parset_path)

    producer_working_dir = Path(get_working_dir_from_parset(producer_parset_path))
    h5parm = producer_working_dir / "solutions" / "calibrate_1" / "field-solutions.h5"
    assert h5parm.is_file(), f"No calibration h5parm was produced in {producer_working_dir}"
    skymodel = producer_working_dir / "skymodels" / "predict_1" / "predict_1_predict_skymodel.txt"
    assert skymodel.is_file(), f"No matching sky model was produced in {producer_working_dir}"

    image_only_working_dir = producer_working_dir.parent / "image-only-work"
    image_only_working_dir.mkdir()
    image_only_parset_path = update_parset_path(
        generated_parset_path,
        {
            "dir_working": str(image_only_working_dir),
            "allow_internet_access": "False",
            "strategy": str(image_only_strategy_path),
            "input_h5parm": str(h5parm),
            "input_skymodel": str(skymodel),
            "apparent_skymodel": "None",
            "regroup_input_skymodel": "False",
        },
    )

    output = run_rapthor(image_only_parset_path)

    assert "Operation calibrate_1 completed" not in output
    assert "Operation calibrate_di_1 completed" not in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    image_inputs = _image_pipeline_inputs(image_only_working_dir, "image_1")
    assert image_inputs["prepare_data_applycal_steps"] is None
    assert "applycal" not in image_inputs["prepare_data_steps"]
    assert image_inputs["h5parm"]["path"] == str(h5parm)

    _assert_wsclean_applies_h5parm(image_only_working_dir, "image_1", h5parm)


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_final_image_only_applies_previous_cycle_h5parm(
    generated_parset_path,
    calibrate_then_image_only_strategy_path,
):
    """Run selfcal, then verify the final image-only pass applies its solutions."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(calibrate_then_image_only_strategy_path),
            "reweight": "False",
        },
    )

    output = run_rapthor(updated_parset_path)

    assert "Operation calibrate_di_1 completed" in output
    assert "Operation calibrate_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation image_2 completed" in output
    assert "Operation mosaic_2 completed" in output

    working_dir = Path(get_working_dir_from_parset(updated_parset_path))
    dd_h5parm = working_dir / "solutions" / "calibrate_1" / "field-solutions.h5"
    fulljones_h5parm = working_dir / "solutions" / "calibrate_di_1" / "fulljones-solutions.h5"
    assert dd_h5parm.is_file(), f"No DD calibration h5parm was produced in {working_dir}"
    assert fulljones_h5parm.is_file(), f"No full-Jones h5parm was produced in {working_dir}"

    image_inputs = _image_pipeline_inputs(working_dir, "image_2")
    assert image_inputs["prepare_data_applycal_steps"] == "[fulljones]"
    assert "applycal" in image_inputs["prepare_data_steps"]
    assert image_inputs["prepare_data_h5parm"] is None
    assert image_inputs["h5parm"]["path"] == str(dd_h5parm)
    assert image_inputs["fulljones_h5parm"]["path"] == str(fulljones_h5parm)

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="image_2",
        executable="DP3",
        contains="applycal",
    )
    assert "applycal" in dp3_arguments["steps"]
    assert dp3_arguments["applycal.steps"] == "[fulljones]"
    assert "applycal.parmdb" not in dp3_arguments
    assert Path(dp3_arguments["applycal.fulljones.parmdb"]).resolve() == fulljones_h5parm.resolve()
    _assert_wsclean_applies_h5parm(working_dir, "image_2", dd_h5parm)


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_final_image_only_applies_dd_slow_gains_on_the_fly(
    generated_parset_path,
    dd_slow_then_image_only_strategy_path,
):
    """DD slow diagonal gains are applied by WSClean facets, not DP3 pre-apply."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(dd_slow_then_image_only_strategy_path),
            "reweight": "False",
        },
    )

    output = run_rapthor(updated_parset_path)

    assert "Operation calibrate_1 completed" in output
    assert "Operation image_2 completed" in output
    working_dir = Path(get_working_dir_from_parset(updated_parset_path))
    dd_h5parm = working_dir / "solutions" / "calibrate_1" / "field-solutions.h5"
    assert dd_h5parm.is_file(), f"No DD slow-gain h5parm was produced in {working_dir}"

    image_inputs = _image_pipeline_inputs(working_dir, "image_2")
    assert image_inputs["prepare_data_applycal_steps"] is None
    assert "applycal" not in image_inputs["prepare_data_steps"]
    assert image_inputs["prepare_data_h5parm"] is None
    assert image_inputs["h5parm"]["path"] == str(dd_h5parm)

    _assert_wsclean_applies_h5parm(working_dir, "image_2", dd_h5parm, diagonal=True)


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_final_image_only_preapplies_di_slow_and_images_with_dd(
    generated_parset_path,
    di_slow_dd_fast_then_image_only_strategy_path,
    test_ms,
):
    """DI slow gains are pre-applied before WSClean applies DD gains on the fly."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(di_slow_dd_fast_then_image_only_strategy_path),
            "reweight": "False",
        },
    )
    _disable_calibration_bda(updated_parset_path)
    input_ms_before = read_from_ms(test_ms)

    try:
        output = run_rapthor(updated_parset_path)
    finally:
        # Check the input MS even when the run fails: a DD solve that writes the
        # pre-applied data back into it breaks the later operations as well.
        assert_ms_data_and_flags_unchanged(test_ms, input_ms_before, what="The DD calibration")

    assert "Operation calibrate_di_1 completed" in output
    assert "Operation calibrate_1 completed" in output
    assert "Operation image_2 completed" in output
    working_dir = Path(get_working_dir_from_parset(updated_parset_path))
    di_h5parm = working_dir / "solutions" / "calibrate_di_1" / "di-solutions.h5"
    dd_h5parm = working_dir / "solutions" / "calibrate_1" / "field-solutions.h5"
    assert di_h5parm.is_file(), f"No DI slow-gain h5parm was produced in {working_dir}"
    assert dd_h5parm.is_file(), f"No DD calibration h5parm was produced in {working_dir}"
    # The DD solve pre-applies the DI gains, so both products must hold real
    # solutions rather than values flagged away by the slow-gain processing.
    assert_h5parm_has_solutions(di_h5parm, expected_soltabs=("amplitude000", "phase000"))
    assert_h5parm_has_solutions(dd_h5parm, expected_soltabs=("phase000",))

    image_inputs = _image_pipeline_inputs(working_dir, "image_2")
    assert image_inputs["prepare_data_applycal_steps"] == "[slowgain]"
    assert "applycal" in image_inputs["prepare_data_steps"]
    assert image_inputs["prepare_data_h5parm"]["path"] == str(di_h5parm)
    assert image_inputs["h5parm"]["path"] == str(dd_h5parm)

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="image_2",
        executable="DP3",
        contains="applycal",
    )
    assert "applycal" in dp3_arguments["steps"]
    assert dp3_arguments["applycal.steps"] == "[slowgain]"
    assert Path(dp3_arguments["applycal.parmdb"]).resolve() == di_h5parm.resolve()
    _assert_wsclean_applies_h5parm(working_dir, "image_2", dd_h5parm)

    # The DD solve pre-applies the DI slow gains with a stand-alone applycal step
    # and runs DP3 with an empty msout. Without a trailing null step DP3 writes
    # the corrected visibilities back into the input MS, which the imaging
    # operation above then corrects a second time.
    solve_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_1",
        executable="DP3",
        contains="applycal.steps",
    )
    assert "slowgain" in solve_arguments["applycal.steps"]
    assert solve_arguments["steps"].endswith(",null]")


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path",
    [
        (
            "tests/resources/integration_template.parset",
            "tests/resources/integration_true_sky.txt",
            "tests/resources/integration_apparent_sky.txt",
        )
    ],
    indirect=True,
)
def test_rapthor_run_quv_clean_disabled_image_cubes(
    generated_parset_path,
    single_loop_strategy_path,
):
    """Run final full-Stokes imaging with clean disabled and image cubes enabled."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path),
            "make_quv_images": "True",
            "disable_iquv_clean": "True",
            "save_image_cube": "True",
            "image_cube_stokes_list": "[I, Q, U, V]",
        },
    )

    output = run_rapthor(updated_parset_path)

    assert "Stokes I, Q, U, and V images will be made" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    working_dir = Path(get_working_dir_from_parset(updated_parset_path))
    assert sorted((working_dir / "images" / "image_1").glob("*_freq_cube.fits"))
    wsclean_commands = find_command_records(
        working_dir,
        operation="image_1",
        executable="wsclean",
        contains="-pol IQUV",
    )
    assert wsclean_commands
    assert any("-niter 0" in record.command_string for record in wsclean_commands)
