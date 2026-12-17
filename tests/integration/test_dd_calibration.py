import configparser
import subprocess
from pathlib import Path

import casacore.tables as pt
import numpy as np
import pytest
from losoto.h5parm import h5parm

from rapthor.execution.commands import normalize_command

from .utils import (
    assert_h5parm_has_solutions,
    find_command_records,
    first_command_arguments,
    get_working_dir_from_parset,
    run_rapthor,
    update_parset_path,
)

# The 1 MHz slow-gain interval of the template covers all 8 channels (24 kHz
# wide) of the test MS
SLOW_SOLINT_CHANNELS = 8


def _phases(path):
    with h5parm(str(path), readonly=True) as solutions:
        return solutions.getSolset("sol000").getSoltab("phase000").val


def _set_calibration_averaging(parset_path, average_visibilities):
    """Turn the averaging before the calibration solves on or off.

    The integration template only sets the imaging average_visibilities option,
    which update_parset_path would change instead, so the calibration one is set
    here.
    """
    parset = configparser.ConfigParser()
    parset.read(parset_path)
    parset["calibration"]["average_visibilities"] = str(average_visibilities)
    with Path(parset_path).open("w") as fp:
        parset.write(fp)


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
def test_rapthor_run_dd_fast_phase_medium_phase(generated_parset_path, single_loop_strategy_path):
    """Test a single selfcal loop with DP3.
    DD calibration fast gains and medium gains are performed.

    This is the default single-loop run (peel_bright_sources off and
    shared_facet_rw off), so it also checks that bright-source peeling does
    not run; keep it the only test with these default settings.
    """

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path),
        },
    )

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation calibrate_1 completed" in output
    assert "Operation predict_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_1",
        executable="DP3",
    )

    assert "steps" in dp3_arguments
    assert "solve1" in dp3_arguments["steps"]
    assert "solve2" in dp3_arguments["steps"]
    assert "solve3" not in dp3_arguments["steps"]
    assert "fast_phase_0.h5parm" == dp3_arguments["solve1.h5parm"]
    assert "medium1_phase_0.h5parm" == dp3_arguments["solve2.h5parm"]
    assert "scalarphase" == dp3_arguments["solve1.mode"]
    assert "scalarphase" == dp3_arguments["solve2.mode"]
    assert int(dp3_arguments["solve1.solint"]) < int(dp3_arguments["solve2.solint"])

    # The medium phases must reach the active solutions, not only the fast phases
    solutions = Path(working_dir) / "solutions" / "calibrate_1"
    assert not np.array_equal(
        _phases(solutions / "field-solutions.h5"),
        _phases(solutions / "field-solutions-fast-phase.h5"),
        equal_nan=True,
    )

    restore_commands = find_command_records(
        working_dir,
        operation="image_1",
        executable="wsclean",
        contains="-restore-list",
    )
    assert restore_commands == [], (
        "WSClean restore commands should not run when bright-source peeling is disabled"
    )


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
def test_rapthor_run_dd_fast_medium_slow_gains(
    generated_parset_path, single_loop_strategy_path_fast_medium_slow
):
    """Test a single selfcal loop with DP3.
    DD calibration fast gains, medium gains, and slow gains are performed
    """

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path_fast_medium_slow),
        },
    )

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation calibrate_1 completed" in output
    assert "Operation predict_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_1",
        executable="DP3",
    )

    assert "steps" in dp3_arguments
    assert "solve1" in dp3_arguments["steps"]
    assert "solve2" in dp3_arguments["steps"]
    assert "solve3" in dp3_arguments["steps"]
    assert "solve4" in dp3_arguments["steps"]
    assert "fast_phase_0.h5parm" == dp3_arguments["solve1.h5parm"]
    assert "medium1_phase_0.h5parm" == dp3_arguments["solve2.h5parm"]
    assert "slow_gain_0.h5parm" == dp3_arguments["solve3.h5parm"]
    assert "medium2_phase_0.h5parm" == dp3_arguments["solve4.h5parm"]
    assert "scalarphase" == dp3_arguments["solve1.mode"]
    assert "scalarphase" == dp3_arguments["solve2.mode"]
    assert "diagonal" == dp3_arguments["solve3.mode"]
    assert "scalarphase" == dp3_arguments["solve4.mode"]
    assert int(dp3_arguments["solve1.solint"]) < int(dp3_arguments["solve2.solint"])
    assert int(dp3_arguments["solve2.solint"]) < int(dp3_arguments["solve3.solint"])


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
@pytest.mark.parametrize("average_visibilities", [True, False], ids=["averaged", "unaveraged"])
def test_rapthor_run_dd_slow_gains(
    generated_parset_path, single_loop_strategy_path_calibrate_dd_slow, average_visibilities
):
    """Test a single selfcal loop with DP3.
    DD calibration slow gains are performed, with and without averaging the
    visibilities before the solve
    """

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path_calibrate_dd_slow),
        },
    )
    _set_calibration_averaging(updated_parset_path, average_visibilities)

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation calibrate_1 completed" in output
    assert "Operation predict_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_1",
        executable="DP3",
    )

    assert "steps" in dp3_arguments
    assert "solve1" in dp3_arguments["steps"]
    assert "solve2" not in dp3_arguments["steps"]
    assert "solve3" not in dp3_arguments["steps"]
    assert "slow_gain_0.h5parm" == dp3_arguments["solve1.h5parm"]
    assert "diagonal" == dp3_arguments["solve1.mode"]

    # DP3 counts the solution intervals in the samples that reach the solve, so
    # after averaging they shrink by the averaging steps
    steps = dp3_arguments["steps"].strip("[]").split(",")
    if average_visibilities:
        assert steps[0] == "avg", "The averaging must come before every other step"
        timestep = int(dp3_arguments["avg.timestep"])
        freqstep = int(dp3_arguments["avg.freqstep"])
        assert timestep > 1, "Expected the 10 s samples to be averaged in time"
    else:
        assert "avg" not in steps
        assert "avg.timestep" not in dp3_arguments
        assert "avg.freqstep" not in dp3_arguments
        timestep = freqstep = 1
    # 600 s strategy interval / 10 s samples
    assert int(dp3_arguments["solve1.solint"]) * timestep == 60
    assert int(dp3_arguments["solve1.nchan"]) * freqstep == SLOW_SOLINT_CHANNELS


@pytest.mark.integration
@pytest.mark.usefixtures("requires_dp3_channel_step")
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
def test_rapthor_run_thins_the_selfcal_channels(
    generated_parset_path, calibrate_then_image_only_strategy_path
):
    """Selfcal solves the DD terms and images on every second channel, and the DI
    full-Jones terms on all channels; the final cycle images all channels with the
    solutions of the thinned selfcal. The imaging data are averaged with BDA, with the
    frequency base divided by the channel step when they are thinned."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(calibrate_then_image_only_strategy_path),
            # The BDA options of the imaging
            "bda_timebase": "20000.0",
            "bda_frequencybase": "1000.0",
        },
    )
    parset = configparser.ConfigParser()
    parset.read(updated_parset_path)
    parset["global"]["selfcal_channel_step"] = "2"
    with Path(updated_parset_path).open("w") as fp:
        parset.write(fp)
    # Without averaging, the 8-channel solution intervals and imaging channels allow
    # a channel step of 2, and the reader thins the data
    _set_calibration_averaging(updated_parset_path, False)

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation image_2 completed" in output
    assert "Rapthor has finished :)" in output

    for operation, thinned in [
        ("calibrate_1", True),
        ("calibrate_di_1", False),
        ("image_1", True),
        ("image_2", False),
    ]:
        dp3_arguments = first_command_arguments(
            working_dir, operation=operation, executable="DP3", contains="msin.starttime"
        )
        assert dp3_arguments.get("msin.chanstep") == ("2" if thinned else None), operation
        if operation.startswith("image"):
            assert "bdaavg" in dp3_arguments["steps"], operation
            assert float(dp3_arguments["bdaavg.frequencybase"]) == (500.0 if thinned else 1000.0)
    # Thinned data are averaged with BDA before the solves, with the default frequency
    # base of 5000 m divided by the channel step
    calibrate_arguments = first_command_arguments(
        working_dir, operation="calibrate_1", executable="DP3"
    )
    assert "bdaavg" in calibrate_arguments["steps"]
    assert float(calibrate_arguments["bdaavg.timebase"]) > 0.0
    assert float(calibrate_arguments["bdaavg.frequencybase"]) == 2500.0
    # The thinned DD solves apply the DI full-Jones solutions, which were solved on all
    # channels before them, to the channels kept
    assert "fulljones" in calibrate_arguments["applycal.steps"]
    assert "calibrate_di_1" in calibrate_arguments["applycal.fulljones.parmdb"]
    # The 4 channels kept give at most 4 output channels
    wsclean_records = find_command_records(
        working_dir, operation="image_1", executable="wsclean", contains="-channels-out"
    )
    tokens = normalize_command(wsclean_records[0].command)
    assert int(tokens[tokens.index("-channels-out") + 1]) <= 4


@pytest.mark.integration
@pytest.mark.usefixtures("requires_dp3_channel_step")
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
    "max_nodes, solves_per_node, expected_threads, expected_logs",
    [
        pytest.param(
            2, 1, "6", ["solve_chunk_1_set_1.log", "solve_chunk_1_set_2.log"], id="two-nodes"
        ),
        # The sets run at once in one task, which gives each half the threads
        pytest.param(
            1,
            2,
            "3",
            [
                "solve_chunk_1_sets_1-2_chunk_1_set_1.log",
                "solve_chunk_1_sets_1-2_chunk_1_set_2.log",
            ],
            id="two-solves-per-node",
        ),
    ],
)
def test_rapthor_run_splits_the_dd_solves_into_channel_sets(
    generated_parset_path,
    calibrate_then_image_only_strategy_path,
    test_ms,
    max_nodes,
    solves_per_node,
    expected_threads,
    expected_logs,
):
    """The DD solves of the selfcal cycle run as two channel sets of every second
    channel, whose solutions are merged into one solution interval centred on the
    band, as for a solve of all channels; the DI full-Jones solves use all channels."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(calibrate_then_image_only_strategy_path),
        },
    )
    parset = configparser.ConfigParser()
    parset.read(updated_parset_path)
    parset["calibration"]["calibration_channel_sets"] = "2"
    # The single time chunk leaves room for the second set on a second node, or
    # beside the first set on the same node
    parset["cluster"]["max_nodes"] = str(max_nodes)
    parset["cluster"]["calibration_solves_per_node"] = str(solves_per_node)
    with Path(updated_parset_path).open("w") as fp:
        parset.write(fp)
    # Without averaging, the 8-channel solution intervals allow 2 sets of 4 channels
    _set_calibration_averaging(updated_parset_path, False)

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)
    run_rapthor(updated_parset_path)

    set_commands = find_command_records(
        working_dir, operation="calibrate_1", executable="DP3", contains="msin.chanstep"
    )
    assert sorted(
        (
            record.arguments["msin.startchan"],
            record.arguments["msin.chanstep"],
            record.arguments["solve1.h5parm"],
            record.arguments["solve1.nchan"],
        )
        for record in set_commands
    ) == [
        ("0", "2", "fast_phase_0_set0.h5parm", "4"),
        ("1", "2", "fast_phase_0_set1.h5parm", "4"),
    ]
    assert all(record.arguments["numthreads"] == expected_threads for record in set_commands)
    assert all(
        (Path(working_dir) / "logs" / "calibrate_1" / name).is_file() for name in expected_logs
    )
    # The data of the sets are averaged with BDA, with the frequency base divided by
    # the number of sets
    assert all("bdaavg" in record.arguments["steps"] for record in set_commands)
    assert all(float(record.arguments["bdaavg.frequencybase"]) == 2500.0 for record in set_commands)
    di_arguments = first_command_arguments(
        working_dir, operation="calibrate_di_1", executable="DP3"
    )
    assert "msin.chanstep" not in di_arguments

    # The set h5parms are removed once they are merged
    assert not list((Path(working_dir) / "pipelines" / "calibrate_1").glob("*_set*.h5parm"))
    solutions = Path(working_dir) / "solutions" / "calibrate_1" / "field-solutions.h5"
    assert_h5parm_has_solutions(solutions, expected_soltabs=["phase000"])
    with pt.table(f"{test_ms}/SPECTRAL_WINDOW", ack=False) as spectral_window:
        frequencies = spectral_window.getcol("CHAN_FREQ")[0]
    with h5parm(str(solutions), readonly=True) as merged:
        merged_frequencies = merged.getSolset("sol000").getSoltab("phase000").freq[:]
    np.testing.assert_allclose(merged_frequencies, [np.mean(frequencies)])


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
def test_rapthor_run_splits_the_dd_solves_into_channel_blocks(
    generated_parset_path, calibrate_then_image_only_strategy_path, test_ms
):
    """The DD solves of the selfcal cycle run as two blocks of consecutive channels,
    read with the standard DP3 options, whose solutions are joined into the solution
    intervals of a solve of all channels."""
    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(calibrate_then_image_only_strategy_path),
        },
    )
    parset = configparser.ConfigParser()
    parset.read(updated_parset_path)
    parset["calibration"]["calibration_channel_sets"] = "2"
    parset["calibration"]["calibration_channel_split"] = "blocks"
    # The smoothing of the 8-channel band reaches past its middle, so any margin
    # would make each block read the whole band and the solves would not be split
    parset["calibration"]["calibration_channel_block_margin"] = "0"
    # Two solution intervals of 4 channels, one per block
    parset["calibration"]["fast_freqstep_hz"] = "97656.25"
    parset["cluster"]["max_nodes"] = "1"
    parset["cluster"]["calibration_solves_per_node"] = "2"
    with Path(updated_parset_path).open("w") as fp:
        parset.write(fp)
    _set_calibration_averaging(updated_parset_path, False)

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)
    run_rapthor(updated_parset_path)

    block_commands = find_command_records(
        working_dir, operation="calibrate_1", executable="DP3", contains="_set"
    )
    assert sorted(
        (
            record.arguments["msin.startchan"],
            record.arguments["msin.nchan"],
            record.arguments["solve1.h5parm"],
            record.arguments["solve1.nchan"],
        )
        for record in block_commands
    ) == [
        ("0", "4", "fast_phase_0_set0.h5parm", "4"),
        ("4", "4", "fast_phase_0_set1.h5parm", "4"),
    ]
    assert not any("msin.chanstep" in record.arguments for record in block_commands)

    assert not list((Path(working_dir) / "pipelines" / "calibrate_1").glob("*_set*.h5parm"))
    solutions = Path(working_dir) / "solutions" / "calibrate_1" / "field-solutions.h5"
    assert_h5parm_has_solutions(solutions, expected_soltabs=["phase000"])
    with pt.table(f"{test_ms}/SPECTRAL_WINDOW", ack=False) as spectral_window:
        frequencies = spectral_window.getcol("CHAN_FREQ")[0]
    with h5parm(str(solutions), readonly=True) as joined:
        joined_frequencies = joined.getSolset("sol000").getSoltab("phase000").freq[:]
    np.testing.assert_allclose(joined_frequencies, frequencies.reshape(2, 4).mean(axis=1))
