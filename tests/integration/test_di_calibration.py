import subprocess
from pathlib import Path

import pytest

from .conftest import make_strategy_step
from .utils import (
    assert_h5parm_has_solutions,
    assert_ms_data_and_flags_unchanged,
    first_command_arguments,
    get_working_dir_from_parset,
    read_from_ms,
    run_rapthor,
    update_parset_path,
)


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path,single_loop_strategy_with_calibration_strategy",
    [
        (
            (
                "tests/resources/integration_template.parset",
                "tests/resources/integration_true_sky.txt",
                "tests/resources/integration_apparent_sky.txt",
            ),
            {"di": ["fast_phase"], "dd": []},
        )
    ],
    indirect=["generated_parset_path", "single_loop_strategy_with_calibration_strategy"],
)
def test_rapthor_run_single_loop_calibrate_di_fast_phase(
    generated_parset_path, single_loop_strategy_with_calibration_strategy
):
    """Test a single selfcal loop with DP3 when only fast phase
    direction-independent calibration is specified in the
    strategy.
    """

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_with_calibration_strategy),
        },
    )

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation calibrate_di_1 completed" in output
    assert "Operation predict_di_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_di_1",
        executable="DP3",
    )

    assert "steps" in dp3_arguments
    assert "solve1.directions" not in dp3_arguments, "Expected only direction independent run"
    assert "solve1" in dp3_arguments["steps"]
    assert "solve2" not in dp3_arguments["steps"]
    assert "solve3" not in dp3_arguments["steps"]
    assert "solve4" not in dp3_arguments["steps"]
    assert "bdaavg" not in dp3_arguments["steps"]
    assert "scalarphase" in dp3_arguments["solve1.mode"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path,single_loop_strategy_with_calibration_strategy",
    [
        (
            (
                "tests/resources/integration_template.parset",
                "tests/resources/integration_true_sky.txt",
                "tests/resources/integration_apparent_sky.txt",
            ),
            {"di": ["slow_gains"], "dd": []},
        )
    ],
    indirect=["generated_parset_path", "single_loop_strategy_with_calibration_strategy"],
)
def test_rapthor_run_single_loop_calibrate_di_slow_gains(
    generated_parset_path, single_loop_strategy_with_calibration_strategy
):
    """Test a single selfcal loop with DP3 when only slow gains
    direction-independent calibration is specified in the
    strategy.
    """

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_with_calibration_strategy),
        },
    )

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation calibrate_di_1 completed" in output
    assert "Operation predict_di_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_di_1",
        executable="DP3",
    )

    assert "steps" in dp3_arguments
    assert "solve1.directions" not in dp3_arguments, "Expected only direction independent run"
    assert "solve1" in dp3_arguments["steps"]
    assert "solve2" not in dp3_arguments["steps"]
    assert "solve3" not in dp3_arguments["steps"]
    assert "solve4" not in dp3_arguments["steps"]
    assert "bdaavg" not in dp3_arguments["steps"]
    assert "diagonal" in dp3_arguments["solve1.mode"]
    assert "slow_gains_di_0.h5parm" == dp3_arguments["solve1.h5parm"]
    assert int(dp3_arguments["solve1.solint"]) == 60  # 600 s strategy interval / 10 s samples
    # The processed DI product is what later operations pre-apply, so it must
    # hold real gains rather than solutions flagged away by the processing.
    assert_h5parm_has_solutions(
        Path(working_dir) / "solutions" / "calibrate_di_1" / "di-solutions.h5",
        expected_soltabs=("amplitude000", "phase000"),
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path,single_loop_strategy_with_calibration_strategy",
    [
        (
            (
                "tests/resources/integration_template.parset",
                "tests/resources/integration_true_sky.txt",
                "tests/resources/integration_apparent_sky.txt",
            ),
            {"di": ["slow_gains"], "dd": []},
        )
    ],
    indirect=["generated_parset_path", "single_loop_strategy_with_calibration_strategy"],
)
def test_rapthor_run_di_slow_gains_on_data_corrected_by_supplied_fulljones(
    generated_parset_path, single_loop_strategy_with_calibration_strategy, tmp_path
):
    """Test that a DI solve is done on data corrected by a supplied full-Jones file.

    A first run makes the full-Jones solutions, which a second run is given.
    """
    fulljones_strategy_path = tmp_path / "fulljones_strategy.py"
    fulljones_strategy_path.write_text(
        "strategy_steps = "
        + str(
            [
                make_strategy_step(
                    do_calibrate=True,
                    do_image=False,
                    calibration_strategy={"di": ["full_jones"], "dd": []},
                )
            ]
        )
    )
    first_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(fulljones_strategy_path),
        },
    )
    run_rapthor(first_parset_path)
    fulljones_h5parm = (
        Path(get_working_dir_from_parset(first_parset_path))
        / "solutions"
        / "calibrate_di_1"
        / "fulljones-solutions.h5"
    )
    assert fulljones_h5parm.is_file()

    working_dir = tmp_path / "with_supplied_fulljones"
    second_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_with_calibration_strategy),
            "dir_working": str(working_dir),
            "input_fulljones_h5parm": str(fulljones_h5parm),
        },
    )
    output = run_rapthor(second_parset_path)
    assert "Operation calibrate_di_1 completed" in output
    assert "Operation image_1 completed" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_di_1",
        executable="DP3",
    )
    assert dp3_arguments["steps"] == "[applycal,solve1,null]"
    assert dp3_arguments["applycal.steps"] == "[fulljones]"
    assert Path(dp3_arguments["applycal.fulljones.parmdb"]).resolve() == fulljones_h5parm.resolve()
    assert "diagonal" in dp3_arguments["solve1.mode"]
    assert_h5parm_has_solutions(
        working_dir / "solutions" / "calibrate_di_1" / "di-solutions.h5",
        expected_soltabs=("amplitude000", "phase000"),
    )

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="image_1",
        executable="DP3",
        contains="applycal",
    )
    assert dp3_arguments["applycal.steps"].startswith("[fulljones,")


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
def test_rapthor_run_di_fast_phase_medium_phase(
    generated_parset_path, single_loop_strategy_path_calibrate_di_fast_medium_phase
):
    """
    Test a single selfcal loop with DP3.
    DI fast_phase and medium_phase solves are performed
    """

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path_calibrate_di_fast_medium_phase),
        },
    )

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation calibrate_di_1 completed" in output
    assert "Operation predict_di_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_di_1",
        executable="DP3",
    )

    assert "steps" in dp3_arguments
    assert "solve1" in dp3_arguments["steps"]
    assert "solve2" in dp3_arguments["steps"]
    assert "solve3" not in dp3_arguments["steps"]
    assert "fast_phase_di_0.h5parm" == dp3_arguments["solve1.h5parm"]
    assert "medium1_phase_di_0.h5parm" == dp3_arguments["solve2.h5parm"]
    assert "scalarphase" == dp3_arguments["solve1.mode"]
    assert "scalarphase" == dp3_arguments["solve2.mode"]
    assert int(dp3_arguments["solve1.solint"]) < int(dp3_arguments["solve2.solint"])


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
def test_rapthor_run_di_fast_phase_medium_slow(
    generated_parset_path, single_loop_strategy_path_calibrate_di_fast_medium_slow
):
    """
    Test a single selfcal loop with DP3.
    DI fast_phase, medium_phase, and slow gains solves are performed
    """

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path_calibrate_di_fast_medium_slow),
        },
    )

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation calibrate_di_1 completed" in output
    assert "Operation predict_di_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_di_1",
        executable="DP3",
    )

    assert "steps" in dp3_arguments
    assert "solve1" in dp3_arguments["steps"]
    assert "solve2" in dp3_arguments["steps"]
    assert "solve3" in dp3_arguments["steps"]
    assert "fast_phase_di_0.h5parm" == dp3_arguments["solve1.h5parm"]
    assert "medium1_phase_di_0.h5parm" == dp3_arguments["solve2.h5parm"]
    assert "slow_gains_di_0.h5parm" == dp3_arguments["solve3.h5parm"]
    assert "scalarphase" == dp3_arguments["solve1.mode"]
    assert "scalarphase" == dp3_arguments["solve2.mode"]
    assert "diagonal" == dp3_arguments["solve3.mode"]
    assert "solve3.solint" in dp3_arguments
    assert int(dp3_arguments["solve1.solint"]) < int(dp3_arguments["solve2.solint"])
    assert int(dp3_arguments["solve2.solint"]) < int(dp3_arguments["solve3.solint"])


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path,single_loop_strategy_with_calibration_strategy",
    [
        (
            (
                "tests/resources/integration_template.parset",
                "tests/resources/integration_true_sky.txt",
                "tests/resources/integration_apparent_sky.txt",
            ),
            {"di": ["full_jones"], "dd": []},
        )
    ],
    indirect=["generated_parset_path", "single_loop_strategy_with_calibration_strategy"],
)
def test_rapthor_run_single_loop_calibrate_di_full_jones(
    generated_parset_path, single_loop_strategy_with_calibration_strategy
):
    """Test a single selfcal loop with DP3 when only full-Jones
    direction-independent calibration is specified in the
    strategy, and that all operations of the loop complete.
    """

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_with_calibration_strategy),
        },
    )

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)

    command = ["rapthor", str(updated_parset_path)]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    assert "Operation predict_di_1 completed" in output
    assert "Operation calibrate_di_1 completed" in output
    assert "Operation predict_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    dp3_arguments = first_command_arguments(
        working_dir,
        operation="calibrate_di_1",
        executable="DP3",
    )

    assert "steps" in dp3_arguments
    assert "solve1.directions" not in dp3_arguments, "Expected only direction independent run"
    assert "solve1" in dp3_arguments["steps"]
    assert "solve2" not in dp3_arguments["steps"]
    assert "solve3" not in dp3_arguments["steps"]
    assert "solve4" not in dp3_arguments["steps"]
    assert "bdaavg" not in dp3_arguments["steps"]
    assert "fulljones" in dp3_arguments["solve1.mode"]


@pytest.mark.integration
@pytest.mark.parametrize(
    "generated_parset_path,single_loop_strategy_with_calibration_strategy,expected_order",
    [
        (
            (
                "tests/resources/integration_template.parset",
                "tests/resources/integration_true_sky.txt",
                "tests/resources/integration_apparent_sky.txt",
            ),
            {"di": ["full_jones"], "dd": ["fast_phase"]},
            ["predict_di_1", "calibrate_di_1", "calibrate_1"],
        ),
        (
            (
                "tests/resources/integration_template.parset",
                "tests/resources/integration_true_sky.txt",
                "tests/resources/integration_apparent_sky.txt",
            ),
            {"dd": ["fast_phase"], "di": ["full_jones"]},
            ["calibrate_1", "predict_di_1", "calibrate_di_1"],
        ),
    ],
    indirect=["generated_parset_path", "single_loop_strategy_with_calibration_strategy"],
)
def test_rapthor_run_mixed_di_dd_order(
    generated_parset_path,
    single_loop_strategy_with_calibration_strategy,
    expected_order,
    test_ms,
):
    """Test mixed DI/DD calibration order and branch-to-branch solution application."""

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_with_calibration_strategy),
        },
    )

    working_dir = get_working_dir_from_parset(updated_parset_path)
    print("---Rapthor working dir: ", working_dir)
    input_ms_before = read_from_ms(test_ms)

    command = ["rapthor", str(updated_parset_path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    finally:
        # Check the input MS even when the run fails: a solve that writes the
        # pre-applied data back into it breaks the later operations as well.
        assert_ms_data_and_flags_unchanged(test_ms, input_ms_before)
    output = f"{result.stdout}\n{result.stderr}"
    assert result.returncode == 0, f"Rapthor failed with output:\n{output}"
    for operation in expected_order:
        assert f"Operation {operation} completed" in output
    operation_positions = [
        output.index(f"Operation {operation} completed") for operation in expected_order
    ]
    assert operation_positions == sorted(operation_positions)
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    assert "Rapthor has finished :)" in output

    if expected_order[0] == "predict_di_1":
        dp3_arguments = first_command_arguments(
            working_dir,
            operation="calibrate_1",
            executable="DP3",
        )
        assert "applycal" in dp3_arguments["steps"]
        assert "fulljones" in dp3_arguments["applycal.steps"]
        # The pre-apply runs DP3 with an empty msout, so the chain must end with
        # a null step or DP3 writes the corrected visibilities into the input MS.
        assert dp3_arguments["steps"].endswith(",null]")
    else:
        dp3_arguments = first_command_arguments(
            working_dir,
            operation="predict_di_1",
            executable="DP3",
        )
        assert "fastphase" in dp3_arguments["predict.applycal.steps"]
