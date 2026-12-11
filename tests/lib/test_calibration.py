"""Tests for the calibration helpers of rapthor.lib.calibration."""

import pytest

from rapthor.lib.calibration import calibration_solve_tasks


@pytest.mark.parametrize(
    "solve_count, nodes, solves_per_task, expected_tasks",
    [
        # Every node runs a task, rather than 4 tasks of 3 that leave a node idle
        pytest.param(12, 5, 3, 5, id="one-task-per-node"),
        pytest.param(20, 5, 4, 5, id="full-tasks"),
        # Two tasks one after the other on each node, of 3 or 2 of the 24 solves
        pytest.param(24, 5, 4, 10, id="two-rounds"),
        pytest.param(3, 5, 4, 3, id="fewer-solves-than-nodes"),
        # One solve per task, as when each node runs one solve at a time
        pytest.param(12, 5, 1, 12, id="one-solve-per-task"),
    ],
)
def test_calibration_solve_tasks_spread_the_solves_evenly_over_the_nodes(
    solve_count, nodes, solves_per_task, expected_tasks
):
    tasks = calibration_solve_tasks(solve_count, nodes, solves_per_task)

    assert tasks == expected_tasks
    assert -(-solve_count // tasks) <= solves_per_task
