"""Tests for the calibration helpers of rapthor.lib.calibration."""

import pytest

from rapthor.lib.calibration import (
    calibration_solve_task_sizes,
    calibration_solve_tasks,
    thinned_first_channel,
)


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


@pytest.mark.parametrize("channel_step, expected_first_channel", [(1, 0), (2, 0), (3, 1), (4, 1)])
def test_thinned_first_channel_is_the_middle_channel_of_each_group(
    channel_step, expected_first_channel
):
    """The middle channel of each group (the lower one for an even step) is used."""
    assert thinned_first_channel(channel_step) == expected_first_channel


@pytest.mark.parametrize(
    "solve_count, tasks, expected_sizes",
    [
        pytest.param(12, 5, [3, 3, 2, 2, 2], id="first-tasks-take-one-more"),
        pytest.param(12, 4, [3, 3, 3, 3], id="even"),
        pytest.param(3, 3, [1, 1, 1], id="one-solve-each"),
    ],
)
def test_calibration_solve_task_sizes_spread_the_solves_evenly(solve_count, tasks, expected_sizes):
    assert calibration_solve_task_sizes(solve_count, tasks) == expected_sizes
