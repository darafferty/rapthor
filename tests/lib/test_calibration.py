"""Tests for the calibration helpers of rapthor.lib.calibration."""

import pytest

from rapthor.lib.calibration import (
    calibration_solve_task_sizes,
    calibration_solve_tasks,
    channel_block_selections,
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


@pytest.mark.parametrize(
    "cells, blocks, margin, cell, expected_selections",
    [
        pytest.param(
            8, 4, 0, 1, [(0, 2, 0, 2), (2, 2, 2, 4), (4, 2, 4, 6), (6, 2, 6, 8)], id="no-margin"
        ),
        # The first blocks take one cell more, and the margins stop at the edges of
        # the band
        pytest.param(
            7, 3, 1, 1, [(0, 4, 0, 3), (2, 4, 3, 5), (4, 3, 5, 7)], id="uneven-with-margins"
        ),
        # The selections are in channels: 3 per cell
        pytest.param(4, 2, 1, 3, [(0, 9, 0, 6), (3, 9, 6, 12)], id="cells-of-three-channels"),
        pytest.param(
            3, 5, 0, 1, [(0, 1, 0, 1), (1, 1, 1, 2), (2, 1, 2, 3)], id="more-blocks-than-cells"
        ),
        # The middle block would read the whole band, so the split gains nothing
        pytest.param(6, 3, 2, 1, [(0, 6, 0, 6)], id="margins-reach-the-whole-band"),
        pytest.param(6, 1, 2, 1, [(0, 6, 0, 6)], id="one-block"),
    ],
)
def test_channel_block_selections_keep_whole_cells_and_read_margins(
    cells, blocks, margin, cell, expected_selections
):
    selections = channel_block_selections(cells, blocks, margin, cell)

    assert selections == expected_selections
    # The kept ranges partition the band in order
    assert [kept_first for _, _, kept_first, _ in selections] == [
        0,
        *(kept_stop for _, _, _, kept_stop in selections[:-1]),
    ]
    assert all(
        first <= kept_first and kept_stop <= first + count
        for first, count, kept_first, kept_stop in selections
    )
