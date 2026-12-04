"""Integration tests for the shared_facet_rw feature."""

import pytest

from .utils import (
    find_command_records,
    first_command_arguments,
    get_working_dir_from_parset,
    run_rapthor,
    update_parset_path,
)


@pytest.mark.integration
# The shared_facet_rw=False case is the default single-loop run, which
# tests/integration/test_dd_calibration.py checks.
@pytest.mark.parametrize(
    "shared_facet_rw",
    [
        pytest.param(False, id="shared_facet_rw_false"),
        pytest.param(True, id="shared_facet_rw_true"),
    ],
)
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
def test_rapthor_run_single_loop(generated_parset_path, single_loop_strategy_path):
    """Test a single self-calibration loop end to end with shared facet I/O, for
    data averaged in frequency with BDA."""

    updated_parset_path = update_parset_path(
        generated_parset_path,
        {
            "allow_internet_access": "False",
            "strategy": str(single_loop_strategy_path),
            # Keep the three patches of the input sky model, so that there are
            # as many facets as parallel gridding tasks and sharing is used
            "regroup_input_skymodel": "False",
            "shared_facet_rw": "True",
            # Average the imaging data in frequency with BDA, as by default. WSClean
            # shares facet I/O for such data since November 2026 (MERL-315). The
            # other options are those of test_rapthor_run_frequency_only_imaging_bda
            "reweight": "False",
            "average_visibilities": "False",
            "bda_timebase": "0.0",
            "bda_frequencybase": "1000.0",
            "fast_freqstep_hz": "50000.0",
            "slow_freqstep_hz": "50000.0",
        },
    )

    output = run_rapthor(updated_parset_path)

    assert "Operation calibrate_1 completed" in output
    assert "Operation image_1 completed" in output
    assert "Operation mosaic_1 completed" in output
    working_dir = get_working_dir_from_parset(updated_parset_path)
    dp3_arguments = first_command_arguments(
        working_dir,
        operation="image_1",
        executable="DP3",
        contains="bdaavg.frequencybase",
    )
    assert dp3_arguments["bdaavg.frequencybase"] == "1000.0"
    wsclean_commands = find_command_records(
        working_dir,
        operation="image_1",
        executable="wsclean",
        contains="-facet-regions",
    )
    assert wsclean_commands
    for record in wsclean_commands:
        assert "-shared-facet-reads" in record.command
        assert "-shared-facet-writes" in record.command
