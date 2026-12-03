"""Tests for the scheduler-independent pipeline lifecycle helpers."""

from collections import namedtuple
from types import SimpleNamespace

import pytest

from rapthor.execution.pipeline.lifecycle import do_final_pass, make_report
from rapthor.lib.strategy import set_selfcal_strategy


def _field(parset, cycle_number):
    return SimpleNamespace(
        parset=parset,
        cycle_number=cycle_number,
        do_check=False,
        selfcal_state=SimpleNamespace(diverged=False, failed=False),
        make_quv_images=False,
    )


@pytest.mark.parametrize("generate_initial_skymodel", [True, False])
def test_do_final_pass_runs_the_narrower_final_cycle_of_the_selfcal_strategy(
    field, generate_initial_skymodel
):
    """The final 4 MHz cycle differs from selfcal, whatever data it uses."""
    field.parset["strategy"] = "selfcal"
    field.parset["generate_initial_skymodel"] = generate_initial_skymodel
    field.parset["final_data_fraction"] = 1.0
    strategy_steps = set_selfcal_strategy(field)
    selfcal_steps, final_step = strategy_steps[:-1], strategy_steps[-1]

    assert do_final_pass(_field(field.parset, len(selfcal_steps)), selfcal_steps, final_step)


SelfcalState = namedtuple("SelfcalState", ["converged", "diverged", "failed"])


@pytest.mark.parametrize(
    "selfcal_state, selfcal_cycle_number, do_final, expected",
    [
        pytest.param(None, None, True, "No selfcal performed.", id="no-selfcal"),
        pytest.param(
            SelfcalState(True, False, False),
            3,
            True,
            "Selfcal converged in cycle 3 and a further, final cycle was done.",
            id="converged-final",
        ),
        pytest.param(
            SelfcalState(True, False, False),
            3,
            False,
            "Selfcal converged in cycle 3. A final cycle was not done as it was not needed.",
            id="converged-no-final",
        ),
        pytest.param(
            SelfcalState(False, False, False),
            8,
            True,
            "Selfcal did not converge by cycle 8. A final cycle was done.",
            id="not-converged",
        ),
        pytest.param(
            None,
            2,
            True,
            "Selfcal convergence was not checked in its last cycle (cycle 2). "
            "A final cycle was done.",
            id="not-checked",
        ),
        pytest.param(
            SelfcalState(False, True, False),
            4,
            False,
            "Selfcal diverged in cycle 4. The final cycle was therefore skipped.",
            id="diverged",
        ),
        pytest.param(
            SelfcalState(False, False, True),
            4,
            False,
            "Selfcal failed due to excessively high noise in cycle 4. "
            "The final cycle was therefore skipped.",
            id="failed",
        ),
    ],
)
def test_make_report_describes_the_selfcal_result(
    tmp_path, selfcal_state, selfcal_cycle_number, do_final, expected
):
    """The report describes selfcal, not the final cycles, which can be repeated."""
    field = SimpleNamespace(
        selfcal_state=selfcal_state,
        selfcal_cycle_number=selfcal_cycle_number,
        do_final=do_final,
        cycle_number=(selfcal_cycle_number or 0) + 2,
        calibration_diagnostics=[],
        imaging_sectors=[],
    )
    outfile = tmp_path / "diagnostics.txt"

    make_report(field, str(outfile))

    assert outfile.read_text().splitlines()[1] == f"  {expected}"
