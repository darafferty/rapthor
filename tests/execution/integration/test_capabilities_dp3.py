"""Check the DP3 capability checks against a real DP3."""

import pytest

from rapthor.execution.capabilities import check_dp3_channel_step
from tests.conftest import file_tree_state
from tests.execution.conftest import requires_dp3

pytestmark = [pytest.mark.integration, requires_dp3]


@pytest.mark.usefixtures("requires_dp3_channel_step")
def test_dp3_channel_step_check_leaves_its_input_unchanged(test_ms):
    """The check runs on an input observation, which DP3 must not write to."""
    input_state = file_tree_state(test_ms)

    assert check_dp3_channel_step(test_ms, "DATA", "selfcal_channel_step") is None

    assert file_tree_state(test_ms) == input_state
