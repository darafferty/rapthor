import pytest

from rapthor.lib.calibration import thinned_first_channel


@pytest.mark.parametrize("channel_step, expected_first_channel", [(1, 0), (2, 0), (3, 1), (4, 1)])
def test_thinned_first_channel_is_the_middle_channel_of_each_group(
    channel_step, expected_first_channel
):
    """The middle channel of each group (the lower one for an even step) is used."""
    assert thinned_first_channel(channel_step) == expected_first_channel
