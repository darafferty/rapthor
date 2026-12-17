"""Tests for DP3 calibration memory assessment and enforcement."""

import logging
from types import SimpleNamespace

import pytest

from rapthor.lib import calibration_memory
from rapthor.lib.calibration_memory import (
    CalibrationMemoryRiskError,
    check_calibration_memory,
)


def _observation(
    name="observation.ms",
    *,
    channels=2,
    stations=2,
    sampling_interval=4,
    parameters=None,
):
    return SimpleNamespace(
        name=name,
        numchannels=channels,
        stations=[f"station-{index}" for index in range(stations)],
        timepersample=sampling_interval,
        parameters=parameters if parameters is not None else {},
    )


def _field(
    *,
    observations=None,
    calibration_strategy=None,
    fail_on_risk=False,
    memory_limit_gb=0,
):
    return SimpleNamespace(
        observations=observations if observations is not None else [_observation()],
        calibration_strategy=calibration_strategy,
        do_calibrate=True,
        generate_screens=False,
        use_wsclean_predict=False,
        fast_timestep_sec=8,
        medium_timestep_sec=12,
        slow_timestep_sec=16,
        fulljones_timestep_sec=20,
        max_directions=5,
        parset={
            "cluster_specific": {
                "fail_on_calibration_oom_risk": fail_on_risk,
                "mem_per_node_gb": memory_limit_gb,
            }
        },
    )


def _step(**overrides):
    step = {
        "do_calibrate": True,
        "calibration_strategy": {"dd": ["fast_phase"]},
        "fast_timestep_sec": 8,
        "max_directions": 5,
    }
    step.update(overrides)
    return step


def test_preflight_uses_max_directions_and_largest_solve():
    estimate = check_calibration_memory(
        _field(),
        1,
        7,
        _step(
            calibration_strategy={"dd": ["fast_phase", "slow_gains"]},
            slow_timestep_sec=20,
        ),
    )

    assert estimate.mode == "dd"
    assert estimate.solve_type == "slow_gains"
    assert estimate.directions == 7
    assert estimate.baselines == 3
    assert estimate.solution_interval_seconds == 20
    assert estimate.memory.time_steps == 5


def _resolved_parameters(
    solint_fast_timestep,
    timestep=1,
    freqstep=1,
    channel_step=1,
    channel_sets=1,
    channel_blocks=None,
):
    """Return resolved observation parameters for one fast-phase solve."""
    return {
        "solint_fast_timestep": solint_fast_timestep,
        "calibration_timestep": timestep,
        "calibration_freqstep": freqstep,
        "calibration_channel_step": channel_step,
        "calibration_channel_sets": channel_sets,
        "calibration_channel_blocks": channel_blocks,
    }


def test_resolved_check_uses_actual_intervals_and_largest_task():
    first = _observation("first.ms", parameters=_resolved_parameters(2))
    second = _observation("second.ms", channels=8, parameters=_resolved_parameters(3))
    field = _field(
        observations=[first, second],
        calibration_strategy={"dd": ["fast_phase"]},
    )

    estimate = check_calibration_memory(field, 2, 4)

    assert estimate.observation_name == "second.ms"
    assert estimate.directions == 4
    assert estimate.solution_interval_seconds == 12
    assert estimate.peak_memory_gb == pytest.approx(3 * 8 * 3 * (4 + 1) * 80 / 1e9)


def test_di_calibration_uses_one_direction(caplog):
    field = _field(calibration_strategy={"di": ["full_jones"]})

    with caplog.at_level(logging.INFO, logger="rapthor"):
        estimate = check_calibration_memory(
            field,
            1,
            None,
            _step(
                calibration_strategy=field.calibration_strategy,
                fulljones_timestep_sec=20,
                max_directions=4,
            ),
        )

    assert estimate.directions == 1
    assert estimate.solve_type == "full_jones"
    assert "with 1 direction(s) (max_directions=4)" in caplog.text


@pytest.mark.parametrize(
    "step, strategy",
    [
        ({"do_calibrate": False}, None),
        (None, {"di": [], "dd": []}),
    ],
)
def test_check_skips_cycles_without_calibration_solves(step, strategy):
    assert check_calibration_memory(_field(calibration_strategy=strategy), 1, 5, step) is None


def test_check_prefers_configured_limit(monkeypatch, caplog):
    field = _field(memory_limit_gb=32)
    monkeypatch.setattr("rapthor.lib.calibration_memory.get_available_memory", pytest.fail)

    with caplog.at_level(logging.INFO, logger="rapthor"):
        check_calibration_memory(field, 1, 5, _step())

    assert "configured per-node memory" in caplog.text


def test_check_uses_current_machine_when_limit_is_zero(monkeypatch, caplog):
    monkeypatch.setattr("rapthor.lib.calibration_memory.get_available_memory", lambda: 24)

    with caplog.at_level(logging.INFO, logger="rapthor"):
        check_calibration_memory(_field(), 1, 5, _step())

    assert "24.000 GB of memory available on current machine" in caplog.text


def test_over_limit_warns_and_continues_by_default(caplog):
    with caplog.at_level(logging.DEBUG, logger="rapthor"):
        estimate = check_calibration_memory(
            _field(memory_limit_gb=0.000001),
            3,
            5,
            _step(),
        )

    assert estimate is not None
    assert "likely out of memory" in caplog.text
    assert "cycle 3" in caplog.text
    assert "fast_phase" in caplog.text


@pytest.mark.parametrize(
    "step, parameters, expected_stage",
    [
        (_step(), {}, "pre-flight max_directions upper bound"),
        (None, _resolved_parameters(2), "resolved facet count"),
    ],
    ids=["preflight", "resolved"],
)
def test_strict_mode_raises_for_known_high_risk(step, parameters, expected_stage):
    field = _field(
        observations=[_observation(parameters=parameters)],
        calibration_strategy={"dd": ["fast_phase"]},
        fail_on_risk=True,
        memory_limit_gb=0.000001,
    )

    with pytest.raises(CalibrationMemoryRiskError) as exc_info:
        check_calibration_memory(field, 3, 5, step)

    message = str(exc_info.value)
    for expected in (
        expected_stage,
        "cycle 3",
        "fast_phase",
        "observation.ms",
        "likely out of memory by",
        "fail_on_calibration_oom_risk=False",
    ):
        assert expected in message


def test_strict_mode_allows_estimate_that_fits(caplog):
    exact_limit = 3 * 2 * 2 * (5 + 1) * 80 / 1e9
    field = _field(fail_on_risk=True, memory_limit_gb=exact_limit)

    with caplog.at_level(logging.INFO, logger="rapthor"):
        estimate = check_calibration_memory(field, 1, 5, _step())

    assert estimate is not None
    assert "headroom" in caplog.text
    assert "likely out of memory" not in caplog.text


def test_strict_mode_remains_advisory_when_capacity_probe_fails(monkeypatch, caplog):
    def fail_memory_probe():
        raise RuntimeError("memory probe failed")

    monkeypatch.setattr("rapthor.lib.calibration_memory.get_available_memory", fail_memory_probe)

    with caplog.at_level(logging.WARNING, logger="rapthor"):
        estimate = check_calibration_memory(
            _field(fail_on_risk=True),
            1,
            5,
            _step(),
        )

    assert estimate is not None
    assert "capacity comparison skipped" in caplog.text


def test_estimation_failure_remains_advisory(monkeypatch, caplog):
    def fail_estimate(*args, **kwargs):
        raise ValueError("invalid estimate input")

    monkeypatch.setattr("rapthor.lib.calibration_memory.estimate_dp3_peak_memory", fail_estimate)

    with caplog.at_level(logging.WARNING, logger="rapthor"):
        estimate = check_calibration_memory(_field(fail_on_risk=True), 1, 5, _step())

    assert estimate is None
    assert "Could not complete the advisory DP3 calibration memory pre-flight" in caplog.text
    assert "Processing will continue" in caplog.text


def test_resolved_dd_check_uses_averaged_data():
    """DD solves work on data averaged to 2 time slots of 4 s and 4 channels."""
    observation = _observation(channels=8, parameters=_resolved_parameters(6, 2, 4))
    field = _field(observations=[observation], calibration_strategy={"dd": ["fast_phase"]})

    estimate = check_calibration_memory(field, 2, 4)

    assert estimate.channels == 2
    assert estimate.sampling_interval_seconds == 8
    assert estimate.solution_interval_seconds == 24
    assert estimate.peak_memory_gb == pytest.approx(3 * 2 * 3 * (4 + 1) * 80 / 1e9)


@pytest.mark.parametrize(
    "channel_step, channel_sets",
    [pytest.param(2, 1, id="thinned"), pytest.param(1, 2, id="channel-sets")],
)
def test_resolved_dd_check_uses_thinned_data(channel_step, channel_sets):
    """A DD solve process uses one of every 2 of the 4 channels left after averaging 8
    by 2, either as a thinned solve or as one of 2 channel sets."""
    observation = _observation(
        channels=8, parameters=_resolved_parameters(6, 1, 2, channel_step, channel_sets)
    )
    field = _field(observations=[observation], calibration_strategy={"dd": ["fast_phase"]})

    estimate = check_calibration_memory(field, 2, 4)

    assert estimate.channels == 2


def test_resolved_dd_check_uses_the_widest_channel_block():
    """A DD solve of one of 2 consecutive blocks of the 4 channels left after averaging
    reads its 2 channels and a margin of 1, so 3 channels."""
    blocks = [(0, 3, 0, 2), (1, 3, 2, 4)]
    observation = _observation(
        channels=8, parameters=_resolved_parameters(6, 1, 2, 1, 2, channel_blocks=blocks)
    )
    field = _field(observations=[observation], calibration_strategy={"dd": ["fast_phase"]})

    estimate = check_calibration_memory(field, 2, 4)

    assert estimate.channels == 3


@pytest.mark.parametrize(
    "calibration_strategy, field_settings, strategy_step",
    [
        pytest.param({"di": ["fast_phase"]}, {}, None, id="di"),
        pytest.param({"dd": ["fast_phase"]}, {"use_wsclean_predict": True}, None, id="wsclean"),
        pytest.param({"dd": ["fast_phase"]}, {"generate_screens": True}, None, id="screens"),
        # The averaging steps are not known yet, so preflight assumes none
        pytest.param({"dd": ["fast_phase"]}, {}, _step(), id="preflight"),
    ],
)
def test_check_uses_unaveraged_data_when_calibration_does(
    calibration_strategy, field_settings, strategy_step
):
    observation = _observation(channels=8, parameters=_resolved_parameters(6, 2, 2, 2, 2))
    field = _field(observations=[observation], calibration_strategy=calibration_strategy)
    for name, value in field_settings.items():
        setattr(field, name, value)

    estimate = check_calibration_memory(field, 2, 4, strategy_step)

    assert estimate.channels == 8
    assert estimate.sampling_interval_seconds == 4


def _concurrency_field(monkeypatch, *, solves_per_node, max_nodes, memory_limit_gb):
    """Return a field whose largest DD solve needs 100 GB."""
    monkeypatch.setattr(
        calibration_memory,
        "estimate_dp3_peak_memory",
        lambda **_: SimpleNamespace(peak_memory_gb=100.0),
    )
    field = _field(
        observations=[_observation(parameters=_resolved_parameters(2))],
        calibration_strategy={"dd": ["fast_phase"]},
        memory_limit_gb=memory_limit_gb,
    )
    field.parset["cluster_specific"].update(
        calibration_solves_per_node=solves_per_node, max_nodes=max_nodes, max_threads=3
    )
    return field


@pytest.mark.parametrize(
    "solves_per_node, solve_count, memory_limit_gb, expected_solves",
    [
        pytest.param(3, 24, 1000, 3, id="as-requested"),
        # Each of the 3 threads of a node runs one solve at most
        pytest.param(4, 24, 1000, 3, id="as-many-as-the-threads"),
        # 6 solves on the 3 nodes need only 2 at once on each
        pytest.param(4, 6, 1000, 2, id="as-many-as-the-solves-need"),
        pytest.param(4, 24, 250, 2, id="as-many-as-fit-in-memory"),
        pytest.param(4, 24, 50, 1, id="one-that-does-not-fit"),
        pytest.param(1, 24, 1000, 1, id="one-requested"),
    ],
)
def test_concurrent_calibration_solves_share_the_nodes_within_their_memory(
    monkeypatch, solves_per_node, solve_count, memory_limit_gb, expected_solves
):
    field = _concurrency_field(
        monkeypatch,
        solves_per_node=solves_per_node,
        max_nodes=3,
        memory_limit_gb=memory_limit_gb,
    )

    assert calibration_memory.concurrent_calibration_solves(field, "dd", 4, solve_count) == (
        expected_solves
    )


def test_concurrent_calibration_solves_run_one_at_a_time_without_a_memory_estimate(
    monkeypatch, caplog
):
    """Solves whose memory is unknown could exhaust the memory of the node together."""
    field = _concurrency_field(monkeypatch, solves_per_node=4, max_nodes=3, memory_limit_gb=1000)

    def fail(**_):
        raise ValueError("no stations")

    monkeypatch.setattr(calibration_memory, "estimate_dp3_peak_memory", fail)

    with caplog.at_level(logging.WARNING, logger="rapthor"):
        assert calibration_memory.concurrent_calibration_solves(field, "dd", 4, 24) == 1
    assert "could not be estimated: no stations" in caplog.text


@pytest.mark.parametrize(
    "solves_per_node, max_threads, memory_limit_gb, expected_sets",
    [
        pytest.param(1, 192, 700, 1, id="one-fits"),
        pytest.param(2, 192, 700, 2, id="two-fit-as-halves"),
        pytest.param(4, 192, 700, 3, id="four-fit-as-thirds"),
        # A single solve of all channels does not fit, so even it is split
        pytest.param(1, 192, 300, 2, id="one-does-not-fit"),
        # Only as many solves as threads run at once
        pytest.param(4, 2, 700, 2, id="fewer-threads-than-solves"),
    ],
)
def test_channel_sets_to_fit_memory_split_the_solves_of_a_node_to_fit(
    monkeypatch, solves_per_node, max_threads, memory_limit_gb, expected_sets
):
    """A solve of all 8 channels needs 400 GB. The sets of an earlier cycle (4) do not
    change the estimate of a solve of all channels."""
    monkeypatch.setattr(
        calibration_memory,
        "estimate_dp3_peak_memory",
        lambda channels, **_: SimpleNamespace(peak_memory_gb=50.0 * channels),
    )
    field = _field(
        observations=[_observation(channels=8, parameters=_resolved_parameters(2, channel_sets=4))],
        calibration_strategy={"dd": ["fast_phase"]},
        memory_limit_gb=memory_limit_gb,
    )
    field.parset["cluster_specific"]["calibration_solves_per_node"] = solves_per_node
    field.parset["cluster_specific"]["max_threads"] = max_threads

    assert calibration_memory.channel_sets_to_fit_memory(field, 4) == expected_sets


def test_channel_sets_to_fit_memory_do_not_split_without_an_estimate(monkeypatch):
    field = _concurrency_field(monkeypatch, solves_per_node=4, max_nodes=3, memory_limit_gb=10)

    assert calibration_memory.channel_sets_to_fit_memory(field, None) == 1
