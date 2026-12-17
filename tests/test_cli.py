"""Tests for the Rapthor command-line entry point."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pytest

from rapthor import cli
from rapthor.execution.working_dir_lock import WorkingDirectoryInUse


@dataclass
class FakeRuntimePlan:
    execution_config: object


def test_main_runs_pipeline_with_default_logging(monkeypatch):
    calls = []

    def fake_run_pipeline(parset_file, *, logging_level, dask_scheduler):
        calls.append((parset_file, logging_level))

    monkeypatch.setattr(cli, "_run_pipeline", fake_run_pipeline)

    assert cli.main(["input.parset"]) == 0
    assert calls == [("input.parset", "info")]


@pytest.mark.parametrize(
    ("option", "logging_level"),
    [
        ("-q", "warning"),
        ("-v", "debug"),
    ],
)
def test_main_applies_logging_options(monkeypatch, option, logging_level):
    calls = []

    def fake_run_pipeline(parset_file, *, logging_level, dask_scheduler):
        calls.append((parset_file, logging_level))

    monkeypatch.setattr(cli, "_run_pipeline", fake_run_pipeline)

    assert cli.main([option, "input.parset"]) == 0
    assert calls == [("input.parset", logging_level)]


def test_main_passes_the_dask_scheduler_option(monkeypatch):
    calls = []

    def fake_run_pipeline(parset_file, *, logging_level, dask_scheduler):
        calls.append((parset_file, dask_scheduler))

    monkeypatch.setattr(cli, "_run_pipeline", fake_run_pipeline)

    assert cli.main(["input.parset"]) == 0
    assert cli.main(["--dask-scheduler", "tcp://127.0.0.1:8786", "input.parset"]) == 0
    assert calls == [
        ("input.parset", None),
        ("input.parset", "tcp://127.0.0.1:8786"),
    ]


def test_main_runs_state_reset(monkeypatch):
    calls = []

    monkeypatch.setattr(cli, "reset", calls.append)

    assert cli.main(["-r", "input.parset"]) == 0
    assert calls == ["input.parset"]


def test_run_pipeline_bootstraps_runtime(monkeypatch):
    calls = []

    class FakeParset:
        def __init__(self, parset_file):
            self.parset_file = parset_file

        def as_parset_dict(self):
            return {"cluster_specific": {"prefect_task_runner": "sync"}}

    @contextmanager
    def fake_bootstrapped_runtime(execution_config):
        calls.append(("bootstrap", execution_config))
        yield FakeRuntimePlan(execution_config)

    def fake_pipeline_flow(parset_file, *, logging_level, execution_config):
        calls.append(("pipeline", parset_file, logging_level, execution_config))

    def fake_materialize_parset_paths(source_parset, output_parset):
        calls.append(("materialize", source_parset, output_parset))
        return output_parset

    monkeypatch.setattr("rapthor.lib.parset.Parset", FakeParset)
    monkeypatch.setattr(
        "rapthor.lib.parset_paths.materialize_parset_paths",
        fake_materialize_parset_paths,
    )
    monkeypatch.setattr(
        "rapthor.execution.runtime_bootstrap.bootstrapped_runtime",
        fake_bootstrapped_runtime,
    )
    monkeypatch.setattr("rapthor.execution.pipeline.flow.pipeline_flow", fake_pipeline_flow)

    cli._run_pipeline("input.parset", logging_level="debug")

    assert calls[0][0] == "materialize"
    assert calls[0][1] == Path("input.parset")
    bootstrap_config = calls[1][1]
    assert bootstrap_config.task_runner == "sync"
    materialized_parset = calls[0][2]
    assert materialized_parset.name == "input.materialized.parset"
    assert calls[1:] == [
        ("bootstrap", bootstrap_config),
        ("pipeline", str(materialized_parset), "debug", bootstrap_config),
    ]


def _patch_pipeline_startup(monkeypatch, cluster_settings):
    """Run _run_pipeline up to the runtime bootstrap with the given cluster settings."""
    calls = []

    class FakeParset:
        def __init__(self, parset_file):
            pass

        def as_parset_dict(self):
            return {"cluster_specific": dict(cluster_settings)}

    @contextmanager
    def fake_bootstrapped_runtime(execution_config):
        calls.append(execution_config)
        yield FakeRuntimePlan(execution_config)

    monkeypatch.setattr("rapthor.lib.parset.Parset", FakeParset)
    monkeypatch.setattr(
        "rapthor.lib.parset_paths.materialize_parset_paths",
        lambda source_parset, output_parset: output_parset,
    )
    monkeypatch.setattr(
        "rapthor.execution.runtime_bootstrap.bootstrapped_runtime",
        fake_bootstrapped_runtime,
    )
    monkeypatch.setattr(
        "rapthor.execution.pipeline.flow.pipeline_flow",
        lambda parset_file, *, logging_level, execution_config: None,
    )
    return calls


@pytest.mark.parametrize("task_runner", [None, "external_dask"])
def test_run_pipeline_uses_the_dask_scheduler_option(monkeypatch, task_runner):
    monkeypatch.setenv("DASK_SCHEDULER", "tcp://environment:8786")
    calls = _patch_pipeline_startup(
        monkeypatch,
        {"prefect_task_runner": task_runner, "dask_scheduler": "tcp://parset:8786"},
    )

    cli._run_pipeline(
        "input.parset", logging_level="info", dask_scheduler="tcp://command-line:8786"
    )

    (execution_config,) = calls
    assert execution_config.task_runner == "external_dask"
    assert execution_config.dask_scheduler == "tcp://command-line:8786"


def test_run_pipeline_keeps_the_parset_scheduler_without_the_option(monkeypatch):
    monkeypatch.setenv("DASK_SCHEDULER", "tcp://environment:8786")
    calls = _patch_pipeline_startup(
        monkeypatch, {"prefect_task_runner": None, "dask_scheduler": "tcp://parset:8786"}
    )

    cli._run_pipeline("input.parset", logging_level="info", dask_scheduler=None)

    (execution_config,) = calls
    assert execution_config.dask_scheduler == "tcp://parset:8786"


@pytest.mark.parametrize("task_runner", ["local_dask", "sync"])
def test_run_pipeline_refuses_the_dask_scheduler_option_with_other_runners(
    monkeypatch, task_runner
):
    calls = _patch_pipeline_startup(monkeypatch, {"prefect_task_runner": task_runner})

    with pytest.raises(ValueError, match=f"prefect_task_runner = {task_runner}"):
        cli._run_pipeline(
            "input.parset", logging_level="info", dask_scheduler="tcp://127.0.0.1:8786"
        )

    assert calls == []


def test_main_smoke_starts_from_user_parset(monkeypatch, tmp_path):
    input_ms = tmp_path / "input.ms"
    input_ms.mkdir()
    parset_file = tmp_path / "input.parset"
    parset_file.write_text(
        """
[global]
dir_working = work
input_ms = [input.ms]
data_colname = DATA

[cluster]
prefect_task_runner = sync
prefect_api_mode = ephemeral
"""
    )
    calls = []

    @contextmanager
    def fake_bootstrapped_runtime(execution_config):
        calls.append(("bootstrap", execution_config))
        yield FakeRuntimePlan(execution_config)

    def fake_pipeline_flow(parset_file, *, logging_level, execution_config):
        from rapthor.lib.parset import Parset

        materialized_parset = Path(parset_file)
        parsed = Parset(materialized_parset).as_parset_dict()
        calls.append(
            (
                "pipeline",
                materialized_parset.name,
                logging_level,
                execution_config,
                parsed["dir_working"],
                parsed["input_ms"],
            )
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "rapthor.execution.runtime_bootstrap.bootstrapped_runtime",
        fake_bootstrapped_runtime,
    )
    monkeypatch.setattr("rapthor.execution.pipeline.flow.pipeline_flow", fake_pipeline_flow)

    assert cli.main(["input.parset"]) == 0

    bootstrap_config = calls[0][1]
    assert bootstrap_config.task_runner == "sync"
    assert bootstrap_config.prefect_api_mode == "ephemeral"
    assert calls == [
        ("bootstrap", bootstrap_config),
        (
            "pipeline",
            "input.materialized.parset",
            "info",
            bootstrap_config,
            str(tmp_path / "work"),
            [str(input_ms)],
        ),
    ]


def test_main_smoke_starts_from_user_json_parset(monkeypatch, tmp_path):
    input_ms = tmp_path / "input.ms"
    input_ms.mkdir()
    parset_file = tmp_path / "input.json"
    parset_file.write_text(
        """
{
    "global": {
        "dir_working": "work",
        "input_ms": ["input.ms"],
        "data_colname": "DATA"
    },
    "cluster": {
        "prefect_task_runner": "sync",
        "prefect_api_mode": "ephemeral"
    }
}
"""
    )
    calls = []

    @contextmanager
    def fake_bootstrapped_runtime(execution_config):
        calls.append(("bootstrap", execution_config))
        yield FakeRuntimePlan(execution_config)

    def fake_pipeline_flow(parset_file, *, logging_level, execution_config):
        from rapthor.lib.parset import Parset

        materialized_parset = Path(parset_file)
        parsed = Parset(materialized_parset).as_parset_dict()
        calls.append(
            (
                "pipeline",
                materialized_parset.name,
                logging_level,
                execution_config,
                parsed["dir_working"],
                parsed["input_ms"],
            )
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "rapthor.execution.runtime_bootstrap.bootstrapped_runtime",
        fake_bootstrapped_runtime,
    )
    monkeypatch.setattr("rapthor.execution.pipeline.flow.pipeline_flow", fake_pipeline_flow)

    assert cli.main(["input.json"]) == 0

    bootstrap_config = calls[0][1]
    assert bootstrap_config.task_runner == "sync"
    assert bootstrap_config.prefect_api_mode == "ephemeral"
    assert calls == [
        ("bootstrap", bootstrap_config),
        (
            "pipeline",
            "input.materialized.parset",
            "info",
            bootstrap_config,
            str(tmp_path / "work"),
            [str(input_ms)],
        ),
    ]


def test_main_returns_error_when_pipeline_fails(monkeypatch):
    def fail_pipeline(parset_file, *, logging_level, dask_scheduler):
        raise RuntimeError("boom")

    monkeypatch.setattr(cli, "_run_pipeline", fail_pipeline)

    assert cli.main(["input.parset"]) == 1


def test_main_prints_help_without_parset(capsys):
    assert cli.main([]) == 0

    output = capsys.readouterr().out
    assert "Usage:" in output
    assert "<parset>" in output


def test_main_reports_a_working_directory_in_use_without_a_traceback(monkeypatch, caplog):
    def refuse(parset_file, *, logging_level, dask_scheduler):
        raise WorkingDirectoryInUse("The working directory work is locked by a Rapthor reset.")

    monkeypatch.setattr(cli, "_run_pipeline", refuse)

    assert cli.main(["input.parset"]) == 1

    (record,) = [record for record in caplog.records if record.levelname == "ERROR"]
    assert "is locked by a Rapthor reset" in record.getMessage()
    assert record.exc_info is None
