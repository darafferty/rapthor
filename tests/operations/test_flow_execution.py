import json
from pathlib import Path
from types import SimpleNamespace

from rapthor.execution.workspace import WORKSPACE_MARKER
from rapthor.operations.flow_execution import FlowOperation, run_prefect_flow


def test_run_prefect_flow_passes_parset_execution_config(tmp_path):
    parset = {
        "dir_working": str(tmp_path / "working"),
        "cluster_specific": {
            "debug_workflow": False,
            "keep_temporary_files": False,
            "max_cores": 4,
            "batch_system": "single_machine",
            "prefect_task_runner": "sync",
        },
    }
    payload = {"input": "value"}

    def fake_flow(payload_arg, *, execution_config):
        assert payload_arg is payload
        return {"task_runner": execution_config.task_runner}

    assert run_prefect_flow(fake_flow, payload, parset) == {"task_runner": "sync"}


def test_operation_recovers_scratch_before_recreating_its_directory(tmp_path):
    parset = {
        "dir_working": str(tmp_path / "working"),
        "cluster_specific": {
            "debug_workflow": False,
            "keep_temporary_files": False,
            "batch_system": "single_machine",
        },
    }
    workdir = Path(parset["dir_working"]) / "pipelines" / "recording_1"
    workspace = tmp_path / "scratch" / "workspace"
    workspace.mkdir(parents=True)
    (workspace / "result.txt").write_text("restart product")
    record = {"working_directory": str(workdir), "workspace": str(workspace)}
    (workspace.parent / WORKSPACE_MARKER).write_text(json.dumps(record))
    recovery_dir = workdir.parent / ".recording_1.scratch"
    recovery_dir.mkdir(parents=True)
    (recovery_dir / WORKSPACE_MARKER).write_text(json.dumps(record))

    operation = FlowOperation(SimpleNamespace(parset=parset), name="recording", index=1)

    assert Path(operation.pipeline_working_dir).resolve() == workspace
    assert (workdir / "result.txt").read_text() == "restart product"


class _Chunk:
    def __init__(self, name, time_slots):
        self.name = name
        self.time_slots = time_slots

    def data_summary(self):
        return {
            "name": self.name,
            "time_slots": self.time_slots,
            "duration_seconds": self.time_slots * 10.0,
            "channels": 2,
            "baselines": 3,
            "visibilities": self.time_slots * 6,
        }


class _DataOperation(FlowOperation):
    records_data = True


def _data_field(tmp_path, **cluster):
    parset = {
        "dir_working": str(tmp_path / "working"),
        "cluster_specific": {
            "debug_workflow": False,
            "keep_temporary_files": False,
            "batch_system": "single_machine",
            "max_nodes": 2,
            **cluster,
        },
    }
    full_observation = SimpleNamespace(numsamples=60, timepersample=10.0)
    return SimpleNamespace(
        parset=parset,
        full_observations=[full_observation],
        observations=[_Chunk("a.ms_chunk1", 6), _Chunk("a.ms_chunk2", 6)],
    )


def _complete(operation):
    """Complete an operation as a run does, once its workflow has run."""
    operation.save_completed_run()
    operation.outputs = {}
    operation.finalize()


def test_operation_records_the_data_it_processed(tmp_path, caplog):
    operation = _DataOperation(_data_field(tmp_path), name="calibrate", index=2)

    with caplog.at_level("INFO", logger="rapthor:calibrate_2"):
        _complete(operation)
        operation.record_completed_run()

    (record,) = [
        json.loads(line)
        for line in (tmp_path / "working" / "logs" / "data.jsonl").read_text().splitlines()
    ]
    assert record["operation"] == "calibrate_2"
    assert record["max_nodes"] == 2
    assert record["num_chunks"] == 2
    assert record["duration_seconds"] == 120.0
    assert record["data_fraction"] == 0.2
    assert [chunk["name"] for chunk in record["chunks"]] == ["a.ms_chunk1", "a.ms_chunk2"]
    assert "Processed 2.0 min of data (20% of the observations) in 2 chunks" in caplog.text


def test_operation_records_the_data_once_when_resumed_after_recording(tmp_path):
    """A resumed run records a done operation only if the run before it did not."""
    operation = _DataOperation(_data_field(tmp_path), name="calibrate", index=2)
    data_log = tmp_path / "working" / "logs" / "data.jsonl"
    _complete(operation)

    operation.record_completed_run()
    operation.record_completed_run()

    assert len(data_log.read_text().splitlines()) == 1


def test_resumed_run_records_the_data_the_operation_processed(tmp_path):
    """A run stopped after an operation finished but before recording it is recorded
    when resumed with the chunks and node count the operation used, not those of the
    resumed run, whose settings can differ."""
    operation = _DataOperation(_data_field(tmp_path), name="calibrate", index=2)
    _complete(operation)
    resumed_field = _data_field(tmp_path, max_nodes=4)
    resumed_field.observations = [_Chunk(f"a.ms_chunk{index}", 3) for index in range(1, 5)]
    resumed = _DataOperation(resumed_field, name="calibrate", index=2)

    resumed.record_completed_run()

    (record,) = [
        json.loads(line)
        for line in (tmp_path / "working" / "logs" / "data.jsonl").read_text().splitlines()
    ]
    assert record["max_nodes"] == 2
    assert [chunk["name"] for chunk in record["chunks"]] == ["a.ms_chunk1", "a.ms_chunk2"]


def test_operation_done_without_its_data_is_not_recorded(tmp_path):
    """An operation that an earlier version of Rapthor finished did not save its data,
    which cannot be recovered."""
    operation = _DataOperation(_data_field(tmp_path), name="calibrate", index=2)
    Path(operation.done_file).touch()

    operation.record_completed_run()

    assert not (tmp_path / "working" / "logs" / "data.jsonl").exists()


def test_operation_logs_but_does_not_record_the_data_without_command_logs(tmp_path, caplog):
    field = _data_field(tmp_path, prefect_log_commands=False)
    operation = _DataOperation(field, name="image", index=1)

    with caplog.at_level("INFO", logger="rapthor:image_1"):
        _complete(operation)
        operation.record_completed_run()

    assert not (tmp_path / "working" / "logs" / "data.jsonl").exists()
    assert "Processed 2.0 min of data" in caplog.text


def test_operations_without_visibilities_do_not_record_data(tmp_path):
    operation = FlowOperation(_data_field(tmp_path), name="mosaic", index=1)

    _complete(operation)
    operation.record_completed_run()

    assert not (tmp_path / "working" / "logs" / "data.jsonl").exists()


def test_the_operations_that_process_visibilities_record_their_data():
    from rapthor.operations.calibrate.base import Calibrate
    from rapthor.operations.concatenate import Concatenate
    from rapthor.operations.image.base import Image
    from rapthor.operations.mosaic import Mosaic
    from rapthor.operations.predict import Predict

    assert [cls.records_data for cls in (Calibrate, Predict, Image)] == [True] * 3
    assert [cls.records_data for cls in (Concatenate, Mosaic)] == [False] * 2
