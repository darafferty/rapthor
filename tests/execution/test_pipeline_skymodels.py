import json
import threading

import pytest
from prefect import flow

from rapthor.execution.pipeline.skymodels import update_field

STEP = {"regroup_model": True}


class RecordingField:
    """Field stand-in that records the updates it is asked to do."""

    def __init__(self, working_dir, error=None):
        self.working_dir = str(working_dir)
        self.error = error
        self.calls = []
        # Add a lock, which cannot be pickled. The task will fail if this
        # field is ever serialized for a worker.
        self.lock = threading.Lock()

    def update(self, step, index, final_cycle_number=0):
        if self.error is not None:
            raise self.error
        self.calls.append((step, index, final_cycle_number))
        self.num_patches = 4


def _task_records(working_dir):
    path = working_dir / "logs" / "tasks.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_update_field_outside_prefect_calls_the_field_directly(tmp_path):
    field = RecordingField(tmp_path)

    update_field(field, STEP, 2, final_cycle_number=1)

    assert field.calls == [(STEP, 2, 1)]
    assert not (tmp_path / "logs" / "tasks.jsonl").exists()


def test_update_field_runs_a_recorded_task_on_the_same_field(tmp_path, prefect_server):
    field = RecordingField(tmp_path)

    @flow
    def pipeline():
        update_field(field, STEP, 2)

    pipeline()

    # The task changes the field of the pipeline, not a copy of it
    assert field.calls == [(STEP, 2, 0)]
    assert field.num_patches == 4
    records = _task_records(tmp_path)
    assert len(records) == 1
    record = records[0]
    assert record["operation"] == "skymodels_2"
    assert record["task_name"] == "process_skymodels"
    assert record["task_run_name"] == "process_skymodels_2"
    assert record["task_tags"] == ["python"]
    assert record["status"] == "completed"
    assert not (tmp_path / "pipelines").exists()


def test_update_field_records_a_failed_task(tmp_path, prefect_server):
    field = RecordingField(tmp_path, error=ValueError("bad sky model"))

    @flow
    def pipeline():
        update_field(field, STEP, 2)

    with pytest.raises(ValueError, match="bad sky model"):
        pipeline()

    records = _task_records(tmp_path)
    assert len(records) == 1
    record = records[0]
    assert record["status"] == "failed"
    assert record["error"] == "bad sky model"
