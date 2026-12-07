import json

import pytest

from rapthor.execution.data_metrics import data_log_record, write_data_log_record


def _chunk(name, time_slots, visibilities):
    return {
        "name": name,
        "time_slots": time_slots,
        "duration_seconds": time_slots * 8.0,
        "channels": 2,
        "baselines": 3,
        "visibilities": visibilities,
    }


def test_data_log_record_sums_the_chunks():
    chunks = [_chunk("a.ms_chunk1", 10, 60), _chunk("a.ms_chunk2", 5, 30)]

    record = data_log_record("calibrate_2", chunks, observation_duration_seconds=600.0, max_nodes=3)

    assert record == {
        "operation": "calibrate_2",
        "timestamp": record["timestamp"],
        "max_nodes": 3,
        "num_chunks": 2,
        "time_slots": 15,
        "duration_seconds": 120.0,
        "visibilities": 90,
        "observation_duration_seconds": 600.0,
        "data_fraction": pytest.approx(0.2),
        "chunks": chunks,
    }


def test_write_data_log_record_appends_to_the_run_logs(tmp_path):
    pipeline_dir = tmp_path / "pipelines" / "image_1"
    pipeline_dir.mkdir(parents=True)
    first = data_log_record("calibrate_1", [_chunk("a.ms", 4, 24)], 32.0, 1)
    second = data_log_record("image_1", [_chunk("a.ms", 4, 24)], 32.0, 1)

    write_data_log_record(pipeline_dir, first)
    log_path = write_data_log_record(pipeline_dir, second)

    assert log_path == tmp_path / "logs" / "data.jsonl"
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [first, second]


def test_write_data_log_record_needs_a_pipeline_working_directory(tmp_path):
    record = data_log_record("image_1", [_chunk("a.ms", 4, 24)], 32.0, 1)

    assert write_data_log_record(tmp_path / "image_1", record) is None


def test_write_data_log_record_records_each_operation_once(tmp_path):
    """A resumed run records the operations it skips, without duplicating any."""
    pipeline_dir = tmp_path / "pipelines" / "image_1"
    pipeline_dir.mkdir(parents=True)
    record = data_log_record("image_1", [_chunk("a.ms", 4, 24)], 32.0, 1)

    write_data_log_record(pipeline_dir, record)
    log_path = write_data_log_record(pipeline_dir, {**record, "timestamp": "later"})

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [record]


def test_write_data_log_record_follows_a_partly_written_record(tmp_path):
    """A run stopped while writing a record leaves it partly written: it is not
    taken as a record, and the next record starts on a line of its own."""
    pipeline_dir = tmp_path / "pipelines" / "image_1"
    pipeline_dir.mkdir(parents=True)
    record = data_log_record("image_1", [_chunk("a.ms", 4, 24)], 32.0, 1)
    log_path = tmp_path / "logs" / "data.jsonl"
    log_path.parent.mkdir()
    partly_written = json.dumps(record, sort_keys=True)[:40]
    log_path.write_text(partly_written, encoding="utf-8")

    write_data_log_record(pipeline_dir, record)

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == partly_written
    assert [json.loads(line) for line in lines[1:]] == [record]
