"""Records of the amount of data each operation processed, for benchmarking."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, Sequence

from rapthor.execution.task_metrics import task_log_path

DATA_LOG_FILENAME = "data.jsonl"


def data_log_record(
    operation: str,
    chunks: Sequence[Mapping[str, object]],
    observation_duration_seconds: float,
    max_nodes: int,
) -> dict[str, object]:
    """
    Return the record of the data an operation processed.

    Parameters
    ----------
    operation : str
        Name of the operation, such as ``calibrate_2``
    chunks : sequence of dict
        The amount of data in each chunk the operation processed (see
        Observation.data_summary)
    observation_duration_seconds : float
        Total duration of the input observations, of which the chunks are a part
    max_nodes : int
        The maximum number of nodes the run can use
    """
    duration_seconds = sum(chunk["duration_seconds"] for chunk in chunks)
    return {
        "operation": operation,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "max_nodes": max_nodes,
        "num_chunks": len(chunks),
        "time_slots": sum(chunk["time_slots"] for chunk in chunks),
        "duration_seconds": duration_seconds,
        "visibilities": sum(chunk["visibilities"] for chunk in chunks),
        "observation_duration_seconds": observation_duration_seconds,
        "data_fraction": duration_seconds / observation_duration_seconds,
        "chunks": list(chunks),
    }


def write_data_log_record(
    pipeline_working_dir: object, record: Mapping[str, object]
) -> Optional[Path]:
    """
    Append a data record beside the task records of the run, when there are any.

    Each operation is recorded once: the record is not written if the log already
    holds one for the operation. A resumed run can therefore record the operations it
    skips, in case the run before it stopped before recording them.
    """
    task_log = task_log_path(pipeline_working_dir)
    if task_log is None:
        return None
    log_path = task_log.with_name(DATA_LOG_FILENAME)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    if record["operation"] in _recorded_operations(text):
        return log_path
    with log_path.open("a", encoding="utf-8") as handle:
        # A run stopped while writing a record can leave it partly written, without
        # its newline, so the next record starts on a line of its own
        if text and not text.endswith("\n"):
            handle.write("\n")
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    return log_path


def _recorded_operations(text: str) -> set[object]:
    """Return the operations of the records in a data log, skipping partly written ones."""
    operations = set()
    for line in text.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            operations.add(record.get("operation"))
    return operations
