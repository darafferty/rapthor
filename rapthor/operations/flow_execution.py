"""Execution bridge used by operation adapters."""

import json
import os
from typing import Any, Callable, Mapping

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.data_metrics import data_log_record, write_data_log_record
from rapthor.execution.workspace import recover_scratch_workspace
from rapthor.lib.operation import Operation

# The data an operation processed, saved in its working directory when it finishes and
# recorded from there in data.jsonl
DATA_RECORD_FILENAME = ".data_record.json"


class FlowOperation(Operation):
    """Operation adapter that repairs interrupted scratch staging before setup."""

    # Whether the operation processes the visibilities of the field's observations, so
    # that the amount of data it processed is logged and recorded in data.jsonl
    records_data = False

    def _prepare_working_directory(self):
        recover_scratch_workspace(self.pipeline_working_dir)
        super()._prepare_working_directory()

    def save_completed_run(self):
        # The data are saved with the operation before it is marked done, so that a
        # run stopped before recording them records them when resumed, as the
        # operation processed them rather than as the resumed run (whose settings,
        # such as the node count, can differ) would
        if not self.records_data:
            return
        chunks = [obs.data_summary() for obs in self.field.observations]
        observation_duration = sum(
            obs.numsamples * obs.timepersample for obs in self.field.full_observations
        )
        # A node count of 0 (unset) means a single node, as in the chunking
        max_nodes = max(1, self.parset["cluster_specific"]["max_nodes"])
        record = data_log_record(self.name, chunks, observation_duration, max_nodes)
        # Replace the file in one step, so that it is never left partly written
        temporary_file = f"{self.data_record_file}.tmp"
        with open(temporary_file, "w") as f:
            json.dump(record, f, sort_keys=True)
        os.replace(temporary_file, self.data_record_file)

    def record_completed_run(self):
        if not os.path.isfile(self.data_record_file):
            # The operation does not record its data, or an earlier version of Rapthor
            # finished it without saving them
            return
        with open(self.data_record_file) as f:
            record = json.load(f)
        self.log.info(
            "Processed %.1f min of data (%.0f%% of the observations) in %d chunk%s",
            record["duration_seconds"] / 60,
            record["data_fraction"] * 100,
            record["num_chunks"],
            "s" if record["num_chunks"] > 1 else "",
        )
        if ExecutionConfig.from_parset(self.parset).log_commands:
            write_data_log_record(self.pipeline_working_dir, record)

    @property
    def data_record_file(self):
        return os.path.join(self.pipeline_working_dir, DATA_RECORD_FILENAME)


def run_prefect_flow(
    flow: Callable[..., Any],
    payload: object,
    parset: Mapping[str, Any],
) -> Any:
    """Run a Prefect flow with execution settings derived from an operation parset."""
    return flow(payload, execution_config=ExecutionConfig.from_parset(parset))
