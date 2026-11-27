"""Execution bridge used by operation adapters."""

from typing import Any, Callable, Mapping

from rapthor.execution.config import ExecutionConfig
from rapthor.execution.data_metrics import data_log_record, write_data_log_record
from rapthor.execution.workspace import recover_scratch_workspace
from rapthor.lib.operation import Operation


class FlowOperation(Operation):
    """Operation adapter that repairs interrupted scratch staging before setup."""

    # Whether the operation processes the visibilities of the field's observations, so
    # that the amount of data it processed is logged and recorded in data.jsonl
    records_data = False

    def _prepare_working_directory(self):
        recover_scratch_workspace(self.pipeline_working_dir)
        super()._prepare_working_directory()

    def record_completed_run(self):
        if not self.records_data:
            return
        chunks = [obs.data_summary() for obs in self.field.observations]
        observation_duration = sum(
            obs.numsamples * obs.timepersample for obs in self.field.full_observations
        )
        # A node count of 0 (unset) means a single node, as in the chunking
        max_nodes = max(1, self.parset["cluster_specific"]["max_nodes"])
        record = data_log_record(self.name, chunks, observation_duration, max_nodes)
        self.log.info(
            "Processed %.1f min of data (%.0f%% of the observations) in %d chunk%s",
            record["duration_seconds"] / 60,
            record["data_fraction"] * 100,
            record["num_chunks"],
            "s" if record["num_chunks"] > 1 else "",
        )
        if ExecutionConfig.from_parset(self.parset).log_commands:
            write_data_log_record(self.pipeline_working_dir, record)


def run_prefect_flow(
    flow: Callable[..., Any],
    payload: object,
    parset: Mapping[str, Any],
) -> Any:
    """Run a Prefect flow with execution settings derived from an operation parset."""
    return flow(payload, execution_config=ExecutionConfig.from_parset(parset))
