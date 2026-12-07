"""Prefect flow for the Concatenate operation."""

from typing import Mapping, Optional

from prefect import flow, task

from rapthor.execution.concatenate.measurement_sets import select_concatenation_command
from rapthor.execution.concatenate.payloads import (
    ConcatenateEpochPayload,
    validate_concatenate_payload,
)
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.outputs import make_product
from rapthor.execution.payloads import assert_serializable_payload
from rapthor.execution.prefect_logging import publish_python_logs_to_prefect
from rapthor.execution.run_names import operation_run_name, task_run_options
from rapthor.execution.task_metrics import record_task_runtime
from rapthor.execution.task_runner import run_flow_with_task_runner
from rapthor.lib.records import partial_product_path, validate_output_record


def concatenate_flow(
    payload: Mapping[str, object],
    execution_config: Optional[ExecutionConfig] = None,
):
    """Prefect entry point for Concatenate."""
    return run_flow_with_task_runner(
        _concatenate_flow,
        payload,
        flow_run_name=operation_run_name(payload, "concatenate"),
        execution_config=execution_config,
    )


@flow(name="concatenate")
def _concatenate_flow(
    payload: Mapping[str, object],
    execution_config: Optional[ExecutionConfig] = None,
):
    """Prefect implementation for Concatenate."""
    with publish_python_logs_to_prefect():
        return _run_concatenate_prefect_tasks(
            payload,
            execution_config=execution_config,
        )


def _run_concatenate_prefect_tasks(
    payload: Mapping[str, object],
    execution_config: Optional[ExecutionConfig] = None,
) -> dict:
    assert_serializable_payload(payload)
    config = execution_config or ExecutionConfig(task_runner="sync")
    payload = validate_concatenate_payload(payload)
    outputs = [
        concatenate_epoch_task.with_options(
            **task_run_options("concatenate_epoch", index + 1, tags=["casacore"])
        ).submit(
            epoch,
            payload["data_colname"],
            payload["pipeline_working_dir"],
            use_array_beam=payload["use_array_beam"],
            execution_config=config,
        )
        for index, epoch in enumerate(payload["epochs"])
    ]
    outputs = [output.result() for output in outputs]
    return _result_from_epoch_records(outputs)


@task(name="epoch")
def concatenate_epoch_task(
    epoch: ConcatenateEpochPayload,
    data_colname: str,
    pipeline_working_dir: str,
    use_array_beam: bool = True,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Prefect task wrapper for one epoch concatenation."""
    with publish_python_logs_to_prefect(), record_task_runtime(pipeline_working_dir):
        return run_concatenate_epoch(
            epoch,
            data_colname,
            pipeline_working_dir,
            use_array_beam=use_array_beam,
            execution_config=execution_config,
            shell_operation_cls=shell_operation_cls,
        )


def run_concatenate_epoch(
    epoch: ConcatenateEpochPayload,
    data_colname: str,
    pipeline_working_dir: str,
    use_array_beam: bool = True,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """
    Run concatenation for one epoch and return a directory output record.

    A concatenated MS that an earlier attempt completed is reused.
    """
    config = execution_config or ExecutionConfig(task_runner="sync")
    output_path = epoch["output_path"]
    # A stopped attempt may have left a partial output, which is replaced. The
    # operation sends a single MS of an epoch only when its data must be converted
    command = select_concatenation_command(
        epoch["input_filenames"],
        partial_product_path(output_path),
        data_colname,
        overwrite=True,
        use_array_beam=use_array_beam,
        copy_single=False,
    )
    return make_product(
        output_path,
        command,
        "Concatenate output",
        pipeline_working_dir,
        config,
        directory=True,
        name="concatenate_epoch",
        shell_operation_cls=shell_operation_cls,
    )


def _result_from_epoch_records(outputs: list[dict]) -> dict:
    result = {"concatenated_filenames": outputs}
    validate_output_record(result["concatenated_filenames"])
    return result
