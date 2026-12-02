"""Prefect task for the sky-model processing at the start of a cycle."""

import os

from prefect import task
from prefect.cache_policies import NO_CACHE

from rapthor.execution.prefect_context import in_prefect_run_context
from rapthor.execution.prefect_logging import publish_python_logs_to_prefect
from rapthor.execution.run_names import task_run_options
from rapthor.execution.task_metrics import record_task_runtime

SKYMODEL_TASK_NAME = "process_skymodels"


# The task changes the Field in place, so it is called directly from the
# pipeline flow and runs in the rapthor process, never on a Dask worker. It is
# not cached, since its inputs are live run state
@task(name=SKYMODEL_TASK_NAME, cache_policy=NO_CACHE)
def process_skymodels_task(
    field: object, step: dict, index: int, final_cycle_number: int, pipeline_working_dir: str
) -> None:
    """Prefect task wrapper for Field.update(), which processes the sky models."""
    with publish_python_logs_to_prefect(), record_task_runtime(pipeline_working_dir):
        field.update(step, index, final_cycle_number=final_cycle_number)


def update_field(field: object, step: dict, index: int, final_cycle_number: int = 0) -> None:
    """Update the field for a cycle, running the sky-model processing as a Prefect task.

    Outside a Prefect run (for example, when the pipeline steps are called directly
    in tests), the field is updated without a task.
    """
    if not in_prefect_run_context():
        field.update(step, index, final_cycle_number=final_cycle_number)
        return

    # The directory is not created: it only names the records in logs/tasks.jsonl
    pipeline_working_dir = os.path.join(str(field.working_dir), "pipelines", f"skymodels_{index}")
    process_skymodels_task.with_options(
        **task_run_options(SKYMODEL_TASK_NAME, index, tags=["python"])
    )(field, step, index, final_cycle_number, pipeline_working_dir)
