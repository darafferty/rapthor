"""Prefect flows for the Calibrate operation."""

from typing import Mapping, Optional

from prefect import flow, task

from rapthor.execution.calibrate.channel_sets import merge_chunk_channel_sets
from rapthor.execution.calibrate.collection import (
    active_solution_product_index,
    collect_screen_solutions,
    collect_strategy_solve_h5parm,
    combine_processed_solution_products,
    finalize_processed_solution_products,
    needs_solution_combination,
    plot_processed_solve_product,
    process_collected_solve_product,
)
from rapthor.execution.calibrate.payloads import (
    CalibrateChunkPayload,
    CalibratePayload,
)
from rapthor.execution.calibrate.prediction import (
    copy_wsclean_predict_chunk,
    draw_predict_model_images,
    draw_wsclean_predict_model,
    make_predict_region_file,
    plan_wsclean_predict_models,
    prediction_intermediate_paths,
    prepare_wsclean_predict_chunk,
    write_draw_model_skymodel,
    wsclean_predict_facet_info,
)
from rapthor.execution.calibrate.solves import (
    run_calibrate_chunk,
    run_calibrate_chunks,
    run_calibrate_screen_chunk,
)
from rapthor.execution.calibrate.validation import validate_calibrate_payload
from rapthor.execution.config import ExecutionConfig
from rapthor.execution.outputs import cleanup_intermediate_outputs
from rapthor.execution.payloads import assert_serializable_payload
from rapthor.execution.prefect_logging import publish_python_logs_to_prefect
from rapthor.execution.run_names import operation_run_name, task_run_name, task_run_options
from rapthor.execution.task_metrics import record_task_runtime
from rapthor.execution.task_runner import run_flow_with_task_runner


def calibrate_flow(
    payload: Mapping[str, object],
    execution_config: Optional[ExecutionConfig] = None,
):
    """Prefect entry point for Calibrate."""
    return run_flow_with_task_runner(
        _calibrate_flow,
        payload,
        flow_run_name=operation_run_name(payload, "calibrate", mode=payload.get("mode")),
        execution_config=execution_config,
    )


@flow(name="calibrate")
def _calibrate_flow(
    payload: Mapping[str, object],
    execution_config: Optional[ExecutionConfig] = None,
):
    """Prefect implementation for Calibrate."""
    with publish_python_logs_to_prefect():
        return _run_calibrate_prefect_tasks(
            payload,
            execution_config=execution_config,
        )


def _run_calibrate_prefect_tasks(
    payload: Mapping[str, object],
    execution_config: Optional[ExecutionConfig] = None,
) -> dict:
    assert_serializable_payload(payload)
    config = execution_config or ExecutionConfig(task_runner="sync")
    payload = validate_calibrate_payload(payload)
    original_payload = payload
    payload = _prepare_prediction_payload_with_tasks(payload, config)
    if payload["calibration_kind"] == "dd_screen":
        screen_records = [
            calibrate_screen_chunk_task.with_options(
                **task_run_options("screen_chunk", index + 1, tags=["dp3"])
            ).submit(payload, chunk, execution_config=config)
            for index, chunk in enumerate(payload["chunks"])
        ]
        screen_records = [record.result() for record in screen_records]
        result = (
            collect_screen_h5parms_task.with_options(
                **task_run_options("collect_screen_h5parms", tags=["python"])
            )
            .submit(payload, screen_records)
            .result()
        )
        if not config.keep_temporary_files:
            _cleanup_calibrate_intermediates(original_payload, payload, result)
        return result

    solve_records = _solve_chunks(payload, config)
    collected_products = [
        collect_h5parms_task.with_options(
            **task_run_options(_solve_task_run_name("collect", solve_slot), tags=["python"])
        ).submit(
            payload,
            solve_records,
            solve_slot,
            execution_config=config,
        )
        for solve_slot in payload["chunks"][0]["solve_slots"]
    ]
    solve_slots = list(payload["chunks"][0]["solve_slots"])
    processed_products = [
        process_solutions_task.with_options(
            **task_run_options(_solve_task_run_name("process", solve_slot), tags=["python"])
        ).submit(payload, collected_product)
        for collected_product, solve_slot in zip(collected_products, solve_slots)
    ]
    plot_products = [
        plot_solutions_task.with_options(
            **task_run_options(_solve_task_run_name("plot", solve_slot), tags=["python"])
        ).submit(payload, processed_product, execution_config=config)
        for processed_product, solve_slot in zip(processed_products, solve_slots)
    ]
    if needs_solution_combination(payload):
        active_solution = combine_h5parms_task.with_options(
            **task_run_options("combine_h5parms", tags=["python"])
        ).submit(payload, processed_products)
    else:
        active_solution = processed_products[active_solution_product_index(payload)]
    result = (
        finalize_solutions_task.with_options(
            **task_run_options("finalize_solutions", tags=["python"])
        )
        .submit(payload, processed_products, plot_products, active_solution)
        .result()
    )
    if not config.keep_temporary_files:
        _cleanup_calibrate_intermediates(original_payload, payload, result)
    return result


def _solve_chunks(payload: CalibratePayload, config: ExecutionConfig) -> list[dict]:
    """Solve every chunk, or the channel sets of a split chunk and then merge them.

    Returns the records of each chunk.
    """
    remaining = iter(_run_solves(payload, config))
    chunk_records = []
    for index, chunk in enumerate(payload["chunks"]):
        if "channel_sets" in chunk:
            set_records = [next(remaining) for _ in chunk["channel_sets"]]
            chunk_records.append(
                merge_channel_sets_task.with_options(
                    **task_run_options("merge_chunk", index + 1, tags=["python"])
                ).submit(payload, chunk, set_records)
            )
        else:
            chunk_records.append(next(remaining))
    # The merges run at the same time, so they are waited for only once all are submitted
    return [
        record.result() if "channel_sets" in chunk else record
        for record, chunk in zip(chunk_records, payload["chunks"])
    ]


def _run_solves(payload: CalibratePayload, config: ExecutionConfig) -> list[dict]:
    """Run the solves of the chunks and of the channel sets of split chunks.

    The solves are spread evenly over solve_tasks tasks, whose solves share the node
    of their task (see run_calibrate_chunks), and the tasks spread over idle workers.
    A task is named after its solves (see _solve_task_name). Returns the records of
    each solve, in order, once all of them have finished, as a failed set would
    otherwise leave its merge pending, which hides the error of the set.
    """
    solves = []
    for index, chunk in enumerate(payload["chunks"]):
        if "channel_sets" in chunk:
            solves.extend(
                ((index + 1, set_index + 1), set_chunk)
                for set_index, set_chunk in enumerate(chunk["channel_sets"])
            )
        else:
            solves.append(((index + 1, None), chunk))
    # The first tasks take one solve more than the others where they do not divide
    tasks = min(len(solves), payload.get("solve_tasks") or len(solves))
    size, larger = divmod(len(solves), tasks)
    groups, start = [], 0
    for task_index in range(tasks):
        end = start + size + (task_index < larger)
        groups.append(solves[start:end])
        start = end
    futures = []
    for group in groups:
        numbers, chunks = zip(*group)
        options = task_run_options(_solve_task_name(numbers), tags=["dp3"])
        if len(group) == 1:
            task = calibrate_chunk_task.with_options(**options)
            futures.append(task.submit(payload, chunks[0], execution_config=config))
        else:
            # Each solve logs its output under its own label within the task
            labels = [task_run_name(*_solve_label(*solve_numbers)) for solve_numbers in numbers]
            task = calibrate_chunks_task.with_options(**options)
            futures.append(task.submit(payload, list(chunks), labels, execution_config=config))
    records = []
    for group, future in zip(groups, futures):
        result = future.result()
        records.extend(result if len(group) > 1 else [result])
    return records


def _solve_label(chunk_number: int, set_number: Optional[int]) -> tuple:
    """Return the parts of the label of one solve, such as chunk_1 or chunk_1_set_2."""
    return (
        ("chunk", chunk_number)
        if set_number is None
        else ("chunk", chunk_number, "set", set_number)
    )


def _solve_task_name(numbers: list[tuple[int, Optional[int]]]) -> str:
    """
    Return the name of a task of solves, given the chunk and set numbers of its solves.

    A task of one solve is named after it, such as solve_chunk_1 or solve_chunk_1_set_2.
    A task of consecutive whole chunks is named like solve_chunks_1-3, and one of
    consecutive sets of a chunk like solve_chunk_1_sets_1-3, joined when it holds several
    such runs, as in solve_chunk_1_set_4_chunk_2_sets_1-2.
    """
    runs = []
    for chunk_number, set_number in numbers:
        key = None if set_number is None else chunk_number
        if runs and runs[-1][0] == key:
            runs[-1][1].append(set_number or chunk_number)
        else:
            runs.append((key, [set_number or chunk_number]))
    parts = []
    for chunk_number, run in runs:
        span = str(run[0]) if len(run) == 1 else f"{run[0]}-{run[-1]}"
        if chunk_number is None:
            parts.extend(("chunk" if len(run) == 1 else "chunks", span))
        else:
            parts.extend(("chunk", chunk_number, "set" if len(run) == 1 else "sets", span))
    return task_run_name("solve", *parts)


def _cleanup_calibrate_intermediates(original_payload, payload, result) -> None:
    """Discard step-only solve and prediction products after the entire flow succeeds."""
    paths = []
    inputs = [chunk["msin"] for chunk in original_payload["chunks"]]
    for chunk in payload["chunks"]:
        if chunk.get("output_h5parm_path"):
            paths.append(chunk["output_h5parm_path"])
        for solved_chunk in [chunk, *chunk.get("channel_sets", [])]:
            for slot in solved_chunk.get("solve_slots", []):
                paths.append(slot["h5parm_path"])
                if slot.get("initialsolutions_h5parm"):
                    inputs.append(slot["initialsolutions_h5parm"])
    for key in ("sourcedb", "normalize_h5parm", "applycal_h5parm", "fulljones_h5parm"):
        if original_payload.get(key):
            inputs.append(original_payload[key])
    paths.extend(product["path"] for product in payload.get("combined_h5parms", {}).values())
    paths.extend(prediction_intermediate_paths(payload))
    cleanup_intermediate_outputs(paths, payload["pipeline_working_dir"], result, input_paths=inputs)


def _prepare_prediction_payload_with_tasks(
    payload: CalibratePayload,
    config: ExecutionConfig,
) -> CalibratePayload:
    """Prepare image-based calibration prediction inputs with visible tasks."""
    if not (payload.get("image_based_predict") or payload.get("wsclean_predict")):
        return payload

    region_future = make_predict_region_task.with_options(
        **task_run_options("make_predict_region", tags=["python"])
    ).submit(payload)

    # The model images of both paths are drawn from this copy of the sky model
    skymodel_future = write_draw_skymodel_task.with_options(
        **task_run_options("write_draw_skymodel", tags=["python"])
    ).submit(payload)

    model_images_future = None
    if payload.get("image_based_predict"):
        model_images_future = draw_predict_model_task.with_options(
            **task_run_options("draw_model", tags=["wsclean"])
        ).submit(payload, execution_config=config, wait_for=[skymodel_future])

    facet_info_future = None
    prepared_chunk_futures = None
    if payload.get("wsclean_predict"):
        facet_info_future, prepared_chunk_futures = _submit_wsclean_prediction(
            payload, region_future, skymodel_future, config
        )

    prepared_payload = dict(payload)
    region_record = region_future.result()
    prepared_payload["predict_regions"] = region_record["path"]

    if model_images_future is not None:
        model_images = model_images_future.result()
        prepared_payload["predict_images"] = [record["path"] for record in model_images]

    if facet_info_future is not None and prepared_chunk_futures is not None:
        facet_info = facet_info_future.result()
        prepared_payload["modeldatacolumn"] = facet_info["modeldatacolumn"]
        prepared_payload["chunks"] = [future.result() for future in prepared_chunk_futures]
        # The copied chunks hold the data in their DATA column
        prepared_payload["data_colname"] = "DATA"

    assert_serializable_payload(prepared_payload)
    return prepared_payload


def _submit_wsclean_prediction(
    payload: CalibratePayload, region_future, skymodel_future, config: ExecutionConfig
):
    """Submit the tasks that predict the WSClean model columns into a copy of each chunk."""
    facet_info_future = wsclean_predict_facet_info_task.with_options(
        **task_run_options("read_predict_facets", tags=["python"])
    ).submit(region_future, payload["pipeline_working_dir"])
    copied_chunk_futures = [
        copy_chunk_task.with_options(
            **task_run_options("copy_chunk", index + 1, tags=["dp3"])
        ).submit(payload, chunk, index, execution_config=config)
        for index, chunk in enumerate(payload["chunks"])
    ]
    models = (
        plan_wsclean_predict_models_task.with_options(
            **task_run_options("plan_model_bands", tags=["python"])
        )
        .submit(payload)
        .result()
    )
    # Each band is drawn once, for all chunks with the channels of its model
    draw_futures = [
        [
            draw_wsclean_model_task.with_options(
                **task_run_options(
                    "draw_model", model_index + 1, "band", band_index + 1, tags=["wsclean"]
                )
            ).submit(
                payload,
                model,
                band_index,
                execution_config=config,
                wait_for=[skymodel_future],
            )
            for band_index in range(len(model["bands"]))
        ]
        for model_index, model in enumerate(models)
    ]
    chunk_models = {
        chunk_index: model_index
        for model_index, model in enumerate(models)
        for chunk_index in model["chunks"]
    }
    prepared_chunk_futures = [
        wsclean_predict_chunk_task.with_options(
            **task_run_options("wsclean_predict_chunk", index + 1, tags=["wsclean"])
        ).submit(
            payload,
            copied_chunk_future,
            index,
            facet_info_future,
            models[chunk_models[index]],
            execution_config=config,
            wait_for=draw_futures[chunk_models[index]],
        )
        for index, copied_chunk_future in enumerate(copied_chunk_futures)
    ]
    return facet_info_future, prepared_chunk_futures


@task(name="chunk")
def calibrate_chunk_task(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Prefect task wrapper for one calibration chunk."""
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        return run_calibrate_chunk(
            payload,
            chunk,
            execution_config=execution_config,
            shell_operation_cls=shell_operation_cls,
        )


@task(name="chunks")
def calibrate_chunks_task(
    payload: CalibratePayload,
    chunks: list[CalibrateChunkPayload],
    names: list[str],
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> list[dict]:
    """Prefect task wrapper for several calibration chunks solved at once on one node."""
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        return run_calibrate_chunks(
            payload,
            chunks,
            names,
            execution_config=execution_config,
            shell_operation_cls=shell_operation_cls,
        )


@task(name="merge_channel_sets")
def merge_channel_sets_task(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
    set_records: list[dict],
) -> dict:
    """Prefect task wrapper for merging the solutions of the channel sets of one chunk."""
    assert_serializable_payload(set_records)
    # The solve of each set has moved its solutions to the centres of the solution
    # intervals of all channels, so the sets have the same frequencies
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = merge_chunk_channel_sets(
            payload, chunk, set_records, channel_sets=len(chunk["channel_sets"])
        )
    assert_serializable_payload(result)
    return result


@task(name="screen_chunk")
def calibrate_screen_chunk_task(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Prefect task wrapper for one screen-generation chunk."""
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        return run_calibrate_screen_chunk(
            payload,
            chunk,
            execution_config=execution_config,
            shell_operation_cls=shell_operation_cls,
        )


@task(name="collect_h5parms")
def collect_h5parms_task(
    payload: CalibratePayload,
    solve_records: list[dict],
    solve_slot: Mapping[str, object],
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Prefect task wrapper for collecting one solve slot's h5parm outputs."""
    assert_serializable_payload(solve_records)
    assert_serializable_payload(solve_slot)
    config = execution_config or ExecutionConfig(task_runner="sync")
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        collected = collect_strategy_solve_h5parm(
            payload,
            solve_records,
            solve_slot,
            config,
            shell_operation_cls=shell_operation_cls,
        )
    assert_serializable_payload(collected)
    return collected


@task(name="process_solutions")
def process_solutions_task(
    payload: CalibratePayload,
    collected_product: dict,
) -> dict:
    """Prefect task wrapper for per-solve calibration solution processing."""
    assert_serializable_payload(collected_product)
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = process_collected_solve_product(payload, collected_product)
    assert_serializable_payload(result)
    return result


@task(name="plot_solutions")
def plot_solutions_task(
    payload: CalibratePayload,
    processed_product: dict,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Prefect task wrapper for per-solve calibration solution plots."""
    assert_serializable_payload(processed_product)
    config = execution_config or ExecutionConfig(task_runner="sync")
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = plot_processed_solve_product(
            payload,
            processed_product,
            config,
            shell_operation_cls=shell_operation_cls,
        )
    assert_serializable_payload(result)
    return result


@task(name="combine_h5parms")
def combine_h5parms_task(
    payload: CalibratePayload,
    processed_products: list[dict],
) -> dict:
    """Prefect task wrapper for combining processed calibration h5parms."""
    assert_serializable_payload(processed_products)
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = combine_processed_solution_products(payload, processed_products)
    assert_serializable_payload(result)
    return result


@task(name="finalize_solutions")
def finalize_solutions_task(
    payload: CalibratePayload,
    processed_products: list[dict],
    plot_products: list[dict],
    active_solution: dict,
) -> dict:
    """Prefect task wrapper for collecting finalized calibration output records."""
    assert_serializable_payload(processed_products)
    assert_serializable_payload(plot_products)
    assert_serializable_payload(active_solution)
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = finalize_processed_solution_products(
            payload,
            processed_products,
            plot_products,
            active_solution,
        )
    assert_serializable_payload(result)
    return result


@task(name="collect_screen_h5parms")
def collect_screen_h5parms_task(
    payload: CalibratePayload,
    screen_records: list[dict],
) -> dict:
    """Prefect task wrapper for collecting screen-generation h5parms."""
    assert_serializable_payload(screen_records)
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = collect_screen_solutions(payload, screen_records)
    assert_serializable_payload(result)
    return result


@task(name="make_predict_region")
def make_predict_region_task(payload: CalibratePayload) -> dict:
    """Prefect task wrapper for preparing a calibration prediction region."""
    assert_serializable_payload(payload)
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = make_predict_region_file(payload)
    assert_serializable_payload(result)
    return result


@task(name="write_draw_skymodel")
def write_draw_skymodel_task(payload: CalibratePayload) -> dict:
    """Prefect task wrapper for writing the sky model that the model images are drawn from."""
    assert_serializable_payload(payload)
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = write_draw_model_skymodel(payload)
    assert_serializable_payload(result)
    return result


@task(name="draw_model")
def draw_predict_model_task(
    payload: CalibratePayload,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> list[dict]:
    """Prefect task wrapper for drawing calibration prediction model images."""
    assert_serializable_payload(payload)
    config = execution_config or ExecutionConfig(task_runner="sync")
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = draw_predict_model_images(
            payload,
            config,
            shell_operation_cls=shell_operation_cls,
        )
    assert_serializable_payload(result)
    return result


@task(name="read_predict_facets")
def wsclean_predict_facet_info_task(
    region_record: Mapping[str, object],
    pipeline_working_dir: str,
) -> dict:
    """Prefect task wrapper for reading WSClean-predict facet names."""
    assert_serializable_payload(region_record)
    with publish_python_logs_to_prefect(), record_task_runtime(pipeline_working_dir):
        result = wsclean_predict_facet_info(region_record)
    assert_serializable_payload(result)
    return result


@task(name="copy_chunk")
def copy_chunk_task(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
    chunk_index: int,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Prefect task wrapper for copying one chunk for WSClean prediction."""
    assert_serializable_payload(payload)
    assert_serializable_payload(chunk)
    config = execution_config or ExecutionConfig(task_runner="sync")
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = copy_wsclean_predict_chunk(
            payload,
            chunk,
            chunk_index,
            config,
            shell_operation_cls=shell_operation_cls,
        )
    assert_serializable_payload(result)
    return result


@task(name="plan_model_bands")
def plan_wsclean_predict_models_task(payload: CalibratePayload) -> list[dict]:
    """Prefect task wrapper for planning the WSClean model images."""
    assert_serializable_payload(payload)
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = plan_wsclean_predict_models(payload)
    assert_serializable_payload(result)
    return result


@task(name="draw_model_band")
def draw_wsclean_model_task(
    payload: CalibratePayload,
    model: Mapping[str, object],
    band_index: int,
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Prefect task wrapper for drawing one band of a WSClean model."""
    assert_serializable_payload(payload)
    assert_serializable_payload(model)
    config = execution_config or ExecutionConfig(task_runner="sync")
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = draw_wsclean_predict_model(
            payload,
            model,
            band_index,
            config,
            shell_operation_cls=shell_operation_cls,
        )
    assert_serializable_payload(result)
    return result


@task(name="wsclean_predict_chunk")
def wsclean_predict_chunk_task(
    payload: CalibratePayload,
    chunk: CalibrateChunkPayload,
    chunk_index: int,
    facet_info: Mapping[str, object],
    model: Mapping[str, object],
    execution_config: Optional[ExecutionConfig] = None,
    shell_operation_cls=None,
) -> dict:
    """Prefect task wrapper for one WSClean-predict calibration chunk."""
    assert_serializable_payload(payload)
    assert_serializable_payload(chunk)
    assert_serializable_payload(facet_info)
    assert_serializable_payload(model)
    config = execution_config or ExecutionConfig(task_runner="sync")
    with publish_python_logs_to_prefect(), record_task_runtime(payload["pipeline_working_dir"]):
        result = prepare_wsclean_predict_chunk(
            payload,
            chunk,
            chunk_index,
            facet_info,
            model,
            config,
            shell_operation_cls=shell_operation_cls,
        )
    assert_serializable_payload(result)
    return result


def _solve_task_label(solve_slot: Mapping[str, object]) -> str:
    solve_type = str(solve_slot["solve_type"])
    if solve_type == "fast_phase":
        return "fast_phase"
    if solve_type == "medium_phase":
        return f"{solve_slot['solution_label']}_phase"
    if solve_type == "slow_gains":
        return "slow_gains"
    if solve_type == "full_jones":
        return "full_jones"
    return f"solve{solve_slot['slot']}"


def _solve_task_run_name(action: str, solve_slot: Mapping[str, object]) -> str:
    return task_run_name(action, _solve_task_label(solve_slot))
